//! References whose arguments name an index of the definition (captures.jl).
//!
//! A reference denotes its expansion, and the substitution of an argument into
//! a body is syntactic (esm-spec §9.6.3 constraint 5): a name that the argument
//! reads and a loop around the parameter binds is that loop's index there, and
//! a parameter in an `output_idx` entry is the name of the index. An operator
//! library writes its own reductions this way: `pairs(area = cell(i, j))`,
//! whose loops over `i` and `j` are in `pairs`.
//!
//! The calculus differentiates a definition once, generic in its parameters: an
//! argument is then a value at the site, and cannot name an index of the
//! definition. So such a reference is taken, where the equations and the
//! registry enter, as a reference to a definition of its own,
//! `<name>.captured<k>`: the body with those arguments in the place of their
//! parameters, over the other parameters and the names the arguments read
//! besides. Its references are taken the same way, so in what follows an
//! argument never names an index. A body still holds references, one per
//! distinct set of such arguments; nothing else is expanded.
//!
//! Works on the wire form, whose fields are the ones substitution reaches.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use earthsci_ast::{Equation, Expr};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::bands::BandError;
use crate::helpers::{free_vars, stable_json};
use crate::loop_names::{
    distinct_loops, loop_name, loops, loops_wire, params_wire, strings, typed, wire, WIRE_EXPRS,
};
use crate::operator_refs::REF_OPS;

type R<T> = Result<T, BandError>;
type Names = BTreeSet<String>;
/// The registry, and the equations where one changes.
type Resolved = (IndexMap<String, Value>, Option<Vec<Equation>>);

struct Def {
    params: Vec<String>,
    body: Value,
}

#[derive(Default)]
struct Captures {
    defs: BTreeMap<String, Rc<Def>>,
    /// Definition → parameter → the loops around it.
    names: HashMap<String, Rc<HashMap<String, Names>>>,
    /// Definition → its parameters in an `output_idx`.
    outputs: HashMap<String, Rc<Names>>,
    /// The text of a new definition → its name.
    made: HashMap<String, String>,
    count: HashMap<String, usize>,
    /// The new entries.
    out: IndexMap<String, Value>,
}

fn wire_ref(m: &Map<String, Value>) -> Option<&str> {
    let op = m.get("op")?.as_str()?;
    REF_OPS.contains(&op).then(|| m.get("name")?.as_str())?
}

fn object<'a>(m: &'a Map<String, Value>, field: &str) -> Option<&'a Map<String, Value>> {
    m.get(field).and_then(Value::as_object)
}

/// Adds to `acc` the names `x` reads that no loop around the read binds. An
/// `overlap` clause names variables; the strings of a join's `on` are index
/// names.
fn wire_reads(x: &Value, bound: &Names, acc: &mut Names) {
    let m = match x {
        Value::String(s) => {
            if !bound.contains(s) {
                acc.insert(s.clone());
            }
            return;
        }
        Value::Array(a) => return a.iter().for_each(|y| wire_reads(y, bound, acc)),
        Value::Object(m) => m,
        _ => return,
    };
    let mut inner = bound.clone();
    inner.extend(loops(m).into_iter().map(String::from));
    for v in WIRE_EXPRS.iter().filter_map(|k| m.get(*k)) {
        wire_reads(v, &inner, acc);
    }
    for b in object(m, "bindings").into_iter().flat_map(Map::values) {
        wire_reads(b, &inner, acc);
    }
    for r in object(m, "ranges").into_iter().flat_map(Map::values) {
        match r {
            Value::Object(set) => {
                if let Some(of) = set.get("of") {
                    wire_reads(of, &inner, acc);
                }
            }
            r => wire_reads(r, &inner, acc),
        }
    }
    let clauses = m
        .get("join")
        .and_then(Value::as_array)
        .into_iter()
        .flatten();
    for o in clauses.filter_map(|c| c.get("overlap")) {
        for v in ["src_env", "tgt_env"].iter().filter_map(|k| o.get(k)) {
            wire_reads(v, &Names::new(), acc);
        }
    }
}

fn reads_of(x: &Value) -> Names {
    let mut acc = Names::new();
    wire_reads(x, &Names::new(), &mut acc);
    acc
}

/// Substitution as esm-spec §9.6.3 constraint 5 defines it: every string that
/// is a key of `sub`, except a node's `op`, a reference's `name`, and keys.
fn subst(x: &Value, sub: &HashMap<String, Value>) -> Value {
    match x {
        Value::String(s) => sub.get(s).unwrap_or(x).clone(),
        Value::Array(a) => a.iter().map(|y| subst(y, sub)).collect(),
        Value::Object(m) => m
            .iter()
            .map(|(k, v)| {
                let v = if k == "op" || k == "name" {
                    v.clone()
                } else {
                    subst(v, sub)
                };
                (k.clone(), v)
            })
            .collect(),
        _ => x.clone(),
    }
}

fn all_loops(x: &Value, acc: &mut HashSet<String>) {
    match x {
        Value::Array(a) => a.iter().for_each(|y| all_loops(y, acc)),
        Value::Object(m) => {
            acc.extend(loops(m).into_iter().map(String::from));
            m.values().for_each(|y| all_loops(y, acc));
        }
        _ => {}
    }
}

fn plain_name(n: &str, taken: &HashSet<String>) -> String {
    let base = n.replace('.', "_");
    if !taken.contains(&base) {
        return base;
    }
    (2..)
        .map(|k| format!("{base}_{k}"))
        .find(|c| !taken.contains(c))
        .expect("an unused name")
}

impl Captures {
    /// Per parameter of definition `name`, the loops around an occurrence of
    /// it, in its body and in the bodies the body passes it on to.
    fn capture_names(&mut self, name: &str) -> Rc<HashMap<String, Names>> {
        if let Some(hit) = self.names.get(name) {
            return hit.clone();
        }
        let d = self.defs[name].clone();
        let mut out: HashMap<String, Names> =
            d.params.iter().map(|p| (p.clone(), Names::new())).collect();
        self.around(&d.body, &Names::new(), &mut out);
        let out = Rc::new(out);
        self.names.insert(name.into(), out.clone());
        out
    }

    fn around(&mut self, x: &Value, around: &Names, out: &mut HashMap<String, Names>) {
        let m = match x {
            Value::String(s) => {
                if let Some(a) = out.get_mut(s) {
                    a.extend(around.iter().cloned());
                }
                return;
            }
            Value::Array(a) => return a.iter().for_each(|y| self.around(y, around, out)),
            Value::Object(m) => m,
            _ => return,
        };
        let mut inner = around.clone();
        for n in loops(m) {
            // a parameter in `output_idx` that is no range of the node: the
            // argument, not the parameter, is the index
            let ranged = object(m, "ranges").is_some_and(|r| r.contains_key(n));
            if ranged || !out.contains_key(n) {
                inner.insert(n.into());
            }
        }
        let callee = wire_ref(m);
        for (k, v) in m.iter().filter(|(k, _)| *k != "op" && *k != "name") {
            let (Some(c), "bindings", Value::Object(b)) = (callee, k.as_str(), v) else {
                self.around(v, &inner, out);
                continue;
            };
            let inside = self.defs.contains_key(c).then(|| self.capture_names(c));
            for (q, b) in b {
                let mut a = inner.clone();
                a.extend(inside.iter().filter_map(|i| i.get(q)).flatten().cloned());
                self.around(b, &a, out);
            }
        }
    }

    /// The parameters of definition `name` that fill an entry of an
    /// `output_idx`.
    fn output_params(&mut self, name: &str) -> Rc<Names> {
        fn walk(x: &Value, params: &[String], out: &mut Names) {
            match x {
                Value::Array(a) => a.iter().for_each(|y| walk(y, params, out)),
                Value::Object(m) => {
                    let idx = m.get("output_idx").and_then(Value::as_array);
                    out.extend(
                        idx.into_iter()
                            .flatten()
                            .filter_map(Value::as_str)
                            .filter(|s| params.iter().any(|p| p == s))
                            .map(String::from),
                    );
                    m.values().for_each(|y| walk(y, params, out));
                }
                _ => {}
            }
        }
        if let Some(hit) = self.outputs.get(name) {
            return hit.clone();
        }
        let d = self.defs[name].clone();
        let mut out = Names::new();
        walk(&d.body, &d.params, &mut out);
        let out = Rc::new(out);
        self.outputs.insert(name.into(), out.clone());
        out
    }

    /// The parameters of definition `name` whose arguments name an index of it.
    /// `reads` gives the names the argument of a parameter reads. A name of
    /// `params`, those of the definition the reference stands in, is no index:
    /// its own argument takes its place first.
    fn captured(
        &mut self,
        name: &str,
        params: &[String],
        reads: impl Fn(&str) -> Option<Names>,
    ) -> Vec<String> {
        if !self.defs.contains_key(name) {
            return Vec::new();
        }
        let (around, outs) = (self.capture_names(name), self.output_params(name));
        let d = self.defs[name].clone();
        d.params
            .iter()
            .filter(|p| {
                if outs.is_empty() && around[*p].is_empty() {
                    return false;
                }
                reads(p).is_some_and(|r| {
                    outs.contains(*p)
                        || r.iter()
                            .any(|n| around[*p].contains(n) && !params.contains(n))
                })
            })
            .cloned()
            .collect()
    }

    /// `x` with every reference that [`Self::captured`] names something of
    /// taken as one to a definition of its own; `None` when it holds none.
    fn uncaptured(&mut self, x: &Value, params: &[String]) -> R<Option<Value>> {
        match x {
            Value::Array(a) => {
                let mut out: Option<Vec<Value>> = None;
                for (k, y) in a.iter().enumerate() {
                    if let Some(y) = self.uncaptured(y, params)? {
                        out.get_or_insert_with(|| a.clone())[k] = y;
                    }
                }
                Ok(out.map(Value::Array))
            }
            Value::Object(m) => {
                let mut out: Option<Map<String, Value>> = None;
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort_unstable();
                for k in keys {
                    if let Some(y) = self.uncaptured(&m[k], params)? {
                        out.get_or_insert_with(|| m.clone()).insert(k.clone(), y);
                    }
                }
                let now = out.as_ref().unwrap_or(m);
                if let Some(name) = wire_ref(now) {
                    let b = object(now, "bindings");
                    let ps =
                        self.captured(name, params, |p| b.and_then(|b| b.get(p)).map(reads_of));
                    if !ps.is_empty() {
                        return self.captured_ref(now, name, &ps).map(Some);
                    }
                }
                Ok(out.map(Value::Object))
            }
            _ => Ok(None),
        }
    }

    /// The reference `x` to `name` with the arguments of its parameters `ps`
    /// in the body.
    fn captured_ref(&mut self, x: &Map<String, Value>, name: &str, ps: &[String]) -> R<Value> {
        let d = self.defs[name].clone();
        let b = object(x, "bindings").expect("a reference with arguments");
        // the new definition's parameters at the site
        let mut site: HashMap<String, Value> = HashMap::new();
        let mut taken: HashSet<String> = d.params.iter().cloned().collect();
        strings(&d.body, &mut taken);
        ps.iter().for_each(|p| strings(&b[p], &mut taken));
        // A dotted name is a variable, never an index: it is passed as a
        // parameter with a plain name.
        let mut plain: HashMap<String, Value> = HashMap::new();
        let read: Names = ps.iter().flat_map(|p| reads_of(&b[p])).collect();
        for n in read.into_iter().filter(|n| n.contains('.')) {
            let c = plain_name(&n, &taken);
            taken.insert(c.clone());
            site.insert(c.clone(), n.as_str().into());
            plain.insert(n, c.into());
        }
        let mut sub: HashMap<String, Value> = ps
            .iter()
            .map(|p| (p.clone(), subst(&b[p], &plain)))
            .collect();
        // A parameter that stays is renamed where its name is an index of the
        // body or a name the arguments read.
        let mut clash = HashSet::new();
        all_loops(&d.body, &mut clash);
        ps.iter().for_each(|p| strings(&sub[p], &mut clash));
        let mut rest = Vec::new();
        for q in d.params.iter().filter(|q| !ps.contains(q)) {
            let mut q2 = q.clone();
            if clash.contains(q) {
                q2 = loop_name(q, |c| taken.contains(c));
                sub.insert(q.clone(), q2.as_str().into());
                taken.insert(q2.clone());
            }
            let arg = b
                .get(q)
                .ok_or_else(|| BandError(format!("a reference to `{name}` does not bind `{q}`")))?;
            site.insert(q2.clone(), arg.clone());
            rest.push(q2);
        }
        let body = subst(&d.body, &sub);
        let body = self.uncaptured(&body, &rest)?.unwrap_or(body);
        let reads: Vec<String> = reads_of(&body)
            .into_iter()
            .filter(|n| !rest.contains(n))
            .collect();
        for n in &reads {
            site.entry(n.clone()).or_insert_with(|| n.as_str().into());
        }
        let body = wire(&distinct_loops(
            &typed(body)?,
            &reads.iter().cloned().collect(),
        )?)?;
        rest.extend(reads);
        let key = stable_json(&json!([name, rest, body]));
        let made = match self.made.get(&key) {
            Some(n) => n.clone(),
            None => {
                let count = self.count.entry(name.into()).or_default();
                let new = loop {
                    *count += 1;
                    let n = format!("{name}.captured{count}");
                    if !self.defs.contains_key(&n) {
                        break n;
                    }
                };
                let of = ps
                    .iter()
                    .map(|p| format!("`{p}`"))
                    .collect::<Vec<_>>()
                    .join(", ");
                self.out.insert(
                    new.clone(),
                    json!({
                        "params": rest,
                        "body": body,
                        "description": format!("{name} with {of} in terms of its indices"),
                        "reference_only": true,
                    }),
                );
                let params = rest.clone();
                self.defs.insert(new.clone(), Rc::new(Def { params, body }));
                self.made.insert(key, new.clone());
                new
            }
        };
        let mut out = x.clone();
        out.insert("name".into(), made.into());
        let bindings = rest
            .into_iter()
            .map(|p| {
                let v = site[&p].clone();
                (p, v)
            })
            .collect();
        out.insert("bindings".into(), Value::Object(bindings));
        Ok(Value::Object(out))
    }

    fn names_an_index(&mut self, e: &Expr) -> bool {
        let Expr::Operator(n) = e else { return false };
        if let (Some(r), Some(b)) = (crate::operator_refs::ref_node(e), &n.bindings) {
            let name = r.name.as_deref().unwrap_or("");
            let read = |p: &str| b.get(p).map(|x| free_vars(x).into_iter().collect());
            if !self.captured(name, &[], read).is_empty() {
                return true;
            }
        }
        let mut found = false;
        n.for_each_child(&mut |c: &Expr| found = found || self.names_an_index(c));
        found
    }

    fn resolved(&mut self, e: &Expr) -> R<Option<Expr>> {
        if !self.names_an_index(e) {
            return Ok(None);
        }
        self.uncaptured(&wire(e)?, &[])?.map(typed).transpose()
    }
}

/// The registry and equations with every reference whose arguments name an
/// index of its definition taken as one to a definition of its own; `None` for
/// the equations where none changes.
pub(crate) fn resolve_captures(reg: IndexMap<String, Value>, eqs: &[Equation]) -> R<Resolved> {
    let mut c = Captures::default();
    for (n, e) in &reg {
        let d = earthsci_ast::operator_refs::Definition::from_json(n, e);
        if let (Some(body), false) = (&d.body, d.is_rule) {
            let (params, body) = (d.params.clone(), wire(body)?);
            c.defs.insert(n.clone(), Rc::new(Def { params, body }));
        }
    }
    let mut new: Option<Vec<Equation>> = None;
    for (k, eq) in eqs.iter().enumerate() {
        let (lhs, rhs) = (c.resolved(&eq.lhs)?, c.resolved(&eq.rhs)?);
        if lhs.is_some() || rhs.is_some() {
            let eq = &mut new.get_or_insert_with(|| eqs.to_vec())[k];
            eq.lhs = lhs.unwrap_or_else(|| eq.lhs.clone());
            eq.rhs = rhs.unwrap_or_else(|| eq.rhs.clone());
        }
    }
    let mut out = reg;
    let old: Vec<_> = c
        .defs
        .iter()
        .filter(|(n, _)| out.contains_key(*n))
        .map(|(n, d)| (n.clone(), d.clone()))
        .collect();
    for (n, d) in old {
        if let (Some(b), Some(Value::Object(e))) =
            (c.uncaptured(&d.body, &d.params)?, out.get_mut(&n))
        {
            e.insert("body".into(), b);
        }
    }
    out.extend(c.out);
    Ok((out, new))
}

/// The finished document `doc`, whose models hold their definitions under
/// `key`, with no argument of a reference naming an index of the definition.
/// The calculus means every argument it writes as a value at the site, but
/// names its indices without regard to the loops of the definitions it passes
/// them to: where an argument would name such a loop, the loop is renamed, in
/// every model alike, to a name the document does not hold.
pub(crate) fn separate_loops(doc: &mut Value, key: &str) {
    let Some(models) = doc.get("models").and_then(Value::as_object) else {
        return;
    };
    let mut c = Captures::default();
    for (n, e) in models
        .values()
        .filter_map(|m| m.get(key)?.as_object())
        .flatten()
    {
        let params = e.get("params").and_then(Value::as_array);
        let names = params.into_iter().flatten().filter_map(Value::as_str);
        let d = Def {
            params: names.map(String::from).collect(),
            body: e.get("body").cloned().unwrap_or_default(),
        };
        c.defs.insert(n.clone(), Rc::new(d));
    }
    let mut hit = HashSet::new();
    for d in c.defs.clone().into_values() {
        c.hits(&d.body, &d.params, &mut hit);
    }
    for m in models.values().filter_map(Value::as_object) {
        for (_, v) in m.iter().filter(|(k, _)| *k != key) {
            c.hits(v, &[], &mut hit);
        }
    }
    if hit.is_empty() {
        return;
    }
    let mut taken = HashSet::new();
    strings(doc, &mut taken);
    let mut renamed: HashMap<&String, Value> = HashMap::new();
    for (n, d) in &c.defs {
        let mut own = HashSet::new();
        all_loops(&d.body, &mut own);
        if own.is_disjoint(&hit) {
            continue;
        }
        let params = d.params.iter().cloned().collect();
        let body = params_wire(&d.body, &params, &taken, &[]);
        strings(&body, &mut taken);
        let body = loops_wire(&body, &hit, &taken, &BTreeMap::new());
        strings(&body, &mut taken);
        renamed.insert(n, body);
    }
    let models = doc["models"].as_object_mut().expect("read above");
    for m in models.values_mut() {
        let block = m.get_mut(key).and_then(Value::as_object_mut);
        for (n, e) in block.into_iter().flatten() {
            if let Some(body) = renamed.get(n) {
                e["body"] = body.clone();
            }
        }
    }
}

impl Captures {
    /// Adds to `hit` the names that arguments in `x` read and a loop of the
    /// definition binds, but for `params`, those of the definition `x` is the
    /// body of.
    fn hits(&mut self, x: &Value, params: &[String], hit: &mut HashSet<String>) {
        let m = match x {
            Value::Array(a) => return a.iter().for_each(|y| self.hits(y, params, hit)),
            Value::Object(m) => m,
            _ => return,
        };
        if let Some(name) = wire_ref(m).filter(|n| self.defs.contains_key(*n)) {
            let around = self.capture_names(name);
            for (p, b) in object(m, "bindings").into_iter().flatten() {
                let Some(loops) = around.get(p).filter(|l| !l.is_empty()) else {
                    continue;
                };
                let read = reads_of(b);
                hit.extend(
                    read.intersection(loops)
                        .filter(|n| !params.contains(n))
                        .cloned(),
                );
            }
        }
        m.values().for_each(|y| self.hits(y, params, hit));
    }
}

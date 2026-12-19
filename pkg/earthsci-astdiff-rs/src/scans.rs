//! Prefix and suffix products in derived documents (spec §3.5.1).
//!
//! The derivative of a product reduction `Π_c b(o, c)` weights each term's
//! derivative by the exclusion product `E(o, c) = Π_{c' ≠ c} b(o, c')`
//! (§3.5), which costs one factor per term of the window for each term. A
//! derived document (§8.1, §9.1) instead reads `E(o, X)` as
//! `L(o, X) · R(o, X)`, the exclusive forward and reverse scans of the same
//! factors, each an observed that an evaluator sweeps once (esm-spec §4.3.1)
//! and every read shares. The rewrite works on the written model, where the
//! binders and gates around each exclusion product are explicit. Blocks
//! (§4) keep `E`.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::helpers::stable_json;

/// A faq node's names as the scans order them: its `output_idx` names, then
/// the rest of its `ranges` keys in code-point order. `usable` is false once
/// a lazily evaluated position (a `makearray` value, a later `and`/`or`
/// operand, a joined body) lies between the binder and the node.
#[derive(Clone)]
struct Binder {
    names: Vec<String>,
    ranges: Map<String, Value>,
    usable: bool,
}

#[derive(Clone, Default)]
struct Scope {
    binders: Vec<Binder>,
    /// (predicate, arm) from the outermost in; `true` is the taken arm of
    /// an `ifelse` or a faq filter.
    gates: Vec<(Value, bool)>,
}

impl Scope {
    /// The innermost binder of `name`.
    fn binder_of(&self, name: &str) -> Option<&Binder> {
        self.binders
            .iter()
            .rev()
            .find(|b| b.ranges.contains_key(name))
    }

    fn poisoned(&self) -> Scope {
        let mut s = self.clone();
        for b in &mut s.binders {
            b.usable = false;
        }
        s
    }
}

/// One exclusion product found at a position: its scan definitions and the
/// read position. `d` holds each outer name with the offset `lo − 1` of its
/// range, `x` the split and `xoff` the offset of `c_p`'s range: a scan's
/// output positions count from 1 along each of its ranges.
struct Candidate {
    key: String,
    scope: String,
    l: Value,
    r: Value,
    d: Vec<(String, i64)>,
    x: Value,
    xoff: i64,
    n: i64,
}

/// Per definition (scope and `L`'s right-hand side): the window extent, the
/// distinct literal read positions and whether any read is a name.
#[derive(Default)]
struct Uses {
    n: i64,
    lits: BTreeSet<i64>,
    named: bool,
}

/// Rewrite the exclusion products of `model` (spec §3.5.1): every eligible
/// one is read from a pair of scan observeds, declared and defined after the
/// model's equations in code-point order of their names.
pub(crate) fn product_scans(model: &mut Map<String, Value>, index_sets: Option<&Value>) {
    let empty = Map::new();
    let isets = index_sets.and_then(Value::as_object).unwrap_or(&empty);
    let Some(Value::Array(eqs)) = model.get("equations") else {
        return;
    };
    // Pass 1: the uses of every definition.
    let mut uses: BTreeMap<String, Uses> = BTreeMap::new();
    let mut defs: BTreeMap<String, (String, Value, Value)> = BTreeMap::new();
    for eq in eqs {
        let owner = owner_scope(eq.get("lhs"));
        let mut rhs = eq.get("rhs").cloned().unwrap_or(Value::Null);
        let mut found = |c: Candidate| {
            let u = uses.entry(c.key.clone()).or_default();
            u.n = c.n;
            match c.x.as_i64() {
                Some(v) if c.x.is_i64() => {
                    u.lits.insert(v);
                }
                _ => u.named = true,
            }
            defs.entry(c.key).or_insert_with(|| (c.scope, c.l, c.r));
        };
        walk(&mut rhs, &Scope::default(), &owner, isets, &mut |c| {
            found(c);
            None
        });
    }
    // Which definitions pay for their two buffers.
    let mut taken: HashSet<String> = model
        .get("variables")
        .and_then(Value::as_object)
        .map(|v| v.keys().cloned().collect())
        .unwrap_or_default();
    taken.extend(isets.keys().cloned());
    let mut names: HashMap<String, (String, String)> = HashMap::new();
    let mut out: BTreeMap<String, Value> = BTreeMap::new();
    for (key, u) in &uses {
        let reads = if u.named { u.n } else { u.lits.len() as i64 };
        if 2 * u.n > reads * (u.n - 1) {
            continue;
        }
        let (scope, l, r) = &defs[key];
        let ln = scan_name(scope, "_scanl_", l, &mut taken);
        let rn = scan_name(scope, "_scanr_", r, &mut taken);
        out.insert(ln.clone(), l.clone());
        out.insert(rn.clone(), r.clone());
        names.insert(key.clone(), (ln, rn));
    }
    if names.is_empty() {
        return;
    }
    // Pass 2: the rewrite.
    let Some(Value::Array(eqs)) = model.get_mut("equations") else {
        return;
    };
    for eq in eqs.iter_mut() {
        let owner = owner_scope(eq.get("lhs"));
        if let Some(rhs) = eq.get_mut("rhs") {
            let r = walk(rhs, &Scope::default(), &owner, isets, &mut |c| {
                names
                    .get(&c.key)
                    .map(|(ln, rn)| reads(ln, rn, &c.d, &c.x, c.xoff))
            });
            if let Some(r) = r {
                *rhs = json!({"op": "*", "args": r});
            }
        }
    }
    if let Some(Value::Object(vars)) = model.get_mut("variables") {
        for n in out.keys() {
            vars.insert(n.clone(), json!({"type": "unknown"}));
        }
    }
    if let Some(Value::Array(eqs)) = model.get_mut("equations") {
        for (n, rhs) in out {
            eqs.push(json!({"lhs": n, "rhs": rhs}));
        }
    }
}

/// The component prefix (through its last `.`) of an equation's subject.
fn owner_scope(lhs: Option<&Value>) -> String {
    let name = match lhs {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Object(m)) => m
            .get("args")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or(""),
        _ => "",
    };
    match name.rfind('.') {
        Some(k) => name[..=k].to_string(),
        None => String::new(),
    }
}

fn scan_name(scope: &str, pre: &str, rhs: &Value, taken: &mut HashSet<String>) -> String {
    let h = Sha256::digest(stable_json(rhs).as_bytes());
    let hex: String = h.iter().take(8).map(|b| format!("{b:02x}")).collect();
    let mut n = format!("{scope}{pre}{hex}");
    while taken.contains(&n) {
        n.push('_');
    }
    taken.insert(n.clone());
    n
}

/// A position along a range whose lowest value is `off + 1`.
fn position(v: &Value, off: i64) -> Value {
    match v.as_i64() {
        _ if off == 0 => v.clone(),
        Some(k) if v.is_i64() => json!(k - off),
        _ => json!({"op": "-", "args": [v, off]}),
    }
}

fn reads(ln: &str, rn: &str, d: &[(String, i64)], x: &Value, xoff: i64) -> Vec<Value> {
    let read = |n: &str| {
        let mut a = vec![json!(n)];
        a.extend(d.iter().map(|(s, off)| position(&json!(s), *off)));
        a.push(position(x, xoff));
        json!({"op": "index", "args": a})
    };
    vec![read(ln), read(rn)]
}

type Visit<'a> = dyn FnMut(Candidate) -> Option<Vec<Value>> + 'a;

/// Walk the expression `x` in scope `sc`. `visit` sees every exclusion
/// product that qualifies and returns the reads that replace it, if any;
/// `walk` returns those reads when `x` itself is replaced, for its parent to
/// splice into a `*` (or wrap in one).
fn walk(
    x: &mut Value,
    sc: &Scope,
    owner: &str,
    isets: &Map<String, Value>,
    visit: &mut Visit,
) -> Option<Vec<Value>> {
    let Value::Object(m) = x else {
        return None;
    };
    let op = m.get("op").and_then(Value::as_str).map(str::to_string)?;
    if let Some(c) = candidate(m, sc, owner, isets) {
        if let Some(r) = visit(c) {
            return Some(r);
        }
    }
    match op.as_str() {
        "apply_operator" | "apply_expression_template" => {}
        "faq" => {
            let b = binder(m);
            let mut inner = sc.clone();
            if let Some(b) = b {
                let joined = m.get("join").is_some_and(|j| !j.is_null());
                inner.binders.push(Binder {
                    usable: !joined,
                    ..b
                });
            }
            if let Some(f) = m.get_mut("filter") {
                child(f, &inner, owner, isets, visit);
            }
            let filt = m.get("filter").filter(|f| !f.is_null()).cloned();
            if let Some(f) = filt {
                inner.gates.push((f, true));
            }
            if let Some(e) = m.get_mut("expr") {
                child(e, &inner, owner, isets, visit);
            }
        }
        "ifelse" => {
            if let Some(Value::Array(a)) = m.get_mut("args") {
                if a.len() == 3 {
                    let p = a[0].clone();
                    child(&mut a[0], sc, owner, isets, visit);
                    let mut t = sc.clone();
                    t.gates.push((p.clone(), true));
                    child(&mut a[1], &t, owner, isets, visit);
                    let mut f = sc.clone();
                    f.gates.push((p, false));
                    child(&mut a[2], &f, owner, isets, visit);
                }
            }
        }
        "makearray" => {
            let lazy = sc.poisoned();
            if let Some(Value::Array(vs)) = m.get_mut("values") {
                for v in vs.iter_mut() {
                    child(v, &lazy, owner, isets, visit);
                }
            }
        }
        "and" | "or" => {
            if let Some(Value::Array(a)) = m.get_mut("args") {
                let lazy = sc.poisoned();
                for (k, v) in a.iter_mut().enumerate() {
                    child(v, if k == 0 { sc } else { &lazy }, owner, isets, visit);
                }
            }
        }
        _ => {
            let prod = op == "*";
            if let Some(Value::Array(a)) = m.get_mut("args") {
                let mut out = Vec::with_capacity(a.len());
                for mut v in std::mem::take(a) {
                    match walk(&mut v, sc, owner, isets, visit) {
                        Some(r) if prod => out.extend(r),
                        Some(r) => out.push(json!({"op": "*", "args": r})),
                        None => out.push(v),
                    }
                }
                *a = out;
            }
        }
    }
    None
}

/// [`walk`] at a position that is not an operand of a `*`: a replaced node
/// becomes a `*` of its reads.
fn child(x: &mut Value, sc: &Scope, owner: &str, isets: &Map<String, Value>, visit: &mut Visit) {
    if let Some(r) = walk(x, sc, owner, isets, visit) {
        *x = json!({"op": "*", "args": r});
    }
}

fn binder(m: &Map<String, Value>) -> Option<Binder> {
    let ranges = m.get("ranges")?.as_object()?.clone();
    let mut names: Vec<String> = m
        .get("output_idx")
        .and_then(Value::as_array)
        .map(|o| {
            o.iter()
                .filter_map(Value::as_str)
                .filter(|s| ranges.contains_key(*s))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut rest: Vec<String> = ranges
        .keys()
        .filter(|k| !names.contains(k))
        .cloned()
        .collect();
    rest.sort();
    names.extend(rest);
    Some(Binder {
        names,
        ranges,
        usable: true,
    })
}

/// The integer interval a range spans: `[lo, hi]`, or `{"from": S}` of a
/// set `S` with an integer size and no `of` (not ragged).
fn interval(r: &Value, isets: &Map<String, Value>) -> Option<(i64, i64)> {
    match r {
        Value::Array(a) if a.len() == 2 => Some((a[0].as_i64()?, a[1].as_i64()?)),
        Value::Object(o) if o.len() == 1 => {
            let s = isets.get(o.get("from")?.as_str()?)?.as_object()?;
            if s.contains_key("of") {
                return None;
            }
            Some((1, s.get("size")?.as_i64()?))
        }
        _ => None,
    }
}

/// Every string an expression reads (variables and index names alike).
fn names_in(x: &Value, acc: &mut BTreeSet<String>) {
    match x {
        Value::String(s) => {
            acc.insert(s.clone());
        }
        Value::Array(a) => a.iter().for_each(|v| names_in(v, acc)),
        Value::Object(m) => {
            for k in ["args", "expr", "filter", "values"] {
                if let Some(v) = m.get(k) {
                    names_in(v, acc);
                }
            }
        }
        _ => {}
    }
}

/// The exclusion product at `m`, if it is one the scans can replace in
/// scope `sc` (spec §3.5.1, "When").
fn candidate(
    m: &Map<String, Value>,
    sc: &Scope,
    owner: &str,
    isets: &Map<String, Value>,
) -> Option<Candidate> {
    if m.get("op")?.as_str()? != "faq"
        || m.get("reduce").and_then(Value::as_str) != Some("*")
        || m.get("semiring").is_some_and(|s| !s.is_null())
        || m.get("join").is_some_and(|s| !s.is_null())
        || m.get("output_idx")
            .filter(|o| !o.is_null())
            .is_some_and(|o| o.as_array().is_none_or(|a| !a.is_empty()))
    {
        return None;
    }
    let ranges = m.get("ranges")?.as_object()?;
    if ranges.len() != 1 {
        return None;
    }
    let (cp, crange) = ranges.iter().next()?;
    let f = m.get("filter")?.as_object()?;
    if f.get("op")?.as_str()? != "!=" {
        return None;
    }
    let fa = f.get("args")?.as_array()?;
    if fa.len() != 2 || fa[0].as_str() != Some(cp.as_str()) {
        return None;
    }
    let x = fa[1].clone();
    let (lo, hi) = interval(crange, isets)?;
    let n = hi - lo + 1;
    if n < 1 {
        return None;
    }
    match &x {
        Value::Number(v) if v.is_i64() => {
            let v = v.as_i64()?;
            if v < lo || v > hi {
                return None;
            }
        }
        Value::String(s) => {
            let b = sc.binder_of(s)?;
            if !b.usable {
                return None;
            }
            let (a, z) = interval(&b.ranges[s.as_str()], isets)?;
            if a < lo || z > hi {
                return None;
            }
        }
        _ => return None,
    }
    let body = m.get("expr")?;
    let mut read = BTreeSet::new();
    names_in(body, &mut read);
    read.remove(cp.as_str());
    let bound = |s: &str| sc.binder_of(s).is_some();
    let dset: BTreeSet<&String> = read.iter().filter(|s| bound(s)).collect();
    for s in &dset {
        if !sc.binder_of(s)?.usable {
            return None;
        }
    }
    let mut d: Vec<String> = Vec::new();
    for (k, b) in sc.binders.iter().enumerate() {
        for nm in &b.names {
            let innermost = !sc.binders[k + 1..]
                .iter()
                .any(|c| c.ranges.contains_key(nm));
            if innermost && dset.contains(nm) && !d.contains(nm) {
                d.push(nm.clone());
            }
        }
    }
    for (p, _) in &sc.gates {
        let mut pn = BTreeSet::new();
        names_in(p, &mut pn);
        if pn.iter().any(|s| bound(s) && !d.contains(s)) {
            return None;
        }
    }
    let mut g = body.clone();
    for (p, arm) in sc.gates.iter().rev() {
        g = if *arm {
            json!({"op": "ifelse", "args": [p, g, 1]})
        } else {
            json!({"op": "ifelse", "args": [p, 1, g]})
        };
    }
    let mut all = BTreeSet::new();
    names_in(&Value::Object(m.clone()), &mut all);
    all.insert(cp.clone());
    let mut cs = format!("{cp}_s");
    while all.contains(&cs) || d.contains(&cs) {
        cs.push_str("_s");
    }
    let mut rng = Map::new();
    let mut doff = Vec::with_capacity(d.len());
    for nm in &d {
        let r = &sc.binder_of(nm)?.ranges[nm.as_str()];
        let (a, _) = interval(r, isets)?;
        doff.push((nm.clone(), a - 1));
        rng.insert(nm.clone(), r.clone());
    }
    rng.insert(cs.clone(), crange.clone());
    rng.insert(cp.clone(), crange.clone());
    let mut oidx: Vec<Value> = d.iter().map(|s| json!(s)).collect();
    oidx.push(json!(cs));
    let scan = |cmp: &str| {
        json!({"op": "faq", "args": [], "output_idx": oidx, "ranges": rng,
               "filter": {"op": cmp, "args": [cp, cs]}, "reduce": "*", "expr": g})
    };
    let l = scan("<");
    let r = scan(">");
    Some(Candidate {
        key: format!("{owner}\u{0}{}", stable_json(&l)),
        scope: owner.to_string(),
        l,
        r,
        d: doff,
        x,
        xoff: lo - 1,
        n,
    })
}

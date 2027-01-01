//! Sum terms (esm-jacobian-spec.md §9.3; the reference's sum_terms.jl, which
//! documents the design in full): the part of a sum's summand that reads the
//! columns, made an array over the indices it uses, so that the reverse sweep
//! computes the weighted sum of the cotangent once and not once per read.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::{Equation, Expr, ExpressionNode};
use indexmap::IndexMap;

use crate::bands::{BandError, Ctx};
use crate::emit::lhs_subject;
use crate::hashcons::{map_children_shared, WeakRef};
use crate::helpers::{free_vars, op, ser_expr, skey};
use crate::inline::binders;
use crate::jacobian::Wrt;
use crate::operator_refs::{
    adjoint_param_tag, is_ref, key_text, parse_shape_tag, ref_node, shape_tag, specialized,
    subst_names, used_params, with_layer, DefInfo, RefLayer, ShapeKey,
};
use crate::reductions::fresh;
use crate::stencil_nodes::{
    active_names, bound_ref, children, declared, index_names, interval_faq, is_ic, node_name,
    shifted, Bindings,
};
use crate::system::SysView;

type R<T> = Result<T, BandError>;
/// The distinct reads of the active names: canonical JSON → (read, name).
pub(crate) type Reads = BTreeMap<String, (Expr, String)>;

/// One array of sum terms: the parameter its reader reads it by, its value
/// (over the reader's own names) and its extents.
#[derive(Clone)]
struct SumTerm {
    param: String,
    value: Expr,
    ext: Vec<i64>,
}

/// An array definition with the terms of its sums read (`def`).
#[derive(Clone)]
pub(crate) struct Summed {
    def: String,
    terms: Vec<SumTerm>,
}

/// The most cells of an array of sum terms per cell of the arrays it reads.
const TERM_CELLS: i64 = 8;

/// The indices bound around an expression, outermost first, and those a
/// branch around it selects points by.
#[derive(Clone, Default)]
struct Around {
    names: Vec<String>,
    spec: HashMap<String, RangeSpec>,
    gated: HashSet<String>,
}

impl Around {
    fn within(&self, n: &ExpressionNode) -> Around {
        let bound = binders(n);
        let mut names: Vec<String> = n.output_idx.iter().flatten().cloned().collect();
        names.retain(|o| bound.contains(o));
        for b in &bound {
            if !names.contains(b) {
                names.push(b.clone());
            }
        }
        let mut spec = self.spec.clone();
        for b in &names {
            match n.ranges.as_ref().and_then(|r| r.get(b)) {
                Some(s) => spec.insert(b.clone(), s.clone()),
                None => spec.remove(b),
            };
        }
        let mut gated: HashSet<String> = self.gated.clone();
        gated.retain(|g| !names.contains(g));
        let mut all: Vec<String> = self.names.clone();
        all.retain(|n| !names.contains(n));
        all.extend(names);
        Around {
            names: all,
            spec,
            gated,
        }
    }

    /// The static range of index `n`.
    fn range(&self, n: &str, ctx: &Ctx) -> Option<(i64, i64)> {
        match self.spec.get(n)? {
            RangeSpec::Interval([lo, hi]) => Some((*lo, *hi)),
            RangeSpec::IndexSetRef { from, of: None } => ctx.index_sets.get(from).map(|n| (1, *n)),
            _ => None,
        }
    }
}

/// Where an array of sum terms goes: (value, extents, the definition it is
/// from) → the name it is read by.
type Make<'a> = dyn FnMut(Expr, Vec<i64>, Option<&str>) -> R<String> + 'a;

/// The walk of one array expression. `act`: the names that depend on a column.
struct Walk<'a> {
    l: &'a RefLayer,
    ctx: &'a Ctx,
    act: HashSet<String>,
    activity: RefCell<HashMap<WeakRef, bool>>,
}

fn reads_any(e: &Expr, act: &HashSet<String>) -> bool {
    free_vars(e).iter().any(|n| act.contains(n))
}

/// The distinct reads of the names `act` in scalar expression `e`, those
/// inside the definitions it references at the reference's arguments; `None`
/// when it reads one otherwise (a whole array).
fn term_reads(l: &RefLayer, e: &Expr, act: &HashSet<String>, out: &mut Reads) -> R<bool> {
    let n = match e {
        Expr::Variable(v) => {
            if act.contains(v) {
                out.insert(v.clone(), (e.clone(), v.clone()));
            }
            return Ok(true);
        }
        Expr::Operator(n) => n,
        _ => return Ok(true),
    };
    if let (true, Some(Expr::Variable(a))) = (n.op == "index", n.args.first()) {
        if act.contains(a) {
            out.insert(skey(e), (e.clone(), a.clone()));
        }
        for x in &n.args[1..] {
            if !term_reads(l, x, act, out)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if !is_ref(e) {
        for c in children(n) {
            if !term_reads(l, c, act, out)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let d = l.def(node_name(n))?;
    let empty = Bindings::new();
    let bs = n.bindings.as_ref().unwrap_or(&empty);
    let ps: HashSet<String> = (d.params.iter())
        .filter(|p| bs.get(*p).is_some_and(|b| reads_any(b, act)))
        .cloned()
        .collect();
    if ps.is_empty() {
        return Ok(true);
    }
    if d.rank > 0 {
        return Ok(false);
    }
    let mut sorted: Vec<&str> = ps.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    let key = format!("{}\0{}", d.name, sorted.join("\0"));
    let inner = match l.reads_memo(&key) {
        Some(x) => x,
        None => {
            let mut inner = Reads::new();
            let x = term_reads(l, &d.body, &ps, &mut inner)?.then(|| Rc::new(inner));
            l.set_reads_memo(key, x.clone());
            x
        }
    };
    let Some(inner) = inner else {
        return Ok(false);
    };
    for (r, p) in inner.values() {
        match (r, &bs[p]) {
            (Expr::Variable(_), b) => {
                if !term_reads(l, b, act, out)? {
                    return Ok(false);
                }
            }
            (_, Expr::Variable(a)) => {
                let y = subst_names(r, bs);
                out.insert(skey(&y), (y, a.clone()));
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// `n` with its body `x`; its operand list, a copy of what the body reads, is
/// dropped.
fn with_body(n: &ExpressionNode, x: Expr) -> Expr {
    let mut m = n.clone();
    m.args = Vec::new();
    m.expr = Some(Box::new(x));
    Expr::operator(m)
}

impl Walk<'_> {
    fn reads_act(&self, e: &Expr) -> bool {
        let Expr::Operator(n) = e else {
            return matches!(e, Expr::Variable(v) if self.act.contains(v));
        };
        let key = WeakRef::of(n);
        if let Some(&active) = self.activity.borrow().get(&key) {
            return active;
        }
        let active = if n.int_var.as_ref().is_some_and(|v| self.act.contains(v))
            || binders(n).iter().any(|v| self.act.contains(v))
        {
            reads_any(e, &self.act)
        } else {
            n.wrt.as_ref().is_some_and(|v| self.act.contains(v))
                || children(n).into_iter().any(|c| self.reads_act(c))
        };
        self.activity.borrow_mut().insert(key, active);
        active
    }

    /// Whether `n` is a `faq` that adds, without a filter or join.
    fn plain_sum(&self, n: &ExpressionNode) -> bool {
        n.op == "faq"
            && n.expr.is_some()
            && n.reduce.as_deref().unwrap_or("+") == "+"
            && n.semiring.as_deref().unwrap_or("sum_product") == "sum_product"
            && n.filter.is_none()
            && n.join.is_none()
    }

    /// The operand of `n` the part of the summand is in: `n` is linear in it,
    /// and it is the only one that reads a column.
    fn inner_operand(&self, n: &ExpressionNode) -> Option<usize> {
        let mut on = (0..n.args.len()).filter(|&k| self.reads_act(&n.args[k]));
        let k = on.next()?;
        let one = on.next().is_none();
        (one && (matches!(n.op.as_str(), "*" | "+" | "-") || n.op == "/" && k == 0)).then_some(k)
    }

    /// The part of summand `e` that reads a column and the indices around it:
    /// through products, quotients, signs, sums and nested `+` reductions.
    /// `put` writes `e` with the part replaced.
    fn sum_part(&self, e: &Expr, a: Around) -> (Expr, Around) {
        if let Expr::Operator(n) = e {
            if let Some(k) = self.inner_operand(n) {
                return self.sum_part(&n.args[k], a);
            }
            if self.nested_sum(n) {
                let b = a.within(n);
                return self.sum_part(n.expr.as_ref().expect("a sum's body"), b);
            }
        }
        (e.clone(), a)
    }

    fn put(&self, e: &Expr, read: Expr) -> Expr {
        if let Expr::Operator(n) = e {
            if let Some(k) = self.inner_operand(n) {
                let mut args = n.args.clone();
                args[k] = self.put(&n.args[k], read);
                return op(&n.op, args);
            }
            if self.nested_sum(n) {
                return with_body(n, self.put(n.expr.as_ref().expect("a sum's body"), read));
            }
        }
        read
    }

    fn nested_sum(&self, n: &ExpressionNode) -> bool {
        self.plain_sum(n) && n.output_idx.as_ref().is_none_or(Vec::is_empty)
    }

    /// The sum `n` with the array of its terms read, or `None` where the
    /// present form is kept (§9.3, the conditions).
    fn sum_terms(&self, n: &ExpressionNode, a: &Around, make: &mut Make) -> R<Option<Expr>> {
        if !self.plain_sum(n) {
            return Ok(None);
        }
        let body = n.expr.as_ref().expect("a sum's body");
        let (part, b) = self.sum_part(body, a.within(n));
        if !matches!(part, Expr::Operator(_)) {
            return Ok(None);
        }
        let fv = free_vars(&part);
        let idx: Vec<String> = (b.names.iter())
            .filter(|n| fv.contains(*n))
            .cloned()
            .collect();
        let inside = index_names(&part);
        if idx.is_empty()
            || idx
                .iter()
                .any(|i| b.gated.contains(i) || inside.contains(i))
        {
            return Ok(None);
        }
        let mut reads = Reads::new();
        if !term_reads(self.l, &part, &self.act, &mut reads)? || reads.len() < 2 {
            return Ok(None);
        }
        let size = |r: (i64, i64)| (r.1 - r.0 + 1).max(0);
        let Some(ranges) = (idx.iter())
            .map(|n| b.range(n, self.ctx))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let ext: Vec<i64> = ranges.iter().map(|&r| size(r)).collect();
        let cells: i64 = ext.iter().product();
        // the points the sum evaluates its terms at: at least those over the
        // indices nothing selects by
        let points: i64 = (b.names.iter())
            .filter(|n| !b.gated.contains(*n))
            .filter_map(|n| b.range(n, self.ctx))
            .map(size)
            .product();
        let r = reads.len() as i64;
        if cells == 0 || r * cells >= (r - 1) * points {
            return Ok(None);
        }
        let arrays: HashSet<&str> = reads.values().map(|(_, v)| v.as_str()).collect();
        let held: i64 = (arrays.iter())
            .map(|v| self.ctx.shapes.get(*v).map_or(1, |s| s.iter().product()))
            .sum();
        if cells > TERM_CELLS * held {
            return Ok(None);
        }
        let from_one: Bindings = (idx.iter().zip(&ranges))
            .filter(|(_, r)| r.0 != 1)
            .map(|(n, r)| (n.clone(), shifted(n, r.0 - 1)))
            .collect();
        let value = interval_faq(
            idx.clone(),
            &ext.iter().map(|&x| (1, x)).collect::<Vec<_>>(),
            subst_names(&part, &from_one),
        );
        let mut read = vec![Expr::Variable(make(value, ext, None)?)];
        read.extend(idx.iter().zip(&ranges).map(|(n, r)| shifted(n, 1 - r.0)));
        Ok(Some(with_body(n, self.put(body, op("index", read)))))
    }

    /// Share a broadcast reduction outside index binders and branches.
    fn lift_broadcasts(&self, e: &Expr, make: &mut Make) -> R<Expr> {
        let Expr::Operator(n) = e else {
            return Ok(e.clone());
        };
        match n.op.as_str() {
            "faq" if n.output_idx.as_ref().is_none_or(Vec::is_empty) && self.reads_act(e) => {
                Ok(Expr::Variable(make(e.clone(), Vec::new(), None)?))
            }
            "+" | "-" | "*" | "/" | "^" | "makearray" => {
                crate::bands::try_map_children(e, &mut |c| self.lift_broadcasts(c, make))
            }
            _ => Ok(e.clone()),
        }
    }

    /// `e` with the sums inside it written through their terms' arrays; a
    /// reference's arguments are left as they are.
    fn lift(&self, e: &Expr, a: &Around, make: &mut Make) -> R<Expr> {
        let Expr::Operator(n) = e else {
            return Ok(e.clone());
        };
        if !self.reads_act(e) {
            return Ok(e.clone());
        }
        if is_ref(e) {
            return Ok(self.lift_ref(e, a, make)?.unwrap_or_else(|| e.clone()));
        }
        if n.op == "faq" {
            if n.filter.is_some() || n.join.is_some() {
                return Ok(e.clone());
            }
            if let Some(x) = self.sum_terms(n, a, make)? {
                return Ok(x);
            }
            let Some(body) = &n.expr else {
                return Ok(e.clone());
            };
            return Ok(with_body(n, self.lift(body, &a.within(n), make)?));
        }
        if n.op == "ifelse" && n.args.len() == 3 {
            // The same lower corner must witness every enclosing branch.
            let mut corner = BTreeMap::new();
            for name in &a.names {
                let Some((lo, hi)) = a.range(name, self.ctx) else {
                    return Ok(e.clone());
                };
                if lo > hi {
                    return Ok(e.clone());
                }
                corner.insert(name.clone(), (lo, lo));
            }
            let Some(truth) = crate::clip::uniform(&n.args[0], &corner) else {
                return Ok(e.clone());
            };
            let mut b = a.clone();
            b.gated.extend(free_vars(&n.args[0]));
            let mut args = n.args.clone();
            let k = if truth { 1 } else { 2 };
            args[k] = self.lift(&n.args[k], &b, make)?;
            return Ok(op("ifelse", args));
        }
        let mut err = None;
        let out = map_children_shared(e, &mut |c| match self.lift(c, a, make) {
            Ok(x) => x,
            Err(x) => {
                err.get_or_insert(x);
                c.clone()
            }
        });
        err.map_or(Ok(out), Err)
    }

    fn lift_ref(&self, e: &Expr, a: &Around, make: &mut Make) -> R<Option<Expr>> {
        let n = ref_node(e).expect("a reference");
        let d = self.l.def(node_name(n))?;
        let fv = free_vars(e);
        if d.rank == 0 || a.names.iter().any(|x| fv.contains(x)) {
            return Ok(None);
        }
        let empty = Bindings::new();
        let bs = n.bindings.as_ref().unwrap_or(&empty);
        let act: Vec<String> = (d.params.iter())
            .filter(|p| bs.get(*p).is_some_and(|b| self.reads_act(b)))
            .cloned()
            .collect();
        if (act.iter()).any(|p| !matches!(bs[p], Expr::Variable(_)) || d.structural.contains(p)) {
            return Ok(None);
        }
        let sk = self.l.shapekey(&d, bs, self.ctx)?;
        let Some(w) = summed_def(self.l, &d, &sk, &act)? else {
            return Ok(None);
        };
        let mut b = bs.clone();
        for t in &w.terms {
            let nm = make(subst_names(&t.value, bs), t.ext.clone(), Some(&d.name))?;
            b.insert(t.param.clone(), Expr::Variable(nm));
        }
        Ok(Some(bound_ref(self.l, &*self.l.def(&w.def)?, &b)))
    }
}

/// Array definition `d` at binding shape `sk` with the sums of its body that
/// read the parameters `act` written through their terms' arrays, or `None`
/// when it has none. Registered once.
fn summed_def(l: &RefLayer, d: &DefInfo, sk: &ShapeKey, act: &[String]) -> R<Option<Summed>> {
    let key = format!("{}\0{}\0{}", d.name, key_text(sk), act.join("\0"));
    if let Some(x) = l.summed_memo(&key) {
        return Ok(x);
    }
    let x = build_summed_def(l, d, sk, act)?;
    l.set_summed_memo(key, x.clone());
    Ok(x)
}

fn build_summed_def(l: &RefLayer, d: &DefInfo, sk: &ShapeKey, act: &[String]) -> R<Option<Summed>> {
    let body = specialized(d, sk)?;
    let ps: Vec<String> = act.iter().map(|p| adjoint_param_tag(p)).collect();
    let tag = format!("{}@{}", ps.join(","), shape_tag(sk));
    let mut taken = index_names(&body);
    taken.extend(d.params.iter().cloned());
    let mut terms: Vec<SumTerm> = Vec::new();
    let mut made: HashMap<String, String> = HashMap::new();
    let mut own = 0;
    let mut make = |mut value: Expr, ext: Vec<i64>, from: Option<&str>| -> R<String> {
        if from.is_none() {
            own += 1;
            let name = format!("{}.terms{own}.{tag}", d.name);
            let ps = used_params(&value, &d.params);
            let what = format!(
                "the terms of a sum of {} that read {}",
                d.name,
                act.join(", ")
            );
            l.register_derived(&name, ps.clone(), value, &what)?;
            value = l.ref_expr(&name, &ps);
        }
        let key = skey(&value);
        if let Some(param) = made.get(&key) {
            return Ok(param.clone());
        }
        let param = fresh(&mut taken, &format!("_s{}", terms.len() + 1), "_");
        made.insert(key, param.clone());
        terms.push(SumTerm {
            param: param.clone(),
            value,
            ext,
        });
        Ok(param)
    };
    let mut ctx = l.def_ctx(sk);
    ctx.refs = crate::operator_refs::current_layer();
    let w = Walk {
        l,
        ctx: &ctx,
        activity: RefCell::default(),
        act: act.iter().cloned().collect(),
    };
    let out = w.lift(&body, &Around::default(), &mut make)?;
    if terms.is_empty() {
        return Ok(None);
    }
    let name = format!("{}.summed.{tag}", d.name);
    let mut ps = d.params.clone();
    ps.extend(terms.iter().map(|t| t.param.clone()));
    let what = format!("{} with the terms of its sums read", d.name);
    l.register_derived(&name, used_params(&out, &ps), out, &what)?;
    Ok(Some(Summed { def: name, terms }))
}

/// `<D>.summed.<p…>@<shape>` or `<D>.terms<k>.<p…>@<shape>`: (D, the
/// parameters' tags, shape).
fn summed_name(name: &str) -> Option<(&str, &str, &str)> {
    let mut end = name.len();
    while let Some(i) = name[..end].rfind('.').filter(|&i| i > 0) {
        end = i;
        let rest = &name[i + 1..];
        let after = match (rest.strip_prefix("summed."), rest.strip_prefix("terms")) {
            (Some(t), _) => Some(t),
            (_, Some(t)) => {
                let u = t.trim_start_matches(|c: char| c.is_ascii_digit());
                (u.len() < t.len()).then(|| u.strip_prefix('.')).flatten()
            }
            _ => None,
        };
        if let Some((ps, tag)) = after.and_then(|t| t.split_once('@')) {
            if !ps.is_empty() && !ps.contains('.') {
                return Some((&name[..i], ps, tag));
            }
        }
    }
    None
}

/// Write the definition a sum-terms name denotes again from the name alone;
/// whether `name` is one.
pub(crate) fn summed_from_name(l: &RefLayer, name: &str) -> R<bool> {
    let Some((base, ps, tag)) = summed_name(name) else {
        return Ok(false);
    };
    let d = l.def(base)?;
    let tags: Vec<&str> = ps.split(',').collect();
    let act: Vec<String> = (d.params.iter())
        .filter(|p| tags.contains(&adjoint_param_tag(p).as_str()))
        .cloned()
        .collect();
    if act.len() != tags.len() {
        return Ok(false);
    }
    summed_def(l, &d, &parse_shape_tag(&d, tag, name)?, &act)?;
    Ok(l.written(name).is_some())
}

/// `sv` with the sums of its equations written through their terms' arrays,
/// each one more observed; `None` when there is none.
pub(crate) fn sum_view<'a>(
    sv: &SysView<'a>,
    wrt: Wrt,
    targets: &[String],
    obs: &HashMap<String, Expr>,
    ctx: &Ctx,
    reverse: bool,
) -> R<Option<SysView<'a>>> {
    let mut act: HashSet<String> = (active_names(targets, obs).into_iter())
        .map(String::from)
        .collect();
    if wrt == Wrt::Forcing {
        act.retain(|n| !targets.contains(n));
    }
    let layer = sv
        .refs
        .clone()
        .unwrap_or_else(|| Rc::new(RefLayer::new(&IndexMap::new(), ctx.index_sets.clone())));
    with_layer(&Some(layer.clone()), || {
        let mut variables = sv.variables.clone();
        let mut index_sets = sv.index_sets.clone();
        let mut taken: HashSet<String> = variables.keys().cloned().collect();
        taken.extend(index_sets.keys().cloned());
        let mut equations: Vec<Equation> = sv.equations.to_vec();
        let mut extra: Vec<Equation> = Vec::new();
        let mut made: HashMap<String, String> = HashMap::new();
        let mut count: HashMap<String, usize> = HashMap::new();
        let w = Walk {
            l: &layer,
            ctx,
            act,
            activity: RefCell::default(),
        };
        for eq in equations.iter_mut().filter(|eq| !is_ic(eq)) {
            w.activity.borrow_mut().clear();
            let lhs = ser_expr(&eq.lhs);
            let subject = lhs_subject(&lhs).unwrap_or_default();
            let (scope, own) = subject.split_at(subject.rfind('.').map_or(0, |i| i + 1));
            let like = eq.clone();
            let mut make = |value: Expr, ext: Vec<i64>, from: Option<&str>| -> R<String> {
                let key = skey(&value);
                if let Some(nm) = made.get(&key) {
                    return Ok(nm.clone());
                }
                let word = |c: char| if c.is_ascii_alphanumeric() { c } else { '_' };
                let local: String = from.unwrap_or(own).chars().map(word).collect();
                let base = format!("{scope}{local}");
                let k = count.entry(base.clone()).or_insert(0);
                *k += 1;
                let nm = fresh(&mut taken, &format!("{base}_terms{k}"), "_");
                variables.insert(nm.clone(), declared(&mut index_sets, &ext)?);
                let mut x = like.clone();
                (x.lhs, x.rhs, x.comment) = (Expr::Variable(nm.clone()), value, None);
                extra.push(x);
                made.insert(key, nm.clone());
                Ok(nm)
            };
            if ctx.shapes.get(subject).is_some_and(|s| !s.is_empty()) {
                eq.rhs = w.lift_broadcasts(&eq.rhs, &mut make)?;
            }
            if reverse {
                eq.rhs = w.lift(&eq.rhs, &Around::default(), &mut make)?;
            }
        }
        if extra.is_empty() {
            return Ok(None);
        }
        equations.extend(extra);
        Ok(Some(SysView {
            variables,
            equations: Cow::Owned(equations),
            index_sets,
            domain: sv.domain,
            data_sources: sv.data_sources,
            refs: sv.refs.clone(),
            parameters: sv.parameters.clone(),
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::summed_name;

    #[test]
    fn names_parse() {
        let at = |n| summed_name(n);
        assert_eq!(at("a.b.terms2.q,r@4x4,3"), Some(("a.b", "q,r", "4x4,3")));
        assert_eq!(at("d.summed.q@6"), Some(("d", "q", "6")));
        assert_eq!(
            at("d.summed.q@6.terms1.q@6"),
            Some(("d.summed.q@6", "q", "6"))
        );
        assert_eq!(at("d.terms.q@6"), None);
        assert_eq!(at("d.swept@6"), None);
    }
}

//! The array-level band calculus (the reference's bands.jl).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::substitute;
use earthsci_ast::{Expr, ExpressionNode, RegionBound};

use crate::branches::{canon_lits, simp, SimpMemo};
use crate::clip::{
    box_intersection, clip_summands, clip_summands_plan, visible_regions, RIdx, SummandPlan,
};
use crate::hashcons::StructIndex;
use crate::helpers::{
    add, free_vars, is_zero, map_expr_children, mul, op, site_var, skey, OccIndex, Site, SiteScan,
};
use crate::inline::{all_names, binders, scaled_array_arg};
use crate::reductions::{
    check_window, conj, conj_list, conjuncts, index_only, one_hot, reduce_op, split_guard,
    window_weight,
};
use crate::rules::{drule_check, dscalar_in, DerivativeRuleError};
use crate::simplify_port::simplify_jl;

/// One rectangular region of a Jacobian block: the rows it covers
/// (`rows`, 1-based inclusive ranges, named by `ridx`), the column-index
/// expressions (`cidx`) and the coefficient expression (`coef`). `contracted`
/// lists extra column dimensions that accumulate (summed) at assembly.
/// `guard` is an exact point predicate (the entry's `where` field) over the
/// row and contracted index names, literals and `const` gathers: a point
/// contributes iff it holds. What a filtered faq node's non-rectangular
/// window (`gk < gke`) leaves after its box is split at affine breakpoints;
/// `None` for every rectangular band.
#[derive(Clone, Debug)]
pub struct Band {
    pub rows: Vec<(i64, i64)>,
    pub ridx: Vec<RIdx>,
    pub cidx: Vec<Expr>,
    pub coef: Expr,
    pub contracted: Vec<(String, i64, i64)>,
    pub guard: Option<Expr>,
    /// The relational join of the faq node the band was read off (spec
    /// §3.5): its clauses as serialized and the range of each of its index
    /// names that is a row or contracted name of the band (`{"from": set}`
    /// kept), in name order.
    pub join: Option<BandJoin>,
}

/// A band's join (spec §3.5): the node's `join` clauses and its ranges.
#[derive(Clone, Debug, PartialEq)]
pub struct BandJoin {
    pub clauses: Vec<serde_json::Value>,
    pub ranges: Vec<(String, serde_json::Value)>,
}

impl BandJoin {
    /// The index names the join reads.
    pub fn names(&self) -> Vec<String> {
        self.ranges.iter().map(|(n, _)| n.clone()).collect()
    }

    /// The joins of a band through two joined sums (bands.jl
    /// `_merge_joins`): every clause of both, which one product `faq`
    /// carries as a conjunction, and the range of each name either binds,
    /// in name order (a name both bind must have one range).
    pub fn merged(
        a: Option<&BandJoin>,
        b: Option<&BandJoin>,
    ) -> Result<Option<BandJoin>, BandError> {
        let (a, b) = match (a, b) {
            (None, x) | (x, None) => return Ok(x.cloned()),
            (Some(a), Some(b)) => (a, b),
        };
        let mut ranges: std::collections::BTreeMap<String, serde_json::Value> =
            std::collections::BTreeMap::new();
        for (k, v) in a.ranges.iter().chain(&b.ranges) {
            if let Some(old) = ranges.get(k) {
                if old != v {
                    return Err(BandError(format!(
                        "two joins bind the index `{k}` over different ranges"
                    )));
                }
            }
            ranges.insert(k.clone(), v.clone());
        }
        Ok(Some(BandJoin {
            clauses: a.clauses.iter().chain(&b.clauses).cloned().collect(),
            ranges: ranges.into_iter().collect(),
        }))
    }

    /// A key for grouping: equal joins, equal keys.
    pub fn key(&self) -> String {
        let r: serde_json::Map<String, serde_json::Value> = self.ranges.iter().cloned().collect();
        crate::helpers::stable_json(&serde_json::json!([self.clauses, r]))
    }

    /// The join with its index names renamed by `m` (old → new): range keys
    /// and every string of the clauses that is a renamed name.
    pub fn renamed(&self, m: &HashMap<String, String>) -> BandJoin {
        fn walk(v: &serde_json::Value, m: &HashMap<String, String>) -> serde_json::Value {
            match v {
                serde_json::Value::String(s) => {
                    serde_json::Value::String(m.get(s).cloned().unwrap_or_else(|| s.clone()))
                }
                serde_json::Value::Array(a) => {
                    serde_json::Value::Array(a.iter().map(|x| walk(x, m)).collect())
                }
                serde_json::Value::Object(o) => serde_json::Value::Object(
                    o.iter().map(|(k, x)| (k.clone(), walk(x, m))).collect(),
                ),
                x => x.clone(),
            }
        }
        BandJoin {
            clauses: self.clauses.iter().map(|c| walk(c, m)).collect(),
            ranges: self
                .ranges
                .iter()
                .map(|(n, r)| (m.get(n).cloned().unwrap_or_else(|| n.clone()), r.clone()))
                .collect(),
        }
    }
}

/// The bounds of a join range as serialized: `{"from": set}` over the set,
/// `[lo, hi]` as given.
pub(crate) fn join_range_bounds(v: &serde_json::Value, ctx: &Ctx) -> R<(i64, i64)> {
    if let Some(set) = v.get("from").and_then(|x| x.as_str()) {
        let n =
            ctx.index_sets.get(set).copied().ok_or_else(|| {
                BandError(format!("join range over an unknown index set `{set}`"))
            })?;
        return Ok((1, n));
    }
    match v.as_array().map(|a| a.as_slice()) {
        Some([lo, .., hi]) => Ok((lo.as_i64().unwrap_or(1), hi.as_i64().unwrap_or(0))),
        _ => Err(BandError(format!("an unreadable join range {v}"))),
    }
}

/// A joined band's names take their join ranges in place of the band's box
/// (`ranges`, name → JSON range), which must be that whole range (§3.5).
pub(crate) fn join_ranges_into(
    ranges: &mut serde_json::Map<String, serde_json::Value>,
    b: &Band,
    ctx: Option<&Ctx>,
) -> R<()> {
    let Some(j) = &b.join else { return Ok(()) };
    for (n, spec) in &j.ranges {
        let cur = ranges
            .get(n)
            .cloned()
            .ok_or_else(|| BandError(format!("a join reads `{n}`, no index name of its band")))?;
        if let Some(ctx) = ctx {
            let a = cur.as_array().cloned().unwrap_or_default();
            let box_ = (
                a[0].as_i64().unwrap_or(0),
                a[a.len() - 1].as_i64().unwrap_or(0),
            );
            if box_ != join_range_bounds(spec, ctx)? {
                return Err(BandError(format!(
                    "a joined band narrower than its join's index set on `{n}` is not supported"
                )));
            }
        }
        ranges.insert(n.clone(), spec.clone());
    }
    Ok(())
}

/// The names a band's join reads (none without a join).
pub(crate) fn join_names(b: &Band) -> Vec<String> {
    b.join.as_ref().map(|j| j.names()).unwrap_or_default()
}

/// The join of faq node `n` as a band carries it, `None` without one.
pub(crate) fn node_join(n: &ExpressionNode) -> Option<BandJoin> {
    n.join.as_ref()?;
    let d = crate::helpers::ser_expr(&Expr::operator(n.clone()));
    // every number a join clause holds is a float (`eps`): written as one,
    // as the reference writes it
    fn floats(v: &serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Number(x) => serde_json::json!(x.as_f64().unwrap_or(0.0)),
            serde_json::Value::Array(a) => serde_json::Value::Array(a.iter().map(floats).collect()),
            serde_json::Value::Object(o) => {
                serde_json::Value::Object(o.iter().map(|(k, x)| (k.clone(), floats(x))).collect())
            }
            x => x.clone(),
        }
    }
    let clauses: Vec<serde_json::Value> = d["join"]
        .as_array()
        .map(|a| a.iter().map(floats).collect())
        .unwrap_or_default();
    let mut ranges: Vec<(String, serde_json::Value)> = d["ranges"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    ranges.sort_by(|a, b| a.0.cmp(&b.0));
    Some(BandJoin { clauses, ranges })
}

#[derive(Clone, Debug, Default)]
pub struct Ctx {
    pub index_sets: HashMap<String, i64>,
    pub shapes: HashMap<String, Vec<i64>>,
    pub params: HashSet<String>,
    /// The system's operator-reference layer (operator_refs.rs), `None`
    /// without definitions.
    pub refs: Option<std::rc::Rc<crate::operator_refs::RefLayer>>,
    /// The first index value of each array whose cells do not start at 1
    /// (the placeholder of an array reference whose body is a `faq` over a
    /// shifted range).
    pub origins: HashMap<String, Vec<i64>>,
    /// The index-set names of each array variable declared over named index
    /// sets, by which an elementwise observed read at a cell aligns its
    /// operands (esm-spec §4.3.4).
    pub axes: HashMap<String, Vec<String>>,
}

/// An expression has a form the band calculus cannot differentiate (for
/// example a joined `faq` node, the `bool_and_or` semiring, or a `max` over
/// two contracted indices).
#[derive(Debug)]
pub struct BandError(pub String);

impl std::fmt::Display for BandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BandError: {}", self.0)
    }
}
impl std::error::Error for BandError {}

impl From<DerivativeRuleError> for BandError {
    fn from(e: DerivativeRuleError) -> Self {
        BandError(e.0)
    }
}

type R<T> = Result<T, BandError>;

pub fn range_of(r: &RangeSpec, ctx: &Ctx) -> R<(i64, i64)> {
    match r {
        RangeSpec::Interval([lo, hi]) => Ok((*lo, *hi)),
        RangeSpec::Strided([lo, _, hi]) => Ok((*lo, *hi)),
        RangeSpec::IndexSetRef { from, .. } => ctx
            .index_sets
            .get(from)
            .map(|n| (1, *n))
            .ok_or_else(|| BandError(format!("unknown index set `{from}`"))),
        #[allow(unreachable_patterns)]
        _ => Err(BandError("unsupported range spec".into())),
    }
}

pub fn is_array(ctx: &Ctx, name: &str) -> bool {
    ctx.shapes.contains_key(name)
}

/// All distinct sites of `v` in `e` (bands.jl `sites_of`). A faq node's
/// `args` is its operand list (esm-spec §4.3.1), a serializer's copy of the
/// arrays its `expr` reads: it reads nothing itself, so it holds no site
/// (spec §3.5).
fn sites_of(e: &Expr, v: &str, acc: &mut BTreeMap<String, Site>) {
    match e {
        Expr::Variable(n) if n == v => {
            let s = Site::of(e);
            acc.insert(s.key.clone(), s);
        }
        Expr::Operator(n)
            if n.op == "index" && matches!(n.args.first(), Some(Expr::Variable(t)) if t == v) =>
        {
            let s = Site::of(e);
            acc.insert(s.key.clone(), s);
        }
        Expr::Operator(n) if n.op == "faq" && !n.args.is_empty() => {
            let body = ExpressionNode {
                args: vec![],
                ..(**n).clone()
            };
            sites_of(&Expr::operator(body), v, acc);
        }
        Expr::Operator(n) => n.for_each_child(&mut |c: &Expr| sites_of(c, v, acc)),
        _ => {}
    }
}

pub fn sorted_sites(e: &Expr, v: &str) -> Vec<Site> {
    let mut acc = BTreeMap::new();
    sites_of(e, v, &mut acc);
    acc.into_values().collect()
}

pub fn is_array_expr(e: &Expr, ctx: &Ctx) -> bool {
    match e {
        Expr::Variable(n) => is_array(ctx, n),
        Expr::Operator(n) => {
            if matches!(
                n.op.as_str(),
                "faq" | "makearray" | "broadcast" | "reshape" | "transpose" | "concat"
            ) {
                return true;
            }
            if n.op == "index" {
                return false;
            }
            if crate::operator_refs::is_ref(e) {
                return crate::operator_refs::is_array_ref(e, &|x| is_array_expr(x, ctx));
            }
            n.args.iter().any(|x| is_array_expr(x, ctx))
        }
        _ => false,
    }
}

/// Per body: for each site of `v` under a nested scalar faq sum, the
/// indices the sums ENCLOSING it bind (bands.jl `_nested_sums`): site key →
/// name → range, or `None` (ambiguous) for a name also bound by `outer`,
/// bound twice on the way down, or over different ranges at different
/// occurrences. Position-aware: a sum elsewhere in the body does not affect
/// a site outside it.
/// Each site under a sum also keeps the filters of the sums around it
/// (`filters`): the same list at every such occurrence, or `None` (mixed) —
/// compared by keys taken once per filter (`fkeys`), so an occurrence costs
/// no re-serialization of its filters.
#[derive(Default)]
pub(crate) struct Nested {
    ranges: HashMap<String, HashMap<String, Option<RangeSpec>>>,
    filters: HashMap<String, Option<Vec<Expr>>>,
    fkeys: HashMap<String, Vec<String>>,
}

/// The filters of the sums enclosing a walk position, with their keys.
#[derive(Default)]
struct FilterStack {
    exprs: Vec<Expr>,
    keys: Vec<String>,
}

pub(crate) fn nested_sums(e: &Expr, v: &str, outer: &[String]) -> Nested {
    let mut acc = Nested::default();
    nested_walk(
        e,
        v,
        outer,
        &mut Vec::new(),
        &mut FilterStack::default(),
        &mut acc,
    );
    acc
}

fn nested_walk(
    e: &Expr,
    v: &str,
    outer: &[String],
    stack: &mut Vec<(String, RangeSpec)>,
    fstack: &mut FilterStack,
    acc: &mut Nested,
) {
    if site_var(e) == Some(v) {
        if stack.is_empty() {
            return;
        }
        let key = Site::of(e).key;
        match acc.filters.get_mut(&key) {
            None => {
                acc.filters.insert(key.clone(), Some(fstack.exprs.clone()));
                acc.fkeys.insert(key.clone(), fstack.keys.clone());
            }
            Some(f) => {
                if f.is_some() && acc.fkeys[&key] != fstack.keys {
                    *f = None;
                }
            }
        }
        let d = acc.ranges.entry(key).or_default();
        let mut seen: HashSet<&String> = HashSet::new();
        for (nm, r) in stack.iter() {
            let amb = outer.contains(nm)
                || seen.contains(nm)
                || d.get(nm).is_some_and(|prev| prev.as_ref() != Some(r));
            d.insert(nm.clone(), if amb { None } else { Some(r.clone()) });
            seen.insert(nm);
        }
        return;
    }
    let Expr::Operator(n) = e else { return };
    let depth = stack.len();
    let fdepth = fstack.exprs.len();
    if n.op == "faq" && n.output_idx.as_ref().is_none_or(|o| o.is_empty()) {
        if let Some(rs) = &n.ranges {
            let mut ks: Vec<&String> = rs.keys().collect();
            ks.sort();
            for k in ks {
                stack.push((k.clone(), rs[k].clone()));
            }
            if let Some(f) = &n.filter {
                fstack.keys.push(skey(f));
                fstack.exprs.push((**f).clone());
            }
        }
    }
    n.for_each_child(&mut |c: &Expr| nested_walk(c, v, outer, stack, fstack, acc));
    stack.truncate(depth);
    fstack.exprs.truncate(fdepth);
    fstack.keys.truncate(fdepth);
}

/// Substitution that does not descend into a faq for the names it binds.
pub(crate) fn subst_free(e: &Expr, m: &HashMap<String, Expr>) -> Expr {
    subst_band_expr(e, m, true)
}

/// Every operator in an interned expression is visited once per substitution
/// scope. A shadowing faq starts a separate memo for its reduced map.
fn subst_band_expr(e: &Expr, m: &HashMap<String, Expr>, scoped: bool) -> Expr {
    if m.is_empty() {
        return e.clone();
    }
    subst_band_expr_in(e, m, scoped, &mut HashMap::new())
}

fn subst_band_expr_in(
    e: &Expr,
    m: &HashMap<String, Expr>,
    scoped: bool,
    memo: &mut HashMap<*const ExpressionNode, Expr>,
) -> Expr {
    match e {
        Expr::Variable(nm) => m.get(nm).cloned().unwrap_or_else(|| e.clone()),
        Expr::Operator(n) => {
            // The input expression stays alive for the lifetime of this memo.
            let key = std::sync::Arc::as_ptr(n);
            if let Some(out) = memo.get(&key) {
                return out.clone();
            }
            if scoped && n.op == "faq" {
                let bound = binders(n);
                if m.keys().any(|k| bound.contains(k)) {
                    let m2: HashMap<String, Expr> = m
                        .iter()
                        .filter(|(k, _)| !bound.contains(k))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    let out = subst_band_expr(e, &m2, scoped);
                    memo.insert(key, out.clone());
                    return out;
                }
            }
            let out = crate::hashcons::map_children_shared(e, &mut |x| {
                subst_band_expr_in(x, m, scoped, memo)
            });
            memo.insert(key, out.clone());
            out
        }
        _ => e.clone(),
    }
}

/// A site under a nested sum whose column reads the sum's index: that index
/// becomes a CONTRACTED column dimension of the band, renamed apart in
/// `cidx` and in the coefficient's free occurrences (bands.jl
/// `_lift_nested`). The sums' index-only filter conjuncts over a lifted
/// name become the band's guard ([`nested_guard`]). `nested` and the lazily
/// filled `taken` (the body's names) are per body, not per site.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn lift_nested(
    nested: &Nested,
    s: &Site,
    body: &Expr,
    cidx: Vec<Expr>,
    coef: Expr,
    ctx: &Ctx,
    outer: &[String],
    taken: &mut Option<HashSet<String>>,
) -> R<Lifted> {
    let Some(d) = nested.ranges.get(&s.key) else {
        return Ok((cidx, coef, vec![], None));
    };
    let mut read: HashSet<String> = HashSet::new();
    for c in &cidx {
        read.extend(free_vars(c));
    }
    let mut names: Vec<&String> = d.keys().filter(|n| read.contains(*n)).collect();
    if names.is_empty() {
        return Ok((cidx, coef, vec![], None));
    }
    names.sort();
    let taken = taken.get_or_insert_with(|| {
        let mut t: HashSet<String> = outer.iter().cloned().collect();
        all_names(body, &mut t);
        t
    });
    let mut ren: HashMap<String, Expr> = HashMap::new();
    let mut chosen: HashSet<String> = HashSet::new();
    let mut extra = Vec::new();
    for &nm in &names {
        let Some(r) = &d[nm] else {
            return Err(BandError(format!(
                "a column reads `{nm}`, which the sums around it bind \
                 ambiguously (shadowing an enclosing index, or over two \
                 different ranges)"
            )));
        };
        let mut f = format!("{nm}_j");
        while taken.contains(&f) || chosen.contains(&f) {
            f.push_str("_j");
        }
        chosen.insert(f.clone());
        let (lo, hi) = range_of(r, ctx)?;
        ren.insert(nm.clone(), Expr::Variable(f.clone()));
        extra.push((f, lo, hi));
    }
    let lifted: Vec<String> = names.into_iter().cloned().collect();
    let guard = match nested.filters.get(&s.key) {
        Some(Some(fs)) => nested_guard(fs, d, &lifted, outer, &ren),
        _ => None,
    };
    let cidx = cidx.iter().map(|c| substitute(c, &ren)).collect();
    Ok((cidx, subst_free(&coef, &ren), extra, guard))
}

/// [`lift_nested`]'s result: column indices, coefficient, the lifted
/// contracted dimensions and the guard.
pub(crate) type Lifted = (Vec<Expr>, Expr, Vec<(String, i64, i64)>, Option<Expr>);

/// The index-only conjuncts of the filters around a site that read a lifted
/// name — and no name a sum around it still binds — renamed like the
/// column: the band's guard (bands.jl `_nested_guard`). The coefficient
/// keeps them too (as the remaining sum's filter, or as an `ifelse` once
/// every bound name is lifted), so the guard only makes the pattern exact;
/// a site under different filters at different occurrences gets none.
fn nested_guard(
    filters: &[Expr],
    d: &HashMap<String, Option<RangeSpec>>,
    lifted: &[String],
    outer: &[String],
    ren: &HashMap<String, Expr>,
) -> Option<Expr> {
    let ok: HashSet<&String> = outer.iter().chain(lifted.iter()).collect();
    let mut gs = Vec::new();
    for f in filters {
        for c in conjuncts(f) {
            let fv = free_vars(&c);
            if !lifted.iter().any(|n| fv.contains(n)) {
                continue;
            }
            if !fv.iter().all(|n| ok.contains(n)) {
                continue;
            }
            if fv.iter().any(|n| d.contains_key(n) && !lifted.contains(n)) {
                continue;
            }
            gs.push(substitute(&c, ren));
        }
    }
    conj_list(gs)
}

pub(crate) fn site_cidx(s: &Site) -> Vec<Expr> {
    match &s.expr {
        Expr::Operator(n) => n.args[1..].to_vec(),
        _ => Vec::new(),
    }
}

pub fn bands(rhs: &Expr, v: &str, ctx: &Ctx, shape_u: &[i64]) -> R<Vec<Band>> {
    bands_in(rhs, v, ctx, shape_u, true)
}

/// The coefficient every band of the structure-only mode (`co = false`,
/// spec §2.1) carries in place of its derivative: everything that builds a
/// band's structural fields (clipping, sites, nested-sum and one-hot
/// lifting) runs unchanged, no derivative is taken and none is dropped, and
/// bands then merge on structure alone. The placeholder never leaves the
/// crate: [`crate::jacobian::jacobian_structure_view`] returns
/// [`crate::jacobian::StructureEntry`]s, which have no coefficient.
pub(crate) fn placeholder() -> Expr {
    Expr::Integer(1)
}

/// A site's derivative and whether it may be nonzero. The structure-only
/// mode takes no derivative, but refuses what the full mode refuses:
/// [`drule_check`] fails with the [`DerivativeRuleError`] `dscalar_in` would,
/// and says whether the derivative is a literal 0 (on which the full mode
/// skips its window check).
fn site_deriv(co: bool, e: &Expr, s: &Site, occ: &RefCell<OccIndex>) -> R<(Expr, bool)> {
    let sc = SiteScan::new(occ, s);
    if !co {
        return Ok((placeholder(), drule_check(e, s, &sc)?));
    }
    let d = dscalar_in(e, s, &sc)?;
    let nz = !is_zero(&d);
    Ok((d, nz))
}

/// [`bands`], or with `co = false` the structure-only bands (spec §2.1),
/// each with the placeholder coefficient.
pub(crate) fn bands_in(rhs: &Expr, v: &str, ctx: &Ctx, shape_u: &[i64], co: bool) -> R<Vec<Band>> {
    let mut out = Vec::new();
    if shape_u.is_empty() {
        let nested = nested_sums(rhs, v, &[]);
        let mut taken = None;
        let occ = RefCell::new(OccIndex::new(v));
        let mut sm = SimpMemo::default();
        for s in sorted_sites(rhs, v) {
            let (cidx, d, extra, g) = lift_nested(
                &nested,
                &s,
                rhs,
                site_cidx(&s),
                site_deriv(co, rhs, &s, &occ)?.0,
                ctx,
                &[],
                &mut taken,
            )?;
            let coef = if co { sm.simp(&d) } else { d };
            if is_zero(&coef) {
                continue;
            }
            push_band(&mut out, vec![], vec![], cidx, coef, extra, g, v, ctx, None)?;
        }
        return Ok(out);
    }
    bands_array(&mut out, rhs, v, ctx, shape_u, &[Expr::Integer(1)], co)?;
    Ok(out)
}

/// Push one band, its value-reading column dimensions made one-hot first
/// (bands.jl `_push_band!`).
#[allow(clippy::too_many_arguments)]
fn push_band(
    out: &mut Vec<Band>,
    rows: Vec<(i64, i64)>,
    ridx: Vec<RIdx>,
    cidx: Vec<Expr>,
    coef: Expr,
    contracted: Vec<(String, i64, i64)>,
    guard: Option<Expr>,
    v: &str,
    ctx: &Ctx,
    join: Option<BandJoin>,
) -> R<()> {
    let (cidx, coef, contracted) = one_hot(cidx, coef, contracted, &ridx, v, ctx)?;
    out.push(Band {
        rows,
        ridx,
        cidx,
        coef,
        contracted,
        guard,
        join,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scalar_bands(
    out: &mut Vec<Band>,
    e: &Expr,
    v: &str,
    ctx: &Ctx,
    rows: &[(i64, i64)],
    ridx: &[RIdx],
    scale: &[Expr],
    co: bool,
) -> R<()> {
    let outer: Vec<String> = ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(nm) => Some(nm.clone()),
            _ => None,
        })
        .collect();
    // One occurrence index and one coefficient memo for every region.
    let occ = RefCell::new(OccIndex::new(v));
    let mut sm = SimpMemo::default();
    for (rows2, body) in clip_summands(e, ridx, rows) {
        let nested = nested_sums(&body, v, &outer);
        let mut taken = None;
        for s in sorted_sites(&body, v) {
            let (cidx, d, extra, g) = lift_nested(
                &nested,
                &s,
                &body,
                site_cidx(&s),
                site_deriv(co, &body, &s, &occ)?.0,
                ctx,
                &outer,
                &mut taken,
            )?;
            let coef = if co {
                let mut fac = vec![d];
                fac.extend(scale.iter().cloned());
                sm.simp(&mul(fac))
            } else {
                d
            };
            if is_zero(&coef) {
                continue;
            }
            push_band(
                out,
                rows2.clone(),
                ridx.to_vec(),
                cidx,
                coef,
                extra,
                g,
                v,
                ctx,
                None,
            )?;
        }
    }
    Ok(())
}

fn row_names(shape_u: &[i64]) -> Vec<RIdx> {
    (1..=shape_u.len())
        .map(|k| RIdx::Name(format!("_r{k}")))
        .collect()
}

/// A scalar term `e` of an array-level expression, the same value in every
/// cell (spec §3.5): each of its sites is one band over the whole of
/// `shape_u` whose column reads no row index, a scalar's `cidx` being empty.
fn broadcast_bands(
    out: &mut Vec<Band>,
    e: &Expr,
    v: &str,
    ctx: &Ctx,
    shape_u: &[i64],
    scale: &[Expr],
    co: bool,
) -> R<()> {
    let rows: Vec<(i64, i64)> = shape_u.iter().map(|n| (1, *n)).collect();
    let names: Vec<RIdx> = cell_names(e, shape_u, scale)
        .into_iter()
        .map(RIdx::Name)
        .collect();
    scalar_bands(out, e, v, ctx, &rows, &names, scale, co)
}

fn bands_array(
    out: &mut Vec<Band>,
    e: &Expr,
    v: &str,
    ctx: &Ctx,
    shape_u: &[i64],
    scale: &[Expr],
    co: bool,
) -> R<()> {
    if let Expr::Variable(name) = e {
        if name != v {
            return Ok(());
        }
        if !is_array_expr(e, ctx) {
            return broadcast_bands(out, e, v, ctx, shape_u, scale, co);
        }
        let names = row_names(shape_u);
        let org = ctx.origins.get(name);
        out.push(Band {
            rows: shape_u
                .iter()
                .enumerate()
                .map(|(k, n)| {
                    let o = org.map_or(1, |o| o[k]);
                    (o, o + n - 1)
                })
                .collect(),
            ridx: names.clone(),
            cidx: names
                .iter()
                .map(|r| match r {
                    RIdx::Name(n) => Expr::Variable(n.clone()),
                    RIdx::Fixed(i) => Expr::Integer(*i),
                })
                .collect(),
            coef: if co {
                mul(scale.to_vec())
            } else {
                placeholder()
            },
            contracted: vec![],
            guard: None,
            join: None,
        });
        return Ok(());
    }
    let Expr::Operator(n) = e else { return Ok(()) };
    match n.op.as_str() {
        "+" => {
            for x in &n.args {
                bands_array(out, x, v, ctx, shape_u, scale, co)?;
            }
        }
        "-" if n.args.len() == 1 => {
            let mut sc = scale.to_vec();
            sc.push(Expr::Integer(-1));
            bands_array(out, &n.args[0], v, ctx, shape_u, &sc, co)?;
        }
        "-" => {
            bands_array(out, &n.args[0], v, ctx, shape_u, scale, co)?;
            let mut sc = scale.to_vec();
            sc.push(Expr::Integer(-1));
            bands_array(out, &n.args[1], v, ctx, shape_u, &sc, co)?;
        }
        "neg" => {
            let mut sc = scale.to_vec();
            sc.push(Expr::Integer(-1));
            bands_array(out, &n.args[0], v, ctx, shape_u, &sc, co)?;
        }
        "*" => {
            let arr: Vec<&Expr> = n.args.iter().filter(|x| is_array_expr(x, ctx)).collect();
            if arr.is_empty() {
                return broadcast_bands(out, e, v, ctx, shape_u, scale, co);
            }
            if let [array] = arr.as_slice() {
                let sc = n.args.iter().filter(|x| !is_array_expr(x, ctx));
                if !sc.clone().any(|x| crate::helpers::occurs_var(x, v)) {
                    let mut sc2 = scale.to_vec();
                    sc2.extend(sc.cloned());
                    return bands_array(out, array, v, ctx, shape_u, &sc2, co);
                }
            }
            bands_array(
                out,
                &cells(e, ctx, shape_u, scale)?,
                v,
                ctx,
                shape_u,
                scale,
                co,
            )?;
        }
        "/" if !is_array_expr(&n.args[1], ctx) && !crate::helpers::occurs_var(&n.args[1], v) => {
            let mut sc = scale.to_vec();
            sc.push(op("/", vec![Expr::Integer(1), n.args[1].clone()]));
            bands_array(out, &n.args[0], v, ctx, shape_u, &sc, co)?;
        }
        "makearray" => bands_makearray(out, n, v, ctx, scale, co)?,
        "faq" => bands_faq(out, n, v, ctx, shape_u, scale, co)?,
        "index" => {
            let names = row_names(shape_u);
            let rows: Vec<(i64, i64)> = shape_u.iter().map(|x| (1, *x)).collect();
            scalar_bands(out, e, v, ctx, &rows, &names, scale, co)?;
        }
        "ifelse"
            if n.args.len() == 3
                && is_array_expr(e, ctx)
                && !is_array_expr(&n.args[0], ctx)
                && !pushable(e, ctx) =>
        {
            bands_ifelse(out, n, v, ctx, shape_u, scale, co)?;
        }
        _ => {
            if is_array_expr(e, ctx) {
                // generic elementwise op over whole arrays: read per cell
                bands_array(
                    out,
                    &cells(e, ctx, shape_u, scale)?,
                    v,
                    ctx,
                    shape_u,
                    scale,
                    co,
                )?;
            } else {
                let names = row_names(shape_u);
                let rows: Vec<(i64, i64)> = shape_u.iter().map(|x| (1, *x)).collect();
                scalar_bands(out, e, v, ctx, &rows, &names, scale, co)?;
            }
        }
    }
    Ok(())
}

/// The elementwise array expression `e` read per cell (bands.jl `_cells`):
/// the `faq` over the row variable's cells (`_r1…`) of `e` with the index
/// pushed inward.
fn cells(e: &Expr, ctx: &Ctx, shape_u: &[i64], scale: &[Expr]) -> R<Expr> {
    let names = cell_names(e, shape_u, scale);
    let idx: Vec<Expr> = names.iter().cloned().map(Expr::Variable).collect();
    let body = push_index(e, &idx, ctx, &|_| Ok(None))?;
    Ok(cell_faq(body, &names, shape_u))
}

// These indices bind both the cell expression and its eventual coefficient.
fn cell_names(e: &Expr, shape_u: &[i64], scale: &[Expr]) -> Vec<String> {
    let mut taken = HashSet::new();
    all_names(e, &mut taken);
    for x in scale {
        all_names(x, &mut taken);
    }
    (1..=shape_u.len())
        .map(|k| {
            let mut name = format!("_r{k}");
            while taken.contains(&name) {
                name.push('_');
            }
            name
        })
        .collect()
}

fn cell_faq(body: Expr, names: &[String], shape_u: &[i64]) -> Expr {
    let ranges = names
        .iter()
        .zip(shape_u)
        .map(|(name, extent)| (name.clone(), RangeSpec::Interval([1, *extent])))
        .collect();
    Expr::operator(ExpressionNode {
        op: "faq".into(),
        output_idx: Some(names.to_vec()),
        expr: Some(Box::new(body)),
        ranges: Some(ranges),
        ..Default::default()
    })
}

/// An array-level `ifelse(c, a, b)` with a scalar condition that cannot be
/// read per cell (bands.jl `_bands_ifelse!`, spec §3.5: a branch holds a
/// `makearray` or `faq`). It selects a whole array, so each branch bands as
/// itself: at array level, or per cell ([`cells`]) where the array-level
/// calculus refuses an elementwise branch, or broadcast where the branch
/// is a scalar. Each of its bands is gated by the
/// condition as the scalar rule `ifelse(c, d[a], d[b])` gates it:
/// `ifelse(c, coef, 0)` for `a`'s, `ifelse(c, 0, coef)` for `b`'s. The
/// condition carries no derivative; its reads are structural, the sites of
/// `ifelse(c, 0, 0)` broadcast over the rows (a band in the structure-only
/// mode, a zero dropped in the full one).
fn bands_ifelse(
    out: &mut Vec<Band>,
    n: &ExpressionNode,
    v: &str,
    ctx: &Ctx,
    shape_u: &[i64],
    scale: &[Expr],
    co: bool,
) -> R<()> {
    let c = &n.args[0];
    let names = row_names(shape_u);
    let rows: Vec<(i64, i64)> = shape_u.iter().map(|x| (1, *x)).collect();
    for (k, x) in [(1, &n.args[1]), (2, &n.args[2])] {
        let mut sub = Vec::new();
        if !is_array_expr(x, ctx) {
            scalar_bands(&mut sub, x, v, ctx, &rows, &names, scale, co)?;
        } else if pushable(x, ctx) {
            if bands_array(&mut sub, x, v, ctx, shape_u, scale, co).is_err() {
                sub.clear();
                let mut avoid = scale.to_vec();
                avoid.push(c.clone());
                bands_array(
                    &mut sub,
                    &cells(x, ctx, shape_u, &avoid)?,
                    v,
                    ctx,
                    shape_u,
                    scale,
                    co,
                )?;
            }
        } else {
            bands_array(&mut sub, x, v, ctx, shape_u, scale, co)?;
        }
        for mut b in sub {
            if co {
                let g = if k == 1 {
                    op("ifelse", vec![c.clone(), b.coef.clone(), Expr::Integer(0)])
                } else {
                    op("ifelse", vec![c.clone(), Expr::Integer(0), b.coef.clone()])
                };
                let coef = simp(&g);
                if is_zero(&coef) {
                    continue;
                }
                b.coef = coef;
            }
            out.push(b);
        }
    }
    if crate::helpers::occurs_var(c, v) {
        let g = op(
            "ifelse",
            vec![c.clone(), Expr::Integer(0), Expr::Integer(0)],
        );
        scalar_bands(out, &g, v, ctx, &rows, &names, scale, co)?;
    }
    Ok(())
}

/// A faq node at array level (bands.jl `_bands_faq!`). Each site of its body
/// differentiates as a term of the node's reduction over its window
/// (reductions.rs): the derivative is weighted per term ([`window_weight`]),
/// and the filter's index-only conjuncts split the band box
/// ([`split_guard`]) while its value-dependent conjuncts gate the
/// coefficient. Per box piece, a site whose column reads no contracted name
/// yields one band whose coefficient sums the weighted derivative over the
/// piece's contraction (filtered by the residual guard's contracted
/// conjuncts; its row-only conjuncts guard the band); a gathered column
/// yields a band with contracted dimensions and the whole residual guard.
fn bands_faq(
    out: &mut Vec<Band>,
    n: &ExpressionNode,
    v: &str,
    ctx: &Ctx,
    shape_u: &[i64],
    scale: &[Expr],
    co: bool,
) -> R<()> {
    let eoidx: Vec<String> = n.output_idx.clone().unwrap_or_default();
    if eoidx.is_empty() && !shape_u.is_empty() {
        // a scalar sum, the same value in every cell: its bands on every row
        let names = cell_names(&Expr::Operator(n.clone().into()), shape_u, scale);
        let mut sub = Vec::new();
        bands_faq_named(&mut sub, n, eoidx, v, ctx, &[], scale, co)?;
        for mut b in sub {
            b.rows = shape_u.iter().map(|s| (1, *s)).collect();
            b.ridx = names.iter().cloned().map(RIdx::Name).collect();
            out.push(b);
        }
        return Ok(());
    }
    let single = singleton_dims(&eoidx)?;
    if !single.iter().any(|&s| s) {
        return bands_faq_named(out, n, eoidx, v, ctx, shape_u, scale, co);
    }
    // A singleton `1` entry (esm-spec §4.3.1) is a dimension of extent one
    // that no index names: the body is the same at its one position. The
    // bands are those of the named dimensions, each pinned to row 1 on
    // every singleton dimension.
    let named: Vec<String> = eoidx
        .iter()
        .zip(&single)
        .filter(|(_, &s)| !s)
        .map(|(x, _)| x.clone())
        .collect();
    let shape_n: Vec<i64> = shape_u
        .iter()
        .zip(&single)
        .filter(|(_, &s)| !s)
        .map(|(x, _)| *x)
        .collect();
    let mut sub = Vec::new();
    bands_faq_named(&mut sub, n, named, v, ctx, &shape_n, scale, co)?;
    for mut b in sub {
        let (mut rows, mut ridx) = (Vec::new(), Vec::new());
        let (mut r, mut ri) = (b.rows.into_iter(), b.ridx.into_iter());
        for &s in &single {
            if s {
                rows.push((1, 1));
                ridx.push(RIdx::Fixed(1));
            } else {
                rows.push(r.next().expect("a row range per named dimension"));
                ridx.push(ri.next().expect("a row index per named dimension"));
            }
        }
        b.rows = rows;
        b.ridx = ridx;
        out.push(b);
    }
    Ok(())
}

/// Which `output_idx` entries are the singleton literal `1` (esm-spec
/// §4.3.1: an entry is an index name or that literal; earthsci-ast keeps the
/// literal as the string `"1"`). Any other literal is not a dimension.
pub(crate) fn singleton_dims(oidx: &[String]) -> R<Vec<bool>> {
    oidx.iter()
        .map(|x| match x.parse::<i64>() {
            Ok(1) => Ok(true),
            Ok(k) => Err(BandError(format!(
                "faq output_idx literal `{k}`: the only literal entry is the singleton `1` (esm-spec §4.3.1)"
            ))),
            Err(_) => Ok(false),
        })
        .collect()
}

/// [`bands_faq`] over the node's named output indices `oidx` (every entry
/// of its `output_idx` but the singletons), `shape_u` their extents.
#[allow(clippy::too_many_arguments)]
fn bands_faq_named(
    out: &mut Vec<Band>,
    n: &ExpressionNode,
    oidx: Vec<String>,
    v: &str,
    ctx: &Ctx,
    shape_u: &[i64],
    scale: &[Expr],
    co: bool,
) -> R<()> {
    let red = reduce_op(n).map_err(BandError)?;
    let jn = node_join(n);
    let empty = HashMap::new();
    let ranges = n.ranges.as_ref().unwrap_or(&empty);
    let mut cnames: Vec<String> = ranges
        .keys()
        .filter(|k| !oidx.contains(k))
        .cloned()
        .collect();
    cnames.sort();
    let mut crange0 = Vec::new();
    for nm in &cnames {
        let (lo, hi) = range_of(&ranges[nm], ctx)?;
        crange0.push((nm.clone(), lo, hi));
    }
    let mut rows0 = Vec::new();
    for (k, nm) in oidx.iter().enumerate() {
        rows0.push(match ranges.get(nm) {
            Some(r) => range_of(r, ctx)?,
            None => (1, shape_u[k]),
        });
    }
    let body = n
        .expr
        .as_deref()
        .ok_or_else(|| BandError("faq without body".into()))?;
    let ridx: Vec<RIdx> = oidx.iter().map(|s| RIdx::Name(s.clone())).collect();
    let outer: Vec<String> = oidx.iter().chain(cnames.iter()).cloned().collect();
    let (mut gidx, mut gval) = (Vec::new(), Vec::new());
    if let Some(f) = &n.filter {
        for c in conjuncts(f) {
            if index_only(&c, &outer) {
                gidx.push(c);
            } else {
                gval.push(c);
            }
        }
    }
    type Piece = (Vec<(i64, i64)>, Vec<(String, i64, i64)>, Option<Expr>);
    let pieces: Vec<Piece> = match conj_list(gidx) {
        None => vec![(rows0, crange0, None)],
        Some(g) => {
            let no = oidx.len();
            let bx: Vec<(i64, i64)> = rows0
                .iter()
                .copied()
                .chain(crange0.iter().map(|(_, lo, hi)| (*lo, *hi)))
                .collect();
            split_guard(&g, &outer, &bx)
                .into_iter()
                .map(|(cell, g)| {
                    let cr = cnames
                        .iter()
                        .enumerate()
                        .map(|(k, nm)| (nm.clone(), cell[no + k].0, cell[no + k].1))
                        .collect();
                    (cell[..no].to_vec(), cr, g)
                })
                .collect()
        }
    };
    let vfilt = conj_list(gval);
    // One occurrence index and one coefficient memo for every region.
    let occ = RefCell::new(OccIndex::new(v));
    let mut sm = SimpMemo::default();
    // Each summand group clips on its own axes (`clip_summands`) when the
    // bands are linear in the body: a `+` window, or no contraction. The plan
    // (breakpoints, summands) is the body's, shared by every piece.
    let plan = SummandPlan::new(body, &ridx, red == "+" || cnames.is_empty());
    for (rows_p, crange, guard) in pieces {
        for (rows2, body2) in clip_summands_plan(&plan, &ridx, &rows_p) {
            let nested = nested_sums(&body2, v, &outer);
            let mut taken = None;
            for s in sorted_sites(&body2, v) {
                if matches!(&s.expr, Expr::Variable(_)) && is_array(ctx, v) {
                    return Err(BandError(
                        match crate::operator_refs::dead_bare_binding(&body2, v)? {
                            Some((d, p)) => crate::operator_refs::dead_binding_message(v, &d, &p),
                            None => format!("whole-array reference to `{v}` inside a faq body"),
                        },
                    ));
                }
                let (d0, nz) = site_deriv(co, &body2, &s, &occ)?;
                let (cidx, d, extra, g) = lift_nested(
                    &nested,
                    &s,
                    &body2,
                    site_cidx(&s),
                    d0,
                    ctx,
                    &outer,
                    &mut taken,
                )?;
                let mut d = d;
                if co {
                    d = window_weight(red, n, &cnames, d).map_err(BandError)?;
                    if let Some(vf) = &vfilt {
                        if !is_zero(&d) {
                            d = op("ifelse", vec![vf.clone(), d, Expr::Integer(0)]);
                        }
                    }
                } else if nz {
                    // what `window_weight` refuses
                    check_window(red, &cnames).map_err(BandError)?;
                }
                if crange.is_empty() {
                    let coef = if co {
                        let mut fac = vec![d];
                        fac.extend(scale.iter().cloned());
                        sm.simp(&mul(fac))
                    } else {
                        d
                    };
                    if is_zero(&coef) {
                        continue;
                    }
                    let guard = conj(guard.clone(), g);
                    push_band(
                        out,
                        rows2.clone(),
                        ridx.clone(),
                        cidx,
                        coef,
                        extra,
                        guard,
                        v,
                        ctx,
                        jn.clone(),
                    )?;
                } else if jn.is_none()
                    && !crange
                        .iter()
                        .any(|(nm, _, _)| cidx.iter().any(|c| free_vars(c).contains(nm)))
                {
                    // The column is independent of every contracted index: a
                    // plain band whose coefficient is the (scalar)
                    // `reduce: "+"` of the site derivative over the
                    // contraction. A guard conjunct reading a contracted
                    // name — the piece's own, or a nested sum's filter tied
                    // to it (`Σ_k Σ_{j≤k}`) — is no condition on the band's
                    // point: it filters that sum.
                    let (mut gc, mut gr) = (Vec::new(), Vec::new());
                    if let Some(gd) = &conj(guard.clone(), g) {
                        for c in conjuncts(gd) {
                            let fv = free_vars(&c);
                            if cnames.iter().any(|nm| fv.contains(nm)) {
                                gc.push(c);
                            } else {
                                gr.push(c);
                            }
                        }
                    }
                    let coef = if co {
                        let mut rngs = HashMap::new();
                        for (nm, lo, hi) in &crange {
                            rngs.insert(nm.clone(), RangeSpec::Interval([*lo, *hi]));
                        }
                        let red_sum = Expr::operator(ExpressionNode {
                            op: "faq".into(),
                            output_idx: Some(vec![]),
                            reduce: Some("+".into()),
                            expr: Some(Box::new(d)),
                            ranges: Some(rngs),
                            filter: conj_list(gc).map(Box::new),
                            ..Default::default()
                        });
                        let mut fac = vec![red_sum];
                        fac.extend(scale.iter().cloned());
                        sm.simp(&mul(fac))
                    } else {
                        placeholder()
                    };
                    if is_zero(&coef) {
                        continue;
                    }
                    let guard = conj_list(gr);
                    push_band(
                        out,
                        rows2.clone(),
                        ridx.clone(),
                        cidx,
                        coef,
                        extra,
                        guard,
                        v,
                        ctx,
                        None,
                    )?;
                } else {
                    // A gathered column (`u[j]`, `u[i+k]`, `u[conn[i,k]]`): a
                    // band with free contracted column dimensions; entries
                    // landing on one column accumulate at assembly.
                    let coef = if co {
                        let mut fac = vec![d];
                        fac.extend(scale.iter().cloned());
                        sm.simp(&mul(fac))
                    } else {
                        d
                    };
                    if is_zero(&coef) {
                        continue;
                    }
                    let contracted = [crange.clone(), extra].concat();
                    let guard = conj(guard.clone(), g);
                    push_band(
                        out,
                        rows2.clone(),
                        ridx.clone(),
                        cidx,
                        coef,
                        contracted,
                        guard,
                        v,
                        ctx,
                        jn.clone(),
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// A makearray region's inclusive `[lo, hi]`. Load folds bounds to integers
/// (esm-spec §9.7.6); a bound still left as a closed expression is evaluated,
/// as the reference's `_region_bound` does. One that names anything (an
/// unfolded metaparameter) is an error. (Upstream's `region_bounds` would
/// cover the integer case but is not exported from `earthsci_ast`.)
pub fn region_bounds(r: &[RegionBound; 2]) -> R<(i64, i64)> {
    let one = |b: &RegionBound| -> R<i64> {
        if let Some(i) = b.as_i64() {
            return Ok(i);
        }
        let RegionBound::Expr(e) = b else {
            unreachable!("Int is as_i64")
        };
        earthsci_ast::evaluate(e, &HashMap::new())
            .map(|x| x.round() as i64)
            .map_err(|er| BandError(format!("unfolded symbolic makearray region bound: {er:?}")))
    };
    Ok((one(&r[0])?, one(&r[1])?))
}

fn push_visible(out: &mut Vec<Band>, b: Band, visible: &[Vec<(i64, i64)>], region: &[(i64, i64)]) {
    if visible.len() == 1 && visible[0] == region {
        out.push(b);
        return;
    }
    // Preserve the full join range and guard any narrowed joined dimension.
    let joined = join_names(&b);
    for box_ in visible {
        let Some(mut rows) = box_intersection(&b.rows, box_) else {
            continue;
        };
        let mut conds = Vec::new();
        for (d, r) in b.ridx.iter().enumerate() {
            let RIdx::Name(r) = r else { continue };
            if !joined.contains(r) {
                continue;
            }
            let (lo, hi) = rows[d];
            let (a, z) = b.rows[d];
            let var = || Expr::Variable(r.clone());
            if a < lo {
                conds.push(op(">=", vec![var(), Expr::Integer(lo)]));
            }
            if hi < z {
                conds.push(op("<=", vec![var(), Expr::Integer(hi)]));
            }
            rows[d] = (a, z);
        }
        out.push(Band {
            rows,
            guard: conj(b.guard.clone(), conj_list(conds)),
            ..b.clone()
        });
    }
}

fn makearray_value_frame<'a>(mut val: &'a Expr, ctx: &Ctx) -> &'a Expr {
    // Scalar scales preserve their sole array operand's layout.
    while let Expr::Operator(n) = val {
        let Some(k) = scaled_array_arg(n, |x| is_array_expr(x, ctx)) else {
            break;
        };
        val = &n.args[k];
    }
    val
}

// Widest operand read at the cell of an elementwise application.
fn operand_rank(e: &Expr, ctx: &Ctx) -> R<usize> {
    let args: Vec<_> = match e {
        Expr::Variable(name) => return Ok(ctx.shapes.get(name).map_or(0, Vec::len)),
        Expr::Operator(n) if n.op == "index" => return Ok(0),
        Expr::Operator(n) if n.op == "faq" => return Ok(n.output_idx.as_ref().map_or(0, Vec::len)),
        Expr::Operator(n) if crate::operator_refs::is_ref(e) => {
            let d = ctx
                .refs
                .as_ref()
                .unwrap()
                .def(n.name.as_deref().unwrap_or(""))?;
            crate::inline::value_args(n, &d)
        }
        Expr::Operator(n) => n.args.iter().collect(),
        _ => return Ok(0),
    };
    args.into_iter()
        .try_fold(0, |rank, a| Ok(rank.max(operand_rank(a, ctx)?)))
}

fn bands_makearray(
    out: &mut Vec<Band>,
    n: &ExpressionNode,
    v: &str,
    ctx: &Ctx,
    scale: &[Expr],
    co: bool,
) -> R<()> {
    let regions = n
        .regions
        .as_ref()
        .ok_or_else(|| BandError("makearray without regions".into()))?;
    let values = n
        .values
        .as_ref()
        .ok_or_else(|| BandError("makearray without values".into()))?;
    let boxes: Vec<Vec<(i64, i64)>> = regions
        .iter()
        .map(|region| region.iter().map(region_bounds).collect())
        .collect::<R<_>>()?;
    for ((rows, val), visible) in boxes.iter().zip(values).zip(visible_regions(&boxes)) {
        if visible.is_empty() {
            continue;
        }
        let nonsing: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, (lo, hi))| hi > lo)
            .map(|(k, _)| k)
            .collect();
        if is_array_expr(val, ctx) {
            let mut sub = Vec::new();
            // A FULL-RANK value spans every region dim, singleton dims
            // included; a reduced-rank one only the non-singleton dims. The
            // rank is a faq node's output arity, a makearray's region arity,
            // or an array variable's declared rank (the inliner's
            // `value_rank` reads it the same way).
            let frame = makearray_value_frame(val, ctx);
            let val_rank = match frame {
                Expr::Operator(vn) if vn.op == "faq" => vn.output_idx.as_ref().map(|o| o.len()),
                Expr::Operator(vn) if vn.op == "makearray" => {
                    vn.regions.as_ref().and_then(|r| r.first()).map(|r| r.len())
                }
                Expr::Variable(nm) => ctx.shapes.get(nm).map(|s| s.len()),
                _ => None,
            };
            let val_fullrank = val_rank == Some(rows.len());
            let sub_shape: Vec<i64> = if val_fullrank {
                rows.iter().map(|(lo, hi)| hi - lo + 1).collect()
            } else {
                nonsing.iter().map(|&k| rows[k].1 - rows[k].0 + 1).collect()
            };
            bands_array(&mut sub, val, v, ctx, &sub_shape, scale, co)?;
            let origins: Vec<i64> = if let Expr::Operator(vn) = frame {
                if vn.op == "faq" && val_rank.is_some_and(|r| r > 0) {
                    let empty = HashMap::new();
                    let vr = vn.ranges.as_ref().unwrap_or(&empty);
                    let mut o = Vec::new();
                    for nm in vn.output_idx.as_ref().unwrap_or(&vec![]) {
                        o.push(match vr.get(nm) {
                            Some(r) => range_of(r, ctx)?.0,
                            None => 1,
                        });
                    }
                    o
                } else {
                    vec![1; sub_shape.len()]
                }
            } else if let Some(o) = match frame {
                Expr::Variable(nm) => ctx.origins.get(nm),
                _ => None,
            } {
                o.clone() // a reference's placeholder
            } else {
                vec![1; sub_shape.len()]
            };
            for b in sub {
                let mut ridx = Vec::new();
                let mut subst: HashMap<String, Expr> = HashMap::new();
                let mut rows2 = Vec::new();
                let fullrank = b.ridx.len() == rows.len();
                if b.ridx.len() != origins.len() || (!fullrank && b.ridx.len() != nonsing.len()) {
                    return Err(BandError(
                        "a makearray region value's bands do not match its rank".into(),
                    ));
                }
                let mut kk: isize = -1;
                for (lo, hi) in rows.iter() {
                    if fullrank || hi > lo {
                        kk += 1;
                        let r = &b.ridx[kk as usize];
                        let (rlo, rhi) = b.rows[kk as usize];
                        let shift = lo - origins[kk as usize];
                        match r {
                            RIdx::Name(nm) => {
                                ridx.push(RIdx::Name(nm.clone()));
                                if shift != 0 {
                                    subst.insert(
                                        nm.clone(),
                                        add(vec![
                                            Expr::Variable(nm.clone()),
                                            Expr::Integer(-shift),
                                        ]),
                                    );
                                }
                                rows2.push((rlo + shift, rhi + shift));
                            }
                            RIdx::Fixed(i) => {
                                ridx.push(RIdx::Fixed(i + shift));
                                rows2.push((i + shift, i + shift));
                            }
                        }
                    } else {
                        ridx.push(RIdx::Fixed(*lo));
                        rows2.push((*lo, *lo));
                    }
                }
                let (coef, cidx, guard) = if subst.is_empty() {
                    (b.coef.clone(), b.cidx.clone(), b.guard.clone())
                } else {
                    (
                        substitute(&b.coef, &subst),
                        b.cidx.iter().map(|c| substitute(c, &subst)).collect(),
                        b.guard.as_ref().map(|g| substitute(g, &subst)),
                    )
                };
                if b.join.is_some() && join_names(&b).iter().any(|n| subst.contains_key(n)) {
                    return Err(BandError(
                        "a joined faq value shifted inside a makearray region is not supported"
                            .into(),
                    ));
                }
                let shifted = Band {
                    rows: rows2,
                    ridx,
                    cidx,
                    coef,
                    contracted: b.contracted,
                    guard,
                    join: b.join,
                };
                push_visible(out, shifted, &visible, rows);
            }
        } else {
            let shape: Vec<_> = rows.iter().map(|(lo, hi)| hi - lo + 1).collect();
            let names = cell_names(val, &shape, scale);
            let ridx: Vec<_> = rows
                .iter()
                .zip(names)
                .map(|(&(lo, hi), name)| {
                    if lo == hi {
                        RIdx::Fixed(lo)
                    } else {
                        RIdx::Name(name)
                    }
                })
                .collect();
            let mut sub = Vec::new();
            scalar_bands(&mut sub, val, v, ctx, rows, &ridx, scale, co)?;
            for b in sub {
                push_visible(out, b, &visible, rows);
            }
        }
    }
    Ok(())
}

/// The indices of an operand aligned by index-set name (`align_whole`;
/// `None` reads it at the row's indices).
type AtFn<'f> = dyn Fn(&Expr) -> R<Option<Vec<Expr>>> + 'f;

/// Index-pushdown for bare elementwise array expressions: A ↦ index(A,
/// idx…), or A ↦ index(A, at(A)…) where `at` gives the indices of an
/// operand aligned by index-set name. A scalar read ([`scalar_read`]) under
/// an elementwise op is read as written, the same in every cell. A `faq`
/// takes the index by β-reduction ([`faq_at`]); a `makearray` or any other
/// `index` cannot take it.
fn push_index(e: &Expr, idx: &[Expr], ctx: &Ctx, at: &AtFn) -> R<Expr> {
    match e {
        Expr::Variable(nm) if is_array(ctx, nm) => {
            let mut args = vec![e.clone()];
            match at(e)? {
                Some(ix) => args.extend(ix),
                None => args.extend(idx.iter().cloned()),
            }
            Ok(op("index", args))
        }
        Expr::Operator(n) if scalar_read(n, ctx) => Ok(e.clone()),
        // a scalar sum
        Expr::Operator(n)
            if n.op == "faq" && n.output_idx.as_ref().is_none_or(|o| o.is_empty()) =>
        {
            Ok(e.clone())
        }
        Expr::Operator(n) if n.op == "faq" => {
            let aligned = at(e)?;
            faq_at(n, aligned.as_deref().unwrap_or(idx), ctx)
        }
        Expr::Operator(n) => {
            if matches!(n.op.as_str(), "makearray" | "index") {
                return Err(BandError(format!(
                    "cannot push an index into `{}` nested under an \
                     elementwise op",
                    n.op
                )));
            }
            if crate::operator_refs::is_ref(e) {
                let mut read = |x: &Expr| push_index(x, idx, ctx, at);
                if let Some(r) = crate::operator_refs::ref_at_cell(n, &mut read)? {
                    return Ok(r);
                }
            }
            try_map_children(e, &mut |x| push_index(x, idx, ctx, at))
        }
        _ => Ok(e.clone()),
    }
}

/// Substitute the operand's cell indices into the body and filter. A
/// singleton range always reads at 1. Keep the contracted indices bound in
/// a scalar faq when a reduction or filter remains.
fn faq_at(n: &ExpressionNode, idx: &[Expr], ctx: &Ctx) -> R<Expr> {
    let refuse = |why: String| {
        Err(BandError(format!(
            "cannot push an index into `faq` nested under an elementwise op: {why}"
        )))
    };
    let oidx: Vec<String> = n.output_idx.clone().unwrap_or_default();
    if oidx.len() != idx.len() {
        return refuse(format!(
            "its rank {} is not the rank {} of the cell it is read at",
            oidx.len(),
            idx.len()
        ));
    }
    if n.join.is_some() {
        return refuse("it carries a join".into());
    }
    let Some(body) = n.expr.as_deref() else {
        return refuse("it has no body".into());
    };
    let empty = HashMap::new();
    let ranges = n.ranges.as_ref().unwrap_or(&empty);
    let single = singleton_dims(&oidx)?;
    let mut m: HashMap<String, Expr> = HashMap::new();
    for ((o, x), s) in oidx.iter().zip(idx).zip(single) {
        if s {
            continue;
        }
        let mut cell = x.clone();
        if let Some(r) = ranges.get(o) {
            if !from_one(r) {
                return refuse(format!(
                    "its output index `{o}` ranges over positions that are not 1, 2, …"
                ));
            }
            if range_of(r, ctx)? == (1, 1) {
                cell = Expr::Integer(1);
            }
        }
        m.insert(o.clone(), cell);
    }
    let mut red: Vec<&String> = ranges.keys().filter(|k| !oidx.contains(k)).collect();
    red.sort();
    for k in &red {
        let r = &ranges[*k];
        if matches!(r, RangeSpec::Strided([_, step, _]) if *step != 1) {
            return refuse(format!("its reduced index `{k}` has a strided range"));
        }
        if range_parents(r).iter().any(|p| m.contains_key(p)) {
            return refuse(format!(
                "its reduced index `{k}` ranges over a set dependent on an output index"
            ));
        }
    }
    let mut bound = HashSet::new();
    for k in &red {
        bound.insert((*k).clone());
    }
    bound_names(body, &mut bound);
    if let Some(f) = n.filter.as_deref() {
        bound_names(f, &mut bound);
    }
    for x in idx {
        if let Some(c) = free_vars(x).into_iter().filter(|v| bound.contains(v)).min() {
            return refuse(format!(
                "the cell index `{c}` would be captured by its binder"
            ));
        }
    }
    let expr = subst_free(body, &m);
    if red.is_empty() && n.filter.is_none() {
        return Ok(expr);
    }
    Ok(Expr::operator(ExpressionNode {
        output_idx: Some(vec![]),
        ranges: Some(
            red.into_iter()
                .map(|k| (k.clone(), ranges[k].clone()))
                .collect(),
        ),
        expr: Some(Box::new(expr)),
        filter: n.filter.as_deref().map(|f| Box::new(subst_free(f, &m))),
        ..n.clone()
    }))
}

/// Whether range `r` binds its index to the positions 1, 2, … of the array
/// it spans: an index set (not dependent on another index) or an interval
/// from 1.
fn from_one(r: &RangeSpec) -> bool {
    match r {
        RangeSpec::Interval([lo, _]) => *lo == 1,
        RangeSpec::IndexSetRef { .. } => range_parents(r).is_empty(),
        _ => false,
    }
}

/// The parent indices a dependent range (`{"from": X, "of": [...]}`) names.
pub(crate) fn range_parents(r: &RangeSpec) -> &[String] {
    match r {
        RangeSpec::IndexSetRef { of: Some(of), .. } => of,
        _ => &[],
    }
}

/// Every index name a `faq` node in `e` binds.
fn bound_names(e: &Expr, acc: &mut HashSet<String>) {
    if let Expr::Operator(n) = e {
        if n.op == "faq" {
            acc.extend(binders(n));
        }
        n.for_each_child(&mut |c: &Expr| bound_names(c, acc));
    }
}

/// Whether `e` is read per cell as written (bands.jl `_pushable`): no `faq`,
/// `makearray` or partial `index` operand. [`push_index`] also β-reduces a
/// `faq` operand, but a caller choosing between the array-level calculus and
/// a per-cell read keeps a `faq` whole where the calculus bands it as itself.
fn pushable(e: &Expr, ctx: &Ctx) -> bool {
    match e {
        Expr::Operator(n) => {
            scalar_read(n, ctx)
                || (!matches!(n.op.as_str(), "faq" | "makearray" | "index")
                    && n.args.iter().all(|x| pushable(x, ctx)))
        }
        _ => true,
    }
}

/// `index(A, i…)` reading array variable `A` at all of its dimensions, at
/// indices that are not arrays: a scalar (bands.jl `_scalar_read`).
fn scalar_read(n: &ExpressionNode, ctx: &Ctx) -> bool {
    n.op == "index"
        && match n.args.first() {
            Some(Expr::Variable(a)) => ctx
                .shapes
                .get(a)
                .is_some_and(|sh| n.args.len() - 1 == sh.len()),
            _ => false,
        }
        && !n.args[1..].iter().any(|x| is_array_expr(x, ctx))
}

/// `e` with `f` applied to each child, the first error returned.
pub(crate) fn try_map_children(e: &Expr, f: &mut dyn FnMut(&Expr) -> R<Expr>) -> R<Expr> {
    let mut err = None;
    let out = map_expr_children(e, &mut |x| match f(x) {
        Ok(v) => v,
        Err(er) => {
            if err.is_none() {
                err = Some(er);
            }
            x.clone()
        }
    });
    match err {
        Some(er) => Err(er),
        None => Ok(out),
    }
}

/// A faq names its axes when every output ranges over an index set.
pub(crate) fn faq_axes(n: &ExpressionNode) -> Option<Vec<String>> {
    let output = n.output_idx.as_ref().filter(|idx| !idx.is_empty())?;
    let ranges = n.ranges.as_ref()?;
    output
        .iter()
        .map(|o| match ranges.get(o)? {
            RangeSpec::IndexSetRef { from, .. } => Some(from.clone()),
            _ => None,
        })
        .collect()
}

/// The right-hand side of row variable `u` with the array operands of its
/// whole-array (array-level) terms aligned with `u` by index-set name
/// (esm-spec §4.3.4; bands.jl `align_whole`): an operand over a subset of
/// `u`'s index sets is read at those of the row's indices and repeats along
/// the others, and one over `u`'s index sets in another order is read in its
/// own order. Such an operand, alone or under an elementwise op, becomes the
/// `faq` over `u`'s cells (`_r1…`) the calculus would build for it; an
/// operand already over `u`'s index sets in `u`'s order is left as it is, so
/// a right-hand side needing no alignment is returned unchanged. An operand
/// over an index set `u` is not shaped over is refused, and so is one of
/// another rank when either side's index-set names are not known
/// (`ctx.axes`). The walk stops at the bodies of array constructors, at
/// indexed reads and at operator references. A named faq operand takes its
/// aligned cell indices.
pub fn align_whole(rhs: &Expr, u: &str, ctx: &Ctx) -> R<Expr> {
    let Some(shape_u) = ctx.shapes.get(u).filter(|s| !s.is_empty()) else {
        return Ok(rhs.clone());
    };
    let axu = ctx.axes.get(u);
    let names = cell_names(rhs, shape_u, &[]);
    let rvars: Vec<Expr> = names.iter().map(|n| Expr::Variable(n.clone())).collect();
    let at = |e: &Expr| -> R<Option<Vec<Expr>>> {
        let n = match e {
            Expr::Operator(n) => {
                return match (axu, faq_axes(n)) {
                    (Some(axu), Some(oax)) if &oax != axu => {
                        aligned_row_idx(&oax, axu, &rvars, u, "faq").map(Some)
                    }
                    _ => Ok(None),
                };
            }
            Expr::Variable(n) => n,
            _ => return Ok(None),
        };
        let oax = ctx.axes.get(n);
        if let (Some(axu), Some(oax)) = (axu, oax) {
            if oax == axu {
                return Ok(None);
            }
            return aligned_row_idx(oax, axu, &rvars, u, n).map(Some);
        }
        let r = ctx.shapes[n].len();
        if r == shape_u.len() {
            return Ok(None);
        }
        let who = if axu.is_none() { u } else { n };
        Err(BandError(format!(
            "`{n}` of rank {r} is read at array level in the equation for `{u}` of rank {}, \
             and the index sets of `{who}` are not known, so it cannot be aligned by index set",
            shape_u.len()
        )))
    };
    let leafop = |e: &Expr| match e {
        Expr::Operator(n) => {
            matches!(n.op.as_str(), "faq" | "makearray" | "index")
                || crate::operator_refs::is_ref(e)
        }
        _ => false,
    };
    fn application(val: &Expr, ctx: &Ctx) -> bool {
        let Some(layer) = &ctx.refs else { return false };
        let mut refs = Vec::new();
        crate::elementwise::applied(val, &layer.registry, &mut refs);
        !refs.is_empty()
    }
    fn needs(e: &Expr, ctx: &Ctx, at: &AtFn, leafop: &dyn Fn(&Expr) -> bool) -> R<bool> {
        match e {
            Expr::Variable(nm) => Ok(is_array(ctx, nm) && at(e)?.is_some()),
            Expr::Operator(n) if n.op == "faq" => Ok(at(e)?.is_some()),
            Expr::Operator(n) if n.op == "makearray" => {
                Ok(ctx.refs.is_some() && n.values.iter().flatten().any(|v| application(v, ctx)))
            }
            Expr::Operator(n) if !leafop(e) => {
                for a in &n.args {
                    if needs(a, ctx, at, leafop)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }
    if matches!(rhs, Expr::Operator(n) if n.op == "faq") || !needs(rhs, ctx, &at, &leafop)? {
        return Ok(rhs.clone());
    }
    let cells = |body| cell_faq(body, &names, shape_u);
    fn walk(
        e: &Expr,
        ctx: &Ctx,
        at: &AtFn,
        leafop: &dyn Fn(&Expr) -> bool,
        cells: &dyn Fn(Expr) -> Expr,
        rvars: &[Expr],
        u: &str,
    ) -> R<Expr> {
        match e {
            Expr::Variable(nm) if is_array(ctx, nm) => match at(e)? {
                None => Ok(e.clone()),
                Some(ix) => {
                    let mut args = vec![e.clone()];
                    args.extend(ix);
                    Ok(cells(op("index", args)))
                }
            },
            Expr::Operator(n) if n.op == "faq" => match at(e)? {
                None => Ok(e.clone()),
                Some(ix) => Ok(cells(faq_at(n, &ix, ctx)?)),
            },
            Expr::Operator(n) if n.op == "makearray" && ctx.refs.is_some() => {
                let mut out = (**n).clone();
                for (val, region) in out
                    .values
                    .iter_mut()
                    .flatten()
                    .zip(n.regions.iter().flatten())
                {
                    if !application(val, ctx) || !is_array_expr(val, ctx) {
                        continue;
                    }
                    // Local coordinates span singleton axes only for full-rank values.
                    let shape = region
                        .iter()
                        .map(|r| region_bounds(r).map(|(lo, hi)| hi - lo + 1))
                        .collect::<R<Vec<_>>>()?;
                    let full = !shape.contains(&1) || operand_rank(val, ctx)? == shape.len();
                    let dims: Vec<_> = (0..shape.len()).filter(|&k| full || shape[k] > 1).collect();
                    let axes = ctx
                        .axes
                        .get(u)
                        .filter(|a| a.len() == shape.len())
                        .map(|a| dims.iter().map(|&k| a[k].clone()).collect::<Vec<_>>());
                    let shape: Vec<_> = dims.iter().map(|&k| shape[k]).collect();
                    let names = cell_names(val, &shape, &[]);
                    let idx: Vec<_> = names.iter().cloned().map(Expr::Variable).collect();
                    let local_at = |x: &Expr| {
                        let Some(axes) = &axes else { return Ok(None) };
                        let (oax, name) = match x {
                            Expr::Variable(name) => (ctx.axes.get(name).cloned(), name.as_str()),
                            Expr::Operator(n) => (faq_axes(n), "faq"),
                            _ => return Ok(None),
                        };
                        match oax {
                            Some(a) if &a != axes => {
                                aligned_row_idx(&a, axes, &idx, u, name).map(Some)
                            }
                            _ => Ok(None),
                        }
                    };
                    *val = cell_faq(push_index(val, &idx, ctx, &local_at)?, &names, &shape);
                }
                Ok(Expr::operator(out))
            }
            Expr::Operator(n) if !leafop(e) => {
                if matches!(n.op.as_str(), "+" | "-" | "neg") {
                    return try_map_children(e, &mut |x| walk(x, ctx, at, leafop, cells, rvars, u));
                }
                if !needs(e, ctx, at, leafop)? {
                    return Ok(e.clone());
                }
                // Keep independent constant multipliers on the array fast path.
                // Otherwise align pushable products and quotients as a single cell.
                if n.op == "*"
                    && n.args.iter().filter(|a| is_array_expr(a, ctx)).count() == 1
                    && n.args.iter().all(|a| {
                        is_array_expr(a, ctx) || earthsci_ast::free_variables(a).is_empty()
                    })
                {
                    return try_map_children(e, &mut |x| walk(x, ctx, at, leafop, cells, rvars, u));
                }
                if n.op == "/"
                    && !is_array_expr(&n.args[1], ctx)
                    && earthsci_ast::free_variables(&n.args[1]).is_empty()
                {
                    return try_map_children(e, &mut |x| walk(x, ctx, at, leafop, cells, rvars, u));
                }
                if matches!(n.op.as_str(), "*" | "/") && !pushable(e, ctx) {
                    return try_map_children(e, &mut |x| walk(x, ctx, at, leafop, cells, rvars, u));
                }
                Ok(cells(push_index(e, rvars, ctx, at)?))
            }
            _ => Ok(e.clone()),
        }
    }
    crate::operator_refs::with_layer(&ctx.refs, || {
        walk(rhs, ctx, &at, &leafop, &cells, &rvars, u)
    })
}

/// The row indices (`rvars`, one per dimension of the row variable `u` over
/// `axu`) at which an operand `n` over `oax` is read (esm-spec §4.3.4): the
/// k-th dimension of the operand on index set X takes the row index of the
/// k-th dimension of `u` on X. An index set `u` does not have (or has fewer
/// times) is refused.
fn aligned_row_idx(
    oax: &[String],
    axu: &[String],
    rvars: &[Expr],
    u: &str,
    n: &str,
) -> R<Vec<Expr>> {
    let mut out = Vec::with_capacity(oax.len());
    for (d, x) in oax.iter().enumerate() {
        let k = oax[..=d].iter().filter(|y| *y == x).count();
        let hits: Vec<usize> = axu
            .iter()
            .enumerate()
            .filter(|(_, y)| *y == x)
            .map(|(i, _)| i)
            .collect();
        if k > hits.len() {
            return Err(BandError(format!(
                "the equation for `{u}` over ({}) reads `{n}` over ({}) at array level, whose \
                 index set `{x}` `{u}` is not shaped over",
                axu.join(", "),
                oax.join(", ")
            )));
        }
        out.push(rvars[hits[k - 1]].clone());
    }
    Ok(out)
}

pub fn normalize_band(b: &Band) -> Band {
    let mut subst: HashMap<String, Expr> = HashMap::new();
    let mut ridx = Vec::new();
    // a name the band's join reads is never pinned: the join reads it
    let jn = join_names(b);
    for (k, r) in b.ridx.iter().enumerate() {
        let (lo, hi) = b.rows[k];
        match r {
            RIdx::Name(nm) if lo == hi && !jn.contains(nm) => {
                subst.insert(nm.clone(), Expr::Integer(lo));
                ridx.push(RIdx::Fixed(lo));
            }
            other => ridx.push(other.clone()),
        }
    }
    let mut contracted = Vec::new();
    for (nm, lo, hi) in &b.contracted {
        if lo == hi && !jn.contains(nm) {
            subst.insert(nm.clone(), Expr::Integer(*lo));
        } else {
            contracted.push((nm.clone(), *lo, *hi));
        }
    }
    if subst.is_empty() {
        return b.clone();
    }
    Band {
        rows: b.rows.clone(),
        ridx,
        cidx: b
            .cidx
            .iter()
            .map(|c| canon_lits(&simplify_jl(&substitute(c, &subst))))
            .collect(),
        // Pinning uses the same unscoped substitution as the column and
        // guard, but preserves the coefficient's shared subexpressions.
        coef: simp(&subst_band_expr(&b.coef, &subst, false)),
        contracted,
        guard: b
            .guard
            .as_ref()
            .map(|g| canon_lits(&simplify_jl(&substitute(g, &subst)))),
        join: b.join.clone(),
    }
}

pub fn merge_bands(bs: Vec<Band>) -> Vec<Band> {
    if bs.len() < 2 {
        return bs;
    }
    // Two bands can merge only when this key agrees. Structural ids agree
    // exactly when the structures do (as `skey`s do, except that a
    // non-finite literal is told apart by its bits), without serializing a
    // coefficient of a lowered stencil operator (~10⁴ nodes) once per band;
    // the coefficient memo hands one object to every band whose coefficient
    // repeats, so most ids are an identity lookup.
    let mut ix = StructIndex::new();
    let ks: Vec<_> = bs
        .iter()
        .map(|b| {
            (
                b.ridx.clone(),
                b.cidx.iter().map(|c| ix.sid(c)).collect::<Vec<_>>(),
                ix.sid(&b.coef),
                b.contracted.clone(),
                b.guard.as_ref().map(|g| ix.sid(g)),
                b.join.as_ref().map(|j| j.key()),
            )
        })
        .collect();
    // The classes of the key, each in ascending order. A merge never
    // crosses a class and leaves every other class as it was, so running
    // the fixed point per class merges exactly what one fixed point over
    // every pair does, in the same order.
    let mut classes: BTreeMap<_, Vec<usize>> = BTreeMap::new();
    for (i, k) in ks.iter().enumerate() {
        classes.entry(k).or_default().push(i);
    }
    let mut out = bs;
    let mut alive = vec![true; out.len()];
    for idxs in classes.values() {
        if idxs.len() < 2 {
            continue;
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (p, &a) in idxs.iter().enumerate() {
                for &b in &idxs[p + 1..] {
                    if !alive[a] || !alive[b] {
                        continue;
                    }
                    if let Some((k, r)) = adjacent(&out[a].rows, &out[b].rows) {
                        out[a].rows[k] = r;
                        alive[b] = false;
                        changed = true;
                    }
                }
            }
        }
    }
    out.into_iter()
        .zip(alive)
        .filter(|(_, a)| *a)
        .map(|(b, _)| b)
        .collect()
}

/// Where two row boxes abut: the one dimension `k` in which they are
/// adjacent ranges, with every other dimension equal, and the union of the
/// two ranges there. `None` when the boxes differ in rank, in no dimension,
/// or in more than one.
fn adjacent(ra: &[(i64, i64)], rb: &[(i64, i64)]) -> Option<(usize, (i64, i64))> {
    if ra.len() != rb.len() {
        return None;
    }
    let mut d = None;
    for (k, (x, y)) in ra.iter().zip(rb).enumerate() {
        if x == y {
            continue;
        }
        if d.is_some() || !(x.1 + 1 == y.0 || y.1 + 1 == x.0) {
            return None;
        }
        d = Some((k, (x.0.min(y.0), x.1.max(y.1))));
    }
    d
}

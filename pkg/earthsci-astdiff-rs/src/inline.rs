//! Observed inlining and `index`-of-array-expression β-reduction (the
//! reference's inline.jl).

use std::collections::{HashMap, HashSet};

use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::free_variables;
use earthsci_ast::{Expr, ExpressionNode};

use crate::bands::region_bounds;
use crate::hashcons::{same_expr, StructIndex};
use crate::helpers::{add, map_expr_children, op};
use crate::operator_refs::{DefInfo, RefLayer};

pub const MAX_INLINE_PASSES: usize = 64;

#[derive(Debug)]
pub struct InlineError(pub String);

impl std::fmt::Display for InlineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "InlineError: {}", self.0)
    }
}
impl std::error::Error for InlineError {}

type R = Result<Expr, InlineError>;

pub fn inline_observed(e: &Expr, obs: &HashMap<String, Expr>) -> R {
    inline_observed_cached(e, obs, &mut None, &HashMap::new())
}

/// [`inline_observed`] with a cache of the names `obs`'s definitions use
/// (`None` until filled): pass one to every call against the same `obs`.
/// Every substitution is capture-avoiding, and a faq node binding a name an
/// enclosing faq already binds is renamed apart. `shapes` (variable →
/// declared extents, the band context's) gives the rank of an array
/// variable used as a `makearray` region value; a variable it does not
/// name (nor an observed definition) is read at the region's free rank.
pub fn inline_observed_cached(
    e: &Expr,
    obs: &HashMap<String, Expr>,
    obs_names: &mut Option<HashSet<String>>,
    shapes: &HashMap<String, Vec<i64>>,
) -> R {
    inline_observed_ranked(e, obs, obs_names, shapes, obs, &HashSet::new())
}

/// [`inline_observed_cached`] with `rank_obs`, every observed definition,
/// including those a pruned `obs` leaves out, so that an elementwise
/// observed read at a cell indexes each array operand, inlined or not.
/// `scalars` names the variables declared without a shape that are not
/// observed (scalar states and parameters); `t` is always scalar. Any other
/// name in such a definition has no known rank and is refused.
pub fn inline_observed_ranked(
    e: &Expr,
    obs: &HashMap<String, Expr>,
    obs_names: &mut Option<HashSet<String>>,
    shapes: &HashMap<String, Vec<i64>>,
    rank_obs: &HashMap<String, Expr>,
    scalars: &HashSet<String>,
) -> R {
    inline_observed_aligned(
        e,
        obs,
        obs_names,
        shapes,
        rank_obs,
        scalars,
        &HashMap::new(),
    )
}

/// [`inline_observed_ranked`] with `axes` (variable → its declared
/// index-set names), which aligns the operands of an elementwise observed
/// read at a cell by name (esm-spec §4.3.4): an operand over a subset of the
/// observed's index sets is read at those of the cell's indices and repeats
/// along the others.
pub fn inline_observed_aligned(
    e: &Expr,
    obs: &HashMap<String, Expr>,
    obs_names: &mut Option<HashSet<String>>,
    shapes: &HashMap<String, Vec<i64>>,
    rank_obs: &HashMap<String, Expr>,
    scalars: &HashSet<String>,
    axes: &HashMap<String, Vec<String>>,
) -> R {
    if obs.is_empty() && !needs_inline(e, &HashSet::new()) {
        return Ok(e.clone());
    }
    let mut cur = e.clone();
    let mut fresh = Fresh {
        root: e,
        obs,
        obs_names,
        taken: None,
        shapes,
        ranks: HashMap::new(),
        op_ranks: HashMap::new(),
        rank_obs,
        scalars,
        bound: None,
        axes,
        mixed: HashMap::new(),
    };
    let scope = HashSet::new();
    // The fixpoint test compares the post-inlining right-hand side, the
    // largest tree of the calculus, once per pass: by identity, else by
    // structural id (inline.jl), whose memo carries over between passes, not
    // by serializing both trees.
    let mut ix = StructIndex::new();
    for _ in 0..MAX_INLINE_PASSES {
        let e2 = inline_once(&cur, obs, &mut fresh, &scope)?;
        if same_expr(&e2, &cur) || ix.sid(&e2) == ix.sid(&cur) {
            return Ok(e2);
        }
        cur = e2;
    }
    Err(InlineError(format!(
        "no fixpoint after {MAX_INLINE_PASSES} passes (cyclic observed?)"
    )))
}

/// Fresh names for renamed-apart binders (inline.jl `_Fresh`):
/// `_c<n>_<name>`, the smallest `n` clear of every name the tree and the
/// observed definitions use and of the caller's `avoid` set. Deterministic in
/// (name, avoid), so copies of one sum renamed in the same scope stay
/// structurally equal. The taken sets are collected on the first rename.
struct Fresh<'a> {
    root: &'a Expr,
    obs: &'a HashMap<String, Expr>,
    obs_names: &'a mut Option<HashSet<String>>,
    taken: Option<HashSet<String>>,
    shapes: &'a HashMap<String, Vec<i64>>,
    /// observed name → its rank at a cell (`cell_rank`)
    ranks: HashMap<String, usize>,
    /// node of an observed definition (in `obs` or `rank_obs`, which outlive
    /// this pass, so the address is stable) → its rank at a cell
    op_ranks: HashMap<*const Expr, usize>,
    /// every observed definition, the pruned-away ones too: an operand left
    /// an opaque read still has a rank (`cell_rank`)
    rank_obs: &'a HashMap<String, Expr>,
    /// declared scalars that are not observed
    scalars: &'a HashSet<String>,
    bound: Option<&'a HashSet<String>>,
    /// variable → its declared index-set names (esm-spec §4.3.4)
    axes: &'a HashMap<String, Vec<String>>,
    /// node → the two ranks some elementwise node in its subtree combines
    /// (`def_rank`): refused inside an observed declared without a shape
    mixed: HashMap<*const Expr, (usize, usize)>,
}

impl Fresh<'_> {
    fn name(&mut self, name: &str, avoid: &HashSet<String>) -> String {
        if self.obs_names.is_none() {
            let mut t = HashSet::new();
            for d in self.obs.values() {
                all_names(d, &mut t);
            }
            *self.obs_names = Some(t);
        }
        let root = self.root;
        let taken = self.taken.get_or_insert_with(|| {
            let mut t = HashSet::new();
            all_names(root, &mut t);
            t
        });
        let on = self.obs_names.as_ref().unwrap();
        let base = strip_generated(name);
        let mut n = 0;
        loop {
            n += 1;
            let c = format!("_c{n}_{base}");
            if !taken.contains(&c) && !on.contains(&c) && !avoid.contains(&c) {
                return c;
            }
        }
    }
}

/// `_c<n>_k` → `k`, so a renamed name renames to `_c<m>_k`, not `_c<m>__c<n>_k`.
pub(crate) fn strip_generated(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("_c") {
        let d = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if d > 0 && rest[d..].starts_with('_') {
            return &rest[d + 1..];
        }
    }
    name
}

/// The index names a faq node binds: its ranges (sorted) and its output
/// indices.
pub(crate) fn binders(n: &ExpressionNode) -> Vec<String> {
    let mut b: Vec<String> = n
        .ranges
        .as_ref()
        .map(|r| r.keys().cloned().collect())
        .unwrap_or_default();
    b.sort();
    for x in n.output_idx.iter().flatten() {
        if !b.contains(x) {
            b.push(x.clone());
        }
    }
    b
}

/// Every variable name and every faq-bound index name in `e`.
pub(crate) fn all_names(e: &Expr, acc: &mut HashSet<String>) {
    match e {
        Expr::Variable(n) => {
            acc.insert(n.clone());
        }
        Expr::Operator(n) => all_names_node(n, acc),
        _ => {}
    }
}

fn all_names_node(n: &ExpressionNode, acc: &mut HashSet<String>) {
    if n.op == "faq" {
        acc.extend(binders(n));
    }
    n.for_each_child(&mut |c: &Expr| all_names(c, acc));
}

/// `map_expr_children` with a fallible mapper (the first error wins).
fn try_map(e: &Expr, f: &mut dyn FnMut(&Expr) -> R) -> R {
    let mut err: Option<InlineError> = None;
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

/// Rename the binders `names` of faq node `n` to fresh ones, clear of
/// `avoid` and of every name under `n` (so no inner binder captures them).
fn rename_binders(
    n: &ExpressionNode,
    names: &[String],
    fresh: &mut Fresh,
    avoid: &HashSet<String>,
) -> Result<ExpressionNode, InlineError> {
    if n.join.is_some() {
        return Err(InlineError(
            "cannot rename the indices of a joined faq node (join keys name \
             them)"
                .into(),
        ));
    }
    let mut av = avoid.clone();
    all_names_node(n, &mut av);
    let mut ren: HashMap<String, Expr> = HashMap::new();
    let mut fv = HashSet::new();
    for nm in names {
        let f = fresh.name(nm, &av);
        av.insert(f.clone());
        fv.insert(f.clone());
        ren.insert(nm.clone(), Expr::Variable(f));
    }
    let rn = |x: &String| match ren.get(x) {
        Some(Expr::Variable(f)) => f.clone(),
        _ => x.clone(),
    };
    let ranges = n
        .ranges
        .as_ref()
        .map(|r| r.iter().map(|(k, v)| (rn(k), v.clone())).collect());
    let output_idx = n.output_idx.as_ref().map(|o| o.iter().map(&rn).collect());
    let expr = match n.expr.as_deref() {
        Some(b) => Some(Box::new(csubst(b, &ren, &fv, fresh)?)),
        None => None,
    };
    let filter = match n.filter.as_deref() {
        Some(b) => Some(Box::new(csubst(b, &ren, &fv, fresh)?)),
        None => None,
    };
    Ok(ExpressionNode {
        ranges,
        output_idx,
        expr,
        filter,
        ..n.clone()
    })
}

/// CAPTURE-AVOIDING substitution (`substitute` is not): a faq node shadows
/// the names it binds, and one binding a name free in a replacement (`fv`)
/// is renamed apart before the substitution enters it.
fn csubst(e: &Expr, m: &HashMap<String, Expr>, fv: &HashSet<String>, fresh: &mut Fresh) -> R {
    if m.is_empty() {
        return Ok(e.clone());
    }
    match e {
        Expr::Variable(nm) => Ok(m.get(nm).cloned().unwrap_or_else(|| e.clone())),
        Expr::Operator(n) if n.op == "faq" => {
            let b = binders(n);
            let inner: HashMap<String, Expr>;
            let m = if b.iter().any(|x| m.contains_key(x)) {
                inner = m
                    .iter()
                    .filter(|(k, _)| !b.contains(k))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                if inner.is_empty() {
                    return Ok(e.clone());
                }
                &inner
            } else {
                m
            };
            let clash: Vec<String> = b.into_iter().filter(|x| fv.contains(x)).collect();
            let node = if clash.is_empty() {
                e.clone()
            } else {
                Expr::operator(rename_binders(n, &clash, fresh, fv)?)
            };
            try_map(&node, &mut |x| csubst(x, m, fv, fresh))
        }
        Expr::Operator(_) => try_map(e, &mut |x| csubst(x, m, fv, fresh)),
        _ => Ok(e.clone()),
    }
}

/// β-reduce a read `F[sub…]` of a faq-defined array F (inline.jl
/// `_beta_faq`): output indices take the subscripts; any other index F's
/// ranges bind is CONTRACTED, so the read is the scalar faq summing over it
/// (`reduce`/`filter`/`semiring` carried). Capture-avoiding: a contracted
/// name the subscripts read, or one shadowing an index bound around the
/// reading site (`scope`), is renamed apart.
fn beta_faq(def: &ExpressionNode, sub: &[Expr], fresh: &mut Fresh, scope: &HashSet<String>) -> R {
    let oidx = def.output_idx.clone().unwrap_or_default();
    if sub.len() != oidx.len() {
        return Err(InlineError(format!(
            "index arity {} ≠ rank {} of a faq read",
            sub.len(),
            oidx.len()
        )));
    }
    let body = def
        .expr
        .as_deref()
        .ok_or_else(|| InlineError("faq without body".into()))?;
    let empty = HashMap::new();
    let ranges = def.ranges.as_ref().unwrap_or(&empty);
    let mut cnames: Vec<String> = ranges
        .keys()
        .filter(|k| !oidx.contains(k))
        .cloned()
        .collect();
    cnames.sort();
    let mut binds: HashMap<String, Expr> = oidx.iter().cloned().zip(sub.iter().cloned()).collect();
    let mut fv: HashSet<String> = HashSet::new();
    for x in sub {
        fv.extend(free_variables(x));
    }
    if cnames.is_empty() && def.filter.is_none() {
        return csubst(body, &binds, &fv, fresh);
    }
    if def.join.is_some() {
        return Err(InlineError(
            "cannot inline a read of a joined faq definition (join keys name \
             its indices)"
                .into(),
        ));
    }
    let mut av: HashSet<String> = fv
        .iter()
        .chain(scope.iter())
        .chain(cnames.iter())
        .cloned()
        .collect();
    let mut newranges = HashMap::new();
    for nm in &cnames {
        if fv.contains(nm) || scope.contains(nm) {
            let f = fresh.name(nm, &av);
            av.insert(f.clone());
            binds.insert(nm.clone(), Expr::Variable(f.clone()));
            newranges.insert(f, ranges[nm].clone());
        } else {
            newranges.insert(nm.clone(), ranges[nm].clone());
        }
    }
    let mut fv2 = fv.clone();
    for x in binds.values() {
        if let Expr::Variable(v) = x {
            fv2.insert(v.clone());
        }
    }
    let expr = csubst(body, &binds, &fv2, fresh)?;
    let filter = match def.filter.as_deref() {
        Some(f) => Some(Box::new(csubst(f, &binds, &fv2, fresh)?)),
        None => None,
    };
    Ok(Expr::operator(ExpressionNode {
        output_idx: Some(vec![]),
        ranges: Some(newranges),
        expr: Some(Box::new(expr)),
        filter,
        ..def.clone()
    }))
}

/// Whether a pass could change `e` with no observed to inline: a `Pre` to
/// lower, an `index`-of-array-expression, or a faq node shadowing an
/// enclosing index.
fn needs_inline(e: &Expr, scope: &HashSet<String>) -> bool {
    let Expr::Operator(n) = e else { return false };
    if n.op == "Pre" {
        return true;
    }
    if n.op == "index" && matches!(n.args.first(), Some(Expr::Operator(_))) {
        return true;
    }
    let inner;
    let scope = if n.op == "faq" {
        let b = binders(n);
        if b.iter().any(|x| scope.contains(x)) {
            return true;
        }
        inner = scope.iter().cloned().chain(b).collect::<HashSet<_>>();
        &inner
    } else {
        scope
    };
    let mut found = false;
    n.map_children(&mut |c: &Expr| {
        if !found {
            found = needs_inline(c, scope);
        }
        c.clone()
    });
    found
}

/// The rank of an array-valued `makearray` region value and, per dim it
/// spans, the index at which the value starts (its ORIGIN): a faq node's own
/// range start for each output index, 1 for any other array. An `index`
/// value is its base's rank less its subscripts (0 for a cell read: a scalar
/// broadcast over the region); a base whose rank is not read here is ranked
/// by [`index_base_rank`], and refused when it has none. `None` for a bare
/// variable of no known shape: such a value is read at the region's free
/// rank.
fn value_rank(
    val: &Expr,
    fresh: &mut Fresh,
    scope: &HashSet<String>,
) -> Result<Option<(usize, Vec<i64>)>, InlineError> {
    if let Expr::Operator(vn) = val {
        if vn.op == "index" && !vn.args.is_empty() {
            let base = &vn.args[0];
            let (b, origins) = match value_rank_plain(base, fresh, scope) {
                Some(x) => x,
                None => {
                    if let Expr::Variable(nm) = base {
                        if scope.contains(nm) {
                            return Err(InlineError(format!(
                                "a makearray region value reads `index` of the index `{nm}`"
                            )));
                        }
                    }
                    let r = index_base_rank(base, fresh)?;
                    (r, vec![1; r])
                }
            };
            let nsub = vn.args.len() - 1;
            if b < nsub {
                return Err(InlineError(format!(
                    "a makearray region value reads an array of rank {b} with {nsub} subscripts"
                )));
            }
            let r = b - nsub;
            // a partial read of an array whose ranges do not all start at 1:
            // where its remaining dims start is not read here, so it is refused
            if r > 0 && origins.iter().any(|&o| o != 1) {
                return Err(InlineError(
                    "a makearray region value is a partial read of an array whose ranges \
                     do not all start at 1; read it at a cell or as a whole"
                        .into(),
                ));
            }
            return Ok(Some((r, vec![1; r])));
        }
    }
    Ok(value_rank_plain(val, fresh, scope))
}

/// The rank of the base of an `index` makearray value that [`value_rank`]
/// does not read: a variable ranked as an operand of an elementwise
/// definition ([`var_rank`]: declared, an observed, `t` or a declared
/// scalar), a literal table, or an operator reference. Anything else is
/// refused, never guessed.
fn index_base_rank(base: &Expr, fresh: &mut Fresh) -> Result<usize, InlineError> {
    match base {
        Expr::Variable(nm) => var_rank(nm, fresh, &mut HashSet::new()),
        Expr::Operator(n) if n.op == "const" => Ok(lit_rank(
            &serde_json::to_value(n.value.as_ref()).unwrap_or(serde_json::Value::Null),
        )),
        Expr::Operator(n) if crate::operator_refs::is_ref(base) => {
            let layer = crate::operator_refs::current_layer().ok_or_else(|| {
                InlineError("an operator reference with no registry in scope".into())
            })?;
            let dname = n.name.clone().unwrap_or_default();
            Ok(layer.def(&dname).map_err(|e| InlineError(e.0))?.rank)
        }
        Expr::Operator(n) => Err(InlineError(format!(
            "a makearray region value reads `index` of a `{}`, whose rank is not read here",
            n.op
        ))),
        _ => Err(InlineError(
            "a makearray region value reads `index` of a literal, whose rank is not read here"
                .into(),
        )),
    }
}

/// [`value_rank`] for every value but an `index` read.
fn value_rank_plain(
    val: &Expr,
    fresh: &Fresh,
    scope: &HashSet<String>,
) -> Option<(usize, Vec<i64>)> {
    let ones = |r: usize| Some((r, vec![1; r]));
    match val {
        Expr::Operator(vn) if vn.op == "faq" => {
            let oidx = vn.output_idx.clone().unwrap_or_default();
            let origins = oidx
                .iter()
                .map(|nm| match vn.ranges.as_ref().and_then(|r| r.get(nm)) {
                    Some(RangeSpec::Interval([lo, _])) => *lo,
                    Some(RangeSpec::Strided([lo, _, _])) => *lo,
                    _ => 1,
                })
                .collect();
            Some((oidx.len(), origins))
        }
        Expr::Operator(vn) if vn.op == "makearray" => ones(vn.regions.as_ref()?.first()?.len()),
        // read by position, whatever its definition's ranges
        Expr::Operator(vn) if crate::operator_refs::is_ref(val) => {
            let layer = crate::operator_refs::current_layer()?;
            ones(layer.def(vn.name.as_deref()?).ok()?.rank)
        }
        Expr::Variable(nm) if !scope.contains(nm) => {
            if let Some(sh) = fresh.shapes.get(nm) {
                return ones(sh.len());
            }
            match fresh.obs.get(nm) {
                Some(Expr::Operator(d)) if d.op == "faq" => {
                    ones(d.output_idx.as_ref().map_or(0, |o| o.len()))
                }
                Some(Expr::Operator(d)) if d.op == "makearray" => {
                    ones(d.regions.as_ref()?.first()?.len())
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The array operand of a scalar scale, if there is one.
pub(crate) fn scaled_array_arg(
    n: &ExpressionNode,
    mut is_array: impl FnMut(&Expr) -> bool,
) -> Option<usize> {
    match (n.op.as_str(), n.args.as_slice()) {
        ("*", args) => {
            let mut arrays = args.iter().enumerate().filter(|(_, x)| is_array(x));
            let (k, _) = arrays.next()?;
            arrays.next().is_none().then_some(k)
        }
        ("-" | "neg", [a]) => is_array(a).then_some(0),
        ("/", [a, b]) => (is_array(a) && !is_array(b)).then_some(0),
        _ => None,
    }
}

fn region_value_is_array(e: &Expr, fresh: &Fresh, scope: &HashSet<String>) -> bool {
    if let Expr::Operator(n) = e {
        if matches!(n.op.as_str(), "*" | "/" | "-" | "neg") {
            return n
                .args
                .iter()
                .any(|x| region_value_is_array(x, fresh, scope));
        }
    }
    value_rank_plain(e, fresh, scope).is_some_and(|(rank, _)| rank > 0)
}

fn index_makearray(
    ma: &ExpressionNode,
    idx: &[Expr],
    obs: &HashMap<String, Expr>,
    fresh: &mut Fresh,
    scope: &HashSet<String>,
) -> R {
    let regions = ma
        .regions
        .as_ref()
        .ok_or_else(|| InlineError("makearray without regions".into()))?;
    let values = ma
        .values
        .as_ref()
        .ok_or_else(|| InlineError("makearray without values".into()))?;
    let mut result = Expr::Integer(0);
    for (region, val) in regions.iter().zip(values.iter()) {
        if region.len() != idx.len() {
            return Err(InlineError(format!(
                "makearray region rank {} ≠ index arity {}",
                region.len(),
                idx.len()
            )));
        }
        let mut conds = Vec::new();
        let mut los = Vec::new();
        let mut nonsing = Vec::new();
        for (k, r) in region.iter().enumerate() {
            let (lo, hi) = region_bounds(r).map_err(|e| InlineError(e.0))?;
            conds.push(op(">=", vec![idx[k].clone(), Expr::Integer(lo)]));
            conds.push(op("<=", vec![idx[k].clone(), Expr::Integer(hi)]));
            los.push(lo);
            if hi > lo {
                nonsing.push(k);
            }
        }
        let mut wrappers = Vec::new();
        let mut val = val;
        while let Expr::Operator(n) = val {
            let Some(k) = scaled_array_arg(n, |x| region_value_is_array(x, fresh, scope)) else {
                break;
            };
            wrappers.push((n, k));
            val = &n.args[k];
        }
        let array_value = match val {
            Expr::Operator(vn) => {
                crate::operator_refs::is_ref(val)
                    || matches!(vn.op.as_str(), "faq" | "makearray" | "index")
            }
            Expr::Variable(_) => true,
            _ => false,
        };
        let mut v = if array_value {
            // Two legal value shapes (esm-spec §4.3.2, the pair
            // `bands_makearray` tells apart with `val_fullrank`): a FULL-RANK
            // value spans every region dim, singleton dims included (a 3-D
            // field's boundary face); a REDUCED-RANK one spans only the
            // non-singleton dims. The value fills the region by position: its
            // element at index `origin + p` lands on region index `lo + p`,
            // so a dim it spans is read at `idx − lo + origin`, the shift
            // `bands_makearray` applies to the value's bands.
            let (rank, origins) = value_rank(val, fresh, scope)?
                .unwrap_or_else(|| (nonsing.len(), vec![1; nonsing.len()]));
            let is_faq = matches!(val, Expr::Operator(vn) if vn.op == "faq");
            let scalar = rank == 0 && !is_faq;
            let dims: Vec<usize> = if scalar {
                Vec::new()
            } else if rank == idx.len() {
                (0..idx.len()).collect()
            } else if rank == nonsing.len() {
                nonsing.clone()
            } else {
                return Err(InlineError(format!(
                    "makearray value rank {} matches neither the region rank {} \
                     nor the region free rank {}",
                    rank,
                    idx.len(),
                    nonsing.len()
                )));
            };
            let tgt: Vec<Expr> = dims
                .iter()
                .zip(&origins)
                .map(|(&k, o)| add(vec![idx[k].clone(), Expr::Integer(o - los[k])]))
                .collect();
            match val {
                // a scalar value (a cell read): broadcast over the region,
                // never wrapped in an `index` with no subscripts
                _ if scalar => val.clone(),
                Expr::Operator(vn) if vn.op == "faq" => beta_faq(vn, &tgt, fresh, scope)?,
                _ => {
                    let mut args = vec![val.clone()];
                    args.extend(tgt);
                    inline_once(&op("index", args), obs, fresh, scope)?
                }
            }
        } else {
            val.clone() // scalar broadcast
        };
        for (wrapper, k) in wrappers.into_iter().rev() {
            let mut n = (**wrapper).clone();
            n.args[k] = v;
            v = Expr::operator(n);
        }
        let cond = if conds.len() == 1 {
            conds.into_iter().next().unwrap()
        } else {
            op("and", conds)
        };
        result = op("ifelse", vec![cond, v, result]);
    }
    Ok(result)
}

/// One pass; `scope` is the index names the enclosing faq nodes bind.
fn inline_once(
    e: &Expr,
    obs: &HashMap<String, Expr>,
    fresh: &mut Fresh,
    scope: &HashSet<String>,
) -> R {
    if let Expr::Variable(name) = e {
        // A name an enclosing faq binds is that index, not an observed read.
        if scope.contains(name) {
            return Ok(e.clone());
        }
        return Ok(obs.get(name).cloned().unwrap_or_else(|| e.clone()));
    }
    let Expr::Operator(n) = e else {
        return Ok(e.clone());
    };
    if n.op == "Pre" {
        // `Pre(a)` in a right-hand side is `a` (spec §3.2)
        return inline_once(&n.args[0], obs, fresh, scope);
    }
    let args = |fresh: &mut Fresh| -> Result<Vec<Expr>, InlineError> {
        n.args[1..]
            .iter()
            .map(|x| inline_once(x, obs, fresh, scope))
            .collect()
    };
    if n.op == "index" {
        if let Some(Expr::Operator(t)) = n.args.first() {
            if t.op == "makearray" {
                let idx = args(fresh)?;
                return index_makearray(t, &idx, obs, fresh, scope);
            }
            if t.op == "faq" {
                let sub = args(fresh)?;
                let r = beta_faq(t, &sub, fresh, scope)?;
                return inline_once(&r, obs, fresh, scope);
            }
            if !ARRAY_FORMS.contains(&t.op.as_str()) {
                // A read of an elementwise array expression written in place:
                // the expression read at the cell. Left as written when that
                // is not decidable; the derivative table then refuses it if
                // it moves.
                let idx = args(fresh)?;
                if let Some(r) = read_in_place(&n.args[0], &idx, fresh, scope) {
                    return Ok(r);
                }
            }
        }
        if let Some(Expr::Variable(name)) = n.args.first() {
            if let (Some(def), false) = (obs.get(name), scope.contains(name)) {
                if let Expr::Operator(dn) = def {
                    if dn.op == "faq" {
                        let rank = dn.output_idx.as_ref().map_or(0, |o| o.len());
                        if rank != n.args.len() - 1 {
                            return Err(InlineError(format!(
                                "index arity {} ≠ rank {rank} of observed `{name}`",
                                n.args.len() - 1
                            )));
                        }
                        let sub = args(fresh)?;
                        return beta_faq(dn, &sub, fresh, scope);
                    }
                    if dn.op == "makearray" {
                        let idx = args(fresh)?;
                        return index_makearray(dn, &idx, obs, fresh, scope);
                    }
                    if dn.op == "const" || crate::operator_refs::is_ref(def) {
                        // A const table keeps its gather. An observed defined
                        // by an operator reference (never expanded): a scalar
                        // definition is applied elementwise (esm-spec
                        // §9.6.11), so its element is the reference with its
                        // value arguments read at the cell; an array
                        // definition's read is a read of the reference's
                        // array (operator_refs.rs).
                        let sub = args(fresh)?;
                        let fo = fresh.obs;
                        if let Some(rn) = crate::operator_refs::ref_node(&fo[name]) {
                            if elementwise_ref(rn, fresh)? {
                                if let Some(r) =
                                    read_elementwise(&fo[name], &sub, fresh, scope, Some(name))
                                {
                                    return Ok(r);
                                }
                            }
                        }
                        let mut a = vec![def.clone()];
                        a.extend(sub);
                        return Ok(op("index", a));
                    }
                }
                if matches!(def, Expr::Variable(_) | Expr::Operator(_)) {
                    // An observed declared without a shape whose definition
                    // evaluates to an array (esm-spec §4.3.4, "An undeclared
                    // result takes the union"; the pointwise lift of a 0-D
                    // component coupled to a gridded host), or a shaped
                    // observed defined by an elementwise expression of
                    // arrays: its element is the definition with each array
                    // operand read at the same cell (`gather_cell`).
                    let idx = args(fresh)?;
                    // `fresh.obs` is `obs`, held for the whole inlining: its
                    // nodes' addresses key the rank memo
                    let fo = fresh.obs;
                    return gather_cell(&fo[name], &idx, fresh, scope, Some(name));
                }
                // a number: the same value at every cell
                return Ok(def.clone());
            }
        }
    }
    if n.op == "faq" {
        // A faq node binding a name already bound around it is renamed
        // apart: the band calculus reads a free index in a derivative by name.
        let clash: Vec<String> = binders(n)
            .into_iter()
            .filter(|x| scope.contains(x))
            .collect();
        let node = if clash.is_empty() {
            e.clone()
        } else {
            Expr::operator(rename_binders(n, &clash, fresh, scope)?)
        };
        let Expr::Operator(nn) = &node else {
            unreachable!()
        };
        let inner: HashSet<String> = scope.iter().cloned().chain(binders(nn)).collect();
        return try_map(&node, &mut |x| inline_once(x, obs, fresh, &inner));
    }
    try_map(e, &mut |x| inline_once(x, obs, fresh, scope))
}

// ── elementwise observeds read at a cell (inline.jl `_gather_cell`) ─────────
//
// `index(x, i…)` of an observed `x` whose definition is an elementwise
// expression (arithmetic, elementary, comparison, logical, `ifelse`) of
// arrays and scalars: the definition with every array operand read at `i…`
// and every scalar operand unchanged (esm-spec §4.3.4, §9.6.11). The array
// operands must all have the rank of the read; aligning by position is then
// aligning by index set, as every operand of one rank in a flattened system
// spans the same index sets in the same order. An array operand that is a
// variable, a `faq`, a `makearray` or an operator reference is read whole at
// the cell (`index(operand, i…)`, reduced by the next pass); an `index` inside
// the definition must select a scalar. Anything this cannot decide is
// refused, never guessed: a name whose rank is not known (neither declared,
// an observed, nor `t`), an operand whose rank differs from the read's, a
// partial `index`, a literal array or shape op (`reshape`, `transpose`,
// `concat`, `broadcast`) as an operand, or a definition reading a name an
// index bound around the read site would capture.
//
// A reference to a SCALAR definition is an elementwise operator too (esm-spec
// §9.6.11): each argument of a value parameter is read at the cell, and an
// argument read only as an array is passed whole (`elementwise_ref`).
//
// An elementwise expression written in place, `index(h*B, i…)`, is read the
// same way (`read_in_place`), its index sets those of its first array operand
// that names them.
//
// Ranks are computed on the closed definition (no enclosing scope), so they
// are memoized per observed name and per node: one bottom-up walk per
// definition, however many cells read it.

/// The rank of `e` in an elementwise position: 0 for a scalar. `e` is a
/// node of a definition in `fresh.obs` / `fresh.rank_obs` (its address keys
/// the memo).
fn cell_rank<'a>(
    e: &'a Expr,
    fresh: &mut Fresh<'a>,
    seen: &mut HashSet<String>,
) -> Result<usize, InlineError> {
    match e {
        Expr::Variable(nm) => var_rank(nm, fresh, seen),
        Expr::Operator(_) => {
            let key = e as *const Expr;
            if let Some(&r) = fresh.op_ranks.get(&key) {
                return Ok(r);
            }
            let r = def_rank(e, fresh, seen, None)?;
            fresh.op_ranks.insert(key, r);
            Ok(r)
        }
        _ => Ok(0),
    }
}

/// The rank of variable `nm` in an elementwise position (the variable arm
/// of [`cell_rank`]).
fn var_rank<'a>(
    nm: &str,
    fresh: &mut Fresh<'a>,
    seen: &mut HashSet<String>,
) -> Result<usize, InlineError> {
    if nm == "t"
        || fresh.scalars.contains(nm)
        || (seen.is_empty() && fresh.bound.is_some_and(|s| s.contains(nm)))
    {
        return Ok(0);
    }
    if let Some(sh) = fresh.shapes.get(nm) {
        return Ok(sh.len());
    }
    if let Some(&r) = fresh.ranks.get(nm) {
        return Ok(r);
    }
    let ro: &'a HashMap<String, Expr> = fresh.rank_obs;
    let Some(d) = ro.get(nm) else {
        return Err(InlineError(format!(
            "`{nm}`, read in an elementwise observed definition read at a cell, \
             has no known rank (not a declared variable, nor an observed)"
        )));
    };
    if !seen.insert(nm.to_string()) {
        return Err(InlineError(format!("cyclic observed `{nm}`")));
    }
    let r = def_rank(d, fresh, seen, Some(nm))?;
    seen.remove(nm);
    fresh.ranks.insert(nm.to_string(), r);
    Ok(r)
}

/// The rank of a literal array value (its nesting depth).
fn lit_rank(v: &serde_json::Value) -> usize {
    let mut r = 0;
    let mut v = v;
    while let serde_json::Value::Array(a) = v {
        r += 1;
        match a.first() {
            Some(x) => v = x,
            None => break,
        }
    }
    r
}

fn def_rank<'a>(
    d: &'a Expr,
    fresh: &mut Fresh<'a>,
    seen: &mut HashSet<String>,
    name: Option<&str>,
) -> Result<usize, InlineError> {
    let what = name.unwrap_or("expression").to_string();
    let n = match d {
        Expr::Variable(_) => return cell_rank(d, fresh, seen),
        Expr::Operator(n) => n,
        _ => return Ok(0),
    };
    let lit = || serde_json::to_value(n.value.as_ref()).unwrap_or(serde_json::Value::Null);
    match n.op.as_str() {
        "faq" => return Ok(n.output_idx.as_ref().map_or(0, |o| o.len())),
        "makearray" => {
            return match n.regions.as_ref().and_then(|r| r.first()) {
                Some(r) => Ok(r.len()),
                None => Err(InlineError(
                    "makearray with no region read at a cell".into(),
                )),
            }
        }
        "index" => {
            // an `index` in an elementwise definition selects one element:
            // its arity is its operand's rank (a partial index is still an
            // array, and aligning what it leaves by position is not
            // decidable here)
            let a = &n.args[0];
            let r0 = match a {
                Expr::Operator(an) if an.op == "const" => lit_rank(
                    &serde_json::to_value(an.value.as_ref()).unwrap_or(serde_json::Value::Null),
                ),
                _ => cell_rank(a, fresh, seen)?,
            };
            if r0 != n.args.len() - 1 {
                return Err(InlineError(format!(
                    "observed {what} reads `index` with {} indices into an operand of rank \
                     {r0} in an elementwise definition read at a cell",
                    n.args.len() - 1
                )));
            }
            return Ok(0);
        }
        "const" if !matches!(lit(), serde_json::Value::Array(_)) => {
            return Ok(0); // a scalar literal
        }
        "const" | "reshape" | "transpose" | "concat" | "broadcast" => {
            return Err(InlineError(format!(
                "observed {what} reads `{}` in an elementwise definition read at a cell; \
                 not supported",
                n.op
            )))
        }
        _ => {}
    }
    let mut operands: Vec<&'a Expr> = n.args.iter().collect();
    if crate::operator_refs::is_ref(d) {
        let layer = crate::operator_refs::current_layer().ok_or_else(|| {
            InlineError(format!(
                "observed {what} reads an operator reference with no registry in scope"
            ))
        })?;
        let dname = n.name.clone().unwrap_or_default();
        let def = layer.def(&dname).map_err(|e| InlineError(e.0))?;
        if def.rank > 0 {
            return Ok(def.rank);
        }
        // a scalar definition: elementwise over its value arguments (below)
        operands = value_args(n, &def);
        let mut array = false;
        for b in &operands {
            array |= cell_rank(b, fresh, seen)? > 0;
        }
        if array && !elementwise_ref(n, fresh)? {
            return Err(InlineError(format!(
                "observed {what} applies `{dname}` elementwise, and what an element of that \
                 application reads is not decidable here"
            )));
        }
    }
    // Operands of different ranks are aligned by index-set name where the
    // definition is read (`gather`); a node's rank is then its widest
    // operand's, and the node is recorded as mixing ranks (`fresh.mixed`, as
    // is every node above one). A named observed reaches here only when it
    // is declared without a shape, and its shape is the union of its
    // operands' index sets (esm-spec §4.3.4), which ranks alone cannot give:
    // mixed ranks anywhere in its definition are refused.
    let mut r = 0;
    let mut mix: Option<(usize, usize)> = None;
    for a in operands {
        let ra = cell_rank(a, fresh, seen)?;
        if mix.is_none() && matches!(a, Expr::Operator(_)) {
            mix = fresh.mixed.get(&(a as *const Expr)).copied();
        }
        if ra == 0 {
            continue;
        }
        if mix.is_none() && r != 0 && r != ra {
            mix = Some((r, ra));
        }
        r = r.max(ra);
    }
    if let Some((r0, r1)) = mix {
        if name.is_some() {
            return Err(InlineError(format!(
                "observed {what}, declared without a shape, combines arrays of rank {r0} and \
                 {r1}; declare its shape so its operands can be aligned by index set"
            )));
        }
        fresh.mixed.insert(d as *const Expr, (r0, r1));
    }
    Ok(r)
}

/// Forms that build or select from an array as a whole, never per element.
const ARRAY_FORMS: [&str; 8] = [
    "index",
    "const",
    "faq",
    "makearray",
    "reshape",
    "transpose",
    "concat",
    "broadcast",
];

/// The arguments of reference `r` that its definition `d` reads in a value
/// position (esm-spec §9.6.11), in parameter order.
pub(crate) fn value_args<'e>(r: &'e ExpressionNode, d: &DefInfo) -> Vec<&'e Expr> {
    d.params
        .iter()
        .filter(|p| d.value.contains(*p) && !d.structural.contains(*p))
        .filter_map(|p| r.bindings.as_ref()?.get(p))
        .collect()
}

fn const_rank(n: &ExpressionNode) -> usize {
    lit_rank(&serde_json::to_value(n.value.as_ref()).unwrap_or(serde_json::Value::Null))
}

/// Whether the element of the application `r` at a cell is `r` with its value
/// arguments read there: `r`'s definition has a scalar body, reading each
/// array parameter at all of its dimensions, and no array argument is read
/// both whole and by value (one binding cannot be both).
fn elementwise_ref<'a>(r: &'a ExpressionNode, fresh: &mut Fresh<'a>) -> Result<bool, InlineError> {
    let layer = crate::operator_refs::current_layer()
        .ok_or_else(|| InlineError("an operator reference with no registry in scope".into()))?;
    let d = layer
        .def(r.name.as_deref().unwrap_or(""))
        .map_err(|e| InlineError(e.0))?;
    if d.rank != 0 {
        return Ok(false);
    }
    let mut ranks = HashMap::new();
    for p in d.params.iter().filter(|p| d.array.contains(*p)) {
        let Some(b) = r.bindings.as_ref().and_then(|b| b.get(p)) else {
            return Ok(false);
        };
        let k = match b {
            Expr::Operator(n) if n.op == "const" => const_rank(n),
            // an argument of no known rank
            _ => match cell_rank(b, fresh, &mut HashSet::new()) {
                Ok(k) => k,
                Err(_) => return Ok(false),
            },
        };
        if k > 0 && d.value.contains(p) {
            return Ok(false);
        }
        ranks.insert(p.clone(), k);
    }
    scalar_definition(&layer, &d, &ranks)
}

// Each definition belongs to one layer. Only its array parameter ranks vary.
fn scalar_definition(
    l: &RefLayer,
    d: &DefInfo,
    ranks: &HashMap<String, usize>,
) -> Result<bool, InlineError> {
    let key: Vec<_> = d
        .params
        .iter()
        .filter(|p| d.array.contains(*p))
        .map(|p| ranks.get(p).copied().unwrap_or(0))
        .collect();
    if let Some(&result) = d.scalar_bodies.borrow().get(&key) {
        return Ok(result);
    }
    let result = scalar_body(l, &d.body, ranks)?;
    d.scalar_bodies.borrow_mut().insert(key, result);
    Ok(result)
}

/// Whether a definition's body `e` is a scalar when its array parameters have
/// the ranks `ranks` and every other name is a scalar.
fn scalar_body(
    l: &RefLayer,
    e: &Expr,
    ranks: &HashMap<String, usize>,
) -> Result<bool, InlineError> {
    let n = match e {
        Expr::Variable(v) => return Ok(ranks.get(v).copied().unwrap_or(0) == 0),
        Expr::Operator(n) => n,
        _ => return Ok(true),
    };
    let rank = |x: &Expr| match x {
        Expr::Variable(v) => Ok(ranks.get(v).copied().unwrap_or(0)),
        Expr::Operator(c) if c.op == "const" => Ok(const_rank(c)),
        _ => l.body_rank(x).map_err(|e| InlineError(e.0)),
    };
    let mut scalars: Vec<&Expr> = Vec::new();
    match n.op.as_str() {
        "index" => {
            if rank(&n.args[0])? != n.args.len() - 1 {
                return Ok(false);
            }
            scalars.extend(&n.args[1..]);
        }
        "const" => return Ok(const_rank(n) == 0),
        "faq" => {
            if n.output_idx.as_ref().is_some_and(|o| !o.is_empty()) {
                return Ok(false);
            }
            scalars.extend(n.expr.as_deref());
            scalars.extend(n.filter.as_deref());
        }
        o if ARRAY_FORMS.contains(&o) => return Ok(false),
        _ if crate::operator_refs::is_ref(e) => {
            let d = l
                .def(n.name.as_deref().unwrap_or(""))
                .map_err(|e| InlineError(e.0))?;
            if d.rank != 0 {
                return Ok(false);
            }
            let mut inner = HashMap::new();
            for p in d.params.iter().filter(|p| d.array.contains(*p)) {
                if let Some(b) = n.bindings.as_ref().and_then(|b| b.get(p)) {
                    inner.insert(p.clone(), rank(b)?);
                }
            }
            if !scalar_definition(l, &d, &inner)? {
                return Ok(false);
            }
            scalars = value_args(n, &d);
        }
        _ => scalars.extend(&n.args),
    }
    for x in scalars {
        if !scalar_body(l, x, ranks)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `index(def, idx…)` of an elementwise `def` as `def` read at the cell, or
/// `None` where [`gather_cell`] refuses it. `name` is the observed `def`
/// defines, `None` for an expression written in place, which must be
/// array-valued and share no variable with the subscripts (a site in both has
/// no rule, spec §3.2).
fn read_elementwise<'a>(
    def: &'a Expr,
    idx: &[Expr],
    fresh: &mut Fresh<'a>,
    scope: &HashSet<String>,
    name: Option<&str>,
) -> Option<Expr> {
    if name.is_none() {
        let fv = crate::helpers::free_vars(def);
        let shared = |x: &Expr| {
            crate::helpers::free_vars(x)
                .iter()
                .any(|n| fv.contains(n) && !scope.contains(n))
        };
        if idx.iter().any(shared) || cell_rank(def, fresh, &mut HashSet::new()).ok()? == 0 {
            return None;
        }
    }
    gather_cell(def, idx, fresh, scope, name).ok()
}

/// [`read_elementwise`] of an expression written in place. It is not a node of
/// an observed definition, so its addresses cannot key `fresh`'s rank memo: it
/// is ranked under a memo of its own.
fn read_in_place(
    def: &Expr,
    idx: &[Expr],
    fresh: &mut Fresh,
    scope: &HashSet<String>,
) -> Option<Expr> {
    let mut own = Fresh {
        root: def,
        obs: fresh.obs,
        obs_names: &mut *fresh.obs_names,
        taken: None,
        shapes: fresh.shapes,
        ranks: HashMap::new(),
        op_ranks: HashMap::new(),
        rank_obs: fresh.rank_obs,
        scalars: fresh.scalars,
        bound: Some(scope),
        axes: fresh.axes,
        mixed: HashMap::new(),
    };
    read_elementwise(def, idx, &mut own, scope, None)
}

/// The cell indices at which an operand over the index sets `oax` is read
/// inside a read of observed `name` over `tax` at `idx` (esm-spec §4.3.4):
/// the k-th dimension of the operand on index set X takes the index of the
/// k-th dimension of the observed on X. An index set the observed does not
/// have (or has fewer times) is refused.
fn aligned_idx(
    oax: &[String],
    tax: &[String],
    idx: &[Expr],
    name: &str,
    operand: &str,
) -> Result<Vec<Expr>, InlineError> {
    let mut out = Vec::with_capacity(oax.len());
    for (d, x) in oax.iter().enumerate() {
        let k = oax[..=d].iter().filter(|y| *y == x).count();
        let hits: Vec<usize> = tax
            .iter()
            .enumerate()
            .filter(|(_, y)| *y == x)
            .map(|(i, _)| i)
            .collect();
        if k > hits.len() {
            return Err(InlineError(format!(
                "observed `{name}` over ({}) reads `{operand}` over ({}), whose index set \
                 `{x}` it is not shaped over",
                tax.join(", "),
                oax.join(", ")
            )));
        }
        out.push(idx[hits[k - 1]].clone());
    }
    Ok(out)
}

/// Find the first full-rank named value operand before aligning narrower ones.
fn cell_axes<'a>(
    e: &Expr,
    fresh: &Fresh<'a>,
    rank: usize,
) -> Result<Option<&'a Vec<String>>, InlineError> {
    let n = match e {
        Expr::Variable(v) if !fresh.bound.is_some_and(|s| s.contains(v)) => {
            return Ok(fresh.axes.get(v).filter(|a| a.len() == rank))
        }
        Expr::Operator(n) if !ARRAY_FORMS.contains(&n.op.as_str()) => n,
        _ => return Ok(None),
    };
    let args = if crate::operator_refs::is_ref(e) {
        let layer = crate::operator_refs::current_layer()
            .ok_or_else(|| InlineError("an operator reference with no registry in scope".into()))?;
        let d = layer
            .def(n.name.as_deref().unwrap_or(""))
            .map_err(|e| InlineError(e.0))?;
        if d.rank > 0 {
            return Ok(None);
        }
        value_args(n, &d)
    } else {
        n.args.iter().collect()
    };
    for a in args {
        if let Some(ax) = cell_axes(a, fresh, rank)? {
            return Ok(Some(ax));
        }
    }
    Ok(None)
}

/// `def` (an observed definition of `fresh.obs`) read at the cell `idx`,
/// spliced under the indices `scope` binds. `name` is the observed it
/// defines, or `None` ([`read_elementwise`]).
fn gather_cell<'a>(
    def: &'a Expr,
    idx: &[Expr],
    fresh: &mut Fresh<'a>,
    scope: &HashSet<String>,
    name: Option<&str>,
) -> R {
    let tax = match name {
        Some(n) => fresh.axes.get(n),
        None => cell_axes(def, fresh, idx.len())?,
    };
    let in_place = name.is_none();
    let name = name.unwrap_or("expression");
    // the definition is closed; a name it reads that an index around the
    // read site binds would be captured by it, and a global cannot be renamed
    let mut cap: Vec<String> = crate::helpers::free_vars(def)
        .into_iter()
        .filter(|n| scope.contains(n))
        .collect();
    if !in_place && !cap.is_empty() {
        cap.sort();
        let names: Vec<String> = cap.iter().map(|n| format!("`{n}`")).collect();
        return Err(InlineError(format!(
            "observed `{name}` reads {}, which an index bound around its read at a cell \
             would capture",
            names.join(", ")
        )));
    }
    // the read selects one element of the observed: one index per dimension
    if let (false, Some(sh)) = (in_place, fresh.shapes.get(name)) {
        if sh.len() != idx.len() {
            return Err(InlineError(format!(
                "observed `{name}` of rank {} is read at a cell with {} indices",
                sh.len(),
                idx.len()
            )));
        }
    }
    gather(def, idx, fresh, name, tax)
}

/// `tax` is the index sets of the observed `name`; an expression written in
/// place takes those of its first operand that names them.
fn gather<'a>(
    e: &'a Expr,
    idx: &[Expr],
    fresh: &mut Fresh<'a>,
    name: &str,
    tax: Option<&'a Vec<String>>,
) -> R {
    if !matches!(e, Expr::Variable(_) | Expr::Operator(_)) {
        return Ok(e.clone());
    }
    let r = cell_rank(e, fresh, &mut HashSet::new())?;
    if r == 0 {
        return Ok(e.clone());
    }
    if let Some(rn) = crate::operator_refs::ref_node(e) {
        let layer = crate::operator_refs::current_layer()
            .ok_or_else(|| InlineError("an operator reference with no registry in scope".into()))?;
        let d = layer
            .def(rn.name.as_deref().unwrap_or(""))
            .map_err(|e| InlineError(e.0))?;
        if d.rank == 0 {
            let mut out = rn.clone();
            for p in d.params.iter() {
                if !d.value.contains(p) || d.structural.contains(p) {
                    continue;
                }
                let Some(b) = rn.bindings.as_ref().and_then(|b| b.get(p)) else {
                    continue;
                };
                let v = gather(b, idx, fresh, name, tax)?;
                if let Some(nb) = out.bindings.as_mut() {
                    nb.insert(p.clone(), v);
                }
            }
            return Ok(Expr::operator(out));
        }
    }
    let leaf = match e {
        Expr::Variable(_) => true,
        Expr::Operator(n) => {
            crate::operator_refs::is_ref(e) || n.op == "faq" || n.op == "makearray"
        }
        _ => false,
    };
    if leaf {
        let oax = match e {
            Expr::Variable(v) => fresh.axes.get(v).map(|a| (v, a)),
            _ => None,
        };
        let mut a = vec![e.clone()];
        if let (Some(tax), Some((v, oax))) = (tax, oax) {
            a.extend(aligned_idx(oax, tax, idx, name, v)?);
            return Ok(op("index", a));
        }
        if r != idx.len() {
            let why = if r >= idx.len() {
                ""
            } else if !fresh.shapes.contains_key(name) {
                "; the observed is declared without a shape, so the operand cannot be aligned by \
                 index set"
            } else if tax.is_none() {
                "; the observed is shaped over a dimension that is not a declared index set, so \
                 the operand cannot be aligned by index set"
            } else {
                " whose index sets are not known, so it cannot be aligned by index set"
            };
            return Err(InlineError(format!(
                "observed `{name}`, read with {} indices, has an operand of rank {r}{why}",
                idx.len()
            )));
        }
        a.extend(idx.iter().cloned());
        return Ok(op("index", a));
    }
    let Expr::Operator(n) = e else {
        return Ok(e.clone());
    };
    // the children by reference (their addresses key the rank memo), then
    // the node rebuilt around the gathered ones
    let mut kids: Vec<&'a Expr> = Vec::new();
    n.for_each_child(&mut |c: &'a Expr| kids.push(c));
    let mut done = Vec::with_capacity(kids.len());
    for c in kids {
        done.push(gather(c, idx, fresh, name, tax)?);
    }
    let mut it = done.into_iter();
    Ok(map_expr_children(e, &mut |_c: &Expr| {
        it.next().expect("one per child")
    }))
}

//! Named steps on every axis (spec §4.6; the reference's steps.jl): the
//! bands of a row are composed through the observed graph rather than read
//! off the row with every observed inlined. Each observed that moves with the
//! axis is a column of the band calculus; its own definition is
//! differentiated once, and its bands onto the axis's targets are composed
//! once and memoized, so the cost grows with the number of observed, not
//! with the number of paths through them. Nothing is inlined and then
//! deduplicated, and there is no threshold.

use std::collections::{BTreeMap, HashMap, HashSet};

use earthsci_ast::{free_variables, Expr};

use crate::bands::{merge_bands, normalize_band, placeholder, Band, BandError, Ctx};
use crate::clip::{canon_index, exact_index_magnitude, index_box, RIdx};
use crate::companions::{faq_over, index_of, obs_extents, region_array, row_names_of};
use crate::emit::serialize_band;
use crate::hashcons::{map_children_shared, StructIndex};
use crate::helpers::stable_json;
use crate::helpers::{add, mul, op, skey};
use crate::jacobian::JacEntry;
use crate::jacobian::Wrt;
use crate::operator_refs::{compose, holds_guard, is_guard, ref_bands};
use crate::reductions::{conj_list, conjuncts, fresh};
use crate::system::{moving_observed, subscript_observed, SysView};
use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::ExpressionNode;
use serde_json::Value;

type R<T> = Result<T, BandError>;

/// One pass's named-step layout (steps.jl `_Steps`): `targets` the axis's
/// columns; `cols` the observed that move with them and are columns too
/// (those a column index does not need inlined); `inline` the pass's
/// inlining map (the observed a column index reads); `ctx` the band context
/// with every column's extents; `composed` and `composed_canonical` the bands
/// of each observed onto the targets, memoized by offset mode. Each
/// coefficient (full mode) is a read of the
/// band's named intermediate; `letter` the axis letter of the intermediates'
/// names; `inters` every intermediate named so far, name → (observed,
/// definition, contracted dimensions added); `partials` the reads of the
/// named direct partials (§4.6), by observed, column, direct band and
/// position, and `npartials` how many each observed has; `taken` the names
/// an intermediate's name must be clear of.
pub(crate) struct Steps {
    letter: String,
    taken: HashSet<String>,
    pub(crate) inters: HashMap<String, (String, Expr, usize)>,
    pub(crate) targets: HashSet<String>,
    pub(crate) cols: HashSet<String>,
    pub(crate) inline: HashMap<String, Expr>,
    pub(crate) obs: HashMap<String, Expr>,
    pub(crate) ctx: Ctx,
    pub(crate) scalars: HashSet<String>,
    pub(crate) co: bool,
    pub(crate) canonical_offsets: bool,
    composed: HashMap<String, Vec<JacEntry>>,
    composed_canonical: HashMap<String, Vec<JacEntry>>,
    direct: HashMap<String, Vec<JacEntry>>,
    partials: HashMap<(String, String, usize, usize), Expr>,
    npartials: HashMap<String, usize>,
    busy: HashSet<String>,
}

/// The layout of a pass over `targets`. `obs` is every observed definition
/// with the recurrences left out; `scalars` the declared scalars that are
/// not observed.
pub(crate) fn steps_setup(
    sv: &SysView,
    ctx: &Ctx,
    obs: HashMap<String, Expr>,
    targets: &HashSet<String>,
    scalars: &HashSet<String>,
    co: bool,
    letter: &str,
) -> R<Steps> {
    let mut taken: HashSet<String> = sv.variables.keys().cloned().collect();
    taken.extend(sv.index_sets.keys().cloned());
    let moving = moving_observed(&obs, targets);
    let mut sub = HashSet::new();
    let mut scan: Vec<String> = moving.iter().cloned().collect();
    scan.sort();
    subscript_observed(&mut sub, &obs, &sv.equations, &scan);
    let cols: HashSet<String> = moving.difference(&sub).cloned().collect();
    let mut ctx2 = ctx.clone();
    let mut memo = HashMap::new();
    let mut sorted: Vec<&String> = cols.iter().collect();
    sorted.sort();
    for o in sorted {
        let ext = obs_extents(o, sv, &obs, ctx, &mut memo, &mut HashSet::new())?;
        if !ext.is_empty() {
            ctx2.shapes.insert(o.clone(), ext);
        }
    }
    let inline = sub.iter().map(|n| (n.clone(), obs[n].clone())).collect();
    Ok(Steps {
        letter: letter.to_string(),
        taken,
        inters: HashMap::new(),
        targets: targets.clone(),
        cols,
        inline,
        obs,
        ctx: ctx2,
        scalars: scalars.clone(),
        co,
        canonical_offsets: false,
        composed: HashMap::new(),
        composed_canonical: HashMap::new(),
        direct: HashMap::new(),
        partials: HashMap::new(),
        npartials: HashMap::new(),
        busy: HashSet::new(),
    })
}

/// The bands of one row (`rhs`, rows `u` of shape `shape_u`) onto the
/// targets: its direct bands onto each target, and each direct band onto an
/// observed column composed with that observed's composed bands. Columns in
/// code-point order; within a column the direct bands, then the composites
/// in the order of the observed they pass through; merged and normalized.
pub(crate) fn steps_row(
    st: &mut Steps,
    u: &str,
    rhs: &Expr,
    inl: &HashMap<String, Expr>,
    shape_u: &[i64],
) -> R<Vec<JacEntry>> {
    steps_row_in(st, u, rhs, inl, shape_u, st.canonical_offsets, false)
}

/// `name_partials` (an observed's own row, full mode): each direct band's
/// coefficient onto a column observed is written over named direct partials
/// ([`steps_partials`]) before it is composed.
pub(crate) fn steps_row_in(
    st: &mut Steps,
    u: &str,
    rhs: &Expr,
    inl: &HashMap<String, Expr>,
    shape_u: &[i64],
    canonical_offsets: bool,
    name_partials: bool,
) -> R<Vec<JacEntry>> {
    let mut obs_names = None;
    // inlined, and the operands of a whole-array term aligned with `u` by
    // index-set name (`inline_row`), as on every axis
    let rhs =
        crate::jacobian::inline_row(rhs, u, inl, &mut obs_names, &st.ctx, &st.obs, &st.scalars)?;
    let mut hits: Vec<String> = free_variables(&rhs)
        .into_iter()
        .filter(|v| st.targets.contains(v) || st.cols.contains(v))
        .collect();
    hits.sort();
    let mut bycol: BTreeMap<String, Vec<Band>> = BTreeMap::new();
    for v in &hits {
        let mut raw = ref_bands(&rhs, v, &st.ctx, shape_u, st.co)?;
        if !st.co {
            // structure-only bands merge on structure alone (jacobian.rs
            // `row_bands`): one-hot lifting has rewritten the placeholder
            for b in raw.iter_mut() {
                b.coef = placeholder();
            }
        }
        let bs: Vec<Band> = merge_bands(raw).iter().map(normalize_band).collect();
        if st.targets.contains(v) {
            bycol.entry(v.clone()).or_default().extend(bs);
            continue;
        }
        check_cell_read(&bs, v, &st.ctx)?;
        // A canonical inner band is equivalent at integer index bindings.
        // Keep the original spelling if this read can substitute other values.
        let exact = canonical_offsets
            && bs.iter().all(|b| {
                let bounds = index_box(b);
                b.cidx
                    .iter()
                    .all(|c| exact_index_magnitude(c, &bounds).is_some())
            });
        let inner = steps_composed_in(st, v, exact)?;
        let bs = if name_partials && !inner.is_empty() {
            steps_partials(st, u, v, bs, shape_u)
        } else {
            bs
        };
        let mut ws: Vec<String> = inner.iter().map(|e| e.v.clone()).collect();
        ws.sort();
        ws.dedup();
        for w in ws {
            let ib: Vec<Band> = inner
                .iter()
                .filter(|e| e.v == w)
                .map(|e| e.band.clone())
                .collect();
            let got = compose(&bs, &ib, st.co)?;
            bycol
                .entry(w)
                .or_default()
                .extend(got.iter().map(|x| steps_sum_free(x, st.co)));
        }
    }
    let mut out = Vec::new();
    for (w, mut bs) in bycol {
        // Direct and composed bands must use the same column spelling.
        if canonical_offsets {
            for b in &mut bs {
                let bounds = index_box(b);
                for c in &mut b.cidx {
                    *c = canon_index(c, &bounds);
                }
            }
        }
        for b in merge_bands(steps_combine(bs, st.co)) {
            out.push(JacEntry {
                u: u.to_string(),
                v: w.clone(),
                band: normalize_band(&b),
            });
        }
    }
    Ok(out)
}

/// A kept observed is read with one index per dimension of its shape:
/// another arity selects no cell, refused as inlining refuses it (steps.jl
/// `_check_cell_read`).
pub(crate) fn check_cell_read(bs: &[Band], v: &str, ctx: &Ctx) -> R<()> {
    if let Some(sh) = ctx.shapes.get(v) {
        if let Some(b) = bs.iter().find(|b| b.cidx.len() != sh.len()) {
            return Err(BandError(format!(
                "observed `{v}` of rank {} is read at a cell with {} indices",
                sh.len(),
                b.cidx.len()
            )));
        }
    }
    Ok(())
}

/// The DIRECT bands of one row (`rhs`, rows `u` of shape `shape_u`) onto
/// the pass's columns, targets and column observed alike, nothing composed
/// (§4.6's direct bands): what a product document reads (§9.1), each
/// observed a node of it. Columns in code-point order, each column's bands
/// merged and normalized (steps.jl `_steps_direct_row`).
pub(crate) fn steps_direct_row(
    st: &Steps,
    u: &str,
    rhs: &Expr,
    inl: &HashMap<String, Expr>,
    shape_u: &[i64],
) -> R<Vec<JacEntry>> {
    let mut obs_names = None;
    let rhs =
        crate::jacobian::inline_row(rhs, u, inl, &mut obs_names, &st.ctx, &st.obs, &st.scalars)?;
    let mut hits: Vec<String> = free_variables(&rhs)
        .into_iter()
        .filter(|v| st.targets.contains(v) || st.cols.contains(v))
        .collect();
    hits.sort();
    let mut out = Vec::new();
    for v in &hits {
        let bs: Vec<Band> = merge_bands(ref_bands(&rhs, v, &st.ctx, shape_u, st.co)?)
            .iter()
            .map(normalize_band)
            .collect();
        if !st.targets.contains(v) {
            check_cell_read(&bs, v, &st.ctx)?;
        }
        out.extend(bs.into_iter().map(|band| JacEntry {
            u: u.to_string(),
            v: v.clone(),
            band,
        }));
    }
    Ok(out)
}

/// The direct bands of column observed `o`'s own row, computed once
/// (steps.jl `_steps_direct!`).
pub(crate) fn steps_direct(st: &mut Steps, o: &str) -> R<Vec<JacEntry>> {
    if let Some(hit) = st.direct.get(o) {
        return Ok(hit.clone());
    }
    let (rhs, inl, shape) = steps_obs_row(st, o);
    let out = steps_direct_row(st, o, &rhs, &inl, &shape)?;
    st.direct.insert(o.to_string(), out.clone());
    Ok(out)
}

/// The row of observed `o` (its definition over its shape, as a companion
/// row is written, §4.2): `(rhs, inlining map, shape)` (steps.jl
/// `_steps_obs_row`).
pub(crate) fn steps_obs_row(st: &Steps, o: &str) -> (Expr, HashMap<String, Expr>, Vec<i64>) {
    let shape = st.ctx.shapes.get(o).cloned().unwrap_or_default();
    let def = st.obs[o].clone();
    let mut inl = st.inline.clone();
    let rhs = match &def {
        Expr::Operator(dn)
            if dn.op == "faq"
                && dn.join.is_some()
                && !shape.is_empty()
                && dn
                    .output_idx
                    .as_ref()
                    .is_some_and(|oi| oi.len() == shape.len()) =>
        {
            // Keep the joined definition's binders and literal singleton axes.
            def
        }
        _ => {
            let rhs = if shape.is_empty() {
                Expr::Variable(o.to_string())
            } else {
                let names = row_names_of(&def, shape.len());
                faq_over(
                    &names,
                    &shape,
                    index_of(o, names.iter().map(|n| Expr::Variable(n.clone())).collect()),
                )
            };
            inl.insert(o.to_string(), def);
            rhs
        }
    };
    (rhs, inl, shape)
}

/// The composed bands of observed `o` onto the targets, computed once: the
/// bands of `o`'s own row (its definition over its shape, as a companion
/// row is written, §4.2) by [`steps_row`].
pub(crate) fn steps_composed(st: &mut Steps, o: &str) -> R<Vec<JacEntry>> {
    steps_composed_in(st, o, st.canonical_offsets)
}

fn steps_composed_in(st: &mut Steps, o: &str, canonical_offsets: bool) -> R<Vec<JacEntry>> {
    let composed = if canonical_offsets {
        &st.composed_canonical
    } else {
        &st.composed
    };
    if let Some(hit) = composed.get(o) {
        return Ok(hit.clone());
    }
    if st.busy.contains(o) {
        return Err(BandError(format!(
            "cyclic observed definition through `{o}`"
        )));
    }
    st.busy.insert(o.to_string());
    let (rhs, inl, shape) = steps_obs_row(st, o);
    let co = st.co;
    let out = steps_row_in(st, o, &rhs, &inl, &shape, canonical_offsets, co);
    st.busy.remove(o);
    let mut out = out?;
    if st.co {
        out = steps_name(st, o, &shape, out);
    }
    let composed = if canonical_offsets {
        &mut st.composed_canonical
    } else {
        &mut st.composed
    };
    composed.insert(o.to_string(), out.clone());
    Ok(out)
}

// ── named intermediates (full mode) ─────────────────────────────────────────

/// The composed bands of observed `o` in their canonical order (the
/// code-point order of each band's structure-only entry written as stable
/// JSON), each coefficient that is not a literal written once as a named
/// intermediate `_d<letter>_<o>_<k>` (k its 1-based position) and replaced
/// by a read of it at the band's row and contracted names. One intermediate
/// per BAND, never one per (column, column index): two bands of one column
/// index may overlap with different `where`, and a summed definition read by
/// each would count the overlap twice (steps.jl `_steps_name!`).
fn steps_name(st: &mut Steps, o: &str, shape: &[i64], bands: Vec<JacEntry>) -> Vec<JacEntry> {
    let key = |en: &JacEntry| {
        let mut v = serialize_band(en);
        if let Value::Object(m) = &mut v {
            m.remove("coef");
        }
        stable_json(&v)
    };
    let mut keyed: Vec<(String, JacEntry)> = bands.into_iter().map(|en| (key(&en), en)).collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::new();
    for (k, (_, en)) in keyed.into_iter().enumerate() {
        if matches!(en.band.coef, Expr::Integer(_) | Expr::Number(_)) {
            out.push(en);
            continue;
        }
        let name = inter_name(st, o, k + 1);
        let dims = inter_dims(&en.band, shape);
        let def = inter_definition(&en.band, &dims, None);
        st.inters.insert(name.clone(), (o.to_string(), def, 1));
        let mut b = en.band.clone();
        b.coef = inter_read(&name, &dims);
        out.push(JacEntry {
            u: en.u,
            v: en.v,
            band: b,
        });
    }
    out
}

/// `_d<letter>_<o>_<k>`; for a scoped `P.v`, `P._d<letter>_<v>_<k>`; `_`
/// appended until clear of every variable and index-set name of the source.
fn inter_name(st: &mut Steps, o: &str, k: usize) -> String {
    let base = match o.rfind('.') {
        None => format!("_d{}_{o}_{k}", st.letter),
        Some(i) => format!("{}._d{}_{}_{k}", &o[..i], st.letter, &o[i + 1..]),
    };
    fresh(&mut st.taken, &base, "_")
}

/// One dimension of an intermediate: its name, box and whole extent.
type Dim = (String, (i64, i64), i64);

/// The dimensions of a band's intermediate: the band's row names (in row
/// order) and then contracted names that its coefficient or `where` reads,
/// each with its box and its whole extent. Only those: an intermediate
/// depends on what its coefficient depends on (steps.jl `_inter_dims`).
fn inter_dims(b: &Band, shape: &[i64]) -> Vec<Dim> {
    let mut fv: HashSet<String> = free_variables(&b.coef).into_iter().collect();
    if let Some(g) = &b.guard {
        fv.extend(free_variables(g));
    }
    let mut dims = Vec::new();
    for (d, r) in b.ridx.iter().enumerate() {
        if let RIdx::Name(n) = r {
            if fv.contains(n) {
                dims.push((n.clone(), b.rows[d], shape[d]));
            }
        }
    }
    for (n, lo, hi) in &b.contracted {
        if fv.contains(n) {
            dims.push((n.clone(), (*lo, *hi), *hi));
        }
    }
    dims
}

/// The read of intermediate `name` at its dimensions' names.
fn inter_read(name: &str, dims: &[Dim]) -> Expr {
    if dims.is_empty() {
        Expr::Variable(name.to_string())
    } else {
        index_of(
            name,
            dims.iter()
                .map(|(n, _, _)| Expr::Variable(n.clone()))
                .collect(),
        )
    }
}

/// The definition of a band's intermediate over its dimensions: one `faq`
/// when the box is the whole extent, else the `makearray` of zero over the
/// whole extent and the box over it, read at each cell (steps.jl
/// `_inter_definition`).
fn inter_definition(b: &Band, dims: &[Dim], sets: Option<&[Option<String>]>) -> Expr {
    let body = match &b.guard {
        None => b.coef.clone(),
        Some(g) => op("ifelse", vec![g.clone(), b.coef.clone(), Expr::Integer(0)]),
    };
    if dims.is_empty() {
        return body;
    }
    let names: Vec<String> = dims.iter().map(|(n, _, _)| n.clone()).collect();
    let bx: Vec<(i64, i64)> = dims.iter().map(|(_, b, _)| *b).collect();
    let full: Vec<i64> = dims.iter().map(|(_, _, n)| *n).collect();
    let faq = |bx: &[(i64, i64)]| -> Expr {
        let ranges: HashMap<String, RangeSpec> = names
            .iter()
            .zip(bx)
            .enumerate()
            .map(|(i, (n, (lo, hi)))| {
                let r = match sets.and_then(|s| s[i].clone()) {
                    Some(from) => RangeSpec::IndexSetRef { from, of: None },
                    None => RangeSpec::Interval([*lo, *hi]),
                };
                (n.clone(), r)
            })
            .collect();
        Expr::operator(ExpressionNode {
            op: "faq".into(),
            output_idx: Some(names.clone()),
            expr: Some(Box::new(body.clone())),
            ranges: Some(ranges),
            ..Default::default()
        })
    };
    if bx
        .iter()
        .zip(&full)
        .all(|((lo, hi), n)| *lo == 1 && hi == n)
    {
        return faq(&bx);
    }
    region_array(
        vec![
            full.iter().map(|n| [1, *n]).collect(),
            bx.iter().map(|(lo, hi)| [*lo, *hi]).collect(),
        ],
        vec![Expr::Integer(0), faq(&bx)],
        &full,
    )
}

// ── direct partials named once (full mode) ──────────────────────────────────

/// The direct bands `bs` of observed `o`'s row (shape `shape`) onto column
/// observed `v`, each coefficient written over named direct partials: its
/// maximal sub-terms that hold no guard are replaced by reads of an
/// intermediate `_dd<letter>_<o>_<k>` over the band's names that the partial
/// reads (§4.6), a sub-term under guards named together with them. The
/// coefficient keeps its guards, so each composite keeps the
/// guarded form of §4.6's composition, and the partial is computed once,
/// over its own names, however many composites read it and whatever
/// dimensions the inner bands add. A band carrying a join or a `where` keeps its
/// coefficient (steps.jl `_steps_partials!`).
fn steps_partials(st: &mut Steps, o: &str, v: &str, bs: Vec<Band>, shape: &[i64]) -> Vec<Band> {
    let mut out = Vec::with_capacity(bs.len());
    for (j, b) in bs.into_iter().enumerate() {
        if b.join.is_some() || b.guard.is_some() {
            out.push(b);
            continue;
        }
        let mut names: HashMap<_, _> = b
            .contracted
            .iter()
            .map(|(n, lo, hi)| (n, (*lo, *hi)))
            .collect();
        for (r, bounds) in b.ridx.iter().zip(&b.rows) {
            if let RIdx::Name(n) = r {
                names.insert(n, *bounds);
            }
        }
        let mut pos = 0usize;
        let coef = name_partials(&b.coef, &mut Vec::new(), &mut |x: &Expr, held: &[Held]| {
            if plain_term(x) {
                return x.clone();
            }
            pos += 1;
            let key = (o.to_string(), v.to_string(), j + 1, pos);
            partial_read(st, o, key, x, under(held, x, &names), &b, shape)
        });
        let mut nb = b;
        nb.coef = coef;
        out.push(nb);
    }
    out
}

/// A condition a sub-term stands under, and the branch it is in.
type Held = (Expr, bool);

/// `e` with its maximal sub-terms that hold no guard replaced by `namer(x,
/// held)`, `held` the conditions `x` stands under, outermost first. A product
/// with a guard factor is written with its other factors in the guard's
/// branches first, as [`guarded_mul`] composes it (steps.jl
/// `_name_partials`).
///
/// [`guarded_mul`]: crate::operator_refs::guarded_mul
fn name_partials(
    e: &Expr,
    held: &mut Vec<Held>,
    namer: &mut dyn FnMut(&Expr, &[Held]) -> Expr,
) -> Expr {
    let n = match e {
        Expr::Operator(n) if holds_guard(e) => n,
        _ => return namer(e, held),
    };
    match n.op.as_str() {
        "ifelse" => {
            let mut args = vec![n.args[0].clone()];
            for (k, taken) in [(1, true), (2, false)] {
                held.push((n.args[0].clone(), taken));
                args.push(name_partials(&n.args[k], held, namer));
                held.pop();
            }
            op("ifelse", args)
        }
        "/" => {
            let num = name_partials(&n.args[0], held, namer);
            op("/", vec![num, namer(&n.args[1], held)])
        }
        _ => {
            if let (true, Some(k)) = (n.op == "*", n.args.iter().position(is_guard)) {
                let Expr::Operator(g) = &n.args[k] else {
                    unreachable!("a guard is an operator")
                };
                let branch = |x: &Expr| {
                    let mut f = n.args.clone();
                    f[k] = x.clone();
                    mul(f)
                };
                let moved = vec![g.args[0].clone(), branch(&g.args[1]), branch(&g.args[2])];
                return name_partials(&op("ifelse", moved), held, namer);
            }
            let args = n.args.iter().map(|a| name_partials(a, held, namer));
            op(&n.op, args.collect())
        }
    }
}

/// Leave independent row equalities to the reader only if their selected
/// branches have a common witness in the band's interval.
fn under(held: &[Held], x: &Expr, names: &HashMap<&String, (i64, i64)>) -> Expr {
    if held.is_empty() {
        return x.clone();
    }
    let mut reads = free_variables(x);
    let mut groups = HashMap::new();
    let mut kept = vec![true; held.len()];
    for (i, (c, taken)) in held.iter().enumerate() {
        if let Expr::Operator(node) = c {
            if let [Expr::Variable(n), Expr::Integer(k)] = node.args.as_slice() {
                if matches!(node.op.as_str(), "==" | "!=") && names.contains_key(n) {
                    groups.entry(n).or_insert_with(Vec::new).push((
                        i,
                        *k,
                        *taken == (node.op == "=="),
                    ));
                    continue;
                }
            }
        }
        reads.extend(free_variables(c));
    }
    for (n, group) in groups {
        if reads.contains(n) {
            continue;
        }
        let (mut lo, mut hi) = names[n];
        let mut excluded = HashSet::new();
        for &(_, k, equal) in &group {
            if equal {
                lo = lo.max(k);
                hi = hi.min(k);
            } else {
                excluded.insert(k);
            }
        }
        if lo <= hi && excluded.iter().filter(|&&k| lo <= k && k <= hi).count() as i64 <= hi - lo {
            for (i, _, _) in group {
                kept[i] = false;
            }
        }
    }
    let mut x = x.clone();
    for ((c, taken), _) in held.iter().zip(&kept).rev().filter(|(_, keep)| **keep) {
        let zero = Expr::Integer(0);
        let (a, b) = if *taken { (x, zero) } else { (zero, x) };
        x = op("ifelse", vec![c.clone(), a, b]);
    }
    x
}

/// Whether `x` is a literal, a name or a read of a variable at names and
/// literals: a sub-term that is read as it is, never named.
fn plain_term(x: &Expr) -> bool {
    match x {
        Expr::Integer(_) | Expr::Number(_) | Expr::Variable(_) => true,
        Expr::Operator(n) => {
            n.op == "index"
                && matches!(n.args.first(), Some(Expr::Variable(_)))
                && n.args[1..]
                    .iter()
                    .all(|a| matches!(a, Expr::Variable(_) | Expr::Integer(_)))
        }
    }
}

/// The read of the direct partial of sub-term `x` of band `b` of observed
/// `o`, defined as `gated` (`x` under its conditions) and named once at `key`
/// (observed, column, band, position) (steps.jl `_partial_read!`).
fn partial_read(
    st: &mut Steps,
    o: &str,
    key: (String, String, usize, usize),
    x: &Expr,
    gated: Expr,
    b: &Band,
    shape: &[i64],
) -> Expr {
    if let Some(hit) = st.partials.get(&key) {
        return hit.clone();
    }
    let pb = Band {
        rows: b.rows.clone(),
        ridx: b.ridx.clone(),
        cidx: b.cidx.clone(),
        coef: gated,
        contracted: b.contracted.clone(),
        guard: None,
        join: None,
    };
    let dims = inter_dims(&pb, shape);
    if dims.iter().any(|(_, bx, n)| *bx != (1, *n))
        && b.contracted
            .iter()
            .any(|(n, _, _)| dims.iter().any(|(d, _, _)| d == n))
    {
        return x.clone();
    }
    let k = st.npartials.get(o).copied().unwrap_or(0) + 1;
    st.npartials.insert(o.to_string(), k);
    let base = match o.rfind('.') {
        None => format!("_dd{}_{o}_{k}", st.letter),
        Some(i) => format!("{}._dd{}_{}_{k}", &o[..i], st.letter, &o[i + 1..]),
    };
    let name = fresh(&mut st.taken, &base, "_");
    let sets = partial_sets(&st.ctx, o, &key.1, &pb, &dims);
    let def = inter_definition(&pb, &dims, sets.as_deref());
    st.inters.insert(name.clone(), (o.to_string(), def, 1));
    let read = inter_read(&name, &dims);
    st.partials.insert(key, read.clone());
    read
}

/// The index set each dimension of a direct partial of observed `o` onto
/// column `v` runs over, when the partial runs over the whole of every
/// dimension: a row dimension runs over the set `o`'s axis names there
/// (`ctx.axes`), a contracted one over the set `v`'s axis names where the
/// band's column index is that name, each when the set's size is the
/// dimension's extent; any other over its interval (`None`). A partial's
/// definition may read its names only through operator references, so its
/// ranges name the sets a reader would otherwise find from a subscripted
/// read (esm-spec §4.3.4). `None` when a box is narrower than its dimension
/// (steps.jl `_partial_sets`).
fn partial_sets(
    ctx: &Ctx,
    o: &str,
    v: &str,
    b: &Band,
    dims: &[Dim],
) -> Option<Vec<Option<String>>> {
    if !dims.iter().all(|(_, bx, n)| *bx == (1, *n)) {
        return None;
    }
    let none = Vec::new();
    let ao = ctx.axes.get(o).unwrap_or(&none);
    let av = ctx.axes.get(v).unwrap_or(&none);
    let out: Vec<Option<String>> = dims
        .iter()
        .map(|(n, _, ext)| {
            let set = match b
                .ridx
                .iter()
                .position(|r| matches!(r, RIdx::Name(x) if x == n))
            {
                Some(d) => ao.get(d),
                None => b
                    .cidx
                    .iter()
                    .position(|c| matches!(c, Expr::Variable(x) if x == n))
                    .and_then(|c| av.get(c)),
            }?;
            (ctx.index_sets.get(set).copied() == Some(*ext)).then(|| set.clone())
        })
        .collect();
    out.iter().any(Option::is_some).then_some(out)
}

// ── the intermediates a band list reads ─────────────────────────────────────

/// The axis and observed of intermediate name `n`, or `None` (steps.jl
/// `_inter_parse`).
/// The observed a companion name `_dt_<o>` (`P._dt_<v>` for `P.v`) is of,
/// or `None` for another name (steps.jl `_dt_observed`).
pub(crate) fn dt_observed(n: &str) -> Option<String> {
    let (scope, base) = match n.rfind('.') {
        None => ("", n),
        Some(i) => (&n[..=i], &n[i + 1..]),
    };
    base.strip_prefix("_dt_").map(|o| format!("{scope}{o}"))
}

pub(crate) fn inter_parse(n: &str) -> Option<(Wrt, String)> {
    let (scope, base) = match n.rfind('.') {
        None => ("", n),
        Some(i) => (&n[..=i], &n[i + 1..]),
    };
    // a named step `_d<letter>_…` or a named direct partial `_dd<letter>_…`
    let body = base
        .strip_prefix("_dd")
        .or_else(|| base.strip_prefix("_d"))?;
    let wrt = match body.get(..2)? {
        "u_" => Wrt::States,
        "p_" => Wrt::Parameters,
        "f_" => Wrt::Forcing,
        _ => return None,
    };
    let rest = body[2..].trim_end_matches('_');
    let (mid, k) = rest.rsplit_once('_')?;
    if k.is_empty() || !k.bytes().all(|c| c.is_ascii_digit()) || mid.is_empty() {
        return None;
    }
    Some((wrt, format!("{scope}{mid}")))
}

/// Every named intermediate the coefficients and `where` of `bands` read,
/// directly or through another intermediate's definition, as `(name,
/// observed, definition, added contracted dimensions)`, in the code-point
/// order of the observed, then of the name: the time companions (§4.2) and
/// the named steps of the other axes (§4.6) (steps.jl `_intermediates`).
pub(crate) fn intermediates(
    sv: &SysView,
    bands: &[&Band],
    forcing: Option<&[String]>,
) -> R<Vec<(String, String, Expr, usize)>> {
    // A name of the intermediates' form that is a variable of the view (a
    // derived document's intermediate, now an ordinary observed of a document
    // differentiated again) is that variable: this pass named its own
    // intermediates clear of it (`inter_name`).
    let isinter = |n: &str| !sv.variables.contains_key(n) && inter_parse(n).is_some();
    let mut work: Vec<String> = Vec::new();
    for b in bands {
        for x in std::iter::once(&b.coef).chain(b.guard.iter()) {
            for n in free_variables(x) {
                if isinter(&n) {
                    work.push(n.clone());
                }
                // a time pair's companion of a named intermediate (§4.4)
                if let Some(o) = dt_observed(&n) {
                    if isinter(&o) {
                        work.push(o);
                    }
                }
            }
        }
    }
    if work.is_empty() {
        return Ok(
            crate::companions::time_companions(sv, bands, &HashMap::new())?
                .into_iter()
                .map(|(n, o, d)| (n, o, d, 0))
                .collect(),
        );
    }
    let ctx = crate::system::ctx_of(sv)?;
    let obs = crate::system::observed_defs(sv)?;
    let recs = crate::recurrence::recurrences(sv, &obs, &ctx)?;
    let scalars = crate::jacobian::declared_scalars(sv, &obs);
    let mut nr = obs.clone();
    for r in &recs {
        nr.remove(&r.name);
    }
    // A pair's second-axis step of a first-axis intermediate (§4.4) is named
    // after that intermediate (`_dp__du_o_1_1`): the intermediates whose
    // observed is a source observed are resolved first, then those over them,
    // each level's passes taking the levels below as observed (steps.jl).
    fn level(n: &str, isinter: &dyn Fn(&str) -> bool) -> usize {
        let (_, o) = inter_parse(n).expect("an intermediate name");
        if isinter(&o) {
            1 + level(&o, isinter)
        } else {
            0
        }
    }
    fn chain(acc: &mut Vec<String>, n: String, isinter: &dyn Fn(&str) -> bool) {
        let (_, o) = inter_parse(&n).expect("an intermediate name");
        acc.push(n);
        if isinter(&o) {
            chain(acc, o, isinter);
        }
    }
    let level = |n: &str| level(n, &isinter);
    let chain = |acc: &mut Vec<String>, n: String| chain(acc, n, &isinter);
    let mut passes: HashMap<(Wrt, usize), Steps> = HashMap::new();
    let mut defs: BTreeMap<String, (String, Expr, usize)> = BTreeMap::new();
    let mut pending: Vec<String> = Vec::new();
    for n in work {
        chain(&mut pending, n);
    }
    while !pending.is_empty() {
        let lv = pending.iter().map(|n| level(n)).min().unwrap();
        passes.retain(|k, _| k.1 <= lv);
        let mut here: Vec<String> = pending.iter().filter(|n| level(n) == lv).cloned().collect();
        pending.retain(|n| level(n) != lv);
        while let Some(n) = here.pop() {
            if defs.contains_key(&n) {
                continue;
            }
            let (wrt, o) = inter_parse(&n).expect("parsed above");
            let key = (wrt, lv);
            let st = match passes.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let mut o2 = nr.clone();
                    if lv > 0 {
                        o2.extend(defs.iter().map(|(m, (_, d, _))| (m.clone(), d.clone())));
                    }
                    let mut tset: HashSet<String> =
                        crate::jacobian::targets(sv, wrt, forcing, &obs)?
                            .into_iter()
                            .collect();
                    // a single axis's pass has its active recurrences as
                    // columns (jacobian.rs `extended_pass_in`): the same
                    // pass, so the same names
                    if lv == 0 && !recs.is_empty() {
                        let act = crate::recurrence::active(&recs, &obs, &tset);
                        tset.extend(act.into_iter().map(|r| r.name));
                    }
                    let letter = match wrt {
                        Wrt::States => "u",
                        Wrt::Parameters => "p",
                        _ => "f",
                    };
                    e.insert(steps_setup(sv, &ctx, o2, &tset, &scalars, true, letter)?)
                }
            };
            if !st.inters.contains_key(&n) {
                steps_composed(st, &o)?;
            }
            let hit = st.inters.get(&n).cloned().ok_or_else(|| {
                BandError(format!("no named intermediate `{n}` (observed `{o}`)"))
            })?;
            for m in free_variables(&hit.1) {
                if !isinter(&m) || defs.contains_key(&m) {
                    continue;
                }
                if level(&m) == lv {
                    here.push(m);
                } else {
                    chain(&mut pending, m);
                }
            }
            defs.insert(n, hit);
        }
    }
    let extra: HashMap<String, Expr> = defs
        .iter()
        .map(|(n, (_, d, _))| (n.clone(), d.clone()))
        .collect();
    let mut out: Vec<(String, String, Expr, usize)> =
        crate::companions::time_companions(sv, bands, &extra)?
            .into_iter()
            .map(|(n, o, d)| (n, o, d, 0))
            .collect();
    for (n, (o, d, c)) in defs {
        out.push((n, o, d, c));
    }
    out.sort_by(|a, b| (&a.1, &a.0).cmp(&(&b.1, &b.0)));
    Ok(out)
}

/// A composite's contracted names that its column indices do not read are
/// summed into its coefficient: a scalar `faq` (reduce `+`) over their
/// ranges whose filter is the `where` conjuncts that read them (in order);
/// the other conjuncts stay the band's `where` (steps.jl `_steps_sum_free`).
pub(crate) fn steps_sum_free(b: &Band, co: bool) -> Band {
    if b.contracted.is_empty() {
        return b.clone();
    }
    // a joined name is never summed away
    let mut read: HashSet<String> = crate::bands::join_names(b).into_iter().collect();
    for c in &b.cidx {
        read.extend(free_variables(c));
    }
    let free: HashSet<String> = b
        .contracted
        .iter()
        .filter(|(n, _, _)| !read.contains(n))
        .map(|(n, _, _)| n.clone())
        .collect();
    if free.is_empty() {
        return b.clone();
    }
    let mut keep = Vec::new();
    let mut filt = Vec::new();
    if let Some(g) = &b.guard {
        for c in conjuncts(g) {
            if free_variables(&c).iter().any(|n| free.contains(n)) {
                filt.push(c);
            } else {
                keep.push(c);
            }
        }
    }
    let con: Vec<(String, i64, i64)> = b
        .contracted
        .iter()
        .filter(|(n, _, _)| !free.contains(n))
        .cloned()
        .collect();
    let coef = if co {
        let ranges: HashMap<String, RangeSpec> = b
            .contracted
            .iter()
            .filter(|(n, _, _)| free.contains(n))
            .map(|(n, lo, hi)| (n.clone(), RangeSpec::Interval([*lo, *hi])))
            .collect();
        Expr::operator(ExpressionNode {
            op: "faq".into(),
            output_idx: Some(Vec::new()),
            reduce: Some("+".into()),
            expr: Some(Box::new(b.coef.clone())),
            ranges: Some(ranges),
            filter: conj_list(filt).map(Box::new),
            ..Default::default()
        })
    } else {
        placeholder()
    };
    normalize_band(&Band {
        rows: b.rows.clone(),
        ridx: b.ridx.clone(),
        cidx: b.cidx.clone(),
        coef,
        contracted: con,
        guard: conj_list(keep),
        join: b.join.clone(),
    })
}

/// Bands of one column with the same structure (rows, row names, column
/// indices, contracted dimensions and `where`), reached by different paths
/// through the observed graph, combined into the first of them: their
/// coefficients summed (an n-ary `+`, in order) and the terms on one
/// condition merged ([`merge_conditions`]), or, structure-only, kept once (steps.jl `_steps_combine`).
pub(crate) fn steps_combine(bs: Vec<Band>, co: bool) -> Vec<Band> {
    type Key = (
        Vec<(i64, i64)>,
        Vec<RIdx>,
        Vec<String>,
        Vec<(String, i64, i64)>,
        Option<String>,
        Option<String>,
    );
    let mut order: Vec<Key> = Vec::new();
    let mut groups: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
    for (i, b) in bs.iter().enumerate() {
        let k = (
            b.rows.clone(),
            b.ridx.clone(),
            b.cidx.iter().map(skey).collect(),
            b.contracted.clone(),
            b.guard.as_ref().map(skey),
            b.join.as_ref().map(|j| j.key()),
        );
        if !groups.contains_key(&k) {
            order.push(k.clone());
        }
        groups.entry(k).or_default().push(i);
    }
    let mut out = Vec::new();
    for k in order {
        let idx = &groups[&k];
        let mut b = bs[idx[0]].clone();
        if co {
            if idx.len() > 1 {
                b.coef = op("+", idx.iter().map(|&i| bs[i].coef.clone()).collect());
            }
            b.coef = merge_conditions(&b.coef, &mut StructIndex::new());
        }
        out.push(b);
    }
    out
}

/// `e` with the terms of each sum that are an `ifelse` on one condition
/// written as one `ifelse` (§4.6): at the place of the first, each branch the
/// sum of the terms' branches in order, itself merged. A sum no two terms of
/// which share a condition is kept as it is written (steps.jl
/// `_merge_conditions`).
fn merge_conditions(e: &Expr, ix: &mut StructIndex) -> Expr {
    let r = map_children_shared(e, &mut |x| merge_conditions(x, ix));
    match &r {
        Expr::Operator(n) if n.op == "+" && n.args.len() > 1 => merge_sum(&r, ix),
        _ => r,
    }
}

fn merge_sum(e: &Expr, ix: &mut StructIndex) -> Expr {
    let Expr::Operator(n) = e else {
        return e.clone();
    };
    let mut terms: Vec<&Expr> = Vec::new();
    for a in &n.args {
        match a {
            Expr::Operator(s) if s.op == "+" => terms.extend(&s.args),
            _ => terms.push(a),
        }
    }
    let mut at: HashMap<usize, usize> = HashMap::new(); // condition → its place in `groups`
    let mut groups: Vec<Vec<&Expr>> = Vec::new();
    for &x in &terms {
        let k = match x {
            Expr::Operator(s) if s.op == "ifelse" => {
                *at.entry(ix.sid(&s.args[0])).or_insert(groups.len())
            }
            _ => groups.len(),
        };
        match groups.get_mut(k) {
            Some(g) => g.push(x),
            None => groups.push(vec![x]),
        }
    }
    if groups.len() == terms.len() {
        return e.clone();
    }
    let arg = |x: &Expr, i: usize| match x {
        Expr::Operator(s) => s.args[i].clone(),
        _ => unreachable!("a merged term is an `ifelse`"),
    };
    let merged = groups.iter().map(|g| {
        if g.len() == 1 {
            return g[0].clone();
        }
        let mut branch = |i| {
            let s = add(g.iter().map(|x| arg(x, i)).collect());
            match &s {
                Expr::Operator(m) if m.op == "+" => merge_sum(&s, ix),
                _ => s,
            }
        };
        let (a, b) = (branch(1), branch(2));
        op("ifelse", vec![arg(g[0], 0), a, b])
    });
    add(merged.collect())
}

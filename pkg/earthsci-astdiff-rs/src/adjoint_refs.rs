//! Operator-use nodes and adjoint definitions (esm-jacobian-spec.md §3.6,
//! §9.1, §9.3; the reference's adjoint_refs.jl, which documents the design
//! in full): the reverse sweep through an array operator reference without
//! expanding it.
//!
//! In the `Jᵀλ` document an array reference whose arguments read the pass's
//! columns only as bare names is a node of the pass, a **use node**: its
//! cotangent is formed once from its readers' bands, and carried onto each
//! argument's column by ONE reference to the definition's **adjoint
//! definition** `<D>.vjp_<p>@<shape>`, the §9.3 terms of D's own bands with
//! respect to `p` written once in D's index space, generic in D's parameter
//! names, with the cotangent a parameter.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use earthsci_ast::{free_variables, Expr};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::bands::{bands_in, merge_bands, normalize_band, Band, BandError, Ctx};
use crate::branches::simp;
use crate::clip::{index_box, RIdx};
use crate::eval_cse::Defs;
use crate::helpers::{is_zero, ser_expr, skey};
use crate::inline::{all_names, binders};
use crate::jacobian::{inline_row, JacEntry, Wrt};
use crate::operator_refs::{
    abstract_refs, adjoint_param_tag, holds_guard, is_ref, key_text, ref_bands_skip, ref_node,
    restore_band, shape_tag, used_params, with_layer, DefInfo, RefLayer, ShapeKey,
};
use crate::products::{
    covers_column, guard_fold, kahn, rho, row_names, sfold, shift_of, sop, sread, ssubst,
    strong_zero, ProductPass,
};
use crate::reductions::fresh;
use crate::stencil_nodes::{is_stored_node, written_name};
use crate::steps::{check_cell_read, steps_obs_row, Steps};

type R<T> = Result<T, BandError>;

/// A cell box: per dimension its `[lo, hi]`.
type CellBox = Vec<(i64, i64)>;

/// The extents of parameter `p` in a shape key (`[6, 4]`), empty when `p`
/// is not an array parameter of it.
fn sk_extents(sk: &ShapeKey, p: &str) -> Vec<i64> {
    sk.iter()
        .find(|(q, _)| q == p)
        .map(|(_, v)| {
            v.trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect()
        })
        .unwrap_or_default()
}

// ── adjoint definitions (§3.6) ──────────────────────────────────────────────

/// The adjoint definition of array definition `d`'s bands with respect to
/// its parameter `p` at binding shape `sk` (§3.6; adjoint_refs.jl
/// `_adjoint_def!`): `<D>.vjp_<p>@<shape>` (`.strong` before the `@` when
/// strong in the cotangent read), over the parameters of D its body reads
/// and a cotangent parameter `cot`, last. `None` when no band has a cell in
/// extent, or a band has a `where`, a join, a column index not a shifted
/// row name or a literal, or a reduced name its contribution does not read.
/// Registered once.
pub(crate) fn adjoint_def(
    l: &RefLayer,
    d: &DefInfo,
    sk: &ShapeKey,
    p: &str,
    strong: bool,
) -> R<Option<String>> {
    let key = format!("{}\0{}\0{}\0{}", d.name, key_text(sk), p, strong);
    if let Some(hit) = l.adjoint_memo(&key) {
        return Ok(hit);
    }
    // Memoize ineligibility only when generation returns normally.
    let result = build_adjoint_def(l, d, sk, p, strong)?;
    l.set_adjoint_memo(key, result.clone());
    Ok(result)
}

fn build_adjoint_def(
    l: &RefLayer,
    d: &DefInfo,
    sk: &ShapeKey,
    p: &str,
    strong: bool,
) -> R<Option<String>> {
    if d.rank == 0 {
        return Err(BandError(format!(
            "`{}` is a scalar definition; it has no adjoint definition",
            d.name
        )));
    }
    let bs = l.def_bands(d, sk, p, true)?;
    let nonzero = || bs.iter().filter(|b| !is_zero(&b.coef));
    let shape_p = if d.array.contains(p) {
        sk_extents(sk, p)
    } else {
        Vec::new()
    };
    let mut taken: HashSet<String> = d.params.iter().cloned().collect();
    for b in nonzero() {
        if b.guard.is_some() || b.join.is_some() || b.cidx.len() != shape_p.len() {
            return Ok(None);
        }
        taken.extend(row_names(b));
        taken.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
        all_names(&b.coef, &mut taken);
        for c in &b.cidx {
            taken.extend(free_variables(c));
        }
    }
    let cot = fresh(&mut taken, "cot", "_");
    let jn: Vec<String> = (1..=shape_p.len())
        .map(|k| fresh(&mut taken, &format!("_j{k}"), "_"))
        .collect();
    let mut pieces: Vec<(CellBox, Value)> = Vec::new();
    for b in nonzero() {
        let lam = sread(&cot, rho(b));
        // the coefficient's guards folded in (§9.1, structural support)
        let leaf = |x: &Expr| {
            let prod = sop("*", vec![ser_expr(x), lam.clone()]);
            if strong {
                strong_zero(lam.clone(), prod)
            } else {
                prod
            }
        };
        let body = guard_fold(&leaf, &b.coef, &b.coef, &Defs::new());
        let coefnames = free_variables(&b.coef);
        let rown = row_names(b);
        let bx = index_box(b);
        if bx.values().any(|(lo, hi)| lo > hi) {
            continue;
        }
        let mut sub: HashMap<String, Value> = HashMap::new();
        let mut obox: CellBox = Vec::new();
        let mut dead = false;
        for (k, e) in b.cidx.iter().enumerate() {
            let (r, c) = match e {
                Expr::Integer(v) => (String::new(), *v),
                _ => match shift_of(e, &rown) {
                    Some(x) => x,
                    None => return Ok(None),
                },
            };
            if !r.is_empty() && sub.contains_key(&r) {
                return Ok(None);
            }
            let (lo, hi) = if r.is_empty() {
                (c, c)
            } else {
                (bx[&r].0 + c, bx[&r].1 + c)
            };
            let (lo, hi) = (lo.max(1), hi.min(shape_p[k]));
            if lo > hi {
                dead = true;
            }
            obox.push((lo, hi));
            if !r.is_empty() {
                let j = if c == 0 {
                    json!(jn[k])
                } else {
                    sop("-", vec![json!(jn[k]), json!(c)])
                };
                sub.insert(r, j);
            }
        }
        if dead {
            continue;
        }
        let mut red = Map::new();
        for (k, r) in b.ridx.iter().enumerate() {
            if let RIdx::Name(r) = r {
                if !sub.contains_key(r) {
                    red.insert(r.clone(), json!([b.rows[k].0, b.rows[k].1]));
                }
            }
        }
        for (n, lo, hi) in &b.contracted {
            if !coefnames.contains(n) {
                return Ok(None);
            }
            red.insert(n.clone(), json!([lo, hi]));
        }
        let mut body2 = if sub.is_empty() {
            body
        } else {
            match ssubst(&body, &sub) {
                Some(x) => x,
                None => return Ok(None),
            }
        };
        if !red.is_empty() {
            body2 = json!({
                "op": "faq", "args": [], "output_idx": [], "ranges": red, "expr": body2
            });
        }
        pieces.push((obox, body2));
    }
    if pieces.is_empty() {
        return Ok(None);
    }
    let body = if shape_p.is_empty() {
        sfold("+", pieces.into_iter().map(|(_, x)| x).collect())
    } else {
        let cuts: Vec<Vec<(i64, i64)>> = shape_p
            .iter()
            .enumerate()
            .map(|(k, &n)| {
                let mut c: BTreeSet<i64> = BTreeSet::from([1]);
                for (bx, _) in &pieces {
                    c.insert(bx[k].0);
                    if bx[k].1 < n {
                        c.insert(bx[k].1 + 1);
                    }
                }
                let cs: Vec<i64> = c.into_iter().collect();
                (0..cs.len())
                    .map(|i| (cs[i], if i + 1 < cs.len() { cs[i + 1] - 1 } else { n }))
                    .collect()
            })
            .collect();
        let mut regions = vec![json!(shape_p
            .iter()
            .map(|n| json!([1, n]))
            .collect::<Vec<_>>())];
        let mut vals = vec![json!(0.0)];
        // Visit only the cells each box holds, adding contributions in band order.
        let mut occupied: BTreeMap<CellBox, Vec<&Value>> = BTreeMap::new();
        for (bx, x) in &pieces {
            let inside: Vec<_> = cuts
                .iter()
                .zip(bx)
                .map(|(axis, &(lo, hi))| {
                    let start = axis.partition_point(|&(start, _)| start < lo);
                    let end = axis.partition_point(|&(start, _)| start <= hi);
                    &axis[start..end]
                })
                .collect();
            walk_grid(&inside, &mut |cell| {
                occupied.entry(cell.to_vec()).or_default().push(x);
                true
            });
        }
        // The cells in lexicographic order of their lower corners.
        for (cell, act) in occupied {
            regions.push(json!(cell
                .iter()
                .map(|(lo, hi)| json!([lo, hi]))
                .collect::<Vec<_>>()));
            let ranges: Map<String, Value> = jn
                .iter()
                .zip(&cell)
                .map(|(j, (lo, hi))| (j.clone(), json!([lo, hi])))
                .collect();
            vals.push(json!({
                "op": "faq", "args": [], "output_idx": jn, "ranges": ranges,
                "expr": sfold("+", act.into_iter().cloned().collect())
            }));
        }
        json!({"op": "makearray", "args": [], "regions": regions, "values": vals})
    };
    let body: Expr = serde_json::from_value(body)
        .map_err(|e| BandError(format!("adjoint definition of `{}`: {e}", d.name)))?;
    let name = format!(
        "{}.vjp_{}{}@{}",
        d.name,
        adjoint_param_tag(p),
        if strong { ".strong" } else { "" },
        shape_tag(sk)
    );
    let mut params = used_params(&body, &d.params);
    params.push(cot);
    l.register_derived(
        &name,
        params,
        body,
        &format!("the transpose of ∂{}/∂{}", d.name, p),
    )?;
    Ok(Some(name))
}

/// Visit the product of `cuts` with the last axis changing fastest,
/// stopping when the visitor returns false.
fn walk_grid<T: Copy>(cuts: &[&[T]], visit: &mut impl FnMut(&[T]) -> bool) -> bool {
    let Some(mut cell) = cuts
        .iter()
        .map(|axis| axis.first().copied())
        .collect::<Option<Vec<_>>>()
    else {
        return true;
    };
    let mut positions = vec![0; cuts.len()];
    'points: loop {
        if !visit(&cell) {
            return false;
        }
        for d in (0..cuts.len()).rev() {
            positions[d] += 1;
            if let Some(&point) = cuts[d].get(positions[d]) {
                cell[d] = point;
                continue 'points;
            }
            positions[d] = 0;
            cell[d] = cuts[d][0];
        }
        return true;
    }
}

// ── use nodes (§9.1) ────────────────────────────────────────────────────────

/// A use node: the array reference `r` (definition `d`, binding shape `sk`,
/// extents `ext`), and per parameter whose argument is a column of the
/// pass, in D's parameter order, `(parameter, column, adjoint definition)`.
#[derive(Clone)]
pub(crate) struct UseNode {
    pub(crate) name: String,
    pub(crate) r: Expr,
    pub(crate) key: String,
    pub(crate) d: Rc<DefInfo>,
    pub(crate) sk: ShapeKey,
    pub(crate) ext: Vec<i64>,
    pub(crate) args: Vec<(String, String, String)>,
}

/// The use nodes of one pass: by (provisional) name in the order they are
/// met, the name of each reference met (`""`: not a use node), the
/// references kept composed, and each column observed's direct bands with
/// use nodes.
pub(crate) struct Uses {
    wrt: Wrt,
    exclude: HashSet<String>,
    byname: IndexMap<String, UseNode>,
    bykey: HashMap<String, String>,
    direct: HashMap<String, Vec<JacEntry>>,
}

impl Uses {
    pub(crate) fn new(wrt: Wrt, exclude: HashSet<String>) -> Self {
        Uses {
            wrt,
            exclude,
            byname: IndexMap::new(),
            bykey: HashMap::new(),
            direct: HashMap::new(),
        }
    }
}

/// The use nodes the pass's bands reach, named (§9.1): `D_use<n>`, `n`
/// counting D's use nodes in the code-point order of their references'
/// canonical JSON, `_` appended until clear of `taken` and of the names
/// made before it (definitions in code-point order); and the renaming of
/// the provisional names. `nodes`: the pass's column observed; one that is
/// its own use node (a stencil node's) keeps its name.
pub(crate) fn use_names<'a>(
    u: &Uses,
    taken: &HashSet<String>,
    bands: impl IntoIterator<Item = &'a JacEntry>,
    nodes: &HashMap<String, Vec<JacEntry>>,
) -> (IndexMap<String, UseNode>, HashMap<String, String>) {
    let mut reached: HashSet<&str> = u
        .byname
        .keys()
        .filter(|n| nodes.contains_key(*n))
        .map(String::as_str)
        .collect();
    for en in bands {
        if u.byname.contains_key(&en.v) {
            reached.insert(u.byname.get_key_value(&en.v).unwrap().0.as_str());
        }
    }
    let mut by_d: HashMap<&str, Vec<&UseNode>> = HashMap::new();
    let mut uses = IndexMap::new();
    let mut reached: Vec<&str> = reached.into_iter().collect();
    reached.sort();
    for n in reached {
        let x = &u.byname[n];
        if nodes.contains_key(n) {
            uses.insert(n.to_string(), x.clone());
        } else {
            by_d.entry(written_name(&x.d.name)).or_default().push(x);
        }
    }
    let mut ds: Vec<&str> = by_d.keys().copied().collect();
    ds.sort();
    let mut taken = taken.clone();
    let mut ren = HashMap::new();
    for dn in ds {
        let mut xs = by_d[dn].clone();
        xs.sort_by(|a, b| a.key.cmp(&b.key));
        for (k, x) in xs.into_iter().enumerate() {
            let nm = fresh(&mut taken, &format!("{dn}_use{}", k + 1), "_");
            ren.insert(x.name.clone(), nm.clone());
            let mut y = x.clone();
            y.name = nm.clone();
            uses.insert(nm, y);
        }
    }
    (uses, ren)
}

/// `es` with each column renamed by `ren`.
pub(crate) fn rename_uses(es: &mut [JacEntry], ren: &HashMap<String, String>) {
    for en in es {
        if let Some(n) = ren.get(&en.v) {
            en.v = n.clone();
        }
    }
}

/// The array references of `rhs` that may be use nodes, each once, in the
/// code-point order of their canonical JSON: those read outside every
/// reference's bindings whose bindings read no index bound around them.
pub(crate) fn use_candidates(l: &RefLayer, rhs: &Expr) -> R<Vec<Expr>> {
    struct W<'l> {
        l: &'l RefLayer,
        order: Vec<(String, Expr)>,
        seen: HashSet<String>,
        bad: HashSet<String>,
    }
    impl W<'_> {
        fn record(&mut self, r: &Expr, bound: &HashSet<String>, inref: bool) {
            let k = skey(r);
            if inref || free_variables(r).iter().any(|x| bound.contains(x)) {
                self.bad.insert(k);
            } else if self.seen.insert(k.clone()) {
                self.order.push((k, r.clone()));
            }
        }
        fn rank(&self, r: &Expr) -> R<usize> {
            let Expr::Operator(n) = r else { return Ok(0) };
            Ok(self.l.def(n.name.as_deref().unwrap_or(""))?.rank)
        }
        fn bindings(&mut self, r: &Expr, bound: &HashSet<String>) -> R<()> {
            let Expr::Operator(n) = r else { return Ok(()) };
            if let Some(bs) = &n.bindings {
                let mut ks: Vec<&String> = bs.keys().collect();
                ks.sort();
                for k in ks {
                    self.walk(&bs[k], bound, true)?;
                }
            }
            Ok(())
        }
        fn walk(&mut self, e: &Expr, bound: &HashSet<String>, inref: bool) -> R<()> {
            let Expr::Operator(n) = e else { return Ok(()) };
            if n.op == "index" {
                if let Some(r) = n.args.first() {
                    if is_ref(r) && self.rank(r)? > 0 {
                        self.record(r, bound, inref);
                        self.bindings(r, bound)?;
                        for x in &n.args[1..] {
                            self.walk(x, bound, inref)?;
                        }
                        return Ok(());
                    }
                }
            }
            if is_ref(e) {
                if self.rank(e)? > 0 {
                    self.record(e, bound, inref);
                }
                return self.bindings(e, bound);
            }
            let mut b2;
            let bound = if n.op == "faq" {
                b2 = bound.clone();
                b2.extend(binders(n));
                &b2
            } else {
                bound
            };
            let mut err = None;
            n.for_each_child(&mut |c: &Expr| {
                if err.is_none() {
                    if let Err(x) = self.walk(c, bound, inref) {
                        err = Some(x);
                    }
                }
            });
            match err {
                Some(x) => Err(x),
                None => Ok(()),
            }
        }
    }
    let mut w = W {
        l,
        order: Vec::new(),
        seen: HashSet::new(),
        bad: HashSet::new(),
    };
    w.walk(rhs, &HashSet::new(), false)?;
    let mut keep: Vec<(String, Expr)> = w
        .order
        .into_iter()
        .filter(|(k, _)| !w.bad.contains(k))
        .collect();
    keep.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(keep.into_iter().map(|(_, r)| r).collect())
}

/// The use node of reference `r`, made on first meeting, or `None` when it
/// is kept composed.
///
/// `name`: the observed holding a stencil node, which is its own use node.
fn use_node(
    u: &mut Uses,
    st: &Steps,
    l: &RefLayer,
    r: &Expr,
    name: Option<&str>,
) -> R<Option<UseNode>> {
    let k = skey(r);
    if let Some(hit) = u.bykey.get(&k) {
        return Ok(if hit.is_empty() {
            None
        } else {
            Some(u.byname[hit].clone())
        });
    }
    let mut x = make_use(u, st, l, r, &k)?;
    if let (Some(x), Some(name)) = (&mut x, name) {
        x.name = name.to_string();
    }
    u.bykey
        .insert(k, x.as_ref().map(|x| x.name.clone()).unwrap_or_default());
    if let Some(x) = &x {
        u.byname.insert(x.name.clone(), x.clone());
    }
    Ok(x)
}

fn make_use(u: &Uses, st: &Steps, l: &RefLayer, r: &Expr, k: &str) -> R<Option<UseNode>> {
    if u.exclude.contains(k) {
        return Ok(None);
    }
    let ctx = &st.ctx;
    let Expr::Operator(n) = r else {
        return Ok(None);
    };
    let d = l.def(n.name.as_deref().unwrap_or(""))?;
    let empty = HashMap::new();
    let b = n.bindings.as_ref().unwrap_or(&empty);
    let mut active = Vec::new();
    for p in &d.params {
        let Some(a) = b.get(p) else { continue };
        if !free_variables(a)
            .iter()
            .any(|x| st.targets.contains(x) || st.cols.contains(x))
        {
            continue;
        }
        if d.structural.contains(p) && !d.value.contains(p) && !d.array.contains(p) {
            return Ok(None);
        }
        let Expr::Variable(c) = a else {
            return Ok(None);
        };
        if u.wrt == Wrt::Forcing && st.targets.contains(c) {
            return Ok(None);
        }
        active.push((p, c));
    }
    if active.is_empty() {
        return Ok(None);
    }
    let sk = l.shapekey(&d, b, ctx)?;
    let (ext, org) = l.ref_extents(&d, b, ctx)?;
    if !org.iter().all(|&o| o == 1) {
        return Ok(None);
    }
    let mut args = Vec::new();
    let mut bound_inactive = HashMap::new();
    for (p, c) in active {
        let want = if d.array.contains(p) {
            sk_extents(&sk, p)
        } else {
            Vec::new()
        };
        if ctx.shapes.get(c).cloned().unwrap_or_default() != want {
            return Ok(None);
        }
        // The generic adjoint's support cannot see a zero or a guard
        // introduced by an argument. Compose so the sweep can use that support.
        let bands = l.def_bands(&d, &sk, p, true)?;
        if bands.iter().any(|band| {
            let Expr::Variable(n) = &band.coef else {
                return false;
            };
            b.get_key_value(n).is_some_and(|(n, arg)| {
                !band
                    .ridx
                    .iter()
                    .any(|r| matches!(r, RIdx::Name(i) if i == n))
                    && !band.contracted.iter().any(|(i, _, _)| i == n)
                    && *bound_inactive.entry(n.as_str()).or_insert_with(|| {
                        let coef = simp(arg);
                        is_zero(&coef) || holds_guard(&coef)
                    })
            })
        }) {
            return Ok(None);
        }
        let Some(t) = adjoint_def(l, &d, &sk, p, false)? else {
            return Ok(None);
        };
        args.push((p.clone(), c.clone(), t));
    }
    // a provisional name (`§` occurs in no ESM name); `use_names` names the
    // use nodes the pass reaches
    Ok(Some(UseNode {
        name: format!("§use{}", u.byname.len() + 1),
        r: r.clone(),
        key: k.to_string(),
        d,
        sk,
        ext,
        args,
    }))
}

/// The direct bands of one row (§9.1) with use nodes: each use node of the
/// row a column, never composed into the columns its arguments read.
/// Columns in code-point order, then the row's use nodes in the order they
/// are met.
pub(crate) fn uses_direct_row(
    st: &Steps,
    u: &mut Uses,
    row: &str,
    rhs: &Expr,
    inl: &HashMap<String, Expr>,
    shape_u: &[i64],
) -> R<Vec<JacEntry>> {
    let ctx = &st.ctx;
    let mut obs_names = None;
    let rhs = inline_row(rhs, row, inl, &mut obs_names, ctx, &st.obs, &st.scalars)?;
    let mut found: Vec<UseNode> = Vec::new();
    if let Some(l) = &ctx.refs {
        with_layer(&Some(l.clone()), || -> R<()> {
            for r in use_candidates(l, &rhs)? {
                if let Some(x) = use_node(u, st, l, &r, None)? {
                    found.push(x);
                }
            }
            Ok(())
        })?;
    }
    let skip: HashSet<String> = found.iter().map(|x| x.key.clone()).collect();
    let mut hits: Vec<String> = free_variables(&rhs)
        .into_iter()
        .filter(|v| st.targets.contains(v) || st.cols.contains(v))
        .collect();
    hits.sort();
    let mut out = Vec::new();
    for v in &hits {
        let bs: Vec<Band> = merge_bands(ref_bands_skip(&rhs, v, ctx, shape_u, st.co, Some(&skip))?)
            .iter()
            .map(normalize_band)
            .collect();
        if !st.targets.contains(v) {
            check_cell_read(&bs, v, ctx)?;
        }
        out.extend(bs.into_iter().map(|band| JacEntry {
            u: row.to_string(),
            v: v.clone(),
            band,
        }));
    }
    if found.is_empty() {
        return Ok(out);
    }
    let l = ctx.refs.clone().unwrap();
    with_layer(&Some(l.clone()), || -> R<()> {
        let (rhs2, ps) = abstract_refs(&l, &rhs, ctx, None, &[])?;
        let mut ctx2 = ctx.clone();
        for p in &ps {
            p.declare(&mut ctx2);
        }
        let byk: HashMap<String, &str> = ps
            .iter()
            .filter(|p| p.scope.is_empty())
            .map(|p| (skey(&p.r), p.name.as_str()))
            .collect();
        for x in &found {
            let raw = bands_in(&rhs2, byk[&x.key], &ctx2, shape_u, st.co)?;
            let raw: Vec<Band> = raw
                .into_iter()
                .map(|b| restore_band(b, &ps))
                .collect::<R<_>>()?;
            for b in merge_bands(raw) {
                out.push(JacEntry {
                    u: row.to_string(),
                    v: x.name.clone(),
                    band: normalize_band(&b),
                });
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// A column observed's direct bands with use nodes, computed once per pass.
fn uses_direct(st: &Steps, u: &mut Uses, o: &str) -> R<Vec<JacEntry>> {
    if let Some(hit) = u.direct.get(o) {
        return Ok(hit.clone());
    }
    let (rhs, inl, shape) = steps_obs_row(st, o);
    // The observed holding a stencil node, or the array read through them
    // (§9.3), is the use node of its definition: the adjoint terms read its
    // own cotangent. Of two observed holding the same reference the first met
    // is; the other reads it.
    let node = match st.obs.get(o).and_then(ref_node) {
        Some(n) if is_stored_node(n.name.as_deref().unwrap_or("")) => {
            let mut names = None;
            let row = inline_row(&rhs, o, &inl, &mut names, &st.ctx, &st.obs, &st.scalars)?;
            // the row over its shape reads the reference whole
            let r = match &row {
                Expr::Operator(n) => match n.expr.as_deref() {
                    Some(Expr::Operator(x)) => x.args.first().cloned(),
                    _ => None,
                },
                _ => None,
            };
            match (r, &st.ctx.refs) {
                (Some(r), Some(l)) => with_layer(&st.ctx.refs, || use_node(u, st, l, &r, Some(o)))?
                    .is_some_and(|x| x.name == o),
                _ => false,
            }
        }
        _ => false,
    };
    let out = if node {
        Vec::new()
    } else {
        uses_direct_row(st, u, o, &rhs, &inl, &shape)?
    };
    u.direct.insert(o.to_string(), out.clone());
    Ok(out)
}

/// The node closure with use nodes: a use node's argument columns that are
/// column observed are nodes too.
pub(crate) fn uses_closure(
    st: &Steps,
    u: &mut Uses,
    bands: &[JacEntry],
) -> R<HashMap<String, Vec<JacEntry>>> {
    let mut out: HashMap<String, Vec<JacEntry>> = HashMap::new();
    let mut work: Vec<String> = Vec::new();
    fn reach(
        en: &JacEntry,
        first: bool,
        st: &Steps,
        u: &Uses,
        out: &HashMap<String, Vec<JacEntry>>,
        work: &mut Vec<String>,
    ) {
        if st.cols.contains(&en.v) {
            if first || !out.contains_key(&en.v) {
                work.push(en.v.clone());
            }
        } else if let Some(x) = u.byname.get(&en.v) {
            for (_, c, _) in &x.args {
                if st.cols.contains(c) && !out.contains_key(c) {
                    work.push(c.clone());
                }
            }
        }
    }
    for en in bands {
        reach(en, true, st, u, &out, &mut work);
    }
    while let Some(o) = work.pop() {
        if out.contains_key(&o) {
            continue;
        }
        let es = uses_direct(st, u, &o)?;
        for en in &es {
            reach(en, false, st, u, &out, &mut work);
        }
        let own = u.byname.get(&o).map(|x| x.args.clone());
        out.insert(o, es);
        for (_, c, _) in own.unwrap_or_default() {
            if st.cols.contains(&c) && !out.contains_key(&c) {
                work.push(c);
            }
        }
    }
    Ok(out)
}

/// The node orders (§9.1) over the column observed and the use nodes: a use
/// node's dependencies are its argument columns that are nodes.
pub(crate) fn uses_orders(
    node_rows: &HashMap<String, Vec<JacEntry>>,
    uses: &IndexMap<String, UseNode>,
) -> R<(Vec<String>, Vec<String>)> {
    let isnode = |v: &str| node_rows.contains_key(v) || uses.contains_key(v);
    let mut deps: HashMap<String, HashSet<String>> = node_rows
        .iter()
        .map(|(o, es)| {
            let ds = es
                .iter()
                .filter(|en| isnode(&en.v))
                .map(|en| en.v.clone())
                .collect();
            (o.clone(), ds)
        })
        .collect();
    for (n, x) in uses {
        let ds = x
            .args
            .iter()
            .filter(|(_, c, _)| isnode(c))
            .map(|(_, c, _)| c.clone())
            .collect();
        deps.insert(n.clone(), ds);
    }
    let mut readers: HashMap<String, HashSet<String>> =
        deps.keys().map(|o| (o.clone(), HashSet::new())).collect();
    for (o, ds) in &deps {
        for d in ds {
            readers.get_mut(d).unwrap().insert(o.clone());
        }
    }
    Ok((kahn(&deps, &readers)?, kahn(&readers, &deps)?))
}

// ── support through a use node (§9.1, structural support) ───────────────────

enum ReadBox {
    /// a `where`, a join, or a column index of another form: no box
    NotBox,
    /// no cell
    Empty,
    Box(CellBox),
}

/// The box of the cells (clipped to `shape`) band `b` of a definition reads.
fn read_box(b: &Band, shape: &[i64]) -> ReadBox {
    if b.guard.is_some() || b.join.is_some() || b.cidx.len() != shape.len() {
        return ReadBox::NotBox;
    }
    if !(b.rows.iter().all(|(lo, hi)| lo <= hi) && b.contracted.iter().all(|(_, lo, hi)| lo <= hi))
    {
        return ReadBox::Empty;
    }
    let names = row_names(b);
    let bx = index_box(b);
    let mut used = HashSet::new();
    let mut out = Vec::new();
    for (e, &n) in b.cidx.iter().zip(shape) {
        let (lo, hi) = if let Expr::Integer(v) = e {
            (*v, *v)
        } else {
            let Some((r, c)) = shift_of(e, &names) else {
                return ReadBox::NotBox;
            };
            if !used.insert(r.clone()) {
                return ReadBox::NotBox;
            }
            (bx[&r].0 + c, bx[&r].1 + c)
        };
        let (lo, hi) = (lo.max(1), hi.min(n));
        if lo > hi {
            return ReadBox::Empty;
        }
        out.push((lo, hi));
    }
    ReadBox::Box(out)
}

/// Whether the union of `boxes` is the whole of `shape`.
fn boxes_cover(boxes: &[CellBox], shape: &[i64]) -> bool {
    if boxes.is_empty() {
        return false;
    }
    if shape.is_empty() {
        return true;
    }
    let cuts: Vec<Vec<i64>> = shape
        .iter()
        .enumerate()
        .map(|(d, &n)| {
            let mut c: BTreeSet<i64> = BTreeSet::from([1]);
            for bx in boxes {
                c.insert(bx[d].0);
                if bx[d].1 < n {
                    c.insert(bx[d].1 + 1);
                }
            }
            c.into_iter().collect()
        })
        .collect();
    let axes: Vec<_> = cuts.iter().map(Vec::as_slice).collect();
    walk_grid(&axes, &mut |pt| {
        boxes
            .iter()
            .any(|bx| (0..shape.len()).all(|d| bx[d].0 <= pt[d] && pt[d] <= bx[d].1))
    })
}

/// The distinct boxes of column `c`'s cells that use node `x` reaches
/// through its definition's bands, in band order (parameters in order), and
/// whether every band's cells are a box.
fn use_boxes(l: &RefLayer, x: &UseNode, c: &str, shape: &[i64]) -> R<(Vec<CellBox>, bool)> {
    let mut boxes: Vec<CellBox> = Vec::new();
    let mut exact = true;
    for (p, col, _) in &x.args {
        if col != c {
            continue;
        }
        for b in l.def_bands(&x.d, &x.sk, p, true)?.iter() {
            if is_zero(&b.coef) {
                continue;
            }
            match read_box(b, shape) {
                ReadBox::NotBox => exact = false,
                ReadBox::Empty => {}
                ReadBox::Box(bx) => {
                    if !boxes.contains(&bx) {
                        boxes.push(bx);
                    }
                }
            }
        }
    }
    Ok((boxes, exact))
}

/// Whether use node `x` reaches every cell of column `c`.
pub(crate) fn use_covers(l: &RefLayer, x: &UseNode, c: &str, shape: &[i64]) -> R<bool> {
    Ok(boxes_cover(&use_boxes(l, x, c, shape)?.0, shape))
}

/// The use nodes landing on each column, in node order, each with the
/// parameter whose argument it is and its adjoint definition.
pub(crate) type Landing = HashMap<String, Vec<(String, String, String)>>;

pub(crate) fn use_landing(pp: &ProductPass) -> Landing {
    let mut out: Landing = HashMap::new();
    for n in &pp.nodes {
        let Some(x) = pp.uses.get(n) else { continue };
        for (p, c, t) in &x.args {
            out.entry(c.clone())
                .or_default()
                .push((n.clone(), p.clone(), t.clone()));
        }
    }
    out
}

/// The references of `pp`'s use nodes that must stay composed (§9.1,
/// structural support): a use node no single band covers, and a use node
/// landing on a node that needs a mask through a band whose cells are no
/// box.
pub(crate) fn use_demotions(pp: &ProductPass, ctx: &Ctx) -> R<HashSet<String>> {
    let mut out = HashSet::new();
    if pp.uses.is_empty() {
        return Ok(out);
    }
    let l = ctx.refs.clone().unwrap();
    let list = pp.band_list();
    let mut bycol: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, en) in list.iter().enumerate() {
        bycol.entry(en.v.as_str()).or_default().push(k);
    }
    let landing = use_landing(pp);
    let mut needs: HashSet<String> = HashSet::new();
    for o in &pp.rev {
        let shape = ctx.shapes.get(o).cloned().unwrap_or_default();
        let mut cov = bycol.get(o.as_str()).is_some_and(|ids| {
            ids.iter().any(|&k| {
                let en = list[k];
                !needs.contains(&en.u)
                    && !holds_guard(&en.band.coef)
                    && covers_column(&en.band, &en.band.cidx, &shape)
            })
        });
        if !cov {
            for (n, _, _) in landing.get(o).map_or(&[][..], Vec::as_slice) {
                if !needs.contains(n) && use_covers(&l, &pp.uses[n], o, &shape)? {
                    cov = true;
                    break;
                }
            }
        }
        if !cov {
            needs.insert(o.clone());
        }
    }
    for (n, x) in &pp.uses {
        if needs.contains(n) {
            out.insert(x.key.clone());
        }
    }
    for (c, ls) in &landing {
        if !needs.contains(c) {
            continue;
        }
        let shape = ctx.shapes.get(c).cloned().unwrap_or_default();
        for (n, _, _) in ls {
            if !use_boxes(&l, &pp.uses[n], c, &shape)?.1 {
                out.insert(pp.uses[n].key.clone());
            }
        }
    }
    Ok(out)
}

/// The arguments the adjoint terms of `pp`'s use nodes read (§9.3): the
/// observed they read are kept in the document as a coefficient's are.
pub(crate) fn uses_reads(pp: &ProductPass) -> R<Vec<Expr>> {
    let mut out = Vec::new();
    if pp.uses.is_empty() {
        return Ok(out);
    }
    let l = pp.st.ctx.refs.clone().unwrap();
    for x in pp.uses.values() {
        let Expr::Operator(rn) = &x.r else { continue };
        let empty = HashMap::new();
        let rb = rn.bindings.as_ref().unwrap_or(&empty);
        for (_, _, t) in &x.args {
            let d = l.def(t)?;
            for q in &d.params[..d.params.len() - 1] {
                out.push(rb[q].clone());
            }
        }
    }
    Ok(out)
}

/// The band context `ctx` with each use node's extents.
pub(crate) fn uses_ctx(ctx: &Ctx, uses: &IndexMap<String, UseNode>) -> Ctx {
    let mut c = ctx.clone();
    for (n, x) in uses {
        c.shapes.insert(n.clone(), x.ext.clone());
    }
    c
}

/// One adjoint term (§9.3): the adjoint definition of use node `x` with
/// respect to `p` (strong in the cotangent when a guard can make the use's
/// cotangent zero) bound to the use's arguments, its cotangent parameter to
/// the use's cotangent `cot`.
pub(crate) fn adjoint_term(
    l: &Rc<RefLayer>,
    x: &UseNode,
    p: &str,
    cot: &str,
    strong: bool,
) -> R<Value> {
    let t = with_layer(&Some(l.clone()), || adjoint_def(l, &x.d, &x.sk, p, strong))?
        .ok_or_else(|| BandError(format!("`{}` has no adjoint definition", x.d.name)))?;
    let d = l.def(&t)?;
    let Expr::Operator(rn) = &x.r else {
        unreachable!("a use node is a reference")
    };
    let empty = HashMap::new();
    let rb = rn.bindings.as_ref().unwrap_or(&empty);
    let mut bind = Map::new();
    let (last, rest) = d.params.split_last().expect("a cotangent parameter");
    for q in rest {
        bind.insert(q.clone(), ser_expr(&rb[q]));
    }
    bind.insert(last.clone(), json!(cot));
    Ok(json!({"op": l.refop, "args": [], "name": t, "bindings": bind}))
}

#[cfg(test)]
mod tests {
    use super::walk_grid;

    #[test]
    fn walk_grid_visits_a_high_rank_singleton() {
        let cuts = vec![&[1][..]; 100_000];
        let mut visits = 0;
        assert!(walk_grid(&cuts, &mut |cell| {
            assert_eq!(cell.len(), cuts.len());
            assert!(cell.iter().all(|&x| x == 1));
            visits += 1;
            true
        }));
        assert_eq!(visits, 1);
    }

    #[test]
    fn walk_grid_stops_in_cartesian_order() {
        let mut visited = Vec::new();
        assert!(!walk_grid(&[&[1, 2], &[3, 4]], &mut |cell| {
            visited.push(cell.to_vec());
            visited.len() < 3
        }));
        assert_eq!(visited, [[1, 3], [1, 4], [2, 3]]);
    }
}

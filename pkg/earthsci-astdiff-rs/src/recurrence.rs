//! Causal self-reference recurrences (spec §4.5; esm-spec §4.3.1.1): an
//! observed `V` whose defining `faq` reads `V` itself at a strictly earlier
//! cell along one of its output axes. Such an observed has no inlining
//! fixpoint, so it is differentiated as an INTERMEDIATE: the band calculus
//! runs on its definition like on an equation (rows `V`), and on every
//! reader with `V` as an extra column. The chain rule through the sweep is
//! then either materialized — composed with the transfer recurrence
//! `T = (I − G)⁻¹` of the line (the block's `auxiliary`, §4.5) — or left
//! matrix-free as tangent and adjoint sweeps in the product documents (§9.7).
//! A recurrence GROUP (esm-spec §4.3.1.2) — several observeds that read one
//! another strictly earlier along one shared axis, or at the cell being
//! written in a fixed within-cell order — is carried the same way, its
//! members together: one block transfer `T_PQ` per member pair, itself a
//! group, and tangent and adjoint sweeps that read their peers' sweeps.
//! Everything here is an AST: the sweeps are ESM recurrences that
//! EarthSciAST executes.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::{Expr, ExpressionNode};

use crate::bands::{merge_bands, normalize_band, range_of, subst_free, Band, BandError, Ctx};
use crate::branches::{canon_lits, simp, SimpMemo};
use crate::clip::{
    checked_index_bounds, exact_index_bounds, index_bounds, index_box, IndexBoundsError, RIdx,
};
use crate::helpers::{free_vars, mul, op};
use crate::inline::{all_names, binders};
use crate::jacobian::JacEntry;
use crate::system::{defined_name, SysView};

type R<T> = Result<T, BandError>;

/// One recurrence: the observed `name`, defined by a `faq` over the cell
/// frame `frame` (its `output_idx`) with ranges `rows`, folding along frame
/// dimension `dim` (0-based). `shape` is the declared shape of `name`, as
/// written (index-set names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recurrence {
    pub name: String,
    pub frame: Vec<String>,
    pub rows: Vec<(i64, i64)>,
    pub dim: usize,
    pub shape: Vec<String>,
    /// The members of `name`'s recurrence group (esm-spec §4.3.1.2), `name`
    /// among them, in within-cell order: a member another reads at the cell
    /// being written comes before it, ties in equation order. Empty for a
    /// single-variable recurrence (§4.3.1.1). Every member shares the frame,
    /// `rows` and `dim`.
    pub group: Vec<String>,
}

impl Recurrence {
    /// `lo + hi` of the recurrence axis: the reversal `k ↦ lo + hi − k`.
    fn flip(&self) -> i64 {
        self.rows[self.dim].0 + self.rows[self.dim].1
    }

    fn lo(&self) -> i64 {
        self.rows[self.dim].0
    }

    /// Whether `v` is this recurrence itself or a member of its group: a
    /// column the sweep along the axis carries rather than a source.
    pub fn carries(&self, v: &str) -> bool {
        v == self.name || self.group.iter().any(|m| m == v)
    }

    /// The recurrences carried together with this one: its group's members
    /// in within-cell order, or itself alone.
    pub fn members(&self) -> Vec<String> {
        if self.group.is_empty() {
            vec![self.name.clone()]
        } else {
            self.group.clone()
        }
    }
}

fn var(n: &str) -> Expr {
    Expr::Variable(n.to_string())
}

fn int(i: i64) -> Expr {
    Expr::Integer(i)
}

fn index(v: &str, idx: Vec<Expr>) -> Expr {
    if idx.is_empty() {
        return var(v);
    }
    let mut args = vec![var(v)];
    args.extend(idx);
    op("index", args)
}

fn and_all(mut cs: Vec<Expr>) -> Option<Expr> {
    match cs.len() {
        0 => None,
        1 => cs.pop(),
        _ => Some(op("and", cs)),
    }
}

/// A `faq` node with the given output indices and ranges (in that order;
/// ranges serialize sorted) and body.
fn faq(output_idx: Vec<String>, ranges: Vec<(String, i64, i64)>, expr: Expr) -> Expr {
    Expr::operator(ExpressionNode {
        op: "faq".into(),
        output_idx: Some(output_idx),
        ranges: Some(
            ranges
                .into_iter()
                .map(|(n, lo, hi)| (n, RangeSpec::Interval([lo, hi])))
                .collect(),
        ),
        expr: Some(Box::new(expr)),
        ..Default::default()
    })
}

/// A flat n-ary `+` over the terms in order, evaluated as their left fold
/// (§9.1); the one term itself, `zero` for no term.
pub(crate) fn plus_fold(mut terms: Vec<Expr>, zero: Expr) -> Expr {
    match terms.len() {
        0 => zero,
        1 => terms.pop().expect("one term"),
        _ => op("+", terms),
    }
}

// ── recognition ─────────────────────────────────────────────────────────────

/// The self-reads of `v` in `e` (each read's index arguments) and whether
/// `v` also occurs bare. A faq that binds `v` as an index hides it: there
/// the name is that index, never a read of the observed.
fn self_reads(e: &Expr, v: &str, reads: &mut Vec<Vec<Expr>>, bare: &mut bool) {
    match e {
        Expr::Variable(n) if n == v => *bare = true,
        Expr::Operator(n) => {
            if n.op == "faq" && binders(n).iter().any(|b| b == v) {
                return;
            }
            if n.op == "index" && matches!(n.args.first(), Some(Expr::Variable(t)) if t == v) {
                reads.push(n.args[1..].to_vec());
                for x in &n.args[1..] {
                    self_reads(x, v, reads, bare);
                }
                return;
            }
            n.for_each_child(&mut |c: &Expr| self_reads(c, v, reads, bare));
        }
        _ => {}
    }
}

/// Whether observed definition `def` reads `v` itself: a recurrence
/// candidate (esm-spec §4.3.1.1), whatever its well-foundedness.
fn is_candidate(def: &Expr, v: &str) -> bool {
    let (mut reads, mut bare) = (Vec::new(), false);
    self_reads(def, v, &mut reads, &mut bare);
    !reads.is_empty() || bare
}

/// Every recurrence of the view, in equation order: each observed whose
/// definition reads itself, and each member of a recurrence group (esm-spec
/// §4.3.1.2: observeds that read one another one cell back), with its frame
/// and axis read off the definition. A self-read the producer cannot place
/// on one axis is refused, and so is a group that is not well founded
/// (EarthSciAST rejects such a document anyway; the producer never
/// guesses).
pub fn recurrences(sv: &SysView, obs: &HashMap<String, Expr>, ctx: &Ctx) -> R<Vec<Recurrence>> {
    let order: Vec<String> = sv
        .equations
        .iter()
        .filter_map(defined_name)
        .filter(|n| obs.contains_key(n))
        .collect();
    let mut grouped: HashMap<String, Recurrence> = HashMap::new();
    for g in group_candidates(obs, ctx, &order) {
        for r in recognize_group(&g, obs, sv, ctx, &order)? {
            grouped.insert(r.name.clone(), r);
        }
    }
    let mut out: Vec<Recurrence> = Vec::new();
    for n in &order {
        if out.iter().any(|r| r.name == *n) {
            continue;
        }
        if let Some(r) = grouped.remove(n) {
            out.push(r);
            continue;
        }
        let def = &obs[n];
        if !is_candidate(def, n) {
            continue;
        }
        out.push(recognize(n, def, sv, ctx)?);
    }
    Ok(out)
}

// ── recurrence groups (esm-spec §4.3.1.2) ───────────────────────────────────

struct MemberRead<'a> {
    target: &'a str,
    args: &'a [Expr],
    scopes: Vec<&'a ExpressionNode>,
}

/// Indexed reads of group members with their enclosing faq scopes, and
/// the first name read bare. A faq binding a name hides it beneath.
fn member_reads<'a>(
    e: &'a Expr,
    names: &HashSet<&str>,
    scopes: &mut Vec<&'a ExpressionNode>,
    reads: &mut Vec<MemberRead<'a>>,
    bare: &mut Option<String>,
) {
    match e {
        Expr::Variable(n) if bare.is_none() && names.contains(n.as_str()) => {
            *bare = Some(n.clone());
        }
        Expr::Operator(n) => {
            if n.op == "faq" {
                let b = binders(n);
                let inner = names
                    .iter()
                    .copied()
                    .filter(|x| !b.iter().any(|y| y == x))
                    .collect();
                scopes.push(n);
                // The operand list repeats the arrays read by the body.
                for c in n.expr.iter().chain(&n.filter).chain(&n.key) {
                    member_reads(c, &inner, scopes, reads, bare);
                }
                scopes.pop();
                return;
            }
            if n.op == "index" {
                if let Some(Expr::Variable(t)) = n.args.first() {
                    if names.contains(t.as_str()) {
                        reads.push(MemberRead {
                            target: t,
                            args: &n.args[1..],
                            scopes: scopes.clone(),
                        });
                        for x in &n.args[1..] {
                            member_reads(x, names, scopes, reads, bare);
                        }
                        return;
                    }
                }
            }
            n.for_each_child(&mut |c| member_reads(c, names, scopes, reads, bare));
        }
        _ => {}
    }
}

/// The recurrence group candidates of the observed graph (esm-spec
/// §4.3.1.2 *Recognition*): every strongly connected component of two or
/// more observeds, self-edges dropped, whose members are all array-shaped,
/// whose internal edges are each carried by an `index` read, and which has
/// at least one read whose index is not a bare name. Each component in
/// equation order. A component that is no candidate is left to the cycle
/// checks downstream, as EarthSciAST leaves it to `observed_cycle`.
fn group_candidates(obs: &HashMap<String, Expr>, ctx: &Ctx, order: &[String]) -> Vec<Vec<String>> {
    // the edges among array-shaped observeds (a scalar member disqualifies
    // a component, so a scalar never needs to be a node)
    let arrayed: Vec<&String> = order
        .iter()
        .filter(|n| ctx.shapes.get(*n).is_some_and(|s| !s.is_empty()))
        .collect();
    if arrayed.len() < 2 {
        return Vec::new();
    }
    let at: HashMap<&str, usize> = arrayed
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let succ: Vec<Vec<usize>> = arrayed
        .iter()
        .map(|n| {
            let mut s: Vec<usize> = free_vars(&obs[*n])
                .iter()
                .filter_map(|m| at.get(m.as_str()).copied())
                .filter(|&j| arrayed[j] != *n)
                .collect();
            s.sort_unstable();
            s
        })
        .collect();
    let mut out = Vec::new();
    for comp in tarjan(&succ) {
        if comp.len() < 2 {
            continue;
        }
        let names: HashSet<&str> = comp.iter().map(|&i| arrayed[i].as_str()).collect();
        // every member's reads of the component
        let mut carried: HashSet<(&str, &str)> = HashSet::new();
        let mut offset = false;
        for &i in &comp {
            let (mut reads, mut bare) = (Vec::new(), None);
            member_reads(
                &obs[arrayed[i]],
                &names,
                &mut Vec::new(),
                &mut reads,
                &mut bare,
            );
            for read in reads {
                if read.args.iter().any(|a| !matches!(a, Expr::Variable(_))) {
                    offset = true;
                }
                carried.insert((arrayed[i].as_str(), read.target));
            }
        }
        // every internal edge has an index read behind it
        let all_carried = comp.iter().all(|&i| {
            succ[i]
                .iter()
                .filter(|j| comp.contains(j))
                .all(|&j| carried.contains(&(arrayed[i].as_str(), arrayed[j].as_str())))
        });
        if !offset || !all_carried {
            continue;
        }
        let mut members: Vec<String> = comp.iter().map(|&i| arrayed[i].clone()).collect();
        members.sort_by_key(|m| at[m.as_str()]);
        out.push(members);
    }
    out.sort_by_key(|g| at[g[0].as_str()]);
    out
}

/// Tarjan's strongly connected components of the graph `succ`, iteratively
/// (an observed graph can be deeper than the call stack).
fn tarjan(succ: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = succ.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    let mut next = 0usize;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        // (node, next successor position)
        let mut call: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on[root] = true;
        while let Some(&mut (v, ref mut pos)) = call.last_mut() {
            if *pos < succ[v].len() {
                let w = succ[v][*pos];
                *pos += 1;
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on[w] = true;
                    call.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            call.pop();
            if let Some(&(u, _)) = call.last() {
                low[u] = low[u].min(low[v]);
            }
            if low[v] == index[v] {
                let mut comp = Vec::new();
                while let Some(w) = stack.pop() {
                    on[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                out.push(comp);
            }
        }
    }
    out
}

/// A frame: output index names and their ranges.
type Frame = (Vec<String>, Vec<(i64, i64)>);

/// The members of group candidate `g` as recurrences (esm-spec §4.3.1.2
/// *Well-foundedness*): one frame (the same `output_idx` and ranges), one
/// recurrence axis that every offset read moves along with every other index
/// the identity, no bare read of a member, and same-cell reads between
/// members that are acyclic. Refused otherwise, naming the group: the band
/// calculus never guesses (EarthSciAST rejects such a document too).
fn recognize_group(
    g: &[String],
    obs: &HashMap<String, Expr>,
    sv: &SysView,
    ctx: &Ctx,
    order: &[String],
) -> R<Vec<Recurrence>> {
    let label = g
        .iter()
        .map(|m| format!("`{m}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let fail = |why: String| {
        BandError(format!(
            "recurrence group {label}: {why} (esm-spec §4.3.1.2)"
        ))
    };
    let names: HashSet<&str> = g.iter().map(String::as_str).collect();
    // The source group can use a member's precision override. The emitted
    // sweeps can use the domain default, so prove exactness in both. For an
    // external precision choice the domain comes from the RHS's flattened
    // system (see sysview_flat).
    let (precision, max_exact) = if sv.domain.and_then(|d| d.element_type.as_deref())
        == Some("Float32")
        || g.iter()
            .any(|v| sv.variables.get(v).and_then(|v| v.element_type.as_deref()) == Some("Float32"))
    {
        ("f32", 1i64 << f32::MANTISSA_DIGITS)
    } else {
        ("f64", 1i64 << f64::MANTISSA_DIGITS)
    };
    // the group's frame: its output indices and their ranges
    let mut frame: Option<Frame> = None;
    let mut dims: Vec<usize> = Vec::new();
    // same-cell reads: (reader, read)
    let mut same: Vec<(usize, usize)> = Vec::new();
    for (p, v) in g.iter().enumerate() {
        let def = &obs[v];
        let ext = ctx.shapes.get(v).cloned().unwrap_or_default();
        let Expr::Operator(n) = def else {
            return Err(fail(format!(
                "`{v}` is not defined by a faq over its frame"
            )));
        };
        let fr = match (&n.op[..], &n.output_idx) {
            ("faq", Some(o)) if !o.is_empty() && o.len() == ext.len() => o.clone(),
            _ => {
                return Err(fail(format!(
                    "`{v}` is not defined by a faq over its frame"
                )))
            }
        };
        if fr.iter().any(|x| x.parse::<i64>().is_ok()) {
            return Err(fail(format!(
                "`{v}` has a singleton output index, not a frame symbol"
            )));
        }
        let empty = HashMap::new();
        let ranges = n.ranges.as_ref().unwrap_or(&empty);
        let rows: Vec<(i64, i64)> = fr
            .iter()
            .enumerate()
            .map(|(m, f)| match ranges.get(f) {
                Some(r) => range_of(r, ctx),
                None => Ok((1, ext[m])),
            })
            .collect::<R<_>>()?;
        match &frame {
            None => frame = Some((fr.clone(), rows.clone())),
            Some((f0, r0)) => {
                if *f0 != fr || *r0 != rows {
                    return Err(fail(format!(
                        "`{v}` does not share the frame of `{}` \
                         (recurrence_group_axis_mismatch)",
                        g[0]
                    )));
                }
            }
        }
        let (mut reads, mut bare) = (Vec::new(), None);
        member_reads(def, &names, &mut Vec::new(), &mut reads, &mut bare);
        if let Some(b) = bare {
            return Err(fail(format!("`{v}` reads member `{b}` bare, at no cell")));
        }
        for MemberRead {
            target: t,
            args,
            scopes,
        } in reads
        {
            if args.len() != fr.len() {
                return Err(fail(format!(
                    "`{v}` reads `{t}` without indexing every frame dimension"
                )));
            }
            if scopes
                .iter()
                .skip(1)
                .any(|n| binders(n).iter().any(|x| fr.contains(x)))
            {
                return Err(fail(format!(
                    "`{v}` reads `{t}` under a shadowed frame index"
                )));
            }
            let moved: Vec<usize> = args
                .iter()
                .enumerate()
                .filter(|(m, a)| !matches!(a, Expr::Variable(x) if *x == fr[*m]))
                .map(|(m, _)| m)
                .collect();
            if moved.is_empty() {
                if t == v {
                    return Err(fail(format!("`{v}` reads its own cell")));
                }
                let q = g.iter().position(|x| x == t).expect("a member");
                same.push((p, q));
            }
            if t != v && moved.len() == 1 {
                let m = moved[0];
                let mut bounds: HashMap<_, _> =
                    fr.iter().cloned().zip(rows.iter().copied()).collect();
                for n in scopes {
                    for name in binders(n) {
                        if let Some(range) = n.ranges.as_ref().and_then(|r| r.get(&name)) {
                            bounds.remove(&name);
                            if let Ok(b) = range_of(range, ctx) {
                                bounds.insert(name, b);
                            }
                        } else if !fr.contains(&name) {
                            bounds.remove(&name);
                        }
                    }
                }
                // Removing the frame term can cancel rounded operations in
                // the source or create new intermediate values in the lag.
                let lag_bounds = exact_index_bounds(&args[m], &bounds, max_exact)
                    .and_then(|_| axis_lag(&fr[m], &args[m], &bounds))
                    .and_then(|l| exact_index_bounds(&l, &bounds, max_exact));
                match lag_bounds {
                    Ok((lo, _, _, _)) if lo >= 1 => {}
                    Err(IndexBoundsError::Overflow) => {
                        return Err(fail(format!(
                            "`{v}` reads peer `{t}` along `{}` with subscript or lag bounds \
                             that overflow i64",
                            fr[m]
                        )));
                    }
                    Err(IndexBoundsError::Inexact) => {
                        return Err(fail(format!(
                            "`{v}` reads peer `{t}` along `{}` with subscript or lag arithmetic \
                             that is not provably exact in {precision}",
                            fr[m]
                        )));
                    }
                    _ => {
                        return Err(fail(format!(
                            "`{v}` reads peer `{t}` at a lag along `{}` that is not provably strictly earlier",
                            fr[m]
                        )));
                    }
                }
            }
            for m in moved {
                if !dims.contains(&m) {
                    dims.push(m);
                }
            }
        }
    }
    let (fr, rows) = frame.expect("a group has members");
    let dim = match dims[..] {
        [d] => d,
        [] => return Err(fail("no read moves along an axis".into())),
        _ => {
            return Err(fail(
                "its reads move along more than one axis (recurrence_group_axis_mismatch)".into(),
            ))
        }
    };
    // within-cell order: a member read at the cell being written first, ties
    // in equation order (Kahn's algorithm over the same-cell reads)
    let pos: HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut indeg = vec![0usize; g.len()];
    for (p, _) in &same {
        indeg[*p] += 1;
    }
    let mut done = vec![false; g.len()];
    let mut within: Vec<String> = Vec::with_capacity(g.len());
    while within.len() < g.len() {
        let next = (0..g.len())
            .filter(|&i| !done[i] && indeg[i] == 0)
            .min_by_key(|&i| pos[g[i].as_str()]);
        let Some(i) = next else {
            let cyc: Vec<String> = (0..g.len())
                .filter(|&i| !done[i])
                .map(|i| format!("`{}`", g[i]))
                .collect();
            return Err(fail(format!(
                "same-cell reads between {} form a cycle (recurrence_not_wellfounded)",
                cyc.join(", ")
            )));
        };
        done[i] = true;
        within.push(g[i].clone());
        for (p, q) in &same {
            if *q == i {
                indeg[*p] -= 1;
            }
        }
    }
    g.iter()
        .map(|v| {
            let shape = declared_shape(sv, v, fr.len())
                .ok_or_else(|| fail(format!("`{v}` needs a declared shape for its frame")))?;
            Ok(Recurrence {
                name: v.clone(),
                frame: fr.clone(),
                rows: rows.clone(),
                dim,
                shape,
                group: within.clone(),
            })
        })
        .collect()
}

fn declared_shape(sv: &SysView, name: &str, rank: usize) -> Option<Vec<String>> {
    sv.variables
        .get(name)?
        .shape
        .as_ref()
        .filter(|s| s.len() == rank)
        .cloned()
}

fn recognize(v: &str, def: &Expr, sv: &SysView, ctx: &Ctx) -> R<Recurrence> {
    let fail = |why: &str| BandError(format!("recurrence `{v}`: {why} (esm-spec §4.3.1.1)"));
    let ext = ctx.shapes.get(v).cloned().unwrap_or_default();
    let Expr::Operator(n) = def else {
        return Err(fail("its definition is not a faq over its frame"));
    };
    let frame = match (&n.op[..], &n.output_idx) {
        ("faq", Some(o)) if !o.is_empty() && o.len() == ext.len() => o.clone(),
        _ => return Err(fail("its definition is not a faq over its frame")),
    };
    let shape = declared_shape(sv, v, frame.len())
        .ok_or_else(|| fail("it needs a declared shape for its frame"))?;
    if frame.iter().any(|x| x.parse::<i64>().is_ok()) {
        return Err(fail("a singleton output index is not a frame symbol"));
    }
    let empty = HashMap::new();
    let ranges = n.ranges.as_ref().unwrap_or(&empty);
    let rows: Vec<(i64, i64)> = frame
        .iter()
        .enumerate()
        .map(|(m, f)| match ranges.get(f) {
            Some(r) => range_of(r, ctx),
            None => Ok((1, ext[m])),
        })
        .collect::<R<_>>()?;
    let (mut reads, mut bare) = (Vec::new(), false);
    self_reads(def, v, &mut reads, &mut bare);
    if bare {
        return Err(fail("a bare self-reference has no cell"));
    }
    let mut dims: Vec<usize> = Vec::new();
    for args in &reads {
        if args.len() != frame.len() {
            return Err(fail("a self-read does not index every frame dimension"));
        }
        for (m, a) in args.iter().enumerate() {
            if !matches!(a, Expr::Variable(x) if *x == frame[m]) && !dims.contains(&m) {
                dims.push(m);
            }
        }
    }
    match dims[..] {
        [d] => Ok(Recurrence {
            name: v.to_string(),
            frame,
            rows,
            dim: d,
            shape,
            group: Vec::new(),
        }),
        [] => Err(fail("a self-read reads its own cell")),
        _ => Err(fail("self-reads move along more than one axis")),
    }
}

/// The names reachable from `seeds` through the observed definitions, read
/// backwards: every observed whose definition (transitively) reads a seed.
pub(crate) fn reader_closure(
    obs: &HashMap<String, Expr>,
    seeds: &HashSet<String>,
) -> HashSet<String> {
    let deps: HashMap<&String, HashSet<String>> =
        obs.iter().map(|(n, e)| (n, free_vars(e))).collect();
    let mut keep: HashSet<String> = HashSet::new();
    loop {
        let before = keep.len();
        for (n, fv) in &deps {
            if !keep.contains(*n) && fv.iter().any(|x| seeds.contains(x) || keep.contains(x)) {
                keep.insert((*n).clone());
            }
        }
        if keep.len() == before {
            return keep;
        }
    }
}

/// The recurrences that move with `seeds` (an axis's targets, or a pair's
/// two target sets): the active intermediates of a pass.
pub(crate) fn active(
    recs: &[Recurrence],
    obs: &HashMap<String, Expr>,
    seeds: &HashSet<String>,
) -> Vec<Recurrence> {
    let moving = reader_closure(obs, seeds);
    recs.iter()
        .filter(|r| moving.contains(&r.name))
        .cloned()
        .collect()
}

// ── the lag of a self band ──────────────────────────────────────────────────

/// Active recurrences whose definitions read one another (directly or
/// through other recurrences) form one coupled system along the axis: one
/// transfer `T = (I − G)⁻¹` per recurrence cannot express it, and the chain
/// rule through them would not terminate. Refused, naming the cycle
/// (recurrence.jl `_check_uncoupled`).
pub(crate) fn check_uncoupled(act: &[Recurrence], rec_rows: &[JacEntry]) -> R<()> {
    // a group (esm-spec §4.3.1.2) is one node: the reads between its
    // members are carried by its one transfer, never composed member by
    // member
    let node: HashMap<&str, &str> = act
        .iter()
        .map(|r| {
            let rep = r.group.first().map_or(r.name.as_str(), String::as_str);
            (r.name.as_str(), rep)
        })
        .collect();
    let mut deps: HashMap<&str, Vec<&str>> = node.values().map(|n| (*n, Vec::new())).collect();
    for en in rec_rows {
        let (Some(u), Some(v)) = (node.get(en.u.as_str()), node.get(en.v.as_str())) else {
            continue;
        };
        if u != v {
            deps.get_mut(u).expect("a node").push(v);
        }
    }
    for d in deps.values_mut() {
        d.sort_unstable();
        d.dedup();
    }
    // 1 on the path, 2 done
    fn visit<'a>(
        n: &'a str,
        deps: &HashMap<&'a str, Vec<&'a str>>,
        state: &mut HashMap<&'a str, u8>,
        path: &mut Vec<&'a str>,
    ) -> R<()> {
        match state.get(n) {
            Some(2) => return Ok(()),
            Some(1) => {
                let at = path.iter().position(|p| *p == n).unwrap_or(0);
                let cyc: Vec<String> = path[at..].iter().map(|c| format!("`{c}`")).collect();
                return Err(BandError(format!(
                    "recurrences {} read each other: a coupled system has no transfer per \
                     recurrence (esm-jacobian-spec.md §4.5)",
                    cyc.join(", ")
                )));
            }
            _ => {}
        }
        state.insert(n, 1);
        path.push(n);
        for d in &deps[n] {
            visit(d, deps, state, path)?;
        }
        path.pop();
        state.insert(n, 2);
        Ok(())
    }
    let mut state = HashMap::new();
    let mut path = Vec::new();
    for r in act {
        visit(node[r.name.as_str()], &deps, &mut state, &mut path)?;
    }
    Ok(())
}

/// `lag = k − (column index along the axis)` of a band of `V`'s definition
/// with respect to `V` itself (a self band), over its row index `k` (a name
/// or a pinned literal). The column index must be affine in `k` with
/// coefficient 1, and every other dimension the identity (esm-spec
/// §4.3.1.1), or the band is refused; so is a literal lag below 1, a
/// self-read that is not strictly earlier on the axis (its sweep term would
/// be gated to zero, never evaluated).
pub(crate) fn lag(rec: &Recurrence, b: &Band) -> R<Expr> {
    let l = lag_expr(rec, b)?;
    if let Expr::Integer(i) = simp(&l) {
        if i < 1 {
            return Err(BandError(format!(
                "recurrence `{}`: a self-read at lag {i} along `{}` is not strictly \
                 earlier on its axis (esm-spec §4.3.1.1)",
                rec.name, rec.frame[rec.dim]
            )));
        }
    }
    Ok(l)
}

/// The lag of a band of member `rec`'s definition with respect to column
/// `col`, a member of the same group (esm-spec §4.3.1.2) or `rec` itself:
/// [`lag`] for a self band; for a peer, recognition has proved each read
/// strictly earlier or identified it as an explicit same-cell read.
pub(crate) fn member_lag(rec: &Recurrence, col: &str, b: &Band) -> R<Expr> {
    if col == rec.name {
        lag(rec, b)
    } else {
        peer_lag(rec, b)
    }
}

/// The lag of a band between two members of one group (either may be
/// `rec`, whose frame and axis every member shares): non-negative.
fn peer_lag(rec: &Recurrence, b: &Band) -> R<Expr> {
    let l = lag_expr(rec, b)?;
    if let Expr::Integer(i) = simp(&l) {
        if i < 0 {
            return Err(BandError(format!(
                "recurrence group of `{}`: a read between members at lag {i} along `{}` \
                 is later on its axis (esm-spec §4.3.1.2)",
                rec.name, rec.frame[rec.dim]
            )));
        }
        return Ok(int(i));
    }
    Ok(l)
}

/// The lag expression of [`lag`], before its sign check.
fn lag_expr(rec: &Recurrence, b: &Band) -> R<Expr> {
    if b.join.is_some() {
        // The sweep term's contraction cannot carry a relational join.
        return Err(BandError(format!(
            "recurrence `{}`: joined recurrence bands are not supported",
            rec.name
        )));
    }
    let fail = || {
        BandError(format!(
            "recurrence `{}`: a self-read is not `{}` minus a lag along its axis \
             (esm-spec §4.3.1.1)",
            rec.name, rec.frame[rec.dim]
        ))
    };
    for (m, (r, c)) in b.ridx.iter().zip(&b.cidx).enumerate() {
        if m == rec.dim {
            continue;
        }
        let same = match r {
            RIdx::Name(n) => matches!(c, Expr::Variable(x) if x == n),
            RIdx::Fixed(i) => matches!(c, Expr::Integer(j) if j == i),
        };
        if !same {
            return Err(BandError(format!(
                "recurrence `{}`: a self-read moves along dimension {} besides its axis \
                 (esm-spec §4.3.1.1)",
                rec.name,
                m + 1
            )));
        }
    }
    let c = &b.cidx[rec.dim];
    match &b.ridx[rec.dim] {
        RIdx::Fixed(k) => {
            if free_vars(c).iter().any(|x| rec.frame.contains(x)) {
                return Err(fail());
            }
            Ok(simp(&op("-", vec![int(*k), c.clone()])))
        }
        RIdx::Name(k) => axis_lag(k, c, &index_box(b))
            .map(|l| simp(&l))
            .map_err(|_| fail()),
    }
}

/// The frame coefficient and frame-independent offset of an affine subscript.
fn axis_affine(
    k: &str,
    e: &Expr,
    bounds: &HashMap<String, (i64, i64)>,
) -> Result<(i64, Expr), IndexBoundsError> {
    use IndexBoundsError::{Overflow, Unknown};

    match e {
        Expr::Variable(x) if x == k => Ok((1, int(0))),
        Expr::Operator(n) => match (n.op.as_str(), n.args.as_slice()) {
            ("+", args) if !args.is_empty() => {
                let mut coef = 0i64;
                let mut offsets = Vec::new();
                for a in args {
                    let (term, offset) = axis_affine(k, a, bounds)?;
                    coef = coef.checked_add(term).ok_or(Overflow)?;
                    if !matches!(offset, Expr::Integer(0)) {
                        offsets.push(offset);
                    }
                }
                Ok((coef, plus_fold(offsets, int(0))))
            }
            ("-", [a, b]) => {
                let (ac, a) = axis_affine(k, a, bounds)?;
                let (bc, b) = axis_affine(k, b, bounds)?;
                let coef = ac.checked_sub(bc).ok_or(Overflow)?;
                let offset = if matches!(b, Expr::Integer(0)) {
                    a
                } else {
                    op("-", vec![a, b])
                };
                Ok((coef, offset))
            }
            ("*", [a, b]) => {
                let (ac, a) = axis_affine(k, a, bounds)?;
                let (bc, b) = axis_affine(k, b, bounds)?;
                let scale = |coef: i64, factor: &Expr| {
                    let (lo, hi, _, _) = checked_index_bounds(factor, bounds)?;
                    if lo != hi {
                        return Err(Unknown);
                    }
                    coef.checked_mul(lo).ok_or(Overflow)
                };
                let coef = match (ac, bc) {
                    (0, 0) => 0,
                    (0, bc) => scale(bc, &a)?,
                    (ac, 0) => scale(ac, &b)?,
                    _ => return Err(Unknown),
                };
                Ok((coef, op("*", vec![a, b])))
            }
            _ if free_vars(e).contains(k) => Err(Unknown),
            _ => Ok((0, e.clone())),
        },
        _ => Ok((0, e.clone())),
    }
}

/// Extract `k - subscript` without simplification so recognition can check
/// the lag's intermediate arithmetic before folding it.
fn axis_lag(
    k: &str,
    c: &Expr,
    bounds: &HashMap<String, (i64, i64)>,
) -> Result<Expr, IndexBoundsError> {
    let (coef, offset) = axis_affine(k, c, bounds)?;
    if coef != 1 {
        return Err(IndexBoundsError::Unknown);
    }
    if matches!(offset, Expr::Integer(0)) {
        return Ok(offset);
    }
    if let Expr::Operator(n) = &offset {
        if let ("-", [Expr::Integer(0), lag]) = (n.op.as_str(), n.args.as_slice()) {
            return Ok(lag.clone());
        }
    }
    // EarthSciAST's affine recurrence checker accepts binary subtraction.
    Ok(op("-", vec![int(0), offset]))
}

/// Whether `e` is an integer literal `≥ lo`.
fn lit_at_least(e: &Expr, lo: i64) -> bool {
    matches!(e, Expr::Integer(i) if *i >= lo)
}

// ── sweep terms ─────────────────────────────────────────────────────────────

/// A band of `V`'s definition placed on the sweep frame: the substitution of
/// its row names by frame expressions and the conditions that keep the
/// frame point inside its row box. `at[m]` is the frame expression of
/// dimension `m`, `plain[m]` whether it is the frame symbol itself (ranging
/// over `rec.rows[m]`, so a full-range row box needs no condition).
fn place(
    rec: &Recurrence,
    b: &Band,
    at: &[Expr],
    plain: &[bool],
) -> (HashMap<String, Expr>, Vec<Expr>) {
    let mut sigma = HashMap::new();
    let mut conds = Vec::new();
    for (m, r) in b.ridx.iter().enumerate() {
        match r {
            RIdx::Name(n) => {
                sigma.insert(n.clone(), at[m].clone());
                let (lo, hi) = b.rows[m];
                let (flo, fhi) = rec.rows[m];
                if !plain[m] || lo > flo {
                    conds.push(op(">=", vec![at[m].clone(), int(lo)]));
                }
                if !plain[m] || hi < fhi {
                    conds.push(op("<=", vec![at[m].clone(), int(hi)]));
                }
            }
            RIdx::Fixed(c) => conds.push(op("==", vec![at[m].clone(), int(*c)])),
        }
    }
    (sigma, conds)
}

/// One band's term in a sweep body: `coef · read` at the frame point,
/// under `conds` (the row box, the band's `where`, the read's own
/// conditions), summed over the band's contracted names. The conditions
/// gate the read through `ifelse`, which a recurrence body evaluates
/// branch-first (esm-spec §4.3.1.1), so a guarded self-read is never
/// reached outside its axis.
fn term(
    b: &Band,
    sigma: &HashMap<String, Expr>,
    conds: Vec<Expr>,
    read: Expr,
    zero: &Expr,
) -> Expr {
    let mut conds = conds;
    if let Some(g) = &b.guard {
        conds.push(subst_free(g, sigma));
    }
    let body = op("*", vec![subst_free(&b.coef, sigma), read]);
    let body = match and_all(conds) {
        None => body,
        Some(c) => op("ifelse", vec![c, body, zero.clone()]),
    };
    if b.contracted.is_empty() {
        return body;
    }
    faq(Vec::new(), b.contracted.clone(), body)
}

/// The forward read of a self band at frame `frame` (a frame symbol per
/// dimension): `self[frame with axis − lag, extra…]`, with the conditions
/// that the lag is positive and the read cell is on the axis.
fn self_read(
    rec: &Recurrence,
    b: &Band,
    sigma: &HashMap<String, Expr>,
    target: &str,
    extra: &[Expr],
) -> R<(Expr, Vec<Expr>)> {
    lag_read(rec, b, &lag(rec, b)?, sigma, target, extra)
}

/// [`self_read`] at the lag `l0` (over the band's own names): a member of
/// a group reads a peer's sweep variable this way. A literal lag 0 is a
/// same-cell read, of the cell being written, with no condition.
fn lag_read(
    rec: &Recurrence,
    b: &Band,
    l0: &Expr,
    sigma: &HashMap<String, Expr>,
    target: &str,
    extra: &[Expr],
) -> R<(Expr, Vec<Expr>)> {
    let l = subst_free(l0, sigma);
    let d = rec.dim;
    if matches!(l, Expr::Integer(0)) {
        let mut idx: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
        idx.extend(extra.iter().cloned());
        return Ok((index(target, idx), Vec::new()));
    }
    let pos = op("-", vec![var(&rec.frame[d]), l.clone()]);
    let mut conds = Vec::new();
    if !lit_at_least(&l, 1) {
        conds.push(op(">=", vec![l.clone(), int(1)]));
    }
    let row_lo = match &b.ridx[d] {
        RIdx::Name(_) => b.rows[d].0,
        RIdx::Fixed(c) => *c,
    };
    let provable = matches!(&l, Expr::Integer(i) if row_lo - i >= rec.lo());
    if !provable {
        conds.push(op(">=", vec![pos.clone(), int(rec.lo())]));
    }
    let mut idx: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
    idx[d] = pos;
    idx.extend(extra.iter().cloned());
    Ok((index(target, idx), conds))
}

/// How a forward sweep reads a column of one of `V`'s bands: `Some((read,
/// conds))` given the column's substituted index expressions; the self
/// column is handled by the sweep.
pub(crate) type ColRead<'a> = dyn Fn(&Band, &str, Vec<Expr>) -> R<Option<(Expr, Vec<Expr>)>> + 'a;

/// The forward (tangent) sweep of recurrence `rec`: one `faq` over its
/// frame whose body adds, per band of `V`'s definition (`own`, rows `V`),
/// `coef · col(read)`; a self band reads the sweep variable `target` itself
/// one lag back. A recurrence by esm-spec §4.3.1.1: well-founded because
/// every self-read is guarded to a strictly earlier cell on the axis.
pub(crate) fn forward_sweep(
    rec: &Recurrence,
    own: &[&Band],
    own_cols: &[&str],
    target: &dyn Fn(&str) -> Option<String>,
    col: &ColRead,
    zero: &Expr,
) -> R<Expr> {
    let at: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
    let plain = vec![true; at.len()];
    let mut terms = Vec::new();
    for (b, c) in own.iter().zip(own_cols) {
        let (sigma, mut conds) = place(rec, b, &at, &plain);
        let read = if rec.carries(c) {
            // the sweep variable of `c`: this one, or a group peer's
            let t = target(c).ok_or_else(|| {
                BandError(format!(
                    "recurrence `{}`: no sweep variable for `{c}`",
                    rec.name
                ))
            })?;
            let l0 = member_lag(rec, c, b)?;
            let (r, cs) = lag_read(rec, b, &l0, &sigma, &t, &[])?;
            conds.extend(cs);
            r
        } else {
            let ci: Vec<Expr> = b.cidx.iter().map(|x| subst_free(x, &sigma)).collect();
            match col(b, c, ci)? {
                None => continue,
                Some((r, cs)) => {
                    conds.extend(cs);
                    r
                }
            }
        };
        terms.push(term(b, &sigma, conds, read, zero));
    }
    let ranges = rec
        .frame
        .iter()
        .zip(&rec.rows)
        .map(|(f, (lo, hi))| (f.clone(), *lo, *hi))
        .collect();
    Ok(faq(
        rec.frame.clone(),
        ranges,
        plus_fold(terms, zero.clone()),
    ))
}

/// The adjoint sweep of recurrence `rec`, written ascending on the REVERSED
/// axis (the spec admits no backward lag): `target[o, k̃]` is the
/// accumulated cotangent of `V[o, lo + hi − k̃]`,
///
/// ```text
/// V̂[m] = src[m] + Σ_{self points p, col(p) = m} coef(p) · V̂[row(p)]
/// ```
///
/// with `row(p)` on the axis `m + lag(p)`, i.e. `k̃ − lag` reversed. `src`
/// reads the cotangent arriving from the readers at the actual cell (a
/// function of the actual axis position expression).
pub(crate) fn adjoint_sweep(
    rec: &Recurrence,
    own: &[(&Band, &str, &str)],
    src: Expr,
    zero: &Expr,
) -> R<Expr> {
    let d = rec.dim;
    let actual = op("-", vec![int(rec.flip()), var(&rec.frame[d])]);
    let mut terms = vec![src];
    for (b, row, target) in own {
        // a band of member `row`'s definition on `rec`: `rec` itself, or a
        // group peer whose reversed sweep `target` carries its cotangent
        let l0 = if *row == rec.name {
            lag(rec, b)?
        } else {
            peer_lag(rec, b)?
        };
        // the other frame dimensions first: the lag may read them
        let mut at: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
        let mut plain = vec![true; at.len()];
        let o_sigma: HashMap<String, Expr> = b
            .ridx
            .iter()
            .enumerate()
            .filter(|(m, _)| *m != d)
            .filter_map(|(m, r)| match r {
                RIdx::Name(n) => Some((n.clone(), at[m].clone())),
                RIdx::Fixed(_) => None,
            })
            .collect();
        let l = subst_free(&l0, &o_sigma);
        at[d] = op("+", vec![actual.clone(), l.clone()]);
        plain[d] = false;
        let (sigma, mut conds) = place(rec, b, &at, &plain);
        let mut idx: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
        if !matches!(l, Expr::Integer(0)) {
            // a same-cell read (lag 0) reads the cell being written
            let pos = op("-", vec![var(&rec.frame[d]), l.clone()]);
            if !lit_at_least(&l, 1) {
                conds.push(op(">=", vec![l.clone(), int(1)]));
            }
            conds.push(op(">=", vec![pos.clone(), int(rec.lo())]));
            idx[d] = pos;
        }
        terms.push(term(b, &sigma, conds, index(target, idx), zero));
    }
    let ranges = rec
        .frame
        .iter()
        .zip(&rec.rows)
        .map(|(f, (lo, hi))| (f.clone(), *lo, *hi))
        .collect();
    Ok(faq(
        rec.frame.clone(),
        ranges,
        plus_fold(terms, zero.clone()),
    ))
}

/// The actual cell of `rec` a reversed sweep `target` holds at row point
/// `rho` (one index expression per frame dimension): `target[rho with the
/// axis reversed]`.
pub(crate) fn reversed_read(rec: &Recurrence, target: &str, rho: Vec<Expr>) -> Expr {
    let mut idx = rho;
    let d = rec.dim;
    idx[d] = op("-", vec![int(rec.flip()), idx[d].clone()]);
    index(target, idx)
}

// ── the transfer recurrence and materialization ─────────────────────────────

/// Every name the source holds — variables, index sets and every name its
/// equations use — so a generated name stays clear of them.
fn source_names(sv: &SysView) -> HashSet<String> {
    let mut t: HashSet<String> = sv.variables.keys().cloned().collect();
    t.extend(sv.index_sets.keys().cloned());
    for eq in sv.equations.iter() {
        all_names(&eq.lhs, &mut t);
        all_names(&eq.rhs, &mut t);
    }
    t
}

/// The transfer variables, keyed `(row recurrence, source recurrence)`: for
/// a single recurrence `V` the one `(V, V)`, `_tr_<V>`; for each member `P`
/// of a group (esm-spec §4.3.1.2) one per member `Q`, `_tr_<P>_<Q>` (the
/// block `∂P / ∂(source of Q)` of the group's transfer). `_` appended until
/// clear of every name of the source and of the names before it.
pub(crate) fn transfer_names(
    sv: &SysView,
    recs: &[Recurrence],
) -> HashMap<(String, String), String> {
    let mut taken = source_names(sv);
    let mut out = HashMap::new();
    let mut fresh = |base: String| {
        let mut nm = base;
        while taken.contains(&nm) {
            nm.push('_');
        }
        taken.insert(nm.clone());
        nm
    };
    for r in recs {
        if r.group.is_empty() {
            let nm = fresh(format!("_tr_{}", r.name));
            out.insert((r.name.clone(), r.name.clone()), nm);
        } else {
            for q in &r.group {
                let nm = fresh(format!("_tr_{}_{}", r.name, q));
                out.insert((r.name.clone(), q.clone()), nm);
            }
        }
    }
    out
}

/// The bands of `rec`'s definition on its carried columns, in within-cell
/// order (just its self bands for a single recurrence). The definition is
/// inlined as a row's right-hand side so a cell read aligns by index-set name.
fn member_bands(
    rec: &Recurrence,
    obs: &HashMap<String, Expr>,
    recs: &[Recurrence],
    ctx: &Ctx,
    scalars: &HashSet<String>,
) -> R<Vec<(String, Band)>> {
    let mut map = obs.clone();
    for r in recs {
        map.remove(&r.name);
    }
    let cols = rec.members();
    // only the observed that move with the recurrence itself, and those a
    // column index of the definition reads (`inlinable_observed`'s clause 2,
    // so a lag through a constant observed is still a literal): the rest
    // have a zero derivative with respect to it and stay reads, so the
    // definition is never unfolded through the whole observed graph
    let mut keep = crate::system::moving_observed(&map, &cols.iter().cloned().collect());
    crate::system::subscript_observed(&mut keep, obs, &[], std::slice::from_ref(&rec.name));
    map.retain(|k, _| keep.contains(k));
    let def = crate::jacobian::inline_row(
        &obs[&rec.name],
        &rec.name,
        &map,
        &mut None,
        ctx,
        obs,
        scalars,
    )?;
    let shape = ctx.shapes.get(&rec.name).cloned().unwrap_or_default();
    let fv = free_vars(&def);
    let mut out = Vec::new();
    for c in cols {
        if !fv.contains(&c) && c != rec.name {
            continue;
        }
        // through `ref_bands`: the definition may hold operator references
        for b in merge_bands(crate::operator_refs::ref_bands(
            &def, &c, ctx, &shape, true,
        )?) {
            out.push((c.clone(), normalize_band(&b)));
        }
    }
    Ok(out)
}

/// The output index name of the transfer recurrence's extra axis: `_tj`,
/// `_j` appended until clear of the frame and of every name in `bs`.
fn transfer_j<'b>(rec: &Recurrence, bs: impl IntoIterator<Item = &'b Band>) -> String {
    let mut taken: HashSet<String> = rec.frame.iter().cloned().collect();
    for b in bs {
        all_names(&b.coef, &mut taken);
        taken.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
    }
    let mut j = "_tj".to_string();
    while taken.contains(&j) {
        j.push_str("_j");
    }
    j
}

/// The transfer recurrence `T` of `rec` (spec §4.5): over the frame plus one
/// output index `j` on the axis,
///
/// ```text
/// T[o, k, j] = [k == j] + Σ_{self bands} coef · T[o, k − lag, j]
/// ```
///
/// so `T[o, ·, ·] = (I − G)⁻¹` on each line: `∂V[o, k] / ∂(source at [o, j])`.
/// Lower triangular on each line (zero for `j > k`). `scalars` names the
/// view's variables declared without a shape that are not observed (an
/// elementwise observed read at a cell in the definition reads them
/// unchanged). For a recurrence group use [`auxiliary`], which emits the
/// coupled transfer definitions.
pub fn transfer_definition(
    rec: &Recurrence,
    obs: &HashMap<String, Expr>,
    recs: &[Recurrence],
    ctx: &Ctx,
    tname: &str,
    scalars: &HashSet<String>,
) -> R<Expr> {
    if !rec.group.is_empty() {
        return Err(BandError(format!(
            "recurrence `{}` belongs to a group; use auxiliary for its group transfer",
            rec.name
        )));
    }
    let bs = member_bands(rec, obs, recs, ctx, scalars)?;
    let j = transfer_j(rec, bs.iter().map(|(_, b)| b));
    let d = rec.dim;
    let at: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
    let plain = vec![true; at.len()];
    let zero = int(0);
    let mut terms = vec![op(
        "ifelse",
        vec![op("==", vec![var(&rec.frame[d]), var(&j)]), int(1), int(0)],
    )];
    for (_, b) in &bs {
        let (sigma, mut conds) = place(rec, b, &at, &plain);
        let (r, cs) = self_read(rec, b, &sigma, tname, &[var(&j)])?;
        conds.extend(cs);
        terms.push(term(b, &sigma, conds, r, &zero));
    }
    let mut ranges: Vec<(String, i64, i64)> = rec
        .frame
        .iter()
        .zip(&rec.rows)
        .map(|(f, (lo, hi))| (f.clone(), *lo, *hi))
        .collect();
    ranges.push((j.clone(), rec.rows[d].0, rec.rows[d].1));
    let mut out = rec.frame.clone();
    out.push(j);
    Ok(canon_lits(&faq(out, ranges, plus_fold(terms, zero))))
}

/// The transfer recurrences of a group (esm-spec §4.3.1.2) for source
/// member `q`: one per member `P` (`names[(P, q)]`), together a recurrence
/// group over the frame plus one output index `j` on the axis,
///
/// ```text
/// T_Pq[o, k, j] = [P == q][k == j] + Σ_R Σ_{bands of P on R} coef · T_Rq[o, k − lag, j]
/// ```
///
/// so `T_Pq[o, k, j] = ∂P[o, k] / ∂(source of q at [o, j])`. A band at lag 0
/// (a same-cell read of an earlier member) reads `T_Rq` at the cell being
/// written, which the within-cell order has already published. `bands` are
/// each member's [`member_bands`], `j` the extra index shared by every
/// member (one frame per group).
fn group_transfer_definitions(
    members: &[&Recurrence],
    bands: &HashMap<String, Vec<(String, Band)>>,
    q: &str,
    names: &HashMap<(String, String), String>,
    j: &str,
) -> R<Vec<(String, Expr)>> {
    let zero = int(0);
    let mut out = Vec::new();
    for rec in members {
        let d = rec.dim;
        let at: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
        let plain = vec![true; at.len()];
        let mut terms = Vec::new();
        if rec.name == q {
            terms.push(op(
                "ifelse",
                vec![op("==", vec![var(&rec.frame[d]), var(j)]), int(1), int(0)],
            ));
        }
        for (c, b) in &bands[&rec.name] {
            let (sigma, mut conds) = place(rec, b, &at, &plain);
            let l0 = member_lag(rec, c, b)?;
            let t = &names[&(c.clone(), q.to_string())];
            let (r, cs) = lag_read(rec, b, &l0, &sigma, t, &[var(j)])?;
            conds.extend(cs);
            terms.push(term(b, &sigma, conds, r, &zero));
        }
        let mut ranges: Vec<(String, i64, i64)> = rec
            .frame
            .iter()
            .zip(&rec.rows)
            .map(|(f, (lo, hi))| (f.clone(), *lo, *hi))
            .collect();
        ranges.push((j.to_string(), rec.rows[d].0, rec.rows[d].1));
        let mut o = rec.frame.clone();
        o.push(j.to_string());
        out.push((
            names[&(rec.name.clone(), q.to_string())].clone(),
            canon_lits(&faq(o, ranges, plus_fold(terms, zero.clone()))),
        ));
    }
    Ok(out)
}

/// The transfer band of `rec`: row `V` over its whole frame, column `V`'s
/// own source cell on the axis (contracted `κ ≤ k`), coefficient
/// `T[frame…, κ]`. Composed with a band of `V`'s definition it carries that
/// band's direct derivative along the line.
fn transfer_band(rec: &Recurrence, tname: &str) -> Band {
    let d = rec.dim;
    let mut kap = format!("{}_t", rec.frame[d]);
    while rec.frame.contains(&kap) {
        kap.push_str("_t");
    }
    let mut cidx: Vec<Expr> = rec.frame.iter().map(|f| var(f)).collect();
    cidx[d] = var(&kap);
    let mut tidx = cidx.clone();
    tidx[d] = var(&rec.frame[d]);
    tidx.push(var(&kap));
    Band {
        rows: rec.rows.clone(),
        ridx: rec.frame.iter().map(|f| RIdx::Name(f.clone())).collect(),
        cidx,
        coef: index(tname, tidx),
        contracted: vec![(kap.clone(), rec.rows[d].0, rec.rows[d].1)],
        guard: Some(op("<=", vec![var(&kap), var(&rec.frame[d])])),
        join: None,
    }
}

/// Every faq binder in `e`.
fn binder_names(e: &Expr, acc: &mut HashSet<String>, seen: &mut HashSet<*const ExpressionNode>) {
    if let Expr::Operator(n) = e {
        // The band keeps the visited nodes alive for the whole capture check.
        if !seen.insert(Arc::as_ptr(n)) {
            return;
        }
        if n.op == "faq" {
            acc.extend(binders(n));
        }
        n.for_each_child(&mut |c: &Expr| binder_names(c, acc, seen));
    }
}

/// The names a band holds: its index names and every name its expressions
/// use.
fn band_names(b: &Band) -> HashSet<String> {
    let mut t: HashSet<String> = HashSet::new();
    for r in &b.ridx {
        if let RIdx::Name(n) = r {
            t.insert(n.clone());
        }
    }
    t.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
    all_names(&b.coef, &mut t);
    for c in &b.cidx {
        all_names(c, &mut t);
    }
    if let Some(g) = &b.guard {
        all_names(g, &mut t);
    }
    t
}

/// The chain rule on two bands: `outer` (rows `R`, column `V` at `φ`)
/// followed by `inner` (rows `V`, column `x`). Each inner row name becomes
/// the outer column index it is read at; the inner contracted names are
/// renamed apart (`_c` appended) and become contracted names of the
/// composite. The inner row box and `V`'s extent (`shape_v`: a ghost read
/// of `V` contributes nothing) restrict the composite exactly: a bare outer
/// name tightens its own range, any other index expression adds `where`
/// conjuncts. `None` when the composite is empty.
fn compose(
    outer: &Band,
    inner: &Band,
    shape_v: &[i64],
    coefficients: &mut SimpMemo,
) -> R<Option<Band>> {
    let mut sigma: HashMap<String, Expr> = HashMap::new();
    let mut extra = Vec::new();
    if !inner.contracted.is_empty() {
        let outer_names = band_names(outer);
        let mut taken = None;
        for (n, lo, hi) in &inner.contracted {
            let nm = if outer_names.contains(n) {
                let taken = taken.get_or_insert_with(|| {
                    let mut names = outer_names.clone();
                    names.extend(band_names(inner));
                    names
                });
                let mut f = format!("{n}_c");
                while taken.contains(&f) {
                    f.push_str("_c");
                }
                taken.insert(f.clone());
                sigma.insert(n.clone(), var(&f));
                f
            } else {
                n.clone()
            };
            extra.push((nm, *lo, *hi));
        }
    }
    let mut rows = outer.rows.clone();
    let mut ctr = outer.contracted.clone();
    let mut conds: Vec<Expr> = Vec::new();
    // `lo ≤ e ≤ hi` exactly: tighten the range of a bare outer name, else
    // a conjunct per violated side
    let mut restrict = |e: &Expr, lo: i64, hi: i64, conds: &mut Vec<Expr>| {
        if let Expr::Variable(nm) = e {
            for (k, r) in outer.ridx.iter().enumerate() {
                if matches!(r, RIdx::Name(x) if x == nm) {
                    rows[k] = (rows[k].0.max(lo), rows[k].1.min(hi));
                    return;
                }
            }
            for c in ctr.iter_mut() {
                if c.0 == *nm {
                    c.1 = c.1.max(lo);
                    c.2 = c.2.min(hi);
                    return;
                }
            }
        }
        if lo == hi {
            conds.push(op("==", vec![e.clone(), int(lo)]));
        } else {
            conds.push(op("<=", vec![int(lo), e.clone()]));
            conds.push(op("<=", vec![e.clone(), int(hi)]));
        }
    };
    for (m, e) in outer.cidx.iter().enumerate() {
        let n = shape_v.get(m).copied().unwrap_or(1);
        let (lo, hi) = match &inner.ridx[m] {
            RIdx::Name(_) => inner.rows[m],
            RIdx::Fixed(c) => (*c, *c),
        };
        // V's extent and the inner box together
        let (lo, hi) = (lo.max(1), hi.min(n));
        if !in_range(e, outer, lo, hi) {
            restrict(e, lo, hi, &mut conds);
        }
        if let RIdx::Name(nm) = &inner.ridx[m] {
            sigma.insert(nm.clone(), e.clone());
        }
    }
    if rows.iter().any(|(lo, hi)| hi < lo) || ctr.iter().any(|(_, lo, hi)| hi < lo) {
        return Ok(None);
    }
    // a capture check: no faq inside the inner band may bind a name the
    // substituted index expressions read
    let mut bound = HashSet::new();
    let mut seen = HashSet::new();
    for e in std::iter::once(&inner.coef)
        .chain(&inner.cidx)
        .chain(&inner.guard)
    {
        binder_names(e, &mut bound, &mut seen);
    }
    let read: HashSet<String> = sigma.values().flat_map(free_vars).collect();
    if let Some(n) = bound.iter().filter(|n| read.contains(*n)).min() {
        return Err(BandError(format!(
            "composing through a recurrence would capture `{n}` under a nested sum"
        )));
    }
    let guard = crate::reductions::conj(
        crate::reductions::conj(outer.guard.clone(), and_all(conds)),
        inner.guard.as_ref().map(|g| subst_free(g, &sigma)),
    );
    if inner.join.is_some() || outer.join.is_some() {
        return Err(BandError(
            "a joined faq node through a recurrence is not supported".into(),
        ));
    }
    let b = Band {
        rows,
        ridx: outer.ridx.clone(),
        cidx: inner.cidx.iter().map(|c| subst_free(c, &sigma)).collect(),
        coef: int(1),
        contracted: [ctr, extra].concat(),
        guard,
        join: None,
    };
    // Clip before building the product. Share coefficients across regions
    // whose normalization keeps the product, so the memo cannot retain
    // branches and subtrees that would be discarded during pinning.
    Ok(tidy(b).map(|mut b| {
        let pins_indices = b
            .ridx
            .iter()
            .zip(&b.rows)
            .any(|(r, (lo, hi))| matches!(r, RIdx::Name(_)) && lo == hi)
            || b.contracted.iter().any(|(_, lo, hi)| lo == hi);
        let product = mul(vec![outer.coef.clone(), subst_free(&inner.coef, &sigma)]);
        if pins_indices {
            b.coef = simp(&product);
            normalize_band(&b)
        } else {
            b.coef = coefficients.simp(&product);
            b
        }
    }))
}

/// The span of index expression `e` over `b`'s box (its row and contracted
/// names): the interval bounds of the `+ - *` core ([`index_bounds`], the
/// bounds §9.1's extent decision uses). When available, the bounds enclose
/// every value of `e`, so a comparison they decide holds or fails at every
/// point.
fn span(e: &Expr, b: &Band) -> Option<(i64, i64)> {
    index_bounds(e, &index_box(b)).map(|(lo, hi, _, _)| (lo, hi))
}

/// Whether index expression `e` provably lies in `[lo, hi]` at every point
/// of `b`'s box.
fn in_range(e: &Expr, b: &Band, lo: i64, hi: i64) -> bool {
    span(e, b).is_some_and(|(a, z)| lo <= a && z <= hi)
}

/// Tighten the range of the bare name `nm` of `b` to `[lo, hi]`; whether
/// `nm` is one of its row or contracted names.
fn tighten(b: &mut Band, nm: &str, lo: i64, hi: i64) -> bool {
    for (k, r) in b.ridx.iter().enumerate() {
        if matches!(r, RIdx::Name(x) if x == nm) {
            b.rows[k] = (b.rows[k].0.max(lo), b.rows[k].1.min(hi));
            return true;
        }
    }
    for c in b.contracted.iter_mut() {
        if c.0 == nm {
            c.1 = c.1.max(lo);
            c.2 = c.2.min(hi);
            return true;
        }
    }
    false
}

/// Decide what the box decides of a composite's `where` guard: a conjunct
/// that holds at every point is dropped, one that holds at none empties the
/// band (`None`), and a bound on a bare name tightens that name's range
/// instead. Repeated to a fixpoint, since a tightened range decides more;
/// the remaining conjuncts are kept once each, in order.
fn tidy(b: Band) -> Option<Band> {
    let mut b = b;
    loop {
        let Some(g) = b.guard.take() else { break };
        let mut keep: Vec<Expr> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut changed = false;
        for c in crate::reductions::conjuncts(&g) {
            let c = canon_lits(&c);
            if let Expr::Integer(i) = c {
                if i == 0 {
                    return None;
                }
                changed = true;
                continue;
            }
            if let Expr::Operator(n) = &c {
                if n.args.len() == 2 && matches!(&n.op[..], "<=" | "<" | ">=" | ">" | "==") {
                    // as `a ≤ z − off`
                    let (a, z, off) = match &n.op[..] {
                        "<=" | "==" => (&n.args[0], &n.args[1], 0),
                        "<" => (&n.args[0], &n.args[1], 1),
                        ">=" => (&n.args[1], &n.args[0], 0),
                        _ => (&n.args[1], &n.args[0], 1),
                    };
                    if let (Some(sa), Some(sz)) = (span(a, &b), span(z, &b)) {
                        if n.op == "==" {
                            if sa.0 == sa.1 && sz.0 == sz.1 {
                                if sa.0 != sz.0 {
                                    return None;
                                }
                                changed = true;
                                continue;
                            }
                            let pin = match (a, z) {
                                (Expr::Variable(x), Expr::Integer(v))
                                | (Expr::Integer(v), Expr::Variable(x)) => Some((x, *v)),
                                _ => None,
                            };
                            if let Some((x, v)) = pin {
                                if tighten(&mut b, x, v, v) {
                                    changed = true;
                                    continue;
                                }
                            }
                        } else {
                            if sa.1 <= sz.0 - off {
                                changed = true;
                                continue;
                            }
                            if sa.0 > sz.1 - off {
                                return None;
                            }
                            let bound = match (a, z) {
                                (Expr::Variable(x), Expr::Integer(v)) => {
                                    Some((x, i64::MIN, *v - off))
                                }
                                (Expr::Integer(v), Expr::Variable(x)) => {
                                    Some((x, *v + off, i64::MAX))
                                }
                                _ => None,
                            };
                            if let Some((x, lo, hi)) = bound {
                                if tighten(&mut b, x, lo, hi) {
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            if seen.insert(crate::helpers::skey(&c)) {
                keep.push(c);
            } else {
                changed = true;
            }
        }
        if b.rows.iter().any(|(lo, hi)| hi < lo) || b.contracted.iter().any(|c| c.2 < c.1) {
            return None;
        }
        b.guard = and_all(keep);
        if !changed {
            break;
        }
    }
    Some(b)
}

/// The extended first-order system of one pass: the active recurrences, the
/// bands of the state equations (columns: the axis's targets and the active
/// recurrences) and the bands of the recurrences' own definitions (rows: a
/// recurrence). `row_eq[k]` is the equation `rows[k]` came from (two
/// equations may share a state), and `transfer` the transfer variable names
/// of EVERY recurrence of the view, keyed `(row, source)` as
/// [`transfer_names`] gives them (so a name never depends on which
/// recurrences are active). Without an active recurrence `rows` is the
/// ordinary band list and the rest is empty.
#[derive(Clone, Debug, Default)]
pub struct ExtendedBands {
    pub recurrences: Vec<Recurrence>,
    pub rows: Vec<JacEntry>,
    pub rec_rows: Vec<JacEntry>,
    pub row_eq: Vec<usize>,
    pub transfer: HashMap<(String, String), String>,
}

impl ExtendedBands {
    pub fn is_recurrence(&self, v: &str) -> bool {
        self.recurrences.iter().any(|r| r.name == v)
    }

    pub fn recurrence(&self, v: &str) -> Option<&Recurrence> {
        self.recurrences.iter().find(|r| r.name == v)
    }
}

/// The materialized band list of an extended system (spec §4.5): every state
/// band whose column is a target, plus, for each state band reading a
/// recurrence `V`, its composition with `dV/dx` — the transfer band of `V`
/// composed with each band of `V`'s definition on a target (through any
/// recurrence it reads in turn). Per row equation (two equations of one
/// state are never merged) the entries are stably sorted by column name, a
/// column's direct bands before its composites.
pub(crate) fn materialize(ctx: &Ctx, ext: &ExtendedBands) -> R<Vec<JacEntry>> {
    Ok(materialize_eq(ctx, ext)?.0)
}

/// [`materialize`], with the row equation of each entry.
pub(crate) fn materialize_eq(ctx: &Ctx, ext: &ExtendedBands) -> R<(Vec<JacEntry>, Vec<usize>)> {
    materialize_eq_in(ctx, ext, false)
}

/// [`materialize_eq`]; with `structure` (the structure-only pass, spec
/// §2.1) each `dV/dx` has its pieces that differ only in their `where`
/// coalesced before it is composed with the rows (coalesce.rs), so the
/// composites are not multiplied by them.
pub(crate) fn materialize_eq_in(
    ctx: &Ctx,
    ext: &ExtendedBands,
    structure: bool,
) -> R<(Vec<JacEntry>, Vec<usize>)> {
    let mut composition = Materialization::default();
    let mut out: Vec<JacEntry> = Vec::new();
    let mut eqs: Vec<usize> = Vec::new();
    // (composite?, entry), sorted by (column, composite?)
    let mut group: Vec<(bool, JacEntry)> = Vec::new();
    let flush = |group: &mut Vec<(bool, JacEntry)>,
                 out: &mut Vec<JacEntry>,
                 eqs: &mut Vec<usize>,
                 q: usize| {
        group.sort_by(|(ca, a), (cb, b)| a.v.cmp(&b.v).then(ca.cmp(cb)));
        eqs.resize(eqs.len() + group.len(), q);
        out.extend(group.drain(..).map(|(_, en)| en));
    };
    for (k, en) in ext.rows.iter().enumerate() {
        if k > 0 && ext.row_eq[k - 1] != ext.row_eq[k] {
            flush(&mut group, &mut out, &mut eqs, ext.row_eq[k - 1]);
        }
        match ext.recurrence(&en.v) {
            None => group.push((false, en.clone())),
            Some(rec) => {
                let shape = ctx.shapes.get(&rec.name).cloned().unwrap_or_default();
                for d in total(rec, ext, ctx, &mut composition, structure)?.iter() {
                    if let Some(b) =
                        compose(&en.band, &d.band, &shape, &mut composition.coefficients)?
                    {
                        group.push((
                            true,
                            JacEntry {
                                u: en.u.clone(),
                                v: d.v.clone(),
                                band: b,
                            },
                        ));
                    }
                }
            }
        }
    }
    if let Some(&q) = ext.row_eq.last() {
        flush(&mut group, &mut out, &mut eqs, q);
    }
    Ok((out, eqs))
}

struct Materialization {
    totals: HashMap<String, Rc<[JacEntry]>>,
    coefficients: SimpMemo,
}

impl Default for Materialization {
    fn default() -> Self {
        Self {
            totals: HashMap::new(),
            coefficients: SimpMemo::exact(),
        }
    }
}

/// `dV/dx` of recurrence `rec` as bands with rows `V` and target columns:
/// the transfer band composed with each band of `V`'s definition on a
/// target, and with each band on another recurrence `W` composed with
/// `dW/dx` first. Memoized per recurrence.
fn total(
    rec: &Recurrence,
    ext: &ExtendedBands,
    ctx: &Ctx,
    composition: &mut Materialization,
    structure: bool,
) -> R<Rc<[JacEntry]>> {
    if let Some(t) = composition.totals.get(&rec.name) {
        return Ok(t.clone());
    }
    let shape = ctx.shapes.get(&rec.name).cloned().unwrap_or_default();
    let mut out = Vec::new();
    // each carried source: `rec` itself, or every member of its group
    // (esm-spec §4.3.1.2), whose direct bands reach `rec` through the
    // group's transfer block `∂rec / ∂(source of q)`
    for q in rec.members() {
        let key = (rec.name.clone(), q.clone());
        let tname = ext.transfer.get(&key).ok_or_else(|| {
            BandError(format!(
                "recurrence `{}`: no transfer from `{q}` (is every member of its group active?)",
                rec.name
            ))
        })?;
        let tb = transfer_band(rec, tname);
        total_through(
            rec,
            &q,
            &tb,
            &shape,
            ext,
            ctx,
            composition,
            structure,
            &mut out,
        )?;
    }
    if structure {
        out = crate::coalesce::coalesce_entries(out, ctx.refs.as_deref())?;
    }
    let out: Rc<[_]> = out.into();
    composition.totals.insert(rec.name.clone(), out.clone());
    Ok(out)
}

/// The direct bands of carried source `q` (`rec` or a member of its group)
/// on columns outside the group, through another recurrence's total first,
/// composed with the transfer band `tb` onto rows `rec`.
#[allow(clippy::too_many_arguments)]
fn total_through(
    rec: &Recurrence,
    q: &str,
    tb: &Band,
    shape: &[i64],
    ext: &ExtendedBands,
    ctx: &Ctx,
    composition: &mut Materialization,
    structure: bool,
    out: &mut Vec<JacEntry>,
) -> R<()> {
    for en in ext.rec_rows.iter().filter(|en| en.u == q) {
        if rec.carries(&en.v) {
            continue; // the line operator itself: inside T
        }
        let direct: Vec<JacEntry> = match ext.recurrence(&en.v) {
            None => vec![en.clone()],
            Some(w) => {
                let sw = ctx.shapes.get(&w.name).cloned().unwrap_or_default();
                let mut v = Vec::new();
                for d in total(w, ext, ctx, composition, structure)?.iter() {
                    if let Some(b) = compose(&en.band, &d.band, &sw, &mut composition.coefficients)?
                    {
                        v.push(JacEntry {
                            u: en.u.clone(),
                            v: d.v.clone(),
                            band: b,
                        });
                    }
                }
                v
            }
        };
        for d in direct {
            if let Some(b) = compose(tb, &d.band, shape, &mut composition.coefficients)? {
                out.push(JacEntry {
                    u: rec.name.clone(),
                    v: d.v,
                    band: b,
                });
            }
        }
    }
    Ok(())
}

/// The `auxiliary` definitions a band list reads (spec §4.5): for each
/// recurrence whose transfer variable some coefficient reads, `(name,
/// shape, definition)` — the shape is the recurrence's followed by its axis
/// once more. In recurrence order.
pub fn auxiliary(
    sv: &SysView,
    obs: &HashMap<String, Expr>,
    ctx: &Ctx,
    entries: &[JacEntry],
) -> R<Vec<(String, Vec<String>, Expr)>> {
    let recs = recurrences(sv, obs, ctx)?;
    if recs.is_empty() {
        return Ok(Vec::new());
    }
    let names = transfer_names(sv, &recs);
    let scalars = crate::jacobian::declared_scalars(sv, obs);
    let read: HashSet<String> = entries
        .iter()
        .flat_map(|en| free_vars(&en.band.coef))
        .collect();
    let mut out = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for rec in &recs {
        if rec.group.is_empty() {
            let mut shape = rec.shape.clone();
            shape.push(rec.shape[rec.dim].clone());
            let t = &names[&(rec.name.clone(), rec.name.clone())];
            if !read.contains(t) {
                continue;
            }
            out.push((
                t.clone(),
                shape,
                transfer_definition(rec, obs, &recs, ctx, t, &scalars)?,
            ));
            continue;
        }
        // a group (esm-spec §4.3.1.2), once: for each source member `q` some
        // coefficient reads a block of, every member's block of `q` (they
        // read one another)
        if !seen.insert(rec.group[0].as_str()) {
            continue;
        }
        let members: Vec<&Recurrence> = rec
            .group
            .iter()
            .map(|m| recs.iter().find(|r| r.name == *m).expect("a member"))
            .collect();
        let sources: Vec<&String> = rec
            .group
            .iter()
            .filter(|q| {
                members
                    .iter()
                    .any(|p| read.contains(&names[&(p.name.clone(), (*q).clone())]))
            })
            .collect();
        if sources.is_empty() {
            continue;
        }
        let mut bands: HashMap<String, Vec<(String, Band)>> = HashMap::new();
        for p in &members {
            bands.insert(p.name.clone(), member_bands(p, obs, &recs, ctx, &scalars)?);
        }
        let j = transfer_j(rec, bands.values().flatten().map(|(_, b)| b));
        for q in sources {
            let defs = group_transfer_definitions(&members, &bands, q, &names, &j)?;
            for (p, (t, def)) in members.iter().zip(defs) {
                let mut shape = p.shape.clone();
                shape.push(p.shape[p.dim].clone());
                out.push((t, shape, def));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrence_regions_share_the_composed_coefficient() {
        let mut outer = Band {
            rows: vec![(1, 2)],
            ridx: vec![RIdx::Name("i".into())],
            cidx: vec![var("i")],
            coef: index("a", vec![var("i")]),
            contracted: vec![],
            guard: None,
            join: None,
        };
        let inner = Band {
            rows: vec![(1, 4)],
            ridx: vec![RIdx::Name("j".into())],
            cidx: vec![var("j")],
            coef: index("b", vec![var("j")]),
            contracted: vec![],
            guard: None,
            join: None,
        };
        let mut coefficients = SimpMemo::exact();
        let first = compose(&outer, &inner, &[4], &mut coefficients)
            .unwrap()
            .unwrap();
        outer.rows = vec![(3, 4)];
        let second = compose(&outer, &inner, &[4], &mut coefficients)
            .unwrap()
            .unwrap();
        assert_eq!(first.rows, vec![(1, 2)]);
        assert_eq!(second.rows, vec![(3, 4)]);
        assert!(crate::hashcons::same_expr(&first.coef, &second.coef));
    }

    #[test]
    fn pinned_composites_release_discarded_branches() {
        let inner = Band {
            rows: vec![(1, 1)],
            ridx: vec![RIdx::Fixed(1)],
            cidx: vec![int(1)],
            coef: int(1),
            contracted: vec![],
            guard: None,
            join: None,
        };
        let mut coefficients = SimpMemo::exact();
        for offset in 1..=8 {
            let discarded = index("a", vec![int(offset)]);
            let Expr::Operator(node) = &discarded else {
                panic!("expected an index expression");
            };
            let discarded_ref = Arc::downgrade(node);
            let outer = Band {
                rows: vec![(1, 2)],
                ridx: vec![RIdx::Name("i".into())],
                cidx: vec![var("i")],
                coef: op(
                    "ifelse",
                    vec![op("==", vec![var("i"), int(1)]), int(1), discarded],
                ),
                contracted: vec![],
                guard: None,
                join: None,
            };
            let result = compose(&outer, &inner, &[2], &mut coefficients)
                .unwrap()
                .unwrap();
            assert_eq!(result.ridx, vec![RIdx::Fixed(1)]);
            assert_eq!(result.coef, int(1));
            drop(outer);
            assert!(discarded_ref.upgrade().is_none());
        }
    }

    #[test]
    fn capture_check_visits_each_shared_operator_once() {
        let mut shared = faq(vec![], vec![("i".into(), 1, 2)], var("i"));
        for _ in 0..24 {
            shared = op("+", vec![shared.clone(), shared]);
        }
        let mut names = HashSet::new();
        let mut seen = HashSet::new();
        binder_names(&shared, &mut names, &mut seen);
        assert_eq!(names, HashSet::from(["i".into()]));
        assert_eq!(seen.len(), 25);
    }

    #[test]
    fn pinning_a_recurrence_band_preserves_shared_subexpressions() {
        let read = index("a", vec![var("i")]);
        let band = Band {
            rows: vec![(2, 2)],
            ridx: vec![RIdx::Name("i".into())],
            cidx: vec![var("i")],
            coef: op("+", vec![read.clone(), read]),
            contracted: vec![],
            guard: None,
            join: None,
        };
        let pinned = normalize_band(&band);
        let Expr::Operator(sum) = &pinned.coef else {
            panic!("expected a sum of two reads");
        };
        assert_eq!(pinned.ridx, vec![RIdx::Fixed(2)]);
        assert_eq!(
            crate::helpers::skey(&sum.args[0]),
            crate::helpers::skey(&index("a", vec![int(2)]))
        );
        assert!(crate::hashcons::same_expr(&sum.args[0], &sum.args[1]));
    }
}

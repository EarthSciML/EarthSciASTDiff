//! §4 band-entry serialization, template CSE, structure classification,
//! factorization plans, and the block emission — golden-gated against the
//! reference byte-for-byte.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use earthsci_ast::{free_variables, Expr, ExpressionNode, ParameterUpdate, VariableType};
use serde_json::{json, Map, Value};

use crate::bands::{Band, Ctx};
use crate::branches::canon_lits;
use crate::clip::RIdx;
use crate::eval_cse::{hoist_observed_bands, Defs};
use crate::hashcons::{map_children_shared, StructIndex};
use crate::helpers::{map_expr_children, ser_expr};
use crate::jacobian::unsupported_derivative;
use crate::jacobian::{FirstOrder, JacEntry, StructureEntry, Wrt};
use crate::second_order::JacEntry2;
use crate::system::{data_rules, defined_name, is_derivative, lhs_state, rule_reads, SysView};

/// One entry of the `jacobians` block, as JSON (spec §4).
pub fn serialize_band(en: &JacEntry) -> Value {
    let b = &en.band;
    let mut d = ser_fields(
        &en.u,
        &en.v,
        &b.rows,
        &b.ridx,
        &b.cidx,
        &b.contracted,
        b.guard.as_ref(),
    );
    d.insert("coef".into(), ser_expr(&b.coef));
    ser_join(&mut d, b.join.as_ref());
    Value::Object(d)
}

/// A joined band's `join` and `join_ranges` fields (spec §3.5, §4).
pub(crate) fn ser_join(d: &mut Map<String, Value>, j: Option<&crate::bands::BandJoin>) {
    if let Some(j) = j {
        d.insert("join".into(), Value::Array(j.clauses.clone()));
        d.insert(
            "join_ranges".into(),
            Value::Object(j.ranges.iter().cloned().collect()),
        );
    }
}

/// A structure-only entry (spec §2.1) as JSON: the fields of
/// [`serialize_band`] without `coef`.
pub fn serialize_structure_band(en: &StructureEntry) -> Value {
    let b = &en.band;
    let mut d = ser_fields(
        &en.u,
        &en.v,
        &b.rows,
        &b.ridx,
        &b.cidx,
        &b.contracted,
        b.guard.as_ref(),
    );
    ser_join(&mut d, b.join.as_ref());
    Value::Object(d)
}

/// Every field of an entry but `coef`.
fn ser_fields(
    u: &str,
    v: &str,
    rows: &[(i64, i64)],
    ridx: &[RIdx],
    cidx: &[Expr],
    contracted: &[(String, i64, i64)],
    guard: Option<&Expr>,
) -> Map<String, Value> {
    let mut d = serde_json::Map::new();
    d.insert("row".into(), json!(u));
    d.insert("col".into(), json!(v));
    d.insert(
        "rows".into(),
        Value::Array(rows.iter().map(|(lo, hi)| json!([lo, hi])).collect()),
    );
    d.insert(
        "row_idx".into(),
        Value::Array(
            ridx.iter()
                .map(|r| match r {
                    RIdx::Name(n) => json!(n),
                    RIdx::Fixed(i) => json!(i),
                })
                .collect(),
        ),
    );
    d.insert(
        "col_idx".into(),
        Value::Array(cidx.iter().map(ser_expr).collect()),
    );
    if !contracted.is_empty() {
        d.insert(
            "contracted".into(),
            Value::Array(
                contracted
                    .iter()
                    .map(|(n, lo, hi)| json!([n, lo, hi]))
                    .collect(),
            ),
        );
    }
    if let Some(g) = guard {
        d.insert("where".into(), ser_expr(g));
    }
    d
}

// ── template CSE (cse.jl) ────────────────────────────────────────────────────

/// Every structurally distinct subtree of the inputs with an integer id
/// (1-based), in first-encounter post-order over the child slots of
/// esm-jacobian-spec §4.1 — `for_each_child`'s contract order, which is the
/// spec's — so a child's id is smaller than its parent's. Keying is
/// [`StructIndex`] with exact leaves (`1` is not `1.0`, as in the
/// reference); since every key is made in this walk, its ids are the CSE ids.
/// Nodes are also memoized by identity: a subtree the inputs share in memory
/// is walked once.
struct CseIndex {
    ix: StructIndex,
    reps: Vec<Expr>,
    kids: Vec<Vec<usize>>,
    nnodes: Vec<usize>,
}

/// A node being interned: its children (collected once) and their ids so far.
struct Frame<'a> {
    x: &'a Expr,
    a: &'a Arc<ExpressionNode>,
    cs: Vec<&'a Expr>,
    ids: Vec<(*const Expr, usize)>,
}

impl<'a> Frame<'a> {
    fn new(x: &'a Expr, a: &'a Arc<ExpressionNode>) -> Self {
        let mut cs: Vec<&'a Expr> = Vec::new();
        a.for_each_child(&mut |c: &'a Expr| cs.push(c));
        Frame {
            x,
            a,
            ids: Vec::with_capacity(cs.len()),
            cs,
        }
    }
}

impl CseIndex {
    fn new() -> Self {
        CseIndex {
            ix: StructIndex::exact(),
            reps: vec![],
            kids: vec![],
            nnodes: vec![],
        }
    }

    /// Record `e` as the representative of `id` when `id` is new.
    fn note(&mut self, id: usize, e: &Expr, kids: impl FnOnce() -> Vec<usize>) -> usize {
        if id > self.reps.len() {
            debug_assert_eq!(id, self.reps.len() + 1, "ids are handed out in walk order");
            let kids = kids();
            let nn = 1 + kids.iter().map(|&k| self.nnodes[k - 1]).sum::<usize>();
            self.reps.push(e.clone());
            self.kids.push(kids);
            self.nnodes.push(nn);
        }
        id
    }

    fn leaf_id(&mut self, e: &Expr) -> usize {
        let id = self.ix.leaf_id(e);
        self.note(id, e, Vec::new)
    }

    /// The id of `e`, interning every subtree not seen before. Iterative:
    /// a deep `ifelse` chain costs no stack.
    fn intern(&mut self, e: &Expr) -> usize {
        let Expr::Operator(root) = e else {
            return self.leaf_id(e);
        };
        if let Some(id) = self.ix.cached(root) {
            return id;
        }
        let mut stack: Vec<Frame> = vec![Frame::new(e, root)];
        loop {
            let top = stack.len() - 1;
            let f = &stack[top];
            if f.ids.len() < f.cs.len() {
                let c = f.cs[f.ids.len()];
                let id = match c {
                    Expr::Operator(ca) => match self.ix.cached(ca) {
                        Some(id) => id,
                        None => {
                            stack.push(Frame::new(c, ca));
                            continue;
                        }
                    },
                    _ => self.leaf_id(c),
                };
                stack[top].ids.push((c as *const Expr, id));
                continue;
            }
            let f = stack.pop().expect("a frame");
            let id = self.ix.shell_id(f.a, &f.ids);
            self.ix.remember(f.a, id);
            self.note(id, f.x, || f.ids.iter().map(|k| k.1).collect());
            match stack.last_mut() {
                Some(p) => p.ids.push((f.x as *const Expr, id)),
                None => return id,
            }
        }
    }
}

/// Extract repeated subtrees of `exprs` by the rule of esm-jacobian-spec
/// §4.1: every distinct subtree is visited once, largest first (ties in
/// first-encounter order); its count is its number of occurrences left once
/// every larger extracted subtree is a reference whose body is kept once;
/// one of at least `min_nodes` nodes that still counts at least 2 is
/// extracted and named `<prefix><k>` in visiting order. Byte-identical to the
/// reference.
pub fn cse_templates(
    exprs: &[Expr],
    min_nodes: usize,
    prefix: &str,
) -> (Vec<(String, Expr)>, Vec<Expr>) {
    extract_subtrees(exprs, min_nodes, prefix, None, false)
}

/// The subtrees with an occurrence under a loop of a coefficient's own that
/// binds an index they read, such as a term of an inner sum. An observed has
/// only the axes of the band, and no value for that index.
fn loop_bound_subtrees(t: &CseIndex) -> Vec<bool> {
    let n = t.reps.len();
    let own: Vec<Vec<String>> = t
        .reps
        .iter()
        .map(|r| match r {
            Expr::Operator(node) => crate::inline::binders(node),
            _ => Vec::new(),
        })
        .collect();
    let names: HashSet<&str> = own.iter().flatten().map(String::as_str).collect();
    let mut bound = vec![false; n];
    if names.is_empty() {
        return bound;
    }
    // the indices of `names` each subtree reads, less its own
    let mut reads: Vec<HashSet<&str>> = vec![HashSet::new(); n];
    for (id, r) in t.reps.iter().enumerate() {
        match r {
            Expr::Variable(v) => reads[id].extend(names.get(v.as_str())),
            Expr::Operator(node) => {
                let mut s: HashSet<&str> = t.kids[id]
                    .iter()
                    .flat_map(|&k| reads[k - 1].iter().copied())
                    .collect();
                for p in node
                    .ranges
                    .iter()
                    .flat_map(|ranges| ranges.values())
                    .flat_map(crate::bands::range_parents)
                {
                    s.extend(names.get(p.as_str()));
                }
                for b in &own[id] {
                    s.remove(b.as_str());
                }
                reads[id] = s;
            }
            _ => {}
        }
    }
    // the indices bound around some occurrence of each
    let mut around: Vec<HashSet<&str>> = vec![HashSet::new(); n];
    for id in (0..n).rev() {
        let mut inner = std::mem::take(&mut around[id]);
        bound[id] = !reads[id].is_disjoint(&inner);
        inner.extend(own[id].iter().map(String::as_str));
        if !inner.is_empty() {
            for &k in &t.kids[id] {
                around[k - 1].extend(&inner);
            }
        }
    }
    bound
}

// Product observed buffers are eager. A subtree read through a lazy
// operand can be lifted only if the same coefficient also reads it eagerly.
fn conditional_subtrees(
    t: &CseIndex,
    roots: &[usize],
    min_nodes: usize,
    conditions: &HashSet<usize>,
) -> Vec<bool> {
    let n = t.reps.len();
    let eager_slots: Vec<_> = t
        .reps
        .iter()
        .zip(&t.kids)
        .map(|(r, kids)| {
            let has_lazy_operands = matches!(
                r, Expr::Operator(node) if matches!(node.op.as_str(), "ifelse" | "and" | "or")
            );
            if has_lazy_operands {
                kids.len().min(1)
            } else {
                kids.len()
            }
        })
        .collect();
    // Share reachability over all roots first. Only candidates reached both
    // eagerly and lazily need a coefficient-specific check.
    let (mut eager, mut lazy) = (vec![false; n], vec![false; n]);
    for &root in roots {
        eager[root - 1] = true;
    }
    for id in (0..n).rev() {
        let (is_eager, is_lazy) = (eager[id], lazy[id]);
        let (eager_kids, lazy_kids) = t.kids[id].split_at(eager_slots[id]);
        for &k in eager_kids {
            eager[k - 1] |= is_eager;
            lazy[k - 1] |= is_lazy;
        }
        for &k in lazy_kids {
            lazy[k - 1] |= is_eager || is_lazy;
        }
    }
    let (mut inline, mut mixed) = (vec![false; n], vec![false; n]);
    for (id, r) in t.reps.iter().enumerate() {
        if lazy[id]
            && t.nnodes[id] + 3 * usize::from(conditions.contains(&id)) >= min_nodes
            && matches!(r, Expr::Operator(node) if node.op != "apply_expression_template")
        {
            inline[id] = !eager[id];
            mixed[id] = eager[id];
        }
    }
    if !mixed.iter().any(|&m| m) {
        return inline;
    }

    // Cache which shared subgraphs can reach a mixed candidate. The eager
    // walk needs only those candidates and the guards that can defer them.
    let mut contains_mixed = vec![false; n];
    let mut eager_work = vec![false; n];
    let mut scan_root = vec![0; n];
    for id in 0..n {
        let (eager_kids, lazy_kids) = t.kids[id].split_at(eager_slots[id]);
        contains_mixed[id] = mixed[id] || t.kids[id].iter().any(|&k| contains_mixed[k - 1]);
        scan_root[id] = if lazy_kids.iter().any(|&k| contains_mixed[k - 1]) {
            id + 1
        } else if let Some(&child) = eager_kids.iter().find(|&&k| scan_root[k - 1] != 0) {
            // A sibling with eager work may make a lazy candidate safe.
            if eager_kids.iter().any(|&k| k != child && eager_work[k - 1]) {
                id + 1
            } else {
                scan_root[child - 1]
            }
        } else {
            0
        };
        eager_work[id] =
            mixed[id] || scan_root[id] != 0 || eager_kids.iter().any(|&k| eager_work[k - 1]);
    }
    let mut visited = vec![0; n];
    let mut seen_roots = HashSet::new();
    let mut stack = Vec::new();
    let mut branches = Vec::new();
    for root in roots.iter().map(|&r| scan_root[r - 1]) {
        if root == 0 || !seen_roots.insert(root) {
            continue;
        }
        stack.push(root);
        while let Some(k) = stack.pop() {
            let id = k - 1;
            if visited[id] == root || !eager_work[id] {
                continue;
            }
            visited[id] = root;
            let (eager_kids, lazy_kids) = t.kids[id].split_at(eager_slots[id]);
            stack.extend_from_slice(eager_kids);
            branches.extend_from_slice(lazy_kids);
        }
        while let Some(k) = branches.pop() {
            let id = k - 1;
            if visited[id] == root || !contains_mixed[id] {
                continue;
            }
            visited[id] = root;
            inline[id] |= mixed[id];
            branches.extend_from_slice(&t.kids[id]);
        }
    }
    inline
}

/// [`cse_templates`] for subtrees that become variables rather than fragments
/// put back where they were: one that reads an index bound by a loop around it
/// inside its input stays where it is.
pub(crate) fn cse_observed(
    exprs: &[Expr],
    min_nodes: usize,
    prefix: &str,
    support_conditions: Option<&[Expr]>,
) -> (Vec<(String, Expr)>, Vec<Expr>) {
    extract_subtrees(exprs, min_nodes, prefix, support_conditions, true)
}

fn extract_subtrees(
    exprs: &[Expr],
    min_nodes: usize,
    prefix: &str,
    support_conditions: Option<&[Expr]>,
    observed: bool,
) -> (Vec<(String, Expr)>, Vec<Expr>) {
    let mut t = CseIndex::new();
    let roots: Vec<usize> = exprs.iter().map(|e| t.intern(e)).collect();
    let n = t.reps.len();
    // ids (0-based here) largest first; the sort is stable, so ties keep id
    // order. Equal sizes cannot contain one another: the tie order only
    // decides names.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| t.nnodes[b].cmp(&t.nnodes[a]));
    let mut uses = vec![0usize; n];
    // Count support reads that survive extraction of an enclosing guard.
    // For repeated support tests, include the three other nodes of the ifelse.
    let mut conditions = HashSet::new();
    for e in support_conditions.unwrap_or_default() {
        let id = t.intern(e) - 1;
        if uses[id] != 0 {
            conditions.insert(id);
        }
        uses[id] += 1;
    }
    // Even an empty support list selects product observed hoisting.
    let mut inline = support_conditions.map_or_else(
        || vec![false; n],
        |_| conditional_subtrees(&t, &roots, min_nodes, &conditions),
    );
    if observed {
        for (i, bound) in inline.iter_mut().zip(loop_bound_subtrees(&t)) {
            *i |= bound;
        }
    }
    for &r in &roots {
        uses[r - 1] += 1;
    }
    let mut name: Vec<Option<String>> = vec![None; n];
    let mut names: Vec<usize> = Vec::new();
    for &id in &order {
        // Nothing from here on is large enough to extract, and a count only
        // decides extraction, so the rest need no counts.
        if t.nnodes[id] + 3 * usize::from(!conditions.is_empty()) < min_nodes {
            break;
        }
        let candidate = !inline[id]
            && uses[id] >= 2
            && t.nnodes[id] + 3 * usize::from(conditions.contains(&id)) >= min_nodes
            && matches!(&t.reps[id], Expr::Operator(a) if a.op != "apply_expression_template");
        if candidate {
            names.push(id);
            name[id] = Some(format!("{prefix}{}", names.len()));
        }
        let w = if candidate { 1 } else { uses[id] };
        for &k in &t.kids[id] {
            uses[k - 1] += w;
        }
    }
    if names.is_empty() {
        return (vec![], exprs.to_vec());
    }
    // Rewrite bottom-up in id order (children first).
    let mut body: Vec<Expr> = Vec::with_capacity(n);
    let mut out: Vec<Expr> = Vec::with_capacity(n);
    for id in 0..n {
        let r = &t.reps[id];
        // `map_children_shared` calls back in `for_each_child` order (the
        // order of `kids`) and keeps the node itself when no child changed,
        // so a subtree with nothing extracted below it is not copied.
        let b = if t.kids[id].is_empty() {
            r.clone()
        } else {
            let ks = &t.kids[id];
            let mut j = 0usize;
            map_children_shared(r, &mut |_c: &Expr| {
                j += 1;
                out[ks[j - 1] - 1].clone()
            })
        };
        out.push(match &name[id] {
            Some(nm) => Expr::operator(ExpressionNode {
                op: "apply_expression_template".into(),
                name: Some(nm.clone()),
                ..Default::default()
            }),
            None => b.clone(),
        });
        body.push(b);
    }
    let templates = names
        .iter()
        .map(|&id| (name[id].clone().unwrap(), body[id].clone()))
        .collect();
    (
        templates,
        roots.iter().map(|&r| out[r - 1].clone()).collect(),
    )
}

// ── structure classification (structure.jl) ─────────────────────────────────

fn is_lit(e: &Expr) -> bool {
    matches!(e, Expr::Integer(_) | Expr::Number(_))
}

pub(crate) fn offset_class(c: &Expr, r: &RIdx) -> &'static str {
    match r {
        RIdx::Name(rn) => {
            if matches!(c, Expr::Variable(v) if v == rn) {
                return "diag";
            }
            if let Expr::Operator(n) = c {
                if (n.op == "+" || n.op == "-") && n.args.len() == 2 {
                    let (a, b) = (&n.args[0], &n.args[1]);
                    if matches!(a, Expr::Variable(v) if v == rn) && is_lit(b) {
                        return "affine";
                    }
                    if n.op == "+" && matches!(b, Expr::Variable(v) if v == rn) && is_lit(a) {
                        return "affine";
                    }
                }
            }
            if is_lit(c) {
                return "fixed";
            }
            "other"
        }
        RIdx::Fixed(ri) => match c {
            Expr::Integer(i) => {
                if i == ri {
                    "diag"
                } else {
                    "fixed"
                }
            }
            Expr::Number(x) => {
                if (x.round() as i64) == *ri {
                    "diag"
                } else {
                    "fixed"
                }
            }
            _ => "other",
        },
    }
}

/// Classify the band list as `"block_diagonal"`, `"banded"` or `"general"`
/// (or `"empty"` / `"other"`), read off the column-index expressions without
/// evaluating anything. Use it to choose a matrix type. The classes are
/// positional (their consumers pair row and column cells by storage
/// position): a band whose column and row have different ranks, whose
/// column is over an index set its row is not, or whose column is over the
/// row's index sets in another order (`ctx.axes`; by position when either
/// variable's names are not known) is `"general"`.
pub fn detect_structure(entries: &[JacEntry], ctx: &crate::bands::Ctx) -> &'static str {
    if entries.is_empty() {
        return "empty";
    }
    let mut seen_affine = false;
    for en in entries {
        let rowarr = ctx.shapes.contains_key(&en.u);
        let colarr = ctx.shapes.contains_key(&en.v);
        if rowarr != colarr {
            return "general";
        }
        let b = &en.band;
        if b.cidx.is_empty() {
            continue;
        }
        // a column of another rank than its row is not the row in every
        // dimension, whatever the shared dimensions say
        if b.cidx.len() != b.ridx.len() {
            return "general";
        }
        // the classes are positional (their consumers pair row and column
        // cells by storage position): a column over other index sets than
        // its row, or over them in another order, is not the row
        if !positional(ctx, &en.u, &en.v) {
            return "general";
        }
        for (c, r) in b.cidx.iter().zip(&b.ridx) {
            match offset_class(c, r) {
                "other" | "fixed" => return "general",
                "affine" => seen_affine = true,
                _ => {}
            }
        }
    }
    if seen_affine {
        "banded"
    } else {
        "block_diagonal"
    }
}

/// Whether column variable `v` lies over row variable `u`'s index sets in
/// the same order, so that pairing their dimensions by position (what
/// `"block_diagonal"` and `"banded"`, and the lane-block scatter plan and
/// the block-diagonal LU plan that read them, do) is pairing them by
/// index-set name; `true` when either variable's index-set names are not
/// known (`ctx.axes`).
pub(crate) fn positional(ctx: &Ctx, u: &str, v: &str) -> bool {
    match (ctx.axes.get(u), ctx.axes.get(v)) {
        (Some(axu), Some(axv)) => axu == axv,
        _ => true,
    }
}

/// [`detect_structure`] given an optional column axis (an index-set name,
/// e.g. from an integrator's locality pass: a name carries no vertical
/// meaning by itself): `"column_block"` in place of `"banded"` or
/// `"general"` when every coupling stays within one line along that axis
/// ([`column_lines`]). The empty and block-diagonal classes are kept.
pub fn detect_structure_along(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    column_axis: Option<&str>,
) -> Result<&'static str, crate::bands::BandError> {
    let st = detect_structure(entries, ctx);
    refine_structure(st, entries, sv, ctx, column_axis)
}

/// [`detect_structure_along`] given optional cell axes too (index-set names,
/// from the caller): `"cell_block"` in place of `"banded"` or `"general"`,
/// and before `"column_block"`, when every coupling stays inside one cell
/// of those axes ([`cell_blocks`]).
pub fn detect_structure_with(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    column_axis: Option<&str>,
    cell_axes: Option<&[String]>,
) -> Result<&'static str, crate::bands::BandError> {
    let st = detect_structure(entries, ctx);
    if st == "empty" || st == "block_diagonal" {
        return Ok(st);
    }
    if let Some(axes) = cell_axes {
        if cell_blocks(entries, sv, ctx, axes)?.is_some() {
            return Ok("cell_block");
        }
    }
    refine_structure(st, entries, sv, ctx, column_axis)
}

/// The per-cell block structure of a state Jacobian whose couplings all stay
/// inside one cell of the index sets `cell_axes` (structure.jl
/// `cell_blocks`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellBlocks {
    /// The cell axes, as given.
    pub cell_axes: Vec<String>,
    /// Every row and column variable, sorted.
    pub block_vars: Vec<String>,
    /// The block's rows (and columns) in natural order: each variable in
    /// name order, its elements along its other axes column-major
    /// (1-based indices).
    pub elements: Vec<(String, Vec<i64>)>,
    /// The union over cells of the block's pattern, natural order,
    /// diagonal included.
    pub pattern: Vec<Vec<bool>>,
}

struct CellVar {
    pos: Vec<usize>,
    other: Vec<usize>,
    ext: Vec<i64>,
    full: Vec<i64>,
    off: usize,
}

impl CellVar {
    fn local(&self, idx: &[i64]) -> usize {
        let (mut k, mut stride) = (0i64, 1i64);
        for (&d, &x) in self.other.iter().zip(&self.ext) {
            k += (idx[d] - 1) * stride;
            stride *= x;
        }
        self.off + k as usize
    }
}

/// The per-cell blocks of a state Jacobian over `cell_axes`, or `None` when
/// a coupling leaves its cell: every row and column variable is an array
/// whose shape holds each cell axis exactly once, and at every band point
/// the column's index on each cell axis (paired by index-set name) equals
/// the row's. A point whose column falls outside its variable's extent is a
/// ghost read and does not count.
pub fn cell_blocks(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    cell_axes: &[String],
) -> Result<Option<CellBlocks>, crate::bands::BandError> {
    let axes: Vec<String> = cell_axes.to_vec();
    let unique: HashSet<&String> = axes.iter().collect();
    if entries.is_empty() || axes.is_empty() || unique.len() != axes.len() {
        return Ok(None);
    }
    let mut vars: Vec<String> = entries
        .iter()
        .flat_map(|en| [en.u.clone(), en.v.clone()])
        .collect();
    vars.sort();
    vars.dedup();
    let size = |x: &str| -> Result<i64, crate::bands::BandError> {
        ctx.index_sets
            .get(x)
            .copied()
            .ok_or_else(|| crate::bands::BandError(format!("unknown index set `{x}`")))
    };
    let mut info: HashMap<String, CellVar> = HashMap::new();
    let mut elements: Vec<(String, Vec<i64>)> = Vec::new();
    for v in &vars {
        let Some(sh) = sv
            .variables
            .get(v)
            .and_then(|x| x.shape.as_ref())
            .filter(|s| !s.is_empty())
        else {
            return Ok(None);
        };
        let mut pos = Vec::new();
        for a in &axes {
            let k: Vec<usize> = sh
                .iter()
                .enumerate()
                .filter(|(_, x)| *x == a)
                .map(|(d, _)| d)
                .collect();
            if k.len() != 1 {
                return Ok(None);
            }
            pos.push(k[0]);
        }
        let other: Vec<usize> = (0..sh.len()).filter(|d| !pos.contains(d)).collect();
        let ext: Vec<i64> = other
            .iter()
            .map(|&d| size(&sh[d]))
            .collect::<Result<_, _>>()?;
        let full: Vec<i64> = sh.iter().map(|x| size(x)).collect::<Result<_, _>>()?;
        let off = elements.len();
        let n: i64 = ext.iter().product();
        for k in 0..n {
            let (mut rem, mut idx) = (k, Vec::new());
            for &x in &ext {
                idx.push(rem % x + 1);
                rem /= x;
            }
            elements.push((v.clone(), idx));
        }
        info.insert(
            v.clone(),
            CellVar {
                pos,
                other,
                ext,
                full,
                off,
            },
        );
    }
    let ns = elements.len();
    let mut p = vec![vec![false; ns]; ns];
    for (i, row) in p.iter_mut().enumerate() {
        row[i] = true; // W = I − γJ has the diagonal
    }
    for en in entries {
        let (iu, iv) = (&info[&en.u], &info[&en.v]);
        let ok = crate::points::all_points(&en.band, &mut |cell, _, _, cidx| {
            if cidx.len() != iv.full.len() {
                return Ok(false);
            }
            for d in 0..cidx.len() {
                if cidx[d] < 1 || cidx[d] > iv.full[d] {
                    return Ok(true); // ghost read
                }
            }
            for k in 0..axes.len() {
                if cidx[iv.pos[k]] != cell[iu.pos[k]] {
                    return Ok(false);
                }
            }
            p[iu.local(cell)][iv.local(cidx)] = true;
            Ok(true)
        })?;
        if !ok {
            return Ok(None);
        }
    }
    Ok(Some(CellBlocks {
        cell_axes: axes,
        block_vars: vars,
        elements,
        pattern: p,
    }))
}

/// The per-cell block LU of a `"cell_block"` Jacobian (factorization.jl's
/// `CellBlockPlan`): the block's elements in Markowitz order, the 1-based
/// ordering of the natural block order, and the permuted pattern and its
/// fill-in LU pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellBlockLu {
    pub cell_axes: Vec<String>,
    pub block_vars: Vec<String>,
    pub elements: Vec<(String, Vec<i64>)>,
    pub ordering: Vec<usize>,
    pub pattern: Vec<Vec<bool>>,
    pub lu: Vec<Vec<bool>>,
}

/// The block LU of [`cell_blocks`]' blocks.
pub fn cell_block_lu(cb: &CellBlocks) -> CellBlockLu {
    let ordering = markowitz_ordering(&cb.pattern);
    let idx: Vec<usize> = ordering.iter().map(|o| o - 1).collect();
    let pp: Vec<Vec<bool>> = idx
        .iter()
        .map(|&i| idx.iter().map(|&j| cb.pattern[i][j]).collect())
        .collect();
    CellBlockLu {
        cell_axes: cb.cell_axes.clone(),
        block_vars: cb.block_vars.clone(),
        elements: idx.iter().map(|&i| cb.elements[i].clone()).collect(),
        ordering,
        lu: lu_fill(&pp),
        pattern: pp,
    }
}

fn refine_structure(
    st: &'static str,
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    column_axis: Option<&str>,
) -> Result<&'static str, crate::bands::BandError> {
    let Some(axis) = column_axis else {
        return Ok(st);
    };
    if st == "empty" || st == "block_diagonal" {
        return Ok(st);
    }
    Ok(if column_lines(entries, sv, ctx, axis)?.is_some() {
        "column_block"
    } else {
        st
    })
}

/// The per-line structure of a state Jacobian whose couplings all stay
/// within one line along an index set (structure.jl `column_lines`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnLines {
    /// The column axis (an index-set name).
    pub axis: String,
    /// Its 1-based dimension in the common state shape.
    pub dim: usize,
    /// The axis extent.
    pub line_length: i64,
    /// Every row and column variable, sorted.
    pub block_vars: Vec<String>,
    /// The largest distance below the diagonal any point reaches.
    pub kl: i64,
    /// The largest distance above the diagonal any point reaches.
    pub ku: i64,
    /// `"dense"`, `"lower"`, `"upper"`, `"banded"` or `"diag_plus_rank1"`.
    pub pattern: &'static str,
    /// The rank-one terms of a `"diag_plus_rank1"` line block (empty for
    /// every other pattern).
    pub rank1: Vec<Rank1>,
}

/// One rank-one term of a `"diag_plus_rank1"` line block (spec §6): entry
/// `entry` (1-based, in block order) contributes `u(row) · v(κ)` at every
/// point, `u` over the entry's row index names and `v` over its one
/// contracted name `κ` — the column's position on the line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rank1 {
    pub entry: usize,
    pub u: Value,
    pub v: Value,
}

/// The factors of a product: numerator and denominator factors, `*` and
/// `/` flattened and a unary minus taken out as `-1`.
fn factors(e: &Expr, num: &mut Vec<Expr>, den: &mut Vec<Expr>) {
    if let Expr::Operator(n) = e {
        match (&n.op[..], n.args.len()) {
            ("*", _) => {
                for a in &n.args {
                    factors(a, num, den);
                }
                return;
            }
            ("/", 2) => {
                factors(&n.args[0], num, den);
                factors(&n.args[1], den, num);
                return;
            }
            ("-", 1) => {
                num.push(Expr::Integer(-1));
                factors(&n.args[0], num, den);
                return;
            }
            _ => {}
        }
    }
    num.push(e.clone());
}

/// `coef = u · v` with `u` free of the contracted name `kap` and `v` free of
/// every row name, or `None` when a factor reads both.
fn split_rank1(coef: &Expr, kap: &str, rows: &HashSet<String>) -> Option<(Expr, Expr)> {
    let (mut num, mut den) = (Vec::new(), Vec::new());
    factors(coef, &mut num, &mut den);
    let (mut un, mut ud, mut vn, mut vd) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (fs, is_num) in [(num, true), (den, false)] {
        for f in fs {
            let fv = crate::helpers::free_vars(&f);
            let (k, r) = (fv.contains(kap), fv.iter().any(|x| rows.contains(x)));
            match (k, r, is_num) {
                (true, true, _) => return None,
                (true, false, true) => vn.push(f),
                (true, false, false) => vd.push(f),
                (false, _, true) => un.push(f),
                (false, _, false) => ud.push(f),
            }
        }
    }
    let build = |n: Vec<Expr>, d: Vec<Expr>| -> Expr {
        let n = crate::helpers::mul(n);
        if d.is_empty() {
            n
        } else {
            crate::helpers::op("/", vec![n, crate::helpers::mul(d)])
        }
    };
    Some((build(un, ud), build(vn, vd)))
}

/// A band whose every point reads one other cell of its row's line — the
/// line position being its one contracted name, under no `where` — with a
/// coefficient that splits as `u(row) · v(κ)`: a rank-one term of the line
/// block.
fn rank1_term(b: &Band, dim: usize) -> Option<(Expr, Expr)> {
    if b.guard.is_some() || b.contracted.len() != 1 {
        return None;
    }
    let kap = &b.contracted[0].0;
    if !matches!(b.cidx.get(dim), Some(Expr::Variable(x)) if x == kap) {
        return None;
    }
    let rows: HashSet<String> = b
        .ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(n) => Some(n.clone()),
            RIdx::Fixed(_) => None,
        })
        .collect();
    split_rank1(&b.coef, kap, &rows)
}

/// The per-line structure of a state Jacobian along index set `axis`, or
/// `None` when a coupling leaves its line: every band couples two array
/// states of one common shape that holds `axis` once, and at every band
/// point the column equals the row in every other dimension. A point
/// reading past the axis is a ghost read and does not count. `kl` / `ku`
/// and their `pattern` name are read off the exact band points (guards
/// applied), never probed.
pub fn column_lines(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    axis: &str,
) -> Result<Option<ColumnLines>, crate::bands::BandError> {
    if entries.is_empty() {
        return Ok(None);
    }
    let mut shape: Option<&Vec<String>> = None;
    for en in entries {
        for n in [&en.u, &en.v] {
            let Some(sh) = sv
                .variables
                .get(n)
                .and_then(|v| v.shape.as_ref())
                .filter(|s| !s.is_empty())
            else {
                return Ok(None);
            };
            match shape {
                None => shape = Some(sh),
                Some(s0) if s0 != sh => return Ok(None),
                _ => {}
            }
        }
    }
    let shape = shape.expect("entries are not empty");
    let dims: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter(|(_, x)| *x == axis)
        .map(|(k, _)| k)
        .collect();
    if dims.len() != 1 {
        return Ok(None);
    }
    let dim = dims[0];
    let nn = *ctx
        .index_sets
        .get(axis)
        .ok_or_else(|| crate::bands::BandError(format!("unknown index set `{axis}`")))?;
    let (mut kl, mut ku) = (0i64, 0i64);
    // per entry: whether every point sits at distance 0 on the axis
    let mut diag = vec![true; entries.len()];
    for (k, en) in entries.iter().enumerate() {
        let ok = crate::points::all_points(&en.band, &mut |cell, _, _, cidx| {
            for d in 0..cidx.len() {
                if d != dim && cidx[d] != cell[d] {
                    return Ok(false);
                }
            }
            if cidx[dim] < 1 || cidx[dim] > nn {
                return Ok(true); // ghost read
            }
            let off = cidx[dim] - cell[dim];
            kl = kl.max(-off);
            ku = ku.max(off);
            diag[k] = diag[k] && off == 0;
            Ok(true)
        })?;
        if !ok {
            return Ok(None);
        }
    }
    // every entry at distance 0 or a rank-one term, and at least one of
    // those: D + Σ u vᵀ per line, for a Sherman–Morrison solve
    let mut rank1 = Vec::new();
    let mut lowrank = (kl, ku) != (0, 0);
    for (k, en) in entries.iter().enumerate() {
        if diag[k] {
            continue;
        }
        match rank1_term(&en.band, dim) {
            Some((u, v)) => rank1.push(Rank1 {
                entry: k + 1,
                u: ser_expr(&canon_lits(&u)),
                v: ser_expr(&canon_lits(&v)),
            }),
            None => lowrank = false,
        }
    }
    if !lowrank {
        rank1.clear();
    }
    let pattern = if !rank1.is_empty() {
        "diag_plus_rank1"
    } else if kl == nn - 1 && ku == nn - 1 {
        "dense"
    } else if ku == 0 && kl == nn - 1 {
        "lower"
    } else if kl == 0 && ku == nn - 1 {
        "upper"
    } else {
        "banded"
    };
    let mut vars: Vec<String> = entries
        .iter()
        .flat_map(|en| [en.u.clone(), en.v.clone()])
        .collect();
    vars.sort();
    vars.dedup();
    Ok(Some(ColumnLines {
        axis: axis.to_string(),
        dim: dim + 1,
        line_length: nn,
        block_vars: vars,
        kl,
        ku,
        pattern,
        rank1,
    }))
}

/// The §6 line-by-line factorization plan of a `"column_block"` Jacobian
/// (factorization.jl `ColumnBlockPlan`, serialized).
pub fn column_block_plan(cl: &ColumnLines) -> Value {
    serialize_plan(&FactorizationPlan::ColumnBlock(cl.clone()))
}

// ── factorization plan (factorization.jl) ───────────────────────────────────

/// Symbolic (no-pivoting) LU: the pattern plus every fill-in entry.
pub fn lu_fill(pattern: &[Vec<bool>]) -> Vec<Vec<bool>> {
    let mut p: Vec<Vec<bool>> = pattern.to_vec();
    let n = p.len();
    for k in 0..n {
        for i in (k + 1)..n {
            if p[i][k] {
                for j in (k + 1)..n {
                    p[i][j] = p[i][j] || p[k][j];
                }
            }
        }
    }
    p
}

/// A Markowitz pivot ordering of a block pattern (1-based), minimizing fill-in
/// greedily.
pub fn markowitz_ordering(pattern: &[Vec<bool>]) -> Vec<usize> {
    let mut p: Vec<Vec<bool>> = pattern.to_vec();
    let n = p.len();
    let mut remaining: Vec<usize> = (0..n).collect();
    let mut order = Vec::new();
    while !remaining.is_empty() {
        let mut best = remaining[0];
        let mut bestcost = i64::MAX;
        for &i in &remaining {
            let r = remaining.iter().filter(|&&j| p[i][j]).count() as i64 - 1;
            let c = remaining.iter().filter(|&&j| p[j][i]).count() as i64 - 1;
            let cost = r * c;
            if cost < bestcost {
                best = i;
                bestcost = cost;
            }
        }
        order.push(best);
        let rest: Vec<usize> = remaining.into_iter().filter(|&i| i != best).collect();
        for &i in &rest {
            if p[i][best] {
                for &j in &rest {
                    p[i][j] = p[i][j] || p[best][j];
                }
            }
        }
        remaining = rest;
    }
    order.iter().map(|&i| i + 1).collect() // 1-based, like the reference
}

fn nzpairs(m: &[Vec<bool>]) -> Value {
    let mut pairs = Vec::new();
    for i in 0..m.len() {
        for j in 0..m[i].len() {
            if m[i][j] {
                pairs.push((i + 1, j + 1));
            }
        }
    }
    pairs.sort();
    Value::Array(pairs.into_iter().map(|(i, j)| json!([i, j])).collect())
}

/// The per-cell block LU of a block-diagonal band list (factorization.jl's
/// `BlockDiagonalPlan`): block variables in Markowitz order, the 1-based
/// ordering, and the permuted pattern and its fill-in LU pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockLu {
    pub block_vars: Vec<String>,
    pub ordering: Vec<usize>,
    pub pattern: Vec<Vec<bool>>,
    pub lu: Vec<Vec<bool>>,
}

/// Symbolic factorization info for a block-diagonal band list: the per-cell
/// block LU with Markowitz ordering and fill-in ([`BlockLu`]).
pub fn block_diagonal_lu(entries: &[JacEntry]) -> BlockLu {
    let mut vars: Vec<String> = entries
        .iter()
        .flat_map(|en| [en.u.clone(), en.v.clone()])
        .collect();
    vars.sort();
    vars.dedup();
    let slot: BTreeMap<&String, usize> = vars.iter().enumerate().map(|(i, v)| (v, i)).collect();
    let ns = vars.len();
    let mut p = vec![vec![false; ns]; ns];
    for i in 0..ns {
        p[i][i] = true; // W = I − γJ has the diagonal
    }
    for en in entries {
        p[slot[&en.u]][slot[&en.v]] = true;
    }
    let ordering = markowitz_ordering(&p);
    let idx: Vec<usize> = ordering.iter().map(|o| o - 1).collect();
    let pp: Vec<Vec<bool>> = idx
        .iter()
        .map(|&i| idx.iter().map(|&j| p[i][j]).collect())
        .collect();
    BlockLu {
        block_vars: idx.iter().map(|&i| vars[i].clone()).collect(),
        ordering,
        lu: lu_fill(&pp),
        pattern: pp,
    }
}

/// The serialized per-cell block LU of a block-diagonal band list: the
/// `factorization` field of a state block ([`serialize_plan`] of
/// [`block_diagonal_lu`]).
pub fn block_diagonal_plan(entries: &[JacEntry]) -> Value {
    serialize_plan(&FactorizationPlan::BlockDiagonal(block_diagonal_lu(
        entries,
    )))
}

/// The structure classes [`detect_structure`] reports (spec §4).
pub const STRUCTURE_CLASSES: [&str; 6] = [
    "empty",
    "block_diagonal",
    "banded",
    "general",
    "column_block",
    "cell_block",
];

/// Symbolic factorization info for one structure class (factorization.jl's
/// `FactorizationPlan` subtypes). Non-exhaustive: a plan for another class
/// is a new variant.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FactorizationPlan {
    /// The per-cell block LU of a `"block_diagonal"` Jacobian.
    BlockDiagonal(BlockLu),
    /// The line-by-line plan of a `"column_block"` Jacobian.
    ColumnBlock(ColumnLines),
    /// The per-cell block LU of a `"cell_block"` Jacobian.
    CellBlock(CellBlockLu),
}

/// Symbolic factorization info for the band list's structure class: the
/// reference's `plan_factorization(entries, sv; structure)`.
///
/// `structure` defaults (`None`) to [`detect_structure`] of `entries` over
/// `ctx` (the view's context, [`crate::ctx_of`]). A `"block_diagonal"`
/// class gives its per-cell block LU ([`FactorizationPlan::BlockDiagonal`]);
/// `"column_block"` needs its column axis ([`plan_factorization_along`]);
/// every other class gives `None`, since no plan is implemented for it yet
/// (the Jacobian is still fully usable: a plan is an optimization, never a
/// requirement).
///
/// Errors: `structure` is not one of [`STRUCTURE_CLASSES`], or `entries`
/// has a parameter column (a parameters or forcing band list is a
/// rectangular matrix, which no plan factorizes).
pub fn plan_factorization(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    structure: Option<&str>,
) -> Result<Option<FactorizationPlan>, crate::bands::BandError> {
    plan_factorization_along(entries, sv, ctx, structure, None)
}

/// [`plan_factorization`] given an optional column axis (the one
/// [`detect_structure_along`] was given): `structure` then defaults to that
/// refined class, and a `"column_block"` class gives its line-by-line plan
/// ([`FactorizationPlan::ColumnBlock`]).
///
/// Errors, besides [`plan_factorization`]'s: a `"column_block"` class with
/// no `column_axis`, or one the band list is not column-block along.
pub fn plan_factorization_along(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    structure: Option<&str>,
    column_axis: Option<&str>,
) -> Result<Option<FactorizationPlan>, crate::bands::BandError> {
    plan_factorization_with(entries, sv, ctx, structure, column_axis, None)
}

/// [`plan_factorization_along`] given optional cell axes too (the ones
/// [`detect_structure_with`] was given): a `"cell_block"` class gives its
/// per-cell block LU ([`FactorizationPlan::CellBlock`]).
///
/// Errors, besides [`plan_factorization_along`]'s: a `"cell_block"` class
/// with no cell axes, or one the band list is not cell-block over.
pub fn plan_factorization_with(
    entries: &[JacEntry],
    sv: &SysView,
    ctx: &Ctx,
    structure: Option<&str>,
    column_axis: Option<&str>,
    cell_axes: Option<&[String]>,
) -> Result<Option<FactorizationPlan>, crate::bands::BandError> {
    let structure = match structure {
        Some(s) if STRUCTURE_CLASSES.contains(&s) => s,
        Some(s) => {
            return Err(crate::bands::BandError(format!(
                "unknown structure class `{s}` (expected one of {STRUCTURE_CLASSES:?})"
            )))
        }
        None => detect_structure_with(entries, sv, ctx, column_axis, cell_axes)?,
    };
    if let Some(en) = entries.iter().find(|en| {
        sv.variables
            .get(&en.v)
            .is_some_and(|v| v.var_type == VariableType::Parameter)
    }) {
        return Err(crate::bands::BandError(format!(
            "no factorization plan for a rectangular band list: column `{}` is a \
             parameter (plan a states or time band list)",
            en.v
        )));
    }
    match structure {
        "block_diagonal" => Ok(Some(FactorizationPlan::BlockDiagonal(block_diagonal_lu(
            entries,
        )))),
        "column_block" => {
            let axis = column_axis.ok_or_else(|| {
                crate::bands::BandError("a `column_block` plan needs its column axis".into())
            })?;
            let cl = column_lines(entries, sv, ctx, axis)?.ok_or_else(|| {
                crate::bands::BandError(format!(
                    "the Jacobian is not `column_block` along `{axis}`"
                ))
            })?;
            Ok(Some(FactorizationPlan::ColumnBlock(cl)))
        }
        "cell_block" => {
            let axes = cell_axes.ok_or_else(|| {
                crate::bands::BandError("a `cell_block` plan needs its cell axes".into())
            })?;
            let cb = cell_blocks(entries, sv, ctx, axes)?.ok_or_else(|| {
                crate::bands::BandError(format!(
                    "the Jacobian is not `cell_block` over `{}`",
                    axes.join(", ")
                ))
            })?;
            Ok(Some(FactorizationPlan::CellBlock(cell_block_lu(&cb))))
        }
        _ => Ok(None),
    }
}

/// A factorization plan as the `factorization` field of a `jacobians`
/// block (spec §4): the reference's `serialize_plan`. A block LU is an
/// object with `type` (`"block_diagonal_lu"`), `block_vars` (the block's
/// variables in elimination order), `ordering` (the 1-based Markowitz
/// ordering of the name-sorted variables), and `pattern` and `lu_pattern`
/// (the permuted block's pattern and its LU pattern including fill-in, as
/// sorted 1-based `[row, column]` pairs). Serialized with
/// [`crate::stable_json`] it is byte-identical to the Julia and Python
/// bindings' output.
pub fn serialize_plan(plan: &FactorizationPlan) -> Value {
    match plan {
        FactorizationPlan::BlockDiagonal(b) => json!({
            "type": "block_diagonal_lu",
            "block_vars": b.block_vars,
            "ordering": b.ordering,
            "pattern": nzpairs(&b.pattern),
            "lu_pattern": nzpairs(&b.lu),
        }),
        FactorizationPlan::CellBlock(b) => json!({
            "type": "cell_block_lu",
            "cell_axes": b.cell_axes,
            "block_vars": b.block_vars,
            "elements": b.elements.iter().map(|(v, c)| json!([v, c])).collect::<Vec<_>>(),
            "ordering": b.ordering,
            "pattern": nzpairs(&b.pattern),
            "lu_pattern": nzpairs(&b.lu),
        }),
        FactorizationPlan::ColumnBlock(cl) => {
            let mut p = json!({
                "type": "column_block",
                "axis": cl.axis,
                "line_length": cl.line_length,
                "block_vars": cl.block_vars,
                "pattern": cl.pattern,
                "bandwidth": [cl.kl, cl.ku],
            });
            if !cl.rank1.is_empty() {
                p["rank1"] = Value::Array(
                    cl.rank1
                        .iter()
                        .map(|r| json!({"entry": r.entry, "u": r.u, "v": r.v}))
                        .collect(),
                );
            }
            p
        }
    }
}

// ── the block ────────────────────────────────────────────────────────────────

/// The `jacobians` block for one model (spec §4): entries (template-CSE'd when
/// `cse` is set, hoisting subtrees of at least `cse_min_nodes` nodes) and —
/// on the state and time axes — the structure classification and the
/// factorization plan where one exists. A parameters or forcing block carries
/// its column space instead (`columns`, [`crate::jacobian_columns`]). The
/// forcing set is inferred; see [`jacobian_block_with_forcing`].
pub fn jacobian_block(
    file: &earthsci_ast::EsmFile,
    model_name: Option<&str>,
    wrt: Wrt,
    cse: bool,
    cse_min_nodes: usize,
) -> Result<Value, crate::bands::BandError> {
    jacobian_block_with_forcing(file, model_name, wrt, None, cse, cse_min_nodes)
}

/// The options of a block emission ([`jacobian_block_with`],
/// [`jacobian_blocks_with`]).
#[derive(Clone, Debug)]
pub struct BlockOptions<'a> {
    /// The forcing set (`None` infers it).
    pub forcing: Option<&'a [String]>,
    /// The parameter set (spec §4.3; `None`: every parameter outside the
    /// forcing set).
    pub parameters: Option<&'a [String]>,
    /// Template-CSE the coefficients.
    pub cse: bool,
    /// The smallest subtree (in nodes) hoisted into a template.
    pub cse_min_nodes: usize,
    /// An index-set name along which the state block may report the
    /// `"column_block"` structure class with its line-by-line factorization
    /// plan, when every coupling stays within one line along it
    /// ([`column_lines`]). Ignored on every other axis.
    pub column_axis: Option<&'a str>,
    /// Index-set names whose cells the state block may report as the
    /// `"cell_block"` structure class with its per-cell block plan, when
    /// every coupling stays inside one cell of them ([`cell_blocks`]); tried
    /// before `column_axis`. Ignored on every other axis.
    pub cell_axes: Option<&'a [String]>,
}

impl Default for BlockOptions<'_> {
    fn default() -> Self {
        BlockOptions {
            forcing: None,
            parameters: None,
            cse: true,
            cse_min_nodes: 12,
            column_axis: None,
            cell_axes: None,
        }
    }
}

/// [`jacobian_block`] with every emission option ([`BlockOptions`]).
pub fn jacobian_block_with(
    file: &earthsci_ast::EsmFile,
    model_name: Option<&str>,
    wrt: Wrt,
    opts: &BlockOptions,
) -> Result<Value, crate::bands::BandError> {
    let sv: SysView = crate::system::sysview(file, model_name)?.with_parameters(opts.parameters);
    let ctx = crate::system::ctx_of(&sv)?;
    let obs = crate::system::observed_defs(&sv)?;
    let mut memo = FirstOrder::default();
    axis_block(&sv, &ctx, &obs, wrt, opts, &mut memo)
}

/// One block's `wrt` in a model's `jacobians` entry: a single axis
/// (first-order entries) or an axis PAIR (second-order entries, spec §4.4).
/// A [`Wrt`] converts into the single-axis form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlockWrt {
    Axis(Wrt),
    Pair(Wrt, Wrt),
}

impl From<Wrt> for BlockWrt {
    fn from(w: Wrt) -> Self {
        BlockWrt::Axis(w)
    }
}

impl From<(Wrt, Wrt)> for BlockWrt {
    fn from((a1, a2): (Wrt, Wrt)) -> Self {
        BlockWrt::Pair(a1, a2)
    }
}

impl BlockWrt {
    fn label(&self) -> String {
        match self {
            BlockWrt::Axis(w) => w.as_str().to_string(),
            BlockWrt::Pair(a1, a2) => format!("[{}, {}]", a1.as_str(), a2.as_str()),
        }
    }
}

/// The blocks for several distinct axes (or axis pairs, spec §4.4) of one
/// model (`[States, Forcing]`, or [`BlockWrt`]s mixing both forms), in the
/// given order: a model's `jacobians` entry in its ARRAY form (spec §4).
/// Repeated or no axes are an error.
pub fn jacobian_blocks<W: Into<BlockWrt> + Copy>(
    file: &earthsci_ast::EsmFile,
    model_name: Option<&str>,
    wrt: &[W],
    forcing: Option<&[String]>,
    cse: bool,
    cse_min_nodes: usize,
) -> Result<Value, crate::bands::BandError> {
    let opts = BlockOptions {
        forcing,
        parameters: None,
        cse,
        cse_min_nodes,
        column_axis: None,
        cell_axes: None,
    };
    jacobian_blocks_with(file, model_name, wrt, &opts)
}

/// [`jacobian_blocks`] with every emission option ([`BlockOptions`]); a
/// `column_axis` refines the state block only (a pair block has no
/// structure class to refine).
pub fn jacobian_blocks_with<W: Into<BlockWrt> + Copy>(
    file: &earthsci_ast::EsmFile,
    model_name: Option<&str>,
    wrt: &[W],
    opts: &BlockOptions,
) -> Result<Value, crate::bands::BandError> {
    let (forcing, cse, cse_min_nodes) = (opts.forcing, opts.cse, opts.cse_min_nodes);
    let wrt: Vec<BlockWrt> = wrt.iter().map(|w| (*w).into()).collect();
    let distinct: HashSet<BlockWrt> = wrt.iter().copied().collect();
    if wrt.is_empty() || distinct.len() != wrt.len() {
        return Err(crate::bands::BandError(format!(
            "wrt must name one or more distinct axes, got {:?}",
            wrt.iter().map(BlockWrt::label).collect::<Vec<_>>()
        )));
    }
    let sv = crate::system::sysview(file, model_name)?.with_parameters(opts.parameters);
    let ctx = crate::system::ctx_of(&sv)?;
    let obs = crate::system::observed_defs(&sv)?;
    let mut memo = FirstOrder::default();
    Ok(Value::Array(
        wrt.iter()
            .map(|w| match *w {
                BlockWrt::Axis(w) => axis_block(&sv, &ctx, &obs, w, opts, &mut memo),
                BlockWrt::Pair(a1, a2) => crate::second_order::pair_block(
                    &sv,
                    &ctx,
                    &obs,
                    (a1, a2),
                    forcing,
                    cse,
                    cse_min_nodes,
                    &mut memo,
                ),
            })
            .collect::<Result<_, _>>()?,
    ))
}

/// [`jacobian_block`] with an explicit forcing set (`None` infers it).
pub fn jacobian_block_with_forcing(
    file: &earthsci_ast::EsmFile,
    model_name: Option<&str>,
    wrt: Wrt,
    forcing: Option<&[String]>,
    cse: bool,
    cse_min_nodes: usize,
) -> Result<Value, crate::bands::BandError> {
    let opts = BlockOptions {
        forcing,
        parameters: None,
        cse,
        cse_min_nodes,
        column_axis: None,
        cell_axes: None,
    };
    jacobian_block_with(file, model_name, wrt, &opts)
}

/// [`jacobian_block_with_forcing`] over a view, sharing its first-order
/// pass through `memo` with the other blocks of one emission.
fn axis_block(
    sv: &SysView,
    ctx: &Ctx,
    obs: &HashMap<String, Expr>,
    wrt: Wrt,
    opts: &BlockOptions,
    memo: &mut FirstOrder,
) -> Result<Value, crate::bands::BandError> {
    let (forcing, cse, cse_min_nodes) = (opts.forcing, opts.cse, opts.cse_min_nodes);
    let entries = memo.bands(sv, ctx, obs, wrt, None, forcing, &[])?;
    // A parameter or forcing block describes a rectangular matrix, which the
    // structure classes and the factorization plan do not: it carries its
    // column space instead, so a consumer can size and order the columns
    // without the source document.
    let (columns, structure) = if wrt.has_columns() {
        (Some(columns_field(sv, wrt, forcing)?), None)
    } else {
        (None, Some(memo.structure(wrt, None, &entries, ctx)))
    };
    // Per-cell and line-by-line structure are properties of the square state
    // matrix, the cells tried first (as `detect_structure_with` does).
    let (cells, cax) = if wrt == Wrt::States {
        (opts.cell_axes, opts.column_axis)
    } else {
        (None, None)
    };
    // The one point walk each class and its plan read.
    let blocks = match (structure, cells) {
        (Some(st), Some(axes)) if st != "empty" && st != "block_diagonal" => {
            cell_blocks(&entries, sv, ctx, axes)?
        }
        _ => None,
    };
    let lines = match (structure, cax) {
        (Some(st), Some(axis)) if blocks.is_none() && st != "empty" && st != "block_diagonal" => {
            column_lines(&entries, sv, ctx, axis)?
        }
        _ => None,
    };
    let structure = if blocks.is_some() {
        Some("cell_block")
    } else if lines.is_some() {
        Some("column_block")
    } else {
        structure
    };
    let mut block = block_fields(
        json!(wrt.as_str()),
        &entries,
        serialize_band,
        columns,
        structure,
        cse,
        cse_min_nodes,
    );
    let aux = crate::recurrence::auxiliary(sv, obs, ctx, &entries)?;
    if !aux.is_empty() {
        block.insert("auxiliary".into(), auxiliary_field(&aux));
    }
    let eb: Vec<&Band> = entries.iter().map(|en| &en.band).collect();
    let comps = crate::steps::intermediates(sv, &eb, forcing)?;
    if !comps.is_empty() {
        block.insert(
            "intermediates".into(),
            crate::companions::companions_field(&comps),
        );
    }
    if let Some(cb) = blocks {
        let plan = FactorizationPlan::CellBlock(cell_block_lu(&cb));
        block.insert("factorization".into(), serialize_plan(&plan));
    } else if let Some(cl) = lines {
        // The plan from the point walk above, not a second one.
        let plan = FactorizationPlan::ColumnBlock(cl);
        block.insert("factorization".into(), serialize_plan(&plan));
    } else if let Some(st) = structure {
        if let Some(plan) = plan_factorization(&entries, sv, ctx, Some(st))? {
            block.insert("factorization".into(), serialize_plan(&plan));
        }
    }
    Ok(Value::Object(block))
}

/// The fields every block shares, in their emitted order: `wrt`, the
/// entries, the `columns` of a parameter or forcing axis and the `structure`
/// class (each when given). Coefficients are written as produced (operator
/// references kept); nothing is extracted after the fact.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_fields<T>(
    wrt: Value,
    entries: &[T],
    serialize: impl Fn(&T) -> Value,
    columns: Option<Value>,
    structure: Option<&str>,
    cse: bool,
    cse_min_nodes: usize,
) -> Map<String, Value> {
    // Nothing is extracted after the fact (the reference writes no block-local
    // templates any more): `cse` and `cse_min_nodes` have no effect.
    let _ = (cse, cse_min_nodes);
    let ser_entries: Vec<Value> = entries.iter().map(&serialize).collect();
    let mut block = Map::new();
    block.insert("wrt".into(), wrt);
    block.insert("entries".into(), Value::Array(ser_entries));
    if let Some(c) = columns {
        block.insert("columns".into(), c);
    }
    if let Some(st) = structure {
        block.insert("structure".into(), json!(st));
    }
    block
}

/// A parameter or forcing block's `columns` field.
pub(crate) fn columns_field(
    sv: &SysView,
    wrt: Wrt,
    forcing: Option<&[String]>,
) -> Result<Value, crate::bands::BandError> {
    let cols = crate::jacobian::jacobian_columns(sv, wrt, forcing)?;
    Ok(Value::Array(
        cols.iter()
            .map(|(n, shape)| json!({"name": n, "shape": shape}))
            .collect(),
    ))
}

// ── parsing a block back (emit.jl `parse_jacobian_block(s)`) ────────────────

fn perr(msg: impl Into<String>) -> crate::bands::BandError {
    crate::bands::BandError(msg.into())
}

/// Expand `apply_expression_template` references against the block's
/// zero-parameter `expression_templates` (bodies may reference earlier ones).
fn expand_templates(
    e: &Expr,
    tpl: &HashMap<String, Expr>,
) -> Result<Expr, crate::bands::BandError> {
    if let Expr::Operator(n) = e {
        if n.op == "apply_expression_template" {
            let name = n.name.as_deref().unwrap_or_default();
            let body = tpl
                .get(name)
                .ok_or_else(|| perr(format!("unknown expression template `{name}`")))?;
            return expand_templates(body, tpl);
        }
    }
    let mut err = None;
    let out = map_expr_children(e, &mut |c| match expand_templates(c, tpl) {
        Ok(x) => x,
        Err(er) => {
            err.get_or_insert(er);
            c.clone()
        }
    });
    err.map_or(Ok(out), Err)
}

fn parse_expr(v: &Value) -> Result<Expr, crate::bands::BandError> {
    serde_json::from_value(v.clone()).map_err(|e| perr(format!("bad expression: {e}")))
}

fn parse_pairs(v: Option<&Value>, what: &str) -> Result<Vec<(i64, i64)>, crate::bands::BandError> {
    v.and_then(Value::as_array)
        .ok_or_else(|| perr(format!("band without `{what}`")))?
        .iter()
        .map(|p| match p.as_array().map(|a| a.as_slice()) {
            Some([lo, hi]) => Ok((
                lo.as_i64().ok_or_else(|| perr("non-integer bound"))?,
                hi.as_i64().ok_or_else(|| perr("non-integer bound"))?,
            )),
            _ => Err(perr(format!("malformed `{what}` pair"))),
        })
        .collect()
}

/// One §4 band entry back from JSON (the inverse of [`serialize_band`]).
pub fn parse_band(d: &Value) -> Result<JacEntry, crate::bands::BandError> {
    let s = |k: &str| {
        d.get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| perr(format!("band without `{k}`")))
    };
    let ridx = d
        .get("row_idx")
        .and_then(Value::as_array)
        .ok_or_else(|| perr("band without `row_idx`"))?
        .iter()
        .map(|r| match r {
            Value::String(n) => Ok(RIdx::Name(n.clone())),
            _ => r
                .as_i64()
                .map(RIdx::Fixed)
                .ok_or_else(|| perr("malformed `row_idx`")),
        })
        .collect::<Result<_, _>>()?;
    let cidx = d
        .get("col_idx")
        .and_then(Value::as_array)
        .ok_or_else(|| perr("band without `col_idx`"))?
        .iter()
        .map(parse_expr)
        .collect::<Result<_, _>>()?;
    let contracted = match d.get("contracted").and_then(Value::as_array) {
        None => vec![],
        Some(cs) => cs
            .iter()
            .map(|c| match c.as_array().map(|a| a.as_slice()) {
                Some([n, lo, hi]) => Ok((
                    n.as_str()
                        .ok_or_else(|| perr("malformed `contracted`"))?
                        .to_string(),
                    lo.as_i64().ok_or_else(|| perr("malformed `contracted`"))?,
                    hi.as_i64().ok_or_else(|| perr("malformed `contracted`"))?,
                )),
                _ => Err(perr("malformed `contracted`")),
            })
            .collect::<Result<_, _>>()?,
    };
    Ok(JacEntry {
        u: s("row")?,
        v: s("col")?,
        band: Band {
            rows: parse_pairs(d.get("rows"), "rows")?,
            ridx,
            cidx,
            coef: parse_expr(d.get("coef").ok_or_else(|| perr("band without `coef`"))?)?,
            contracted,
            guard: d.get("where").map(parse_expr).transpose()?,
            join: match (d.get("join"), d.get("join_ranges")) {
                (Some(Value::Array(c)), Some(Value::Object(r))) => {
                    let mut ranges: Vec<(String, Value)> =
                        r.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    ranges.sort_by(|a, b| a.0.cmp(&b.0));
                    Some(crate::bands::BandJoin {
                        clauses: c.clone(),
                        ranges,
                    })
                }
                _ => None,
            },
        },
    })
}

/// A block's zero-parameter `expression_templates`, by name.
fn block_templates(block: &Value) -> Result<HashMap<String, Expr>, crate::bands::BandError> {
    let mut tpl: HashMap<String, Expr> = HashMap::new();
    if let Some(ts) = block.get("expression_templates").and_then(Value::as_object) {
        for (n, t) in ts {
            let body = t
                .get("body")
                .ok_or_else(|| perr(format!("template `{n}` without body")))?;
            tpl.insert(n.clone(), parse_expr(body)?);
        }
    }
    Ok(tpl)
}

/// A block's entries through `parse`, template references in each
/// coefficient expanded.
fn block_entries<T>(
    block: &Value,
    parse: impl Fn(&Value) -> Result<T, crate::bands::BandError>,
    coef: impl Fn(&mut T) -> &mut Expr,
) -> Result<Vec<T>, crate::bands::BandError> {
    let tpl = block_templates(block)?;
    block
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| perr("block without `entries`"))?
        .iter()
        .map(|d| {
            let mut en = parse(d)?;
            if !tpl.is_empty() {
                let c = coef(&mut en);
                *c = expand_templates(c, &tpl)?;
            }
            Ok(en)
        })
        .collect()
}

/// A block's `wrt`: a string names one axis, a two-name array an axis pair
/// (spec §4.4). Required, as in the reference: a block without one is not
/// read as a state block.
fn block_wrt(block: &Value) -> Result<BlockWrt, crate::bands::BandError> {
    let axis = |v: &Value| {
        let w = v.as_str().ok_or_else(|| perr("malformed `wrt`"))?;
        Wrt::parse(w).ok_or_else(|| perr(format!("unknown wrt `{w}`")))
    };
    match block.get("wrt") {
        None => Err(perr("block without `wrt`")),
        Some(Value::Array(p)) => match p.as_slice() {
            [a1, a2] => {
                let (a1, a2) = crate::second_order::axis_pair((axis(a1)?, axis(a2)?))?;
                Ok(BlockWrt::Pair(a1, a2))
            }
            _ => Err(perr("a pair `wrt` names exactly two axes")),
        },
        Some(w) => Ok(BlockWrt::Axis(axis(w)?)),
    }
}

/// One `jacobians` block back to `(wrt, entries)`, its template references
/// expanded (the round trip is exact with or without CSE). A pair block
/// (second-order entries) is [`parse_jacobian_block2`]'s.
pub fn parse_jacobian_block(
    block: &Value,
) -> Result<(Wrt, Vec<JacEntry>), crate::bands::BandError> {
    let BlockWrt::Axis(wrt) = block_wrt(block)? else {
        return Err(perr(
            "a block whose `wrt` is a pair holds second-order entries \
             (parse_jacobian_block2)",
        ));
    };
    Ok((
        wrt,
        block_entries(block, parse_band, |en| &mut en.band.coef)?,
    ))
}

/// One pair block (spec §4.4) back to `((a1, a2), entries)`, its template
/// references expanded.
pub fn parse_jacobian_block2(
    block: &Value,
) -> Result<((Wrt, Wrt), Vec<JacEntry2>), crate::bands::BandError> {
    let BlockWrt::Pair(a1, a2) = block_wrt(block)? else {
        return Err(perr(
            "a block whose `wrt` is one axis holds first-order entries \
             (parse_jacobian_block)",
        ));
    };
    Ok((
        (a1, a2),
        block_entries(block, crate::second_order::parse_band2, |en| {
            &mut en.band.coef
        })?,
    ))
}

/// One parsed block of a model's `jacobians` entry: first-order entries of
/// one axis, or second-order entries of an axis pair (spec §4.4).
#[derive(Clone, Debug)]
pub enum ParsedBlock {
    Axis(Wrt, Vec<JacEntry>),
    Pair((Wrt, Wrt), Vec<JacEntry2>),
}

impl ParsedBlock {
    /// The block's `wrt`.
    pub fn wrt(&self) -> BlockWrt {
        match self {
            ParsedBlock::Axis(w, _) => BlockWrt::Axis(*w),
            ParsedBlock::Pair((a1, a2), _) => BlockWrt::Pair(*a1, *a2),
        }
    }
}

/// [`parse_jacobian_block`] / [`parse_jacobian_block2`] over a model's
/// `jacobians` entry, which is either one block or an array of blocks with
/// distinct `wrt` (spec §4); one [`ParsedBlock`] per block, in order.
pub fn parse_jacobian_blocks(x: &Value) -> Result<Vec<ParsedBlock>, crate::bands::BandError> {
    let one = |b: &Value| -> Result<ParsedBlock, crate::bands::BandError> {
        Ok(match block_wrt(b)? {
            BlockWrt::Axis(_) => {
                let (w, es) = parse_jacobian_block(b)?;
                ParsedBlock::Axis(w, es)
            }
            BlockWrt::Pair(..) => {
                let (w, es) = parse_jacobian_block2(b)?;
                ParsedBlock::Pair(w, es)
            }
        })
    };
    let out: Vec<ParsedBlock> = match x {
        Value::Array(bs) => bs.iter().map(one).collect::<Result<_, _>>()?,
        _ => vec![one(x)?],
    };
    let distinct: HashSet<BlockWrt> = out.iter().map(ParsedBlock::wrt).collect();
    if distinct.len() != out.len() {
        return Err(perr("a model's jacobian blocks must have distinct `wrt`"));
    }
    Ok(out)
}

// ── the derived evaluation document (emit.jl `_evaluation_document`) ────────
//
// The source's observed definitions with its state derivatives ZEROED, plus
// one band-field state `J_k` per entry whose RHS is the band's coefficient
// field: `D(J_k) = makearray(0, band region ← faq(coef))`. Byte-gated by the
// `*.evaldoc.json` goldens.

/// The source model as a document: every variable (sorted) and every
/// equation verbatim (emit.jl `_base_document`).
pub(crate) fn base_document(sv: &SysView, name: &str) -> (Map<String, Value>, Map<String, Value>) {
    let mut vars = Map::new();
    let mut names: Vec<&String> = sv.variables.keys().collect();
    names.sort();
    for n in names {
        let var = &sv.variables[n];
        let mut d = Map::new();
        d.insert(
            "type".into(),
            json!(if var.var_type == VariableType::Parameter {
                "parameter"
            } else {
                "unknown"
            }),
        );
        // index-set names, written as stored (the schema allows only strings)
        if let Some(sh) = var.shape.as_ref().filter(|s| !s.is_empty()) {
            d.insert("shape".into(), json!(sh));
        }
        if let Some(def) = &var.default {
            d.insert(
                "default".into(),
                serde_json::to_value(def).expect("default serializes"),
            );
        }
        let rules = data_rules(var);
        if !rules.is_empty() {
            let ser = |r: &ParameterUpdate| serde_json::to_value(r).expect("update serializes");
            d.insert(
                "update".into(),
                if rules.len() == 1 {
                    ser(rules[0])
                } else {
                    Value::Array(rules.into_iter().map(ser).collect())
                },
            );
        }
        vars.insert(n.clone(), Value::Object(d));
    }
    let eqs: Vec<Value> = sv
        .equations
        .iter()
        .map(|eq| json!({"lhs": ser_expr(&eq.lhs), "rhs": ser_expr(&eq.rhs)}))
        .collect();
    let isets: Map<String, Value> = sv
        .index_sets
        .iter()
        .filter_map(|(n, s)| {
            s.size
                .map(|sz| (n.clone(), json!({"kind": "interval", "size": sz})))
        })
        .collect();
    let mut doc = Map::new();
    // Provisional: `derived_version` settles it once the document is complete.
    doc.insert("esm".into(), json!("1.1.0"));
    doc.insert("metadata".into(), json!({"name": name}));
    doc.insert("index_sets".into(), Value::Object(isets));
    let mut model = Map::new();
    model.insert("variables".into(), Value::Object(vars));
    model.insert("equations".into(), Value::Array(eqs));
    (doc, model)
}

/// Every source `D(u)` equation of `model` (as `base_document` serialized
/// it) becomes `D(u) = 0` (a zero `makearray` over an array state's shape),
/// in place of the first and with any further ones dropped. The states keep
/// their slots, so the observed and band fields read them unchanged, but
/// evaluating the document no longer recomputes `f`. Observed the
/// coefficients do not read (directly or through other observed) are dropped
/// with their declarations: they fed only `f`. (Carrying the states as
/// parameters instead is unsafe: EarthSciAST caches observed that read only
/// parameters, so an in-place `u` update goes stale.) `roots` are the
/// expressions the derived model evaluates: the coefficients, and for a
/// product document also the column indices and `where` guards (spec §9).
pub(crate) fn zero_source_derivatives(
    model: &mut Map<String, Value>,
    sv: &SysView,
    ctx: &Ctx,
    roots: &[&Expr],
) -> Result<(), crate::bands::BandError> {
    let states: HashSet<String> = sv.equations.iter().filter_map(lhs_state).collect();
    let defined: Vec<Option<String>> = sv
        .equations
        .iter()
        .map(|eq| {
            if lhs_state(eq).is_none() {
                defined_name(eq)
            } else {
                None
            }
        })
        .collect();
    let mut reads: HashMap<&str, Vec<&Expr>> = HashMap::new(); // observed → its RHS
    for (eq, n) in sv.equations.iter().zip(&defined) {
        if let Some(n) = n.as_ref().filter(|n| !states.contains(*n)) {
            reads.entry(n.as_str()).or_default().push(&eq.rhs);
        }
    }
    let mut live: HashSet<String> = HashSet::new();
    let mut stack: Vec<String> = roots.iter().flat_map(|r| free_variables(r)).collect();
    // the carried `data` rules (`base_document`) are evaluated too. A
    // flattened system keeps a rule's names local to its component, so each is
    // also read under the parameter's scope (`Chem.E` reading `f`: `Chem.f`);
    // a name that is no observed is skipped below.
    for (p, var) in &sv.variables {
        let scope = p.rsplit_once('.').map(|(s, _)| s);
        for r in data_rules(var) {
            for v in rule_reads(r) {
                if let Some(s) = scope {
                    stack.push(format!("{s}.{v}"));
                }
                stack.push(v);
            }
        }
    }
    while let Some(n) = stack.pop() {
        let Some(rs) = reads.get(n.as_str()) else {
            continue;
        };
        if !live.insert(n) {
            continue;
        }
        for r in rs {
            stack.extend(free_variables(r));
        }
    }
    let Some(Value::Array(ser)) = model.remove("equations") else {
        unreachable!()
    };
    let Some(Value::Object(vars)) = model.get_mut("variables") else {
        unreachable!()
    };
    let mut done: HashSet<String> = HashSet::new();
    let mut eqs = Vec::new();
    for ((eq, ser), n) in sv.equations.iter().zip(ser).zip(&defined) {
        match lhs_state(eq) {
            None => {
                if is_derivative(eq) {
                    return Err(unsupported_derivative(eq));
                }
                if let Some(n) = n
                    .as_ref()
                    .filter(|n| reads.contains_key(n.as_str()) && !live.contains(*n))
                {
                    vars.remove(n);
                    continue;
                }
                eqs.push(ser);
            }
            Some(u) if done.insert(u.clone()) => {
                let shape = ctx.shapes.get(&u).cloned().unwrap_or_default();
                let rhs = zeros(&shape);
                eqs.push(json!({"lhs": {"op": "D", "args": [u], "wrt": "t"}, "rhs": rhs}));
            }
            Some(_) => {}
        }
    }
    model.insert("equations".into(), Value::Array(eqs));
    Ok(())
}

/// The `jcax<size>` axis index-set name for extent `sz`, `x`-suffixed past
/// any name `taken(nm)` (an existing set of another size). The one naming
/// rule for contracted band-field axes and hoisted-observed axes
/// (`eval_cse`), so an extent gets the same name in both.
pub(crate) fn jcax_name(taken: impl Fn(&str) -> bool, sz: i64) -> String {
    let mut nm = format!("jcax{sz}");
    while taken(&nm) {
        nm.push('x');
    }
    nm
}

/// A literal-size axis index set of the derived document (`jcax<size>`,
/// reused when present with that size).
pub(crate) fn axis_name(isets: &mut Map<String, Value>, sz: i64) -> String {
    let nm = jcax_name(
        |n| {
            isets
                .get(n)
                .is_some_and(|s| s.get("size") != Some(&json!(sz)))
        },
        sz,
    );
    if !isets.contains_key(&nm) {
        isets.insert(nm.clone(), json!({"kind": "interval", "size": sz}));
    }
    nm
}

/// With `cse`, repeated coefficient subtrees are hoisted into observed of
/// the derived model ([`crate::hoist_observed`]): its index sets, declarations and
/// bare-LHS equations go into `doc` and `model`. The coefficients the model
/// reads and the hoisted observed's definitions (emit.jl `_hoist!`).
pub(crate) fn hoist(
    doc: &mut Map<String, Value>,
    model: &mut Map<String, Value>,
    sv: &SysView,
    bands: &[&Band],
    cse: bool,
    cse_min_nodes: usize,
    support_conditions: Option<&[Expr]>,
) -> (Vec<Expr>, Defs) {
    let Some((h, defs)) = cse
        .then(|| hoist_observed_bands(bands, sv, cse_min_nodes, support_conditions))
        .flatten()
    else {
        return (
            bands.iter().map(|b| b.coef.clone()).collect(),
            HashMap::new(),
        );
    };
    if let Some(Value::Object(isets)) = doc.get_mut("index_sets") {
        for (nm, sz) in &h.axes {
            isets.insert(nm.clone(), json!({"kind": "interval", "size": sz}));
        }
    }
    if let Some(Value::Object(vars)) = model.get_mut("variables") {
        for (nm, vd) in &h.obs {
            vars.insert(nm.clone(), vd.clone());
        }
    }
    if let Some(Value::Array(eqs)) = model.get_mut("equations") {
        for (nm, rhs) in &h.obs_eqs {
            eqs.push(json!({"lhs": nm, "rhs": rhs}));
        }
    }
    (h.coefs, defs)
}

/// The zero value of a variable of `shape` (§9.1): `0.0`, or a zero
/// `makearray` over the shape.
pub(crate) fn zeros(shape: &[i64]) -> Value {
    if shape.is_empty() {
        json!(0.0)
    } else {
        json!({"op": "makearray", "args": [],
               "regions": [shape.iter().map(|n| json!([1, n])).collect::<Vec<_>>()],
               "values": [0.0]})
    }
}

/// The `auxiliary` definitions (spec §4.5) as observed of a derived model:
/// each a declared unknown of its shape defined by a bare-LHS equation,
/// after the source's own equations.
pub(crate) fn add_auxiliary(model: &mut Map<String, Value>, aux: &[(String, Vec<String>, Expr)]) {
    if let Some(Value::Object(vars)) = model.get_mut("variables") {
        for (n, shape, _) in aux {
            vars.insert(n.clone(), json!({"type": "unknown", "shape": shape}));
        }
    }
    if let Some(Value::Array(eqs)) = model.get_mut("equations") {
        for (n, _, d) in aux {
            eqs.push(json!({"lhs": n, "rhs": ser_expr(d)}));
        }
    }
}

/// The block's `auxiliary` field (spec §4.5): `[{name, shape, rhs}]` in
/// recurrence order.
pub(crate) fn auxiliary_field(aux: &[(String, Vec<String>, Expr)]) -> Value {
    Value::Array(
        aux.iter()
            .map(|(n, shape, d)| json!({"name": n, "shape": shape, "rhs": ser_expr(d)}))
            .collect(),
    )
}

/// The derived evaluation document and its band-state names (`J_1`, …).
/// With `cse`, repeated coefficient subtrees are first hoisted into observed
/// ([`crate::eval_cse::hoist_observed`]).
pub fn evaluation_document(
    sv: &SysView,
    entries: &[JacEntry],
    cse: bool,
    cse_min_nodes: usize,
) -> Result<(Value, Vec<String>), crate::bands::BandError> {
    evaluation_document_with_forcing(sv, entries, cse, cse_min_nodes, None)
}

/// [`evaluation_document`] for bands of a parameters or forcing axis
/// computed with an explicit forcing set (`None` infers it): the named
/// intermediates of those bands (spec §4.6) are found under the same set.
pub fn evaluation_document_with_forcing(
    sv: &SysView,
    entries: &[JacEntry],
    cse: bool,
    cse_min_nodes: usize,
    forcing: Option<&[String]>,
) -> Result<(Value, Vec<String>), crate::bands::BandError> {
    let ctx = crate::system::ctx_of(sv)?;
    let (mut doc, mut model) = base_document(sv, "JacobianEval");
    let obs = crate::system::observed_defs(sv)?;
    let aux = crate::recurrence::auxiliary(sv, &obs, &ctx, entries)?;
    let eb: Vec<&Band> = entries.iter().map(|en| &en.band).collect();
    let comps = crate::steps::intermediates(sv, &eb, forcing)?;
    let mut roots: Vec<&Expr> = entries.iter().map(|en| &en.band.coef).collect();
    roots.extend(aux.iter().map(|(_, _, d)| d));
    roots.extend(comps.iter().map(|(_, _, d, _)| d));
    zero_source_derivatives(&mut model, sv, &ctx, &roots)?;
    add_auxiliary(&mut model, &aux);
    crate::companions::add_companions(&mut model, sv, &comps);
    let bands: Vec<&Band> = entries.iter().map(|en| &en.band).collect();
    // Nothing is deduplicated after the fact: the coefficients are written
    // as the band calculus produced them, with operator references where the
    // source has them. `cse` and `cse_min_nodes` no longer have an effect.
    let _ = (cse, cse_min_nodes, &hoist);
    let coefs: Vec<Expr> = bands.iter().map(|b| b.coef.clone()).collect();
    let Some(Value::Array(mut eqs)) = model.remove("equations") else {
        unreachable!()
    };
    let mut isets = match doc.remove("index_sets") {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };
    let Some(Value::Object(vars)) = model.get_mut("variables") else {
        unreachable!()
    };
    let mut names = Vec::new();
    for (k, en) in entries.iter().enumerate() {
        let b = &en.band;
        let nm = format!("J_{}", k + 1);
        // a source variable the derived model already holds under this name
        // would be overwritten by the band field (§8.1)
        if vars.contains_key(&nm) {
            return Err(crate::bands::BandError(format!(
                "the source declares `{nm}`, the name of band field {} of the evaluation document",
                k + 1
            )));
        }
        names.push(nm.clone());
        let shape_u = ctx.shapes.get(&en.u).cloned().unwrap_or_default();
        let cr = &b.contracted;
        let rhs = if shape_u.is_empty() && cr.is_empty() {
            vars.insert(nm.clone(), json!({"type": "unknown", "default": 0.0}));
            ser_expr(&coefs[k])
        } else {
            // The band field spans the row dims PLUS any free contracted dims.
            let mut shape: Vec<Value> = if shape_u.is_empty() {
                Vec::new()
            } else {
                sv.variables[&en.u]
                    .shape
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|x| json!(x))
                    .collect()
            };
            shape.extend(
                cr.iter()
                    .map(|(_, _, hi)| json!(axis_name(&mut isets, *hi))),
            );
            vars.insert(
                nm.clone(),
                json!({"type": "unknown", "default": 0.0, "shape": shape}),
            );
            let free: Vec<(usize, &String)> = b
                .ridx
                .iter()
                .enumerate()
                .filter_map(|(k2, r)| match r {
                    RIdx::Name(s) => Some((k2, s)),
                    RIdx::Fixed(_) => None,
                })
                .collect();
            let mut aggnames: Vec<Value> = free.iter().map(|(_, r)| json!(r)).collect();
            aggnames.extend(cr.iter().map(|(n, _, _)| json!(n)));
            let val = if aggnames.is_empty() {
                ser_expr(&coefs[k])
            } else {
                let mut rngs = Map::new();
                for (k2, r) in &free {
                    rngs.insert((*r).clone(), json!([b.rows[*k2].0, b.rows[*k2].1]));
                }
                for (n, lo, hi) in cr {
                    rngs.insert(n.clone(), json!([lo, hi]));
                }
                // a joined band's field is its coefficient on the joined
                // tuples and 0 elsewhere: the faq carries the join (§3.5)
                crate::bands::join_ranges_into(&mut rngs, b, Some(&ctx))?;
                let mut fq = json!({"op": "faq", "args": [], "output_idx": aggnames,
                       "ranges": rngs, "expr": ser_expr(&coefs[k])});
                if let Some(j) = &b.join {
                    fq["join"] = Value::Array(j.clauses.clone());
                }
                fq
            };
            let mut full: Vec<Value> = shape_u.iter().map(|n| json!([1, n])).collect();
            full.extend(cr.iter().map(|(_, _, hi)| json!([1, hi])));
            let mut region: Vec<Value> = b.rows.iter().map(|(lo, hi)| json!([lo, hi])).collect();
            region.extend(cr.iter().map(|(_, lo, hi)| json!([lo, hi])));
            json!({"op": "makearray", "args": [], "regions": [full, region],
                   "values": [0.0, val]})
        };
        eqs.push(json!({"lhs": {"op": "D", "args": [nm], "wrt": "t"}, "rhs": rhs}));
    }
    model.insert("equations".into(), Value::Array(eqs));
    doc.insert("index_sets".into(), Value::Object(isets));
    finish_derived(&mut doc, model, sv, "JacobianEval")?;
    Ok((Value::Object(doc), names))
}

/// Finish a derived document whose model `model` is named `derived` (the
/// evaluation document, spec §8.1, and every product document, §9.1): lay a
/// flattened source out as its component tree, carry the source's `domain`,
/// and settle the `esm` version. Every derived document ends here, so the
/// documents of one source agree on its layout and its time origin.
///
/// Keep exclusion products inline while EarthSciAST's supported Rust
/// releases refuse reverse windows in cell programs. The caller chooses
/// cell axes when compiling the document, after emission.
pub(crate) fn finish_derived(
    doc: &mut Map<String, Value>,
    model: Map<String, Value>,
    sv: &SysView,
    derived: &str,
) -> Result<(), crate::bands::BandError> {
    let mut models = Map::new();
    models.insert(derived.into(), Value::Object(model));
    component_tree(&mut models, sv, derived)?;
    let mut models = Value::Object(models);
    if sv.refs.is_some() {
        let mut wrap = json!({"models": models});
        crate::operator_refs::operators_blocks(&mut wrap, &sv.refs)?;
        models = wrap["models"].take();
    }
    doc.insert("models".into(), models);
    if let Some(d) = sv.domain.and_then(domain_field) {
        doc.insert("domain".into(), d);
    }
    if let Some(d) = data_sources_field(sv)? {
        doc.insert("data_sources".into(), d);
    }
    derived_version(doc);
    Ok(())
}

// ── data-fed parameters (spec §8.1) ─────────────────────────────────────────
//
// A parameter whose `update` has a `data` rule is an input a provider fills:
// EarthSciAST makes it a forcing slot of `rhs_program`, not a constant of the
// build. So the derived documents keep those rules, as EarthSciAST serializes
// them, and the `data_sources` entries they name. The other kinds are left
// out: they fire between right-hand-side calls, never within one, and their
// expressions may read observed the derived model drops.

/// The `data_sources` entries the data-fed parameters of `sv` name, as
/// EarthSciAST serializes them, keys sorted; `None` when none is named. A
/// named source the view does not hold is refused: a flattened system carries
/// no `data_sources`, so its caller sets the flattened document's
/// ([`SysView::with_data_sources`]).
fn data_sources_field(sv: &SysView) -> Result<Option<Value>, crate::bands::BandError> {
    let mut names: Vec<&String> = sv.variables.keys().collect();
    names.sort();
    // source → the first parameter naming it
    let mut named: BTreeMap<&str, &str> = BTreeMap::new();
    for n in names {
        for r in data_rules(&sv.variables[n]) {
            if let ParameterUpdate::Data { source, .. } = r {
                named.entry(source.as_str()).or_insert(n.as_str());
            }
        }
    }
    if named.is_empty() {
        return Ok(None);
    }
    let mut out = Map::new();
    for (k, n) in named {
        let src = sv.data_sources.and_then(|d| d.get(k)).ok_or_else(|| {
            crate::bands::BandError(format!(
                "parameter `{n}` reads data source `{k}`, which the source does not \
                 declare (a flattened system carries no `data_sources`: pass the \
                 flattened document's)"
            ))
        })?;
        out.insert(
            k.to_string(),
            serde_json::to_value(src).expect("data source serializes"),
        );
    }
    Ok(Some(Value::Object(out)))
}

/// The source's `domain`, as far as it bears on evaluation (spec §8.1): its
/// `temporal` (`start`, `end`, `reference_time`), which sets the time origin
/// a runtime converts timestamps into `t` with, and its `element_type` and
/// `array_type`. Not `independent_variable`: the derived equations are
/// written with respect to `t`. `None` when nothing is left.
fn domain_field(domain: &earthsci_ast::Domain) -> Option<Value> {
    let src = serde_json::to_value(domain).ok()?;
    let mut out = Map::new();
    if let Some(Value::Object(tmp)) = src.get("temporal") {
        let t: Map<String, Value> = ["start", "end", "reference_time"]
            .iter()
            .filter_map(|k| {
                tmp.get(*k)
                    .filter(|v| !v.is_null())
                    .map(|v| (k.to_string(), v.clone()))
            })
            .collect();
        if !t.is_empty() {
            out.insert("temporal".into(), Value::Object(t));
        }
    }
    for k in ["element_type", "array_type"] {
        if let Some(v) = src.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

// ── the component tree (spec §8.1) ──────────────────────────────────────────
//
// A flattened system's variables carry scoped names (`SimpleOzone.O3`).
// Declared in the one derived model, EarthSciAST reads such a name as a
// reference into a component `SimpleOzone` that does not exist, and refuses
// the document. So each scoped name `P.v` is declared as `v` in the model at
// component path `P` (the first segment a top-level model, each further one a
// `subsystems` entry), and each equation goes to the model of its subject.
// Every reference stays as written, fully scoped, which EarthSciAST resolves
// from any model, so loading and flattening the document gives back the
// source's flattened names. The band fields, hoisted observed and recurrence
// auxiliaries keep their unscoped names in the derived model, so a source
// with no scoped name (one model of a document) gives the document it always
// did.

/// The variable an equation is about, from its serialized left-hand side:
/// the `D` or `ic` argument, a bare name, or the variable an `index` (inside
/// a lifted `faq`) writes.
pub(crate) fn lhs_subject(lhs: &Value) -> Option<&str> {
    match lhs {
        Value::String(s) => Some(s),
        Value::Object(m) => match m.get("op").and_then(Value::as_str) {
            Some("faq") => m.get("expr").and_then(lhs_subject),
            Some("D" | "ic" | "index") => m
                .get("args")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(lhs_subject),
            _ => None,
        },
        _ => None,
    }
}

/// The model at component `path` of `models`, created (with its parents)
/// when missing.
fn component_node<'m>(
    models: &'m mut Map<String, Value>,
    path: &str,
    derived: &str,
) -> Result<&'m mut Map<String, Value>, crate::bands::BandError> {
    fn node() -> Value {
        json!({"variables": {}, "equations": []})
    }
    let mut segs = path.split('.');
    let top = segs.next().unwrap_or_default();
    if top == derived {
        return Err(crate::bands::BandError(format!(
            "the source has a component named `{derived}`, which is the derived model's name"
        )));
    }
    let mut cur = models
        .entry(top)
        .or_insert_with(node)
        .as_object_mut()
        .expect("a model is an object");
    for s in segs {
        cur = cur
            .entry("subsystems")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("subsystems is an object")
            .entry(s)
            .or_insert_with(node)
            .as_object_mut()
            .expect("a subsystem is an object");
    }
    Ok(cur)
}

/// Move the scoped declarations and the equations whose subject is scoped
/// out of the derived model `derived` into the component tree, in order.
///
/// Refused (§8.1): a source mixing scoped and unscoped names, whose moved
/// equations would read an unscoped name against the wrong model; a
/// component named `derived`; and a scoped name that is both a variable and
/// a component (`A.B` and `A.B.c`), which would give model `A` a variable
/// and a subsystem of one name.
pub(crate) fn component_tree(
    models: &mut Map<String, Value>,
    sv: &SysView,
    derived: &str,
) -> Result<(), crate::bands::BandError> {
    if !sv.variables.keys().any(|n| n.contains('.')) {
        return Ok(());
    }
    let mut bare: Vec<&String> = sv.variables.keys().filter(|n| !n.contains('.')).collect();
    bare.sort();
    if let Some(n) = bare.first() {
        return Err(crate::bands::BandError(format!(
            "the source mixes scoped and unscoped variable names (`{n}`); \
             a flattened system's names are all scoped"
        )));
    }
    let Some(Value::Object(mut m)) = models.remove(derived) else {
        unreachable!()
    };
    let Some(Value::Object(vars)) = m.remove("variables") else {
        unreachable!()
    };
    let Some(Value::Array(eqs)) = m.remove("equations") else {
        unreachable!()
    };
    let mut keep_vars = Map::new();
    let mut scoped: Vec<(String, Value)> = Vec::new();
    for (n, v) in vars {
        if n.contains('.') {
            scoped.push((n, v));
        } else {
            keep_vars.insert(n, v);
        }
    }
    scoped.sort_by(|a, b| a.0.cmp(&b.0));
    for (n, v) in scoped {
        let (path, local) = n.rsplit_once('.').expect("a scoped name has a dot");
        let node = component_node(models, path, derived)?;
        if let Some(Value::Object(vs)) = node.get_mut("variables") {
            vs.insert(local.to_string(), v);
        }
    }
    let mut keep_eqs = Vec::new();
    for eq in eqs {
        let path = lhs_subject(&eq["lhs"])
            .and_then(|s| s.rsplit_once('.'))
            .map(|(p, _)| p.to_string());
        match path {
            Some(p) => {
                let node = component_node(models, &p, derived)?;
                if let Some(Value::Array(es)) = node.get_mut("equations") {
                    es.push(eq);
                }
            }
            None => keep_eqs.push(eq),
        }
    }
    m.insert("variables".into(), Value::Object(keep_vars));
    m.insert("equations".into(), Value::Array(keep_eqs));
    for (name, node) in models.iter() {
        check_component(node, name)?;
    }
    models.insert(derived.to_string(), Value::Object(m));
    Ok(())
}

/// Refuse a component whose variable and subsystem share a name, at any
/// depth.
fn check_component(node: &Value, path: &str) -> Result<(), crate::bands::BandError> {
    let Some(Value::Object(subs)) = node.get("subsystems") else {
        return Ok(());
    };
    for (s, child) in subs {
        if node["variables"].get(s).is_some() {
            return Err(crate::bands::BandError(format!(
                "`{path}.{s}` is both a variable and a component of the source"
            )));
        }
        check_component(child, &format!("{path}.{s}"))?;
    }
    Ok(())
}

/// The `esm` version a finished derived document declares: the lowest that
/// admits what it holds. 1.1.0 for its `faq` nodes; 1.2.0 when any
/// expression node carries `units` (a unit-bearing `const` copied from a
/// 1.2.0 source); 2.6.0 when any node anywhere in the document (a
/// coefficient, a copied right-hand side, an `operators` definition) is a
/// `gamma`, `loggamma`, `erf` or `erfc` (`special_function_version_too_old`
/// otherwise). Read off the content, as the Julia reference does.
pub(crate) fn derived_version(doc: &mut Map<String, Value>) {
    fn has_special_fn(v: &Value) -> bool {
        match v {
            Value::Object(m) => {
                m.get("op")
                    .and_then(Value::as_str)
                    .is_some_and(|o| ["gamma", "loggamma", "erf", "erfc"].contains(&o))
                    || m.values().any(has_special_fn)
            }
            Value::Array(a) => a.iter().any(has_special_fn),
            _ => false,
        }
    }
    fn has_units(v: &Value) -> bool {
        match v {
            Value::Object(m) => {
                (m.contains_key("units") && m.contains_key("op")) || m.values().any(has_units)
            }
            Value::Array(a) => a.iter().any(has_units),
            _ => false,
        }
    }
    let v = if doc.values().any(has_special_fn) {
        "2.6.0"
    } else if doc.get("models").is_some_and(has_units) {
        "1.2.0"
    } else {
        "1.1.0"
    };
    doc.insert("esm".into(), json!(v));
}

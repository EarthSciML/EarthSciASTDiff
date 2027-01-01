//! Stencil nodes (esm-jacobian-spec.md §3.6, §9.3; the reference's
//! stencil_nodes.jl, which documents the design in full): the scalar
//! definitions an array definition evaluates at more than one of its cells,
//! each made an array, so that the reverse sweep has one cotangent per cell
//! of each.
//!
//! Definitions stay references: only the ARGUMENTS of references are
//! composed, never a body.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use earthsci_ast::extension::types::{IndexSet, RangeSpec};
use earthsci_ast::{free_variables, Equation, Expr, ExpressionNode, ModelVariable, RegionBound};
use indexmap::IndexMap;
use serde_json::json;

use crate::adjoint_refs::use_candidates;
use crate::bands::{range_of, region_bounds, singleton_dims, BandError, Ctx};
use crate::emit::{jcax_name, lhs_subject};
use crate::hashcons::{map_children_shared, StructIndex};
use crate::helpers::{op, ser_expr, skey};
use crate::inline::binders;
use crate::jacobian::Wrt;
use crate::operator_refs::{
    is_ref, key_text, parse_shape_tag, ref_node, shape_tag, specialized, structural_literal,
    subst_names, used_params, with_layer, DefInfo, RefLayer, ShapeKey,
};
use crate::products::kahn;
use crate::reductions::fresh;
use crate::system::SysView;

type R<T> = Result<T, BandError>;

/// A box of integer ranges, one per row dimension.
type CellBox = Vec<(i64, i64)>;
pub(crate) type Bindings = HashMap<String, Expr>;
/// One evaluation of a definition: its reader, that reader's reference and
/// the cell offsets it reads at.
type ReadId<'a> = (&'a str, &'a str, &'a Vec<Option<i64>>);

/// One reference to a scalar definition as the walk meets it: who evaluates
/// it (`reader`, `rkey`), over which cells, its arguments over the
/// coordinates `§1 … §n`, and whether it cannot be placed on an array.
#[derive(Clone)]
struct Met {
    reader: String,
    rkey: String,
    boxes: Vec<CellBox>,
    r: Expr,
    bad: bool,
}

/// One class part of references to `S`: `r` has the least offset along each
/// dimension it reads zero; `cells` are the coordinates it is evaluated at;
/// `at[d]` is `None` where it reads dimension `d`, else the one coordinate it
/// is given there; `low` is the least cell reading it. `shift` takes a
/// coordinate to a cell of the node's array.
#[derive(Clone)]
struct Class {
    r: Expr,
    cells: Vec<CellBox>,
    at: Vec<Option<i64>>,
    low: Vec<i64>,
    shift: Vec<i64>,
}

/// A stencil node: the parameter readers read it by, the array definition
/// holding its cells, and its extents.
#[derive(Clone, Debug)]
pub(crate) struct StencilNode {
    s: String,
    def: String,
    param: String,
    ext: Vec<i64>,
}

/// `D.swept@<shape>` and its stencil nodes, in code-point order.
#[derive(Clone, Debug)]
pub(crate) struct Swept {
    def: String,
    nodes: Vec<StencilNode>,
}

fn coord(d: usize) -> String {
    format!("§{}", d + 1)
}

/// The dimension (from 0) a coordinate name is of.
fn dim_of(n: &str) -> Option<usize> {
    n.strip_prefix('§')?.parse::<usize>().ok().map(|d| d - 1)
}

/// `e` as `name + c` (an empty name for an integer constant).
fn affine(e: &Expr) -> Option<(String, i64)> {
    match e {
        Expr::Integer(i) => Some((String::new(), *i)),
        Expr::Number(x) if x.fract() == 0.0 && x.abs() < 2f64.powi(53) => {
            Some((String::new(), *x as i64))
        }
        Expr::Variable(v) => Some((v.clone(), 0)),
        Expr::Operator(n) if (n.op == "+" || n.op == "-") && !n.args.is_empty() => {
            let (mut name, mut c) = (String::new(), 0);
            for (k, a) in n.args.iter().enumerate() {
                let (x, y) = affine(a)?;
                let neg = n.op == "-" && (k > 0 || n.args.len() == 1);
                if !x.is_empty() {
                    if !name.is_empty() || neg {
                        return None;
                    }
                    name = x;
                }
                c += if neg { -y } else { y };
            }
            Some((name, c))
        }
        _ => None,
    }
}

/// The coordinate (from 0) and offset of `§d + c`.
fn coord_at(e: &Expr) -> Option<(usize, i64)> {
    if matches!(e, Expr::Integer(_) | Expr::Number(_)) {
        return None;
    }
    let (n, c) = affine(e)?;
    Some((dim_of(&n)?, c))
}

pub(crate) fn shifted(n: &str, c: i64) -> Expr {
    let v = Expr::Variable(n.to_string());
    match c {
        0 => v,
        c if c > 0 => op("+", vec![v, Expr::Integer(c)]),
        c => op("-", vec![v, Expr::Integer(-c)]),
    }
}

// ── boxes ───────────────────────────────────────────────────────────────────

/// The disjoint boxes covering the union of `boxes`: the cells of the grid
/// their bounds cut that some box holds, neighbours along the last dimension
/// merged first, then along each earlier one; in lexicographic order.
fn disjoint(boxes: &[CellBox]) -> Vec<CellBox> {
    let Some(first) = boxes.first() else {
        return Vec::new();
    };
    let n = first.len();
    let cuts: Vec<Vec<i64>> = (0..n)
        .map(|d| {
            let c: BTreeSet<i64> = boxes.iter().flat_map(|b| [b[d].0, b[d].1 + 1]).collect();
            c.into_iter().collect()
        })
        .collect();
    let mut out: BTreeSet<CellBox> = BTreeSet::new();
    for b in boxes {
        let mut cells: Vec<CellBox> = vec![Vec::new()];
        for (d, c) in cuts.iter().enumerate() {
            let axis: Vec<(i64, i64)> = c
                .windows(2)
                .map(|w| (w[0], w[1] - 1))
                .filter(|(lo, hi)| b[d].0 <= *lo && *hi <= b[d].1)
                .collect();
            cells = cells
                .into_iter()
                .flat_map(|cell| {
                    axis.iter().map(move |r| {
                        let mut x = cell.clone();
                        x.push(*r);
                        x
                    })
                })
                .collect();
        }
        out.extend(cells);
    }
    let mut cur: Vec<CellBox> = out.into_iter().collect();
    for d in (0..n).rev() {
        cur.sort_by(|a, b| (&a[..d], &a[d + 1..], a[d]).cmp(&(&b[..d], &b[d + 1..], b[d])));
        let mut merged: Vec<CellBox> = Vec::new();
        for b in cur {
            if let Some(a) = merged.last_mut() {
                if a[d].1 + 1 == b[d].0 && (0..n).all(|k| k == d || a[k] == b[k]) {
                    a[d].1 = b[d].1;
                    continue;
                }
            }
            merged.push(b);
        }
        cur = merged;
    }
    cur.sort();
    cur
}

fn box_cells(boxes: &[CellBox]) -> i64 {
    disjoint(boxes)
        .iter()
        .map(|b| b.iter().map(|(lo, hi)| hi - lo + 1).product::<i64>())
        .sum()
}

fn meets(a: &CellBox, b: &CellBox) -> bool {
    a.iter().zip(b).all(|(x, y)| x.0 <= y.1 && y.0 <= x.1)
}

fn moved(b: &CellBox, s: &[i64]) -> CellBox {
    b.iter()
        .zip(s)
        .map(|((lo, hi), s)| (lo + s, hi + s))
        .collect()
}

/// The parts of `boxes` no two of which touch (share a face, an edge or a
/// corner), each in lexicographic order, in the order of their first boxes.
fn parts(boxes: &[CellBox]) -> Vec<Vec<CellBox>> {
    let mut left = boxes.to_vec();
    let mut out = Vec::new();
    while !left.is_empty() {
        let mut part = vec![left.remove(0)];
        let mut k = 0;
        while k < part.len() {
            let grown: CellBox = part[k].iter().map(|(lo, hi)| (lo - 1, hi + 1)).collect();
            let (near, far) = left.into_iter().partition(|b| meets(&grown, b));
            left = far;
            part.extend::<Vec<CellBox>>(near);
            k += 1;
        }
        part.sort();
        out.push(part);
    }
    out
}

// ── the walk of one array definition ────────────────────────────────────────

/// One region of D's body: its cells, the `faq` (or, for a region with one
/// value for its cells, the expression), and the arguments its definition's
/// parameters are bound to over D's.
struct Region {
    cells: CellBox,
    x: Expr,
    env: Bindings,
}

impl Region {
    fn node(&self) -> &ExpressionNode {
        match &self.x {
            Expr::Operator(n) => n,
            _ => unreachable!("a region's value is an operator node"),
        }
    }
    fn is_faq(&self) -> bool {
        self.node().op == "faq"
    }
    /// The output names of its `faq`.
    fn out(&self) -> &[String] {
        match &self.node().output_idx {
            Some(o) if self.is_faq() => o,
            _ => &[],
        }
    }
    fn value(&self) -> &Expr {
        match &self.node().expr {
            Some(b) if self.is_faq() => b,
            _ => &self.x,
        }
    }
    /// Its own index names shadow the parameters'.
    fn ranges(&self) -> Vec<String> {
        match &self.node().ranges {
            Some(r) if self.is_faq() => r.keys().cloned().collect(),
            _ => Vec::new(),
        }
    }
    fn is_empty(&self) -> bool {
        self.cells.iter().any(|(lo, hi)| lo > hi)
    }
}

/// The regions of D's body (`None`: a literal, which evaluates nothing), or
/// `None` when the body has another form.
fn sweep_regions(l: &RefLayer, d: &DefInfo, sk: &ShapeKey) -> R<Option<Vec<Option<Region>>>> {
    let body = specialized(d, sk)?;
    let ctx = l.def_ctx(sk);
    let (vals, regions) = match &body {
        Expr::Operator(n) if n.op == "makearray" => {
            (n.values.clone().unwrap_or_default(), n.regions.as_ref())
        }
        _ => (vec![body.clone()], None),
    };
    let mut out = Vec::new();
    for (k, v) in vals.iter().enumerate() {
        let mut env = Bindings::new();
        let mut x = v.clone();
        let mut followed = false;
        while let Some(n) = ref_node(&x) {
            let a = l.def(node_name(n))?;
            if a.rank == 0 {
                break; // one value for the region's cells
            }
            followed = true;
            let empty = Bindings::new();
            let bs = n.bindings.as_ref().unwrap_or(&empty);
            if !bs
                .values()
                .all(|b| matches!(b, Expr::Variable(_) | Expr::Integer(_)))
            {
                return Ok(None);
            }
            let env2: Bindings = bs
                .iter()
                .map(|(p, b)| (p.clone(), subst_names(b, &env)))
                .collect();
            let mut lits = ShapeKey::new();
            for p in &a.params {
                if a.structural.contains(p) {
                    let Some(v) = env2.get(p).and_then(structural_literal) else {
                        return Ok(None);
                    };
                    lits.push((p.clone(), format!("#{v}")));
                }
            }
            x = specialized(&a, &lits)?;
            env = env2;
        }
        let Expr::Operator(n) = &x else {
            out.push(None);
            continue;
        };
        if let (Some(rs), false) = (
            regions,
            followed || matches!(n.op.as_str(), "faq" | "makearray" | "const"),
        ) {
            let cells = rs[k].iter().map(region_bounds).collect::<R<CellBox>>()?;
            out.push(Some(Region { cells, x, env }));
            continue;
        }
        if n.op != "faq" || n.expr.is_none() {
            return Ok(None);
        }
        let oidx = n.output_idx.clone().unwrap_or_default();
        if singleton_dims(&oidx)?.contains(&true) || oidx.len() != d.rank {
            return Ok(None);
        }
        let inds = index_names(&x);
        let mut reads = Vec::new();
        reads_of(&x, &env, &[], &mut reads);
        if reads
            .iter()
            .any(|b| matches!(b, Expr::Variable(v) if inds.contains(v)))
        {
            return Ok(None);
        }
        let mut cells = CellBox::new();
        for o in &oidx {
            let Some(r) = n.ranges.as_ref().and_then(|r| r.get(o)) else {
                return Ok(None);
            };
            cells.push(range_of(r, &ctx)?);
        }
        out.push(Some(Region { cells, x, env }));
    }
    Ok(Some(out))
}

/// The index names of `e` and of every array or reduction inside it.
pub(crate) fn index_names(e: &Expr) -> HashSet<String> {
    fn collect(e: &Expr, out: &mut HashSet<String>) {
        if let Expr::Operator(n) = e {
            if n.op == "faq" {
                out.extend(binders(n));
            }
            for c in children(n) {
                collect(c, out);
            }
        }
    }
    let mut out = HashSet::new();
    collect(e, &mut out);
    out
}

/// The arguments `env` binds the parameters `e` reads to. One bound to a name
/// that is also an index of `e` or inside it cannot be written there: the
/// index would capture it, or stand beside a parameter of its own name.
fn reads_of<'e>(e: &Expr, env: &'e Bindings, bound: &[String], out: &mut Vec<&'e Expr>) {
    match e {
        Expr::Variable(p) if !bound.contains(p) => out.extend(env.get(p)),
        Expr::Operator(n) if n.op == "faq" => {
            let bound = [bound, &binders(n)].concat();
            for c in children(n) {
                reads_of(c, env, &bound, out);
            }
        }
        Expr::Operator(n) => {
            for c in children(n) {
                reads_of(c, env, bound, out);
            }
        }
        _ => {}
    }
}

/// The box of cells `boxes` is, when it is one.
fn one_box(boxes: &[CellBox]) -> Option<&CellBox> {
    match boxes {
        [b] => Some(b),
        _ => None,
    }
}

type Reach = HashMap<String, Rc<Vec<Expr>>>;

struct Walk<'a> {
    l: &'a RefLayer,
    d: &'a DefInfo,
    n: usize,
    /// (array parameter, axis) → the row dimension it follows (`None`: several)
    axis: HashMap<(String, usize), Option<usize>>,
    met: HashMap<String, Vec<Met>>,
    defs: Defs<'a>,
    classes: HashMap<String, IndexMap<String, Vec<Class>>>,
}

/// The scalar definitions as a sweep reads them: the stencil nodes it has,
/// those with their repeated values named, and what each definition reaches.
struct Defs<'a> {
    l: &'a RefLayer,
    nodes: BTreeSet<String>,
    split: HashMap<String, Rc<DefInfo>>,
    reach: Reach,
}

impl<'a> Defs<'a> {
    fn new(l: &'a RefLayer, nodes: BTreeSet<String>) -> Self {
        Defs {
            l,
            nodes,
            split: HashMap::new(),
            reach: Reach::new(),
        }
    }

    /// The scalar definition `n`: a stencil node's with its repeated values
    /// named.
    fn read(&mut self, n: &str) -> R<Rc<DefInfo>> {
        if self.nodes.contains(n) {
            self.split(n)
        } else {
            self.l.def(n)
        }
    }

    fn split(&mut self, n: &str) -> R<Rc<DefInfo>> {
        if let Some(d) = self.split.get(n) {
            return Ok(d.clone());
        }
        let d = name_parts(self.l, self.l.def(n)?)?;
        self.split.insert(n.to_string(), d.clone());
        Ok(d)
    }
}

/// The least operations of a value [`name_parts`] names: storing one costs an
/// array and its cotangent, which a smaller one does not repay.
const PART_MIN_OPS: usize = 10;

/// Whether `e` is an expression `name_parts` never names or looks inside.
fn opaque(e: &Expr) -> bool {
    is_ref(e)
        || matches!(e, Expr::Operator(n)
            if matches!(n.op.as_str(), "faq" | "makearray" | "const" | "index"))
}

/// Scalar definition `s` with each value its body computes more than once a
/// definition of its own, `S.part<k>` (§3.6): an expression of at least
/// `PART_MIN_OPS` operations (those of a value it reads that is itself a part
/// not counted) that two places of the body read, none under a branch of an
/// `ifelse`, in an array, a reduction or a reference's bindings; `k` in the
/// order the body evaluates them. `s` itself when there is none.
fn name_parts(l: &RefLayer, s: Rc<DefInfo>) -> R<Rc<DefInfo>> {
    #[derive(Default)]
    struct Seen<'e> {
        uses: HashMap<usize, usize>,
        /// innermost first
        first: IndexMap<usize, &'e Expr>,
        bad: HashSet<usize>,
    }
    fn look<'e>(e: &'e Expr, out: bool, seen: &mut Seen<'e>, ix: &mut StructIndex) {
        let Expr::Operator(n) = e else { return };
        let k = ix.sid(e);
        if out {
            seen.bad.insert(k);
        }
        let uses = seen.uses.entry(k).or_insert(0);
        *uses += 1;
        if *uses > 1 && !out {
            return;
        }
        let inner = out || opaque(e);
        for (j, c) in children(n).into_iter().enumerate() {
            look(c, inner || (n.op == "ifelse" && j > 0), seen, ix);
        }
        if !out {
            seen.first.entry(k).or_insert(e);
        }
    }
    fn put(e: &Expr, top: bool, names: &HashMap<usize, Expr>, ix: &mut StructIndex) -> Expr {
        if !matches!(e, Expr::Operator(_)) {
            return e.clone();
        }
        if let Some(x) = names.get(&ix.sid(e)).filter(|_| !top) {
            return x.clone();
        }
        map_children_shared(e, &mut |c| put(c, false, names, ix))
    }
    fn count(e: &Expr, top: bool, names: &HashMap<usize, Expr>, ix: &mut StructIndex) -> usize {
        let Expr::Operator(n) = e else { return 0 };
        if !top && (opaque_leaf(e) || names.contains_key(&ix.sid(e))) {
            return 0;
        }
        1 + children(n)
            .into_iter()
            .map(|c| count(c, false, names, ix))
            .sum::<usize>()
    }
    fn opaque_leaf(e: &Expr) -> bool {
        is_ref(e) || matches!(e, Expr::Operator(n) if n.op == "index")
    }
    let mut ix = StructIndex::new();
    let mut seen = Seen::default();
    look(&s.body, false, &mut seen, &mut ix);
    let whole = ix.sid(&s.body);
    let mut names: HashMap<usize, Expr> = HashMap::new();
    for (k, e) in &seen.first {
        if seen.uses[k] < 2
            || seen.bad.contains(k)
            || *k == whole
            || opaque(e)
            || !free_variables(e).iter().any(|x| s.params.contains(x))
            || count(e, true, &names, &mut ix) < PART_MIN_OPS
        {
            continue;
        }
        let body = put(e, true, &names, &mut ix);
        let name = format!("{}.part{}", s.name, names.len() + 1);
        let ps = used_params(&body, &s.params);
        let what = format!("a value {} reads more than once", s.name);
        l.register_derived(&name, ps.clone(), body, &what)?;
        names.insert(*k, l.ref_expr(&name, &ps));
    }
    if names.is_empty() {
        return Ok(s);
    }
    Ok(Rc::new(DefInfo {
        name: s.name.clone(),
        params: s.params.clone(),
        body: put(&s.body, true, &names, &mut ix),
        entry: s.entry.clone(),
        value: s.value.clone(),
        array: s.array.clone(),
        whole: s.whole.clone(),
        structural: s.structural.clone(),
        rank: s.rank,
        scalar_bodies: s.scalar_bodies.clone(),
    }))
}

/// `S` for a name `S.part<k>`.
fn part_of(name: &str) -> Option<&str> {
    let (s, k) = name.rsplit_once(".part")?;
    (!s.is_empty() && !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit())).then_some(s)
}

pub(crate) fn node_name(n: &ExpressionNode) -> &str {
    n.name.as_deref().unwrap_or("")
}

fn sorted_bindings(n: &ExpressionNode) -> Vec<(&String, &Expr)> {
    let mut bs: Vec<_> = n.bindings.iter().flatten().collect();
    bs.sort_by(|a, b| a.0.cmp(b.0));
    bs
}

pub(crate) fn children(n: &ExpressionNode) -> Vec<&Expr> {
    let mut out = Vec::new();
    n.for_each_child(&mut |c| out.push(c));
    out
}

/// Every reference in `e`, its bindings' included.
fn all_refs(e: &Expr, out: &mut Vec<String>) {
    let Expr::Operator(n) = e else { return };
    if is_ref(e) {
        out.push(node_name(n).to_string());
    }
    for c in children(n) {
        all_refs(c, out);
    }
}

/// `e` rebuilt over its mapped children, `f` fallible.
fn try_map(e: &Expr, f: &mut impl FnMut(&Expr) -> R<Expr>) -> R<Expr> {
    let mut err = None;
    let out = map_children_shared(e, &mut |c| match f(c) {
        Ok(x) => x,
        Err(x) => {
            err.get_or_insert(x);
            c.clone()
        }
    });
    err.map_or(Ok(out), Err)
}

impl Walk<'_> {
    /// The reads of D's array parameters in `e`, for `axis`.
    fn scan_axes(&mut self, e: &Expr, env: &Bindings, rows: &[String]) {
        let Expr::Operator(n) = e else { return };
        if let ("index", Some(Expr::Variable(a))) = (n.op.as_str(), n.args.first()) {
            let p = match env.get(a) {
                Some(Expr::Variable(p)) => Some(p),
                Some(_) => None,
                None => Some(a),
            };
            if let Some(p) = p.filter(|p| self.d.array.contains(*p)) {
                for (k, x) in n.args[1..].iter().enumerate() {
                    let Some(d) = affine(x).and_then(|(r, _)| rows.iter().position(|o| *o == r))
                    else {
                        continue;
                    };
                    let hit = self.axis.entry((p.clone(), k)).or_insert(Some(d));
                    if *hit != Some(d) {
                        *hit = None;
                    }
                }
            }
        }
        for c in children(n) {
            self.scan_axes(c, env, rows);
        }
    }

    /// `e` with each integer shift of a coordinate written `§d + c`, and each
    /// constant index a literal (on the one row of a region one cell thick,
    /// along the row dimension its axis follows, that row's offset); `None`
    /// when a part of it is an array, a reduction or a table of its own.
    fn coords(&self, e: &Expr, cells: Option<&CellBox>) -> Option<Expr> {
        if let Some((d, c)) = coord_at(e) {
            return Some(shifted(&coord(d), c));
        }
        let Expr::Operator(n) = e else {
            return Some(e.clone());
        };
        if matches!(n.op.as_str(), "faq" | "makearray" | "const") {
            return None;
        }
        if n.op == "index" {
            let Some(Expr::Variable(a)) = n.args.first() else {
                return None;
            };
            if !self.d.array.contains(a) {
                return None;
            }
            let mut ix = vec![n.args[0].clone()];
            for (k, x) in n.args[1..].iter().enumerate() {
                ix.push(match affine(x) {
                    Some((r, c)) if r.is_empty() => {
                        let d = self.axis.get(&(a.clone(), k)).copied().flatten();
                        match (cells, d) {
                            (Some(b), Some(d)) if b[d].0 == b[d].1 => {
                                shifted(&coord(d), c - b[d].0)
                            }
                            _ => Expr::Integer(c),
                        }
                    }
                    _ => self.coords(x, cells)?,
                });
            }
            return Some(op("index", ix));
        }
        let mut ok = true;
        let out = map_children_shared(e, &mut |c| match self.coords(c, cells) {
            Some(x) => x,
            None => {
                ok = false;
                c.clone()
            }
        });
        ok.then_some(out)
    }

    /// Meet the references of `e` (a body read under `env`, evaluated at the
    /// cells `boxes` of `reader`). `bad`: under a branch of an `ifelse`,
    /// inside an array or a reduction of its own, or not evaluated at every
    /// cell.
    fn meet(
        &mut self,
        e: &Expr,
        env: &Bindings,
        boxes: &[CellBox],
        reader: (&str, &str),
        bad: bool,
    ) -> R<()> {
        let Expr::Operator(n) = e else { return Ok(()) };
        if is_ref(e) {
            let s = self.l.def(node_name(n))?;
            for (_, b) in sorted_bindings(n) {
                self.meet(b, env, boxes, reader, bad || s.rank > 0)?;
            }
            if s.rank > 0 {
                return Ok(());
            }
            let r = subst_names(e, env);
            let placed = if bad || !s.structural.is_empty() {
                None
            } else {
                self.coords(&r, one_box(boxes))
            };
            let bad = placed.is_none();
            self.met.entry(s.name.clone()).or_default().push(Met {
                reader: reader.0.to_string(),
                rkey: reader.1.to_string(),
                boxes: boxes.to_vec(),
                r: placed.unwrap_or(r),
                bad,
            });
            return Ok(());
        }
        if n.op == "ifelse" {
            for (k, x) in n.args.iter().enumerate() {
                self.meet(x, env, boxes, reader, bad || k > 0)?;
            }
            return Ok(());
        }
        let inner = bad
            || matches!(n.op.as_str(), "faq" | "makearray")
            || (n.op == "index" && !matches!(n.args.first(), Some(Expr::Variable(_))));
        for c in children(n) {
            self.meet(c, env, boxes, reader, inner)?;
        }
        Ok(())
    }

    /// The least offset at which `r` reads along each dimension (`None`: it
    /// does not), and `r` moved so each is zero.
    fn based(&self, r: &Expr) -> (Vec<Option<i64>>, Expr) {
        fn look(e: &Expr, base: &mut [Option<i64>]) {
            if let Some((d, c)) = coord_at(e) {
                base[d] = Some(base[d].map_or(c, |b| b.min(c)));
            } else if let Expr::Operator(n) = e {
                for c in children(n) {
                    look(c, base);
                }
            }
        }
        let mut base = vec![None; self.n];
        look(r, &mut base);
        let s: Vec<i64> = base.iter().map(|b| -b.unwrap_or(0)).collect();
        let r = shift(r, &s, &coord);
        (base, r)
    }

    /// The classes of the references `met`, in the order met, cut into their
    /// parts; and whether a cell of one is read by two evaluations.
    fn classes(&self, met: &[Met]) -> (IndexMap<String, Vec<Class>>, bool) {
        type Reads<'m> = Vec<(&'m Met, Vec<Option<i64>>)>;
        let mut all: IndexMap<String, (Class, Reads)> = IndexMap::new();
        for o in met {
            let (base, r) = self.based(&o.r);
            let lo: Vec<i64> = (0..self.n)
                .map(|d| o.boxes.iter().map(|b| b[d].0).min().unwrap_or(1))
                .collect();
            let (k, reads) = all.entry(skey(&r)).or_insert_with(|| {
                let class = Class {
                    r,
                    cells: Vec::new(),
                    at: Vec::new(),
                    low: lo.clone(),
                    shift: vec![0; self.n],
                };
                (class, Vec::new())
            });
            for (x, y) in k.low.iter_mut().zip(&lo) {
                *x = (*x).min(*y);
            }
            reads.push((o, base));
        }
        let mut shared = false;
        let mut out = IndexMap::new();
        for (key, (mut k, reads)) in all {
            k.at = (0..self.n)
                .map(|d| reads[0].1[d].is_none().then(|| k.low[d]))
                .collect();
            let mut seen: Vec<(ReadId, Vec<CellBox>)> = Vec::new();
            for (o, base) in &reads {
                let boxes: Vec<CellBox> = o
                    .boxes
                    .iter()
                    .map(|b| {
                        (0..self.n)
                            .map(|d| match (k.at[d], base[d]) {
                                (Some(a), _) => (a, a),
                                (None, c) => (b[d].0 + c.unwrap_or(0), b[d].1 + c.unwrap_or(0)),
                            })
                            .collect()
                    })
                    .collect();
                let id = (o.reader.as_str(), o.rkey.as_str(), base);
                // a cell two evaluations read: S is shared
                shared = shared
                    || seen.iter().any(|(i, bs)| {
                        *i != id && boxes.iter().any(|x| bs.iter().any(|y| meets(x, y)))
                    });
                k.cells.extend(boxes.iter().cloned());
                seen.push((id, boxes));
            }
            let cells = parts(&disjoint(&k.cells));
            let ks = cells
                .into_iter()
                .map(|cells| Class { cells, ..k.clone() })
                .collect();
            out.insert(key, ks);
        }
        (out, shared)
    }

    /// Place the classes of `s` on one array (§3.6, placement): sets each
    /// one's `shift`, and returns the dimensions the array has and its extents.
    fn place(&mut self, s: &DefInfo) -> (Vec<usize>, Vec<i64>) {
        let n = self.n;
        let by_key = self.classes.get_mut(&s.name).expect("a stencil node");
        let mut list: Vec<&mut Class> = by_key.values_mut().flatten().collect();
        let dims: Vec<usize> = (0..n)
            .filter(|&d| list.iter().any(|k| k.at[d].is_none()))
            .collect();
        let sizes: Vec<i64> = list.iter().map(|k| box_cells(&k.cells)).collect();
        let most = *sizes.iter().max().expect("a class");
        let big = sizes.iter().position(|&x| x == most).expect("a class");
        let main = list[big].clone();
        let mut filled = most;
        let mut placed = main.cells.clone();
        let bound = |placed: &[CellBox], d: usize| {
            (
                placed.iter().map(|b| b[d].0).min().expect("a cell"),
                placed.iter().map(|b| b[d].1).max().expect("a cell"),
            )
        };
        for (i, k) in list.iter_mut().enumerate() {
            if i == big {
                continue;
            }
            let mut sh = vec![0i64; n];
            let mut votes: Vec<BTreeMap<i64, i64>> = vec![BTreeMap::new(); n];
            for p in &s.params {
                let (Some(x), Some(y)) = (index_arg(&k.r, p), index_arg(&main.r, p)) else {
                    continue;
                };
                if x.len() != y.len() || skey(&x[0]) != skey(&y[0]) {
                    continue;
                }
                for (u, v) in x[1..].iter().zip(&y[1..]) {
                    if let (Some((d, a)), Some((e, b))) = (coord_at(u), coord_at(v)) {
                        if d == e {
                            *votes[d].entry(a - b).or_insert(0) += 1;
                        }
                    }
                }
            }
            for &d in &dims {
                if let Some((c, _)) = votes[d].iter().min_by_key(|(c, m)| (-**m, c.abs(), **c)) {
                    sh[d] = *c;
                }
            }
            let (lo, hi): (Vec<i64>, Vec<i64>) = (0..n).map(|d| bound(&k.cells, d)).unzip();
            let taken = k.cells.iter().map(|c| moved(c, &sh)).any(|c| {
                placed
                    .iter()
                    .any(|b| dims.iter().all(|&d| b[d].0 <= c[d].1 && c[d].0 <= b[d].1))
            });
            // or the array would be mostly cells nothing evaluates
            filled += sizes[i];
            let span = dims.iter().map(|&d| {
                let (a, b) = bound(&placed, d);
                b.max(hi[d] + sh[d]) - a.min(lo[d] + sh[d]) + 1
            });
            if taken || span.product::<i64>() > 2 * filled {
                // the dimension along which the array grows by the fewest cells
                let wide = |d: usize| {
                    let (a, b) = bound(&placed, d);
                    b - a + 1
                };
                let d = *dims
                    .iter()
                    .min_by_key(|&&d| {
                        (hi[d] - lo[d] + 1)
                            * dims
                                .iter()
                                .filter(|&&e| e != d)
                                .map(|&e| wide(e))
                                .product::<i64>()
                    })
                    .expect("a dimension");
                let (a, b) = bound(&placed, d);
                sh[d] = if k.low[d] < main.low[d] {
                    a - 1 - hi[d]
                } else {
                    b + 1 - lo[d]
                };
            }
            placed.extend(k.cells.iter().map(|c| moved(c, &sh)));
            k.shift = sh;
        }
        for &d in &dims {
            let t = 1 - bound(&placed, d).0;
            for k in list.iter_mut() {
                k.shift[d] += t;
            }
        }
        let ext = dims
            .iter()
            .map(|&d| {
                let (a, b) = bound(&placed, d);
                b - a + 1
            })
            .collect();
        (dims, ext)
    }
}

/// The arguments of the `index` bound to parameter `p` of reference `r`.
fn index_arg<'e>(r: &'e Expr, p: &str) -> Option<&'e [Expr]> {
    match ref_node(r)?.bindings.as_ref()?.get(p)? {
        Expr::Operator(n) if n.op == "index" => Some(&n.args),
        _ => None,
    }
}

/// `e` with each coordinate `§d + c` written `name(d) + c + s[d]`.
fn shift(e: &Expr, s: &[i64], name: &dyn Fn(usize) -> String) -> Expr {
    match coord_at(e) {
        Some((d, c)) => shifted(&name(d), c + s[d]),
        None => map_children_shared(e, &mut |c| shift(c, s, name)),
    }
}

/// `e` with its coordinates those of the one cell of `cells`.
fn at_cell(e: &Expr, cells: &CellBox) -> Expr {
    match coord_at(e) {
        Some((d, c)) => Expr::Integer(cells[d].0 + c),
        None => map_children_shared(e, &mut |c| at_cell(c, cells)),
    }
}

// ── scalar definitions at given stencil nodes ───────────────────────────────

/// The references to stencil nodes `x`'s body reaches without passing
/// another one, over `x`'s parameters, each once, in the code-point order of
/// their canonical JSON.
fn reached(w: &mut Defs, x: &DefInfo) -> R<Rc<Vec<Expr>>> {
    fn look(w: &mut Defs, e: &Expr, found: &mut BTreeMap<String, Expr>) -> R<()> {
        let Expr::Operator(n) = e else { return Ok(()) };
        if is_ref(e) {
            if w.nodes.contains(node_name(n)) {
                found.insert(skey(e), e.clone());
                return Ok(());
            }
            let y = w.l.def(node_name(n))?;
            for o in reached(w, &y)?.iter() {
                let z = subst_names(o, n.bindings.as_ref().unwrap_or(&Bindings::new()));
                found.insert(skey(&z), z);
            }
        }
        for c in children(n) {
            look(w, c, found)?;
        }
        Ok(())
    }
    if x.rank > 0 {
        return Ok(Rc::default()); // an array definition is evaluated as it is
    }
    if let Some(hit) = w.reach.get(&x.name) {
        return Ok(hit.clone());
    }
    let mut found = BTreeMap::new();
    look(w, &x.body, &mut found)?;
    let out = Rc::new(found.into_values().collect::<Vec<_>>());
    w.reach.insert(x.name.clone(), out.clone());
    Ok(out)
}

/// `_n<k>`, `_` appended until clear of `params`.
fn node_params(params: &[String], n: usize) -> Vec<String> {
    let mut taken: HashSet<String> = params.iter().cloned().collect();
    (1..=n)
        .map(|k| fresh(&mut taken, &format!("_n{k}"), "_"))
        .collect()
}

/// The names of the stencil nodes scalar definition `x` reads: clear of its
/// parameters and of the index names of its body, under which it may read one.
fn on_params(x: &DefInfo, n: usize) -> Vec<String> {
    let mut clear = x.params.clone();
    clear.extend(index_names(&x.body));
    node_params(&clear, n)
}

/// A reference to derived definition `z`, its parameters bound from `b`.
pub(crate) fn bound_ref(l: &RefLayer, z: &DefInfo, b: &Bindings) -> Expr {
    let mut e = l.ref_expr(&z.name, &[]);
    let n = e.node_mut().expect("an operator node");
    n.bindings = Some(z.params.iter().map(|p| (p.clone(), b[p].clone())).collect());
    e
}

/// `X.on@<S…>` (§3.6): scalar definition `x` with each reference to a
/// stencil node it reaches a parameter.
fn on_nodes(w: &mut Defs, x: &DefInfo) -> R<Rc<DefInfo>> {
    fn write(w: &mut Defs, of: &HashMap<String, String>, e: &Expr) -> R<Expr> {
        let Some(n) = ref_node(e) else {
            return try_map(e, &mut |c| write(w, of, c));
        };
        if w.nodes.contains(node_name(n)) {
            return Ok(Expr::Variable(of[&skey(e)].clone()));
        }
        let y = w.l.def(node_name(n))?;
        let inner = reached(w, &y)?;
        let out = try_map(e, &mut |c| write(w, of, c))?;
        if inner.is_empty() {
            return Ok(out);
        }
        let empty = Bindings::new();
        let z = on_nodes(w, &y)?;
        let mut b = ref_node(&out)
            .and_then(|m| m.bindings.clone())
            .unwrap_or_default();
        for (q, o) in on_params(&y, inner.len()).into_iter().zip(inner.iter()) {
            let o = subst_names(o, n.bindings.as_ref().unwrap_or(&empty));
            b.insert(q, Expr::Variable(of[&skey(&o)].clone()));
        }
        Ok(bound_ref(w.l, &z, &b))
    }
    let l = w.l;
    let occ = reached(w, x)?;
    let names: BTreeSet<&str> = occ.iter().filter_map(ref_node).map(node_name).collect();
    let names: Vec<&str> = names.into_iter().collect();
    let name = format!("{}.on@{}", x.name, names.join(","));
    if let Some(d) = l.written(&name) {
        return Ok(d);
    }
    let ps = on_params(x, occ.len());
    let of: HashMap<String, String> = occ.iter().map(skey).zip(ps.iter().cloned()).collect();
    let body = write(w, &of, &x.body)?;
    let all: Vec<String> = x.params.iter().chain(&ps).cloned().collect();
    let what = format!("{} at given {}", x.name, names.join(", "));
    l.register_derived(&name, used_params(&body, &all), body, &what)?;
    l.def(&name)
}

// ── array definitions through their stencil nodes ───────────────────────────

/// Array definition `d` at binding shape `sk` written through its stencil
/// nodes (§3.6), or `None` when it has none. Registered once.
pub(crate) fn sweep_def(l: &RefLayer, d: &DefInfo, sk: &ShapeKey) -> R<Option<Swept>> {
    let key = format!("{}\0{}", d.name, key_text(sk));
    if let Some(hit) = l.sweep_memo(&key) {
        return Ok(hit);
    }
    let out = build_sweep_def(l, d, sk)?;
    l.set_sweep_memo(key, out.clone());
    Ok(out)
}

fn build_sweep_def(l: &RefLayer, d: &DefInfo, sk: &ShapeKey) -> R<Option<Swept>> {
    if d.rank == 0 {
        return Ok(None);
    }
    let Some(regs) = sweep_regions(l, d, sk)? else {
        return Ok(None);
    };
    let mut w = Walk {
        l,
        d,
        n: d.rank,
        axis: HashMap::new(),
        met: HashMap::new(),
        defs: Defs::new(l, BTreeSet::new()),
        classes: HashMap::new(),
    };
    for r in regs.iter().flatten() {
        w.scan_axes(r.value(), &r.env, r.out());
    }
    let mut row_envs: Vec<Bindings> = Vec::new();
    for (k, r) in regs.iter().enumerate() {
        let Some(r) = r else {
            row_envs.push(Bindings::new());
            continue;
        };
        let mut env = r.env.clone();
        for n in r.ranges() {
            env.remove(&n);
        }
        let rows: Bindings = r
            .out()
            .iter()
            .enumerate()
            .map(|(d, o)| (o.clone(), Expr::Variable(coord(d))))
            .collect();
        env.extend(rows.clone());
        if !r.is_empty() {
            let rkey = (k + 1).to_string();
            let cells = [r.cells.clone()];
            let ranges = r.ranges();
            // a filter that reads an index may keep the body from cells it
            // cannot be evaluated at
            let some = ranges.len() > r.out().len()
                || r.node().filter.as_ref().is_some_and(|f| {
                    let reads = free_variables(f);
                    ranges.iter().any(|n| reads.contains(n))
                });
            w.meet(r.value(), &env, &cells, ("", &rkey), some)?;
            if let Some(f) = &r.node().filter {
                w.meet(f, &env, &cells, ("", &rkey), true)?;
            }
        }
        row_envs.push(rows);
    }
    // callers before the definitions they reference, so that every reference
    // to a definition has been met when it is decided
    let mut deps: HashMap<String, HashSet<String>> = HashMap::new();
    let mut work: Vec<String> = w.met.keys().cloned().collect();
    while let Some(n) = work.pop() {
        if deps.contains_key(&n) {
            continue;
        }
        let mut rs = Vec::new();
        let x = l.def(&n)?;
        all_refs(&x.body, &mut rs);
        if x.rank == 0 {
            all_refs(&w.defs.split(&n)?.body, &mut rs);
        }
        work.extend(rs.iter().cloned());
        deps.insert(n, rs.into_iter().collect());
    }
    let mut callers: HashMap<String, HashSet<String>> =
        deps.keys().map(|n| (n.clone(), HashSet::new())).collect();
    for (n, ds) in &deps {
        for x in ds {
            callers
                .get_mut(x)
                .expect("closed over references")
                .insert(n.clone());
        }
    }
    // Only argument edges can point back in Kahn order. Record accepted
    // ones in deps. No unprocessed definition can reach the current one.
    let mut processed = HashSet::new();
    for n in kahn(&callers, &deps)? {
        processed.insert(n.clone());
        let Some(met) = w.met.get(&n).cloned() else {
            continue;
        };
        let s = l.def(&n)?;
        if !met.iter().any(|o| o.bad) {
            let (classes, shared) = w.classes(&met);
            // a value a stencil node reads more than once is one too
            let part = part_of(&n).is_some() && !l.is_source(&n);
            let mut rs = Vec::new();
            for o in &met {
                for (_, b) in ref_node(&o.r).into_iter().flat_map(sorted_bindings) {
                    all_refs(b, &mut rs);
                }
            }
            if (shared || part)
                && classes
                    .values()
                    .any(|ks| ks[0].at.iter().any(Option::is_none))
                && !loops(&n, &processed, &deps, &rs)
            {
                deps.get_mut(&n).unwrap().extend(rs);
                w.defs.nodes.insert(n.clone());
                let s = w.defs.read(&n)?;
                for (key, ks) in &classes {
                    for (i, k) in ks.iter().enumerate() {
                        let env = ref_node(&k.r)
                            .and_then(|m| m.bindings.clone())
                            .unwrap_or_default();
                        let rkey = format!("{} {key}", i + 1);
                        w.meet(&s.body, &env, &k.cells, (&n, &rkey), false)?;
                    }
                }
                w.classes.insert(n, classes);
                continue;
            }
        }
        for o in met {
            let env = ref_node(&o.r)
                .and_then(|m| m.bindings.clone())
                .unwrap_or_default();
            w.meet(&s.body, &env, &o.boxes, (&o.reader, &o.rkey), o.bad)?;
        }
    }
    if w.defs.nodes.is_empty() {
        return Ok(None);
    }
    write_sweep(w, sk, &regs, &row_envs).map(Some)
}

/// Can an argument of this candidate reach the candidate itself?
fn loops(
    n: &str,
    processed: &HashSet<String>,
    deps: &HashMap<String, HashSet<String>>,
    held: &[String],
) -> bool {
    let mut seen = HashSet::new();
    let mut todo: Vec<_> = held.iter().collect();
    while let Some(x) = todo.pop() {
        if x == n {
            return true;
        }
        if processed.contains(x) && seen.insert(x) {
            todo.extend(&deps[x]);
        }
    }
    false
}

/// What the definitions are written with: the walk, and per stencil node its
/// parameter and its array's dimensions.
struct Writer<'a> {
    w: Walk<'a>,
    par: HashMap<String, String>,
    dims: HashMap<String, Vec<usize>>,
}

/// A reader of stencil nodes: its index names, each `coordinate = index - s`,
/// and the cells it reads at.
struct Reader<'r> {
    s: &'r [i64],
    name: &'r dyn Fn(usize) -> String,
    cells: &'r [CellBox],
}

impl Writer<'_> {
    /// An expression over the coordinates, written for reader `r`.
    fn put(&mut self, e: &Expr, r: &Reader) -> R<Expr> {
        if coord_at(e).is_some() || !matches!(e, Expr::Operator(_)) {
            return Ok(shift(e, r.s, r.name));
        }
        let Some(n) = ref_node(e) else {
            return try_map(e, &mut |c| self.put(c, r));
        };
        if self.w.defs.nodes.contains(node_name(n)) {
            let (base, z) = self.w.based(e);
            let at = &r.cells[0];
            let k = self.w.classes[node_name(n)][&skey(&z)]
                .iter()
                .find(|k| {
                    k.cells.iter().any(|c| {
                        (0..self.w.n).all(|d| {
                            base[d].is_none_or(|b| c[d].0 <= at[d].0 + b && at[d].0 + b <= c[d].1)
                        })
                    })
                })
                .expect("the class part a reference was met in");
            let mut ix = vec![Expr::Variable(self.par[node_name(n)].clone())];
            for &d in &self.dims[node_name(n)] {
                ix.push(match k.at[d] {
                    None => shifted(&(r.name)(d), base[d].unwrap_or(0) + k.shift[d] + r.s[d]),
                    Some(a) => Expr::Integer(a + k.shift[d]),
                });
            }
            return Ok(op("index", ix));
        }
        let x = self.w.l.def(node_name(n))?;
        let args = n.bindings.clone().unwrap_or_default();
        self.put_ref(e, &x, &args, r)
    }

    /// A reference `e` to `x` (not read as a stencil node itself) at the
    /// arguments `args`: to its form at given stencil nodes when it reaches any.
    fn put_ref(&mut self, e: &Expr, x: &DefInfo, args: &Bindings, r: &Reader) -> R<Expr> {
        let l = self.w.l;
        let inner = reached(&mut self.w.defs, x)?;
        let out = try_map(e, &mut |c| self.put(c, r))?;
        if inner.is_empty() {
            return Ok(out);
        }
        let z = on_nodes(&mut self.w.defs, x)?;
        let mut b = ref_node(&out)
            .and_then(|m| m.bindings.clone())
            .unwrap_or_default();
        for (q, o) in on_params(x, inner.len()).into_iter().zip(inner.iter()) {
            let o = self
                .w
                .coords(&subst_names(o, args), one_box(r.cells))
                .expect("a stencil node's reference has placeable arguments");
            b.insert(q, self.put(&o, r)?);
        }
        Ok(bound_ref(l, &z, &b))
    }

    /// Region expression `e` (over the region's names, `env` its reading over
    /// the coordinates) with its stencil nodes read; whether it reads any.
    fn region(&mut self, e: &Expr, reg: &Region, env: &Bindings, changed: &mut bool) -> R<Expr> {
        let l = self.w.l;
        if let Some(n) = ref_node(e) {
            let x = l.def(node_name(n))?;
            if x.rank == 0
                && (self.w.defs.nodes.contains(&x.name)
                    || !reached(&mut self.w.defs, &x)?.is_empty())
            {
                *changed = true;
                let zero = vec![0; self.w.n];
                let out = reg.out().to_vec();
                let name = |d: usize| out.get(d).cloned().unwrap_or_else(|| coord(d));
                let r = Reader {
                    s: &zero,
                    name: &name,
                    cells: std::slice::from_ref(&reg.cells),
                };
                let y = self
                    .w
                    .coords(&subst_names(e, env), Some(&reg.cells))
                    .expect("a stencil node's reference has placeable arguments");
                let y = self.put(&y, &r)?;
                return Ok(if reg.is_faq() {
                    y
                } else {
                    at_cell(&y, &reg.cells)
                });
            }
        }
        try_map(e, &mut |c| self.region(c, reg, env, changed))
    }
}

pub(crate) fn interval_faq(idx: Vec<String>, cells: &[(i64, i64)], v: Expr) -> Expr {
    let ranges = idx
        .iter()
        .cloned()
        .zip(cells.iter().map(|&(lo, hi)| RangeSpec::Interval([lo, hi])))
        .collect();
    Expr::operator(ExpressionNode {
        op: "faq".to_string(),
        output_idx: Some(idx),
        ranges: Some(ranges),
        expr: Some(Box::new(v)),
        ..Default::default()
    })
}

fn write_sweep(
    mut w: Walk,
    sk: &ShapeKey,
    regs: &[Option<Region>],
    row_envs: &[Bindings],
) -> R<Swept> {
    let (l, d, rank) = (w.l, w.d, w.n);
    let tag = shape_tag(sk);
    let names: Vec<String> = w.defs.nodes.iter().cloned().collect();
    // clear of the regions' index names too: a node is read under them
    let mut clear = d.params.clone();
    clear.extend(regs.iter().flatten().flat_map(|r| index_names(&r.x)));
    let params = node_params(&clear, names.len());
    let par: HashMap<String, String> = names.iter().cloned().zip(params.iter().cloned()).collect();
    let mut dims = HashMap::new();
    let mut exts = HashMap::new();
    for n in &names {
        let (ds, ext) = w.place(&*l.def(n)?);
        dims.insert(n.clone(), ds);
        exts.insert(n.clone(), ext);
    }
    let allp: Vec<String> = d.params.iter().chain(&params).cloned().collect();
    let mut taken: HashSet<String> = allp.iter().cloned().collect();
    let idx: Vec<String> = (1..=rank)
        .map(|k| fresh(&mut taken, &format!("_i{k}"), "_"))
        .collect();
    let mut wr = Writer { w, par, dims };
    let mut nodes = Vec::new();
    for n in &names {
        let s = wr.w.defs.read(n)?;
        let ds = wr.dims[n].clone();
        // the cells of each value, equal values together
        let mut vals: IndexMap<String, (Expr, Vec<CellBox>)> = IndexMap::new();
        let classes: Vec<Class> = wr.w.classes[n].values().flatten().cloned().collect();
        for k in &classes {
            let sh: Vec<i64> = k.shift.iter().map(|x| -x).collect();
            let name = |d: usize| idx[d].clone();
            let r = Reader {
                s: &sh,
                name: &name,
                cells: &k.cells,
            };
            let args = ref_node(&k.r)
                .and_then(|m| m.bindings.clone())
                .unwrap_or_default();
            let v = wr.put_ref(&k.r, &s, &args, &r)?;
            let cells = k.cells.iter().map(|c| {
                let c = moved(c, &k.shift);
                ds.iter().map(|&d| c[d]).collect::<CellBox>()
            });
            vals.entry(skey(&v))
                .or_insert_with(|| (v, Vec::new()))
                .1
                .extend(cells);
        }
        let mut cut: Vec<(CellBox, &Expr)> = vals
            .values()
            .flat_map(|(v, cs)| disjoint(cs).into_iter().map(move |c| (c, v)))
            .collect();
        cut.sort_by(|a, b| a.0.cmp(&b.0));
        let ext = exts[n].clone();
        let whole: CellBox = ext.iter().map(|&x| (1, x)).collect();
        let faq = |c: &CellBox, v: &Expr| {
            interval_faq(ds.iter().map(|&d| idx[d].clone()).collect(), c, v.clone())
        };
        let body = if cut.len() == 1 && cut[0].0 == whole {
            faq(&whole, cut[0].1)
        } else {
            let mut boxes: Vec<CellBox> = cut.iter().map(|(c, _)| c.clone()).collect();
            let mut values: Vec<Expr> = cut.iter().map(|(c, v)| faq(c, v)).collect();
            if box_cells(&boxes) < ext.iter().product::<i64>() {
                boxes.insert(0, whole);
                values.insert(0, Expr::Number(0.0));
            }
            let regions = boxes
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|&(lo, hi)| [RegionBound::Int(lo), RegionBound::Int(hi)])
                        .collect()
                })
                .collect();
            Expr::operator(ExpressionNode {
                op: "makearray".to_string(),
                regions: Some(regions),
                values: Some(values),
                ..Default::default()
            })
        };
        let def = format!("{}.node_{n}@{tag}", d.name);
        let what = format!("{n} at the cells {} evaluates it", d.name);
        l.register_derived(&def, used_params(&body, &allp), body, &what)?;
        nodes.push(StencilNode {
            s: n.clone(),
            def,
            param: wr.par[n].clone(),
            ext,
        });
    }
    // D itself, its references to the nodes read
    let body = specialized(d, sk)?;
    let whole_array = matches!(&body, Expr::Operator(n) if n.op == "makearray");
    let vals = match &body {
        Expr::Operator(n) if whole_array => n.values.clone().unwrap_or_default(),
        _ => vec![body.clone()],
    };
    let mut out = Vec::new();
    for (k, v) in vals.into_iter().enumerate() {
        let Some(r) = regs[k].as_ref().filter(|r| !r.is_empty()) else {
            out.push(v);
            continue;
        };
        let mut changed = false;
        // D's parameter names for the region definition's, then the nodes read
        let y = if r.is_faq() {
            let mut env = r.env.clone();
            for n in r.ranges() {
                env.remove(&n);
            }
            let e = subst_names(r.value(), &env);
            let e = wr.region(&e, r, &row_envs[k], &mut changed)?;
            let mut n = r.node().clone();
            n.args.clear();
            n.expr = Some(Box::new(e));
            n.filter = n.filter.map(|f| Box::new(subst_names(&f, &env)));
            Expr::operator(n)
        } else {
            wr.region(r.value(), r, &row_envs[k], &mut changed)?
        };
        out.push(if !changed {
            v
        } else if r.is_faq() && is_ref(&v) {
            let name = format!("{}.swept{}@{tag}", d.name, k + 1);
            let inds = index_names(&y);
            let mut ps = used_params(&y, &allp);
            ps.retain(|p| !inds.contains(p));
            let what = format!("region {} of {} with its stencil nodes read", k + 1, d.name);
            l.register_derived(&name, ps.clone(), y, &what)?;
            l.ref_expr(&name, &ps)
        } else {
            y
        });
    }
    let swept = match &body {
        Expr::Operator(n) if whole_array => {
            let mut n = (**n).clone();
            n.values = Some(out);
            Expr::operator(n)
        }
        _ => out.remove(0),
    };
    let def = format!("{}.swept@{tag}", d.name);
    let what = format!("{} with its stencil nodes read", d.name);
    l.register_derived(&def, used_params(&swept, &allp), swept, &what)?;
    Ok(Swept { def, nodes })
}

// ── names ───────────────────────────────────────────────────────────────────

/// `<D>.swept@<shape>`, `<D>.swept<k>@<shape>` or `<D>.node_<S>@<shape>`:
/// (D, shape), as stencil_nodes.jl's
/// `_SWEEP_NAME` regex reads it (the rightmost that parses).
fn sweep_name(name: &str) -> Option<(&str, &str)> {
    let mut end = name.len();
    while let Some(i) = name[..end].rfind('.') {
        end = i;
        let rest = &name[i + 1..];
        if i == 0 {
            break;
        }
        if let Some(t) = rest.strip_prefix("swept") {
            let t = t.trim_start_matches(|c: char| c.is_ascii_digit());
            if let Some(tag) = t.strip_prefix('@') {
                return Some((&name[..i], tag));
            }
        }
        if let Some(t) = rest.strip_prefix("node_") {
            if let Some(at) = t.rfind('@').filter(|&a| a > 0) {
                return Some((&name[..i], &t[at + 1..]));
            }
        }
    }
    None
}

/// Whether `name` is a stencil node's array or an array read through them.
pub(crate) fn is_stored_node(name: &str) -> bool {
    sweep_name(name).is_some()
}

/// The definition a use node is named after (§9.1): D for `D.swept@<shape>`.
pub(crate) fn written_name(name: &str) -> &str {
    match name.rfind(".swept@") {
        Some(i) if i > 0 => &name[..i],
        _ => name,
    }
}

/// Write the definition a stencil-node name denotes again from the name
/// alone; whether `name` is one.
pub(crate) fn stencil_def(l: &RefLayer, name: &str) -> R<bool> {
    if let Some(i) = name.rfind(".on@").filter(|&i| i > 0 && i + 4 < name.len()) {
        let nodes: BTreeSet<String> = name[i + 4..].split(',').map(String::from).collect();
        let x = &name[..i];
        let split = nodes
            .iter()
            .any(|n| n.starts_with(x) && n[x.len()..].starts_with(".part"));
        let mut w = Defs::new(l, nodes);
        let x = if split { w.split(x)? } else { l.def(x)? };
        on_nodes(&mut w, &x)?;
        return Ok(true);
    }
    if let Some(s) = part_of(name) {
        name_parts(l, l.def(s)?)?;
        return Ok(l.written(name).is_some());
    }
    let Some((base, tag)) = sweep_name(name) else {
        return Ok(false);
    };
    let d = l.def(base)?;
    let sk = parse_shape_tag(&d, tag, name)?;
    sweep_def(l, &d, &sk)?;
    Ok(true)
}

// ── the system written through its stencil nodes (§9.3) ─────────────────────

/// `e` with each reference of `map` (by canonical JSON) replaced, outside
/// every reference's bindings; one read cell by cell as `cell` has it, when it
/// does.
fn replace_refs(e: &Expr, map: &HashMap<String, Expr>, cell: &HashMap<String, Expr>) -> Expr {
    if is_ref(e) {
        return map.get(&skey(e)).cloned().unwrap_or_else(|| e.clone());
    }
    if let Expr::Operator(n) = e {
        if let Some(a) = n.args.first().filter(|a| n.op == "index" && is_ref(a)) {
            if let Some(v) = cell.get(&skey(a)) {
                let mut ix = vec![v.clone()];
                ix.extend(n.args[1..].iter().map(|c| replace_refs(c, map, cell)));
                return op("index", ix);
            }
        }
    }
    map_children_shared(e, &mut |c| replace_refs(c, map, cell))
}

pub(crate) fn is_ic(eq: &Equation) -> bool {
    matches!(&eq.lhs, Expr::Operator(n) if n.op == "ic")
}

/// The names that depend on a target through the observed, the targets
/// included.
pub(crate) fn active_names<'n>(
    targets: &'n [String],
    obs: &'n HashMap<String, Expr>,
) -> HashSet<&'n str> {
    let mut active: HashSet<&str> = targets.iter().map(String::as_str).collect();
    let mut readers: HashMap<String, Vec<&str>> = HashMap::new();
    for (o, e) in obs {
        for name in free_variables(e) {
            readers.entry(name).or_default().push(o);
        }
    }
    let mut work: Vec<_> = active.iter().copied().collect();
    while let Some(name) = work.pop() {
        if let Some(names) = readers.remove(name) {
            work.extend(names.into_iter().filter(|&o| active.insert(o)));
        }
    }
    active
}

/// `sv` with each array reference that has stencil nodes (§3.6) and may be a
/// use node (§9.1) written through them: one observed per stencil node, and
/// the reference that of the swept definition reading them, itself one more
/// observed when an equation reads it cell by cell (so that an equation
/// reading several is not cut at the boundary pieces of all of them
/// together). `None` when there is none.
pub(crate) fn stencil_view<'a>(
    sv: &SysView<'a>,
    wrt: Wrt,
    targets: &[String],
    obs: &HashMap<String, Expr>,
    ctx: &Ctx,
) -> R<Option<SysView<'a>>> {
    let Some(l) = &sv.refs else {
        return Ok(None);
    };
    let active = active_names(targets, obs);
    let targets: HashSet<&str> = targets.iter().map(String::as_str).collect();
    with_layer(&sv.refs, || {
        // each such reference, by its definition and canonical JSON, and the
        // component of the first equation reading it
        let mut found: BTreeMap<(String, String), (Expr, Swept, String)> = BTreeMap::new();
        for eq in sv.equations.iter().filter(|eq| !is_ic(eq)) {
            for r in use_candidates(l, &eq.rhs)? {
                let name = ref_node(&r).map(node_name).unwrap_or("").to_string();
                let key = (name, skey(&r));
                if found.contains_key(&key) {
                    continue;
                }
                let Some(w) = stencil_use(l, &r, ctx, &active, &targets, wrt)? else {
                    continue;
                };
                let lhs = ser_expr(&eq.lhs);
                let scope = lhs_subject(&lhs)
                    .and_then(|s| s.rfind('.').map(|i| s[..=i].to_string()))
                    .unwrap_or_default();
                found.insert(key, (r, w, scope));
            }
        }
        if found.is_empty() {
            return Ok(None);
        }
        let mut variables = sv.variables.clone();
        let mut index_sets = sv.index_sets.clone();
        let mut taken: HashSet<String> = variables.keys().cloned().collect();
        taken.extend(index_sets.keys().cloned());
        let mut celled = HashSet::new();
        for eq in sv.equations.iter().filter(|eq| !is_ic(eq)) {
            read_by_cell(&eq.rhs, &mut celled);
        }
        let (mut repl, mut cell) = (HashMap::new(), HashMap::new());
        let mut count: HashMap<String, usize> = HashMap::new();
        let mut extra = Vec::new();
        for ((dn, key), (r, w, scope)) in found {
            let c = count.entry(dn.clone()).or_insert(0);
            *c += 1;
            let mut b = ref_node(&r)
                .and_then(|m| m.bindings.clone())
                .unwrap_or_default();
            for x in &w.nodes {
                let local = format!("{dn}_node{c}_{}", x.s).replace('.', "_");
                let nm = fresh(&mut taken, &format!("{scope}{local}"), "_");
                variables.insert(nm.clone(), declared(&mut index_sets, &x.ext)?);
                b.insert(x.param.clone(), Expr::Variable(nm));
            }
            let mut store = |lhs: Expr, rhs: Expr| {
                let mut eq: Equation = sv.equations[0].clone();
                (eq.lhs, eq.rhs, eq.comment) = (lhs, rhs, None);
                extra.push(eq);
            };
            for x in &w.nodes {
                store(b[&x.param].clone(), bound_ref(l, &*l.def(&x.def)?, &b));
            }
            let at = bound_ref(l, &*l.def(&w.def)?, &b);
            if celled.contains(&key) {
                let local = format!("{dn}_value{c}").replace('.', "_");
                let nm = fresh(&mut taken, &format!("{scope}{local}"), "_");
                let empty = Bindings::new();
                let bs = ref_node(&r).and_then(|m| m.bindings.as_ref());
                let (ext, _) = l.ref_extents(&*l.def(&dn)?, bs.unwrap_or(&empty), ctx)?;
                variables.insert(nm.clone(), declared(&mut index_sets, &ext)?);
                let read = Expr::Variable(nm);
                store(read.clone(), at.clone());
                cell.insert(key.clone(), read);
            }
            repl.insert(key, at);
        }
        let mut equations: Vec<Equation> = sv.equations.to_vec();
        for eq in equations.iter_mut().filter(|eq| !is_ic(eq)) {
            eq.rhs = replace_refs(&eq.rhs, &repl, &cell);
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

/// The references `e` reads cell by cell, outside every reference's bindings.
fn read_by_cell(e: &Expr, out: &mut HashSet<String>) {
    let Expr::Operator(n) = e else { return };
    if is_ref(e) {
        return;
    }
    if let Some(a) = n.args.first().filter(|a| n.op == "index" && is_ref(a)) {
        out.insert(skey(a));
    }
    for c in children(n) {
        read_by_cell(c, out);
    }
}

/// The declaration of an observed of extents `ext`, its axes' index sets
/// added to `index_sets`.
pub(crate) fn declared<'a>(
    index_sets: &mut IndexMap<String, IndexSet>,
    ext: &[i64],
) -> R<Cow<'a, ModelVariable>> {
    let mut shape = Vec::new();
    for &n in ext {
        let ax = jcax_name(|a| index_sets.get(a).is_some_and(|s| s.size != Some(n)), n);
        if !index_sets.contains_key(&ax) {
            let set = serde_json::from_value(json!({"kind": "interval", "size": n}));
            index_sets.insert(ax.clone(), set.map_err(undeclared)?);
        }
        shape.push(ax);
    }
    let var = serde_json::from_value(json!({"type": "unknown", "shape": shape}));
    Ok(Cow::Owned(var.map_err(undeclared)?))
}

fn undeclared(e: serde_json::Error) -> BandError {
    BandError(format!("a stencil node's declaration: {e}"))
}

/// The stencil nodes of reference `r`, or `None` when it has none or cannot
/// be a use node whatever its adjoint definitions (§9.1).
fn stencil_use(
    l: &RefLayer,
    r: &Expr,
    ctx: &Ctx,
    active: &HashSet<&str>,
    targets: &HashSet<&str>,
    wrt: Wrt,
) -> R<Option<Swept>> {
    let Some(n) = ref_node(r) else {
        return Ok(None);
    };
    let d = l.def(node_name(n))?;
    let empty = Bindings::new();
    let bs = n.bindings.as_ref().unwrap_or(&empty);
    let mut some = false;
    for p in &d.params {
        let Some(b) = bs.get(p) else { continue };
        if !free_variables(b)
            .iter()
            .any(|x| active.contains(x.as_str()))
        {
            continue;
        }
        let Expr::Variable(c) = b else {
            return Ok(None);
        };
        if (d.structural.contains(p) && !d.value.contains(p) && !d.array.contains(p))
            || (wrt == Wrt::Forcing && targets.contains(c.as_str()))
        {
            return Ok(None);
        }
        some = true;
    }
    if !some {
        return Ok(None);
    }
    let sk = l.shapekey(&d, bs, ctx)?;
    let (_, org) = l.ref_extents(&d, bs, ctx)?;
    if org.iter().any(|&o| o != 1) {
        return Ok(None);
    }
    sweep_def(l, &d, &sk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycles_only_need_the_processed_prefix() {
        // Leave the suffix out of deps so following it fails the test.
        let deps = HashMap::from([
            ("a".into(), HashSet::from(["b".into()])),
            ("b".into(), HashSet::from(["c".into()])),
        ]);
        let processed = HashSet::from(["a".into(), "b".into()]);
        assert!(!loops("b", &processed, &deps, &[]));
        assert!(!loops("b", &processed, &deps, &["c".into()]));
        assert!(loops("b", &processed, &deps, &["a".into()]));
    }

    #[test]
    fn index_names_across_a_sum_of_arrays() {
        let mut sum = Expr::Variable("v".into());
        let mut names = HashSet::new();
        for i in 0..64 {
            let mut array = op("faq", vec![]);
            let name = format!("i{i}");
            array.node_mut().unwrap().output_idx = Some(vec![name.clone()]);
            names.insert(name);
            sum = op("+", vec![sum, array]);
        }
        assert_eq!(index_names(&sum), names);
    }
}

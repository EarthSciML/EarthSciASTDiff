//! Product documents (the reference's products.jl; spec §9): derived ESM
//! documents whose right-hand side, evaluated once by an unmodified
//! EarthSciAST evaluator, yields `J v`, `Jᵀ λ` or the §4.4 second-order
//! contraction. Like the evaluation document ([`crate::evaluation_document`])
//! they are ASTs only: this crate evaluates nothing at run time. The one
//! numeric step is §9.1's build-time decision of which points read a column
//! inside its extent, over closed column indices. Byte-gated by the
//! `*.{jvp,vjp,hvp,hvp-sym}.evaldoc.json` goldens.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};

use earthsci_ast::{free_variables, Expr, ExpressionNode};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::adjoint_refs::{
    adjoint_term, rename_uses, use_covers, use_demotions, use_landing, use_names,
    use_support_terms, uses_closure, uses_ctx, uses_direct_row, uses_orders, uses_reads, Landing,
    UseNode, Uses,
};
use crate::bands::{merge_bands, normalize_band, Band, BandError, Ctx};
use crate::branches::SimpMemo;
use crate::clip::{index_bounds, index_box, RIdx};
use crate::emit::{
    axis_name, base_document, finish_derived, hoist, zero_source_derivatives, zeros,
};
use crate::eval_cse::Defs;
use crate::helpers::{op, ser_expr, OccIndex};
use crate::jacobian::{
    check_closed_columns, declared_scalars, extended_pass, intern_entries, jacobian_columns,
    targets, unsupported_derivative, JacEntry, Wrt,
};
use crate::operator_refs::{holds_guard, with_layer};
use crate::points::{all_points, eval_guard};
use crate::recurrence::{
    active, adjoint_sweep, forward_sweep, recurrences, reversed_read, ExtendedBands, Recurrence,
};
use crate::second_order::{axis_pair, check_closed_col2, coef_bands, JacEntry2};
use crate::steps::{steps_direct, steps_direct_row, steps_setup, Steps};
use crate::system::{ctx_of, is_derivative, lhs_state, observed_defs, view_states, SysView};

type R<T> = Result<T, BandError>;

/// One input or output map of a product document: each variable (a state,
/// a column variable, or `"t"`) to the document variable that carries it.
pub type IoMap = IndexMap<String, String>;

/// The options of a product document.
#[derive(Clone, Debug)]
pub struct ProductOptions<'a> {
    /// The forcing set (`None` infers it).
    pub forcing: Option<&'a [String]>,
    /// Hoist repeated coefficient subtrees into observed
    /// ([`crate::hoist_observed`]).
    pub cse: bool,
    /// The smallest subtree (in nodes) hoisted.
    pub cse_min_nodes: usize,
}

impl Default for ProductOptions<'_> {
    fn default() -> Self {
        ProductOptions {
            forcing: None,
            cse: true,
            cse_min_nodes: 12,
        }
    }
}

/// The inputs and outputs of a `JvpEval` document: `v` maps each column
/// variable to its direction input, `jvp` each state to its output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JvpIo {
    pub model: String,
    pub v: IoMap,
    pub jvp: IoMap,
}

/// The inputs and outputs of a `VjpEval` document: `lam` maps each state to
/// its cotangent input, `vjp` each column variable to its output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VjpIo {
    pub model: String,
    pub lam: IoMap,
    pub vjp: IoMap,
}

/// The inputs and outputs of an `HvpEval` / `HvpEvalSymmetric` document:
/// `mu[i]` / `w[i]` map each state (each first-axis column variable; `"t"`
/// on a time pair) to stage `i`'s inputs, `hvp` each second-axis column
/// variable to its output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HvpIo {
    pub model: String,
    pub mu: Vec<IoMap>,
    pub w: Vec<IoMap>,
    pub hvp: IoMap,
}

/// The second-order contraction's form (spec §9.4): `Contract` scatters by
/// the second column, `Symmetric` (a `(states, states)` pair only) by the
/// first. Both give the same `g`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HvpForm {
    Contract,
    Symmetric,
}

pub(crate) fn sop(o: &str, args: Vec<Value>) -> Value {
    json!({"op": o, "args": args})
}

/// `index(v, idx…)`, or the bare name for a scalar read.
pub(crate) fn sread(v: &str, idx: Vec<Value>) -> Value {
    if idx.is_empty() {
        return json!(v);
    }
    let mut args = vec![json!(v)];
    args.extend(idx);
    sop("index", args)
}

/// An n-ary `op` (`+` or `*`) over terms, flat and in the order given:
/// esm-spec evaluates it as the left fold over `args`, so the association is
/// fixed (§9.1). One term is itself; there is no fold of no term.
pub(crate) fn sfold(o: &str, mut xs: Vec<Value>) -> Value {
    assert!(!xs.is_empty(), "a fold over at least one term");
    if xs.len() == 1 {
        xs.pop().expect("one term")
    } else {
        sop(o, xs)
    }
}

fn sand(mut cs: Vec<Value>) -> Value {
    if cs.len() == 1 {
        return cs.pop().unwrap();
    }
    sop("and", cs)
}

fn ser_all(es: &[Expr]) -> Vec<Value> {
    es.iter().map(ser_expr).collect()
}

/// The first of `base`, `base_`, `base__`, … not in `taken`, then taken,
/// with every `.` of `base` made `_`: a flattened system's column
/// `SimpleOzone.O3` gives the input `_v_SimpleOzone_O3`, an unscoped name of
/// the derived model, which a dotted name would not be (§8.1, §9.1).
fn fresh(taken: &mut HashSet<String>, base: &str) -> String {
    let mut nm = base.replace('.', "_");
    while taken.contains(&nm) {
        nm.push('_');
    }
    taken.insert(nm.clone());
    nm
}

/// [`fresh`] clear of `local` too, which is left untouched: the document's
/// names stay in `taken` and an entry's own in `local`, so a per-entry
/// freshening never copies the document-wide set.
fn fresh2(taken: &HashSet<String>, local: &mut HashSet<String>, base: &str) -> String {
    let mut nm = base.to_string();
    while taken.contains(&nm) || local.contains(&nm) {
        nm.push('_');
    }
    local.insert(nm.clone());
    nm
}

/// Every name of a derived document (§9.1): the variable and index-set
/// names, every `ranges` key, and every string its equations hold other
/// than an `op`.
fn doc_names(doc: &Map<String, Value>, model: &Map<String, Value>) -> HashSet<String> {
    fn collect(s: &mut HashSet<String>, x: &Value) {
        match x {
            Value::String(t) => {
                s.insert(t.clone());
            }
            Value::Array(a) => a.iter().for_each(|v| collect(s, v)),
            Value::Object(m) => {
                for (k, v) in m {
                    if k == "op" {
                        continue;
                    }
                    if k == "ranges" {
                        if let Value::Object(r) = v {
                            s.extend(r.keys().cloned());
                        }
                    }
                    collect(s, v);
                }
            }
            _ => {}
        }
    }
    let mut taken: HashSet<String> = HashSet::new();
    if let Some(Value::Object(isets)) = doc.get("index_sets") {
        taken.extend(isets.keys().cloned());
    }
    if let Some(Value::Object(vars)) = model.get("variables") {
        taken.extend(vars.keys().cloned());
    }
    if let Some(eqs) = model.get("equations") {
        collect(&mut taken, eqs);
    }
    taken
}

/// The column variables of one first-order axis, in canonical order (§9.1).
fn column_vars(sv: &SysView, wrt: Wrt, forcing: Option<&[String]>) -> R<Vec<String>> {
    Ok(match wrt {
        Wrt::Time => vec!["t".into()],
        Wrt::States => view_states(sv, &observed_defs(sv)?),
        _ => jacobian_columns(sv, wrt, forcing)?
            .into_iter()
            .map(|(n, _)| n)
            .collect(),
    })
}

/// The document variable carrying `v` in `names`: an entry whose row or
/// column variable the axis does not hold (an observed the band calculus
/// took for a state, say) is refused.
fn io_name<'m>(names: &'m IoMap, v: &str) -> R<&'m str> {
    names.get(v).map(String::as_str).ok_or_else(|| {
        BandError(format!(
            "`{v}` names no state or column variable of the product document's axis"
        ))
    })
}

/// Refuse entries whose column variable `col` is not on the document's axis
/// (`cols`, from `wrt` and `opts.forcing`): the caller built the entries
/// under another forcing set. Checked before any term is built, so the
/// mismatch is named rather than met late in [`io_name`].
fn check_columns<'e>(cols: &IoMap, used: impl IntoIterator<Item = &'e str>, wrt: Wrt) -> R<()> {
    for c in used {
        if !cols.contains_key(c) {
            return Err(BandError(format!(
                "an entry reads `{c}`, which is no column variable of the {} axis the product \
                 document was asked for; build the entries and the document with the same \
                 forcing set (`ProductOptions::forcing`)",
                wrt.as_str()
            )));
        }
    }
    Ok(())
}

fn shape_of(ctx: &Ctx, v: &str) -> Vec<i64> {
    ctx.shapes.get(v).cloned().unwrap_or_default()
}

/// The derived document under construction: the document's top level and
/// its one model.
struct Doc<'s, 'a> {
    sv: &'s SysView<'a>,
    ctx: Ctx,
    doc: Map<String, Value>,
    model: Map<String, Value>,
}

impl Doc<'_, '_> {
    /// Declare an input or output of the product document: an unknown shaped
    /// like `like` (`"t"`: a scalar) with default 0 and the equation
    /// `D(name) = rhs`, `None` meaning zero.
    fn declare(&mut self, name: &str, like: &str, rhs: Option<Value>) {
        let shape = shape_of(&self.ctx, like);
        let mut d = Map::new();
        d.insert("type".into(), json!("unknown"));
        d.insert("default".into(), json!(0.0));
        if !shape.is_empty() {
            d.insert(
                "shape".into(),
                json!(self.sv.variables[like].shape.as_deref().unwrap_or(&[])),
            );
        }
        if let Some(Value::Object(vars)) = self.model.get_mut("variables") {
            vars.insert(name.into(), Value::Object(d));
        }
        let rhs = rhs.unwrap_or_else(|| zeros(&shape));
        if let Some(Value::Array(eqs)) = self.model.get_mut("equations") {
            eqs.push(json!({"lhs": {"op": "D", "args": [name], "wrt": "t"}, "rhs": rhs}));
        }
    }

    /// Declare an intermediate of the product document (§9.7): an observed
    /// unknown shaped like recurrence `like`, defined by `name ~ rhs`.
    fn observe(&mut self, name: &str, like: &str, rhs: Value) {
        let shape = self.sv.variables[like].shape.clone().unwrap_or_default();
        if let Some(Value::Object(vars)) = self.model.get_mut("variables") {
            vars.insert(name.into(), json!({"type": "unknown", "shape": shape}));
        }
        if let Some(Value::Array(eqs)) = self.model.get_mut("equations") {
            eqs.push(json!({"lhs": name, "rhs": rhs}));
        }
    }

    /// Declare a node's tangent or cotangent (§9.1): an observed `{"type":
    /// "unknown"}` with observed `o`'s declared shape when it has one, else,
    /// when its extents (read off its definition) are not scalar, the
    /// `jcax<size>` axis index sets of those extents (§8.1's naming rule,
    /// added to the document's index sets as the hoisted observed's are),
    /// defined by a bare-LHS equation.
    fn node(&mut self, name: &str, o: &str, rhs: Value) {
        let mut d = Map::new();
        d.insert("type".into(), json!("unknown"));
        match self.sv.variables.get(o).and_then(|v| v.shape.as_ref()) {
            Some(shp) if !shp.is_empty() => {
                d.insert("shape".into(), json!(shp));
            }
            _ => {
                let ext = shape_of(&self.ctx, o);
                if !ext.is_empty() {
                    let isets = self
                        .doc
                        .entry("index_sets")
                        .or_insert_with(|| Value::Object(Map::new()));
                    let Value::Object(isets) = isets else {
                        unreachable!("index_sets is an object")
                    };
                    let names: Vec<Value> =
                        ext.iter().map(|n| json!(axis_name(isets, *n))).collect();
                    d.insert("shape".into(), Value::Array(names));
                }
            }
        }
        if let Some(Value::Object(vars)) = self.model.get_mut("variables") {
            vars.insert(name.into(), Value::Object(d));
        }
        if let Some(Value::Array(eqs)) = self.model.get_mut("equations") {
            eqs.push(json!({"lhs": name, "rhs": rhs}));
        }
    }

    /// Each output's equation: the left fold of its entries' terms (§9.1).
    /// `owner[k]` is the output variable entry `k` lands in.
    fn outputs(
        &mut self,
        outs: &IoMap,
        owner: &[&str],
        term: impl FnMut(usize, &Ctx) -> R<Option<Value>>,
    ) -> R<()> {
        let at: Vec<(usize, &str)> = owner.iter().copied().enumerate().collect();
        self.outputs_at(outs, &at, term)
    }

    /// [`Doc::outputs`] over the pairs `(k, the output variable entry k
    /// lands in)`, entries `k` not listed landing in none.
    fn outputs_at(
        &mut self,
        outs: &IoMap,
        owner: &[(usize, &str)],
        term: impl FnMut(usize, &Ctx) -> R<Option<Value>>,
    ) -> R<()> {
        self.outputs_extra(outs, owner, term, |_| Ok(Vec::new()))
    }

    /// [`Doc::outputs_at`] with `extra(c)` the terms after the entries' (a
    /// use node's adjoint terms, §9.3).
    fn outputs_extra(
        &mut self,
        outs: &IoMap,
        owner: &[(usize, &str)],
        mut term: impl FnMut(usize, &Ctx) -> R<Option<Value>>,
        mut extra: impl FnMut(&str) -> R<Vec<Value>>,
    ) -> R<()> {
        // each output's entries, in entry order: one pass, not one per output
        let mut by_owner: IndexMap<&str, Vec<usize>> = IndexMap::new();
        for &(k, o) in owner {
            by_owner.entry(o).or_default().push(k);
        }
        for (c, nm) in outs {
            let mut terms = Vec::new();
            for &k in by_owner.get(c.as_str()).map_or(&[][..], Vec::as_slice) {
                if let Some(t) = term(k, &self.ctx)? {
                    terms.push(t);
                }
            }
            terms.extend(extra(c)?);
            let rhs = (!terms.is_empty()).then(|| sfold("+", terms));
            self.declare(nm, c, rhs);
        }
        Ok(())
    }

    fn finish(mut self, name: &str) -> R<Value> {
        finish_derived(&mut self.doc, self.model, self.sv, name)?;
        Ok(Value::Object(self.doc))
    }
}

/// Base of every product document (§9.1): the evaluation document's base,
/// with the observed kept that the coefficients, column indices and `where`
/// guards read, and the coefficients optionally hoisted. Returns the
/// document, the coefficients and the hoisted observed's definitions.
///
/// `ctx` is the band context of the terms (a product pass's, with its column
/// observed's extents; the view's when `None`). `support_bands` lists
/// the bands with support tests in a direct pass. `None` selects the
/// composed path, where coefficients may read intermediates and companions.
fn product_base<'s, 'a>(
    sv: &'s SysView<'a>,
    name: &str,
    bands: &[&Band],
    opts: &ProductOptions,
    ctx: Option<Ctx>,
    support_bands: Option<&[&Band]>,
) -> R<(Doc<'s, 'a>, Vec<Expr>, Defs)> {
    product_base_reads(sv, name, bands, opts, ctx, support_bands, &[])
}

/// [`product_base`] keeping the observed `reads` read too (the arguments of
/// a use node's adjoint terms, adjoint_refs.rs).
fn product_base_reads<'s, 'a>(
    sv: &'s SysView<'a>,
    name: &str,
    bands: &[&Band],
    opts: &ProductOptions,
    ctx: Option<Ctx>,
    support_bands: Option<&[&Band]>,
    reads: &[Expr],
) -> R<(Doc<'s, 'a>, Vec<Expr>, Defs)> {
    let (mut doc, mut model) = base_document(sv, name);
    let ctx = match ctx {
        Some(c) => c,
        None => ctx_of(sv)?,
    };
    let mut roots: Vec<&Expr> = reads.iter().collect();
    for b in bands {
        roots.push(&b.coef);
        roots.extend(&b.cidx);
        roots.extend(&b.guard);
    }
    let comps = if support_bands.is_none() {
        crate::steps::intermediates(sv, bands, opts.forcing)?
    } else {
        Vec::new()
    };
    roots.extend(comps.iter().map(|(_, _, d, _)| d));
    zero_source_derivatives(&mut model, sv, &ctx, &roots)?;
    crate::companions::add_companions(&mut model, sv, &comps);
    let mut conditions = Vec::new();
    if opts.cse {
        let defs = Defs::new();
        for b in support_bands.unwrap_or_default() {
            if let Some(mask) = coefficient_support_expr(&b.coef, &b.coef, &defs) {
                support_conditions(&mut conditions, &mask);
            }
        }
    }
    let (coefs, defs) = hoist(
        &mut doc,
        &mut model,
        sv,
        bands,
        opts.cse,
        opts.cse_min_nodes,
        support_bands.map(|_| conditions.as_slice()),
    );
    Ok((
        Doc {
            sv,
            ctx,
            doc,
            model,
        },
        coefs,
        defs,
    ))
}

/// The point walk of `b` reading `ci`, under `guard`: the band's index
/// structure only, so a large coefficient is never copied.
fn walk_band(b: &Band, ci: &[Expr], guard: Option<Expr>) -> Band {
    Band {
        rows: b.rows.clone(),
        ridx: b.ridx.clone(),
        cidx: ci.to_vec(),
        coef: Expr::Integer(0),
        contracted: b.contracted.clone(),
        guard,
        join: None,
    }
}

/// Whether `e` reads only the band's index names.
fn index_only(e: &Expr, bx: &HashMap<String, (i64, i64)>) -> bool {
    free_variables(e).iter().all(|n| bx.contains_key(n))
}

/// Whether every point of `b` reads `ci` inside `shape`; `None` when that has
/// no build-time answer: an index not closed (a gather through a table that
/// is not `const`), or a `where` guard not closed that a point outside the
/// extent depends on. Decided from the indices' bounds where they settle it
/// (§9.1's affine breakpoints), by walking the band's points otherwise. An
/// evaluation failure of that walk is an error, never taken for "not
/// closed".
fn in_extent(b: &Band, ci: &[Expr], shape: &[i64]) -> R<Option<bool>> {
    if ci.is_empty() {
        return Ok(Some(true));
    }
    if ci.len() > shape.len() {
        return Ok(None);
    }
    let bx = index_box(b);
    if bx.values().any(|(lo, hi)| lo > hi) {
        return Ok(Some(true)); // no points
    }
    if !ci.iter().all(|e| index_only(e, &bx)) {
        return Ok(None);
    }
    let bounds: Option<Vec<_>> = ci.iter().map(|e| index_bounds(e, &bx)).collect();
    if let Some(bounds) = bounds {
        if bounds
            .iter()
            .zip(shape)
            .all(|((lo, hi, _, _), n)| 1 <= *lo && hi <= n)
        {
            return Ok(Some(true));
        }
        // a corner outside the extent is a point of the band unless a guard
        // may drop it
        if b.guard.is_none() && bounds.iter().all(|x| x.2) {
            return Ok(Some(false));
        }
    }
    let mut inside = |_: &[i64], _: &[i64], _: &HashMap<String, i64>, c: &[i64]| {
        Ok(c.iter().zip(shape).all(|(x, n)| 1 <= *x && x <= n))
    };
    if let Some(g) = &b.guard {
        if !index_only(g, &bx) {
            // a guard not closed cannot drop a point: only an all-inside
            // box decides
            let all = all_points(&walk_band(b, ci, None), &mut inside)?;
            return Ok(all.then_some(true));
        }
    }
    Ok(Some(all_points(
        &walk_band(b, ci, b.guard.clone()),
        &mut inside,
    )?))
}

/// Refuse a read of `v` with more indices than its shape has dimensions.
fn check_rank(v: &str, ci: &[Expr], shape: &[i64]) -> R<()> {
    if ci.len() > shape.len() {
        return Err(BandError(format!(
            "a band reads `{v}` with {} indices, but it has {} dimensions",
            ci.len(),
            shape.len()
        )));
    }
    Ok(())
}

/// The forcing axis has no ghost read (§9.1): a point outside its buffer is
/// refused rather than dropped.
fn forcing_ghost(v: &str, ok: Option<bool>) -> BandError {
    let why = if ok.is_none() {
        " or where that is not decidable at build time (an index or `where` guard not closed)"
    } else {
        ""
    };
    BandError(format!(
        "a point of a band reads forcing buffer `{v}` outside its extent{why}; a product \
         document would drop it (esm-jacobian-spec.md §9.1)"
    ))
}

/// An extra conjunct of a filter, with the index names it reads.
type Conj = (Value, HashSet<String>);

/// §9.1's ghost rule for a read of column variable `v` at `ci` on axis
/// `wrt`: whether a point may read outside `v`'s extent, so the read must
/// be filtered by the in-extent conjuncts `1 <= ci_d <= shape_d`. A ghost
/// read on the forcing axis is refused.
fn needs_ghost(b: &Band, v: &str, ci: &[Expr], shape: &[i64], wrt: Wrt) -> R<bool> {
    check_rank(v, ci, shape)?;
    let ok = in_extent(b, ci, shape)?;
    if ok == Some(true) {
        return Ok(false);
    }
    if wrt == Wrt::Forcing {
        return Err(forcing_ghost(v, ok));
    }
    Ok(true)
}

/// The in-extent conjuncts of [`needs_ghost`], none when every point is in
/// extent (the region split then leaves the box whole).
fn ghost_conjuncts(b: &Band, v: &str, ci: &[Expr], shape: &[i64], wrt: Wrt) -> R<Vec<Conj>> {
    if !needs_ghost(b, v, ci, shape, wrt)? {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (e, n) in ci.iter().zip(shape) {
        let ns = free_variables(e);
        out.push((sop("<=", vec![json!(1), ser_expr(e)]), ns.clone()));
        out.push((sop("<=", vec![ser_expr(e), json!(n)]), ns));
    }
    Ok(out)
}

/// A band with no index names has one point (none when its closed `where`
/// fails), and §9.2 has its column indices closed: whether that point exists
/// and reads `v` inside its extent. A ghost is dropped, except on the
/// forcing axis, where it is refused. Decided from the literal indices.
fn point_in_extent(b: &Band, v: &str, ci: &[Expr], shape: &[i64], wrt: Wrt) -> R<bool> {
    check_rank(v, ci, shape)?;
    if !ci.iter().all(|e| free_variables(e).is_empty()) {
        return Err(BandError(format!(
            "a band with no index names reads `{v}` at an index not closed at build time \
             (esm-jacobian-spec.md §9.2)"
        )));
    }
    if !closed_point(b)? {
        return Ok(false);
    }
    let ok = in_extent(&walk_band(b, ci, None), ci, shape)? == Some(true);
    if !ok && wrt == Wrt::Forcing {
        return Err(forcing_ghost(v, Some(false)));
    }
    Ok(ok)
}

pub(crate) fn row_names(b: &Band) -> HashSet<String> {
    b.ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(s) => Some(s.clone()),
            RIdx::Fixed(_) => None,
        })
        .collect()
}

fn has_names(b: &Band) -> bool {
    b.ridx.iter().any(|r| matches!(r, RIdx::Name(_))) || !b.contracted.is_empty()
}

fn where_conj(b: &Band) -> Vec<Conj> {
    b.guard
        .iter()
        .map(|g| (ser_expr(g), free_variables(g)))
        .collect()
}

fn names_of<'e>(es: impl IntoIterator<Item = &'e Expr>) -> HashSet<String> {
    es.into_iter().flat_map(free_variables).collect()
}

/// Whether a band with no index names has its one point: its `where` guard,
/// which §9.2 has closed, holds.
fn closed_point(b: &Band) -> R<bool> {
    let Some(g) = &b.guard else {
        return Ok(true);
    };
    if !free_variables(g).is_empty() {
        return Err(BandError(
            "a band with no index names has a `where` guard not closed at build time \
             (esm-jacobian-spec.md §9.2)"
                .into(),
        ));
    }
    eval_guard(g, &HashMap::new())
}

/// The row index of `b` as a read: its names and fixed indices.
pub(crate) fn rho(b: &Band) -> Vec<Value> {
    b.ridx
        .iter()
        .map(|r| match r {
            RIdx::Name(s) => json!(s),
            RIdx::Fixed(n) => json!(n),
        })
        .collect()
}

/// Fresh output-index names `_j1 … _jn`, clear of the entry's and the
/// document's names (§9.1).
fn jnames(taken: &HashSet<String>, b: &Band, coef: &Expr, n: usize) -> Vec<String> {
    let mut local = row_names(b);
    local.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
    local.extend(names_of(std::iter::once(coef).chain(&b.cidx)));
    if let Some(g) = &b.guard {
        local.extend(free_variables(g));
    }
    (1..=n)
        .map(|d| fresh2(taken, &mut local, &format!("_j{d}")))
        .collect()
}

/// The `faq` of one entry's term: `ranges` (the output names first, then the
/// row names, then the contracted names), the `filter` conjunction, and
/// `body` under §9.1's `ifelse` guard when a reduced name would not occur in
/// it.
fn term_faq(
    b: &Band,
    output_idx: Vec<Value>,
    outranges: &[(String, i64, i64)],
    conj: Vec<Conj>,
    body: Value,
    bodynames: &HashSet<String>,
    ctx: Option<&Ctx>,
) -> R<Value> {
    let mut ranges: IndexMap<String, (i64, i64)> = IndexMap::new();
    for (n, lo, hi) in outranges {
        ranges.insert(n.clone(), (*lo, *hi));
    }
    for (k, r) in b.ridx.iter().enumerate() {
        if let RIdx::Name(r) = r {
            ranges.insert(r.clone(), b.rows[k]);
        }
    }
    for (n, lo, hi) in &b.contracted {
        ranges.insert(n.clone(), (*lo, *hi));
    }
    let outnames: HashSet<&str> = output_idx.iter().filter_map(Value::as_str).collect();
    let miss: Vec<&String> = ranges
        .keys()
        .filter(|n| !outnames.contains(n.as_str()) && !bodynames.contains(*n))
        .collect();
    let mut expr = body;
    if !miss.is_empty() {
        if let Some(n) = miss
            .iter()
            .find(|n| !conj.iter().any(|(_, ns)| ns.contains(**n)))
        {
            return Err(BandError(format!(
                "the reduced index name `{n}` occurs neither in the product's body nor in its \
                 filter (esm-jacobian-spec.md §9.1)"
            )));
        }
        let phi: Vec<Value> = conj
            .iter()
            .filter(|(_, ns)| miss.iter().any(|n| ns.contains(*n)))
            .map(|(c, _)| c.clone())
            .collect();
        expr = sop("ifelse", vec![sand(phi), expr, json!(0.0)]);
    }
    let mut f = Map::new();
    f.insert("op".into(), json!("faq"));
    f.insert("args".into(), json!([]));
    f.insert("output_idx".into(), Value::Array(output_idx));
    let mut rmap: Map<String, Value> = ranges
        .into_iter()
        .map(|(n, (lo, hi))| (n, json!([lo, hi])))
        .collect();
    crate::bands::join_ranges_into(&mut rmap, b, ctx)?;
    f.insert("ranges".into(), Value::Object(rmap));
    if !conj.is_empty() {
        f.insert(
            "filter".into(),
            sand(conj.into_iter().map(|(c, _)| c).collect()),
        );
    }
    if let Some(j) = &b.join {
        f.insert("join".into(), Value::Array(j.clauses.clone()));
    }
    f.insert("expr".into(), expr);
    Ok(Value::Object(f))
}

// ── Jv (§9.2) ───────────────────────────────────────────────────────────────

/// `strong`: the term is strong in the coefficient (§9.1, guards).
fn jvp_term(
    en: &JacEntry,
    coef: &Expr,
    vin: &str,
    ctx: &Ctx,
    wrt: Wrt,
    strong: bool,
) -> R<Option<Value>> {
    jvp_supported_term(
        en,
        coef,
        vin,
        ctx,
        wrt,
        strong,
        None,
        false,
        (coef, &Defs::new()),
    )
}

#[allow(clippy::too_many_arguments)]
/// `hoisted`: the band's coefficient as the document writes it and the
/// hoisted observed's definitions, whose conditions a support term reads
/// (`coef` is one there).
fn jvp_supported_term(
    en: &JacEntry,
    coef: &Expr,
    vin: &str,
    ctx: &Ctx,
    wrt: Wrt,
    strong: bool,
    mask: Option<Value>,
    support: bool,
    hoisted: (&Expr, &Defs),
) -> R<Option<Value>> {
    let b = &en.band;
    let shape_v = shape_of(ctx, &en.v);
    let body = if support {
        support_value(
            b,
            [
                mask,
                coefficient_support_hoisted(&b.coef, hoisted.0, hoisted.1),
            ],
        )
    } else {
        let mut prod = sop("*", vec![ser_expr(coef), sread(vin, ser_all(&b.cidx))]);
        if strong {
            prod = strong_zero(ser_expr(coef), prod);
        }
        on_support(prod, [mask])
    };
    let shape_u = shape_of(ctx, &en.u);
    let val = if has_names(b) {
        let mut conj = where_conj(b);
        conj.extend(ghost_conjuncts(b, &en.v, &b.cidx, &shape_v, wrt)?);
        let mut bodynames = names_of(std::iter::once(coef).chain(&b.cidx));
        bodynames.extend(row_names(b));
        if support {
            bodynames.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
        }
        let out: Vec<Value> = if shape_u.is_empty() {
            Vec::new()
        } else {
            b.ridx
                .iter()
                .map(|r| match r {
                    RIdx::Name(s) => json!(s),
                    RIdx::Fixed(_) => json!(1),
                })
                .collect()
        };
        term_faq(b, out, &[], conj, body, &bodynames, Some(ctx))?
    } else {
        // no index names: `where` and the column are closed, decided here
        if !point_in_extent(b, &en.v, &b.cidx, &shape_v, wrt)? {
            return Ok(None);
        }
        body
    };
    if shape_u.is_empty() {
        return Ok(Some(val));
    }
    Ok(Some(json!({
        "op": "makearray", "args": [],
        "regions": [shape_u.iter().map(|n| json!([1, n])).collect::<Vec<_>>(),
                    b.rows.iter().map(|(lo, hi)| json!([lo, hi])).collect::<Vec<_>>()],
        "values": [0.0, val],
    })))
}

// ── the equality-filter scatter (§9.3, §9.4) ────────────────────────────────

/// The shift `c` of a column index `r + c` (`r`, `r + c`, `c + r`, `r - c`,
/// `c` an integer literal) on a row name `r`, or `None`.
pub(crate) fn shift_of(e: &Expr, rownames: &HashSet<String>) -> Option<(String, i64)> {
    match e {
        Expr::Variable(n) if rownames.contains(n) => Some((n.clone(), 0)),
        Expr::Operator(n) if n.args.len() == 2 => {
            let (mut a, mut c) = (&n.args[0], &n.args[1]);
            match n.op.as_str() {
                "+" => {
                    if matches!(a, Expr::Integer(_)) {
                        std::mem::swap(&mut a, &mut c);
                    }
                    match (a, c) {
                        (Expr::Variable(r), Expr::Integer(k)) if rownames.contains(r) => {
                            Some((r.clone(), *k))
                        }
                        _ => None,
                    }
                }
                "-" => match (a, c) {
                    (Expr::Variable(r), Expr::Integer(k)) if rownames.contains(r) => {
                        Some((r.clone(), -*k))
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

/// `x` (a serialized expression) with each variable `r` of `sub` read as
/// `sub[r]`; `None` when a name of `sub` is bound inside `x`.
pub(crate) fn ssubst(x: &Value, sub: &HashMap<String, Value>) -> Option<Value> {
    match x {
        Value::String(s) => Some(sub.get(s).cloned().unwrap_or_else(|| x.clone())),
        Value::Array(a) => a
            .iter()
            .map(|y| ssubst(y, sub))
            .collect::<Option<Vec<_>>>()
            .map(Value::Array),
        Value::Object(m) => {
            if let Some(Value::Object(r)) = m.get("ranges") {
                if r.keys().any(|n| sub.contains_key(n)) {
                    return None;
                }
            }
            if let Some(Value::Array(o)) = m.get("output_idx") {
                if o.iter()
                    .any(|n| n.as_str().is_some_and(|n| sub.contains_key(n)))
                {
                    return None;
                }
            }
            if m.get("var")
                .and_then(Value::as_str)
                .is_some_and(|n| sub.contains_key(n))
            {
                return None;
            }
            let mut y = Map::new();
            for (k, v) in m {
                let v2 = match k.as_str() {
                    "bindings" => Value::Object(
                        v.as_object()?
                            .iter()
                            .map(|(p, arg)| Some((p.clone(), ssubst(arg, sub)?)))
                            .collect::<Option<Map<_, _>>>()?,
                    ),
                    "args" | "expr" | "filter" | "values" | "key" | "lower" | "upper"
                    | "regions" => ssubst(v, sub)?,
                    _ => v.clone(),
                };
                y.insert(k.clone(), v2);
            }
            Some(Value::Object(y))
        }
        _ => Some(x.clone()),
    }
}

/// How a scatter term is written (§9.3).
enum Gather {
    /// The equality-filter scatter.
    Scatter,
    /// No point inside the column's extent: the term is dropped.
    Empty,
    /// The gather form.
    Form(Value),
}

/// The gather form of a scatter (§9.3): when each column index is a
/// distinct row name shifted by an integer literal, or an integer literal,
/// the column point `j` is the row point `j - c` (a literal pins its
/// dimension), so the term is gathered at every column point, the band's
/// rows renamed onto the columns, without an equality filter.
fn gather_form(
    b: &Band,
    ci: &[Expr],
    shape_o: &[i64],
    conj: &[Conj],
    body: &Value,
    bodynames: &HashSet<String>,
) -> Gather {
    if shape_o.is_empty() || !has_names(b) || b.guard.is_some() || b.join.is_some() {
        return Gather::Scatter;
    }
    let rown = row_names(b);
    // a shifted row name, or ("", k) at a literal k
    let mut sh: Vec<(String, i64)> = Vec::new();
    for e in ci {
        let x = match e {
            Expr::Integer(k) => Some((String::new(), *k)),
            _ => shift_of(e, &rown),
        };
        let Some(x) = x else {
            return Gather::Scatter;
        };
        if !x.0.is_empty() && sh.iter().any(|(r, _)| *r == x.0) {
            return Gather::Scatter;
        }
        sh.push(x);
    }
    let mut bx: HashMap<&str, (i64, i64)> = HashMap::new();
    for (k, r) in b.ridx.iter().enumerate() {
        if let RIdx::Name(r) = r {
            bx.insert(r.as_str(), b.rows[k]);
        }
    }
    let sub: HashMap<String, Value> = sh
        .iter()
        .filter(|(r, c)| !r.is_empty() && *c != 0)
        .map(|(r, c)| (r.clone(), sop("-", vec![json!(r), json!(c)])))
        .collect();
    let mut conj2 = Vec::new();
    for (c, _) in conj {
        let c2 = if sub.is_empty() {
            Some(c.clone())
        } else {
            ssubst(c, &sub)
        };
        let Some(c2) = c2 else {
            return Gather::Scatter;
        };
        conj2.push(c2);
    }
    let body2 = if sub.is_empty() {
        Some(body.clone())
    } else {
        ssubst(body, &sub)
    };
    let Some(body2) = body2 else {
        return Gather::Scatter;
    };
    let outn: HashSet<&str> = sh
        .iter()
        .filter(|(r, _)| !r.is_empty())
        .map(|(r, _)| r.as_str())
        .collect();
    let others = b
        .ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(n) if !outn.contains(n.as_str()) => Some(n.as_str()),
            _ => None,
        })
        .chain(b.contracted.iter().map(|(n, _, _)| n.as_str()));
    for n in others {
        if !bodynames.contains(n) && !conj.iter().any(|(_, ns)| ns.contains(n)) {
            return Gather::Scatter;
        }
    }
    let mut ranges = Map::new();
    let mut obox: Vec<(i64, i64)> = Vec::new();
    for (d, (r, c)) in sh.iter().enumerate() {
        let (lo, hi) = if r.is_empty() {
            (*c, *c)
        } else {
            let (blo, bhi) = bx[r.as_str()];
            ((blo + c).max(1), (bhi + c).min(shape_o[d]))
        };
        if lo > hi || lo < 1 || hi > shape_o[d] {
            return Gather::Empty;
        }
        if !r.is_empty() {
            ranges.insert(r.clone(), json!([lo, hi]));
        }
        obox.push((lo, hi));
    }
    for r in &b.ridx {
        if let RIdx::Name(r) = r {
            if !outn.contains(r.as_str()) {
                let (lo, hi) = bx[r.as_str()];
                ranges.insert(r.clone(), json!([lo, hi]));
            }
        }
    }
    for (n, lo, hi) in &b.contracted {
        ranges.insert(n.clone(), json!([lo, hi]));
    }
    let mut f = Map::new();
    f.insert("op".into(), json!("faq"));
    f.insert("args".into(), json!([]));
    f.insert(
        "output_idx".into(),
        Value::Array(
            sh.iter()
                .map(|(r, _)| if r.is_empty() { json!(1) } else { json!(r) })
                .collect(),
        ),
    );
    f.insert("ranges".into(), Value::Object(ranges));
    if !conj2.is_empty() {
        f.insert("filter".into(), sand(conj2));
    }
    f.insert("expr".into(), body2);
    let f = Value::Object(f);
    if obox
        .iter()
        .zip(shape_o)
        .all(|((lo, hi), n)| *lo == 1 && hi == n)
    {
        return Gather::Form(f);
    }
    Gather::Form(json!({
        "op": "makearray", "args": [],
        "regions": [shape_o.iter().map(|n| json!([1, n])).collect::<Vec<_>>(),
                    obox.iter().map(|(lo, hi)| json!([lo, hi])).collect::<Vec<_>>()],
        "values": [0.0, f],
    }))
}

/// One entry's term landing in output variable `out` (shape `shape_o`) at
/// column index `ci`: Σ over the points with `ci == j` of `body`, under the
/// extra filter conjuncts `conj`.
#[allow(clippy::too_many_arguments)]
fn scatter_term(
    b: &Band,
    coef: &Expr,
    out: &str,
    ci: &[Expr],
    shape_o: &[i64],
    wrt: Wrt,
    conj: Vec<Conj>,
    body: Value,
    bodynames: &HashSet<String>,
    taken: &HashSet<String>,
    ctx: Option<&Ctx>,
) -> R<Option<Value>> {
    scatter_term_with_gather(
        b, coef, out, ci, shape_o, wrt, conj, body, bodynames, taken, ctx, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn scatter_term_with_gather(
    b: &Band,
    coef: &Expr,
    out: &str,
    ci: &[Expr],
    shape_o: &[i64],
    wrt: Wrt,
    conj: Vec<Conj>,
    body: Value,
    bodynames: &HashSet<String>,
    taken: &HashSet<String>,
    ctx: Option<&Ctx>,
    prefer_gather: bool,
) -> R<Option<Value>> {
    // the equality drops every ghost, but on the forcing axis a dropped
    // point is a lost gradient
    if wrt == Wrt::Forcing {
        ghost_conjuncts(b, out, ci, shape_o, wrt)?;
    }
    if !has_names(b) && shape_o.is_empty() {
        return Ok(closed_point(b)?.then_some(body));
    }
    if prefer_gather {
        match gather_form(b, ci, shape_o, &conj, &body, bodynames) {
            Gather::Scatter => {}
            Gather::Empty => return Ok(None),
            Gather::Form(g) => return Ok(Some(g)),
        }
    }
    let j = jnames(taken, b, coef, shape_o.len());
    let mut all = where_conj(b);
    all.extend(conj);
    for (e, jd) in ci.iter().zip(&j) {
        let mut ns = free_variables(e);
        ns.insert(jd.clone());
        all.push((sop("==", vec![ser_expr(e), json!(jd)]), ns));
    }
    let outranges: Vec<(String, i64, i64)> = j
        .iter()
        .zip(shape_o)
        .map(|(n, s)| (n.clone(), 1, *s))
        .collect();
    let output_idx = j.iter().map(|n| json!(n)).collect();
    term_faq(b, output_idx, &outranges, all, body, bodynames, ctx).map(Some)
}

/// One band's §9.3 term, `coef · λ[row]` scattered onto its column, with
/// the cotangent read at the row point given: an input, a node's cotangent
/// (§9.1), or a reversed adjoint sweep (§9.7).
///
/// `strong`: the term is strong in the cotangent read (§9.1, guards).
fn vjp_term_read(
    en: &JacEntry,
    coef: &Expr,
    lam: Value,
    ctx: &Ctx,
    wrt: Wrt,
    taken: &HashSet<String>,
    strong: bool,
) -> R<Option<Value>> {
    let b = &en.band;
    let mut body = sop("*", vec![ser_expr(coef), lam.clone()]);
    if strong {
        body = strong_zero(lam, body);
    }
    let mut bodynames = free_variables(coef);
    bodynames.extend(row_names(b));
    scatter_term(
        b,
        coef,
        &en.v,
        &b.cidx,
        &shape_of(ctx, &en.v),
        wrt,
        Vec::new(),
        body,
        &bodynames,
        taken,
        Some(ctx),
    )
}

#[allow(clippy::too_many_arguments)]
/// `coef` is the band's hoisted coefficient, as is `hoisted.0` for a
/// support term (whose `coef` is one); `hoisted.1` the hoisted observed's
/// definitions.
fn vjp_supported_term(
    en: &JacEntry,
    coef: &Expr,
    lam: Value,
    ctx: &Ctx,
    wrt: Wrt,
    taken: &HashSet<String>,
    strong: bool,
    mask: Option<Value>,
    support: bool,
    hoisted: (&Expr, &Defs),
) -> R<Option<Value>> {
    let b = &en.band;
    let mut bodynames = free_variables(coef);
    bodynames.extend(row_names(b));
    let body = if support {
        bodynames.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
        support_value(
            b,
            [
                mask,
                coefficient_support_hoisted(&b.coef, hoisted.0, hoisted.1),
            ],
        )
    } else {
        let mut prod = sop("*", vec![ser_expr(coef), lam.clone()]);
        if strong {
            prod = strong_zero(lam, prod);
        }
        on_support(
            prod,
            [mask, coefficient_support_hoisted(&b.coef, coef, hoisted.1)],
        )
    };
    scatter_term(
        b,
        coef,
        &en.v,
        &b.cidx,
        &shape_of(ctx, &en.v),
        wrt,
        Vec::new(),
        body,
        &bodynames,
        taken,
        Some(ctx),
    )
}

// ── the pass of a product document (§9.1): direct bands and nodes ──────────

/// The view's recurrence analysis (recurrence.jl `_rec_info`): its observed,
/// band context and recurrences.
struct RecInfo {
    obs: HashMap<String, Expr>,
    ctx: Ctx,
    recs: Vec<Recurrence>,
}

fn rec_info(sv: &SysView) -> R<RecInfo> {
    let ctx = ctx_of(sv)?;
    let obs = observed_defs(sv)?;
    let recs = recurrences(sv, &obs, &ctx)?;
    Ok(RecInfo { obs, ctx, recs })
}

/// Whether an active recurrence (§4.5) moves with `targets`: the product is
/// then the §9.7 sweeps over the extended system.
fn through_recurrence(info: &RecInfo, targets: &[String]) -> bool {
    if info.recs.is_empty() {
        return false;
    }
    let seeds: HashSet<String> = targets.iter().cloned().collect();
    !active(&info.recs, &info.obs, &seeds).is_empty()
}

/// One axis's pass as a product document reads it (spec §9.1; products.jl
/// `_ProductPass`): the named-steps layout `st` (§4.6: the axis's targets
/// and its column observed), the DIRECT bands of every state equation
/// (`rows`, equation order) and of every node (`node_rows`), and the nodes —
/// the column observed the states' direct bands reach — in node order
/// (`nodes`, dependencies first) and reverse node order (`rev`, readers
/// first). Nothing is composed: the product's tangents and cotangents run
/// through the nodes instead.
pub(crate) struct ProductPass {
    wrt: Wrt,
    pub(crate) st: Steps,
    rows: Vec<JacEntry>,
    pub(crate) nodes: Vec<String>,
    pub(crate) rev: Vec<String>,
    node_rows: HashMap<String, Vec<JacEntry>>,
    /// the use nodes (adjoint_refs.rs), by name
    pub(crate) uses: IndexMap<String, UseNode>,
}

impl ProductPass {
    fn is_node(&self, v: &str) -> bool {
        self.node_rows.contains_key(v) || self.uses.contains_key(v)
    }

    /// The band list (§9.1): the states' direct bands, then each node's,
    /// nodes in node order (a use node has none).
    pub(crate) fn band_list(&self) -> Vec<&JacEntry> {
        self.rows
            .iter()
            .chain(
                self.nodes
                    .iter()
                    .filter_map(|o| self.node_rows.get(o))
                    .flatten(),
            )
            .collect()
    }
}

/// The pass of axis `wrt` (no active recurrence): the state equations'
/// direct bands, then the closure of the nodes they reach, each node's own
/// direct bands computed once.
fn product_steps(sv: &SysView, wrt: Wrt, forcing: Option<&[String]>, info: &RecInfo) -> R<Steps> {
    let tgts = targets(sv, wrt, forcing, &info.obs)?;
    let tset: HashSet<String> = tgts.into_iter().collect();
    let mut nr = info.obs.clone();
    for r in &info.recs {
        nr.remove(&r.name);
    }
    let scalars = declared_scalars(sv, &info.obs);
    let letter = match wrt {
        Wrt::States => "u",
        Wrt::Parameters => "p",
        Wrt::Forcing => "f",
        Wrt::Time => "t",
    };
    steps_setup(sv, &info.ctx, nr, &tset, &scalars, true, letter)
}

fn check_product_columns<'a>(
    wrt: Wrt,
    st: &Steps,
    bands: impl IntoIterator<Item = &'a JacEntry>,
) -> R<()> {
    if wrt.has_columns() {
        for en in bands {
            if st.targets.contains(&en.v) {
                check_closed_columns(en)?;
            }
        }
    }
    Ok(())
}

fn product_pass(
    sv: &SysView,
    wrt: Wrt,
    forcing: Option<&[String]>,
    info: &RecInfo,
    with_uses: bool,
) -> R<ProductPass> {
    let mut st = product_steps(sv, wrt, forcing, info)?;
    if with_uses && st.co && st.ctx.refs.is_some() {
        return uses_pass(sv, st, wrt);
    }
    let mut rows = Vec::new();
    for eq in sv.equations.iter() {
        let Some(u) = lhs_state(eq) else {
            if is_derivative(eq) {
                return Err(unsupported_derivative(eq));
            }
            continue;
        };
        let shape_u = shape_of(&st.ctx, &u);
        rows.extend(steps_direct_row(&st, &u, &eq.rhs, &st.inline, &shape_u)?);
    }
    let mut node_rows = node_closure(&mut st, &rows, &[])?;
    check_product_columns(wrt, &st, rows.iter().chain(node_rows.values().flatten()))?;
    let mut keys: Vec<String> = node_rows.keys().cloned().collect();
    keys.sort();
    {
        let mut all: Vec<&mut Band> = rows.iter_mut().map(|en| &mut en.band).collect();
        let mut by: HashMap<&String, &mut Vec<JacEntry>> = node_rows.iter_mut().collect();
        for k in &keys {
            if let Some(es) = by.remove(k) {
                all.extend(es.iter_mut().map(|en| &mut en.band));
            }
        }
        intern_entries(all.into_iter());
    }
    let (nodes, rev) = node_orders(&node_rows)?;
    Ok(ProductPass {
        wrt,
        st,
        rows,
        nodes,
        rev,
        node_rows,
        uses: IndexMap::new(),
    })
}

/// Intern the bands of a pass: the rows', then each node's, nodes in
/// code-point order.
fn intern_pass(rows: &mut [JacEntry], node_rows: &mut HashMap<String, Vec<JacEntry>>) {
    let mut keys: Vec<String> = node_rows.keys().cloned().collect();
    keys.sort();
    let mut all: Vec<&mut Band> = rows.iter_mut().map(|en| &mut en.band).collect();
    let mut by: HashMap<&String, &mut Vec<JacEntry>> = node_rows.iter_mut().collect();
    for k in &keys {
        if let Some(es) = by.remove(k) {
            all.extend(es.iter_mut().map(|en| &mut en.band));
        }
    }
    intern_entries(all.into_iter());
}

/// The pass with use nodes (§9.1; products.jl `_uses_pass`): built with
/// every eligible array reference a use node, then again with those
/// [`use_demotions`] keeps composed, until none is.
fn uses_pass(sv: &SysView, mut st: Steps, wrt: Wrt) -> R<ProductPass> {
    let mut names: HashSet<String> = sv.variables.keys().cloned().collect();
    names.extend(sv.index_sets.keys().cloned());
    let mut exclude: HashSet<String> = HashSet::new();
    loop {
        let mut u = Uses::new(wrt, exclude.clone());
        let mut rows = Vec::new();
        for eq in sv.equations.iter() {
            let Some(lhs) = lhs_state(eq) else {
                if is_derivative(eq) {
                    return Err(unsupported_derivative(eq));
                }
                continue;
            };
            let shape_u = shape_of(&st.ctx, &lhs);
            rows.extend(uses_direct_row(
                &st, &mut u, &lhs, &eq.rhs, &st.inline, &shape_u,
            )?);
        }
        let mut node_rows = uses_closure(&st, &mut u, &rows)?;
        let (uses, ren) = use_names(&u, &names, rows.iter().chain(node_rows.values().flatten()));
        rename_uses(&mut rows, &ren);
        for es in node_rows.values_mut() {
            rename_uses(es, &ren);
        }
        check_product_columns(wrt, &st, rows.iter().chain(node_rows.values().flatten()))?;
        intern_pass(&mut rows, &mut node_rows);
        let (nodes, rev) = uses_orders(&node_rows, &uses)?;
        let pp = ProductPass {
            wrt,
            st,
            rows,
            nodes,
            rev,
            node_rows,
            uses,
        };
        let d = use_demotions(&pp, &uses_ctx(&pp.st.ctx, &pp.uses))?;
        if d.is_empty() {
            return Ok(pp);
        }
        exclude.extend(d);
        st = pp.st;
    }
}

/// The nodes `bands` reach (their column observed, `extra` too) and every
/// node those nodes' direct bands reach, each with its direct bands.
fn node_closure(
    st: &mut Steps,
    bands: &[JacEntry],
    extra: &[String],
) -> R<HashMap<String, Vec<JacEntry>>> {
    let mut out: HashMap<String, Vec<JacEntry>> = HashMap::new();
    let mut work: Vec<String> = extra
        .iter()
        .filter(|x| st.cols.contains(*x))
        .cloned()
        .collect();
    for en in bands {
        if st.cols.contains(&en.v) {
            work.push(en.v.clone());
        }
    }
    while let Some(o) = work.pop() {
        if out.contains_key(&o) {
            continue;
        }
        let es = steps_direct(st, &o)?;
        for en in &es {
            if st.cols.contains(&en.v) && !out.contains_key(&en.v) {
                work.push(en.v.clone());
            }
        }
        out.insert(o, es);
    }
    Ok(out)
}

/// The node order and the reverse node order (§9.1): repeatedly the
/// code-point least node whose dependencies (the nodes its direct bands
/// read) are all placed, resp. whose readers (the nodes with a direct band
/// onto it) are. A cycle through observed is refused.
fn node_orders(node_rows: &HashMap<String, Vec<JacEntry>>) -> R<(Vec<String>, Vec<String>)> {
    let deps: HashMap<String, HashSet<String>> = node_rows
        .iter()
        .map(|(o, es)| {
            let ds = es
                .iter()
                .filter(|en| node_rows.contains_key(&en.v))
                .map(|en| en.v.clone())
                .collect();
            (o.clone(), ds)
        })
        .collect();
    let mut readers: HashMap<String, HashSet<String>> = node_rows
        .keys()
        .map(|o| (o.clone(), HashSet::new()))
        .collect();
    for (o, ds) in &deps {
        for d in ds {
            readers.get_mut(d).unwrap().insert(o.clone());
        }
    }
    Ok((kahn(&deps, &readers)?, kahn(&readers, &deps)?))
}

pub(crate) fn kahn(
    before: &HashMap<String, HashSet<String>>,
    after: &HashMap<String, HashSet<String>>,
) -> R<Vec<String>> {
    let mut left: HashMap<&str, usize> = before
        .iter()
        .map(|(o, ds)| (o.as_str(), ds.len()))
        .collect();
    let mut ready: BTreeSet<&str> = left
        .iter()
        .filter(|(_, n)| **n == 0)
        .map(|(o, _)| *o)
        .collect();
    let mut out: Vec<String> = Vec::new();
    while let Some(o) = ready.pop_first() {
        out.push(o.to_string());
        for r in &after[o] {
            let n = left.get_mut(r.as_str()).unwrap();
            *n -= 1;
            if *n == 0 {
                ready.insert(r.as_str());
            }
        }
    }
    if out.len() < left.len() {
        let bad = left
            .iter()
            .filter(|(_, n)| **n > 0)
            .map(|(o, _)| *o)
            .min()
            .unwrap();
        return Err(BandError(format!(
            "cyclic observed definition through `{bad}`"
        )));
    }
    Ok(out)
}

/// A guard's zero is strong (§9.1, guards): `ifelse(x == 0, 0, body)`, so
/// `body` (a product with factor `x`) is zero where `x` is, whatever its
/// other factor — the guard of a coefficient (§4.5, the composition, step 3)
/// also holds over a node's tangent or cotangent that is not finite there.
pub(crate) fn strong_zero(x: Value, body: Value) -> Value {
    sop(
        "ifelse",
        vec![sop("==", vec![x, json!(0.0)]), json!(0.0), body],
    )
}

/// Whether a band's coefficient holds a guard (§4.5, step 3) and its column
/// is a node: its tangent term is strong in the coefficient (§9.1).
fn strong_gather(pp: &ProductPass, en: &JacEntry) -> bool {
    pp.is_node(&en.v) && holds_guard(&en.band.coef)
}

/// The nodes whose cotangent a guard can make zero (§9.1): those a band
/// with a guard lands on, or a band read from such a node, in reverse node
/// order (`rev`). The terms read from their cotangent are strong in it.
fn guarded_nodes<S: AsRef<str>>(
    list: &[&JacEntry],
    rev: &[S],
    landing: Option<&Landing>,
) -> HashSet<String> {
    let mut bycol: HashMap<&str, Vec<&JacEntry>> = HashMap::new();
    for en in list {
        bycol.entry(en.v.as_str()).or_default().push(en);
    }
    let mut out: HashSet<String> = HashSet::new();
    for o in rev {
        let o = o.as_ref();
        // a use node landing on a node (adjoint_refs.rs) reads onto it as a
        // band from the use would
        let hit = bycol.get(o).is_some_and(|es| {
            es.iter()
                .any(|en| holds_guard(&en.band.coef) || out.contains(&en.u))
        }) || landing
            .and_then(|l| l.get(o))
            .is_some_and(|ls| ls.iter().any(|(n, _, _)| out.contains(n)));
        if hit {
            out.insert(o.to_string());
        }
    }
    out
}

/// Structural path support is independent of stage data and cancellation.
pub(crate) fn on_support(body: Value, masks: impl IntoIterator<Item = Option<Value>>) -> Value {
    let tests: Vec<_> = masks
        .into_iter()
        .flatten()
        .map(|mask| sop(">", vec![mask, json!(0.0)]))
        .collect();
    if tests.is_empty() {
        body
    } else {
        sop("ifelse", vec![sand(tests), body, json!(0.0)])
    }
}

fn support_read(masks: &IoMap, v: &str, idx: impl FnOnce() -> Vec<Value>) -> Option<Value> {
    masks.get(v).map(|nm| sread(nm, idx()))
}

/// Support of a coefficient written directly in an adjoint definition.
pub(crate) fn coefficient_support(coef: &Expr) -> Option<Value> {
    coefficient_support_hoisted(coef, coef, &Defs::new())
}

/// `h` is `coef` as the document writes it (its hoisted form, §9.1): the
/// same tree with repeated subtrees read from the hoisted observed whose
/// definitions are `defs`. Each condition is taken from it, so a mask reads
/// a hoisted condition rather than repeating it.
fn coefficient_support_hoisted(coef: &Expr, h: &Expr, defs: &Defs) -> Option<Value> {
    coefficient_support_expr(coef, h, defs)
        .as_ref()
        .map(serialize_coefficient_support)
}

fn coefficient_support_expr(coef: &Expr, h: &Expr, defs: &Defs) -> Option<Expr> {
    match coef {
        Expr::Integer(0) => return Some(Expr::Number(0.0)),
        Expr::Number(x) if *x == 0.0 => return Some(Expr::Number(0.0)),
        _ => {}
    }
    let Expr::Operator(n) = coef else {
        return None;
    };
    if !holds_guard(coef) {
        return None;
    }
    let hn = hoisted_form(n, h, defs);
    let each = || {
        n.args
            .iter()
            .zip(&hn.args)
            .map(|(c, h)| coefficient_support_expr(c, h, defs))
    };
    match n.op.as_str() {
        "ifelse" => {
            let yes = coefficient_support_expr(&n.args[1], &hn.args[1], defs);
            let no = coefficient_support_expr(&n.args[2], &hn.args[2], defs);
            if yes.is_none() && no.is_none() {
                return None;
            }
            Some(op(
                "ifelse",
                vec![
                    hn.args[0].clone(),
                    yes.unwrap_or(Expr::Number(1.0)),
                    no.unwrap_or(Expr::Number(1.0)),
                ],
            ))
        }
        "*" => each().flatten().reduce(|a, b| op("*", vec![a, b])),
        "+" | "-" => {
            let ms = each().collect::<Option<Vec<_>>>()?;
            ms.into_iter().reduce(|a, b| op("+", vec![a, b]))
        }
        _ => coefficient_support_expr(&n.args[0], &hn.args[0], defs),
    }
}

fn serialize_coefficient_support(mask: &Expr) -> Value {
    match mask {
        // Keep the mask's generated 0.0 and 1.0 literals as floats.
        Expr::Number(x) => json!(x),
        Expr::Operator(n) if n.op == "ifelse" => sop(
            "ifelse",
            vec![
                ser_expr(&n.args[0]),
                serialize_coefficient_support(&n.args[1]),
                serialize_coefficient_support(&n.args[2]),
            ],
        ),
        Expr::Operator(n) => sop(
            &n.op,
            n.args.iter().map(serialize_coefficient_support).collect(),
        ),
        _ => unreachable!("coefficient support uses only operators and floats"),
    }
}

fn support_conditions(out: &mut Vec<Expr>, mask: &Expr) {
    if let Expr::Operator(n) = mask {
        if n.op == "ifelse" {
            out.push(n.args[0].clone());
        } else {
            for arg in &n.args {
                support_conditions(out, arg);
            }
        }
    }
}

/// `h` where it has the shape of `coef`'s node; where `coef`'s node was
/// hoisted whole, the definition `h` reads, in turn; else `coef`.
fn hoisted_form<'e>(
    coef: &'e ExpressionNode,
    mut h: &'e Expr,
    defs: &'e Defs,
) -> &'e ExpressionNode {
    loop {
        let name = match h {
            Expr::Operator(m) if m.op == coef.op && m.args.len() == coef.args.len() => return m,
            Expr::Variable(nm) => nm,
            Expr::Operator(m) if m.op == "index" => match m.args.first() {
                Some(Expr::Variable(nm)) => nm,
                _ => return coef,
            },
            _ => return coef,
        };
        match defs.get(name) {
            Some(d) => h = d,
            None => return coef,
        }
    }
}

/// Read every bound name when the mask term replaces the actual reads with
/// constants. Each range test is true on every point of the band's box.
fn support_value(b: &Band, masks: impl IntoIterator<Item = Option<Value>>) -> Value {
    let checks: Vec<_> = b
        .ridx
        .iter()
        .zip(&b.rows)
        .filter_map(|(r, (_, hi))| match r {
            RIdx::Name(n) => Some((n, hi)),
            RIdx::Fixed(_) => None,
        })
        .chain(b.contracted.iter().map(|(n, _, hi)| (n, hi)))
        .map(|(n, hi)| sop("<=", vec![json!(n), json!(hi)]))
        .collect();
    let one = if checks.is_empty() {
        json!(1.0)
    } else {
        sop("ifelse", vec![sand(checks), json!(1.0), json!(0.0)])
    };
    on_support(one, masks)
}

fn unguarded_box(b: &Band) -> bool {
    b.guard.is_none()
        && b.join.is_none()
        && b.rows.iter().all(|(lo, hi)| lo <= hi)
        && b.contracted.iter().all(|(_, lo, hi)| lo <= hi)
}

fn column_inside(b: &Band, ci: &[Expr], shape: &[i64]) -> bool {
    if ci.len() != shape.len() {
        return false;
    }
    let bx = index_box(b);
    ci.iter()
        .zip(shape)
        .all(|(e, n)| index_bounds(e, &bx).is_some_and(|(lo, hi, _, _)| 1 <= lo && hi <= *n))
}

fn covers_rows(b: &Band, shape: &[i64]) -> bool {
    unguarded_box(b)
        && b.rows.len() == shape.len()
        && b.rows.iter().zip(shape).all(|(bx, n)| *bx == (1, *n))
}

pub(crate) fn covers_column(b: &Band, ci: &[Expr], shape: &[i64]) -> bool {
    if !unguarded_box(b) || ci.len() != shape.len() {
        return false;
    }
    let names = row_names(b);
    let bx = index_box(b);
    let mut used = HashSet::new();
    for (e, n) in ci.iter().zip(shape) {
        if matches!(e, Expr::Integer(1)) && *n == 1 {
            continue;
        }
        let Some((r, c)) = shift_of(e, &names) else {
            return false;
        };
        let (lo, hi) = bx[&r];
        if !used.insert(r) || lo.saturating_add(c) > 1 || hi.saturating_add(c) < *n {
            return false;
        }
    }
    true
}

fn mask_node(
    masks: &mut IoMap,
    o: &str,
    prefix: &str,
    mut terms: Vec<Value>,
    extra: Vec<Value>,
    d: &mut Doc<'_, '_>,
    taken: &mut HashSet<String>,
) {
    terms.extend(extra);
    let name = fresh(taken, &format!("{prefix}_{o}"));
    let rhs = if terms.is_empty() {
        zeros(&shape_of(&d.ctx, o))
    } else {
        sfold("+", terms)
    };
    d.node(&name, o, rhs);
    masks.insert(o.to_owned(), name);
}

/// A missing mask means a single incoming band covers the whole node.
fn tangent_mask_nodes<'a, S: AsRef<str>>(
    ctx: &Ctx,
    list: &[&JacEntry],
    nodes: &'a [S],
    byrow: &HashMap<&str, Vec<usize>>,
) -> Vec<&'a str> {
    let mut masked = HashSet::new();
    let mut order = Vec::new();
    for o in nodes.iter().map(AsRef::as_ref) {
        let ids = byrow.get(o).map_or(&[][..], Vec::as_slice);
        let full = ids.iter().any(|&k| {
            let en = list[k];
            !masked.contains(en.v.as_str())
                && !holds_guard(&en.band.coef)
                && covers_rows(&en.band, &shape_of(ctx, o))
                && column_inside(&en.band, &en.band.cidx, &shape_of(ctx, &en.v))
        });
        if !full {
            masked.insert(o);
            order.push(o);
        }
    }
    order
}

#[allow(clippy::too_many_arguments)]
fn tangent_support(
    d: &mut Doc<'_, '_>,
    taken: &mut HashSet<String>,
    list: &[&JacEntry],
    coefs: &[Expr],
    defs: &Defs,
    mask_nodes: &[&str],
    byrow: &HashMap<&str, Vec<usize>>,
    axis: impl Fn(&JacEntry) -> Wrt,
) -> R<IoMap> {
    let mut masks = IoMap::new();
    for &o in mask_nodes {
        let ids = byrow.get(o).map_or(&[][..], Vec::as_slice);
        let mut terms = Vec::new();
        for &k in ids {
            let en = list[k];
            let mask = support_read(&masks, &en.v, || ser_all(&en.band.cidx));
            if let Some(t) = jvp_supported_term(
                en,
                &Expr::Integer(1),
                "",
                &d.ctx,
                axis(en),
                false,
                mask,
                true,
                (&coefs[k], defs),
            )? {
                terms.push(t);
            }
        }
        mask_node(&mut masks, o, "_vdot_support", terms, Vec::new(), d, taken);
    }
    Ok(masks)
}

/// `covered(o, masks)`: whether use nodes cover node `o`, and `extra(o)`
/// the support terms they give its mask (adjoint_refs.rs).
#[allow(clippy::too_many_arguments)]
fn cotangent_support<S: AsRef<str>>(
    d: &mut Doc<'_, '_>,
    taken: &mut HashSet<String>,
    list: &[&JacEntry],
    coefs: &[Expr],
    defs: &Defs,
    nodes: &[S],
    bycol: &HashMap<&str, Vec<usize>>,
    covered: impl Fn(&str, &IoMap) -> R<bool>,
    extra: impl Fn(&str) -> R<Vec<Value>>,
) -> R<IoMap> {
    let mut masks = IoMap::new();
    for o in nodes {
        let o = o.as_ref();
        let ids = bycol.get(o).map_or(&[][..], Vec::as_slice);
        if ids.iter().any(|&k| {
            let en = list[k];
            !masks.contains_key(&en.u)
                && !holds_guard(&en.band.coef)
                && covers_column(&en.band, &en.band.cidx, &shape_of(&d.ctx, o))
        }) || covered(o, &masks)?
        {
            continue;
        }
        let mut terms = Vec::new();
        for &k in ids {
            let en = list[k];
            let mask = support_read(&masks, &en.u, || rho(&en.band));
            if let Some(t) = vjp_supported_term(
                en,
                &Expr::Integer(1),
                Value::Null,
                &d.ctx,
                Wrt::States,
                taken,
                false,
                mask,
                true,
                (&coefs[k], defs),
            )? {
                terms.push(t);
            }
        }
        mask_node(&mut masks, o, "_vbar_support", terms, extra(o)?, d, taken);
    }
    Ok(masks)
}

/// The nodes `seeds` reach through the direct bands of the pass, themselves
/// included: `down` along the nodes each one reads, else along its readers.
fn node_reach(pp: &ProductPass, seeds: Vec<String>, down: bool) -> HashSet<String> {
    let mut nxt: HashMap<&str, Vec<&str>> = HashMap::new();
    for (o, es) in &pp.node_rows {
        for en in es {
            if !pp.is_node(&en.v) {
                continue;
            }
            if down {
                nxt.entry(o.as_str()).or_default().push(en.v.as_str());
            } else {
                nxt.entry(en.v.as_str()).or_default().push(o.as_str());
            }
        }
    }
    let mut out: HashSet<String> = HashSet::new();
    let mut work = seeds;
    while let Some(o) = work.pop() {
        if out.contains(&o) {
            continue;
        }
        if let Some(ns) = nxt.get(o.as_str()) {
            work.extend(ns.iter().map(|x| x.to_string()));
        }
        out.insert(o);
    }
    out
}

/// The document variable a band list's column reads: a node's tangent, or
/// an input of the axis.
fn lookup<'m>(nodes: &'m IoMap, inputs: &'m IoMap, is_node: bool, v: &str) -> R<&'m str> {
    if is_node {
        io_name(nodes, v)
    } else {
        io_name(inputs, v)
    }
}

/// A tangent `Σ a_k · dir[col_k]` over a row's bands `ks` (indices into
/// `list`, coefficients `coefs`), written as §9.2 writes an output: `dir`
/// the name a column reads (an input or a node's tangent) with its ghost
/// rule's axis.
#[allow(clippy::too_many_arguments)]
fn gather_sum(
    list: &[&JacEntry],
    coefs: &[Expr],
    ks: &[usize],
    dir: impl Fn(&JacEntry) -> R<(String, Wrt)>,
    ctx: &Ctx,
    like: &str,
    strong: impl Fn(&JacEntry) -> bool,
    masks: &IoMap,
) -> R<Value> {
    let mut terms = Vec::new();
    for &k in ks {
        let en = list[k];
        let (nm, axis) = dir(en)?;
        let mask = support_read(masks, &en.v, || ser_all(&en.band.cidx));
        if let Some(t) = jvp_supported_term(
            en,
            &coefs[k],
            &nm,
            ctx,
            axis,
            strong(en),
            mask,
            false,
            (&coefs[k], &Defs::new()),
        )? {
            terms.push(t);
        }
    }
    Ok(if terms.is_empty() {
        zeros(&shape_of(ctx, like))
    } else {
        sfold("+", terms)
    })
}

// ── the documents ───────────────────────────────────────────────────────────

/// The `J v` product document of spec §9.2 for the supplied first-order
/// `entries` on axis `wrt`. A column that the entries never read comes out
/// zero. Build the entries with the same forcing set as `opts.forcing`.
///
/// Through an active recurrence the document uses the extended system's
/// tangent sweep; the entries are checked for agreement with its columns.
/// Use [`jvp_document_view`] to build the product without supplying entries.
pub fn jvp_document(
    sv: &SysView,
    entries: &[JacEntry],
    wrt: Wrt,
    opts: &ProductOptions,
) -> R<(Value, JvpIo)> {
    let ext = extended_for(sv, wrt, opts.forcing)?;
    check_sweep_columns(sv, &ext, entries, wrt, opts)?;
    let rows = if ext.recurrences.is_empty() {
        entries
    } else {
        &ext.rows
    };
    jvp_sweeps(sv, &ext, rows, wrt, opts)
}

/// The `J v` product document of spec §9.2, computed from a system view.
/// It builds the direct bands and sweeps the observed graph. For a recurrence
/// it builds the extended system and runs the tangent sweep.
pub fn jvp_document_view(sv: &SysView, wrt: Wrt, opts: &ProductOptions) -> R<(Value, JvpIo)> {
    let info = rec_info(sv)?;
    if through_recurrence(&info, &targets(sv, wrt, opts.forcing, &info.obs)?) {
        let ext = extended_for(sv, wrt, opts.forcing)?;
        return jvp_sweeps(sv, &ext, &ext.rows, wrt, opts);
    }
    let pp = product_pass(sv, wrt, opts.forcing, &info, false)?;
    jvp_pass(sv, &pp, opts)
}

/// The `Jᵀ λ` product document of spec §9.3 for the supplied first-order
/// entries, with the same forcing-set and recurrence rules as [`jvp_document`].
/// Use [`vjp_document_view`] to build the product without supplying entries.
pub fn vjp_document(
    sv: &SysView,
    entries: &[JacEntry],
    wrt: Wrt,
    opts: &ProductOptions,
) -> R<(Value, VjpIo)> {
    let ext = extended_for(sv, wrt, opts.forcing)?;
    check_sweep_columns(sv, &ext, entries, wrt, opts)?;
    let rows = if ext.recurrences.is_empty() {
        entries
    } else {
        &ext.rows
    };
    vjp_sweeps(sv, &ext, rows, wrt, opts)
}

/// The `Jᵀ λ` product document of spec §9.3, computed from a system view.
/// It builds the direct bands and sweeps the observed graph in reverse order.
/// For a recurrence it builds the extended system and runs the adjoint sweep.
pub fn vjp_document_view(sv: &SysView, wrt: Wrt, opts: &ProductOptions) -> R<(Value, VjpIo)> {
    let info = rec_info(sv)?;
    if through_recurrence(&info, &targets(sv, wrt, opts.forcing, &info.obs)?) {
        let ext = extended_for(sv, wrt, opts.forcing)?;
        return vjp_sweeps(sv, &ext, &ext.rows, wrt, opts);
    }
    let pp = product_pass(sv, wrt, opts.forcing, &info, true)?;
    vjp_pass(sv, &pp, opts)
}

/// §9.2 over a pass without an active recurrence.
fn jvp_pass(sv: &SysView, pp: &ProductPass, opts: &ProductOptions) -> R<(Value, JvpIo)> {
    let model = "JvpEval";
    let wrt = pp.wrt;
    let list = pp.band_list();
    let bands: Vec<&Band> = list.iter().map(|en| &en.band).collect();
    let mut byrow: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, en) in list.iter().enumerate() {
        byrow.entry(en.u.as_str()).or_default().push(k);
    }
    let axis = |en: &JacEntry| if pp.is_node(&en.v) { Wrt::States } else { wrt };
    let ctx = &pp.st.ctx;
    let mask_nodes = tangent_mask_nodes(ctx, &list, &pp.nodes, &byrow);
    let mut support_bands = Vec::new();
    if opts.cse {
        for &o in &mask_nodes {
            for &k in byrow.get(o).into_iter().flatten() {
                let en = list[k];
                let b = &en.band;
                if has_names(b)
                    || point_in_extent(b, &en.v, &b.cidx, &shape_of(ctx, &en.v), axis(en))?
                {
                    support_bands.push(b);
                }
            }
        }
    }
    let (mut d, coefs, defs) = product_base(
        sv,
        model,
        &bands,
        opts,
        Some(ctx.clone()),
        Some(&support_bands),
    )?;
    let mut taken = doc_names(&d.doc, &d.model);
    let vin: IoMap = column_vars(sv, wrt, opts.forcing)?
        .into_iter()
        .map(|c| {
            let nm = fresh(&mut taken, &format!("_v_{c}"));
            (c, nm)
        })
        .collect();
    let vdot: IoMap = pp
        .nodes
        .iter()
        .map(|o| (o.clone(), fresh(&mut taken, &format!("_vdot_{o}"))))
        .collect();
    let out: IoMap = view_states(sv, &observed_defs(sv)?)
        .into_iter()
        .map(|r| {
            let nm = fresh(&mut taken, &format!("_jvp_{r}"));
            (r, nm)
        })
        .collect();
    for (c, nm) in &vin {
        d.declare(nm, c, None);
    }
    let dir = |en: &JacEntry| -> R<(String, Wrt)> {
        let node = pp.is_node(&en.v);
        let nm = lookup(&vdot, &vin, node, &en.v)?.to_string();
        Ok((nm, if node { Wrt::States } else { wrt }))
    };
    let masks = tangent_support(
        &mut d,
        &mut taken,
        &list,
        &coefs,
        &defs,
        &mask_nodes,
        &byrow,
        axis,
    )?;
    for o in &pp.nodes {
        let ks = byrow.get(o.as_str()).map_or(&[][..], Vec::as_slice);
        let rhs = gather_sum(
            &list,
            &coefs,
            ks,
            dir,
            &d.ctx,
            o,
            |en| strong_gather(pp, en),
            &masks,
        )?;
        d.node(&vdot[o], o, rhs);
    }
    let owner: Vec<&str> = pp.rows.iter().map(|en| en.u.as_str()).collect();
    d.outputs(&out, &owner, |k, ctx| {
        let (nm, axis) = dir(list[k])?;
        jvp_supported_term(
            list[k],
            &coefs[k],
            &nm,
            ctx,
            axis,
            strong_gather(pp, list[k]),
            support_read(&masks, &list[k].v, || ser_all(&list[k].band.cidx)),
            false,
            (&coefs[k], &defs),
        )
    })?;
    let io = JvpIo {
        model: model.into(),
        v: vin,
        jvp: out,
    };
    Ok((d.finish(model)?, io))
}

/// §9.3 over a pass without an active recurrence.
fn vjp_pass(sv: &SysView, pp: &ProductPass, opts: &ProductOptions) -> R<(Value, VjpIo)> {
    let model = "VjpEval";
    let wrt = pp.wrt;
    let list = pp.band_list();
    let bands: Vec<&Band> = list.iter().map(|en| &en.band).collect();
    let reads = uses_reads(pp)?;
    let (mut d, coefs, defs) = product_base_reads(
        sv,
        model,
        &bands,
        opts,
        Some(pp.st.ctx.clone()),
        Some(&bands),
        &reads,
    )?;
    d.ctx = uses_ctx(&d.ctx, &pp.uses);
    let mut taken = doc_names(&d.doc, &d.model);
    let lam: IoMap = view_states(sv, &observed_defs(sv)?)
        .into_iter()
        .map(|r| {
            let nm = fresh(&mut taken, &format!("_lam_{r}"));
            (r, nm)
        })
        .collect();
    let vbar: IoMap = pp
        .rev
        .iter()
        .map(|o| (o.clone(), fresh(&mut taken, &format!("_vbar_{o}"))))
        .collect();
    let out: IoMap = column_vars(sv, wrt, opts.forcing)?
        .into_iter()
        .map(|c| {
            let nm = fresh(&mut taken, &format!("_vjp_{c}"));
            (c, nm)
        })
        .collect();
    for (r, nm) in &lam {
        d.declare(nm, r, None);
    }
    let landing = use_landing(pp);
    let gn = guarded_nodes(&list, &pp.rev, Some(&landing));
    let mut bycol: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, en) in list.iter().enumerate() {
        bycol.entry(en.v.as_str()).or_default().push(k);
    }
    // a use node's adjoint terms land on its argument columns (§9.3), after
    // the bands', use nodes in node order
    let refs = d.ctx.refs.clone();
    let ushapes = d.ctx.shapes.clone();
    let lands = |o: &str| landing.get(o).map_or(&[][..], Vec::as_slice);
    let ushape = |o: &str| ushapes.get(o).cloned().unwrap_or_default();
    let covered = |o: &str, ms: &IoMap| -> R<bool> {
        for (n, _, _) in lands(o) {
            if !ms.contains_key(n)
                && use_covers(refs.as_ref().unwrap(), &pp.uses[n], o, &ushape(o))?
            {
                return Ok(true);
            }
        }
        Ok(false)
    };
    let sup = |o: &str| -> R<Vec<Value>> {
        let ls = lands(o);
        if ls.is_empty() {
            return Ok(Vec::new());
        }
        use_support_terms(refs.as_ref().unwrap(), &pp.uses, ls, o, &ushape(o))
    };
    let adj = |c: &str| -> R<Vec<Value>> {
        lands(c)
            .iter()
            .map(|(n, p, _)| {
                adjoint_term(
                    refs.as_ref().unwrap(),
                    &pp.uses[n],
                    p,
                    &vbar[n],
                    gn.contains(n),
                )
            })
            .collect()
    };
    let masks = cotangent_support(
        &mut d, &mut taken, &list, &coefs, &defs, &pp.rev, &bycol, covered, sup,
    )?;
    let term = |k: usize, a: Wrt, ctx: &Ctx| -> R<Option<Value>> {
        let en = list[k];
        let cot = sread(
            lookup(&vbar, &lam, pp.is_node(&en.u), &en.u)?,
            rho(&en.band),
        );
        vjp_supported_term(
            en,
            &coefs[k],
            cot,
            ctx,
            a,
            &taken,
            gn.contains(&en.u),
            support_read(&masks, &en.u, || rho(&en.band)),
            false,
            (&coefs[k], &defs),
        )
    };
    for o in &pp.rev {
        let mut terms = Vec::new();
        for &k in bycol.get(o.as_str()).map_or(&[][..], Vec::as_slice) {
            if let Some(t) = term(k, Wrt::States, &d.ctx)? {
                terms.push(t);
            }
        }
        terms.extend(adj(o)?);
        let rhs = if terms.is_empty() {
            zeros(&shape_of(&d.ctx, o))
        } else {
            sfold("+", terms)
        };
        d.node(&vbar[o], o, rhs);
    }
    let owner: Vec<(usize, &str)> = list
        .iter()
        .enumerate()
        .filter(|(_, en)| !pp.is_node(&en.v))
        .map(|(k, en)| (k, en.v.as_str()))
        .collect();
    d.outputs_extra(&out, &owner, |k, ctx| term(k, wrt, ctx), adj)?;
    let io = VjpIo {
        model: model.into(),
        lam,
        vjp: out,
    };
    Ok((d.finish(model)?, io))
}

// ── second order (§9.4) by forward-over-reverse through the nodes ──────────

/// The second-order bands of a pair (§9.4): for each band of the first
/// pass's band list, in order, the bands of its coefficient with respect to
/// every column of the second pass it reads (a target or a column observed
/// of that pass, in code-point order), nothing composed. The second pass's
/// column observed a column index needs are inlined into the coefficient
/// first.
fn second_direct(st2: &Steps, a2: Wrt, list1: &[&JacEntry], ctx: &Ctx) -> R<Vec<JacEntry2>> {
    let mut out = Vec::new();
    for en in list1 {
        let b = &en.band;
        let n = b.cidx.len();
        let b0 = if st2.inline.is_empty() {
            b.clone()
        } else {
            let coef = with_layer(&ctx.refs, || {
                crate::inline::inline_observed_aligned(
                    &b.coef,
                    &st2.inline,
                    &mut None,
                    &ctx.shapes,
                    &st2.obs,
                    &st2.scalars,
                    &ctx.axes,
                )
            })
            .map_err(|e| BandError(e.0))?;
            Band { coef, ..b.clone() }
        };
        let mut xs: Vec<String> = free_variables(&b0.coef)
            .into_iter()
            .filter(|v| st2.targets.contains(v) || st2.cols.contains(v))
            .collect();
        xs.sort();
        for x in &xs {
            let occ = RefCell::new(OccIndex::new(x));
            let mut sm = SimpMemo::default();
            for y in merge_bands(coef_bands(&b0, x, ctx, &occ, &mut sm)?) {
                out.push(JacEntry2 {
                    u: en.u.clone(),
                    v: en.v.clone(),
                    w: x.clone(),
                    band: normalize_band(&y),
                    ncol: n,
                });
            }
        }
    }
    if a2.has_columns() {
        for en in &out {
            if st2.targets.contains(&en.w) {
                check_closed_col2(en)?;
            }
        }
    }
    intern_entries(out.iter_mut().map(|en| &mut en.band));
    Ok(out)
}

/// The second-order product document of spec §9.4 for the supplied
/// `entries`, evaluated on `stages` stage pairs. Build the entries with
/// [`crate::jacobian_bands2_view`] on the same view and forcing set, or pass
/// a subset to restrict the contraction. [`HvpForm::Symmetric`] scatters by
/// the first column and requires a `(states, states)` pair.
/// Use [`hvp_document_view`] to build the product without supplying entries.
pub fn hvp_document(
    sv: &SysView,
    entries: &[JacEntry2],
    wrt: (Wrt, Wrt),
    stages: usize,
    form: HvpForm,
    opts: &ProductOptions,
) -> R<(Value, HvpIo)> {
    build_hvp_document(sv, Some(entries), wrt, stages, form, opts)
}

/// The second-order product document of spec §9.4, computed from a system
/// view. It contracts the direct bands forward-over-reverse through the
/// observed graph. For an active recurrence it builds the second-order bands
/// and uses the extended system's sweeps.
pub fn hvp_document_view(
    sv: &SysView,
    wrt: (Wrt, Wrt),
    stages: usize,
    form: HvpForm,
    opts: &ProductOptions,
) -> R<(Value, HvpIo)> {
    build_hvp_document(sv, None, wrt, stages, form, opts)
}

fn build_hvp_document(
    sv: &SysView,
    entries: Option<&[JacEntry2]>,
    wrt: (Wrt, Wrt),
    stages: usize,
    form: HvpForm,
    opts: &ProductOptions,
) -> R<(Value, HvpIo)> {
    let (a1, a2) = axis_pair(wrt)?;
    if form == HvpForm::Symmetric && (a1, a2) != (Wrt::States, Wrt::States) {
        return Err(BandError(format!(
            "the symmetric form needs a (states, states) pair, got ({}, {})",
            a1.as_str(),
            a2.as_str()
        )));
    }
    if stages < 1 {
        return Err(BandError(
            "a contraction needs at least one stage, got 0".into(),
        ));
    }
    let model = match form {
        HvpForm::Contract => "HvpEval",
        HvpForm::Symmetric => "HvpEvalSymmetric",
    };
    let pair = (a1, a2);
    let info = rec_info(sv)?;
    let mut t12 = targets(sv, a1, opts.forcing, &info.obs)?;
    t12.extend(targets(sv, a2, opts.forcing, &info.obs)?);
    if !through_recurrence(&info, &t12) {
        return match entries {
            Some(entries) => {
                let ext = ExtendedBands::default();
                hvp_sweeps(sv, entries, (&ext, &ext), pair, stages, form, model, opts)
            }
            None => hvp_reverse(sv, &info, pair, stages, form, model, opts),
        };
    }
    let Some((e1, e2)) = pair_extended(sv, pair, opts.forcing)? else {
        return Err(BandError(
            "no active recurrence on the pair: the contraction is the reverse sweep's".into(),
        ));
    };
    let e2 = e2.as_ref().unwrap_or(&e1);
    let computed;
    let entries = match entries {
        Some(entries) => entries,
        None => {
            computed = crate::jacobian_bands2_view(sv, pair, opts.forcing)?;
            &computed
        }
    };
    hvp_sweeps(sv, entries, (&e1, e2), pair, stages, form, model, opts)
}

/// The §9.4 contraction without an active recurrence: per stage, the
/// tangent of the stage vector and the cotangent of the stage cotangent
/// through the first pass's nodes; the second-order bands contracted with
/// them, scattered by their second column (the first, `Symmetric`) onto an
/// output or the second-order cotangent `_hbar_<o>` of a second-pass node,
/// which that pass's direct bands carry back to its columns.
fn hvp_reverse(
    sv: &SysView,
    info: &RecInfo,
    (a1, a2): (Wrt, Wrt),
    stages: usize,
    form: HvpForm,
    model: &str,
    opts: &ProductOptions,
) -> R<(Value, HvpIo)> {
    let same = a1 == a2;
    let mut p1 = product_pass(sv, a1, opts.forcing, info, false)?;
    let mut p2o = if same {
        None
    } else {
        Some(product_steps(sv, a2, opts.forcing, info)?)
    };
    let mut ctx = p1.st.ctx.clone();
    if let Some(p2) = &p2o {
        for (k, v) in &p2.ctx.shapes {
            ctx.shapes.insert(k.clone(), v.clone());
        }
    }
    let sym = form == HvpForm::Symmetric;
    // the column each second-order band scatters by, and the one it gathers
    let scat = |en: &JacEntry2| -> String {
        if sym {
            en.v.clone()
        } else {
            en.w.clone()
        }
    };
    let gath = |en: &JacEntry2| -> String {
        if sym {
            en.w.clone()
        } else {
            en.v.clone()
        }
    };
    let e2 = {
        let list1 = p1.band_list();
        second_direct(p2o.as_ref().unwrap_or(&p1.st), a2, &list1, &ctx)?
    };
    // the second pass's nodes: those a second-order band scatters onto, and
    // every node their direct bands reach in that pass
    let rows2 = {
        let st2 = match &mut p2o {
            Some(st2) => st2,
            None => &mut p1.st,
        };
        let mut seeds: Vec<String> = e2
            .iter()
            .map(scat)
            .filter(|c| st2.cols.contains(c))
            .collect();
        seeds.sort();
        seeds.dedup();
        let nodes = node_closure(st2, &[], &seeds)?;
        check_product_columns(a2, st2, nodes.values().flatten())?;
        nodes
    };
    let (_, rev2) = node_orders(&rows2)?;
    let p1 = &p1;
    let list1 = p1.band_list();
    if sym {
        for en in &e2 {
            if p1.st.cols.contains(&en.w) && !p1.is_node(&en.w) {
                return Err(BandError(format!(
                    "second-order band of `{}` reads observed `{}`, which no first-order band \
                     reaches (esm-jacobian-spec.md §9.4)",
                    en.u, en.w
                )));
            }
        }
    }
    // Only the tangents and cotangents the contraction reads (§9.4): the
    // first-pass nodes a second-order band gathers, with every node they
    // depend on, and the nodes that are a second-order band's row, with
    // every node that reads them.
    let tanset = node_reach(
        p1,
        e2.iter().map(gath).filter(|g| p1.is_node(g)).collect(),
        true,
    );
    let cotset = node_reach(
        p1,
        e2.iter()
            .filter(|en| p1.is_node(&en.u))
            .map(|en| en.u.clone())
            .collect(),
        false,
    );
    let tnodes: Vec<&String> = p1.nodes.iter().filter(|o| tanset.contains(*o)).collect();
    let cnodes: Vec<&String> = p1.rev.iter().filter(|o| cotset.contains(*o)).collect();
    // the first list's bands they read: a tangent's own, and those onto a
    // cotangent's node (indices into `list1`)
    let sel: Vec<usize> = (0..list1.len())
        .filter(|&k| tanset.contains(&list1[k].u) || cotset.contains(&list1[k].v))
        .collect();
    let pos: HashMap<usize, usize> = sel.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    // where each first-pass node's own bands start in `list1`
    let mut start: HashMap<&str, usize> = HashMap::new();
    let mut at = p1.rows.len();
    for o in &p1.nodes {
        start.insert(o.as_str(), at);
        at += p1.node_rows[o].len();
    }
    // the back bands; when the passes are one, a node's bands are the first
    // pass's, and those already listed are read from the first list
    let mut back_src: Vec<(Option<usize>, &JacEntry)> = Vec::new();
    for o in &rev2 {
        if same && p1.is_node(o) {
            let s0 = start[o.as_str()];
            for j in 0..p1.node_rows[o].len() {
                back_src.push((Some(s0 + j), list1[s0 + j]));
            }
        } else {
            back_src.extend(rows2[o].iter().map(|en| (None, en)));
        }
    }
    let in_sel = |k: &Option<usize>| k.is_some_and(|k| pos.contains_key(&k));
    let n2 = e2.len();
    let ns = sel.len();
    let mut bands: Vec<&Band> = e2.iter().map(|en| &en.band).collect();
    bands.extend(sel.iter().map(|&k| &list1[k].band));
    bands.extend(
        back_src
            .iter()
            .filter(|(k, _)| !in_sel(k))
            .map(|(_, en)| &en.band),
    );
    let (mut d, coefs, defs) = product_base(sv, model, &bands, opts, Some(ctx), Some(&bands))?;
    let c2s = &coefs[..n2];
    let c1s = &coefs[n2..n2 + ns];
    let mut back: Vec<(&JacEntry, &Expr)> = Vec::new();
    let mut k2 = n2 + ns;
    for (k, en) in &back_src {
        match k.and_then(|k| pos.get(&k)) {
            Some(&i) => back.push((en, &c1s[i])),
            None => {
                back.push((en, &coefs[k2]));
                k2 += 1;
            }
        }
    }
    let mut taken = doc_names(&d.doc, &d.model);
    let states = view_states(sv, &observed_defs(sv)?);
    let cols1 = if a1 == Wrt::Time {
        vec!["t".to_string()]
    } else {
        states.clone()
    };
    let mut mu: Vec<IoMap> = Vec::new();
    let mut w: Vec<IoMap> = Vec::new();
    for i in 1..=stages {
        let mut alloc = |cols: &[String], tag: &str| -> IoMap {
            cols.iter()
                .map(|c| (c.clone(), fresh(&mut taken, &format!("_{tag}{i}_{c}"))))
                .collect()
        };
        mu.push(alloc(&states, "mu"));
        w.push(alloc(&cols1, "w"));
    }
    let mut vdot: Vec<IoMap> = Vec::new();
    let mut vbar: Vec<IoMap> = Vec::new();
    for i in 1..=stages {
        let mut alloc = |os: &[&String], tag: &str| -> IoMap {
            os.iter()
                .map(|o| ((*o).clone(), fresh(&mut taken, &format!("_{tag}{i}_{o}"))))
                .collect()
        };
        vdot.push(alloc(&tnodes, "vdot"));
        vbar.push(alloc(&cnodes, "vbar"));
    }
    let hbar: IoMap = rev2
        .iter()
        .map(|o| (o.clone(), fresh(&mut taken, &format!("_hbar_{o}"))))
        .collect();
    let cols2 = match form {
        HvpForm::Contract => column_vars(sv, a2, opts.forcing)?,
        HvpForm::Symmetric => states,
    };
    let out: IoMap = cols2
        .into_iter()
        .map(|c| {
            let nm = fresh(&mut taken, &format!("_hvp_{c}"));
            (c, nm)
        })
        .collect();
    for (mi, wi) in mu.iter().zip(&w) {
        for (r, nm) in mi {
            d.declare(nm, r, None);
        }
        for (c, nm) in wi {
            d.declare(nm, c, None);
        }
    }
    let sel_e: Vec<&JacEntry> = sel.iter().map(|&k| list1[k]).collect();
    let mut byrow: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut bycol: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, en) in sel_e.iter().enumerate() {
        byrow.entry(en.u.as_str()).or_default().push(k);
        bycol.entry(en.v.as_str()).or_default().push(k);
    }
    let node1 = |v: &str| p1.is_node(v);
    // per stage, the cotangent at a row and the direction at a column
    let cot = |i: usize, en: &JacEntry| -> R<Value> {
        Ok(sread(
            lookup(&vbar[i], &mu[i], node1(&en.u), &en.u)?,
            rho(&en.band),
        ))
    };
    let cot2 = |i: usize, en: &JacEntry2| -> R<Value> {
        Ok(sread(
            lookup(&vbar[i], &mu[i], node1(&en.u), &en.u)?,
            rho(&en.band),
        ))
    };
    let dirr = |i: usize, v: &str, ci: &[Expr]| -> R<Value> {
        Ok(sread(lookup(&vdot[i], &w[i], node1(v), v)?, ser_all(ci)))
    };
    let strong1 = |en: &JacEntry| strong_gather(p1, en);
    let g1 = guarded_nodes(&sel_e, &cnodes, None);
    let axis1 = |en: &JacEntry| if node1(&en.v) { Wrt::States } else { a1 };
    let mask_nodes = tangent_mask_nodes(&d.ctx, &sel_e, &tnodes, &byrow);
    let tmasks = tangent_support(
        &mut d,
        &mut taken,
        &sel_e,
        c1s,
        &defs,
        &mask_nodes,
        &byrow,
        axis1,
    )?;
    let cmasks = cotangent_support(
        &mut d,
        &mut taken,
        &sel_e,
        c1s,
        &defs,
        &cnodes,
        &bycol,
        |_, _| Ok(false),
        |_| Ok(Vec::new()),
    )?;
    for i in 0..stages {
        let dir = |en: &JacEntry| -> R<(String, Wrt)> {
            let node = node1(&en.v);
            let nm = lookup(&vdot[i], &w[i], node, &en.v)?.to_string();
            Ok((nm, if node { Wrt::States } else { a1 }))
        };
        for o in &tnodes {
            let ks = byrow.get(o.as_str()).map_or(&[][..], Vec::as_slice);
            let rhs = gather_sum(&sel_e, c1s, ks, dir, &d.ctx, o, strong1, &tmasks)?;
            d.node(&vdot[i][o.as_str()], o, rhs);
        }
        for o in &cnodes {
            let mut terms = Vec::new();
            for &k in bycol.get(o.as_str()).map_or(&[][..], Vec::as_slice) {
                let en = sel_e[k];
                let strong = g1.contains(&en.u);
                if let Some(t) = vjp_supported_term(
                    en,
                    &c1s[k],
                    cot(i, en)?,
                    &d.ctx,
                    Wrt::States,
                    &taken,
                    strong,
                    support_read(&cmasks, &en.u, || rho(&en.band)),
                    false,
                    (&c1s[k], &defs),
                )? {
                    terms.push(t);
                }
            }
            let rhs = if terms.is_empty() {
                zeros(&shape_of(&d.ctx, o))
            } else {
                sfold("+", terms)
            };
            d.node(&vbar[i][o.as_str()], o, rhs);
        }
    }
    let node2 = |v: &str| rows2.contains_key(v);
    // guards (§9.1): a second-order coefficient with a guard is strong over
    // a node's tangent it multiplies, and a cotangent a guard can make zero
    // is strong over the rest of its product
    let sz = |c2: &Expr, z1: bool, x: Option<Value>, mut body: Value| -> Value {
        if z1 {
            body = strong_zero(ser_expr(c2), body);
        }
        match x {
            None => body,
            Some(x) => strong_zero(x, body),
        }
    };
    let zc = |en: &JacEntry2, v: &str| holds_guard(&en.band.coef) && node1(v);
    let term2 = |k: usize, ctx: &Ctx, taken: &HashSet<String>, support: bool| -> R<Option<Value>> {
        let en = &e2[k];
        let b = &en.band;
        let coef = &c2s[k];
        let (ci, c2) = (en.col_idx(), en.col2_idx());
        let (outv, sci, inv, gci) = if sym {
            (&en.v, ci, &en.w, c2)
        } else {
            (&en.w, c2, &en.v, ci)
        };
        let ga = if sym || node1(inv) { Wrt::States } else { a1 };
        let sa = if sym || node2(outv) { Wrt::States } else { a2 };
        let cmask = support_read(&cmasks, &en.u, || rho(b));
        let tmask = support_read(&tmasks, inv, || ser_all(gci));
        let shape1 = shape_of(ctx, inv);
        let g = if has_names(b) {
            ghost_conjuncts(b, inv, gci, &shape1, ga)?
        } else if point_in_extent(b, inv, gci, &shape1, ga)? {
            Vec::new()
        } else {
            return Ok(None);
        };
        let mut bodynames = names_of(std::iter::once(coef).chain(ci).chain(c2));
        bodynames.extend(row_names(b));
        let gz = g1.contains(&en.u);
        let body = if support {
            bodynames.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
            support_value(
                b,
                [
                    cmask.clone(),
                    tmask.clone(),
                    coefficient_support_hoisted(&b.coef, coef, &defs),
                ],
            )
        } else if !sym {
            let mm = sfold(
                "+",
                (0..stages)
                    .map(|i| {
                        let p = sop("*", vec![cot2(i, en)?, dirr(i, &en.v, ci)?]);
                        Ok(if gz { strong_zero(cot2(i, en)?, p) } else { p })
                    })
                    .collect::<R<_>>()?,
            );
            sz(
                coef,
                zc(en, &en.v),
                gz.then(|| mm.clone()),
                sop("*", vec![ser_expr(coef), mm.clone()]),
            )
        } else {
            sfold(
                "+",
                (0..stages)
                    .map(|i| {
                        let p = sop("*", vec![cot2(i, en)?, ser_expr(coef), dirr(i, &en.w, c2)?]);
                        let x = if gz { Some(cot2(i, en)?) } else { None };
                        Ok(sz(coef, zc(en, &en.w), x, p))
                    })
                    .collect::<R<_>>()?,
            )
        };
        scatter_term(
            b,
            coef,
            outv,
            sci,
            &shape_of(ctx, outv),
            sa,
            g,
            if support {
                body
            } else {
                on_support(
                    body,
                    [
                        cmask,
                        tmask,
                        coefficient_support_hoisted(&b.coef, coef, &defs),
                    ],
                )
            },
            &bodynames,
            taken,
            Some(ctx),
        )
    };
    // the second-pass nodes whose second-order cotangent a guard can make
    // zero: a second-order band with a guard or read from a cotangent a
    // guard can make zero lands on it, or a back band with a guard or read
    // from such a node; the back terms read from it are strong in it
    let mut at2: HashMap<String, Vec<usize>> = HashMap::new();
    let mut atback: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, en) in e2.iter().enumerate() {
        at2.entry(scat(en)).or_default().push(k);
    }
    for (k, (en, _)) in back.iter().enumerate() {
        atback.entry(en.v.as_str()).or_default().push(k);
    }
    let mut g2: HashSet<String> = HashSet::new();
    for o in &rev2 {
        let hit = at2.get(o).into_iter().flatten().any(|&k| {
            let en = &e2[k];
            holds_guard(&en.band.coef) || g1.contains(&en.u)
        }) || atback.get(o.as_str()).into_iter().flatten().any(|&k| {
            let (en, _) = back[k];
            holds_guard(&en.band.coef) || g2.contains(&en.u)
        });
        if hit {
            g2.insert(o.clone());
        }
    }
    let mut hmasks = IoMap::new();
    let back_term = |k: usize,
                     a: Wrt,
                     ctx: &Ctx,
                     taken: &HashSet<String>,
                     hmasks: &IoMap,
                     support: bool|
     -> R<Option<Value>> {
        let (en, coef) = back[k];
        let l = sread(io_name(&hbar, &en.u)?, rho(&en.band));
        vjp_supported_term(
            en,
            coef,
            l,
            ctx,
            a,
            taken,
            g2.contains(&en.u),
            support_read(hmasks, &en.u, || rho(&en.band)),
            support,
            (coef, &defs),
        )
    };
    let ctx = d.ctx.clone();
    for o in &rev2 {
        let i2 = at2.get(o).map_or(&[][..], Vec::as_slice);
        let ib = atback.get(o.as_str()).map_or(&[][..], Vec::as_slice);
        let shape = shape_of(&ctx, o);
        let full2 = i2.iter().any(|&k| {
            let en = &e2[k];
            let (v, ci, sci) = if sym {
                (&en.w, en.col2_idx(), en.col_idx())
            } else {
                (&en.v, en.col_idx(), en.col2_idx())
            };
            !cmasks.contains_key(&en.u)
                && !tmasks.contains_key(v)
                && !holds_guard(&en.band.coef)
                && column_inside(&en.band, ci, &shape_of(&ctx, v))
                && covers_column(&en.band, sci, &shape)
        });
        let fullback = ib.iter().any(|&k| {
            let (en, _) = back[k];
            !hmasks.contains_key(&en.u)
                && !holds_guard(&en.band.coef)
                && covers_column(&en.band, &en.band.cidx, &shape)
        });
        if !full2 && !fullback {
            let mut terms = Vec::new();
            for &k in i2 {
                if let Some(t) = term2(k, &ctx, &taken, true)? {
                    terms.push(t);
                }
            }
            for &k in ib {
                if let Some(t) = back_term(k, Wrt::States, &ctx, &taken, &hmasks, true)? {
                    terms.push(t);
                }
            }
            mask_node(
                &mut hmasks,
                o,
                "_hbar_support",
                terms,
                Vec::new(),
                &mut d,
                &mut taken,
            );
        }
        let mut terms = Vec::new();
        for &k in i2 {
            if let Some(t) = term2(k, &ctx, &taken, false)? {
                terms.push(t);
            }
        }
        for &k in ib {
            if let Some(t) = back_term(k, Wrt::States, &ctx, &taken, &hmasks, false)? {
                terms.push(t);
            }
        }
        let rhs = if terms.is_empty() {
            zeros(&shape_of(&ctx, o))
        } else {
            sfold("+", terms)
        };
        d.node(&hbar[o], o, rhs);
    }
    let scats: Vec<String> = e2.iter().map(scat).collect();
    let mut owner: Vec<(usize, &str)> = scats
        .iter()
        .enumerate()
        .filter(|(_, c)| !node2(c))
        .map(|(k, c)| (k, c.as_str()))
        .collect();
    owner.extend(
        back.iter()
            .enumerate()
            .filter(|(_, (en, _))| !node2(&en.v))
            .map(|(k, (en, _))| (n2 + k, en.v.as_str())),
    );
    let a_back = if sym { Wrt::States } else { a2 };
    d.outputs_at(&out, &owner, |k, ctx| {
        if k < n2 {
            term2(k, ctx, &taken, false)
        } else {
            back_term(k - n2, a_back, ctx, &taken, &hmasks, false)
        }
    })?;
    let io = HvpIo {
        model: model.into(),
        mu,
        w,
        hvp: out,
    };
    Ok((d.finish(model)?, io))
}

// ── recurrences: tangent and adjoint sweeps (§9.7) ──────────────────────────

/// The forcing-set check of a sweep document's `entries`: materialized
/// bands or the extended system's rows, so a column may be a target or an
/// active recurrence.
fn check_sweep_columns(
    sv: &SysView,
    ext: &ExtendedBands,
    entries: &[JacEntry],
    wrt: Wrt,
    opts: &ProductOptions,
) -> R<()> {
    let cols: IoMap = column_vars(sv, wrt, opts.forcing)?
        .into_iter()
        .map(|c| (c.clone(), c))
        .collect();
    check_columns(
        &cols,
        entries
            .iter()
            .map(|en| en.v.as_str())
            .filter(|v| !ext.is_recurrence(v)),
        wrt,
    )
}

/// The extended system of axis `wrt` (spec §4.5).
/// Empty (no pass run) when the view has no recurrence at all.
fn extended_for(sv: &SysView, wrt: Wrt, forcing: Option<&[String]>) -> R<ExtendedBands> {
    let ctx = ctx_of(sv)?;
    let obs = observed_defs(sv)?;
    if recurrences(sv, &obs, &ctx)?.is_empty() {
        return Ok(ExtendedBands::default());
    }
    extended_pass(sv, &ctx, &obs, wrt, forcing, &[], true)
}

/// The two extended systems of a pair with an active recurrence: the first
/// axis's (state rows and recurrence rows, seeded with the second axis's
/// targets, as [`crate::jacobian_bands2`] differentiates it) and the second
/// axis's (its recurrence rows carry the adjoint back to the second axis's
/// columns), both over the recurrences that move with either axis — the
/// second `None` on a pair of one axis, whose second pass is the first.
/// `None` without an active recurrence.
fn pair_extended(
    sv: &SysView,
    (a1, a2): (Wrt, Wrt),
    forcing: Option<&[String]>,
) -> R<Option<(ExtendedBands, Option<ExtendedBands>)>> {
    let ctx = ctx_of(sv)?;
    let obs = observed_defs(sv)?;
    if recurrences(sv, &obs, &ctx)?.is_empty() {
        return Ok(None);
    }
    let t1 = targets(sv, a1, forcing, &obs)?;
    let t2 = targets(sv, a2, forcing, &obs)?;
    let e1 = extended_pass(sv, &ctx, &obs, a1, forcing, &t2, false)?;
    if e1.recurrences.is_empty() {
        return Ok(None);
    }
    let e2 = if a1 == a2 {
        None
    } else {
        Some(extended_pass(sv, &ctx, &obs, a2, forcing, &t1, false)?)
    };
    Ok(Some((e1, e2)))
}

/// The index expressions of a read of `v` at `ci` from band `b` as `Expr`
/// conjuncts of §9.1's ghost rule (the forcing axis refuses a ghost).
fn ghost_exprs(
    b: &Band,
    v: &str,
    ci: &[Expr],
    ci_sub: &[Expr],
    shape: &[i64],
    wrt: Wrt,
) -> R<Vec<Expr>> {
    if !needs_ghost(b, v, ci, shape, wrt)? {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for (e, n) in ci_sub.iter().zip(shape) {
        out.push(crate::helpers::op(">=", vec![e.clone(), Expr::Integer(1)]));
        out.push(crate::helpers::op("<=", vec![e.clone(), Expr::Integer(*n)]));
    }
    Ok(out)
}

/// A band with its coefficient replaced (the hoisted one).
fn with_coef(b: &Band, coef: &Expr) -> Band {
    Band {
        coef: coef.clone(),
        ..b.clone()
    }
}

/// `index(v, idx…)` (bare for a scalar) as an `Expr`.
fn eread(v: &str, idx: Vec<Expr>) -> Expr {
    if idx.is_empty() {
        return Expr::Variable(v.into());
    }
    let mut args = vec![Expr::Variable(v.into())];
    args.extend(idx);
    crate::helpers::op("index", args)
}

/// The row point of `b` as index expressions.
fn rho_e(b: &Band) -> Vec<Expr> {
    b.ridx
        .iter()
        .map(|r| match r {
            RIdx::Name(s) => Expr::Variable(s.clone()),
            RIdx::Fixed(n) => Expr::Integer(*n),
        })
        .collect()
}

/// The forward sweep variable of `rec` (`target`): its own bands among
/// `rows` (with their hoisted coefficients `coefs`), reading a target
/// column through `dir` and another recurrence's sweep through `sweeps`.
#[allow(clippy::too_many_arguments)]
fn tangent(
    rec: &Recurrence,
    rows: &[&JacEntry],
    coefs: &[Expr],
    target: &str,
    dir: &IoMap,
    sweeps: &IoMap,
    ctx: &Ctx,
    wrt: Wrt,
) -> R<Value> {
    let mut own = Vec::new();
    let mut cols = Vec::new();
    for (en, c) in rows.iter().zip(coefs) {
        if en.u == rec.name {
            own.push(with_coef(&en.band, c));
            cols.push(en.v.as_str());
        }
    }
    let own_refs: Vec<&Band> = own.iter().collect();
    let col = |b: &Band, c: &str, ci: Vec<Expr>| -> R<Option<(Expr, Vec<Expr>)>> {
        let shape = shape_of(ctx, c);
        let (nm, w) = match sweeps.get(c) {
            Some(nm) => (nm.as_str(), Wrt::States),
            None => (io_name(dir, c)?, wrt),
        };
        let conds = ghost_exprs(b, c, &b.cidx, &ci, &shape, w)?;
        Ok(Some((eread(nm, ci), conds)))
    };
    // the sweep variable of `rec` itself, or of a group peer it reads
    let carried = |c: &str| {
        if c == rec.name {
            Some(target.to_string())
        } else {
            sweeps.get(c).cloned()
        }
    };
    let e = forward_sweep(rec, &own_refs, &cols, &carried, &col, &Expr::Number(0.0))?;
    Ok(ser_expr(&e))
}

/// The adjoint sweep variable of `rec` (`targets[rec]`, reversed axis) fed
/// by the cotangent source `src` (a variable of `rec`'s shape): `rec`'s
/// self bands among `rows`, and the bands on `rec` of each member of its
/// group (esm-spec §4.3.1.2), which read that member's adjoint sweep.
fn adjoint(
    rec: &Recurrence,
    rows: &[&JacEntry],
    coefs: &[Expr],
    targets: &IoMap,
    src: &str,
) -> R<Value> {
    let own: Vec<(Band, &str, &str)> = rows
        .iter()
        .zip(coefs)
        .filter(|(en, _)| en.v == rec.name && rec.carries(&en.u))
        .map(|(en, c)| {
            Ok((
                with_coef(&en.band, c),
                en.u.as_str(),
                io_name(targets, &en.u)?,
            ))
        })
        .collect::<R<_>>()?;
    let refs: Vec<(&Band, &str, &str)> = own.iter().map(|(b, u, t)| (b, *u, *t)).collect();
    let frame: Vec<Expr> = rec
        .frame
        .iter()
        .map(|f| Expr::Variable(f.clone()))
        .collect();
    let e = adjoint_sweep(
        rec,
        &refs,
        reversed_read(rec, src, frame),
        &Expr::Number(0.0),
    )?;
    Ok(ser_expr(&e))
}

/// A cotangent read at the row point of `b`: a plain input (`plain`, a
/// state row) or a reversed adjoint sweep (`rev`, a recurrence row).
fn cot_read(b: &Band, u: &str, plain: &IoMap, rev: &IoMap, ext: &ExtendedBands) -> R<Value> {
    match (ext.recurrence(u), rev.get(u)) {
        (Some(rec), Some(nm)) => Ok(ser_expr(&reversed_read(rec, nm, rho_e(b)))),
        _ => Ok(sread(io_name(plain, u)?, rho(b))),
    }
}

/// The cotangent source of recurrence `v`: Σ over the bands reading `v`
/// (`entries`, other than `v`'s own) of `coef · λ[row]`, scattered onto
/// `v`'s cells (an equality-filter scatter, §9.3); zero when none reads it.
#[allow(clippy::too_many_arguments)]
fn cot_source(
    v: &str,
    entries: &[&JacEntry],
    coefs: &[Expr],
    lam: &IoMap,
    rev: &IoMap,
    ext: &ExtendedBands,
    ctx: &Ctx,
    taken: &HashSet<String>,
) -> R<Value> {
    let mut terms = Vec::new();
    // a member of `v`'s group (or `v` itself) reaches `v` inside the
    // adjoint sweep, not through its source
    let carried = |u: &str| ext.recurrence(v).is_some_and(|r| r.carries(u));
    for (en, c) in entries.iter().zip(coefs) {
        if en.v != v || carried(&en.u) {
            continue;
        }
        let l = cot_read(&en.band, &en.u, lam, rev, ext)?;
        if let Some(t) = vjp_term_read(en, c, l, ctx, Wrt::States, taken, false)? {
            terms.push(t);
        }
    }
    Ok(if terms.is_empty() {
        zeros(&shape_of(ctx, v))
    } else {
        sfold("+", terms)
    })
}

/// Fresh names `_<tag><stage>_<V>` for every recurrence, in order.
fn rec_names(taken: &mut HashSet<String>, ext: &ExtendedBands, tag: &str) -> IoMap {
    ext.recurrences
        .iter()
        .map(|r| (r.name.clone(), fresh(taken, &format!("_{tag}_{}", r.name))))
        .collect()
}

fn jvp_sweeps(
    sv: &SysView,
    ext: &ExtendedBands,
    rows: &[JacEntry],
    wrt: Wrt,
    opts: &ProductOptions,
) -> R<(Value, JvpIo)> {
    let model = "JvpEval";
    let all: Vec<&JacEntry> = rows.iter().chain(&ext.rec_rows).collect();
    let bands: Vec<&Band> = all.iter().map(|en| &en.band).collect();
    let (mut d, coefs, _) = product_base(sv, model, &bands, opts, None, None)?;
    let mut taken = doc_names(&d.doc, &d.model);
    let vin: IoMap = column_vars(sv, wrt, opts.forcing)?
        .into_iter()
        .map(|c| {
            let nm = fresh(&mut taken, &format!("_v_{c}"));
            (c, nm)
        })
        .collect();
    let vdot = rec_names(&mut taken, ext, "vdot");
    let out: IoMap = view_states(sv, &observed_defs(sv)?)
        .into_iter()
        .map(|r| {
            let nm = fresh(&mut taken, &format!("_jvp_{r}"));
            (r, nm)
        })
        .collect();
    for (c, nm) in &vin {
        d.declare(nm, c, None);
    }
    let nrow = rows.len();
    for rec in &ext.recurrences {
        let e = tangent(
            rec,
            &all[nrow..],
            &coefs[nrow..],
            &vdot[&rec.name],
            &vin,
            &vdot,
            &d.ctx,
            wrt,
        )?;
        d.observe(&vdot[&rec.name], &rec.name, e);
    }
    let owner: Vec<&str> = rows.iter().map(|en| en.u.as_str()).collect();
    d.outputs(&out, &owner, |k, ctx| {
        let en = &rows[k];
        match vdot.get(&en.v) {
            Some(nm) => jvp_term(en, &coefs[k], nm, ctx, Wrt::States, false),
            None => jvp_term(en, &coefs[k], io_name(&vin, &en.v)?, ctx, wrt, false),
        }
    })?;
    let io = JvpIo {
        model: model.into(),
        v: vin,
        jvp: out,
    };
    Ok((d.finish(model)?, io))
}

fn vjp_sweeps(
    sv: &SysView,
    ext: &ExtendedBands,
    rows: &[JacEntry],
    wrt: Wrt,
    opts: &ProductOptions,
) -> R<(Value, VjpIo)> {
    let model = "VjpEval";
    let all: Vec<&JacEntry> = rows.iter().chain(&ext.rec_rows).collect();
    let bands: Vec<&Band> = all.iter().map(|en| &en.band).collect();
    let (mut d, coefs, _) = product_base(sv, model, &bands, opts, None, None)?;
    let mut taken = doc_names(&d.doc, &d.model);
    let lam: IoMap = view_states(sv, &observed_defs(sv)?)
        .into_iter()
        .map(|r| {
            let nm = fresh(&mut taken, &format!("_lam_{r}"));
            (r, nm)
        })
        .collect();
    let vbar = rec_names(&mut taken, ext, "vbar");
    let vrev = rec_names(&mut taken, ext, "vrev");
    let out: IoMap = column_vars(sv, wrt, opts.forcing)?
        .into_iter()
        .map(|c| {
            let nm = fresh(&mut taken, &format!("_vjp_{c}"));
            (c, nm)
        })
        .collect();
    for (r, nm) in &lam {
        d.declare(nm, r, None);
    }
    let nrow = rows.len();
    for rec in &ext.recurrences {
        let v = &rec.name;
        let src = cot_source(v, &all, &coefs, &lam, &vrev, ext, &d.ctx, &taken)?;
        d.observe(&vbar[v], v, src);
        let e = adjoint(rec, &all[nrow..], &coefs[nrow..], &vrev, &vbar[v])?;
        d.observe(&vrev[v], v, e);
    }
    let owner: Vec<&str> = all.iter().map(|en| en.v.as_str()).collect();
    d.outputs(&out, &owner, |k, ctx| {
        let en = all[k];
        let l = cot_read(&en.band, &en.u, &lam, &vrev, ext)?;
        if ext.recurrences.is_empty() {
            // The supplied-band API keeps the equality scatter used by
            // existing evaluators of these documents.
            let coef = &coefs[k];
            let b = &en.band;
            let mut bodynames = free_variables(coef);
            bodynames.extend(row_names(b));
            return scatter_term_with_gather(
                b,
                coef,
                &en.v,
                &b.cidx,
                &shape_of(ctx, &en.v),
                wrt,
                Vec::new(),
                sop("*", vec![ser_expr(coef), l]),
                &bodynames,
                &taken,
                Some(ctx),
                false,
            );
        }
        vjp_term_read(en, &coefs[k], l, ctx, wrt, &taken, false)
    })?;
    let io = VjpIo {
        model: model.into(),
        lam,
        vjp: out,
    };
    Ok((d.finish(model)?, io))
}

/// The §4.4 contraction through recurrences (§9.7): per stage `i`, the
/// tangent sweep `V̇ᵢ` of `wᵢ` and the adjoint sweep `Âᵢ` of `μᵢ` over the
/// first axis's extended system make the contraction's `M` read a
/// recurrence row's cotangent and a recurrence column's direction; the
/// second-order bands scattered onto a recurrence column feed one more
/// adjoint sweep `Ĥ`, which the second axis's recurrence rows carry back to
/// its columns.
#[allow(clippy::too_many_arguments)]
fn hvp_sweeps(
    sv: &SysView,
    entries: &[JacEntry2],
    (e1, e2): (&ExtendedBands, &ExtendedBands),
    (a1, a2): (Wrt, Wrt),
    stages: usize,
    form: HvpForm,
    model: &str,
    opts: &ProductOptions,
) -> R<(Value, HvpIo)> {
    let first: Vec<&JacEntry> = e1.rows.iter().chain(&e1.rec_rows).collect();
    let nrow = e1.rows.len();
    // on a pair of one axis the second pass IS the first: its recurrence
    // rows (and their hoisted coefficients) are shared, not emitted twice
    let shared = a1 == a2;
    let back: Vec<&JacEntry> = if shared {
        first[nrow..].to_vec()
    } else {
        e2.rec_rows.iter().collect()
    };
    let mut bands: Vec<&Band> = entries.iter().map(|en| &en.band).collect();
    bands.extend(first.iter().map(|en| &en.band));
    if !shared {
        bands.extend(back.iter().map(|en| &en.band));
    }
    let (mut d, coefs, _) = product_base(sv, model, &bands, opts, None, None)?;
    let n2 = entries.len();
    let c2s = &coefs[..n2];
    let c1s = &coefs[n2..n2 + first.len()];
    let cbs = if shared {
        &c1s[nrow..]
    } else {
        &coefs[n2 + first.len()..]
    };
    let mut taken = doc_names(&d.doc, &d.model);
    let states = view_states(sv, &observed_defs(sv)?);
    let cols1 = if a1 == Wrt::Time {
        vec!["t".to_string()]
    } else {
        states.clone()
    };
    let mut mu: Vec<IoMap> = Vec::new();
    let mut w: Vec<IoMap> = Vec::new();
    for i in 1..=stages {
        let mut alloc = |cols: &[String], tag: &str| -> IoMap {
            cols.iter()
                .map(|c| (c.clone(), fresh(&mut taken, &format!("_{tag}{i}_{c}"))))
                .collect()
        };
        mu.push(alloc(&states, "mu"));
        w.push(alloc(&cols1, "w"));
    }
    let mut vdot = Vec::new();
    let mut vbar = Vec::new();
    let mut vrev = Vec::new();
    for i in 1..=stages {
        vdot.push(rec_names(&mut taken, e1, &format!("vdot{i}")));
        vbar.push(rec_names(&mut taken, e1, &format!("vbar{i}")));
        vrev.push(rec_names(&mut taken, e1, &format!("vrev{i}")));
    }
    let hbar = rec_names(&mut taken, e1, "hbar");
    let hrev = rec_names(&mut taken, e1, "hrev");
    let cols2 = match form {
        HvpForm::Contract => column_vars(sv, a2, opts.forcing)?,
        HvpForm::Symmetric => states,
    };
    let out: IoMap = cols2
        .into_iter()
        .map(|c| {
            let nm = fresh(&mut taken, &format!("_hvp_{c}"));
            (c, nm)
        })
        .collect();
    if form == HvpForm::Contract {
        check_columns(
            &out,
            entries
                .iter()
                .map(|en| en.w.as_str())
                .filter(|x| !e1.is_recurrence(x)),
            a2,
        )?;
    }
    for (mi, wi) in mu.iter().zip(&w) {
        for (r, nm) in mi {
            d.declare(nm, r, None);
        }
        for (c, nm) in wi {
            d.declare(nm, c, None);
        }
    }
    for i in 0..stages {
        for rec in &e1.recurrences {
            let v = &rec.name;
            let t = tangent(
                rec,
                &first[nrow..],
                &c1s[nrow..],
                &vdot[i][v],
                &w[i],
                &vdot[i],
                &d.ctx,
                a1,
            )?;
            d.observe(&vdot[i][v], v, t);
            let src = cot_source(v, &first, c1s, &mu[i], &vrev[i], e1, &d.ctx, &taken)?;
            d.observe(&vbar[i][v], v, src);
            let a = adjoint(rec, &first[nrow..], &c1s[nrow..], &vrev[i], &vbar[i][v])?;
            d.observe(&vrev[i][v], v, a);
        }
    }
    let ctx = d.ctx.clone();
    // per stage, the cotangent at a row and the direction at a column
    let cot = |i: usize, b: &Band, u: &str| cot_read(b, u, &mu[i], &vrev[i], e1);
    let dir = |i: usize, v: &str, ci: &[Expr]| -> R<Value> {
        Ok(match vdot[i].get(v) {
            Some(nm) => sread(nm, ser_all(ci)),
            None => sread(io_name(&w[i], v)?, ser_all(ci)),
        })
    };
    let axis = |v: &str, a: Wrt| if e1.is_recurrence(v) { Wrt::States } else { a };
    // one second-order entry's scatter term: by `col2` (contract) or by
    // the first column (symmetric)
    let term2 = |k: usize, ctx: &Ctx| -> R<Option<Value>> {
        let en = &entries[k];
        let b = &en.band;
        let coef = &c2s[k];
        let (ci, c2) = (en.col_idx(), en.col2_idx());
        let mut bodynames = names_of(std::iter::once(coef).chain(ci).chain(c2));
        bodynames.extend(row_names(b));
        match form {
            HvpForm::Contract => {
                let m = sfold(
                    "+",
                    (0..stages)
                        .map(|i| Ok(sop("*", vec![cot(i, b, &en.u)?, dir(i, &en.v, ci)?])))
                        .collect::<R<_>>()?,
                );
                let shape1 = shape_of(ctx, &en.v);
                let a = axis(&en.v, a1);
                let g = if has_names(b) {
                    ghost_conjuncts(b, &en.v, ci, &shape1, a)?
                } else if point_in_extent(b, &en.v, ci, &shape1, a)? {
                    Vec::new()
                } else {
                    return Ok(None);
                };
                scatter_term_with_gather(
                    b,
                    coef,
                    &en.w,
                    c2,
                    &shape_of(ctx, &en.w),
                    axis(&en.w, a2),
                    g,
                    sop("*", vec![ser_expr(coef), m]),
                    &bodynames,
                    &taken,
                    Some(ctx),
                    !e1.recurrences.is_empty(),
                )
            }
            HvpForm::Symmetric => {
                let body = sfold(
                    "+",
                    (0..stages)
                        .map(|i| {
                            Ok(sop(
                                "*",
                                vec![cot(i, b, &en.u)?, ser_expr(coef), dir(i, &en.w, c2)?],
                            ))
                        })
                        .collect::<R<_>>()?,
                );
                let shape2 = shape_of(ctx, &en.w);
                let g = if has_names(b) {
                    ghost_conjuncts(b, &en.w, c2, &shape2, Wrt::States)?
                } else if point_in_extent(b, &en.w, c2, &shape2, Wrt::States)? {
                    Vec::new()
                } else {
                    return Ok(None);
                };
                scatter_term_with_gather(
                    b,
                    coef,
                    &en.v,
                    ci,
                    &shape_of(ctx, &en.v),
                    Wrt::States,
                    g,
                    body,
                    &bodynames,
                    &taken,
                    Some(ctx),
                    !e1.recurrences.is_empty(),
                )
            }
        }
    };
    let owner2: Vec<&str> = entries
        .iter()
        .map(|en| match form {
            HvpForm::Contract => en.w.as_str(),
            HvpForm::Symmetric => en.v.as_str(),
        })
        .collect();
    // a recurrence row of the second axis carries Ĥ to its column
    let back_term = |k: usize, ctx: &Ctx| -> R<Option<Value>> {
        let en = back[k];
        let l = cot_read(&en.band, &en.u, &IoMap::new(), &hrev, e2)?;
        vjp_term_read(en, &cbs[k], l, ctx, axis(&en.v, a2), &taken, false)
    };
    for rec in &e1.recurrences {
        let v = &rec.name;
        let mut terms = Vec::new();
        for k in 0..n2 {
            if owner2[k] == v {
                if let Some(t) = term2(k, &ctx)? {
                    terms.push(t);
                }
            }
        }
        for k in 0..back.len() {
            if back[k].v == *v && !rec.carries(&back[k].u) {
                if let Some(t) = back_term(k, &ctx)? {
                    terms.push(t);
                }
            }
        }
        let src = if terms.is_empty() {
            zeros(&shape_of(&ctx, v))
        } else {
            sfold("+", terms)
        };
        d.observe(&hbar[v], v, src);
        let a = adjoint(rec, &back, cbs, &hrev, &hbar[v])?;
        d.observe(&hrev[v], v, a);
    }
    let mut owner: Vec<&str> = owner2.clone();
    owner.extend(back.iter().map(|en| en.v.as_str()));
    d.outputs(&out, &owner, |k, ctx| {
        if k < n2 {
            term2(k, ctx)
        } else {
            back_term(k - n2, ctx)
        }
    })?;
    let io = HvpIo {
        model: model.into(),
        mu,
        w,
        hvp: out,
    };
    Ok((d.finish(model)?, io))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::helpers::op;

    fn var(n: &str) -> Expr {
        Expr::Variable(n.into())
    }
    fn int(n: i64) -> Expr {
        Expr::Integer(n)
    }
    fn add(a: Expr, b: Expr) -> Expr {
        op("+", vec![a, b])
    }
    fn sub(a: Expr, b: Expr) -> Expr {
        op("-", vec![a, b])
    }
    fn mul(a: Expr, b: Expr) -> Expr {
        op("*", vec![a, b])
    }
    /// A band over rows `i ∈ lo..hi`, reading column `i`.
    fn rows(lo: i64, hi: i64) -> Band {
        Band {
            rows: vec![(lo, hi)],
            ridx: vec![RIdx::Name("i".into())],
            cidx: vec![var("i")],
            coef: Expr::Number(1.0),
            contracted: Vec::new(),
            guard: None,
            join: None,
        }
    }
    /// One point (row 3), reading its column at the literal index `ci`.
    fn lit(ci: &[i64]) -> Band {
        Band {
            rows: vec![(3, 3)],
            ridx: vec![RIdx::Fixed(3)],
            cidx: ci.iter().map(|n| int(*n)).collect(),
            coef: Expr::Number(1.0),
            contracted: Vec::new(),
            guard: None,
            join: None,
        }
    }
    fn walk(b: &Band, ci: &[Expr], n: i64) -> bool {
        all_points(&walk_band(b, ci, b.guard.clone()), &mut |_, _, _, c| {
            Ok(c.iter().all(|x| 1 <= *x && *x <= n))
        })
        .unwrap()
    }

    #[test]
    fn bounds_decide_what_a_walk_would() {
        let mut b = rows(2, 7);
        b.contracted = vec![("k".into(), 1, 3)];
        let (i, k) = (var("i"), var("k"));
        for e in [
            i.clone(),
            add(i.clone(), int(1)),
            sub(i.clone(), int(2)),
            add(i.clone(), k.clone()),
            sub(i.clone(), k.clone()),
            mul(int(2), i.clone()),
            sub(mul(int(2), i.clone()), k.clone()),
            sub(i.clone(), i.clone()),
            add(i.clone(), i.clone()),
        ] {
            for n in [5, 8, 10, 13] {
                let ci = [e.clone()];
                assert_eq!(
                    in_extent(&b, &ci, &[n]).unwrap(),
                    Some(walk(&b, &ci, n)),
                    "{e:?} over {n}"
                );
            }
        }
    }

    #[test]
    fn guards_gathers_and_failures() {
        let i = var("i");
        let im1 = [sub(i.clone(), int(1))];
        // a guard that drops the out-of-extent corner: decided by the walk
        let mut gb = rows(1, 8);
        gb.guard = Some(op(">=", vec![i.clone(), int(2)]));
        assert_eq!(in_extent(&gb, &im1, &[8]).unwrap(), Some(true));
        assert_eq!(in_extent(&rows(1, 8), &im1, &[8]).unwrap(), Some(false));
        // an index through a table that is not `const` has no build-time answer
        let gather = [op("index", vec![var("tbl"), i.clone()])];
        assert_eq!(in_extent(&rows(1, 8), &gather, &[8]).unwrap(), None);
        // a guard that is not closed cannot drop a point: only an all-inside
        // box decides
        let mut ob = rows(1, 8);
        ob.guard = Some(op(">", vec![var("u"), Expr::Number(0.0)]));
        assert_eq!(
            in_extent(&ob, std::slice::from_ref(&i), &[8]).unwrap(),
            Some(true)
        );
        assert_eq!(
            in_extent(&ob, &[add(i.clone(), int(1))], &[8]).unwrap(),
            None
        );
        // a real evaluation failure is not taken for "not closed"
        let tbl: Expr =
            serde_json::from_value(json!({"op": "const", "args": [], "value": [1, 2, 3]})).unwrap();
        let bad = [op("index", vec![tbl, i.clone()])];
        assert!(in_extent(&rows(1, 8), &bad, &[8]).is_err());
    }

    #[test]
    fn a_band_with_no_index_names() {
        // an open column index is §9.2's refusal, not an evaluation error
        let mut nb = lit(&[1]);
        nb.cidx = vec![op("index", vec![var("tbl"), int(2)])];
        let e = point_in_extent(&nb, "v", &nb.cidx, &[8], Wrt::States).unwrap_err();
        assert!(e.0.contains("§9.2"), "{}", e.0);
        let b = lit(&[9]);
        assert!(!point_in_extent(&b, "v", &b.cidx, &[8], Wrt::States).unwrap());
        assert!(point_in_extent(&b, "v", &b.cidx, &[8], Wrt::Forcing).is_err());
        let mut shut = lit(&[9]);
        shut.guard = Some(op("<", vec![int(2), int(1)]));
        // no point, so nothing to refuse
        assert!(!point_in_extent(&shut, "v", &shut.cidx, &[8], Wrt::Forcing).unwrap());
        // an open `where` is §9.2's refusal
        let mut open = lit(&[2]);
        open.guard = Some(op(">", vec![var("u"), int(0)]));
        assert!(point_in_extent(&open, "v", &open.cidx, &[8], Wrt::States).is_err());
    }

    #[test]
    fn a_read_with_more_indices_than_dimensions_is_refused() {
        let b = lit(&[1, 1]);
        assert_eq!(in_extent(&b, &b.cidx, &[4]).unwrap(), None);
        assert_eq!(in_extent(&b, &b.cidx, &[]).unwrap(), None);
        assert_eq!(in_extent(&b, &b.cidx, &[4, 4]).unwrap(), Some(true));
        assert_eq!(in_extent(&b, &b.cidx[..1], &[4, 4]).unwrap(), Some(true));
        for wrt in [Wrt::States, Wrt::Parameters, Wrt::Forcing] {
            assert!(ghost_conjuncts(&b, "c", &b.cidx, &[4], wrt).is_err());
            assert!(point_in_extent(&b, "c", &b.cidx, &[4], wrt).is_err());
        }
    }
}

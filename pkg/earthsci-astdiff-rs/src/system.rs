//! Uniform system view over the two differentiable inputs, one model of a
//! loaded `EsmFile` ([`sysview`]) and a coupled document's
//! `FlattenedSystem` ([`sysview_flat`]) (the reference's system.jl; template
//! expansion already happened inside `load`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use earthsci_ast::extension::types::{IndexSet, RangeSpec};
use earthsci_ast::{
    free_variables, DataSource, Domain, Equation, EsmFile, Expr, ExpressionNode, FlattenedSystem,
    Model, ModelVariable, ParameterUpdate, UnitConversion, VariableType,
};
use indexmap::IndexMap;

use crate::bands::{BandError, Ctx};

/// A model as the band calculus sees it: its variables, equations and index
/// sets. Build one with [`sysview`] (one model of a document) or
/// [`sysview_flat`] (a flattened system).
///
/// Each variable is borrowed from its model or flattened system, except a
/// pointwise-lifted state of a flattened system, which the view owns with
/// its grid shape (see [`sysview_flat`]).
pub struct SysView<'a> {
    pub variables: IndexMap<String, Cow<'a, ModelVariable>>,
    /// The model's (or flattened system's) equations; owned only when a
    /// reference had to be closed over the names its definition reads freely
    /// (operator_refs.rs `close_registry`).
    pub equations: Cow<'a, Vec<Equation>>,
    pub index_sets: IndexMap<String, IndexSet>,
    /// The document's (or flattened system's) domain. It supplies the
    /// working precision for recurrence indices and the time origin and
    /// precision for derived documents (spec §8.1).
    pub domain: Option<&'a Domain>,
    /// The document's `data_sources`, `None` when unknown: a flattened
    /// system carries none, so [`sysview_flat`] leaves it unset and a caller
    /// whose parameters read data sets it with [`SysView::with_data_sources`].
    /// The derived documents copy the entries a data-fed parameter names
    /// (spec §8.1).
    pub data_sources: Option<&'a IndexMap<String, DataSource>>,
    /// The operator definitions the equations' references resolve against
    /// (operator_refs.rs), `None` without any.
    pub refs: Option<std::rc::Rc<crate::operator_refs::RefLayer>>,
    /// The parameter set (spec §4.3): the columns of the parameters axis,
    /// `None` for every parameter outside the forcing set. Set with
    /// [`SysView::with_parameters`].
    pub parameters: Option<Vec<String>>,
}

impl<'a> SysView<'a> {
    /// This view with its parameter set (spec §4.3) chosen: the columns of
    /// the parameters axis. `None` keeps every parameter outside the forcing
    /// set.
    pub fn with_parameters(mut self, parameters: Option<&[String]>) -> Self {
        if let Some(ps) = parameters {
            let mut v: Vec<String> = ps.to_vec();
            v.sort();
            v.dedup();
            self.parameters = Some(v);
        }
        self
    }

    /// This view with `data_sources` (a document's, name → source) as the
    /// entries the derived documents copy for each data-fed parameter (spec
    /// §8.1): for a flattened system, the flattened document's own. `None`
    /// keeps the view's own, as `data_sources = nothing` / `None` does in
    /// Julia and Python, so a caller passing another document's optional
    /// field never erases a file's sources.
    pub fn with_data_sources(
        mut self,
        data_sources: Option<&'a IndexMap<String, DataSource>>,
    ) -> Self {
        if let Some(d) = data_sources {
            self.data_sources = Some(d);
        }
        self
    }
}

fn models(file: &EsmFile) -> Result<&IndexMap<String, Model>, BandError> {
    file.models
        .as_ref()
        .ok_or_else(|| BandError("document has no models".into()))
}

pub fn only_model(file: &EsmFile) -> Result<&String, BandError> {
    let m = models(file)?;
    if m.len() != 1 {
        return Err(BandError(format!(
            "document has {} models; pass model_name",
            m.len()
        )));
    }
    Ok(m.keys().next().unwrap())
}

/// View a model of `file` for differentiation. `model_name` may be `None`
/// when the file has exactly one model.
///
/// If the RHS uses an external precision choice, build the view from its
/// resolved system with [`sysview_flat`].
pub fn sysview<'a>(file: &'a EsmFile, model_name: Option<&str>) -> Result<SysView<'a>, BandError> {
    let name = match model_name {
        Some(n) => n.to_string(),
        None => only_model(file)?.clone(),
    };
    let model: &Model = models(file)?
        .get(&name)
        .ok_or_else(|| BandError(format!("no model `{name}`")))?;
    let index_sets = file.index_sets.clone().unwrap_or_default();
    // the model's own `operators` block as load materialized it (esm-spec
    // §9.6.4 rule 5), closed as `flatten` closes the merged registry
    let raw = file
        .component_operators(&format!("models.{name}"))
        .to_json();
    let lifted = if raw.is_empty() {
        None
    } else {
        crate::elementwise::lift_applications(file, &name, model, &raw)?
    };
    let (equations, refs) = match lifted {
        Some((eqs, defs)) => {
            let (eqs, refs) = closed_refs(&defs, &eqs, &index_sets)?;
            (Cow::Owned(eqs.into_owned()), refs)
        }
        None => closed_refs(&raw, &model.equations, &index_sets)?,
    };
    let equations =
        crate::loop_names::distinct_equations(&equations, model.variables.keys(), refs.as_deref())?
            .map_or(equations, Cow::Owned);
    let sv = SysView {
        variables: model
            .variables
            .iter()
            .map(|(n, v)| (n.clone(), Cow::Borrowed(v)))
            .collect(),
        equations,
        index_sets,
        domain: file.domain.as_ref(),
        data_sources: file.data_sources.as_ref(),
        refs,
        parameters: None,
    };
    crate::elementwise::refuse_whole_arrays(&sv)?;
    Ok(sv)
}

/// View a flattened system (EarthSciAST's `flatten` of a coupled document)
/// for differentiation: the reference's `sysview(flat::FlattenedSystem)`.
///
/// The variables are the union of the system's state variables, parameters
/// and observed variables, merged in that order: a name in more than one map
/// (an arrayed observed is both a state variable and an observed variable)
/// keeps its first position and takes the last map's declaration, as the
/// reference and the Python binding merge them. The equations and index sets
/// are the system's own, in its order, so every band function gives the same
/// entries, in the same order, as it gives for a one-model document holding
/// these variables and equations.
///
/// A state the pointwise spatial lift (esm-spec §10.5) put on a grid takes
/// the shape `flatten` records on it: from EarthSciAST 0.8, every binding's
/// `flatten` names the lift's index sets there (esm-libraries-spec §4.7.5,
/// "Pointwise lift: index sets": an operand's declared shape at the lift's
/// loops, else the one index set of that size, else a synthetic
/// `_liftdim<d>_<extent>` it adds to `index_sets`), so the view uses the
/// lifted state's declaration as it stands, once it is checked against
/// `lifted_shapes` (the same rank, every entry an index set of that
/// dimension's extent; a missing `_liftdim<d>_<extent>` of its own dimension,
/// which Julia's `flatten` before 0.8 names without adding, is added). Rust's
/// `flatten` before 0.8 keeps the declared scalar shape and records only the
/// extents, in `lifted_shapes`; for such a state alone the view falls back to
/// rules 2 and 3 of that section (it cannot apply rule 1), which agree with
/// 0.8 whenever each extent names one index set or none. Those rules match
/// sizes against the document's own index sets only, so a synthetic set one
/// lifted state adds is never matched for the next, and a declared
/// `_liftdim<d>_<extent>` of another size is refused.
///
/// Operator references are kept as they are, never expanded: the view
/// carries the merged registry `flatten` writes (esm-spec §9.6.4 rule 7,
/// every body closed; closed here all the same, a no-op on closed bodies).
///
/// When using [`earthsci_ast::rhs_program_with_options`] to select working
/// precision externally, pass `rhs.flattened()` as `flat`. Its domain
/// carries the resolved precision for the recurrence index checks and for
/// the derived documents built from this view. On EarthSciAST 0.22
/// and 0.23, set `ProblemOptions::passes` to
/// `PassSwitches::new().with("power_lowering", false)?` when building this
/// RHS. This preserves the authored powers for differentiation. For example,
/// differentiating the lowered form of `x^1.5` can produce NaN at `x = 0`.
/// If no external precision choice is needed, use `earthsci_ast::flatten`
/// directly to preserve the authored powers.
pub fn sysview_flat(flat: &FlattenedSystem) -> Result<SysView<'_>, BandError> {
    let mut variables: IndexMap<String, Cow<'_, ModelVariable>> = IndexMap::new();
    for (n, v) in flat
        .state_variables
        .iter()
        .chain(&flat.parameters)
        .chain(&flat.observed_variables)
    {
        variables.insert(n.clone(), Cow::Borrowed(v));
    }
    let mut index_sets = flat.index_sets.clone();
    let declared: Vec<(String, Option<i64>)> = flat
        .index_sets
        .iter()
        .map(|(k, s)| (k.clone(), s.size))
        .collect();
    for (name, extents) in &flat.lifted_shapes {
        let Some(var) = variables.get_mut(name) else {
            continue;
        };
        if let Some(shape) = var.shape.as_ref().filter(|s| !s.is_empty()) {
            // the shape `flatten` recorded (EarthSciAST >= 0.8)
            check_lifted_shape(name, shape, extents, &mut index_sets)?;
            continue;
        }
        let axes = extents
            .iter()
            .enumerate()
            .map(|(d, &n)| lift_axis(&mut index_sets, &declared, d + 1, n))
            .collect::<Result<Vec<_>, _>>()?;
        var.to_mut().shape = Some(axes);
    }
    let (equations, refs) = closed_refs(&flat.template_registry, &flat.equations, &index_sets)?;
    let equations =
        crate::loop_names::distinct_equations(&equations, variables.keys(), refs.as_deref())?
            .map_or(equations, Cow::Owned);
    let sv = SysView {
        variables,
        equations,
        index_sets,
        domain: flat.domain.as_ref(),
        data_sources: None,
        refs,
        parameters: None,
    };
    crate::elementwise::refuse_whole_arrays(&sv)?;
    Ok(sv)
}

type ClosedRefs<'a> = (
    Cow<'a, Vec<Equation>>,
    Option<std::rc::Rc<crate::operator_refs::RefLayer>>,
);

// The equations and the reference layer of a registry closed as `flatten`
// closes it: every reference binds the free names of the definitions it
// reaches (operator_refs.rs `close_registry`). No argument of one names an
// index of the definition (captures.rs `resolve_captures`).
fn closed_refs<'a>(
    raw: &IndexMap<String, serde_json::Value>,
    eqs: &'a Vec<Equation>,
    index_sets: &IndexMap<String, IndexSet>,
) -> Result<ClosedRefs<'a>, BandError> {
    if raw.is_empty() {
        return Ok((Cow::Borrowed(eqs), None));
    }
    let (reg, closing) = crate::operator_refs::close_registry(raw)?;
    let eqs = if closing.is_empty() {
        Cow::Borrowed(eqs)
    } else {
        Cow::Owned(
            eqs.iter()
                .map(|eq| {
                    let mut eq = eq.clone();
                    eq.lhs = crate::operator_refs::close_refs(&eq.lhs, &closing);
                    eq.rhs = crate::operator_refs::close_refs(&eq.rhs, &closing);
                    eq
                })
                .collect(),
        )
    };
    let (reg, new) = crate::captures::resolve_captures(reg, &eqs)?;
    let eqs = new.map_or(eqs, Cow::Owned);
    Ok((eqs, refs_of(&reg, index_sets)))
}

// The layer of a closed registry, `None` when it is empty.
fn refs_of(
    reg: &IndexMap<String, serde_json::Value>,
    index_sets: &IndexMap<String, IndexSet>,
) -> Option<std::rc::Rc<crate::operator_refs::RefLayer>> {
    if reg.is_empty() {
        return None;
    }
    let sizes = index_sets
        .iter()
        .filter_map(|(k, s)| s.size.map(|n| (k.clone(), n)))
        .collect();
    Some(std::rc::Rc::new(crate::operator_refs::RefLayer::new(
        reg, sizes,
    )))
}

fn interval(n: i64) -> IndexSet {
    serde_json::from_value(serde_json::json!({"kind": "interval", "size": n}))
        .expect("an interval index set deserializes")
}

/// Check the shape `flatten` recorded on lifted state `name` against its
/// `lifted_shapes` extents (esm-libraries-spec §4.7.5): the same rank, every
/// entry an index set of the flattened system, of that dimension's extent.
/// The one entry that may be missing is the synthetic `_liftdim<d>_<n>` of
/// its own dimension, which an older `flatten` names without adding (Julia's,
/// before 0.8); it is added here.
fn check_lifted_shape(
    name: &str,
    shape: &[String],
    extents: &[i64],
    index_sets: &mut IndexMap<String, IndexSet>,
) -> Result<(), BandError> {
    if shape.len() != extents.len() {
        return Err(BandError(format!(
            "lifted state `{name}` has shape {shape:?} of rank {}, but its \
             lifted_shapes entry {extents:?} has rank {}",
            shape.len(),
            extents.len()
        )));
    }
    for (i, (axis, &n)) in shape.iter().zip(extents).enumerate() {
        let d = i + 1;
        if !index_sets.contains_key(axis) {
            if *axis != format!("_liftdim{d}_{n}") {
                return Err(BandError(format!(
                    "lifted state `{name}`: dimension {d} names index set \
                     `{axis}`, which the flattened system does not declare"
                )));
            }
            index_sets.insert(axis.clone(), interval(n));
        }
        let size = index_sets[axis].size;
        if size != Some(n) {
            return Err(BandError(format!(
                "lifted state `{name}`: dimension {d} names index set `{axis}` \
                 of size {size:?}, but its lifted_shapes extent is {n}"
            )));
        }
    }
    Ok(())
}

/// The fallback for a `flatten` that records no lifted shape (EarthSciAST
/// before 0.8): the index set naming grid dimension `d` (1-based) of extent
/// `n` of a lifted state is the one set of that size the document declares
/// (`declared`), else the synthetic dense `_liftdim<d>_<n>` (added to
/// `index_sets` once; a declared one of another size is refused, rule 3).
fn lift_axis(
    index_sets: &mut IndexMap<String, IndexSet>,
    declared: &[(String, Option<i64>)],
    d: usize,
    n: i64,
) -> Result<String, BandError> {
    let mut sized = declared
        .iter()
        .filter(|(_, size)| *size == Some(n))
        .map(|(k, _)| k);
    if let (Some(k), None) = (sized.next(), sized.next()) {
        return Ok(k.clone());
    }
    let name = format!("_liftdim{d}_{n}");
    match index_sets.get(&name) {
        Some(set) if set.size != Some(n) => Err(BandError(format!(
            "dimension promotion: the document declares index set `{name}` \
             with size {:?}, but the lift's dimension {d} has extent {n}",
            set.size
        ))),
        Some(_) => Ok(name),
        None => {
            index_sets.insert(name.clone(), interval(n));
            Ok(name)
        }
    }
}

/// A synthetic index set the pointwise lift names (esm-spec §10.5,
/// esm-libraries-spec §4.7.5): `_liftdim<d>_<extent>`.
pub(crate) fn is_liftdim(x: &str) -> bool {
    x.starts_with("_liftdim")
}

pub fn ctx_of(sv: &SysView) -> Result<Ctx, BandError> {
    let mut ctx = Ctx::default();
    for (n, s) in &sv.index_sets {
        if let Some(sz) = s.size {
            ctx.index_sets.insert(n.clone(), sz);
        }
    }
    for (n, var) in sv.variables.iter() {
        if let Some(shape) = &var.shape {
            if !shape.is_empty() {
                let dims: Result<Vec<i64>, BandError> = shape
                    .iter()
                    .map(|x| {
                        if let Ok(i) = x.parse::<i64>() {
                            Ok(i)
                        } else {
                            ctx.index_sets.get(x).copied().ok_or_else(|| {
                                BandError(format!("unknown index set `{x}` in shape"))
                            })
                        }
                    })
                    .collect();
                ctx.shapes.insert(n.clone(), dims?);
                // the index-set names, when every dimension names a declared
                // one (§4.3.4 aligns an elementwise operand by them); a
                // synthetic `_liftdim<d>_<extent>` set of the pointwise lift
                // is an anonymous dimension of known extent, so such a
                // variable aligns by position
                if shape
                    .iter()
                    .all(|x| x.parse::<i64>().is_err() && !is_liftdim(x))
                {
                    ctx.axes.insert(n.clone(), shape.clone());
                }
            }
        }
        if var.var_type == VariableType::Parameter {
            ctx.params.insert(n.clone());
        }
    }
    undeclared_axes(&mut ctx, sv);
    ctx.refs = sv.refs.clone();
    Ok(ctx)
}

/// esm-spec §4.3.4: an observed declared without a shape and defined by a
/// bare elementwise equation spans the UNION of its named operands' index
/// sets, in order of first appearance. When every array operand on its
/// value path names its index sets (a `faq` over `{"from": X}` ranges names
/// them too), the observed takes them as its axes and extents; otherwise it
/// keeps none (system.jl `_undeclared_axes!`).
fn undeclared_axes(ctx: &mut Ctx, sv: &SysView) {
    let mut defs: HashMap<String, &Expr> = HashMap::new();
    for eq in sv.equations.iter() {
        if let Some(n) = lhs_definition(eq) {
            if sv.variables.get(n).is_some_and(|v| v.shape.is_none()) {
                defs.insert(n.clone(), &eq.rhs);
            }
        }
    }
    if defs.is_empty() {
        return;
    }
    const NOT_EW: [&str; 7] = [
        "faq",
        "makearray",
        "const",
        "reshape",
        "transpose",
        "concat",
        "broadcast",
    ];
    fn ax(
        e: &Expr,
        ctx: &Ctx,
        defs: &HashMap<String, &Expr>,
        memo: &mut HashMap<String, Option<Vec<String>>>,
        seen: &mut HashSet<String>,
    ) -> Option<Vec<String>> {
        match e {
            Expr::Variable(n) => {
                if let Some(a) = ctx.axes.get(n) {
                    return Some(a.clone());
                }
                if ctx.shapes.contains_key(n) {
                    return None;
                }
                let Some(d) = defs.get(n) else {
                    return Some(Vec::new());
                };
                if let Some(r) = memo.get(n) {
                    return r.clone();
                }
                if !seen.insert(n.clone()) {
                    return None;
                }
                let r = ax(d, ctx, defs, memo, seen);
                seen.remove(n);
                memo.insert(n.clone(), r.clone());
                r
            }
            Expr::Operator(o) => {
                if o.op == "index" {
                    let Some(b @ Expr::Variable(_)) = o.args.first() else {
                        return None;
                    };
                    let bx = ax(b, ctx, defs, memo, seen)?;
                    return (o.args.len() - 1 == bx.len()).then(Vec::new);
                }
                // A `faq` whose every output index ranges `{"from": X}` names
                // those index sets, in `output_idx` order, and one with no
                // output indices is a scalar (esm-spec §4.3.4 rule 2,
                // esm-libraries-spec §4.7.5 shape inference): the per-cell
                // `faq` flatten writes for an elementwise application
                // (esm-spec §9.6.11), such as a 0-D component's coefficient
                // lifted over a column. A ragged range (`{"from": X, "of":
                // [...]}`) is not the dense axis X, and a set named twice
                // (`[x, x]`) would collapse in the union below, so either
                // keeps the `faq` anonymous.
                if o.op == "faq" {
                    let oi = o.output_idx.as_deref().unwrap_or(&[]);
                    let mut out: Vec<String> = Vec::with_capacity(oi.len());
                    for i in oi {
                        match o.ranges.as_ref().and_then(|r| r.get(i)) {
                            Some(RangeSpec::IndexSetRef { from, of })
                                if of.as_ref().is_none_or(|v| v.is_empty())
                                    && !out.contains(from) =>
                            {
                                out.push(from.clone())
                            }
                            _ => return None,
                        }
                    }
                    return Some(out);
                }
                // A `const` whose value is a number (not a boolean) is a scalar.
                if o.op == "const" {
                    let v = serde_json::to_value(o.value.as_ref()).ok()?;
                    return v.is_number().then(Vec::new);
                }
                if NOT_EW.contains(&o.op.as_str())
                    || crate::operator_refs::REF_OPS.contains(&o.op.as_str())
                {
                    return None;
                }
                let mut out: Vec<String> = Vec::new();
                for a in &o.args {
                    for x in ax(a, ctx, defs, memo, seen)? {
                        if !out.contains(&x) {
                            out.push(x);
                        }
                    }
                }
                Some(out)
            }
            _ => Some(Vec::new()),
        }
    }
    let mut names: Vec<String> = defs.keys().cloned().collect();
    names.sort();
    let mut memo = HashMap::new();
    for n in names {
        let Some(r) = ax(
            &Expr::Variable(n.clone()),
            ctx,
            &defs,
            &mut memo,
            &mut HashSet::new(),
        ) else {
            continue;
        };
        if r.is_empty() || !r.iter().all(|x| ctx.index_sets.contains_key(x)) {
            continue;
        }
        let ext: Vec<i64> = r.iter().map(|x| ctx.index_sets[x]).collect();
        ctx.axes.insert(n.clone(), r);
        ctx.shapes.insert(n, ext);
    }
}

/// The state an equation integrates: plain `D(u)` or the pointwise-lifted
/// `faq{ expr: D(index(u, i…)) }` form.
///
/// Only the esm 1.1.0 `faq` tag is matched: esm 2.0.0 removed the old
/// `aggregate` spelling, which EarthSciAST's loader rejects. Matching the old
/// tag silently classified every array state equation as non-differential
/// (zero bands, no error) — the reference's faq_tag_test.jl.
pub fn lhs_state(eq: &Equation) -> Option<String> {
    let Expr::Operator(l) = &eq.lhs else {
        return None;
    };
    if l.op == "faq" {
        if let Some(Expr::Operator(d)) = l.expr.as_deref() {
            if d.op == "D" {
                if let Some(Expr::Operator(ix)) = d.args.first() {
                    if ix.op == "index" {
                        if let Some(Expr::Variable(u)) = ix.args.first() {
                            return Some(u.clone());
                        }
                    }
                }
            }
        }
        return None;
    }
    if l.op == "D" {
        if let Some(Expr::Variable(u)) = l.args.first() {
            return Some(u.clone());
        }
    }
    None
}

/// Whether an equation's LHS is a time derivative of any form — including
/// ones [`lhs_state`] does not recognize (`D(index(u, 1))`), which no pass
/// supports and none may silently skip.
pub fn is_derivative(eq: &Equation) -> bool {
    let Expr::Operator(l) = &eq.lhs else {
        return false;
    };
    l.op == "D"
        || (l.op == "faq" && matches!(l.expr.as_deref(), Some(Expr::Operator(d)) if d.op == "D"))
}

/// The variable a non-derivative equation defines: a bare LHS (`y ~ …`) or
/// an indexed one (`y[i…] ~ …`, lifted or pinned).
pub(crate) fn defined_name(eq: &Equation) -> Option<String> {
    lhs_definition(eq)
        .cloned()
        .or_else(|| indexed_definition(eq).map(|(n, _)| n.clone()))
}

/// The variable an equation DEFINES by a bare-variable LHS (`y ~ f(…)`).
pub fn lhs_definition(eq: &Equation) -> Option<&String> {
    match &eq.lhs {
        Expr::Variable(n) => Some(n),
        _ => None,
    }
}

/// An arrayed-observed definition `faq{expr: index(y, i…)} ~ f(i…)` (`y[i…]
/// ~ f(i…)` as documents spell it) rewritten to the whole-array form `y ~
/// faq{output_idx: [i…], expr: f(i…)}` the inliner β-reduces. Mirrors the
/// indexed half of `EarthSciAST::observed_definitions`. `None` when the LHS
/// is not an indexed read of a bare name; `Some((y, None))` when it is one
/// whose subscripts are not exactly the output indices (a partial or pinned
/// definition such as `y[1] ~ …`, not rewritable).
fn indexed_definition(eq: &Equation) -> Option<(&String, Option<Expr>)> {
    let Expr::Operator(l) = &eq.lhs else {
        return None;
    };
    let (faq, ix) = if l.op == "faq" {
        match l.expr.as_deref() {
            Some(Expr::Operator(ix)) if ix.op == "index" => (Some(l), ix),
            _ => return None,
        }
    } else {
        (None, l)
    };
    if ix.op != "index" {
        return None;
    }
    let Some(Expr::Variable(name)) = ix.args.first() else {
        return None;
    };
    let sub: Option<Vec<String>> = ix.args[1..]
        .iter()
        .map(|x| match x {
            Expr::Variable(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    let (Some(faq), Some(sub)) = (faq, sub) else {
        return Some((name, None));
    };
    let distinct = sub.iter().collect::<HashSet<_>>().len() == sub.len();
    if faq.output_idx.as_ref() != Some(&sub) || !distinct {
        return Some((name, None));
    }
    // A same-frame RHS faq supplies its cell expression and contraction.
    // The LHS supplies the output ranges (esm-spec §4.3.1.2).
    if let Expr::Operator(rhs) = &eq.rhs {
        if rhs.op == "faq" && rhs.output_idx.as_ref() == Some(&sub) && rhs.expr.is_some() {
            let mut ranges: HashMap<_, _> = faq
                .ranges
                .iter()
                .flatten()
                .filter(|(k, _)| sub.contains(k))
                .map(|(k, r)| (k.clone(), r.clone()))
                .collect();
            ranges.extend(
                rhs.ranges
                    .iter()
                    .flatten()
                    .filter(|(k, _)| !sub.contains(k))
                    .map(|(k, r)| (k.clone(), r.clone())),
            );
            return Some((
                name,
                Some(Expr::operator(ExpressionNode {
                    ranges: Some(ranges),
                    ..(**rhs).clone()
                })),
            ));
        }
    }
    Some((
        name,
        Some(Expr::operator(ExpressionNode {
            op: "faq".into(),
            output_idx: Some(sub),
            expr: Some(Box::new(eq.rhs.clone())),
            ranges: faq.ranges.clone(),
            ..Default::default()
        })),
    ))
}

/// Observed-variable definitions, for inlining. esm 1.0.0 removed the
/// `observed` declared type and `variable.expression`: an observed is an
/// unknown some equation names on the left — bare, or indexed (an arrayed
/// observed, rewritten by [`indexed_definition`]) — and that no `D(·)`
/// equation also targets (mirrors `EarthSciAST::observed_definitions`).
/// First definition wins; an arrayed observed that is defined piecewise or
/// partially is rejected rather than left to become a solver slot.
pub fn observed_defs(sv: &SysView) -> Result<HashMap<String, Expr>, BandError> {
    let states: HashSet<String> = sv.equations.iter().filter_map(lhs_state).collect();
    let mut defs = HashMap::new();
    let mut indexed: HashSet<String> = HashSet::new();
    for eq in sv.equations.iter() {
        let bare = lhs_definition(eq);
        let (n, d) = match bare {
            Some(n) => (n, Some(eq.rhs.clone())),
            None => match indexed_definition(eq) {
                Some(nd) => nd,
                None => continue,
            },
        };
        let unknown = sv
            .variables
            .get(n)
            .is_some_and(|v| v.var_type == VariableType::Unknown);
        if states.contains(n) || !unknown {
            continue;
        }
        let Some(d) = d else {
            return Err(BandError(format!(
                "arrayed observed `{n}`: defining LHS subscripts must be the \
                 distinct output indices (partial definitions are not \
                 supported)"
            )));
        };
        if defs.contains_key(n) {
            if indexed.contains(n) || bare.is_none() {
                return Err(BandError(format!(
                    "arrayed observed `{n}` is defined by more than one \
                     equation (piecewise definitions are not supported)"
                )));
            }
            continue;
        }
        defs.insert(n.clone(), oidx_present(d));
        if bare.is_none() {
            indexed.insert(n.clone());
        }
    }
    Ok(defs)
}

// A faq definition whose `output_idx` is absent (`None`: the schema requires
// the field on the wire, the typed AST does not) is read as `[]`, a scalar
// sum, so a bare read splices the same tree either way (Julia
// `_oidx_present`).
fn oidx_present(mut d: Expr) -> Expr {
    if matches!(&d, Expr::Operator(n) if n.op == "faq" && n.output_idx.is_none()) {
        if let Some(n) = d.node_mut() {
            n.output_idx = Some(Vec::new());
        }
    }
    d
}

/// The unknowns occupying a solver slot: every unknown MINUS the observed
/// ones `obs` ([`observed_defs`]; the 1.0.0 replacement for the 0.x `state`
/// type; an algebraic unknown still counts as a slot). Sorted.
pub fn view_states(sv: &SysView, obs: &HashMap<String, Expr>) -> Vec<String> {
    let mut out: Vec<String> = sv
        .variables
        .iter()
        .filter(|(n, v)| v.var_type == VariableType::Unknown && !obs.contains_key(*n))
        .map(|(n, _)| n.clone())
        .collect();
    out.sort();
    out
}

// Names occurring under an index SUBSCRIPT — `args[1..]` of an `index` node.
fn index_arg_names(acc: &mut HashSet<String>, e: &Expr) {
    let Expr::Operator(n) = e else { return };
    if n.op == "index" {
        if let Some(a0) = n.args.first() {
            index_arg_names(acc, a0);
        }
        for x in n.args.iter().skip(1) {
            acc.extend(free_variables(x));
        }
        return;
    }
    n.for_each_child(&mut |c: &Expr| index_arg_names(acc, c));
}

/// The subset of the observed definitions the band calculus has to inline
/// (the reference's `inlinable_observed`, system.jl). Kept: (1) the
/// reflexive-transitive READER closure of the observed that name a `targets`
/// member (everything else is constant w.r.t. every target — derivative
/// identically zero); and (2) any observed reached through an index
/// subscript, whose value a column index needs at build time. Joint fixpoint.
/// The seed MUST be this `wrt`'s targets: an emissions field is
/// state-independent but not parameter-independent.
pub fn inlinable_observed(
    obs: &HashMap<String, Expr>,
    equations: &[Equation],
    targets: &HashSet<String>,
) -> HashMap<String, Expr> {
    let mut keep = moving_observed(obs, targets);
    let scan: Vec<_> = keep.iter().cloned().collect();
    subscript_observed(&mut keep, obs, equations, &scan);
    keep.into_iter()
        .map(|n| {
            let e = obs[&n].clone();
            (n, e)
        })
        .collect()
}

/// Clause (1) of [`inlinable_observed`]: the observed that can move with a
/// target, the reflexive-transitive READER closure of those that name a
/// `targets` member directly.
pub(crate) fn moving_observed(
    obs: &HashMap<String, Expr>,
    targets: &HashSet<String>,
) -> HashSet<String> {
    let mut readers: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut work: Vec<&str> = Vec::new();
    for (n, e) in obs {
        let fv = free_variables(e);
        if !fv.is_disjoint(targets) {
            work.push(n);
        }
        for m in &fv {
            if let Some((k, _)) = obs.get_key_value(m) {
                readers.entry(k.as_str()).or_default().push(n);
            }
        }
    }
    let mut keep: HashSet<&str> = work.iter().copied().collect();
    while let Some(m) = work.pop() {
        for &n in readers.get(m).map(|v| v.as_slice()).unwrap_or(&[]) {
            if keep.insert(n) {
                work.push(n);
            }
        }
    }
    keep.into_iter().map(String::from).collect()
}

/// Clause (2) of [`inlinable_observed`], added to `keep`: the observed a
/// column index reads, to a fixpoint over the equations plus the bodies of
/// `scan` and of each observed this clause adds. The equations are scanned
/// once; each pass then scans only the bodies it just added, since nothing
/// else can change.
pub(crate) fn subscript_observed(
    keep: &mut HashSet<String>,
    obs: &HashMap<String, Expr>,
    equations: &[Equation],
    scan: &[String],
) {
    let mut acc = HashSet::new();
    for eq in equations {
        index_arg_names(&mut acc, &eq.rhs);
    }
    let mut added: Vec<String> = scan.to_vec();
    loop {
        for n in &added {
            index_arg_names(&mut acc, &obs[n]);
        }
        added = acc
            .iter()
            .filter(|n| obs.contains_key(*n) && !keep.contains(*n))
            .cloned()
            .collect();
        if added.is_empty() {
            break;
        }
        keep.extend(added.iter().cloned());
    }
}

// ── data-fed parameters (spec §4.3, §8.1) ──────────────────────────────────

/// The `data` rules of a parameter's `update`, in their order (none for an
/// unknown). The one test of "data-fed": the inferred forcing axis
/// ([`crate::jacobian::forcing_names`]) and the rules the derived documents
/// carry agree.
pub(crate) fn data_rules(var: &ModelVariable) -> Vec<&ParameterUpdate> {
    if var.var_type != VariableType::Parameter {
        return Vec::new();
    }
    var.update
        .as_ref()
        .map(|u| {
            u.rules()
                .iter()
                .filter(|r| matches!(r, ParameterUpdate::Data { .. }))
                .collect()
        })
        .unwrap_or_default()
}

/// The names a kept `data` rule reads: its `expression`, an expression
/// `from.unit_conversion`, and a handler's `read_vars` / `read_params`. The
/// derived documents keep the observed these name, so a carried rule never
/// references a variable they drop.
pub(crate) fn rule_reads(rule: &ParameterUpdate) -> Vec<String> {
    let ParameterUpdate::Data { value, .. } = rule else {
        return Vec::new();
    };
    let mut names: Vec<String> = Vec::new();
    if let Some(e) = &value.expression {
        names.extend(free_variables(e));
    }
    if let Some(UnitConversion::Expression(e)) =
        value.from.as_ref().and_then(|f| f.unit_conversion.as_ref())
    {
        names.extend(free_variables(e));
    }
    if let Some(h) = &value.handler {
        names.extend(h.read_vars.iter().flatten().cloned());
        names.extend(h.read_params.iter().flatten().cloned());
    }
    names
}

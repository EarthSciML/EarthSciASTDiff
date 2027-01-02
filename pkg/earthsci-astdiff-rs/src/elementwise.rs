//! Operator applications given whole arrays (esm-spec §9.6.11), in one model
//! (the reference's elementwise.jl).
//!
//! `twice(u, b)`, with `twice(f, by) = 2 f - by` and `u` an array, applies a
//! scalar definition elementwise: its element at a cell is the definition at
//! `u`'s element there. `flatten` writes that meaning into the equation, as a
//! `faq` over the result's index sets whose body is the right-hand side read
//! at the cell, and every analysis here reads that form. A view of a single
//! model is built without `flatten`, so the equations that hold such an
//! application are taken from the flattened model here. The rule, its
//! broadcasting by index-set name and the cellwise variants of a definition
//! are EarthSciAST's; none is repeated.

use std::collections::{HashMap, HashSet};

use earthsci_ast::{Equation, EsmFile, Expr, ExpressionNode, Model};
use indexmap::IndexMap;
use serde_json::Value;

use crate::bands::{
    aligned_row_idx, cell_faq, cell_names, faq_axes, is_array_expr, push_index, region_bounds,
    try_map_children, BandError, Ctx,
};
use crate::operator_refs::{current_layer, is_ref, raw_refs, with_layer, RefLayer};
use crate::system::{ctx_of, defined_name, lhs_state, SysView};

// Whether the lift reads the operands of `op` at the cell (esm-spec §9.6.11,
// "Realization"): an elementwise operator, `broadcast` among them.
fn elementwise(op: &str) -> bool {
    !matches!(
        op,
        "faq" | "makearray" | "const" | "reshape" | "transpose" | "concat" | "index"
    )
}

// The references `e` holds in elementwise position, where the lift reaches
// them, whose definition has no array body.
fn applied<'a>(e: &'a Expr, raw: &IndexMap<String, Value>, out: &mut Vec<&'a ExpressionNode>) {
    let Expr::Operator(n) = e else { return };
    if is_ref(e) {
        if !n.name.as_deref().is_some_and(|d| has_array_body(d, raw)) {
            out.push(n);
        }
    } else if elementwise(&n.op) {
        n.args.iter().for_each(|a| applied(a, raw, out));
    }
}

fn has_array_body(name: &str, raw: &IndexMap<String, Value>) -> bool {
    let Some(d) = raw.get(name) else { return false };
    let body = &d["body"];
    match body["op"].as_str() {
        // definitions refer to each other without a cycle (esm-spec §9.7.3)
        Some("apply_operator" | "apply_expression_template") => body["name"]
            .as_str()
            .is_some_and(|n| has_array_body(n, raw)),
        Some("makearray") => true,
        Some("faq") => body["output_idx"].as_array().is_some_and(|o| !o.is_empty()),
        _ => false,
    }
}

// What a whole-array equation gives a value to: (differentiated, name).
fn whole_target(eq: &Equation) -> Option<(bool, &str)> {
    match &eq.lhs {
        Expr::Variable(v) => Some((false, v)),
        Expr::Operator(n) if n.op == "D" => match n.args.first() {
            Some(Expr::Variable(v)) => Some((true, v)),
            _ => None,
        },
        _ => None,
    }
}

// Whether an equation may apply a definition elementwise: it holds an
// application in elementwise position, for a target that is not a scalar.
fn may_be_elementwise(eq: &Equation, model: &Model, raw: &IndexMap<String, Value>) -> bool {
    let Some((d, name)) = whole_target(eq) else {
        return false;
    };
    let Some(var) = model.variables.get(name) else {
        return false;
    };
    let scalar = match &var.shape {
        None => d,
        Some(s) => s.is_empty(),
    };
    let mut refs = Vec::new();
    applied(&eq.rhs, raw, &mut refs);
    !scalar && !refs.is_empty()
}

type Lifted = (Vec<Equation>, IndexMap<String, Value>);

/// The equations and definitions of model `name`, with each elementwise
/// application lifted as `flatten` lifts it; `None` when there is none.
pub(crate) fn lift_applications(
    file: &EsmFile,
    name: &str,
    model: &Model,
    raw: &IndexMap<String, Value>,
) -> Result<Option<Lifted>, BandError> {
    let todo: Vec<usize> = (0..model.equations.len())
        .filter(|&i| may_be_elementwise(&model.equations[i], model, raw))
        .collect();
    let arrays = |v: &earthsci_ast::ModelVariable| v.shape.as_ref().is_some_and(|s| !s.is_empty());
    // a flattened system written as one model is lifted already, and its scoped
    // names are not ones `flatten` takes in a declaration (esm-spec §4.9.1.3)
    let scoped = model.variables.keys().any(|n| n.contains('.'));
    if todo.is_empty() || scoped || !model.variables.values().any(arrays) {
        return Ok(None);
    }
    let flat = earthsci_ast::flatten(&single_model(file, name, model))
        .map_err(|e| BandError(format!("model `{name}`: {e}")))?;
    let prefix = format!("{name}.");
    let mut lifted: HashMap<(bool, String), &Expr> = HashMap::new();
    for eq in &flat.equations {
        let Some((d, n)) = whole_target(eq) else {
            continue;
        };
        // a state the pointwise lift put on a grid is an array only there
        if !flat.lifted_shapes.contains_key(n)
            && matches!(&eq.rhs, Expr::Operator(r) if r.op == "faq")
        {
            lifted.insert(
                (d, n.strip_prefix(&prefix).unwrap_or(n).to_string()),
                &eq.rhs,
            );
        }
    }
    let mut out = model.equations.clone();
    let mut reached = HashSet::new();
    for i in todo {
        let (d, n) = whole_target(&model.equations[i]).expect("a whole-array equation");
        let Some(rhs) = lifted.get(&(d, n.to_string())) else {
            continue;
        };
        let wire = serde_json::to_value(rhs).expect("an expression serializes");
        reach(&wire, &flat.template_registry, &mut reached);
        out[i].rhs = serde_json::from_value(unscoped(&wire, &prefix))
            .map_err(|e| BandError(format!("equation of `{n}`: {e}")))?;
    }
    let mut defs = raw.clone();
    for (k, v) in &flat.template_registry {
        if reached.contains(k) && !raw.contains_key(k) {
            defs.insert(k.clone(), unscoped(v, &prefix));
        }
    }
    Ok(Some((out, defs)))
}

// The definitions the references of `x` reach in `reg`.
fn reach(x: &Value, reg: &IndexMap<String, Value>, acc: &mut HashSet<String>) {
    let mut refs = Vec::new();
    raw_refs(x, &mut refs);
    for (n, _) in refs {
        if let Some(d) = reg.get(&n) {
            if acc.insert(n) {
                reach(&d["body"], reg, acc);
            }
        }
    }
}

// `file` uncoupled, as the view of model `name` reads it: the model alone, or
// with the file's other components when it reads one by its scoped name.
fn single_model(file: &EsmFile, name: &str, model: &Model) -> EsmFile {
    let mut one = file.clone();
    one.coupling = None;
    let models = file.models.iter().flat_map(|m| m.keys());
    let systems = file.reaction_systems.iter().flat_map(|m| m.keys());
    let others: Vec<String> = models
        .chain(systems)
        .filter(|k| *k != name)
        .map(|k| format!("{k}."))
        .collect();
    let reads = |e: &Expr| reads_component(e, &others);
    if model
        .equations
        .iter()
        .any(|eq| reads(&eq.lhs) || reads(&eq.rhs))
    {
        return one;
    }
    one.models = Some(IndexMap::from([(name.to_string(), model.clone())]));
    one.reaction_systems = None;
    if let Some(t) = &mut one.component_templates {
        t.retain(|k, _| *k == format!("models.{name}"));
    }
    one
}

// Whether `e` reads a variable of a component, by the scopes `others`.
fn reads_component(e: &Expr, others: &[String]) -> bool {
    match e {
        Expr::Variable(v) => others.iter().any(|o| v.starts_with(o)),
        Expr::Operator(n) => {
            let mut found = false;
            n.for_each_child(&mut |c| found = found || reads_component(c, others));
            found
        }
        _ => false,
    }
}

// A JSON value of the flattened model in the model's own names.
fn unscoped(x: &Value, prefix: &str) -> Value {
    match x {
        Value::String(s) => Value::from(s.strip_prefix(prefix).unwrap_or(s)),
        Value::Array(a) => a.iter().map(|v| unscoped(v, prefix)).collect(),
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, v)| {
                    let k = k.strip_prefix(prefix).unwrap_or(k);
                    (k.to_string(), unscoped(v, prefix))
                })
                .collect(),
        ),
        _ => x.clone(),
    }
}

/// An application in elementwise position that still reads a whole array where
/// its definition reads a number has no element `flatten` could give a cell:
/// the array has no index sets, or one the equation's target lacks
/// (`array_shape_mismatch`, esm-spec §9.6.11). Its derivative at a cell does
/// not exist either, so the view is refused.
fn refuse_whole_arrays(sv: &SysView) -> Result<(), BandError> {
    let Some(layer) = &sv.refs else {
        return Ok(());
    };
    let mut todo = Vec::new();
    for eq in sv.equations.iter() {
        let mut refs = Vec::new();
        applied(&eq.rhs, &layer.registry, &mut refs);
        todo.extend(refs.into_iter().map(|r| (eq, r)));
    }
    if todo.is_empty() {
        return Ok(());
    }
    let ctx = ctx_of(sv)?;
    with_layer(&sv.refs, || {
        todo.iter()
            .try_for_each(|(eq, r)| refuse_whole_array(eq, r, layer, &ctx))
    })
}

fn refuse_whole_array(
    eq: &Equation,
    r: &ExpressionNode,
    layer: &RefLayer,
    ctx: &Ctx,
) -> Result<(), BandError> {
    let d = layer.def(r.name.as_deref().unwrap_or(""))?;
    if d.rank > 0 {
        return Ok(());
    }
    for p in &d.params {
        if !d.value.contains(p) || d.structural.contains(p) {
            continue;
        }
        let Some(b) = r.bindings.as_ref().and_then(|m| m.get(p)) else {
            continue;
        };
        // extents that are not static are refused where they are needed
        if layer.expr_shape(b, ctx).map_or(true, |s| s.is_empty()) {
            continue;
        }
        let target = defined_name(eq)
            .or_else(|| lhs_state(eq))
            .unwrap_or_else(|| "?".into());
        return Err(BandError(format!(
            "array_shape_mismatch: equation of `{target}`: operator `{}` reads its parameter \
             `{p}` as a number and is given a whole array; an array given there must be declared \
             over index sets, each one of the equation's target (esm-spec §9.6.11), and \
             EarthSciAST before 0.23.1 takes such an application in no differential equation",
            d.name
        )));
    }
    Ok(())
}

// ── applications the lift does not reach ────────────────────────────────────
//
// An application is an elementwise array expression wherever it is written
// (esm-spec §9.6.11), and three places hold one that `flatten` leaves as it is:
// the value of a `makearray` region, the array an `index` reads, and an argument
// that a definition reads only as an array. Each is written here per cell, as the
// lift writes an equation: a region's value as the `faq` over the region's cells
// of the value read at each, an argument as the `faq` over its index sets, and
// `index(twice(u, b), i)` as `twice(index(u, i), b)`. An operand is read by
// index-set name (esm-spec §4.3.4).

type R<T> = Result<T, BandError>;

/// `sv`, refused or with every application read per cell.
pub(crate) fn view_at_cells(mut sv: SysView) -> R<SysView> {
    refuse_whole_arrays(&sv)?;
    let Some(layer) = sv.refs.clone() else {
        return Ok(sv);
    };
    let mut todo = Vec::new();
    with_layer(&sv.refs, || {
        for (i, eq) in sv.equations.iter().enumerate() {
            if unlifted(&eq.rhs, &layer)? {
                todo.push(i);
            }
        }
        R::Ok(())
    })?;
    if todo.is_empty() {
        return Ok(sv);
    }
    let ctx = ctx_of(&sv)?;
    let mut eqs = sv.equations.into_owned();
    with_layer(&sv.refs, || {
        todo.into_iter().try_for_each(|i| -> R<()> {
            let target = defined_name(&eqs[i])
                .or_else(|| lhs_state(&eqs[i]))
                .unwrap_or_else(|| "?".into());
            let axes = ctx.axes.get(&target).map(Vec::as_slice);
            eqs[i].rhs = Cells::new(&ctx, &target)?.of(&eqs[i].rhs, axes)?;
            Ok(())
        })
    })?;
    sv.equations = std::borrow::Cow::Owned(eqs);
    Ok(sv)
}

pub(crate) fn argument_cells(b: &Expr, ctx: &Ctx, name: &str) -> R<Expr> {
    Cells::new(ctx, name)?.argument(b.clone())
}

/// The body of definition `name` with every application read per cell.
pub(crate) fn cells_of_body(body: &Expr, ctx: &Ctx, name: &str) -> R<Expr> {
    match current_layer() {
        Some(l) if unlifted(body, &l)? => Cells::new(ctx, name)?.of(body, None),
        _ => Ok(body.clone()),
    }
}

// Whether `e` holds an application in elementwise position, of a definition of
// the system or one derived from it.
fn holds_application(e: &Expr, layer: &RefLayer) -> R<bool> {
    let Expr::Operator(n) = e else {
        return Ok(false);
    };
    if is_ref(e) {
        return Ok(layer.def(n.name.as_deref().unwrap_or(""))?.rank == 0);
    }
    if elementwise(&n.op) {
        for a in &n.args {
            if holds_application(a, layer)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

// The arguments of reference `r` that its definition reads only as an array.
fn whole_args<'e>(r: &'e ExpressionNode, layer: &RefLayer) -> R<Vec<&'e Expr>> {
    let d = layer.def(r.name.as_deref().unwrap_or(""))?;
    let whole = |p: &&String| d.array.contains(*p) && !d.value.contains(*p);
    let bound = |p| r.bindings.as_ref().and_then(|m| m.get(p));
    Ok(d.params.iter().filter(whole).filter_map(bound).collect())
}

// Whether `e` holds an application in one of these places.
fn unlifted(e: &Expr, layer: &RefLayer) -> R<bool> {
    let Expr::Operator(n) = e else {
        return Ok(false);
    };
    let held: Vec<&Expr> = match n.op.as_str() {
        "makearray" => n.values.iter().flatten().collect(),
        "index" => n.args.iter().take(1).collect(),
        _ if is_ref(e) => whole_args(n, layer)?,
        _ => Vec::new(),
    };
    for x in held {
        if holds_application(x, layer)? {
            return Ok(true);
        }
    }
    let mut found = Ok(false);
    n.for_each_child(&mut |c| {
        if matches!(found, Ok(false)) {
            found = unlifted(c, layer);
        }
    });
    found
}

// Whether elementwise expression `e` has a `makearray` operand.
fn holds_makearray(e: &Expr) -> bool {
    match e {
        Expr::Operator(n) if n.op == "makearray" => true,
        Expr::Operator(n) if !matches!(n.op.as_str(), "faq" | "index") && !is_ref(e) => {
            n.args.iter().any(holds_makearray)
        }
        _ => false,
    }
}

// The applications of one equation (or definition), `target`, read per cell.
struct Cells<'c> {
    ctx: &'c Ctx,
    layer: std::rc::Rc<RefLayer>,
    target: &'c str,
}

impl<'c> Cells<'c> {
    fn new(ctx: &'c Ctx, target: &'c str) -> R<Self> {
        let layer = current_layer()
            .ok_or_else(|| BandError("an operator reference with no registry in scope".into()))?;
        Ok(Cells { ctx, layer, target })
    }

    fn elementwise(&self, e: &Expr) -> R<bool> {
        Ok(is_array_expr(e, self.ctx) && holds_application(e, &self.layer)?)
    }

    // `e` with every such application read per cell. `axes` are the index sets
    // of the array `e` is an elementwise part of, `None` when it names none.
    fn of(&self, e: &Expr, axes: Option<&[String]>) -> R<Expr> {
        let Expr::Operator(n) = e else {
            return Ok(e.clone());
        };
        match n.op.as_str() {
            "makearray" => {
                let mut out = (**n).clone();
                let regions = n.regions.iter().flatten();
                for (v, r) in out.values.iter_mut().flatten().zip(regions) {
                    let shape = r
                        .iter()
                        .map(|r| region_bounds(r).map(|(lo, hi)| hi - lo + 1))
                        .collect::<R<Vec<_>>>()?;
                    let axes = axes.filter(|a| a.len() == shape.len());
                    *v = self.region(v, &shape, axes)?;
                }
                Ok(Expr::operator(out))
            }
            "index" => {
                let mut out = (**n).clone();
                for a in &mut out.args {
                    *a = self.of(a, None)?;
                }
                if !out.args.is_empty() && self.elementwise(&out.args[0])? {
                    let axes = self.axes(&out.args[0])?;
                    return self.read(&out.args[0], &out.args[1..], axes.as_deref());
                }
                Ok(Expr::operator(out))
            }
            "faq" => try_map_children(e, &mut |c| self.of(c, None)),
            _ if is_ref(e) => {
                let whole = whole_args(n, &self.layer)?;
                try_map_children(e, &mut |c| {
                    let b = self.of(c, None)?;
                    match whole.iter().any(|x| std::ptr::eq(*x, c)) {
                        true => self.argument(b),
                        false => Ok(b),
                    }
                })
            }
            _ => try_map_children(e, &mut |c| self.of(c, axes)),
        }
    }

    // The array argument `e`, over the union of its operands' index sets.
    fn argument(&self, e: Expr) -> R<Expr> {
        if holds_makearray(&e) || !holds_application(&e, &self.layer)? {
            return Ok(e);
        }
        let axes = self.axes(&e)?;
        let shape = if let Some(a) = &axes {
            a.iter()
                .map(|axis| {
                    self.ctx.index_sets.get(axis).copied().ok_or_else(|| {
                        BandError(format!("range over undeclared index set `{axis}`"))
                    })
                })
                .collect::<R<Vec<_>>>()?
        } else {
            // Specialized definition parameters have extents but no axis names.
            let mut operands = Vec::new();
            self.operands(&e, &mut operands)?;
            let shape = self.layer.expr_shape(operands[0], self.ctx)?;
            for x in &operands[1..] {
                if self.layer.expr_shape(x, self.ctx)? != shape {
                    return Ok(e);
                }
            }
            shape
        };
        if shape.is_empty() {
            return Ok(e);
        }
        let names = cell_names(&e, &shape, &[]);
        let idx: Vec<Expr> = names.iter().cloned().map(Expr::Variable).collect();
        Ok(cell_faq(
            self.read(&e, &idx, axes.as_deref())?,
            &names,
            &shape,
        ))
    }

    // The value `e` of a region of extents `shape`, whose dimensions are over
    // `axes`. A value spans the region's dimensions, or those of more than one
    // cell (esm-spec §4.3.2).
    fn region(&self, e: &Expr, shape: &[i64], axes: Option<&[String]>) -> R<Expr> {
        let Expr::Operator(n) = e else {
            return Ok(e.clone());
        };
        let spanned = |full: bool| -> Vec<usize> {
            (0..shape.len()).filter(|&k| full || shape[k] > 1).collect()
        };
        let over = |axes: &[String], dims: &[usize]| -> Vec<String> {
            dims.iter().map(|&k| axes[k].clone()).collect()
        };
        if !self.elementwise(e)? {
            let rank = n.regions.iter().flatten().next().map(Vec::len);
            return match (axes, rank) {
                (Some(axes), Some(rank)) if n.op == "makearray" => {
                    self.of(e, Some(&over(axes, &spanned(rank == shape.len()))))
                }
                _ => self.of(e, None),
            };
        }
        // an operand no index can be pushed into keeps its own cells
        if holds_makearray(e) {
            return try_map_children(e, &mut |c| self.region(c, shape, axes));
        }
        // one value, at every cell of the region
        if self.rank(e)? == 0 {
            return self.of(e, None);
        }
        let extents = |names: &[String]| -> Vec<i64> {
            let size = |a| self.ctx.index_sets.get(a).copied().unwrap_or(0);
            names.iter().map(size).collect()
        };
        let own = self.axes(e)?;
        let dims = spanned(match (&own, axes) {
            (None, _) => self.rank(e)? == shape.len(),
            (Some(own), None) => own.len() == shape.len(),
            (Some(_), Some(axes)) => extents(axes) == shape,
        });
        let over = match axes {
            Some(axes) if own.is_some() => Some(over(axes, &dims)),
            _ => own,
        };
        let cells: Vec<i64> = dims.iter().map(|&k| shape[k]).collect();
        if let Some(o) = over.as_ref().filter(|o| extents(o) != cells) {
            let by = |n: &[i64]| {
                let n: Vec<String> = n.iter().map(i64::to_string).collect();
                n.join(" x ")
            };
            return Err(BandError(format!(
                "array_shape_mismatch: equation of `{}`: an operator application over ({}), of \
                 extents {}, is the value of a `makearray` region of {} cells (esm-spec §4.3.2)",
                self.target,
                o.join(", "),
                by(&extents(o)),
                by(shape)
            )));
        }
        let names = cell_names(e, &cells, &[]);
        let idx: Vec<Expr> = names.iter().cloned().map(Expr::Variable).collect();
        let body = self.read(&self.of(e, None)?, &idx, over.as_deref())?;
        Ok(cell_faq(body, &names, &cells))
    }

    // The array operands read at the cell of elementwise expression `e`.
    fn operands<'e>(&self, e: &'e Expr, out: &mut Vec<&'e Expr>) -> R<()> {
        let n = match e {
            Expr::Variable(v) => {
                if self.ctx.shapes.contains_key(v) {
                    out.push(e);
                }
                return Ok(());
            }
            Expr::Operator(n) => n,
            _ => return Ok(()),
        };
        if n.op == "faq" {
            if n.output_idx.as_ref().is_some_and(|o| !o.is_empty()) {
                out.push(e);
            }
        } else if is_ref(e) {
            let d = self.layer.def(n.name.as_deref().unwrap_or(""))?;
            for a in crate::inline::value_args(n, &d) {
                self.operands(a, out)?;
            }
        } else if n.op != "index" {
            for a in &n.args {
                self.operands(a, out)?;
            }
        }
        Ok(())
    }

    fn rank(&self, e: &Expr) -> R<usize> {
        let mut out = Vec::new();
        self.operands(e, &mut out)?;
        let rank = |x: &&Expr| match x {
            Expr::Variable(v) => self.ctx.shapes[v].len(),
            Expr::Operator(n) => n.output_idx.as_ref().map_or(0, Vec::len),
            _ => 0,
        };
        Ok(out.iter().map(rank).max().unwrap_or(0))
    }

    fn named(&self, x: &Expr) -> Option<Vec<String>> {
        match x {
            Expr::Variable(v) => self.ctx.axes.get(v).cloned(),
            Expr::Operator(n) => faq_axes(n),
            _ => None,
        }
    }

    // The union of the operands' index sets in order of first appearance
    // (esm-spec §4.3.4); `None` when an operand names none.
    fn axes(&self, e: &Expr) -> R<Option<Vec<String>>> {
        let mut out = Vec::new();
        self.operands(e, &mut out)?;
        let Some(named) = out
            .iter()
            .map(|x| self.named(x))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        if named.windows(2).all(|w| w[0] == w[1]) {
            return Ok(Some(named.into_iter().next().unwrap_or_default()));
        }
        let mut union: Vec<String> = Vec::new();
        for a in named.into_iter().flatten() {
            if !union.contains(&a) {
                union.push(a);
            }
        }
        Ok(Some(union))
    }

    // `e` at cell `idx` of its result over `axes`. Without `axes` its operands
    // are read by position.
    fn read(&self, e: &Expr, idx: &[Expr], axes: Option<&[String]>) -> R<Expr> {
        let refuse = |what: String| {
            BandError(format!(
                "array_shape_mismatch: equation of `{}`: an operator application reads {what} \
                 (esm-spec §9.6.11)",
                self.target
            ))
        };
        if let Some(a) = axes.filter(|a| a.len() != idx.len()) {
            let (over, n) = (a.join(", "), idx.len());
            return Err(refuse(format!("operands over ({over}) at {n} indices")));
        }
        push_index(e, idx, self.ctx, &|x: &Expr| {
            let name = match x {
                Expr::Variable(v) => v.as_str(),
                _ => "faq",
            };
            let at = match (axes, self.named(x)) {
                (Some(axes), Some(own)) if own != axes => {
                    aligned_row_idx(&own, axes, idx, self.target, name)?
                }
                _ => idx.to_vec(),
            };
            let rank = self.ctx.shapes.get(name).map_or(at.len(), Vec::len);
            if rank != at.len() {
                let n = at.len();
                return Err(refuse(format!("`{name}` of rank {rank} at {n} indices")));
            }
            Ok(Some(at))
        })
    }
}

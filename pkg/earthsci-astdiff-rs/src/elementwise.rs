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

use crate::bands::{is_array_expr, BandError, Ctx};
use crate::operator_refs::{is_ref, raw_refs, with_layer, RefLayer};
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
pub(crate) fn applied<'a>(
    e: &'a Expr,
    raw: &IndexMap<String, Value>,
    out: &mut Vec<&'a ExpressionNode>,
) {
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
///
/// The value of a `makearray` region is not lifted: the band calculus reads it
/// at the cell (`ref_at_cell`). A parameter read both at the element and as a
/// whole would need two arguments there, which one reference cannot give, so
/// such an application is refused.
pub(crate) fn refuse_whole_arrays(sv: &SysView) -> Result<(), BandError> {
    let Some(layer) = &sv.refs else {
        return Ok(());
    };
    let mut todo = Vec::new();
    for eq in sv.equations.iter() {
        let mut refs = Vec::new();
        applied(&eq.rhs, &layer.registry, &mut refs);
        todo.extend(refs.into_iter().map(|r| (eq, r)));
    }
    let mut inside = Vec::new();
    for eq in sv.equations.iter() {
        applied_in_regions(&eq.rhs, &layer.registry, &mut inside);
    }
    if todo.is_empty() && inside.is_empty() {
        return Ok(());
    }
    let ctx = ctx_of(sv)?;
    with_layer(&sv.refs, || {
        todo.iter()
            .try_for_each(|(eq, r)| refuse_whole_array(eq, r, layer, &ctx))?;
        inside
            .iter()
            .try_for_each(|r| refuse_two_reads(r, layer, &ctx))
    })
}

// The applications in elementwise position of a `makearray` region's value.
fn applied_in_regions<'a>(
    e: &'a Expr,
    raw: &IndexMap<String, Value>,
    out: &mut Vec<&'a ExpressionNode>,
) {
    if let Expr::Operator(n) = e {
        if n.op == "makearray" {
            for v in n.values.iter().flatten() {
                applied(v, raw, out);
            }
        }
        n.for_each_child(&mut |c| applied_in_regions(c, raw, out));
    }
}

fn refuse_two_reads(r: &ExpressionNode, layer: &RefLayer, ctx: &Ctx) -> Result<(), BandError> {
    let d = layer.def(r.name.as_deref().unwrap_or(""))?;
    if d.rank > 0 {
        return Ok(());
    }
    let mut nested = Vec::new();
    for arg in crate::inline::value_args(r, &d) {
        applied(arg, &layer.registry, &mut nested);
    }
    for inner in nested {
        refuse_two_reads(inner, layer, ctx)?;
    }
    for p in &d.params {
        if !(d.value.contains(p) && d.array.contains(p)) {
            continue;
        }
        let arg = r.bindings.as_ref().and_then(|m| m.get(p));
        if arg.is_some_and(|b| is_array_expr(b, ctx)) {
            return Err(BandError(format!(
                "operator `{}`, applied elementwise inside a `makearray` region, reads its \
                 parameter `{p}` both at the element and as a whole; define an observed by \
                 the application and read that (esm-spec §9.6.11)",
                d.name
            )));
        }
    }
    Ok(())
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

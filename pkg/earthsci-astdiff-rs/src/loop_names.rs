//! Loop symbols apart from the names around them (loop_names.jl).
//!
//! Which meaning a name has when a loop symbol is spelled like something else
//! depends on where it stands, and the two rules are opposite:
//!
//! * In a model's equation the LOOP SYMBOL wins: a name a node binds denotes
//!   that index everywhere under the node, whatever the component declares
//!   (esm-spec §4.3 "Shadowing").
//! * In a definition's body the PARAMETER wins: substitution is
//!   position-blind, so every occurrence of a parameter's name is the
//!   argument, under a loop of that name too, and the loop's own symbol is
//!   then read nowhere (esm-spec §9.6.3 constraint 5). A `ranges` key is not
//!   an occurrence.
//!
//! The calculus reads names without asking which rule applies. So both cases
//! are settled where an expression enters, by renaming the loop symbol: after
//! [`distinct_loops`] (an equation, against the names its system declares) and
//! [`distinct_params`] (a body, against its definition's parameters) no loop
//! symbol has the name of anything else in scope, and nothing after them needs
//! either rule. Both rewrite the wire form, where a node's every field is in
//! sight (a join names loop symbols as strings), and only an expression with
//! such a loop symbol: any other is returned as it is.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use earthsci_ast::{Equation, Expr, ExpressionNode};
use serde_json::{Map, Value};

use crate::bands::BandError;
use crate::inline::{binders, strip_generated};
use crate::operator_refs::RefLayer;

type R<T> = Result<T, BandError>;
type Names = BTreeMap<String, String>;

/// The fields of a node's wire form that hold expressions.
pub(crate) const WIRE_EXPRS: [&str; 7] =
    ["args", "values", "expr", "filter", "key", "lower", "upper"];

/// Whether a node of `e` binds one of `names` as a loop symbol.
fn binds_one_of(e: &Expr, names: &HashSet<String>) -> bool {
    fn walk(e: &Expr, names: &HashSet<String>, seen: &mut HashSet<*const ExpressionNode>) -> bool {
        let Expr::Operator(n) = e else { return false };
        if !seen.insert(Arc::as_ptr(n)) {
            return false;
        }
        if n.ranges.iter().flatten().any(|(k, _)| names.contains(k))
            || n.output_idx.iter().flatten().any(|k| names.contains(k))
            || n.int_var.as_ref().is_some_and(|k| names.contains(k))
        {
            return true;
        }
        let mut found = false;
        n.for_each_child(&mut |c: &Expr| found = found || walk(c, names, seen));
        found
    }
    walk(e, names, &mut HashSet::new())
}

/// Every string and object key of a wire form.
pub(crate) fn strings(x: &Value, acc: &mut HashSet<String>) {
    match x {
        Value::String(s) => {
            acc.insert(s.clone());
        }
        Value::Array(a) => a.iter().for_each(|y| strings(y, acc)),
        Value::Object(m) => {
            for (k, v) in m {
                acc.insert(k.clone());
                strings(v, acc);
            }
        }
        _ => {}
    }
}

pub(crate) fn wire(e: &Expr) -> R<Value> {
    serde_json::to_value(e)
        .map_err(|e| BandError(format!("an expression has no serialized form: {e}")))
}

pub(crate) fn typed(v: Value) -> R<Expr> {
    serde_json::from_value(v).map_err(|e| {
        BandError(format!(
            "an expression whose loop symbols were renamed has no typed form: {e}"
        ))
    })
}

fn output_symbols(m: &Map<String, Value>) -> impl Iterator<Item = &str> {
    m.get("output_idx")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

fn range_symbols(m: &Map<String, Value>) -> impl Iterator<Item = &str> {
    m.get("ranges")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|r| r.keys().map(String::as_str))
}

/// The loop symbols a node binds.
pub(crate) fn loops(m: &Map<String, Value>) -> BTreeSet<&str> {
    range_symbols(m)
        .chain(output_symbols(m))
        .chain(m.get("var").and_then(Value::as_str))
        .collect()
}

/// A new name for the loop symbol `n`, spelled as the inliner's renamed
/// indices are.
pub(crate) fn loop_name(n: &str, taken: impl Fn(&str) -> bool) -> String {
    let base = strip_generated(n);
    (1..)
        .map(|k| format!("_c{k}_{base}"))
        .find(|c| !taken(c))
        .expect("an unused name")
}

/// A new name for each of `own` that `names` holds, clear of `taken` and of
/// `outer`, spelled as the inliner's renamed indices are.
fn new_names<'a>(
    own: impl Iterator<Item = &'a str>,
    names: &HashSet<String>,
    taken: &HashSet<String>,
    outer: &[String],
) -> Names {
    let mut new = Names::new();
    for n in own.filter(|n| names.contains(*n)) {
        let fresh = loop_name(n, |c| {
            taken.contains(c) || outer.iter().any(|x| x == c) || new.values().any(|x| *x == c)
        });
        new.insert(n.to_string(), fresh);
    }
    new
}

/// `e`, an expression of a model, with every loop symbol that is one of
/// `names` renamed, with the reads it binds (esm-spec §4.3 "Shadowing").
pub(crate) fn distinct_loops(e: &Expr, names: &HashSet<String>) -> R<Expr> {
    distinct_loops_beside(e, names, None)
}

/// [`distinct_loops`] with the new names clear of those in `beside` too.
fn distinct_loops_beside(e: &Expr, names: &HashSet<String>, beside: Option<&Expr>) -> R<Expr> {
    if !binds_one_of(e, names) {
        return Ok(e.clone());
    }
    let w = wire(e)?;
    let mut taken = names.clone();
    strings(&w, &mut taken);
    if let Some(b) = beside {
        strings(&wire(b)?, &mut taken);
    }
    typed(loops_wire(&w, names, &taken, &Names::new()))
}

pub(crate) fn loops_wire(
    x: &Value,
    names: &HashSet<String>,
    taken: &HashSet<String>,
    ren: &Names,
) -> Value {
    let m = match x {
        Value::String(s) => return ren.get(s).map_or_else(|| x.clone(), |n| n.as_str().into()),
        Value::Array(a) => return a.iter().map(|y| loops_wire(y, names, taken, ren)).collect(),
        Value::Object(m) => m,
        _ => return x.clone(),
    };
    let own = loops(m);
    let mut ren: Names = ren
        .iter()
        .filter(|(k, _)| !own.contains(k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let outer: Vec<String> = ren.values().cloned().collect();
    ren.extend(new_names(own.into_iter(), names, taken, &outer));
    let sub = |y: &Value| loops_wire(y, names, taken, &ren);
    let name = |n: &String| ren.get(n).unwrap_or(n).clone();
    let out = m.iter().map(|(k, v)| {
        let v = match (k.as_str(), v) {
            (k, v) if WIRE_EXPRS.contains(&k) => sub(v),
            ("bindings", Value::Object(b)) => b.iter().map(|(p, e)| (p.clone(), sub(e))).collect(),
            ("ranges", Value::Object(r)) => r
                .iter()
                .map(|(n, r)| {
                    let r = match r {
                        Value::Object(set) => set
                            .iter()
                            .map(|(k, v)| {
                                let v = if k == "of" {
                                    renamed(v, &ren)
                                } else {
                                    v.clone()
                                };
                                (k.clone(), v)
                            })
                            .collect(),
                        r => sub(r),
                    };
                    (name(n), r)
                })
                .collect(),
            ("output_idx" | "var" | "join", v) => renamed(v, &ren),
            (_, v) => v.clone(),
        };
        (k.clone(), v)
    });
    Value::Object(out.collect())
}

/// `x` with every string that `ren` holds replaced.
fn renamed(x: &Value, ren: &Names) -> Value {
    match x {
        Value::String(s) => ren.get(s).map_or_else(|| x.clone(), |n| n.as_str().into()),
        Value::Array(a) => a.iter().map(|y| renamed(y, ren)).collect(),
        Value::Object(m) => m
            .iter()
            .map(|(k, v)| (k.clone(), renamed(v, ren)))
            .collect(),
        _ => x.clone(),
    }
}

/// A definition's `body` with every loop symbol that is one of its `params`
/// renamed in its `ranges`, the one place that binds it: each other occurrence
/// of the name is the parameter (esm-spec §9.6.3 constraint 5). An output
/// index spelled like a parameter is an occurrence too, which the argument
/// names; no reference reaches such a body (`captures::resolve_captures`).
pub(crate) fn distinct_params(body: Expr, params: &[String]) -> R<Expr> {
    let ps: HashSet<String> = params.iter().cloned().collect();
    if !binds_one_of(&body, &ps) {
        return Ok(body);
    }
    let w = wire(&body)?;
    let mut taken = ps.clone();
    strings(&w, &mut taken);
    typed(params_wire(&w, &ps, &taken, &[]))
}

pub(crate) fn params_wire(
    x: &Value,
    params: &HashSet<String>,
    taken: &HashSet<String>,
    outer: &[String],
) -> Value {
    let m = match x {
        Value::Array(a) => {
            return a
                .iter()
                .map(|y| params_wire(y, params, taken, outer))
                .collect()
        }
        Value::Object(m) => m,
        _ => return x.clone(),
    };
    let mut own: Vec<&str> = range_symbols(m).collect();
    own.sort_unstable();
    let new = new_names(own.into_iter(), params, taken, outer);
    let outer: Vec<String> = outer.iter().chain(new.values()).cloned().collect();
    m.iter()
        .map(|(k, v)| {
            let v = match (k.as_str(), v) {
                ("ranges", Value::Object(r)) => r
                    .iter()
                    .map(|(n, r)| (new.get(n).unwrap_or(n).clone(), r.clone()))
                    .collect(),
                (_, v) => params_wire(v, params, taken, &outer),
            };
            (k.clone(), v)
        })
        .collect()
}

/// The equations of a view as the calculus takes them: a right-hand side that
/// reads the output symbols of its left-hand `faq` is a `faq` over them (§4.3:
/// they are bound over the whole equation), and no loop symbol has the name of
/// anything the view declares, or of `t`. `None` where they are so already.
pub(crate) fn distinct_equations<'n>(
    eqs: &[Equation],
    variables: impl Iterator<Item = &'n String>,
    refs: Option<&RefLayer>,
) -> R<Option<Vec<Equation>>> {
    let mut names: HashSet<String> = variables.cloned().collect();
    names.insert("t".into());
    let as_it_is = |eq: &Equation| {
        !binds_one_of(&eq.lhs, &names)
            && !binds_one_of(&eq.rhs, &names)
            && lhs_loops_read(&eq.lhs, &eq.rhs).is_none()
            && at_cells(&eq.rhs, refs).is_none()
    };
    if eqs.iter().all(as_it_is) {
        return Ok(None);
    }
    eqs.iter()
        .map(|eq| {
            let mut eq = eq.clone();
            // `flatten` writes this form from EarthSciAST 0.23.1 on
            if let Some(n) = lhs_loops_read(&eq.lhs, &eq.rhs) {
                let own: Vec<&String> = n.output_idx.iter().flatten().collect();
                let ranges = n.ranges.as_ref().map(|r| {
                    r.iter()
                        .filter(|(k, _)| own.contains(k))
                        .map(|(k, r)| (k.clone(), r.clone()))
                        .collect()
                });
                eq.rhs = Expr::Operator(Arc::new(ExpressionNode {
                    op: "faq".into(),
                    output_idx: n.output_idx.clone(),
                    ranges,
                    expr: Some(Box::new(eq.rhs.clone())),
                    ..Default::default()
                }));
            }
            if let Some(rhs) = at_cells(&eq.rhs, refs) {
                eq.rhs = rhs;
            }
            // new names clear of both sides, so that `faq{i}(y[i]) ~ faq{i}(…)`
            // keeps one name for its `i`
            let lhs = distinct_loops_beside(&eq.lhs, &names, Some(&eq.rhs))?;
            eq.rhs = distinct_loops_beside(&eq.rhs, &names, Some(&eq.lhs))?;
            eq.lhs = lhs;
            Ok(eq)
        })
        .collect::<R<Vec<_>>>()
        .map(Some)
}

/// A right-hand `faq` with every array operand of its body's elementwise
/// operators that spans the same index sets read at the cell: an array operand
/// is aligned by the names of its index sets (esm-spec §4.3.4). `None` when it
/// has none.
fn at_cells(rhs: &Expr, refs: Option<&RefLayer>) -> Option<Expr> {
    fn at(e: &Expr, cell: &HashMap<String, Expr>, refs: Option<&RefLayer>) -> Option<Expr> {
        let Expr::Operator(n) = e else { return None };
        if let Some(a) = axes_of(e, refs) {
            if a.len() != cell.len() || a.iter().collect::<HashSet<_>>().len() != a.len() {
                return None;
            }
            let mut args = vec![e.clone()];
            for axis in a {
                args.push(cell.get(&axis)?.clone());
            }
            return Some(crate::helpers::op("index", args));
        }
        let whole = matches!(n.op.as_str(), "index" | "makearray") || n.expr.is_some();
        if whole || crate::operator_refs::ref_node(e).is_some() {
            return None;
        }
        let new: Vec<_> = n.args.iter().map(|x| at(x, cell, refs)).collect();
        if new.iter().all(Option::is_none) {
            return None;
        }
        let mut out = e.clone();
        let args = &mut out.node_mut().expect("an operator node").args;
        for (x, new) in args.iter_mut().zip(new) {
            if let Some(new) = new {
                *x = new;
            }
        }
        Some(out)
    }
    let Expr::Operator(n) = rhs else { return None };
    if n.op != "faq" {
        return None;
    }
    let axes = axes_of(rhs, refs)?;
    let cell: HashMap<_, _> = axes
        .iter()
        .cloned()
        .zip(n.output_idx.as_ref()?.iter().cloned().map(Expr::Variable))
        .collect();
    if cell.len() != axes.len() {
        return None;
    }
    let body = at(n.expr.as_deref()?, &cell, refs)?;
    let mut out = rhs.clone();
    out.node_mut().expect("an operator node").expr = Some(Box::new(body));
    Some(out)
}

/// The index sets that a `faq`, or a reference to a definition whose body is
/// one, spans; `None` for any other expression.
fn axes_of(e: &Expr, refs: Option<&RefLayer>) -> Option<Vec<String>> {
    let Expr::Operator(n) = e else { return None };
    if n.op == "faq" {
        return crate::bands::faq_axes(n);
    }
    crate::operator_refs::ref_node(e)?;
    let body = refs?.registry.get(n.name.as_deref()?)?.get("body")?;
    axes_of(&typed(body.clone()).ok()?, refs)
}

/// The left-hand `faq` whose output symbols `rhs` reads.
fn lhs_loops_read<'a>(lhs: &'a Expr, rhs: &Expr) -> Option<&'a ExpressionNode> {
    let Expr::Operator(n) = lhs else { return None };
    if n.op != "faq" || n.output_idx.iter().flatten().next().is_none() {
        return None;
    }
    let read = names_read(rhs, &HashMap::new());
    n.output_idx
        .iter()
        .flatten()
        .any(|s| read.contains(s))
        .then_some(&**n)
}

/// The names `e` reads that no loop around the read binds. A reference reads,
/// for its definition, those of `closing` that it does not bind.
pub(crate) fn names_read(e: &Expr, closing: &HashMap<String, Vec<String>>) -> BTreeSet<String> {
    fn walk(
        e: &Expr,
        closing: &HashMap<String, Vec<String>>,
        bound: &mut Vec<String>,
        acc: &mut BTreeSet<String>,
    ) {
        let n = match e {
            Expr::Variable(v) => {
                if !bound.contains(v) {
                    acc.insert(v.clone());
                }
                return;
            }
            Expr::Operator(n) => n,
            _ => return,
        };
        if let Some(r) = crate::operator_refs::ref_node(e) {
            for x in r.name.iter().filter_map(|d| closing.get(d)).flatten() {
                let given = r.bindings.as_ref().is_some_and(|b| b.contains_key(x));
                if !given && !bound.contains(x) {
                    acc.insert(x.clone());
                }
            }
        }
        let depth = bound.len();
        bound.extend(binders(n));
        bound.extend(n.int_var.clone());
        n.for_each_child(&mut |c: &Expr| walk(c, closing, bound, acc));
        bound.truncate(depth);
    }
    let mut acc = BTreeSet::new();
    walk(e, closing, &mut Vec::new(), &mut acc);
    acc
}

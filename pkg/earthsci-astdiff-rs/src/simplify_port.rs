//! Faithful port of the Julia reference's `EarthSciAST.simplify` (the
//! bindings' own simplifiers differ in commutative-argument handling; the
//! goldens pin the Julia behavior — same rationale as the Python binding's
//! simplify_port.py).

use std::collections::HashMap;

use earthsci_ast::evaluate;
use earthsci_ast::{Expr, ExpressionNode};

use crate::hashcons::map_children_shared;

const TWO63: f64 = 9_223_372_036_854_775_808.0; // 2^63

/// Special functions never constant-folded (spec §3.1): each binding's
/// evaluator computes them with its own library (Julia SpecialFunctions,
/// Python `math`, Rust `libm`), none correctly rounded, so a folded
/// `gamma(2.5)` could differ by an ulp between bindings. The Julia reference
/// holds them out of `EarthSciAST.simplify`'s fold the same way
/// (`NOFOLD_OPS`, simplify_branches.jl).
pub(crate) const NOFOLD_OPS: &[&str] = &["gamma", "loggamma", "erf", "erfc"];

fn is_lit(e: &Expr) -> bool {
    matches!(e, Expr::Integer(_) | Expr::Number(_))
}

fn lit_val(e: &Expr) -> Option<f64> {
    match e {
        Expr::Integer(i) => Some(*i as f64),
        Expr::Number(x) => Some(*x),
        _ => None,
    }
}

fn is_lit_val(e: &Expr, v: f64) -> bool {
    lit_val(e).map(|x| x == v).unwrap_or(false)
}

pub fn simplify_jl(e: &Expr) -> Expr {
    let Expr::Operator(_) = e else {
        return e.clone();
    };
    // unchanged nodes are kept (`map_children_shared`), not copied: the
    // pass runs twice over every coefficient, and identity memos downstream
    // see a kept node once
    let node_e = map_children_shared(e, &mut simplify_jl);
    let Expr::Operator(node) = &node_e else {
        unreachable!()
    };
    let args = &node.args;
    let o = node.op.as_str();

    // Constant folding through the official evaluator. NaN usually
    // corresponds to a Julia DomainError, but division returns NaN for
    // quotients like 0 / 0 and needs to preserve it through the zero rule.
    if !NOFOLD_OPS.contains(&o) && args.iter().all(is_lit) {
        if let Ok(rv) = evaluate(&node_e, &HashMap::new()) {
            if !rv.is_nan() || o == "/" {
                let all_int = args.iter().all(|a| matches!(a, Expr::Integer(_)));
                if all_int && rv.is_finite() && rv == rv.trunc() && rv.abs() <= TWO63 {
                    if rv.abs() != TWO63 {
                        return Expr::Integer(rv as i64);
                    }
                    // Julia Int64() InexactError at ±2^63 → decline to fold.
                } else {
                    return Expr::Number(rv);
                }
            }
        }
    }

    let rebuild = |a: Vec<Expr>| -> Expr {
        let mut n2: ExpressionNode = (**node).clone();
        n2.args = a;
        Expr::operator(n2)
    };

    match o {
        "+" => {
            let nz: Vec<Expr> = args
                .iter()
                .filter(|a| !is_lit_val(a, 0.0))
                .cloned()
                .collect();
            match nz.len() {
                0 => Expr::Number(0.0),
                1 => nz.into_iter().next().unwrap(),
                n if n == args.len() => node_e.clone(),
                _ => rebuild(nz),
            }
        }
        "*" => {
            if args.iter().any(|a| is_lit_val(a, 0.0)) {
                return Expr::Number(0.0);
            }
            let no: Vec<Expr> = args
                .iter()
                .filter(|a| !is_lit_val(a, 1.0))
                .cloned()
                .collect();
            match no.len() {
                0 => Expr::Number(1.0),
                1 => no.into_iter().next().unwrap(),
                n if n == args.len() => node_e.clone(),
                _ => rebuild(no),
            }
        }
        "^" if args.len() == 2 => {
            let (base, expo) = (&args[0], &args[1]);
            if is_lit_val(expo, 0.0) {
                return Expr::Number(1.0);
            }
            if is_lit_val(expo, 1.0) {
                return base.clone();
            }
            if is_lit_val(base, 0.0) && lit_val(expo).map(|v| v > 0.0).unwrap_or(false) {
                return Expr::Number(0.0);
            }
            if is_lit_val(base, 1.0) {
                return Expr::Number(1.0);
            }
            node_e.clone()
        }
        "-" if args.len() == 2 => {
            if is_lit_val(&args[1], 0.0) {
                args[0].clone()
            } else {
                node_e.clone()
            }
        }
        "/" if args.len() == 2 => {
            if is_lit_val(&args[1], 1.0) {
                return args[0].clone();
            }
            // 0 / x = 0, an integer zero too (EarthSciAST.jl's `is_lit_val`
            // compares an `IntExpr` by value)
            if is_lit_val(&args[0], 0.0) {
                return Expr::Number(0.0);
            }
            node_e.clone()
        }
        _ => node_e.clone(),
    }
}

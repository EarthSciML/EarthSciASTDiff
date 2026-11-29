//! The power rule at a zero base (spec §3, `^`): in a product over ions of
//! `m^stoich` with a parameter exponent, an absent ion (`m = 0`) whose
//! exponent is 0 made `x·b^(x−1)` = `0·0^(−1)` NaN, where the derivative of
//! `b^0` is 0; with a state exponent, `b^x·log(b)` = `0·(−Inf)` made the
//! derivative in `x` NaN, where it is 0. The shared golden
//! (`tests/goldens/zero_power_product.points.json`) holds the exact
//! derivatives at the singular point and at a point away from it, where they
//! match central differences; the Julia and Python bindings check it too.

use std::collections::HashMap;
use std::fs;

use earthsci_ast::Expr;
use earthsci_astdiff::{dscalar, Site};
use serde_json::Value;

mod common;
use common::docvals::doc_jacobian;
use common::{cells_env, load, root};
use earthsci_astdiff::Wrt;

#[test]
fn the_shared_points() {
    let file = load("zero_power_product");
    let g: Value = serde_json::from_str(
        &fs::read_to_string(root().join("tests/goldens/zero_power_product.points.json")).unwrap(),
    )
    .unwrap();
    let params: HashMap<String, Value> = g["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for pt in g["points"].as_array().unwrap() {
        let env = cells_env(&pt["u"], params.clone(), g["t"].as_f64().unwrap());
        let got = doc_jacobian(&file, None, Wrt::States, None, &env).unwrap();
        assert!(got.values().all(|v| v.is_finite()), "{got:?}");
        for e in pt["entries"].as_array().unwrap() {
            let (r, c, v) = (
                e[0].as_str().unwrap().to_string(),
                e[1].as_str().unwrap().to_string(),
                e[2].as_f64().unwrap(),
            );
            let gv = got.get(&(r.clone(), c.clone())).copied().unwrap_or(0.0);
            if v == 0.0 {
                assert_eq!(gv, 0.0, "({r}, {c})");
            } else {
                assert!((gv - v).abs() <= 1e-12 * v.abs(), "({r}, {c}): {gv} vs {v}");
            }
        }
    }
}

fn pow(b: Value, x: Value) -> Expr {
    serde_json::from_value::<Expr>(serde_json::json!({"op": "^", "args": [b, x]})).unwrap()
}

/// `e` at the scalar point `env`, by EarthSciAST's evaluator.
fn value(e: &Expr, env: &[(&str, f64)]) -> f64 {
    let b: HashMap<String, f64> = env.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    earthsci_ast::evaluate(e, &b).unwrap()
}

/// A literal exponent 0 gives 0, another literal the usual form, and an
/// exponent that is not a literal the guarded form, which is 0 at b = 0,
/// x = 0 and x·b^(x−1) elsewhere.
#[test]
fn the_rule() {
    let b = Site::of(&Expr::Variable("b".into()));
    let d = |x: Value| dscalar(&pow("b".into(), x), &b).unwrap();
    let s = |e: Expr| serde_json::to_string(&e).unwrap();
    assert_eq!(s(d(0.into())), "0");
    assert!(!s(d(3.into())).contains("ifelse"));
    assert!(s(d("x".into())).contains("ifelse"));
    assert_eq!(value(&d("x".into()), &[("b", 0.0), ("x", 0.0)]), 0.0);
    let v = value(&d("x".into()), &[("b", 0.5), ("x", 1.5)]);
    assert!((v - 1.5 * 0.5f64.powf(0.5)).abs() <= 1e-14 * v.abs(), "{v}");
}

/// A literal base as written; a base that is not a literal guarded in the
/// logarithm, which is 0 at b = 0 (where b^x is constant in x) and
/// b^x·log(b) elsewhere.
#[test]
fn the_exponent_term() {
    let x = Site::of(&Expr::Variable("x".into()));
    let d = |b: Value| dscalar(&pow(b, "x".into()), &x).unwrap();
    let s = |e: Expr| serde_json::to_string(&e).unwrap();
    assert!(!s(d(2.into())).contains("ifelse"));
    assert!(s(d("b".into())).contains("ifelse"));
    for xv in [0.0, 1.5] {
        assert_eq!(value(&d("b".into()), &[("b", 0.0), ("x", xv)]), 0.0);
    }
    let v = value(&d("b".into()), &[("b", 0.5), ("x", 1.5)]);
    let want = 0.5f64.powf(1.5) * 0.5f64.ln();
    assert!((v - want).abs() <= 1e-14 * want.abs(), "{v} vs {want}");
}

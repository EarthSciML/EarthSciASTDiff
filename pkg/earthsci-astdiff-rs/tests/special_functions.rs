//! The special functions of esm 2.6.0 (spec §3.1). `erf` and `erfc` have
//! rules: `±(2/√π)·exp(−a²)·d[a]`, the constant a literal. `gamma` and
//! `loggamma` have none an esm document can write — their derivatives need
//! the digamma function — so the full mode refuses them, naming digamma, and
//! the structure-only mode (§2.1) reports their pattern. The shared fixtures
//! (`tests/valid/special_functions.esm`, `gamma_ops.esm`) declare esm 2.6.0,
//! which earthsci-ast loads from 0.17 on (its `SCHEMA_VERSION` 2.6.0): on an
//! older release their tests return early. The Julia and Python bindings
//! check the same goldens.

use std::collections::HashMap;
use std::fs;

use earthsci_ast::Expr;
use earthsci_astdiff::{
    dscalar, evaluation_document, jacobian_bands_view, jacobian_block, jacobian_structure,
    jvp_document, serialize_band, serialize_structure_band, simp, stable_json, sysview,
    vjp_document, ProductOptions, Site, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, doc_vjp};
use common::{cells_env, load, root};

/// Whether the installed earthsci-ast loads esm 2.6.0 documents.
fn loads_esm26() -> bool {
    let v: Vec<u32> = earthsci_ast::SCHEMA_VERSION
        .split('.')
        .map(|p| p.parse().unwrap_or(0))
        .collect();
    let ok = (v[0], v[1]) >= (2, 6);
    if !ok {
        eprintln!(
            "skipped: esm 2.6.0 needs earthsci-ast 0.17 (this one reads esm {})",
            earthsci_ast::SCHEMA_VERSION
        );
    }
    ok
}

fn golden(name: &str) -> String {
    fs::read_to_string(root().join("tests/goldens").join(name)).unwrap()
}

fn ex(v: Value) -> Expr {
    serde_json::from_value(v).unwrap()
}

fn s(e: &Expr) -> String {
    serde_json::to_string(e).unwrap()
}

#[test]
fn the_rules() {
    let x = Site::of(&Expr::Variable("x".into()));
    let c = 2.0 / std::f64::consts::PI.sqrt();
    let sq = json!({"op": "*", "args": [3, "x"]});
    // erf: c·exp(−a²)·d[a]; erfc: its negation
    let want = json!({"op": "*", "args": [
        c, {"op": "exp", "args": [{"op": "-", "args": [{"op": "^", "args": [sq, 2]}]}]}, 3
    ]});
    let d = |op: &str, a: Value| dscalar(&ex(json!({"op": op, "args": [a]})), &x);
    assert_eq!(s(&d("erf", sq.clone()).unwrap()), s(&ex(want.clone())));
    assert_eq!(
        s(&d("erfc", sq.clone()).unwrap()),
        s(&ex(json!({"op": "-", "args": [want]})))
    );
    assert_eq!(s(&d("erf", json!("k")).unwrap()), "0");
    // gamma, loggamma: refused, naming digamma, unless the site does not occur
    for op in ["gamma", "loggamma"] {
        let err = d(op, sq.clone()).unwrap_err().to_string();
        assert!(
            err.contains(&format!("`{op}`"))
                && err.contains("digamma")
                && err.contains("underivable_operator"),
            "{err}"
        );
        assert_eq!(s(&d(op, json!("k")).unwrap()), "0");
        let nested =
            json!({"op": "*", "args": ["k", {"op": "exp", "args": [{"op": op, "args": ["x"]}]}]});
        assert!(dscalar(&ex(nested), &x)
            .unwrap_err()
            .to_string()
            .contains("digamma"));
    }
}

/// Each binding's evaluator computes the special functions with its own
/// library, none correctly rounded, so a folded literal could differ by an
/// ulp: the coefficient simplifier keeps the node (its arguments
/// simplified), as the Julia reference does.
#[test]
fn never_constant_folded() {
    let sp = |v: Value| s(&simp(&ex(v)));
    let e = |v: Value| s(&ex(v));
    for op in ["gamma", "loggamma", "erf", "erfc"] {
        let lit = json!({"op": op, "args": [2.5]});
        assert_eq!(sp(lit.clone()), e(lit.clone()));
        assert_eq!(
            sp(json!({"op": "*", "args": [
                {"op": op, "args": [{"op": "+", "args": [1, 1.5]}]}, "x"
            ]})),
            e(json!({"op": "*", "args": [lit.clone(), "x"]}))
        );
        assert_eq!(
            sp(json!({"op": "*", "args": [lit.clone(), 1, "x"]})),
            e(json!({"op": "*", "args": [lit.clone(), "x"]}))
        );
        assert_eq!(sp(json!({"op": "*", "args": [lit, 0]})), "0");
    }
    let nested = json!({"op": "erf", "args": [{"op": "gamma", "args": [2.5]}]});
    assert_eq!(
        sp(json!({"op": "+", "args": [nested.clone(), 0]})),
        e(nested)
    );
    // every other op still folds
    assert_eq!(sp(json!({"op": "exp", "args": [0]})), "1");
}

/// The structure-only mode (spec §2.1) through a one-equation document: an
/// entry for the site under erf, erfc, gamma and loggamma alike, never
/// refused.
#[test]
fn structure_only_reports_gamma() {
    if !loads_esm26() {
        return;
    }
    let one = |rhs: Value| {
        let doc = json!({
            "esm": "2.6.0",
            "metadata": {"name": "one"},
            "models": {"M": {
                "variables": {
                    "x": {"type": "unknown", "default": 1.5},
                    "k": {"type": "parameter", "default": 2.0}
                },
                "equations": [{"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": rhs}]
            }}
        });
        let file = earthsci_ast::load_string(&doc.to_string()).unwrap();
        jacobian_structure(&file, None, Wrt::States).unwrap().len()
    };
    for op in ["gamma", "loggamma", "erf", "erfc"] {
        assert_eq!(
            one(json!({"op": op, "args": [{"op": "*", "args": [3, "x"]}]})),
            1,
            "{op}"
        );
        assert_eq!(
            one(
                json!({"op": "+", "args": ["k", {"op": op, "args": [{"op": "exp", "args": ["x"]}]}]})
            ),
            1,
            "{op}"
        );
    }
}

#[test]
fn special_functions_goldens() {
    if !loads_esm26() {
        return;
    }
    let name = "special_functions";
    let file = load(name);
    let sv = sysview(&file, None).unwrap();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let bands: Vec<Value> = entries.iter().map(serialize_band).collect();
    assert_eq!(
        stable_json(&Value::Array(bands)),
        golden(&format!("{name}.bands.json"))
    );
    let block = jacobian_block(&file, None, Wrt::States, true, 12).unwrap();
    assert_eq!(stable_json(&block), golden(&format!("{name}.block.json")));
    // a derived document holding `erf` or `gamma` declares esm 2.6.0
    let (ev, _) = evaluation_document(&sv, &entries, true, 12).unwrap();
    assert_eq!(ev["esm"], "2.6.0");
    assert_eq!(stable_json(&ev), golden(&format!("{name}.evaldoc.json")));
    let opts = ProductOptions::default();
    let (jv, _) = jvp_document(&sv, &entries, Wrt::States, &opts).unwrap();
    assert_eq!(jv["esm"], "2.6.0");
    assert_eq!(
        stable_json(&jv),
        golden(&format!("{name}.jvp.evaldoc.json"))
    );
    let (vj, _) = vjp_document(&sv, &entries, Wrt::States, &opts).unwrap();
    assert_eq!(
        stable_json(&vj),
        golden(&format!("{name}.vjp.evaldoc.json"))
    );
    let so = jacobian_structure(&file, None, Wrt::States).unwrap();
    assert_eq!(
        stable_json(&Value::Array(
            so.iter().map(serialize_structure_band).collect()
        )),
        golden(&format!("{name}.structure.bands.json"))
    );
}

#[test]
fn special_functions_points() {
    if !loads_esm26() {
        return;
    }
    let file = load("special_functions");
    let g: Value = serde_json::from_str(&golden("special_functions.points.json")).unwrap();
    let params: HashMap<String, Value> = g["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let lambda: HashMap<String, f64> = g["lambda"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
        .collect();
    let close = |got: f64, want: f64, what: &str| {
        if want == 0.0 {
            assert_eq!(got, 0.0, "{what}");
        } else {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "{what}: {got} vs {want}"
            );
        }
    };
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
            let gv = *got.get(&(r.clone(), c.clone())).expect("a stored entry");
            close(gv, v, &format!("J[{r}, {c}]"));
        }
        let vjp = doc_vjp(&file, None, Wrt::States, None, &env, &lambda).unwrap();
        for e in pt["vjp"].as_array().unwrap() {
            let (c, v) = (e[0].as_str().unwrap(), e[1].as_f64().unwrap());
            close(vjp[c], v, &format!("(Jᵀλ)[{c}]"));
        }
    }
}

/// The full mode refuses gamma and loggamma of a state, naming digamma; the
/// structure-only mode gives their pattern.
#[test]
fn gamma_ops() {
    if !loads_esm26() {
        return;
    }
    let file = load("gamma_ops");
    let sv = sysview(&file, None).unwrap();
    let err = jacobian_bands_view(&sv, Wrt::States, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("digamma"), "{err}");
    let err = jacobian_block(&file, None, Wrt::States, true, 12)
        .unwrap_err()
        .to_string();
    assert!(err.contains("digamma"), "{err}");
    let so = jacobian_structure(&file, None, Wrt::States).unwrap();
    assert_eq!(
        stable_json(&Value::Array(
            so.iter().map(serialize_structure_band).collect()
        )),
        golden("gamma_ops.structure.bands.json")
    );
}

//! A `makearray` that a scalar definition's body reads at a cell (spec §3.6):
//! its bands are composed with the body's, so the definition is not expanded.
//! Byte-identical to the Julia reference's goldens; the values, evaluated by
//! EarthSciAST from this binding's `JvpEval` document, are checked against
//! the closed form.

use std::collections::HashMap;
use std::fs;

use earthsci_astdiff::system::sysview;
use earthsci_astdiff::{
    hvp_document_view, jacobian_bands_view, jacobian_structure_view, jvp_document_view,
    serialize_band, serialize_structure_band, stable_json, vjp_document_view, HvpForm,
    ProductOptions, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, Env};
use common::{load, root};

const NAME: &str = "makearray_read_in_definition";

fn golden(tag: &str) -> String {
    fs::read_to_string(root().join(format!("tests/goldens/{NAME}.{tag}.json"))).unwrap()
}

#[test]
fn goldens() {
    let file = load(NAME);
    let sv = sysview(&file, Some("M")).unwrap();
    let full: Vec<Value> = jacobian_bands_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_band)
        .collect();
    assert_eq!(stable_json(&json!(full)), golden("bands"));
    let structure: Vec<Value> = jacobian_structure_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_structure_band)
        .collect();
    assert_eq!(stable_json(&json!(structure)), golden("structure.bands"));
    let opts = ProductOptions::default();
    let (jvp, _) = jvp_document_view(&sv, Wrt::States, &opts).unwrap();
    assert_eq!(stable_json(&jvp), golden("jvp.evaldoc"));
    let (vjp, _) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    assert_eq!(stable_json(&vjp), golden("vjp.evaldoc"));
    let axes = (Wrt::States, Wrt::States);
    let (hvp, _) = hvp_document_view(&sv, axes, 1, HvpForm::Contract, &opts).unwrap();
    assert_eq!(stable_json(&hvp), golden("hvp.evaldoc"));

    // the boundary flux is a column of the first row only
    let g: Vec<&Value> = full
        .iter()
        .filter(|b| b["row"] == "q" && b["col"] == "g")
        .map(|b| &b["rows"])
        .collect();
    assert_eq!(g, [&json!([[1, 1]])]);
}

#[test]
fn values() {
    let q = [1.0, 2.5, -3.0, 0.75];
    let k = [0.0, 1.5, 2.0, 0.5, 0.0];
    let rho = [1.25, 1.0, 0.8, 0.5];
    let env = Env {
        states: HashMap::from([
            ("q".to_string(), json!(q)),
            ("r".to_string(), json!([0.0, 0.0, 0.0, 0.0])),
            ("g".to_string(), json!(0.7)),
        ]),
        params: HashMap::new(),
        t: 0.0,
    };
    let mut got = doc_jacobian(&load(NAME), Some("M"), Wrt::States, None, &env).unwrap();
    let mut want: HashMap<(String, String), f64> = HashMap::new();
    // D(q)[i] = (K[i+1] (q[i+1] - q[i]) - K[i] (q[i] - q[i-1])) / rho[i], with
    // the flux g through the first face and none through the last
    for i in 0..4 {
        let row = format!("q[{}]", i + 1);
        want.insert((row.clone(), row.clone()), -(k[i] + k[i + 1]) / rho[i]);
        if i > 0 {
            want.insert((row.clone(), format!("q[{i}]")), k[i] / rho[i]);
        }
        if i < 3 {
            want.insert((row, format!("q[{}]", i + 2)), k[i + 1] / rho[i]);
        }
    }
    want.insert(("q[1]".into(), "g".into()), -1.0 / rho[0]);
    // D(r)[i] = q[1]^2, and q[3] q[1] from the third cell on
    for i in 1..=4 {
        let row = format!("r[{i}]");
        if i < 3 {
            want.insert((row, "q[1]".into()), 2.0 * q[0]);
        } else {
            want.insert((row.clone(), "q[1]".into()), q[2]);
            want.insert((row, "q[3]".into()), q[0]);
        }
    }
    want.insert(("g".into(), "g".into()), -1.0);
    for (cell, w) in want {
        let v = got.remove(&cell).unwrap_or(0.0);
        assert!(
            (v - w).abs() <= 1e-12 * (1.0 + w.abs()),
            "{cell:?}: {v} != {w}"
        );
    }
    assert!(got.values().all(|v| *v == 0.0), "{got:?}");
}

#[test]
fn a_makearray_that_reads_an_index_bound_around_it_is_refused() {
    let path = root().join(format!("tests/valid/{NAME}.esm"));
    let mut d: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let read = json!({"op": "index", "args": [
        {"op": "makearray", "args": [], "regions": [[[1, 4]]],
         "values": [{"op": "index", "args": ["u", "j"]}]}, "j"]});
    d["models"]["M"]["operators"]["patch_at"]["body"] = json!({
        "op": "faq", "args": [], "output_idx": [], "ranges": {"j": [1, 4]},
        "expr": {"op": "*", "args": [read, "at"]}});
    let file = earthsci_ast::load_string(&d.to_string()).unwrap();
    let sv = sysview(&file, Some("M")).unwrap();
    let e = jacobian_bands_view(&sv, Wrt::States, None).unwrap_err().0;
    assert!(
        e.contains("`index` of a non-variable array expression"),
        "{e}"
    );
}

#[test]
fn squared_read_with_a_scalar_in_a_region_faq() {
    let path = root().join(format!("tests/valid/{NAME}.esm"));
    let mut d: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let model = &mut d["models"]["M"];
    model["equations"][1]["rhs"]["expr"]["bindings"]["g"] = json!("g");
    let patch = &mut model["operators"]["patch_at"];
    patch["params"] = json!(["u", "at", "g"]);
    let mut cell = patch["body"].take();
    cell["args"][0]["values"] = json!([
        {"op":"faq", "args":[], "output_idx":["k"], "ranges":{"k":[1,4]},
         "expr":{"op":"+", "args":[{"op":"index", "args":["u","k"]}, "g"]}},
        0
    ]);
    patch["body"] = json!({"op":"^", "args":[cell, 2]});
    let file = earthsci_ast::load_string(&d.to_string()).unwrap();
    let sv = sysview(&file, Some("M")).unwrap();
    let rows: Vec<_> = jacobian_structure_view(&sv, Wrt::States, None)
        .unwrap()
        .into_iter()
        .filter(|b| b.u == "r" && b.v == "g")
        .map(|b| b.band.rows)
        .collect();
    assert_eq!(rows, [vec![(1, 2)]]);
    let env = Env {
        states: HashMap::from([
            ("q".into(), json!([1.0, 2.5, -3.0, 0.75])),
            ("r".into(), json!([0.0, 0.0, 0.0, 0.0])),
            ("g".into(), json!(0.5)),
        ]),
        params: HashMap::new(),
        t: 0.0,
    };
    let j = doc_jacobian(&file, Some("M"), Wrt::States, None, &env).unwrap();
    assert_eq!(j[&("r[1]".into(), "g".into())], 3.0);
    assert_eq!(j[&("r[2]".into(), "g".into())], 6.0);
}

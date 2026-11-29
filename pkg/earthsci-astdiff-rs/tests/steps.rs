//! Named steps (spec §4.6): bands composed through the observed graph.
//! Structure-only passes compose; a chain with many paths stays linear, and
//! the time companions align elementwise operands by index set.

use std::collections::HashMap;
use std::fs;

use earthsci_astdiff::{
    jacobian_block, jacobian_structure, serialize_structure_band, stable_json, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, Env};
use common::{load, root};

#[test]
fn diamond_chain_structure() {
    let so = jacobian_structure(&load("diamond_chain"), None, Wrt::States).unwrap();
    let text = stable_json(&Value::Array(
        so.iter().map(serialize_structure_band).collect(),
    ));
    let want = fs::read_to_string(root().join("tests/goldens/diamond_chain.structure.bands.json"))
        .unwrap();
    assert_eq!(text, want);
}

#[test]
fn time_companions_align_by_index_set() {
    // w = c·q + k·t + r over [x, y]: its companion `_dt_w` reads k at the x
    // index, aligned by name (elementwise_aligned's operands)
    let text = fs::read_to_string(root().join("tests/valid/elementwise_aligned.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    for e in d["models"]["Box"]["equations"].as_array_mut().unwrap() {
        if e["lhs"] == json!("w") {
            e["rhs"]["args"][1] = json!({"op": "*", "args": ["k", "t"]});
        }
    }
    let file = earthsci_ast::load_string(&d.to_string()).unwrap();
    let blk = jacobian_block(&file, Some("Box"), Wrt::Time, true, 12).unwrap();
    let comps = blk["intermediates"].as_array().unwrap();
    assert_eq!(comps.len(), 1);
    assert_eq!(comps[0]["name"], json!("_dt_w"));
    assert!(stable_json(&comps[0]["rhs"]).contains("\"k\""));
}

/// A source observed spelled like a named intermediate (`_du_x_1`, as a
/// derived document's intermediate is once that document is differentiated
/// again) is an ordinary observed: this pass names its own intermediates
/// clear of it.
#[test]
fn source_observed_spelled_like_an_intermediate() {
    let ix = |a: &str| json!({"op": "index", "args": [a, "i"]});
    let faq = |e: Value| json!({"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "x"}}, "expr": e});
    let d = json!({
        "esm": "1.1.0", "metadata": {"name": "inter_named"},
        "index_sets": {"x": {"kind": "interval", "size": 3}},
        "models": {"M": {
            "variables": {
                "u": {"type": "unknown", "shape": ["x"], "default": [0.3, 0.5, 0.7]},
                "_du_x_1": {"type": "unknown", "shape": ["x"]},
                "k": {"type": "parameter", "default": 0.4}},
            "equations": [
                {"lhs": "_du_x_1", "rhs": faq(json!({"op": "*", "args": [2, ix("u"), ix("u")]}))},
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": faq(json!({"op": "*", "args": [-1, "k", ix("_du_x_1"), ix("u")]}))}]}}
    });
    let file = earthsci_ast::load_string(&d.to_string()).unwrap();
    let blk = jacobian_block(&file, Some("M"), Wrt::States, true, 12).unwrap();
    let inters = blk["intermediates"].as_array().unwrap();
    assert!(inters.iter().all(|x| x["name"] != json!("_du_x_1")));
    let u = [0.3, 0.5, 0.7];
    let env = Env {
        states: HashMap::from([("u".to_string(), json!(u))]),
        params: HashMap::new(),
        t: 0.0,
    };
    let jac = doc_jacobian(&file, Some("M"), Wrt::States, None, &env).unwrap();
    // d/du_i of -k (2 u_i²) u_i = -6 k u_i²
    for (i, v) in u.iter().enumerate() {
        let c = format!("u[{}]", i + 1);
        let got = jac[&(c.clone(), c)];
        let want = -6.0 * 0.4 * v * v;
        assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} vs {want}");
    }
}

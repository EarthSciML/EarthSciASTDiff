//! The text of a document is a function of the model alone. A `HashMap` or a
//! `HashSet` iterates in another order each time one is made, also within one
//! process, so building every document several times shows an output that
//! depends on such an order.

use earthsci_ast::EsmFile;
use earthsci_astdiff::{
    evaluation_document, hvp_document_view, jacobian_bands_view, jacobian_blocks,
    jvp_document_view, stable_json, sysview, vjp_document_view, HvpForm, ProductOptions, Wrt,
};
use serde_json::json;

mod common;
use common::load;

const BUILDS: usize = 12;
const WRT: [Wrt; 3] = [Wrt::States, Wrt::Parameters, Wrt::Time];

/// Every document of `file` (a model without one has the text of the error).
fn documents(file: &EsmFile) -> Vec<(String, String)> {
    let o = ProductOptions::default();
    let sv = sysview(file, None).unwrap();
    let mut out = Vec::new();
    for w in WRT {
        let jvp = jvp_document_view(&sv, w, &o).map(|d| stable_json(&d.0));
        let vjp = vjp_document_view(&sv, w, &o).map(|d| stable_json(&d.0));
        let hvp = hvp_document_view(&sv, (Wrt::States, w), 1, HvpForm::Contract, &o)
            .map(|d| stable_json(&d.0));
        let evaluation = jacobian_bands_view(&sv, w, None)
            .and_then(|b| evaluation_document(&sv, &b, true, 12))
            .map(|d| stable_json(&d.0));
        for (kind, text) in [
            ("jvp", jvp),
            ("vjp", vjp),
            ("hvp", hvp),
            ("evaluation", evaluation),
        ] {
            let text = text.unwrap_or_else(|e| format!("{e:?}"));
            out.push((format!("{kind} {w:?}"), text));
        }
    }
    let blocks = jacobian_blocks(file, None, &WRT, None, true, 12)
        .map_or_else(|e| format!("{e:?}"), |d| stable_json(&d));
    out.push(("blocks".to_string(), blocks));
    out
}

fn check(name: &str, file: &EsmFile) {
    let first = documents(file);
    for _ in 1..BUILDS {
        for ((what, a), (_, b)) in first.iter().zip(documents(file)) {
            assert!(*a == b, "{name}: the {what} document varies");
        }
    }
}

/// Definitions with several parameters whose arguments read the same array:
/// their bands onto it are collected parameter by parameter.
#[test]
fn arguments_that_read_the_same_array() {
    let call = |name: &str, bindings: serde_json::Value| json!({"op": "apply_operator", "args": [], "name": name, "bindings": bindings});
    let entry = |i: i64| call("entry", json!({"a": "a", "i": i}));
    let file = earthsci_ast::load_string(
        &json!({
            "esm": "2.4.0",
            "metadata": {"name": "Deterministic"},
            "index_sets": {"x": {"kind": "interval", "size": 4}},
            "models": {"M": {
                "operators": {
                    "entry": {"params": ["a", "i"], "body": {"op": "index", "args": ["a", "i"]}},
                    "combine": {"params": ["l", "m", "r", "c"], "body": {"op": "+", "args": [
                        {"op": "/", "args": ["l", "r"]}, {"op": "*", "args": ["c", "m", "m"]}
                    ]}},
                    "ends": {"params": ["a", "c"], "body": {
                        "op": "makearray", "args": [], "regions": [[[1, 1]], [[2, 4]]],
                        "values": [
                            call("combine", json!({"l": entry(1), "m": entry(3), "r": entry(4), "c": "c"})),
                            call("combine", json!({"l": entry(4), "m": entry(2), "r": entry(1), "c": "c"}))
                        ]
                    }}
                },
                "variables": {
                    "q": {"type": "unknown", "shape": ["x"], "default": 1.0},
                    "p": {"type": "parameter", "shape": ["x"], "default": 1.0},
                    "k": {"type": "parameter", "default": 2.0}
                },
                "equations": [{
                    "lhs": {"op": "D", "args": ["q"], "wrt": "t"},
                    "rhs": {"op": "+", "args": [
                        call("ends", json!({"a": "q", "c": "k"})),
                        call("ends", json!({"a": "p", "c": "k"}))
                    ]}
                }]
            }}
        })
        .to_string(),
    )
    .unwrap();
    check("ends", &file);
}

#[test]
fn fixtures() {
    for name in [
        "guarded_partials",
        "join_regrid",
        "narrow_step",
        "scoped_stencils",
        "whole_array_read_refs",
    ] {
        check(name, &load(name));
    }
}

//! Bands through a relational join (spec §3.5): a regrid whose only gate is
//! a spatial overlap join. Byte-identical to the Julia reference's goldens.

use std::fs;

use earthsci_astdiff::{
    evaluation_document, jacobian_bands_view, jacobian_block, jvp_document_view, serialize_band,
    stable_json, sysview, vjp_document_view, ProductOptions, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::{load, root};

fn golden(name: &str) -> String {
    fs::read_to_string(root().join("tests/goldens").join(name)).unwrap()
}

#[test]
fn join_regrid_goldens() {
    let file = load("join_regrid");
    let sv = sysview(&file, Some("Regrid")).unwrap();
    let opts = ProductOptions::default();
    for (wrt, tag) in [(Wrt::States, ""), (Wrt::Parameters, ".parameters")] {
        let entries = jacobian_bands_view(&sv, wrt, None).unwrap();
        let bands: Vec<Value> = entries.iter().map(serialize_band).collect();
        assert_eq!(
            stable_json(&Value::Array(bands)),
            golden(&format!("join_regrid{tag}.bands.json"))
        );
        let block = jacobian_block(&file, Some("Regrid"), wrt, true, 12).unwrap();
        assert_eq!(
            stable_json(&block),
            golden(&format!("join_regrid{tag}.block.json"))
        );
        let (ev, _) = evaluation_document(&sv, &entries, false, 12).unwrap();
        assert_eq!(
            stable_json(&ev),
            golden(&format!("join_regrid{tag}.evaldoc.json"))
        );
        let (jv, _) = jvp_document_view(&sv, wrt, &opts).unwrap();
        assert_eq!(
            stable_json(&jv),
            golden(&format!("join_regrid{tag}.jvp.evaldoc.json"))
        );
        let (vj, _) = vjp_document_view(&sv, wrt, &opts).unwrap();
        assert_eq!(
            stable_json(&vj),
            golden(&format!("join_regrid{tag}.vjp.evaldoc.json"))
        );
        // the joined band carries the join and its ranges
        let col = if wrt == Wrt::States { "q" } else { "F" };
        let jb = entries.iter().find(|e| e.u == "c" && e.v == col).unwrap();
        let j = jb.band.join.as_ref().expect("joined band");
        assert_eq!(j.names(), ["i", "r"]);
    }
}

#[test]
fn joined_product_conditions_stay_inline() {
    let mut doc: Value =
        serde_json::from_str(include_str!("../../../tests/valid/join_regrid.esm")).unwrap();
    let m = &mut doc["models"]["Regrid"];
    m["variables"]["G"] = m["variables"]["F"].clone();
    let read = |name, index| json!({"op": "index", "args": [name, index]});
    let cond = json!({"op": ">", "args": [
        {"op": "+", "args": [read("X", "r"), 0.25]}, read("W", "c")
    ]});
    let body = json!({"op": "-", "args": [read("F", "r"), read("G", "r")]});
    m["equations"][0]["rhs"]["expr"] = json!({"op": "ifelse", "args": [cond, body, 0]});
    let file = earthsci_ast::load_string(&doc.to_string()).unwrap();
    let sv = sysview(&file, Some("Regrid")).unwrap();
    let mut opts = ProductOptions {
        cse: false,
        ..Default::default()
    };
    let (want, _) = vjp_document_view(&sv, Wrt::Parameters, &opts).unwrap();
    opts.cse = true;
    for cse_min_nodes in [9, 12] {
        opts.cse_min_nodes = cse_min_nodes;
        let (got, _) = vjp_document_view(&sv, Wrt::Parameters, &opts).unwrap();
        assert!(got == want, "joined VJP changed at {cse_min_nodes}");
    }
}

/// A derivative through two joined sums (spec §3.5): the coarse field's
/// bands carry both joins' clauses; byte-identical to the reference.
#[test]
fn join_two_levels_goldens() {
    let file = load("join_two_levels");
    let sv = sysview(&file, Some("Regrid")).unwrap();
    for (wrt, tag) in [(Wrt::States, ""), (Wrt::Parameters, ".parameters")] {
        let entries = jacobian_bands_view(&sv, wrt, None).unwrap();
        let bands: Vec<Value> = entries.iter().map(serialize_band).collect();
        assert_eq!(
            stable_json(&Value::Array(bands)),
            golden(&format!("join_two_levels{tag}.bands.json"))
        );
        assert!(entries.iter().filter(|e| e.u == "z").any(|e| e
            .band
            .join
            .as_ref()
            .is_some_and(|j| j.clauses.len() == 2)));
    }
}

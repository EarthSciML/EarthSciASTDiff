//! Operators whose bodies compute one number, given whole arrays (esm-spec
//! §9.6.11; esm-jacobian-spec.md §3.6). The fixture's goldens are checked with
//! every other fixture's; here are the two inputs that must agree, and what is
//! refused.

use std::collections::HashMap;
use std::fs;

use earthsci_astdiff::{
    jacobian_bands_view, serialize_band, stable_json, sysview, sysview_flat, SysView, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::{load, root};

fn bands(sv: &SysView) -> String {
    let entries = jacobian_bands_view(sv, Wrt::States, None).unwrap();
    stable_json(&Value::Array(entries.iter().map(serialize_band).collect()))
}

#[test]
fn a_model_view_reads_what_flatten_writes() {
    let file = load("elementwise_operators");
    let flat = earthsci_ast::flatten(&file).unwrap();
    assert_eq!(
        bands(&sysview_flat(&flat).unwrap()).replace("Box.", ""),
        bands(&sysview(&file, None).unwrap())
    );
}

/// The fixture with each `x_rate` written into its `D(x)`: EarthSciAST lifts
/// an application in a differential equation from 0.23.1 on.
#[test]
fn an_application_in_a_differential_equation() {
    let text = fs::read_to_string(root().join("tests/valid/elementwise_operators.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    let equations = d["models"]["Box"]["equations"].as_array_mut().unwrap();
    let rate = |v: &Value| {
        v.as_str()
            .filter(|s| s.ends_with("_rate"))
            .map(String::from)
    };
    let rates: HashMap<String, Value> = equations
        .iter()
        .filter_map(|eq| Some((rate(&eq["lhs"])?, eq["rhs"].clone())))
        .collect();
    equations.retain(|eq| rate(&eq["lhs"]).is_none());
    for eq in equations.iter_mut() {
        if let Some(r) = rate(&eq["rhs"]) {
            eq["rhs"] = rates[&r].clone();
        }
    }
    let variables = d["models"]["Box"]["variables"].as_object_mut().unwrap();
    variables.retain(|k, _| !rates.contains_key(k));
    let direct = earthsci_ast::load_string(&d.to_string()).unwrap();
    let flat = earthsci_ast::flatten(&direct).unwrap();
    let lifts = flat
        .equations
        .iter()
        .filter(|eq| matches!(&eq.rhs, earthsci_ast::Expr::Operator(n) if n.op == "faq"))
        .count()
        > 1; // `o` alone is not a differential equation
    if lifts {
        let want = bands(&sysview_flat(&flat).unwrap());
        assert_eq!(
            bands(&sysview(&direct, None).unwrap()),
            want.replace("Box.", "")
        );
    } else {
        let err = sysview(&direct, None).err().expect("refused");
        assert!(
            err.0.starts_with("array_shape_mismatch: equation of `u`"),
            "{}",
            err.0
        );
    }
}

#[test]
fn an_array_with_no_element_for_a_cell_is_refused() {
    let text = fs::read_to_string(root().join("tests/valid/elementwise_operators.esm")).unwrap();
    let inline = json!({"op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
        "expr": {"op": "index", "args": ["u", "i"]}});
    // over `y` too, a literal, and a `faq` over an inline interval
    for f in [
        json!("w"),
        json!({"op": "const", "args": [], "value": [1.0, 2.0, 3.0]}),
        inline,
    ] {
        let mut d: Value = serde_json::from_str(&text).unwrap();
        d["models"]["Box"]["equations"][1]["rhs"] = json!({"op": "apply_operator", "args": [],
            "name": "twice", "bindings": {"f": f, "by": "b"}});
        let file = earthsci_ast::load_string(&d.to_string()).unwrap();
        let flat = earthsci_ast::flatten(&file).unwrap();
        for view in [sysview(&file, None), sysview_flat(&flat)] {
            let err = view.err().expect("refused");
            assert!(
                err.0.starts_with("array_shape_mismatch: equation of")
                    && err.0.contains("operator `twice` reads its parameter `f`"),
                "{}",
                err.0
            );
        }
    }
}

#[test]
fn an_application_as_the_value_of_a_makearray_region() {
    let text = fs::read_to_string(root().join("tests/valid/elementwise_operators.esm")).unwrap();
    let view = |value: Value| {
        let mut d: Value = serde_json::from_str(&text).unwrap();
        d["models"]["Box"]["equations"][2]["rhs"] =
            json!({"op": "makearray", "args": [], "regions": [[[1, 3]]], "values": [value]});
        let file = earthsci_ast::load_string(&d.to_string()).unwrap();
        let entries = jacobian_bands_view(&sysview(&file, None)?, Wrt::States, None)?;
        Ok(entries
            .iter()
            .map(serialize_band)
            .filter(|b| b["row"] == "u")
            .collect::<Vec<_>>())
    };
    let bands: Result<_, earthsci_astdiff::BandError> =
        view(json!({"op": "apply_operator", "args": [], "name": "twice",
            "bindings": {"f": {"op": "^", "args": ["u", 2]}, "by": "b"}}));
    // 2 per unit of `f`, and `f` is `u^2` at the cell
    let band = &bands.unwrap()[0];
    assert_eq!(band["col"], "u");
    assert_eq!(band["col_idx"], json!(["_r1"]));
    assert_eq!(band["rows"], json!([[1, 3]]));
    assert_eq!(
        band["coef"],
        json!({"op": "*", "args": [2, {"op": "*", "args": [2,
            {"op": "index", "args": ["u", "_r1"]}]}]})
    );
    // the array and its element at the cell, to the cellwise variant
    let share =
        json!({"op": "apply_operator", "args": [], "name": "share", "bindings": {"f": "u"}});
    let coefs = serde_json::to_string(&view(share).unwrap()).unwrap();
    assert!(coefs.contains("share.cell_f.d_f_cell"), "{coefs}");
    assert!(coefs.contains(r#""f":"u""#), "{coefs}");
}

#[test]
fn a_region_has_its_values_extents() {
    let text = fs::read_to_string(root().join("tests/valid/elementwise_operators.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    let app = json!({"op":"apply_operator","args":[],"name":"twice","bindings":{"f":"u","by":"b"}});
    d["models"]["Box"]["equations"][2]["rhs"] = json!({"op": "makearray", "args": [], "regions": [[[1, 3]], [[1, 2]]], "values": [1.5, app]});
    let file = earthsci_ast::load_string(&d.to_string()).unwrap();
    let err = sysview(&file, None).err().expect("refused");
    assert!(
        err.0
            .contains("of extents 3, is the value of a `makearray` region of 2 cells"),
        "{}",
        err.0
    );
}

#[test]
fn a_model_view_reads_the_cells_flatten_leaves() {
    let file = load("operator_cells");
    let flat = earthsci_ast::flatten(&file).unwrap();
    assert_eq!(
        bands(&sysview_flat(&flat).unwrap()).replace("Box.", ""),
        bands(&sysview(&file, None).unwrap())
    );
}

#[test]
fn region_axes() {
    let text = fs::read_to_string(root().join("tests/valid/elementwise_operators.esm")).unwrap();
    let wbands = |app: Value, ny: usize, wrt: Wrt, region: bool| {
        let mut d: Value = serde_json::from_str(&text).unwrap();
        d["index_sets"]["y"]["size"] = json!(ny);
        let eqs = &mut d["models"]["Box"]["equations"];
        if region {
            eqs[6]["rhs"] =
                json!({"op":"makearray","args":[],"regions":[[[1,3],[1,ny]]],"values":[app]});
        } else {
            eqs[5]["rhs"] = app;
        }
        let file = earthsci_ast::load_string(&d.to_string()).unwrap();
        jacobian_bands_view(&sysview(&file, None).unwrap(), wrt, None)
            .unwrap()
            .iter()
            .map(serialize_band)
            .filter(|b| b["row"] == "w")
            .collect::<Vec<_>>()
    };
    for (f, rank) in [("w", 2), ("u", 1)] {
        let app =
            json!({"op":"apply_operator","args":[],"name":"twice","bindings":{"f":f,"by":"b"}});
        let bands = wbands(app, 1, Wrt::States, true);
        let b = &bands[0];
        assert_eq!(
            b["col_idx"],
            json!(&b["row_idx"].as_array().unwrap()[..rank])
        );
    }
    let app = json!({"op":"apply_operator","args":[],"name":"growth","bindings":{"f":"w","g":"p"}});
    // Compare the column axis independently of the lift's local index names.
    let layout = |region| {
        let bands = wbands(app.clone(), 2, Wrt::Parameters, region);
        assert_eq!(bands.len(), 1);
        let b = &bands[0];
        let row = b["row_idx"].as_array().unwrap();
        let axes: Vec<_> = b["col_idx"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| row.iter().position(|y| y == x))
            .collect();
        json!([b["rows"], b["col"], axes])
    };
    assert_eq!(layout(true), layout(false));
    assert_eq!(layout(true), json!([[[1, 3], [1, 2]], "p", [0]]));
}

#[test]
fn mixed_argument_keeps_the_whole_application_inside_total() {
    let text = fs::read_to_string(root().join("tests/valid/operator_cells.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    let model = &mut d["models"]["Box"];
    let twice = json!({"op":"apply_operator","args":[],"name":"twice","bindings":{"f":"f","by":0}});
    model["operators"]["mixed"] = json!({"params":["f"],"body":{"op":"+","args":["f",
        {"op":"apply_operator","args":[],"name":"total","bindings":{"f":twice}}]}});
    let growth = &model["equations"][8]["rhs"]["args"][1]["bindings"]["f"];
    let mixed = json!({"op":"apply_operator","args":[],"name":"mixed","bindings":{"f":growth}});
    let first = json!({"op":"index","args":[mixed,1]});
    let g1 = json!({"op":"index","args":[growth,1]});
    let (env, _) = common::jvals_env("operator_cells");
    let total = model["equations"][8]["rhs"]["args"][1].clone();
    let jac = |rhs: Value| {
        let mut doc = d.clone();
        doc["models"]["Box"]["equations"][8]["rhs"] = rhs;
        let file = earthsci_ast::load_string(&doc.to_string()).unwrap();
        common::docvals::doc_jacobian(&file, None, Wrt::States, None, &env).unwrap()
    };
    // The first cell reads g[1] + 2 sum(g).
    let want = jac(json!({"op":"+","args":[g1,{"op":"*","args":[2,total]}]}));
    let got = jac(first);
    for i in 1..=3 {
        let key = ("s".to_string(), format!("u[{i}]"));
        assert!(want[&key] != 0.0 && (got[&key] - want[&key]).abs() < 1e-10);
    }
}

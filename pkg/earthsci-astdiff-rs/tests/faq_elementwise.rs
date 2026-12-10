//! A `faq` operand of an elementwise op over two array-valued operands is
//! read per cell by substituting the cell into its output indices
//! (EarthSciASTDiff#114). The bands themselves are pinned by the
//! `faq_elementwise` goldens; this checks the issue's shape and the forms
//! that are refused rather than guessed.

use std::fs;

use earthsci_astdiff::{jacobian_bands, serialize_band, Wrt};
use serde_json::{json, Value};

mod common;
use common::root;

/// The fixture with `edit` applied to its `Q` equation's `faq` operand.
fn variant(edit: impl FnOnce(&mut Value)) -> Result<earthsci_ast::EsmFile, String> {
    let text = fs::read_to_string(root().join("tests/valid/faq_elementwise.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    edit(&mut d["models"]["M"]["equations"][0]["rhs"]["args"][0]);
    earthsci_ast::load_string(&d.to_string()).map_err(|e| format!("{e:?}"))
}

#[test]
fn faq_times_array_is_read_per_cell() {
    // the issue's repro: D(Q) = faq[i,k](m[i] a[i,k]) * Q, diagonal in Q
    let file = variant(|_| {}).unwrap();
    let bands: Vec<Value> = jacobian_bands(&file, Some("M"), Wrt::States)
        .unwrap()
        .iter()
        .map(serialize_band)
        .filter(|b| b["row"] == "Q")
        .collect();
    assert_eq!(bands.len(), 1, "{bands:?}");
    assert_eq!(bands[0]["col"], "Q");
    assert_eq!(bands[0]["col_idx"], json!(["_r1", "_r2"]));
    assert_eq!(
        bands[0]["coef"],
        json!({"op": "*", "args": [
            {"op": "index", "args": ["m", "_r1"]},
            {"op": "index", "args": ["a", "_r1", "_r2"]}
        ]})
    );
}

#[test]
fn faq_under_elementwise_op_refuses_what_it_cannot_read_at_a_cell() {
    let refused = |edit: &dyn Fn(&mut Value), why: &str| {
        let msg = match variant(edit) {
            Err(e) => e,
            Ok(f) => jacobian_bands(&f, Some("M"), Wrt::States).unwrap_err().0,
        };
        assert!(msg.contains(why), "{why}: {msg}");
    };
    // positions that are not the index values
    refused(
        &|f| f["ranges"]["i"] = json!([2, 3]),
        "ranges over positions that are not 1, 2",
    );
    // an anonymous operand of a rank other than the cell's
    refused(
        &|f| {
            f["output_idx"] = json!(["i"]);
            f["ranges"]["i"] = json!([1, 2]);
            f["ranges"]
                .as_object_mut()
                .unwrap()
                .insert("k".into(), json!([1, 1]));
            f["expr"] = json!({"op": "index", "args": ["m", "i"]});
        },
        "is not the rank 2 of the cell",
    );
    refused(
        &|f| {
            f["ranges"]["j"] = json!([1, 2, 3]);
            f["expr"] = json!({"op": "index", "args": ["Q", "i", "j"]});
        },
        "reduced index `j` has a strided range",
    );
}

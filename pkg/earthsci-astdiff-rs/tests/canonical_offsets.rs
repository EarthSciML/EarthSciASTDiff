//! The structure-only option "canonical offsets" (spec §2.1): column indices
//! composed through a chain of observed stencils are written one way, so
//! composites reading the same cells merge. The points are the default's.

use std::collections::BTreeSet;

use earthsci_ast::Expr;
use earthsci_astdiff::points::foreach_point;
use earthsci_astdiff::{
    jacobian_structure_view, jacobian_structure_view_with, serialize_structure_band, stable_json,
    sysview, Band, StructureEntry, StructureOptions, Wrt,
};
use serde_json::{json, Value};

/// `u' = b[i+1] + b[i-1]`, `b = a[i+1] + a[i-1]`, `a = u[i+1] + u[i-1]`:
/// three levels of a centred stencil, each column offset reached by several
/// chains, spelled differently by each (`(i + 1) - 1`, `(i - 1) + 1`, ...).
fn chain() -> earthsci_ast::EsmFile {
    let ix = |a: &str, o: &str| json!({"op": "index", "args": [a, {"op": o, "args": ["i", 1]}]});
    let faq = |lo: i64, hi: i64, a: &str| {
        json!({"op": "faq", "output_idx": ["i"], "args": [],
               "ranges": {"i": [lo, hi]},
               "expr": {"op": "+", "args": [ix(a, "+"), ix(a, "-")]}})
    };
    let d = json!({
        "esm": "1.1.0", "metadata": {"name": "composed_offsets"},
        "index_sets": {"x": {"kind": "interval", "size": 10}},
        "models": {"M": {
            "variables": {
                "u": {"type": "unknown", "shape": ["x"], "default": vec![0.1; 10]},
                "a": {"type": "unknown", "shape": ["x"]},
                "b": {"type": "unknown", "shape": ["x"]}},
            "equations": [
                {"lhs": "a", "rhs": faq(2, 9, "u")},
                {"lhs": "b", "rhs": faq(3, 8, "a")},
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": faq(4, 7, "b")}]}}
    });
    earthsci_ast::load_string(&d.to_string()).unwrap()
}

fn points(entries: &[StructureEntry]) -> BTreeSet<(String, Vec<i64>, Vec<i64>)> {
    let mut out = BTreeSet::new();
    for en in entries {
        let s = &en.band;
        let b = Band {
            rows: s.rows.clone(),
            ridx: s.ridx.clone(),
            cidx: s.cidx.clone(),
            coef: Expr::Integer(1),
            contracted: s.contracted.clone(),
            guard: s.guard.clone(),
            join: s.join.clone(),
        };
        foreach_point(&b, &mut |cell, _, _, ci| {
            out.insert((format!("{}/{}", en.u, en.v), cell.to_vec(), ci.to_vec()));
            Ok(())
        })
        .unwrap();
    }
    out
}

fn cidx_strings(entries: &[StructureEntry]) -> BTreeSet<String> {
    entries
        .iter()
        .map(|en| stable_json(&serialize_structure_band(en)["col_idx"]))
        .collect()
}

#[test]
fn canonical_offsets_merge_composites_and_keep_points() {
    let file = chain();
    let sv = sysview(&file, Some("M")).unwrap();
    let plain = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    let opts = StructureOptions {
        canonical_offsets: true,
    };
    let canon = jacobian_structure_view_with(&sv, Wrt::States, None, opts).unwrap();
    assert_eq!(points(&canon), points(&plain));
    // u reads itself at offsets -3, -1, +1, +3 through the chain
    let offsets: BTreeSet<i64> = points(&canon).iter().map(|(_, r, c)| c[0] - r[0]).collect();
    assert_eq!(offsets, BTreeSet::from([-3, -1, 1, 3]));
    assert!(
        canon.len() < plain.len(),
        "{} !< {}",
        canon.len(),
        plain.len()
    );
    // one column index per offset, each written `x`, `x + k` or `x - k`
    let written = cidx_strings(&canon);
    assert_eq!(written.len(), 4, "{written:?}");
    for w in &written {
        let v: Value = serde_json::from_str(w).unwrap();
        let e = &v[0];
        assert!(e["op"] == json!("+") || e["op"] == json!("-"), "{w}");
        assert!(
            e["args"][0].is_string() && e["args"][1].as_i64().unwrap() > 0,
            "{w}"
        );
    }
    // the default is unchanged: off unless asked for, and off again after
    let again = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    assert_eq!(cidx_strings(&again), cidx_strings(&plain));
    assert_eq!(again.len(), plain.len());
}

#[test]
fn canonical_offsets_use_common_merge_and_keep_point_values() {
    let file =
        earthsci_ast::load_string(include_str!("../../../tests/support/canonical_offsets.esm"))
            .unwrap();
    let opts = StructureOptions {
        canonical_offsets: true,
    };
    for model in ["mixed", "lossy", "fractional", "operators"] {
        let sv = sysview(&file, Some(model)).unwrap();
        let canon = jacobian_structure_view_with(&sv, Wrt::States, None, opts).unwrap();
        let plain = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
        let fresh_sv = sysview(&file, Some(model)).unwrap();
        let fresh = jacobian_structure_view(&fresh_sv, Wrt::States, None).unwrap();
        assert_eq!(cidx_strings(&plain), cidx_strings(&fresh), "{model}");
        assert_eq!(plain.len(), fresh.len(), "{model}");
        assert_eq!(points(&canon), points(&plain), "{model}");
        if matches!(model, "mixed" | "operators") {
            assert_eq!(canon.len(), 1, "{model}");
            assert_eq!(plain.len(), 1, "{model}");
            assert_ne!(cidx_strings(&canon), cidx_strings(&plain), "{model}");
        } else if model == "lossy" {
            assert!(points(&plain).contains(&("u/u".to_string(), vec![3], vec![4])));
            assert_eq!(cidx_strings(&canon), cidx_strings(&plain));
        } else {
            assert!(points(&plain).contains(&("u/u".to_string(), vec![1], vec![2])));
        }
    }
}

#[test]
fn canonical_offsets_keep_recurrence_points() {
    let file = earthsci_ast::load_string(include_str!("../../../tests/valid/recurrence_sweep.esm"))
        .unwrap();
    let sv = sysview(&file, Some("RecurrenceSweep")).unwrap();
    let opts = StructureOptions {
        canonical_offsets: true,
    };
    let canon = jacobian_structure_view_with(&sv, Wrt::States, None, opts).unwrap();
    let plain = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    assert_eq!(points(&canon), points(&plain));
}

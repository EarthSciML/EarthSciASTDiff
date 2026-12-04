//! A `faq` output index may be the singleton literal `1` (esm-spec §4.3.1):
//! a dimension of extent one that no index names. EarthSciDiscretizations'
//! tracer flux-boundary rule (varcoeff_face_laplacian_lev_tracer_frame),
//! which vertical mixing lowers to, writes each boundary layer of a
//! [lev, tracer] makearray as a faq with output_idx [1, s]; a column
//! chemistry model reading that mixing (EqWeFiC's CBMZColumn) was refused
//! with "singleton `1` output_idx entries not supported yet". The bands of
//! such a faq are those of its named dimensions pinned to row 1 on each
//! singleton dimension. Each case is checked against central differences of
//! earthsci-ast's own right-hand side; the fixture's bands and structure
//! also match the reference binding's goldens byte for byte
//! (singleton_output_idx_test.jl).

use std::collections::{BTreeMap, HashMap};
use std::fs;

use earthsci_ast::{esm_problem, rhs_program, EsmFile, ProblemOptions};
use earthsci_astdiff::{
    jacobian_bands_view, jacobian_structure_view, serialize_band, serialize_structure_band,
    stable_json, sysview_flat, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, Env};
use common::{load, root};

const NAME: &str = "singleton_output_idx";

/// The band Jacobian of `file` against central differences of
/// earthsci-ast's right-hand side, at a state that differs in every cell.
fn check_values(label: &str, file: &EsmFile) {
    let src =
        rhs_program(&esm_problem(file, (0.0, 1.0), ProblemOptions::default()).unwrap()).unwrap();
    let lay = src.layout();
    let (mut y, aux) = src.default_state();
    // (cell name, slot) of every state cell; column-major, first index fastest
    let mut cells: Vec<(String, usize)> = Vec::new();
    let mut states: HashMap<String, Value> = HashMap::new();
    for b in &lay.u {
        let short = b.name.rsplit('.').next().unwrap().to_string();
        let ext: Vec<i64> = b.storage.iter().map(|(lo, hi)| hi - lo + 1).collect();
        let n: i64 = ext.iter().product();
        let mut flat = vec![];
        for k in 0..n {
            let (mut r, mut idx) = (k, vec![]);
            for (d, e) in ext.iter().enumerate() {
                idx.push(b.storage[d].0 + r % e);
                r /= e;
            }
            let slot = b.slot(&idx).unwrap();
            y[slot] = 0.4 + 0.37 * cells.len() as f64;
            flat.push((idx.clone(), y[slot]));
            let txt: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
            cells.push((format!("{short}[{}]", txt.join(",")), slot));
        }
        // the state's value as nested JSON arrays, first index outermost
        let mut v = json!(null);
        fn put(v: &mut Value, idx: &[i64], lo: &[i64], ext: &[i64], x: f64) {
            if idx.is_empty() {
                *v = json!(x);
                return;
            }
            if !v.is_array() {
                *v = Value::Array(vec![Value::Null; ext[0] as usize]);
            }
            let k = (idx[0] - lo[0]) as usize;
            put(
                &mut v.as_array_mut().unwrap()[k],
                &idx[1..],
                &lo[1..],
                &ext[1..],
                x,
            );
        }
        let lo: Vec<i64> = b.storage.iter().map(|(lo, _)| *lo).collect();
        for (idx, x) in flat {
            put(&mut v, &idx, &lo, &ext, x);
        }
        states.insert(short, v);
    }
    let p: Vec<f64> = src
        .parameters()
        .iter()
        .map(|s| s.default.unwrap_or(0.0))
        .collect();
    let forcing = src.default_forcing();
    let mut ws = src.new_workspace();
    let mut f = |y: &[f64]| {
        let mut du = vec![0.0; y.len()];
        src.eval_into(y, &aux, &p, 0.0, &forcing, &mut du, &mut ws)
            .unwrap();
        for (c, s) in &cells {
            assert!(
                du[*s].is_finite(),
                "{label}: earthsci-ast gives D({c}) = {}",
                du[*s]
            );
        }
        du
    };
    let h = 1e-6;
    let mut fd: BTreeMap<(String, String), f64> = BTreeMap::new();
    for (cn, cs) in &cells {
        let (mut yp, mut ym) = (y.clone(), y.clone());
        yp[*cs] += h;
        ym[*cs] -= h;
        let (fp, fm) = (f(&yp), f(&ym));
        for (rn, rs) in &cells {
            let d = (fp[*rs] - fm[*rs]) / (2.0 * h);
            if d.abs() > 1e-9 {
                fd.insert((rn.clone(), cn.clone()), d);
            }
        }
    }
    let env = Env {
        states,
        params: HashMap::new(),
        t: 0.0,
    };
    let jac = doc_jacobian(file, None, Wrt::States, None, &env)
        .unwrap_or_else(|e| panic!("{label}: {}", e.0));
    let tol = |x: f64| 1e-6 * (1.0 + x.abs());
    for (k, want) in &fd {
        let got = jac.get(k).copied().unwrap_or(0.0);
        assert!(
            (got - want).abs() <= tol(*want),
            "{label} {k:?}: {got} vs {want}"
        );
    }
    for (k, got) in &jac {
        let want = fd.get(k).copied().unwrap_or(0.0);
        assert!(
            (got - want).abs() <= tol(want),
            "{label} {k:?}: {got} vs {want}"
        );
    }
}

/// The fixture: an operator definition whose makearray boundary regions are
/// faqs over `[1, s]`, applied to a [lev, spc] observed packed from two
/// [lev] states, each state's tendency reading its own column.
#[test]
fn tracer_flux_boundary_frame_through_a_reference() {
    let file = load(NAME);
    let flat = earthsci_ast::flatten(&file).unwrap();
    let sv = sysview_flat(&flat).unwrap();
    let golden = |f: &str| fs::read_to_string(root().join("tests/goldens").join(f)).unwrap();
    let so = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    assert_eq!(
        stable_json(&Value::Array(
            so.iter().map(serialize_structure_band).collect()
        )),
        golden(&format!("{NAME}.structure.bands.json"))
    );
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    assert_eq!(
        stable_json(&Value::Array(entries.iter().map(serialize_band).collect())),
        golden(&format!("{NAME}.bands.json"))
    );
    check_values(NAME, &file);
}

fn u2(i: Value, j: Value) -> Value {
    json!({"op": "index", "args": ["u", i, j]})
}

/// `2·u[row, j]` as a faq over `(1, j)`.
fn single(row: i64) -> Value {
    json!({"op": "faq", "args": [], "output_idx": [1, "j"], "ranges": {"j": [1, 2]},
           "expr": {"op": "*", "args": [2.0, u2(json!(row), json!("j"))]}})
}

fn one_state(nx: i64, rhs: Value) -> EsmFile {
    let d = json!({"esm": "1.1.0", "metadata": {"name": "S"},
        "index_sets": {"x": {"kind": "interval", "size": nx},
                       "y": {"kind": "interval", "size": 2}},
        "models": {"S": {
            "variables": {"u": {"type": "unknown", "shape": ["x", "y"], "default": 0.5}},
            "equations": [{"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": rhs}]}}});
    earthsci_ast::load_document(&d).expect("doc loads")
}

#[test]
fn singleton_faq_as_a_makearray_value() {
    // D(u) = makearray(0 over [1,3]×[1,2]; 2·u[3, j] over row 2)
    let rhs = json!({"op": "makearray", "args": [],
        "regions": [[[1, 3], [1, 2]], [[2, 2], [1, 2]]],
        "values": [0.0, single(3)]});
    check_values("makearray value", &one_state(3, rhs));
}

#[test]
fn singleton_faq_as_a_right_hand_side() {
    // D(u) = faq(1, j: 2·u[1, j]) for a one-row u: ∂ = 2 on the diagonal.
    // Checked against the Jacobian by hand: earthsci-ast 0.17's right-hand
    // side of this document is zero (the reference's and the Python
    // binding's evaluators give 2·u).
    let env = Env {
        states: HashMap::from([("u".to_string(), json!([[0.3, 0.7]]))]),
        params: HashMap::new(),
        t: 0.0,
    };
    let jac = doc_jacobian(&one_state(1, single(1)), None, Wrt::States, None, &env)
        .unwrap_or_else(|e| panic!("{}", e.0));
    let want = BTreeMap::from([
        (("u[1,1]".to_string(), "u[1,1]".to_string()), 2.0),
        (("u[1,2]".to_string(), "u[1,2]".to_string()), 2.0),
    ]);
    assert_eq!(jac, want);
}

#[test]
fn singleton_region_overwrites_a_varying_background_and_keeps_its_scale() {
    let mut value = single(3);
    value["expr"] = u2(json!(3), json!("j"));
    let rhs = json!({"op": "makearray", "args": [],
        "regions": [[[1, 3], [1, 2]], [[2, 2], [1, 2]]],
        "values": ["u", {"op": "*", "args": [2, value]}]});
    let file = one_state(3, rhs);
    let sv = earthsci_astdiff::sysview(&file, Some("S")).unwrap();
    let full = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let structure = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    for (entries, co) in [
        (full.iter().map(serialize_band).collect::<Vec<_>>(), true),
        (
            structure.iter().map(serialize_structure_band).collect(),
            false,
        ),
    ] {
        assert_eq!(entries.len(), 3);
        for (row, col, coef) in [(1, 1, 1), (2, 3, 2), (3, 3, 1)] {
            let b = entries.iter().find(|b| b["row_idx"][0] == row).unwrap();
            assert_eq!(b["rows"], json!([[row, row], [1, 2]]));
            assert_eq!(b["col_idx"], json!([col, b["row_idx"][1]]));
            if co {
                assert_eq!(b["coef"], coef);
            }
        }
    }
}

#[test]
fn joined_observed_with_a_singleton_output_axis() {
    let file = load("join_regrid");
    let path = root().join("tests/valid/join_regrid.esm");
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    doc["index_sets"]["one"] = json!({"kind": "interval", "size": 1});
    let model = &mut doc["models"]["Regrid"];
    model["variables"]["B"]["shape"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!("one"));
    model["equations"][0]["rhs"]["output_idx"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!(1));
    model["equations"][1]["rhs"]["expr"]["args"][0]["args"]
        .as_array_mut()
        .unwrap()
        .insert(1, json!(1));
    let singleton = earthsci_ast::load_document(&doc).unwrap();
    let bands = |f: &EsmFile| {
        let sv = earthsci_astdiff::sysview(f, Some("Regrid")).unwrap();
        let full = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
        let structure = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
        (
            full.iter().map(serialize_band).collect::<Vec<_>>(),
            structure
                .iter()
                .map(serialize_structure_band)
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(bands(&singleton), bands(&file));
}

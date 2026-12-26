//! A whole-array expression read at a cell, `index(A, i…)` with the site in
//! `A` (spec §3.2): `A` is read at the cell before it is differentiated.
//! Byte-identical to the Julia reference's goldens; the values, evaluated by
//! EarthSciAST from this binding's `JvpEval` document, are checked against
//! the closed form.

use std::collections::HashMap;
use std::fs;

use earthsci_astdiff::system::sysview;
use earthsci_astdiff::{
    jacobian_bands_view, jacobian_structure_view, serialize_band, serialize_structure_band,
    stable_json, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, Env};
use common::{load, root};

const H: f64 = 0.7;
const B: [f64; 3] = [1.0, 2.5, -3.0];
const C: [[f64; 2]; 3] = [[0.5, 1.5], [2.0, -1.0], [0.25, 3.0]];
const R: [[f64; 3]; 2] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];

fn golden(file: &str) -> String {
    fs::read_to_string(root().join("tests/goldens").join(file)).unwrap()
}

/// The full and structure-only bands of fixture `name` match the goldens;
/// the full bands.
fn check_goldens(name: &str) -> Vec<Value> {
    let file = load(name);
    let sv = sysview(&file, Some("M")).unwrap();
    let full: Vec<Value> = jacobian_bands_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_band)
        .collect();
    let so: Vec<Value> = jacobian_structure_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_structure_band)
        .collect();
    assert_eq!(
        stable_json(&Value::Array(full.clone())),
        golden(&format!("{name}.bands.json"))
    );
    assert_eq!(
        stable_json(&Value::Array(so)),
        golden(&format!("{name}.structure.bands.json"))
    );
    full
}

/// The Jacobian of fixture `name` at `H`, `B`, `C` equals `want` (row cell,
/// column cell, value), zero elsewhere.
fn check_values(name: &str, states: &[&str], want: &[(String, String, f64)]) {
    let mut env = Env {
        states: HashMap::from([("h".to_string(), json!(H)), ("B".to_string(), json!(B))]),
        params: HashMap::new(),
        t: 0.0,
    };
    for s in states {
        let v = match *s {
            "C" => json!(C),
            "z" => json!([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
            _ => json!([0.0, 0.0, 0.0]),
        };
        env.states.insert(s.to_string(), v);
    }
    let mut got = doc_jacobian(&load(name), Some("M"), Wrt::States, None, &env).unwrap();
    let mut w: HashMap<(String, String), f64> = HashMap::new();
    for (r, c, v) in want {
        *w.entry((r.clone(), c.clone())).or_default() += v;
    }
    for (k, v) in w {
        let g = got.remove(&k).unwrap_or(0.0);
        assert!(
            (g - v).abs() <= 1e-12 * (1.0 + v.abs()),
            "{k:?}: {g} != {v}"
        );
    }
    assert!(got.values().all(|v| *v == 0.0), "{got:?}");
}

#[test]
fn a_whole_array_definition_read_at_a_cell() {
    let bands = check_goldens("whole_array_read");
    // EarthSciASTDiff#141: `q = double(x = h)`, `D(x) = q[i]`
    let x: Vec<&Value> = bands.iter().filter(|b| b["row"] == "x").collect();
    assert_eq!(x.len(), 1);
    assert_eq!((&x[0]["col"], &x[0]["coef"]), (&json!("h"), &json!(2)));
    let mut want = Vec::new();
    for i in 0..3 {
        let n = i + 1;
        want.push((format!("x[{n}]"), "h".into(), 2.0));
        // y[i] = (B·h + h + B²)[i]
        want.push((format!("y[{n}]"), "h".into(), B[i] + 1.0));
        want.push((format!("y[{n}]"), format!("B[{n}]"), H + 2.0 * B[i]));
        for k in 0..2 {
            // z[i, k] = ((C + B)·R·h)[i, k], B over [step] and R over [lev, step]
            let (z, m) = (format!("z[{n},{}]", k + 1), k + 1);
            want.push((z.clone(), "h".into(), (C[i][k] + B[i]) * R[k][i]));
            want.push((z.clone(), format!("B[{n}]"), R[k][i] * H));
            want.push((z, format!("C[{n},{m}]"), R[k][i] * H));
        }
    }
    check_values("whole_array_read", &["C", "x", "y", "z"], &want);
}

#[test]
fn a_reference_applied_elementwise_read_at_a_cell() {
    check_goldens("whole_array_read_refs");
    let mut want = Vec::new();
    for i in 0..3 {
        let n = i + 1;
        // x[i] = gain(h, B)·B[i] = h²·B[2]·B[i]
        want.push((format!("x[{n}]"), "h".into(), 2.0 * H * B[1] * B[i]));
        want.push((format!("x[{n}]"), "B[2]".into(), H * H * B[i]));
        want.push((format!("x[{n}]"), format!("B[{n}]"), H * H * B[1]));
        // y[i] = h + gain(B·h, W)[i] = h + (B[i]·h)²·W[2], W[2] = 1.5
        let y = format!("y[{n}]");
        want.push((y.clone(), "h".into(), 1.0 + 2.0 * B[i] * B[i] * H * 1.5));
        want.push((y, format!("B[{n}]"), 2.0 * B[i] * H * H * 1.5));
    }
    check_values("whole_array_read_refs", &["x", "y"], &want);
}

/// `D(y)[i] = read` in `whole_array_read`: refused in both modes.
fn refused(read: Value) {
    let text = fs::read_to_string(root().join("tests/valid/whole_array_read.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    d["models"]["M"]["equations"][5]["rhs"]["expr"] = read;
    let file = earthsci_ast::load_string(&d.to_string()).expect("variant loads");
    let sv = sysview(&file, Some("M")).unwrap();
    let full = jacobian_bands_view(&sv, Wrt::States, None).unwrap_err().0;
    let so = jacobian_structure_view(&sv, Wrt::States, None)
        .unwrap_err()
        .0;
    for m in [full, so] {
        assert!(
            m.contains("`index` of a non-variable array expression"),
            "{m}"
        );
    }
}

#[test]
fn what_cannot_be_read_at_a_cell_is_refused() {
    let rh = json!({"op": "*", "args": ["R", "h"]});
    // the site in the array and in the subscripts
    let floor_h = json!({"op": "+", "args": [{"op": "floor", "args": ["h"]}, 1]});
    refused(json!({"op": "index", "args": [rh, floor_h, "i"]}));
    // an operand of another rank than the read
    refused(json!({"op": "index", "args": [rh, "i"]}));
    // a shape operator
    let t = json!({"op": "*", "args": ["h", {"op": "transpose", "args": ["R"]}]});
    refused(json!({"op": "index", "args": [t, "i", 1]}));
}

#[test]
fn local_index_and_narrow_operand_first() {
    let text = fs::read_to_string(root().join("tests/valid/whole_array_read.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    let eq = &mut d["models"]["M"]["equations"];
    eq[5]["rhs"]["expr"] = json!({"op":"index","args":[{"op":"*","args":["B","i"]},"i"]});
    eq[6]["rhs"]["expr"] = json!({"op":"index","args":[{"op":"+","args":["B","C"]},"i","k"]});
    let file = earthsci_ast::load_string(&d.to_string()).unwrap();
    let sv = sysview(&file, Some("M")).unwrap();
    let bands: Vec<_> = jacobian_bands_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_band)
        .filter(|b| b["col"] == "B")
        .map(|b| json!([b["row"], b["col_idx"], b["coef"]]))
        .collect();
    assert_eq!(json!(bands), json!([["y", ["i"], "i"], ["z", ["i"], 1]]));
}

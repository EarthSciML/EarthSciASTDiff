//! Loop symbols spelled like another name (spec §3.6 "Names of indices").
//! Byte-identical to the Julia reference's goldens; the expected derivatives
//! are written by hand from what esm-spec §4.3 and §9.6.3 say the equations
//! mean.

use std::collections::HashMap;
use std::fs;

use earthsci_astdiff::system::sysview;
use earthsci_astdiff::{
    jacobian_bands_view, jacobian_structure_view, jvp_document_view, serialize_band,
    serialize_structure_band, stable_json, vjp_document_view, ProductOptions, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, doc_vjp, Env};
use common::{load, root};

type Jacobian = HashMap<(String, String), f64>;

fn check_goldens(name: &str) {
    let golden =
        |tag: &str| fs::read_to_string(root().join(format!("tests/goldens/{name}.{tag}.json")));
    let file = load(name);
    let sv = sysview(&file, Some("M")).unwrap();
    let full: Vec<Value> = jacobian_bands_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_band)
        .collect();
    assert_eq!(stable_json(&json!(full)), golden("bands").unwrap());
    let structure: Vec<Value> = jacobian_structure_view(&sv, Wrt::States, None)
        .unwrap()
        .iter()
        .map(serialize_structure_band)
        .collect();
    assert_eq!(
        stable_json(&json!(structure)),
        golden("structure.bands").unwrap()
    );
    let opts = ProductOptions::default();
    let (jvp, _) = jvp_document_view(&sv, Wrt::States, &opts).unwrap();
    assert_eq!(stable_json(&jvp), golden("jvp.evaldoc").unwrap());
    let (vjp, _) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    assert_eq!(stable_json(&vjp), golden("vjp.evaldoc").unwrap());
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

/// The `Jv` and `Jᵀλ` documents of fixture `name` against the entries `want`.
fn check_jacobian(name: &str, env: &Env, rows: &[&str], wrt: Wrt, want: &Jacobian) {
    let file = load(name);
    let got = doc_jacobian(&file, Some("M"), wrt, None, env).unwrap();
    for (cell, v) in &got {
        let w = want.get(cell).copied().unwrap_or(0.0);
        assert!(close(*v, w), "{name} {wrt:?} {cell:?}: {v} != {w}");
    }
    assert!(want.iter().all(|(c, w)| *w == 0.0 || got.contains_key(c)));
    let lambda: HashMap<String, f64> = rows
        .iter()
        .enumerate()
        .map(|(k, r)| (r.to_string(), 0.3 + 0.7 * k as f64))
        .collect();
    let vjp = doc_vjp(&file, Some("M"), wrt, None, env, &lambda).unwrap();
    for (col, v) in vjp {
        let w: f64 = want
            .iter()
            .filter(|((_, c), _)| *c == col)
            .map(|((r, _), x)| lambda[r] * x)
            .sum();
        assert!(close(v, w), "{name} {wrt:?} column {col}: {v} != {w}");
    }
}

#[test]
fn an_index_named_like_a_parameter_or_a_variable() {
    let name = "index_named_as_name";
    check_goldens(name);
    // D(u)[i] = 3 u[2] q u[i];  D(w)[k] = 3 q² w[k]²;  D(s) = 2 q s² + 3 s + v s
    let (q, v, s) = (0.8, 0.6, 1.2);
    let (u, w) = ([1.4, 2.0, -2.8], [0.5, -1.5, 2.5]);
    let env = Env {
        states: HashMap::from([
            ("u".to_string(), json!(u)),
            ("w".to_string(), json!(w)),
            ("s".to_string(), json!(s)),
        ]),
        params: HashMap::new(),
        t: 0.0,
    };
    let at = |r: &str, c: &str| (r.to_string(), c.to_string());
    let mut states = Jacobian::from([(at("s", "s"), 4.0 * q * s + 3.0 + v)]);
    let mut params = Jacobian::from([(at("s", "q"), 2.0 * s * s), (at("s", "v"), s)]);
    for k in 0..3 {
        let (ru, rw) = (format!("u[{}]", k + 1), format!("w[{}]", k + 1));
        *states.entry(at(&ru, &ru)).or_default() += 3.0 * q * u[1];
        *states.entry(at(&ru, "u[2]")).or_default() += 3.0 * q * u[k];
        states.insert(at(&rw, &rw), 6.0 * q * q * w[k]);
        params.insert(at(&ru, "q"), 3.0 * u[1] * u[k]);
        params.insert(at(&rw, "q"), 6.0 * q * w[k] * w[k]);
    }
    let rows = ["s", "u[1]", "u[2]", "u[3]", "w[1]", "w[2]", "w[3]"];
    check_jacobian(name, &env, &rows, Wrt::States, &states);
    check_jacobian(name, &env, &rows, Wrt::Parameters, &params);
}

#[test]
fn an_index_bound_over_its_whole_equation() {
    let name = "index_over_equation";
    check_goldens(name);
    // D(r)[i] = i² r[i]², and the model's parameter `i` is read nowhere
    let r = [1.4, 2.0, -2.8];
    let env = Env {
        states: HashMap::from([("r".to_string(), json!(r))]),
        params: HashMap::new(),
        t: 0.0,
    };
    let want = (1..=3)
        .map(|i| {
            let c = format!("r[{i}]");
            ((c.clone(), c), 2.0 * (i * i) as f64 * r[i - 1])
        })
        .collect();
    let rows = ["r[1]", "r[2]", "r[3]"];
    check_jacobian(name, &env, &rows, Wrt::States, &want);
    let file = load(name);
    let sv = sysview(&file, Some("M")).unwrap();
    assert!(jacobian_bands_view(&sv, Wrt::Parameters, None)
        .unwrap()
        .is_empty());
}

#[test]
fn an_argument_that_names_an_index_of_the_definition() {
    let name = "argument_names_index";
    check_goldens(name);
    // D(s) = Σ_{k=1:3} (k q s + Σ_{m=1:2} m (m q s)²) = 6 q s + 27 q² s²
    // w[i,j] = q j u[i] u[j]²;  D(u)[k] = q u[k] S, S = Σ_m m u[m]²
    // D(v)[i] = i v[i]²
    // r[i,j] = q i b[j]² for the point j in cell i: 1 in 1, and 2 and 3 in 2
    // D(b)[k] = Σ_m r[k,m];  D(h)[i] = q i h[i] for i = 1, 2;  D(h)[3] = h[3]²
    let (q, s) = (0.8, 1.2);
    let (u, v) = ([1.4, 2.0, -2.8], [0.5, -1.5, 2.5]);
    let (b, h) = ([0.9, -1.1, 1.6], [2.1, 0.7, -1.3]);
    let env = Env {
        states: HashMap::from([
            ("s".to_string(), json!(s)),
            ("u".to_string(), json!(u)),
            ("v".to_string(), json!(v)),
            ("b".to_string(), json!(b)),
            ("h".to_string(), json!(h)),
        ]),
        params: HashMap::new(),
        t: 0.0,
    };
    let sum: f64 = (0..3).map(|m| (m + 1) as f64 * u[m] * u[m]).sum();
    let at = |r: &str, c: &str| (r.to_string(), c.to_string());
    let mut states = Jacobian::from([(at("s", "s"), 6.0 * q + 54.0 * q * q * s)]);
    let mut params = Jacobian::from([(at("s", "q"), 6.0 * s + 54.0 * q * s * s)]);
    for k in 0..3 {
        let (ru, rv) = (format!("u[{}]", k + 1), format!("v[{}]", k + 1));
        for l in 0..3 {
            let same = if k == l { q * sum } else { 0.0 };
            let d = 2.0 * q * u[k] * (l + 1) as f64 * u[l] + same;
            states.insert(at(&ru, &format!("u[{}]", l + 1)), d);
        }
        states.insert(at(&rv, &rv), 2.0 * (k + 1) as f64 * v[k]);
        params.insert(at(&ru, "q"), u[k] * sum);
    }
    for (i, j) in [(1, 1), (2, 2), (2, 3)] {
        let row = format!("b[{i}]");
        let x = b[j - 1];
        states.insert(at(&row, &format!("b[{j}]")), 2.0 * q * i as f64 * x);
        *params.entry(at(&row, "q")).or_default() += i as f64 * x * x;
    }
    for i in 1..=2 {
        let row = format!("h[{i}]");
        states.insert(at(&row, &row), q * i as f64);
        params.insert(at(&row, "q"), i as f64 * h[i - 1]);
    }
    states.insert(at("h[3]", "h[3]"), 2.0 * h[2]);
    let mut rows = vec!["s".to_string()];
    for v in ["u", "v", "b", "h"] {
        rows.extend((1..=3).map(|k| format!("{v}[{k}]")));
    }
    let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
    check_jacobian(name, &env, &rows, Wrt::States, &states);
    check_jacobian(name, &env, &rows, Wrt::Parameters, &params);
}

#[test]
fn an_index_with_the_name_the_reverse_sweep_gives_its_own() {
    let name = "index_named_as_generated";
    check_goldens(name);
    // total(v) = 3 v: D(y)[i] = 9 (y[i+1] + q) (y[i] + q) for i = 1, 2;
    // D(y)[3] = 3 y[3]
    let (q, y) = (0.8, [1.4, 2.0, -2.8]);
    let env = Env {
        states: HashMap::from([("y".to_string(), json!(y))]),
        params: HashMap::new(),
        t: 0.0,
    };
    let cell = |k: usize| format!("y[{k}]");
    let mut states = Jacobian::from([((cell(3), cell(3)), 3.0)]);
    let mut params = Jacobian::new();
    for i in 1..=2 {
        let (here, next) = (y[i - 1] + q, y[i] + q);
        states.insert((cell(i), cell(i)), 9.0 * next);
        states.insert((cell(i), cell(i + 1)), 9.0 * here);
        params.insert((cell(i), "q".to_string()), 9.0 * (here + next));
    }
    let rows = ["y[1]", "y[2]", "y[3]"];
    check_jacobian(name, &env, &rows, Wrt::States, &states);
    check_jacobian(name, &env, &rows, Wrt::Parameters, &params);
}

#[test]
fn permuted_cells() {
    let file = earthsci_ast::load_path(&root().join("tests/support/permuted_cells.esm")).unwrap();
    let env = Env {
        states: HashMap::from([("u".to_string(), json!([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]))]),
        params: HashMap::new(),
        t: 0.0,
    };
    let got = doc_jacobian(&file, Some("M"), Wrt::States, None, &env).unwrap();
    for i in 1..=2 {
        for j in 1..=3 {
            let c = format!("u[{i},{j}]");
            assert_eq!(got[&(c.clone(), c)], (10 * i + j) as f64);
        }
    }
}

//! An array-level `ifelse` with a scalar condition around a discretized
//! operator (issue #89, spec §3.5; bands.jl `_bands_ifelse!`): each branch
//! bands as itself, a `makearray` branch included, its coefficients gated
//! by the condition. The goldens are checked with the others (goldens.rs,
//! products.rs); here the values, from EarthSciAST evaluating this binding's
//! own document, equal the Jacobian by hand with either branch taken by each
//! equation, and the condition's reads are structural only.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;

use earthsci_ast::Expr;
use earthsci_ast::{esm_problem, rhs_program, ProblemOptions};
use earthsci_astdiff::{jacobian_bands, jacobian_structure, Wrt};
use serde_json::{json, Value};

mod common;
use common::docvals::{doc_jacobian, Env};
use common::root;

/// array_ifelse with parameter defaults replaced and `edit` applied.
fn variant(defaults: &[(&str, f64)], edit: impl FnOnce(&mut Value)) -> earthsci_ast::EsmFile {
    let text = fs::read_to_string(root().join("tests/valid/array_ifelse.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    let m = &mut d["models"]["Col"];
    for (k, v) in defaults {
        m["variables"][*k]["default"] = json!(v);
    }
    edit(m);
    earthsci_ast::load_string(&d.to_string()).expect("variant loads")
}

#[test]
fn array_ifelse_bands() {
    let file = variant(&[], |_| {});
    let entries = jacobian_bands(&file, Some("Col"), Wrt::States).unwrap();
    // the condition `temp[1] > thr` carries no derivative: no (s, temp) entry
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for e in &entries {
        let p = (e.u.as_str(), e.v.as_str());
        if !pairs.contains(&p) {
            pairs.push(p);
        }
    }
    assert_eq!(pairs, [("temp", "temp"), ("s", "s")]);
    // but its read is structural (spec §2.1)
    let so = jacobian_structure(&file, Some("Col"), Wrt::States).unwrap();
    let got: BTreeSet<(&str, &str)> = so.iter().map(|e| (e.u.as_str(), e.v.as_str())).collect();
    let want: BTreeSet<(&str, &str)> = [("temp", "temp"), ("s", "s"), ("s", "temp")].into();
    assert_eq!(got, want);
}

#[test]
fn array_ifelse_values() {
    let (k, w) = (2.0, 0.7);
    let temp = [0.4, 0.9, 1.3, 0.6, 1.1];
    let s = [0.5, 0.8, 1.2, 0.3, 0.7];
    // each equation's condition true and false
    for (mask, thr) in [(1.0, 2.0), (0.0, 2.0), (1.0, 0.0), (0.0, 0.0)] {
        let file = variant(&[("ice_mask", mask), ("thr", thr)], |_| {});
        let env = Env {
            states: HashMap::from([
                ("temp".to_string(), json!(temp)),
                ("s".to_string(), json!(s)),
            ]),
            params: HashMap::new(),
            t: 0.0,
        };
        let jac = doc_jacobian(&file, Some("Col"), Wrt::States, None, &env).unwrap();
        let mut want = BTreeMap::new();
        let c = |a: &str, i: usize| format!("{a}[{i}]");
        if mask == 1.0 {
            for i in 2..=4 {
                want.insert((c("temp", i), c("temp", i)), -2.0 * k);
                want.insert((c("temp", i), c("temp", i - 1)), k);
                want.insert((c("temp", i), c("temp", i + 1)), k);
            }
        }
        if temp[0] > thr {
            for i in 2..=5 {
                want.insert((c("s", i), c("s", i)), -w);
                want.insert((c("s", i), c("s", i - 1)), w);
            }
        } else {
            for i in 1..=5 {
                want.insert((c("s", i), c("s", i)), -k);
            }
        }
        for (key, got) in &jac {
            let x = want.get(key).copied().unwrap_or(0.0);
            assert!(
                (got - x).abs() <= 1e-12,
                "{mask} {thr} {key:?}: {got} vs {x}"
            );
        }
        for key in want.keys() {
            assert!(jac.contains_key(key), "{key:?} missing");
        }
    }
}

#[test]
fn array_ifelse_array_condition_refused() {
    // an array-valued condition is elementwise: a makearray branch is refused
    let file = variant(&[], |m| {
        m["equations"][0]["rhs"]["args"][0]["args"][0] = json!("s");
    });
    assert!(jacobian_bands(&file, Some("Col"), Wrt::States).is_err());
}

/// array_ifelse_cells (spec §3.5): an `ifelse` at array level read per cell,
/// broadcast, or branch by branch. The values, from EarthSciAST evaluating
/// this binding's own document, equal central differences of earthsci-ast's
/// own right-hand side with each condition true and false.
fn cells_variant(defaults: &[(&str, f64)]) -> earthsci_ast::EsmFile {
    let text = fs::read_to_string(root().join("tests/valid/array_ifelse_cells.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    for (k, v) in defaults {
        d["models"]["Col"]["variables"][*k]["default"] = json!(v);
    }
    earthsci_ast::load_string(&d.to_string()).expect("variant loads")
}

#[test]
fn array_ifelse_cells_bands() {
    let file = cells_variant(&[]);
    let entries = jacobian_bands(&file, Some("Col"), Wrt::States).unwrap();
    let got: BTreeSet<(&str, &str)> = entries
        .iter()
        .map(|e| (e.u.as_str(), e.v.as_str()))
        .collect();
    let want: BTreeSet<(&str, &str)> = [
        ("c", "c"),
        ("c", "x"),
        ("x", "x"),
        ("u", "u"),
        ("u", "w"),
        ("w", "u"),
        ("w", "w"),
        ("s", "s"),
        ("s", "temp"),
        ("temp", "temp"),
        ("temp", "x"),
    ]
    .into();
    assert_eq!(got, want);
    // a scalar-valued ifelse broadcasts: the scalar state `x` is read as
    // itself (no identity column `[_r1]`)
    let cx: Vec<_> = entries
        .iter()
        .filter(|e| e.u == "c" && e.v == "x")
        .collect();
    assert_eq!(cx.len(), 1);
    assert!(cx[0].band.cidx.is_empty());
    // `u`'s ifelse is read per cell: one band per column
    assert_eq!(entries.iter().filter(|e| e.u == "u").count(), 2);
    // the scalar read `temp[1]` is read as written
    let st: Vec<_> = entries
        .iter()
        .filter(|e| e.u == "s" && e.v == "temp")
        .collect();
    assert_eq!(st.len(), 1);
    assert!(matches!(st[0].band.cidx.as_slice(), [Expr::Integer(1)]));
}

#[test]
fn array_ifelse_cells_values() {
    // each condition true and false
    for (m, thr, t0) in [
        (1.0, 0.0, -1.0),
        (0.0, 2.0, 1.0),
        (1.0, 2.0, 1.0),
        (0.0, 0.0, -1.0),
    ] {
        let file = cells_variant(&[("m", m), ("thr", thr), ("t0", t0)]);
        let src = rhs_program(&esm_problem(&file, (0.0, 1.0), ProblemOptions::default()).unwrap())
            .unwrap();
        let lay = src.layout();
        let (mut y, aux) = src.default_state();
        // every state cell, its storage slot and its document cell name
        let mut cells: Vec<(usize, String)> = Vec::new();
        let mut states: HashMap<String, Value> = HashMap::new();
        for (bi, b) in lay.u.iter().enumerate() {
            let name = b.name.rsplit('.').next().unwrap().to_string();
            let n = if name == "x" { 1 } else { 4 };
            let mut vals = Vec::new();
            for k in 0..n {
                let val = 0.3 + 0.1 * (bi as f64) + 0.17 * (k as f64);
                y[b.base + k] = val;
                vals.push(val);
                let cell = if n == 1 {
                    name.clone()
                } else {
                    format!("{name}[{}]", k + 1)
                };
                cells.push((b.base + k, cell));
            }
            states.insert(name, if n == 1 { json!(vals[0]) } else { json!(vals) });
        }
        assert_eq!(states.len(), 6);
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
            du
        };
        let h = 1e-6;
        let mut fd: BTreeMap<(String, String), f64> = BTreeMap::new();
        for (cj, cn) in &cells {
            let (mut yp, mut ym) = (y.clone(), y.clone());
            yp[*cj] += h;
            ym[*cj] -= h;
            let (fp, fm) = (f(&yp), f(&ym));
            for (ri, rn) in &cells {
                let d = (fp[*ri] - fm[*ri]) / (2.0 * h);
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
        let jac = doc_jacobian(&file, Some("Col"), Wrt::States, None, &env).unwrap();
        let label = format!("m={m} thr={thr} t0={t0}");
        for (k, want) in &fd {
            let got = jac.get(k).copied().unwrap_or(0.0);
            assert!((got - want).abs() <= 1e-6, "{label} {k:?}: {got} vs {want}");
        }
        for (k, got) in &jac {
            let want = fd.get(k).copied().unwrap_or(0.0);
            assert!((got - want).abs() <= 1e-6, "{label} {k:?}: {got} vs {want}");
        }
    }
}

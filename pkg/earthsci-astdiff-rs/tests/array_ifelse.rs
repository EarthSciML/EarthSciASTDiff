//! An array-level `ifelse` with a scalar condition around a discretized
//! operator (issue #89, spec §3.5; bands.jl `_bands_ifelse!`): each branch
//! bands as itself, a `makearray` branch included, its coefficients gated
//! by the condition. The goldens are checked with the others (goldens.rs,
//! products.rs); here the values, from EarthSciAST evaluating this binding's
//! own document, equal the Jacobian by hand with either branch taken by each
//! equation, and the condition's reads are structural only.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;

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

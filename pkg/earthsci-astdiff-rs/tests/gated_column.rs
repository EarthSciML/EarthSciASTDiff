//! A gated column (spec §4.5, the composition, step 3; EarthSciASTDiff#90):
//! the tendency reads an observed divergence only through two terms gated on
//! the ice thickness, `ifelse(thck > thklim, div, 0) / rhoc −
//! ifelse(thck > thklim, q·div, 0)`. At `thck = 0` the gate is closed and the
//! divergence and its composed derivative are not finite (`1/dz`, `dz = 0`):
//! the derivative through `div` is a sum of guarded terms, and its product
//! with `_du_div` must keep each guard outside, never `0·NaN`. The shared
//! golden (`tests/goldens/gated_column.points.json`) holds `J` and `Jᵀλ`
//! with the gate closed and open (matching central differences there); the
//! Julia and Python bindings check it too.

use std::collections::HashMap;
use std::fs;

use serde_json::Value;

mod common;
use common::docvals::{doc_jacobian, doc_vjp};
use common::{cells_env, load, root};
use earthsci_astdiff::Wrt;

#[test]
fn the_shared_points() {
    let file = load("gated_column");
    let g: Value = serde_json::from_str(
        &fs::read_to_string(root().join("tests/goldens/gated_column.points.json")).unwrap(),
    )
    .unwrap();
    let params: HashMap<String, Value> = g["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let lambda: HashMap<String, f64> = g["lambda"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
        .collect();
    let close = |got: f64, want: f64, what: &str| {
        if want == 0.0 {
            assert_eq!(got, 0.0, "{what}");
        } else {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "{what}: {got} vs {want}"
            );
        }
    };
    for pt in g["points"].as_array().unwrap() {
        let env = cells_env(&pt["u"], params.clone(), g["t"].as_f64().unwrap());
        let got = doc_jacobian(&file, None, Wrt::States, None, &env).unwrap();
        assert!(got.values().all(|v| v.is_finite()), "{got:?}");
        for e in pt["entries"].as_array().unwrap() {
            let (r, c, v) = (
                e[0].as_str().unwrap().to_string(),
                e[1].as_str().unwrap().to_string(),
                e[2].as_f64().unwrap(),
            );
            let gv = got.get(&(r.clone(), c.clone())).copied().unwrap_or(0.0);
            close(gv, v, &format!("J[{r}, {c}]"));
        }
        let vjp = doc_vjp(&file, None, Wrt::States, None, &env, &lambda).unwrap();
        assert!(vjp.values().all(|v| v.is_finite()), "{vjp:?}");
        for e in pt["vjp"].as_array().unwrap() {
            let (c, v) = (e[0].as_str().unwrap(), e[1].as_f64().unwrap());
            close(vjp[c], v, &format!("(Jᵀλ)[{c}]"));
        }
    }
}

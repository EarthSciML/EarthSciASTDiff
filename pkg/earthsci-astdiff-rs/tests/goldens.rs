//! Cross-language conformance gates: the band-list and block goldens must
//! match byte-for-byte; the value goldens to 1e-10 relative with the exact
//! (row, col) key set.

use std::fs;

use earthsci_astdiff::{
    evaluation_document, hoist_observed, jacobian_bands, jacobian_block, jacobian_structure,
    jacobian_structure_view, parse_jacobian_block, serialize_band, serialize_structure_band,
    stable_json, sysview, Hoisted, Wrt,
};
use serde_json::Value;

mod common;
use common::docvals::doc_jacobian;
use common::{load, root};

/// Every fixture with a band golden (the reference writes them all).
const NAMES: [&str; 26] = [
    "bd_chem",
    "adv_interior",
    "contracted_ops",
    "flux_form_adv",
    "minmod_adv",
    "contracting_observed",
    "tgrad_photolysis",
    "forcing_bracket",
    "filtered_scan",
    "semiring_reduce",
    "faq_operand_list",
    "pre_operator",
    "recurrence_sweep",
    "pbl_rank1",
    "array_ifelse",
    "array_ifelse_cells",
    "elementwise_quotient",
    "faq_elementwise",
    "guarded_partials",
    "narrow_step",
    "narrow_step_bypassed",
    "narrow_step_shared",
    "product_reduction_scan",
    "elementwise_operators",
    "operator_cells",
    "scalar_broadcast",
];
/// Per-(fixture, axis) goldens beyond the states axis: `<name>.<axis>.*`
/// (`wrt = time`, spec §4.2; `wrt = forcing` / `parameters`, spec §4.3).
const AXES: [(&str, Wrt); 10] = [
    ("tgrad_photolysis", Wrt::Time),
    ("tgrad_named_steps", Wrt::Time),
    ("tgrad_surface", Wrt::Time),
    ("forcing_bracket", Wrt::Forcing),
    ("forcing_bracket", Wrt::Parameters),
    ("recurrence_sweep", Wrt::Parameters),
    ("elementwise_operators", Wrt::Parameters),
    ("operator_cells", Wrt::Parameters),
    ("scalar_broadcast", Wrt::Parameters),
    ("scalar_broadcast", Wrt::Time),
];
/// Extra value-golden points per (fixture, axis): `<name>.<axis><sfx>.jvals.json`.
const VALUE_POINTS: [(&str, Wrt, &[&str]); 10] = [
    ("tgrad_photolysis", Wrt::Time, &[""]),
    ("tgrad_named_steps", Wrt::Time, &[""]),
    ("tgrad_surface", Wrt::Time, &[""]),
    ("forcing_bracket", Wrt::Forcing, &["", ".w0"]),
    ("forcing_bracket", Wrt::Parameters, &["", ".w0"]),
    ("recurrence_sweep", Wrt::Parameters, &[""]),
    ("elementwise_operators", Wrt::Parameters, &[""]),
    ("operator_cells", Wrt::Parameters, &[""]),
    ("scalar_broadcast", Wrt::Parameters, &[""]),
    ("scalar_broadcast", Wrt::Time, &[""]),
];

fn golden(file: &str) -> String {
    fs::read_to_string(root().join("tests/goldens").join(file)).unwrap()
}

/// An optional golden (`-nocse` exists only where hoisting changes the doc).
fn golden_or(file: &str, fallback: String) -> String {
    let p = root().join("tests/goldens").join(file);
    if p.exists() {
        fs::read_to_string(p).unwrap()
    } else {
        fallback
    }
}

#[test]
fn band_goldens() {
    for name in NAMES {
        let file = load(name);
        let entries = jacobian_bands(&file, None, Wrt::States).unwrap();
        let text = stable_json(&Value::Array(entries.iter().map(serialize_band).collect()));
        assert_eq!(
            text,
            golden(&format!("{name}.bands.json")),
            "band golden diverges: {name}"
        );
    }
}

/// Structure-only entries (spec §2.1): `<name>.structure.bands.json`, the
/// state entries without coefficients, for every fixture above, the
/// flattened coupled document and `onehot_clipped`.
#[test]
fn structure_goldens() {
    let check = |name: &str, so: Vec<earthsci_astdiff::StructureEntry>| {
        let text = stable_json(&Value::Array(
            so.iter().map(serialize_structure_band).collect(),
        ));
        assert_eq!(
            text,
            golden(&format!("{name}.structure.bands.json")),
            "structure-only golden diverges: {name}"
        );
    };
    for name in NAMES {
        check(
            name,
            jacobian_structure(&load(name), None, Wrt::States).unwrap(),
        );
    }
    // structure-only goldens alone: a one-hot column split by clipping, a
    // state of two equations (spec §2.1)
    check(
        "onehot_clipped",
        jacobian_structure(&load("onehot_clipped"), None, Wrt::States).unwrap(),
    );
    let flat = common::flat_refs("coupled_chem_advection");
    let sv = earthsci_astdiff::sysview_flat(&flat).unwrap();
    check(
        "coupled_chem_advection",
        jacobian_structure_view(&sv, Wrt::States, None).unwrap(),
    );
}

/// Each summand clipped on its own axes (spec §2.2): the band form the
/// reference writes for `split_sum_2d.esm` and, through a difference with an
/// uncut summand, `split_diff_2d.esm`.
#[test]
fn split_sum_golden() {
    for name in ["split_sum_2d", "split_diff_2d"] {
        let entries = jacobian_bands(&load(name), Some("S"), Wrt::States).unwrap();
        let text = stable_json(&Value::Array(entries.iter().map(serialize_band).collect()));
        assert_eq!(text, golden(&format!("{name}.bands.json")), "{name}");
    }
}

#[test]
fn block_goldens() {
    for name in NAMES {
        let file = load(name);
        let block = jacobian_block(&file, None, Wrt::States, true, 12).unwrap();
        assert_eq!(
            stable_json(&block),
            golden(&format!("{name}.block.json")),
            "block golden diverges: {name}"
        );
        // the round trip is exact (a `where` guard included)
        let (w, back) = parse_jacobian_block(&block).unwrap();
        assert_eq!(w, Wrt::States);
        assert_eq!(
            stable_json(&Value::Array(back.iter().map(serialize_band).collect())),
            golden(&format!("{name}.bands.json")),
            "block round trip: {name}"
        );
    }
}

#[test]
fn hoisted_can_be_destructured() {
    let file = load("bd_chem");
    let sv = sysview(&file, None).unwrap();
    let entries = jacobian_bands(&file, None, Wrt::States).unwrap();
    let Hoisted {
        obs,
        obs_eqs,
        axes,
        coefs,
    } = hoist_observed(&entries, &sv, 6).unwrap();
    assert!(!obs.is_empty());
    assert_eq!(obs.len(), obs_eqs.len());
    assert!(!axes.is_empty());
    assert_eq!(coefs.len(), entries.len());
}

#[test]
fn evaldoc_goldens() {
    for name in NAMES {
        let file = load(name);
        let sv = sysview(&file, None).unwrap();
        let entries = jacobian_bands(&file, None, Wrt::States).unwrap();
        let (doc, names) = evaluation_document(&sv, &entries, true, 12).unwrap();
        assert_eq!(names.len(), entries.len());
        // Rust keeps this fixture's exclusions inline for cell-program lowering.
        let stem = if name == "product_reduction_scan" {
            "product_reduction_scan.inline"
        } else {
            name
        };
        let ev = golden(&format!("{stem}.evaldoc.json"));
        assert_eq!(stable_json(&doc), ev, "evaldoc golden diverges: {name}");
        // without hoisting; no `-nocse` golden means nothing to hoist
        let (doc0, _) = evaluation_document(&sv, &entries, false, 12).unwrap();
        let ev0 = golden_or(&format!("{stem}.evaldoc-nocse.json"), ev);
        assert_eq!(
            stable_json(&doc0),
            ev0,
            "evaldoc (cse = false) diverges: {name}"
        );
    }
}

#[test]
fn value_goldens() {
    for name in NAMES.into_iter().chain(["faq_elementwise_alignment"]) {
        check_values(name, name, Wrt::States);
    }
}

fn check_values(name: &str, golden: &str, wrt: Wrt) {
    let file = load(name);
    let (env, g) = common::jvals_env(golden);
    let got = doc_jacobian(&file, None, wrt, None, &env).unwrap();
    let want: Vec<(String, String, f64)> = g["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let a = e.as_array().unwrap();
            (
                a[0].as_str().unwrap().to_string(),
                a[1].as_str().unwrap().to_string(),
                a[2].as_f64().unwrap(),
            )
        })
        .collect();
    assert_eq!(got.len(), want.len(), "{name}: pattern key count");
    for (r, c, v) in want {
        let gv = got
            .get(&(r.clone(), c.clone()))
            .unwrap_or_else(|| panic!("{name}: missing ({r}, {c})"));
        let tol = 1e-10 * v.abs().max(1e-3);
        assert!(
            (gv - v).abs() <= tol.max(1e-13),
            "{name}: ({r},{c}) {gv} vs {v}"
        );
    }
}

#[test]
fn axis_band_goldens() {
    for (name, wrt) in AXES {
        let axis = wrt.as_str();
        let file = load(name);
        let entries = jacobian_bands(&file, None, wrt).unwrap();
        assert!(!entries.is_empty(), "{name}: no {axis} bands");
        if wrt == Wrt::Time {
            // spec §4.2: one scalar column `t`, no contracted dimensions
            assert!(entries
                .iter()
                .all(|en| en.v == "t" && en.band.cidx.is_empty() && en.band.contracted.is_empty()));
        }
        let text = stable_json(&Value::Array(entries.iter().map(serialize_band).collect()));
        let want = golden(&format!("{name}.{axis}.bands.json"));
        assert_eq!(text, want, "{axis} band golden diverges: {name}");
        let block = jacobian_block(&file, None, wrt, true, 12).unwrap();
        // spec §4: a parameters / forcing block carries `columns`, not
        // `structure` / `factorization`
        assert_eq!(block.get("columns").is_some(), wrt.has_columns(), "{name}");
        assert_eq!(
            block.get("structure").is_none(),
            wrt.has_columns(),
            "{name}"
        );
        assert_eq!(
            stable_json(&block),
            golden(&format!("{name}.{axis}.block.json")),
            "{axis} block golden diverges: {name}"
        );
        let (w, back) = parse_jacobian_block(&block).unwrap();
        assert_eq!(w, wrt);
        assert_eq!(
            stable_json(&Value::Array(back.iter().map(serialize_band).collect())),
            text,
            "{axis} block round trip: {name}"
        );
        let sv = sysview(&file, None).unwrap();
        let (doc, _) = evaluation_document(&sv, &entries, true, 12).unwrap();
        let ev = golden(&format!("{name}.{axis}.evaldoc.json"));
        assert_eq!(
            stable_json(&doc),
            ev,
            "{axis} evaldoc golden diverges: {name}"
        );
        let (doc0, _) = evaluation_document(&sv, &entries, false, 12).unwrap();
        let ev0 = golden_or(&format!("{name}.{axis}.evaldoc-nocse.json"), ev);
        assert_eq!(
            stable_json(&doc0),
            ev0,
            "{axis} evaldoc (cse = false) diverges: {name}"
        );
    }
}

#[test]
fn axis_value_goldens() {
    for (name, wrt, sfxs) in VALUE_POINTS {
        for sfx in sfxs {
            check_values(name, &format!("{name}.{}{sfx}", wrt.as_str()), wrt);
        }
    }
}

#[test]
fn time_bands_empty_for_autonomous() {
    // spec §4.2: an empty time band list means f_t ≡ 0; every fixture
    // without `.time.*` goldens is autonomous — except forcing_bracket, whose
    // record blend weight reads `t` explicitly (its time axis is not pinned)
    for name in NAMES
        .into_iter()
        .filter(|n| !AXES.contains(&(*n, Wrt::Time)) && *n != "forcing_bracket")
    {
        assert!(
            jacobian_bands(&load(name), None, Wrt::Time)
                .unwrap()
                .is_empty(),
            "{name}"
        );
    }
}

/// `tests/goldens/canonical_floats.json`: `[bits, text]` pairs every binding's
/// writer must reproduce, decimal ties among them — an exact value halfway
/// between two shortest candidates is written with the even last digit, as
/// the Julia reference writes it.
#[test]
fn stable_json_float_goldens() {
    let pairs: Vec<(String, String)> =
        serde_json::from_str(&golden("canonical_floats.json")).unwrap();
    assert!(pairs.len() > 50);
    for (bits, want) in pairs {
        let x = f64::from_bits(u64::from_str_radix(&bits, 16).unwrap());
        assert_eq!(
            stable_json(&serde_json::json!([x])),
            format!("[{want}]"),
            "bits {bits}"
        );
    }
}

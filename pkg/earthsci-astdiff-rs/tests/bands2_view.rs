//! `jacobian_bands2_view`: the second-order bands of a flattened system's
//! view are those of `jacobian_bands2` of the one-model document it came
//! from, with the view's (scoped) names, and `hvp_document` of the view with
//! them contracts every entry (no entry is lost to a name the view does not
//! declare).

use std::collections::HashSet;

use earthsci_astdiff::{
    hvp_document, jacobian_bands2, jacobian_bands2_view, serialize_band2, stable_json,
    sysview_flat, HvpForm, JacEntry2, ProductOptions, Wrt,
};
use serde_json::Value;

mod common;
use common::load;

const PAIRS: [(Wrt, Wrt); 3] = [
    (Wrt::States, Wrt::States),
    (Wrt::States, Wrt::Parameters),
    (Wrt::Time, Wrt::States),
];

/// `v` with every string `<prefix>name` written `name`: the view's scoped
/// names as the one-model document's local ones.
fn unscoped(v: &Value, prefix: &str) -> Value {
    match v {
        Value::String(s) => Value::String(s.strip_prefix(prefix).unwrap_or(s).to_string()),
        Value::Array(a) => Value::Array(a.iter().map(|x| unscoped(x, prefix)).collect()),
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| (k.clone(), unscoped(x, prefix)))
                .collect(),
        ),
        x => x.clone(),
    }
}

/// The entries serialized (names unscoped by `prefix`), sorted.
fn sorted(entries: &[JacEntry2], prefix: &str) -> Vec<String> {
    let mut out: Vec<String> = entries
        .iter()
        .map(|en| stable_json(&unscoped(&serialize_band2(en), prefix)))
        .collect();
    out.sort();
    out
}

/// Every string leaf of `v`.
fn strings<'a>(v: &'a Value, out: &mut HashSet<&'a str>) {
    match v {
        Value::String(s) => {
            out.insert(s);
        }
        Value::Array(a) => a.iter().for_each(|x| strings(x, out)),
        Value::Object(m) => m.values().for_each(|x| strings(x, out)),
        _ => {}
    }
}

#[test]
fn view_matches_document_entries() {
    for name in ["bd_chem", "tgrad_photolysis"] {
        let file = load(name);
        let models: Vec<&String> = file.models.as_ref().unwrap().keys().collect();
        assert_eq!(models.len(), 1, "{name}: a one-model fixture");
        let prefix = format!("{}.", models[0]);
        let flat = earthsci_ast::flatten(&file).unwrap();
        let sv = sysview_flat(&flat)
            .unwrap()
            .with_data_sources(file.data_sources.as_ref());
        for wrt in PAIRS {
            let doc = jacobian_bands2(&file, None, wrt).unwrap();
            let view = jacobian_bands2_view(&sv, wrt, None).unwrap();
            if wrt == (Wrt::States, Wrt::States) {
                assert!(!view.is_empty(), "{name} {wrt:?}: no entries");
            }
            assert_eq!(
                sorted(&doc, ""),
                sorted(&view, &prefix),
                "{name} {wrt:?}: entries differ"
            );
            for en in &view {
                assert!(
                    sv.variables.contains_key(&en.w),
                    "{name} {wrt:?}: `{}` is not a view variable",
                    en.w
                );
            }
            if view.is_empty() {
                continue;
            }
            let (out, io) = hvp_document(
                &sv,
                &view,
                wrt,
                1,
                HvpForm::Contract,
                &ProductOptions::default(),
            )
            .unwrap();
            // The output of each entry's second column reads the entry's
            // row (μ) and first-column (w) stage inputs, directly or through
            // the document's observed: the entry is contracted, under the
            // view's names.
            let eqs = out["models"][io.model.as_str()]["equations"]
                .as_array()
                .unwrap();
            for en in &view {
                let g = &io.hvp[&en.w];
                let eq = eqs
                    .iter()
                    .find(|e| e["lhs"]["args"][0].as_str() == Some(g.as_str()))
                    .unwrap_or_else(|| panic!("{name} {wrt:?}: no equation for `{g}`"));
                let mut read = HashSet::new();
                strings(&eq["rhs"], &mut read);
                // through the observed of the document too: a second column
                // reached through an observed reads the stage inputs via the
                // node's tangent, cotangent and second-order cotangent
                // (spec §9.4)
                loop {
                    let n = read.len();
                    for e in eqs {
                        if let Some(l) = e["lhs"].as_str() {
                            if read.contains(l) {
                                strings(&e["rhs"], &mut read);
                            }
                        }
                    }
                    if read.len() == n {
                        break;
                    }
                }
                let mu = &io.mu[0][&en.u];
                assert!(
                    read.contains(mu.as_str()),
                    "{name} {wrt:?}: `{g}` does not read `{mu}`"
                );
                if let Some(w) = io.w[0].get(&en.v) {
                    assert!(
                        read.contains(w.as_str()),
                        "{name} {wrt:?}: `{g}` does not read `{w}`"
                    );
                }
            }
        }
    }
}

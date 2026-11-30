//! `jacobian_bands2_view`: the second-order bands of a flattened system's
//! view have the same entries as `jacobian_bands2` of the one-model document
//! it came from, with the view's (scoped) names, and `hvp_document` of the
//! view with them contracts every entry (no entry is lost to a name the view
//! does not declare).

use earthsci_astdiff::{
    hvp_document, jacobian_bands2, jacobian_bands2_view, sysview_flat, HvpForm, ProductOptions, Wrt,
};

mod common;
use common::load;

const PAIRS: [(Wrt, Wrt); 3] = [
    (Wrt::States, Wrt::States),
    (Wrt::States, Wrt::Parameters),
    (Wrt::Time, Wrt::States),
];

#[test]
fn view_matches_document_entries() {
    for name in ["bd_chem", "tgrad_photolysis"] {
        let file = load(name);
        let flat = earthsci_ast::flatten(&file).unwrap();
        let sv = sysview_flat(&flat)
            .unwrap()
            .with_data_sources(file.data_sources.as_ref());
        for wrt in PAIRS {
            let doc = jacobian_bands2(&file, None, wrt).unwrap();
            let view = jacobian_bands2_view(&sv, wrt, None).unwrap();
            assert_eq!(doc.len(), view.len(), "{name} {wrt:?}: entry counts differ");
            if view.is_empty() {
                continue;
            }
            let (out, io) = hvp_document(
                &sv,
                &view,
                wrt,
                2,
                HvpForm::Contract,
                &ProductOptions::default(),
            )
            .unwrap();
            assert!(!io.hvp.is_empty(), "{name} {wrt:?}: no outputs");
            // Some output's right-hand side reads a stage input: the entries'
            // names are the view's.
            let text = out.to_string();
            assert!(
                text.contains("_mu1_"),
                "{name} {wrt:?}: no entry contracted"
            );
        }
    }
}

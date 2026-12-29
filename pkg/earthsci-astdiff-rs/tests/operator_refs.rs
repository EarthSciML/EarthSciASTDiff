//! Operator references are differentiated without being expanded
//! (operator_refs.rs; the reference's operator_refs_test.jl). The flattened
//! system is EarthSciAST's Rust `flatten`, which keeps references and closes
//! the merged registry; it is checked against the reference binding's
//! (`coupled_chem_advection.flat-refs.json`: its equations and merged
//! registry, recorded from Julia), and the bands, structure and evaluation
//! document of both inputs must match the reference's goldens byte for byte.

use std::fs;

use earthsci_ast::{Equation, FlattenedSystem};
use earthsci_astdiff::{
    evaluation_document, jacobian_bands_view, jacobian_structure_view, serialize_band,
    serialize_structure_band, stable_json, sysview_flat, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::{load, root};

const NAME: &str = "coupled_chem_advection";

fn golden(file: &str) -> String {
    fs::read_to_string(root().join("tests/goldens").join(file)).unwrap()
}

/// This binding's `flatten`, references kept.
fn flat_real() -> FlattenedSystem {
    earthsci_ast::flatten(&load(NAME)).unwrap()
}

/// This binding's flattened system with the reference binding's recorded
/// equations and merged registry laid over it.
fn flat_recorded() -> FlattenedSystem {
    let mut flat = flat_real();
    let refs: Value = serde_json::from_str(&golden(&format!("{NAME}.flat-refs.json"))).unwrap();
    flat.equations = refs["equations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| serde_json::from_value::<Equation>(e.clone()).unwrap())
        .collect();
    flat.template_registry = refs["template_registry"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    flat
}

fn count_refs(x: &Value) -> usize {
    match x {
        Value::Object(m) => {
            let own =
                matches!(m.get("op"), Some(Value::String(o)) if o == "apply_operator") as usize;
            own + m.values().map(count_refs).sum::<usize>()
        }
        Value::Array(a) => a.iter().map(count_refs).sum(),
        _ => 0,
    }
}

fn inputs() -> [(FlattenedSystem, &'static str); 2] {
    [(flat_real(), "flatten"), (flat_recorded(), "recorded")]
}

/// The Rust `flatten` keeps the references the Julia one keeps, with the
/// same closed merged registry.
#[test]
fn flatten_matches_the_reference() {
    let (real, rec) = (flat_real(), flat_recorded());
    assert!(count_refs(&serde_json::to_value(&real.equations).unwrap()) > 0);
    assert_eq!(
        stable_json(&serde_json::to_value(&real.equations).unwrap()),
        stable_json(&serde_json::to_value(&rec.equations).unwrap()),
        "equations differ"
    );
    assert_eq!(
        stable_json(&serde_json::to_value(&real.template_registry).unwrap()),
        stable_json(&serde_json::to_value(&rec.template_registry).unwrap()),
        "merged registries differ"
    );
}

#[test]
fn bands_match_the_reference() {
    for (flat, input) in inputs() {
        let sv = sysview_flat(&flat).unwrap();
        for (wrt, tag) in [(Wrt::States, ""), (Wrt::Parameters, ".parameters")] {
            let entries = jacobian_bands_view(&sv, wrt, None).unwrap();
            let ser: Vec<Value> = entries.iter().map(serialize_band).collect();
            assert!(
                count_refs(&Value::Array(ser.clone())) > 0,
                "{input} {wrt:?}: no references kept"
            );
            assert_eq!(
                stable_json(&Value::Array(ser)),
                golden(&format!("{NAME}{tag}.bands.json")),
                "{input} {wrt:?} diverges"
            );
        }
    }
}

#[test]
fn structure_matches_the_reference() {
    for (flat, input) in inputs() {
        let sv = sysview_flat(&flat).unwrap();
        let entries = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
        let text = stable_json(&Value::Array(
            entries.iter().map(serialize_structure_band).collect(),
        ));
        assert_eq!(
            text,
            golden(&format!("{NAME}.structure.bands.json")),
            "{input}"
        );
    }
}

#[test]
fn evaluation_document_carries_definitions() {
    for (flat, input) in inputs() {
        let sv = sysview_flat(&flat).unwrap();
        let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
        let (doc, _) = evaluation_document(&sv, &entries, false, 12).unwrap();
        let jm = &doc["models"]["JacobianEval"];
        let ops = jm["operators"].as_object().expect("an operators block");
        assert!(ops.keys().any(|k| k.contains(".d_f.b")));
        assert!(ops
            .iter()
            .filter(|(k, _)| k.contains(".d_"))
            .all(|(_, e)| e["reference_only"] == Value::Bool(true)));
        assert_eq!(
            stable_json(&doc),
            golden(&format!("{NAME}.evaldoc.json")),
            "{input}"
        );
    }
}

/// One stencil definition used at two binding shapes, with a structural
/// parameter as a range bound (`[1, "n"]`) and an expression argument
/// (spec §3.6): each shape has its own derived band definitions, named with
/// the shape, and the bands and evaluation document match the reference's
/// goldens byte for byte.
#[test]
fn one_stencil_at_two_binding_shapes() {
    let name = "two_shape_stencil";
    let flat = earthsci_ast::flatten(&load(name)).unwrap();
    let sv = sysview_flat(&flat).unwrap();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let ser: Vec<Value> = entries.iter().map(serialize_band).collect();
    assert_eq!(
        stable_json(&Value::Array(ser)),
        golden(&format!("{name}.bands.json"))
    );
    let (doc, _) = evaluation_document(&sv, &entries, false, 12).unwrap();
    let ops = doc["models"]["JacobianEval"]["operators"]
        .as_object()
        .unwrap();
    assert!(ops.keys().any(|k| k.ends_with(".d_f.b1@6,6")));
    assert!(ops.keys().any(|k| k.ends_with(".d_f.b1@2,2")));
    assert_eq!(stable_json(&doc), golden(&format!("{name}.evaldoc.json")));
}

/// A scalar definition read through its array parameters (directly, under a
/// sum in its body, and through a nested definition), at uses whose bindings
/// read the row index, once with an expression argument (spec §3.6): the
/// bands and evaluation document match the reference's goldens.
#[test]
fn scalar_definition_through_array_parameters() {
    let name = "ref_array_param";
    let flat = earthsci_ast::flatten(&load(name)).unwrap();
    let sv = sysview_flat(&flat).unwrap();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let ser: Vec<Value> = entries.iter().map(serialize_band).collect();
    assert_eq!(
        stable_json(&Value::Array(ser)),
        golden(&format!("{name}.bands.json"))
    );
    let (doc, _) = evaluation_document(&sv, &entries, false, 12).unwrap();
    let ops = doc["models"]["JacobianEval"]["operators"]
        .as_object()
        .unwrap();
    assert!(ops.keys().any(|k| k.starts_with("pair.d_w.s1@")));
    assert!(ops.keys().any(|k| k.starts_with("inner.d_w.s1@")));
    assert_eq!(stable_json(&doc), golden(&format!("{name}.evaldoc.json")));
}

/// Second order through a reference in a first-order coefficient whose
/// bindings read the band's row names: byte-identical to the reference.
#[test]
fn second_order_through_a_reference_over_row_names() {
    let name = "ref_array_param";
    let file = load(name);
    let e2 =
        earthsci_astdiff::jacobian_bands2(&file, Some("M"), (Wrt::States, Wrt::States)).unwrap();
    let ser: Vec<Value> = e2.iter().map(earthsci_astdiff::serialize_band2).collect();
    assert_eq!(
        stable_json(&Value::Array(ser)),
        golden(&format!("{name}.states-states.bands.json"))
    );
}

/// Gathers at a level found by a search over the state, as YSU reads its
/// bulk Richardson profile and heights at the boundary-layer top: the
/// subscript only selects a cell, so its derivative is 0 (spec §3.2), and
/// the read of the state is the one-hot union over the axis (§3.5). The
/// bands and structure match the reference's goldens byte for byte.
#[test]
fn a_gather_at_a_level_found_from_the_state() {
    let name = "state_level_gather";
    let flat = earthsci_ast::flatten(&load(name)).unwrap();
    let sv = sysview_flat(&flat).unwrap();
    let full = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    assert_eq!(
        stable_json(&Value::Array(full.iter().map(serialize_band).collect())),
        golden(&format!("{name}.bands.json"))
    );
    let so = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    assert!(so.iter().any(|e| e.u == "M.y" && e.v == "M.x"));
    assert_eq!(
        stable_json(&Value::Array(
            so.iter().map(serialize_structure_band).collect()
        )),
        golden(&format!("{name}.structure.bands.json"))
    );
}

/// A scalar definition with a parameter its body never reads, bound to a
/// whole array inside a row's faq, as EarthSciAST's elementwise lift leaves
/// EqWeFiC's WSM6 collection kernels' unread `rslope_a`: a faq body reads an
/// array through `index` (esm-spec §4.3.1; EarthSciAST's evaluator refuses
/// the same document), so the read is refused in both modes, naming the
/// parameter and the definition (operator_refs_test.jl). A whole array bound
/// to a parameter the body reads keeps the plain refusal.
#[test]
fn whole_array_bound_to_a_parameter_never_read_is_refused() {
    let name = "dead_array_binding";
    let text =
        fs::read_to_string(root().join("tests/invalid").join(format!("{name}.esm"))).unwrap();
    let flat = earthsci_ast::flatten(&earthsci_ast::load_string(&text).unwrap()).unwrap();
    let sv = sysview_flat(&flat).unwrap();
    let full = jacobian_bands_view(&sv, Wrt::States, None).unwrap_err().0;
    let so = jacobian_structure_view(&sv, Wrt::States, None)
        .unwrap_err()
        .0;
    for m in [&full, &so] {
        assert!(m.contains("whole-array reference to `M."), "{m}");
        assert!(
            m.contains("bound to parameter `a` of `kern`, which its body never reads"),
            "{m}"
        );
        assert!(m.contains("esm-spec §4.3.1"), "{m}");
    }
    let mut raw: Value = serde_json::from_str(&text).unwrap();
    for t in raw["models"]["M"]["equations"][2]["rhs"]["expr"]["args"]
        .as_array_mut()
        .unwrap()
    {
        t["bindings"]["b"] = t["bindings"]["a"].clone();
    }
    let flat2 =
        earthsci_ast::flatten(&earthsci_ast::load_string(&raw.to_string()).unwrap()).unwrap();
    let m = jacobian_bands_view(&sysview_flat(&flat2).unwrap(), Wrt::States, None)
        .unwrap_err()
        .0;
    assert!(
        m.contains("whole-array reference to `M.") && !m.contains("never reads"),
        "{m}"
    );
    let refusal = |raw: &Value| {
        let flat =
            earthsci_ast::flatten(&earthsci_ast::load_string(&raw.to_string()).unwrap()).unwrap();
        jacobian_bands_view(&sysview_flat(&flat).unwrap(), Wrt::States, None)
            .unwrap_err()
            .0
    };
    // the dead binding inside a binding of another reference: named
    let mut raw: Value = serde_json::from_str(&text).unwrap();
    let t = &mut raw["models"]["M"]["equations"][2]["rhs"]["expr"]["args"][0];
    *t = json!({"op": "apply_operator", "args": [], "name": "kern",
                "bindings": {"a": 0, "b": t.clone(), "c": t["bindings"]["c"].clone()}});
    let m = refusal(&raw);
    assert!(
        m.contains("bound to parameter `a` of `kern`, which its body never reads"),
        "{m}"
    );
    // a bare read outside any reference beside the dead bindings: the plain
    // refusal, never blamed on a dead binding
    let mut raw: Value = serde_json::from_str(&text).unwrap();
    let e = &mut raw["models"]["M"]["equations"][2]["rhs"]["expr"];
    *e = json!({"op": "-", "args": [e.clone(), {"op": "+", "args": ["q", "r"]}]});
    let m = refusal(&raw);
    assert!(
        m.contains("whole-array reference to `M.") && !m.contains("never reads"),
        "{m}"
    );
}

/// An array observed defined directly by a reference to an alias definition
/// whose body is itself a reference (`column_cell_center(ze) =
/// nonuniform_cell_center(xe = ze)`): the alias's extents and bands are the
/// referenced definition's at its bindings, so the row reading it has the
/// structure of the row reading the direct reference, in both modes, and
/// the bands and structure match the reference's goldens byte for byte.
#[test]
fn array_observed_through_an_alias_definition() {
    let name = "ref_alias_array";
    let flat = earthsci_ast::flatten(&load(name)).unwrap();
    let sv = sysview_flat(&flat).unwrap();
    let so = jacobian_structure_view(&sv, Wrt::States, None).unwrap();
    // a row's entries with its own name and its own column written `self`
    let row = |u: &str| -> Vec<String> {
        so.iter()
            .filter(|e| e.u == u)
            .map(|e| {
                let mut x = serialize_structure_band(e);
                let m = x.as_object_mut().unwrap();
                m.remove("row");
                let col = m.remove("col").unwrap();
                let col = if col.as_str() == Some(u) {
                    "self".into()
                } else {
                    col
                };
                format!("{col} {}", stable_json(&x))
            })
            .collect()
    };
    assert_eq!(row("M.u"), row("M.v"));
    assert!(so.iter().any(|e| e.u == "M.u" && e.v == "M.w"));
    let text = stable_json(&Value::Array(
        so.iter().map(serialize_structure_band).collect(),
    ));
    assert_eq!(text, golden(&format!("{name}.structure.bands.json")));
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let ser: Vec<Value> = entries.iter().map(serialize_band).collect();
    assert_eq!(
        stable_json(&Value::Array(ser)),
        golden(&format!("{name}.bands.json"))
    );
}

/// `Jᵀλ` documents through stencil nodes (spec §3.6, §9.3): each scalar
/// definition a stencil's cells share is one array with one cotangent. A
/// limited flux-form operator with boundary regions, a ghost line and clamped
/// cells, used by two states; and a WENO operator whose scalar definitions
/// read the array at a cell index bound to them; and stencils whose names and
/// references the sweep must keep apart. Both axes match the
/// reference's goldens byte for byte.
#[test]
fn reverse_sweep_through_stencil_nodes() {
    for (name, node) in [
        ("shared_stencil", "fluxdiv.node_face@8x3,9x3,3"),
        ("indexed_stencil", "weno.node_wt@12,,"),
        ("repeated_values", "ddx.node_weno5.part1@12,,"),
        ("scoped_stencils", "ends.node_mid@8"),
    ] {
        let file = load(name);
        let sv = earthsci_astdiff::sysview(&file, None).unwrap();
        for (wrt, tag) in [(Wrt::States, ""), (Wrt::Parameters, ".parameters")] {
            let (doc, _) =
                earthsci_astdiff::vjp_document_view(&sv, wrt, &Default::default()).unwrap();
            let ops = doc["models"]["VjpEval"]["operators"].as_object().unwrap();
            assert!(ops.contains_key(node), "{name}: {:?}", ops.keys());
            assert_eq!(
                stable_json(&doc),
                golden(&format!("{name}{tag}.vjp.evaldoc.json")),
                "{name}{tag}"
            );
        }
    }
}

/// Sums inside referenced definitions through the arrays of their terms (spec
/// §9.3): byte for byte the reference's goldens.
#[test]
fn reverse_sweep_through_sum_terms() {
    let file = load("sum_terms_ref");
    let sv = earthsci_astdiff::sysview(&file, None).unwrap();
    for (wrt, tag) in [(Wrt::States, ""), (Wrt::Parameters, ".parameters")] {
        let (doc, _) = earthsci_astdiff::vjp_document_view(&sv, wrt, &Default::default()).unwrap();
        assert_eq!(
            stable_json(&doc),
            golden(&format!("sum_terms_ref{tag}.vjp.evaldoc.json")),
            "{tag}"
        );
    }
}

#[test]
fn reverse_sweep_projected_regions() {
    let file = earthsci_ast::load_path(root().join("tests/support/projected_stencil.esm")).unwrap();
    let sv = earthsci_astdiff::sysview(&file, None).unwrap();
    let (doc, _) =
        earthsci_astdiff::vjp_document_view(&sv, Wrt::Parameters, &Default::default()).unwrap();
    let ops = &doc["models"]["VjpEval"]["operators"];
    let row = &ops["grid.swept1@4,4"]["body"];
    assert_eq!(row["filter"]["args"][0], "wet");
    assert_eq!(row["expr"]["args"][0]["args"][1], "i");
    assert_eq!(
        ops["grid.node_square@4,4"]["body"]["regions"],
        json!([[[1, 4]], [[5, 7]]])
    );
}

#[test]
fn reverse_sweep_projected_filter_capture() {
    let src = fs::read_to_string(root().join("tests/support/projected_stencil.esm")).unwrap();
    let file = earthsci_ast::load_string(&src.replace("wet", "i")).unwrap();
    let sv = earthsci_astdiff::sysview(&file, None).unwrap();
    // the loop of `row` binds the name the mask is given (spec §3.6)
    let (doc, _) =
        earthsci_astdiff::vjp_document_view(&sv, Wrt::Parameters, &Default::default()).unwrap();
    let row = &doc["models"]["VjpEval"]["operators"]["row.captured1"];
    assert_eq!(row["params"], json!(["a", "b"]));
    assert_eq!(
        row["body"]["filter"]["args"][0],
        row["body"]["output_idx"][0]
    );
}

/// An array definition a stencil node's body references is evaluated as
/// written: the nodes inside it are not the reader's.
#[test]
fn reverse_sweep_array_definition_inside_a_node() {
    let file =
        earthsci_ast::load_path(root().join("tests/support/nested_array_stencil.esm")).unwrap();
    let sv = earthsci_astdiff::sysview(&file, None).unwrap();
    let (doc, _) =
        earthsci_astdiff::vjp_document_view(&sv, Wrt::States, &Default::default()).unwrap();
    let ops = doc["models"]["VjpEval"]["operators"].as_object().unwrap();
    assert!(ops.contains_key("through.swept@8.vjp__n1@7"));
    assert!(!ops.keys().any(|k| k.starts_with("ends.on@")));
}

#[test]
fn guarded_sum_terms() {
    // under nested guards, only the branch some row reaches gets an array
    for (name, arrays) in [
        ("guarded_sum", &[][..]),
        ("nested_guards", &["_vbar_q_terms1"]),
    ] {
        let path = root().join(format!("tests/support/{name}.esm"));
        let file = earthsci_ast::load_path(path).unwrap();
        let sv = earthsci_astdiff::sysview(&file, None).unwrap();
        let (doc, _) =
            earthsci_astdiff::vjp_document_view(&sv, Wrt::States, &Default::default()).unwrap();
        let variables = doc["models"]["VjpEval"]["variables"].as_object().unwrap();
        let found: Vec<&String> = (variables.keys())
            .filter(|v| v.starts_with("_vbar_") && v.contains("_terms"))
            .collect();
        assert_eq!(found, arrays, "{name}");
    }
}

//! Product documents (spec §9): `J v`, `Jᵀ λ` and the §4.4 contraction as
//! derived ESM documents. Pinned byte-for-byte by the reference's
//! tests/goldens/<fixture>[.<axis>].{jvp,vjp}.evaldoc.json and
//! <fixture>.<a1>-<a2>.{hvp,hvp-sym}.evaldoc.json, and checked by value: each
//! document is evaluated by EarthSciAST and compared with the product formed
//! from the value goldens themselves (`*.jvals.json`, `*.hvals.json`), so no
//! evaluator of this crate takes part. Mirrors the reference's
//! test/products_test.jl.

use std::collections::HashMap;
use std::fs;

use earthsci_ast::{esm_problem, rhs_program, Compiler, ProblemOptions};
use earthsci_astdiff::{
    column_names, hoist_observed, hvp_document, hvp_document_view, jacobian_bands2,
    jacobian_bands_view, jacobian_columns, jvp_document, jvp_document_view, stable_json, sysview,
    vjp_document, vjp_document_view, Hoisted, HvpForm, IoMap, ProductOptions, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::{load, root};

const SS: (Wrt, Wrt) = (Wrt::States, Wrt::States);

/// Every axis with a value golden (spec §9.6).
const PRODUCT_AXES: [(&str, Wrt); 38] = [
    ("bd_chem", Wrt::States),
    ("adv_interior", Wrt::States),
    ("contracted_ops", Wrt::States),
    ("flux_form_adv", Wrt::States),
    ("minmod_adv", Wrt::States),
    ("contracting_observed", Wrt::States),
    ("tgrad_photolysis", Wrt::States),
    ("forcing_bracket", Wrt::States),
    ("filtered_scan", Wrt::States),
    ("semiring_reduce", Wrt::States),
    ("pre_operator", Wrt::States),
    ("array_ifelse", Wrt::States),
    ("array_ifelse_cells", Wrt::States),
    ("tgrad_photolysis", Wrt::Time),
    ("tgrad_named_steps", Wrt::Time),
    ("tgrad_surface", Wrt::Time),
    ("forcing_bracket", Wrt::Forcing),
    ("forcing_bracket", Wrt::Parameters),
    ("recurrence_sweep", Wrt::States),
    ("recurrence_sweep", Wrt::Parameters),
    ("pbl_rank1", Wrt::States),
    ("param_chain", Wrt::States),
    ("param_chain", Wrt::Parameters),
    ("gated_column", Wrt::States),
    ("guarded_quotient", Wrt::States),
    ("product_support_hoisted", Wrt::States),
    ("hoist_inner_index", Wrt::States),
    ("zero_term_under_filter", Wrt::States),
    ("product_reduction_scan", Wrt::States),
    ("sum_terms", Wrt::States),
    ("sum_terms", Wrt::Parameters),
    ("scalar_broadcast", Wrt::States),
    ("scalar_broadcast", Wrt::Parameters),
    ("scalar_broadcast", Wrt::Time),
    ("elementwise_operators", Wrt::States),
    ("operator_cells", Wrt::States),
    ("elementwise_operators", Wrt::Parameters),
    ("operator_cells", Wrt::Parameters),
];

const SECOND_ORDER: [(&str, (Wrt, Wrt)); 27] = [
    ("bd_chem", SS),
    ("arrhenius_chem", SS),
    ("arrhenius_chem", (Wrt::States, Wrt::Parameters)),
    ("forcing_bracket", (Wrt::States, Wrt::Forcing)),
    ("forcing_bracket", (Wrt::Time, Wrt::States)),
    ("forcing_bracket", (Wrt::Time, Wrt::Parameters)),
    ("forcing_bracket", (Wrt::Time, Wrt::Forcing)),
    ("tgrad_named_steps", (Wrt::Time, Wrt::States)),
    ("tgrad_named_steps", (Wrt::Time, Wrt::Parameters)),
    ("tgrad_named_steps", (Wrt::Time, Wrt::Forcing)),
    ("tgrad_photolysis", (Wrt::Time, Wrt::States)),
    ("minmod_adv", SS),
    ("filtered_scan", SS),
    ("semiring_reduce", SS),
    ("pre_operator", SS),
    ("recurrence_sweep", SS),
    ("recurrence_sweep", (Wrt::States, Wrt::Parameters)),
    ("tgrad_data_fixed", (Wrt::States, Wrt::Parameters)),
    ("tgrad_data_fixed", (Wrt::Time, Wrt::Parameters)),
    ("param_chain", SS),
    ("param_chain", (Wrt::States, Wrt::Parameters)),
    ("param_chain", (Wrt::Time, Wrt::States)),
    ("param_chain", (Wrt::Time, Wrt::Parameters)),
    ("elementwise_operators", SS),
    ("operator_cells", SS),
    ("elementwise_operators", (Wrt::States, Wrt::Parameters)),
    ("operator_cells", (Wrt::States, Wrt::Parameters)),
];

fn axistag(wrt: Wrt) -> String {
    if wrt == Wrt::States {
        String::new()
    } else {
        format!(".{}", wrt.as_str())
    }
}

fn pairtag((a1, a2): (Wrt, Wrt)) -> String {
    format!("{}-{}", a1.as_str(), a2.as_str())
}

fn golden(file: &str) -> String {
    fs::read_to_string(root().join("tests/goldens").join(file)).unwrap()
}

fn forms(wrt: (Wrt, Wrt)) -> &'static [HvpForm] {
    if wrt == SS {
        &[HvpForm::Contract, HvpForm::Symmetric]
    } else {
        &[HvpForm::Contract]
    }
}

#[test]
fn product_goldens() {
    let opts = ProductOptions::default();
    for (name, wrt) in PRODUCT_AXES {
        let file = load(name);
        let sv = sysview(&file, None).unwrap();
        let (doc, _) = jvp_document_view(&sv, wrt, &opts).unwrap();
        let tag = axistag(wrt);
        let stem = if name == "product_reduction_scan" {
            "product_reduction_scan.inline"
        } else {
            name
        };
        let want = golden(&format!("{stem}{tag}.jvp.evaldoc.json"));
        assert_eq!(stable_json(&doc), want, "jvp golden diverges: {name}{tag}");
        let (doc, _) = vjp_document_view(&sv, wrt, &opts).unwrap();
        assert_eq!(
            stable_json(&doc),
            golden(&format!("{stem}{tag}.vjp.evaldoc.json")),
            "vjp golden diverges: {name}{tag}"
        );
    }
    for (name, wrt) in SECOND_ORDER {
        let file = load(name);
        let sv = sysview(&file, None).unwrap();
        for &form in forms(wrt) {
            let (doc, _) = hvp_document_view(&sv, wrt, 2, form, &opts).unwrap();
            let kind = if form == HvpForm::Contract {
                "hvp"
            } else {
                "hvp-sym"
            };
            let tag = pairtag(wrt);
            assert_eq!(
                stable_json(&doc),
                golden(&format!("{name}.{tag}.{kind}.evaldoc.json")),
                "{kind} golden diverges: {name}.{tag}"
            );
        }
    }
}

// ── evaluating a document with EarthSciAST ──────────────────────────────────

/// A cell name (`"c[2]"`, `"S"`) split into its variable and 1-based index.
fn split_cell(cell: &str) -> (&str, Vec<usize>) {
    match cell.find('[') {
        None => (cell, Vec::new()),
        Some(k) => (
            &cell[..k],
            cell[k + 1..cell.len() - 1]
                .split(',')
                .map(|x| x.parse().unwrap())
                .collect(),
        ),
    }
}

/// The document cell carrying `cell` of the variable `names` maps.
fn doc_cell(names: &IoMap, cell: &str) -> String {
    let (v, idx) = split_cell(cell);
    let nm = &names[v];
    if idx.is_empty() {
        nm.clone()
    } else {
        format!("{nm}{}", &cell[v.len()..])
    }
}

/// Evaluate `doc`'s right-hand side once with EarthSciAST's interpreter (an
/// equality-filtered `faq` is refused by the native compiler until it
/// implements §9.3's equality-filter scatter) at the cell-named states `u`
/// plus `inputs`, the declared parameter defaults (which the goldens pin)
/// and time `t`. Returns `du` by cell name.
fn eval_product(
    doc: &Value,
    model: &str,
    u: &Value,
    inputs: &HashMap<String, f64>,
    params: Option<&Value>,
    t: f64,
) -> impl Fn(&str) -> f64 {
    // Through text, as a consumer reads a written document.
    let file = earthsci_ast::load_string(&stable_json(doc)).unwrap();
    let opts = ProblemOptions {
        compiler: Some(Compiler::Interpreter),
        ..Default::default()
    };
    let prog = rhs_program(&esm_problem(&file, (0.0, 1.0), opts).unwrap()).unwrap();
    let blocks: HashMap<String, (usize, Vec<usize>)> = prog
        .state_layout()
        .iter()
        .map(|b| {
            let nm = b.name.strip_prefix(&format!("{model}.")).unwrap_or(&b.name);
            (nm.to_string(), (b.flat_offset, b.shape.clone()))
        })
        .collect();
    let owner = model.to_string();
    let slot = move |cell: &str| -> usize {
        let (v, idx) = split_cell(cell);
        let (off, shape) = blocks
            .get(v)
            .unwrap_or_else(|| panic!("no state `{v}` in {owner}"));
        // column-major, first index fastest
        let (mut k, mut stride) = (0, 1);
        for (i, n) in idx.iter().zip(shape) {
            k += (i - 1) * stride;
            stride *= n;
        }
        off + k
    };
    let (mut x, aux) = prog.default_state();
    for (c, v) in u.as_object().unwrap() {
        x[slot(c)] = v.as_f64().unwrap();
    }
    for (c, v) in inputs {
        x[slot(c)] = *v;
    }
    let p = prog.parameter_vector(&HashMap::new()).unwrap();
    if let Some(params) = params {
        for (k, v) in params.as_object().unwrap() {
            let i = prog
                .parameters()
                .iter()
                .position(|s| s.name == format!("{model}.{k}") || s.name == *k)
                .unwrap_or_else(|| panic!("no parameter `{k}`"));
            assert_eq!(p[i], v.as_f64().unwrap(), "the goldens pin the defaults");
        }
    }
    let mut du = vec![0.0; x.len()];
    let mut ws = prog.new_workspace();
    prog.eval_into(&x, &aux, &p, t, &prog.default_forcing(), &mut du, &mut ws)
        .unwrap();
    move |cell: &str| du[slot(cell)]
}

#[test]
fn adjoint_support_omits_normalized_zero_bands() {
    let path = root().join("tests/valid/adjoint_zero_band.esm");
    let mut source: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    for all_zero in [false, true] {
        if all_zero {
            source["models"]["M"]["operators"]["Gate"]["body"]["values"][1] = json!(0.0);
        }
        let file = earthsci_ast::load_document(&source).unwrap();
        let sv = sysview(&file, None).unwrap();
        let opts = ProductOptions {
            cse: false,
            ..Default::default()
        };
        let (doc, io) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
        let inputs = (1..=2)
            .map(|i| (format!("{}[{i}]", io.lam["u"]), 2.0))
            .collect();
        let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
        assert_eq!(val(&format!("{}[1]", io.vjp["u"])), 0.0);
        assert_eq!(
            val(&format!("{}[2]", io.vjp["u"])),
            if all_zero { 0.0 } else { 0.5 }
        );
        let op = &doc["models"][&io.model]["operators"]["Gate.vjp_x@2"];
        if all_zero {
            assert!(op.is_null());
        } else {
            assert_eq!(op["body"]["regions"], json!([[[1, 2]], [[2, 2]]]));
        }
    }
}

#[test]
fn adjoint_use_preserves_support_under_coefficient_bindings() {
    let path = root().join("tests/valid/adjoint_bound_zero.esm");
    let mut source: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let gate = json!({"op": "ifelse", "args": [{"op": ">", "args": ["q", 0]}, 2, 0]});
    for (s, q, want, use_adjoint) in [
        (json!(0), 0, 0.0, false),
        (json!({"op": "-", "args": [1, 1]}), 0, 0.0, false),
        (json!(2), 0, f64::INFINITY, true),
        (json!({"op": "/", "args": [0, 0]}), 0, f64::NAN, true),
        (gate.clone(), 0, 0.0, false),
        (gate, 1, f64::INFINITY, false),
    ] {
        source["models"]["M"]["equations"][1]["rhs"]["bindings"]["s"] = s;
        source["models"]["M"]["variables"]["q"]["default"] = json!(q);
        let file = earthsci_ast::load_document(&source).unwrap();
        let sv = sysview(&file, None).unwrap();
        let opts = ProductOptions {
            cse: false,
            ..Default::default()
        };
        let (doc, io) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
        let inputs = (1..=2)
            .map(|i| (format!("{}[{i}]", io.lam["u"]), 2.0))
            .collect();
        // Isolate NaN from the quotient with a finite sqrt derivative.
        let u2 = if want.is_nan() { 4.0 } else { 0.0 };
        let val = eval_product(&doc, &io.model, &json!({"u[2]": u2}), &inputs, None, 0.0);
        assert_eq!(val(&format!("{}[1]", io.vjp["u"])), 0.0);
        let got = val(&format!("{}[2]", io.vjp["u"]));
        if want.is_nan() {
            assert!(got.is_nan(), "expected NaN, got {got}");
        } else {
            assert_eq!(got, want);
        }
        let has_adjoint = doc["models"][&io.model]["operators"]
            .as_object()
            .is_some_and(|ops| ops.keys().any(|n| n.starts_with("Gate.vjp_x")));
        assert_eq!(has_adjoint, use_adjoint);
    }
}

#[test]
fn inactive_operator_references_need_no_output_extents() {
    let file = load("adjoint_inferred_extent");
    let sv = sysview(&file, None).unwrap();
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &ProductOptions::default()).unwrap();
    let inputs = (1..=3)
        .map(|i| (format!("{}[{i}]", io.lam["u"]), 1.0))
        .collect();
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    for i in 1..=3 {
        assert_eq!(val(&format!("{}[{i}]", io.vjp["u"])), 0.0);
    }
}

#[test]
fn adjoint_registry_collision_on_retry() {
    let path = root().join("tests/valid/adjoint_zero_band.esm");
    let mut source: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    source["models"]["M"]["operators"]["Gate.vjp_x@2"] = json!({"params": [], "body": 0.0});
    let file = earthsci_ast::load_document(&source).unwrap();
    let sv = sysview(&file, None).unwrap();
    for _ in 0..2 {
        let Err(error) = vjp_document_view(&sv, Wrt::States, &ProductOptions::default()) else {
            panic!("expected an adjoint registry collision");
        };
        assert!(
            error
                .to_string()
                .contains("already a definition of the system"),
            "{error}"
        );
    }
}

fn seed(n: usize, a: f64) -> Vec<f64> {
    (1..=n).map(|k| (a * k as f64 + 0.4).sin()).collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-13 + 1e-10 * want.abs(),
        "{what}: {got} vs {want}"
    );
}

#[test]
fn jvp_vjp_against_value_goldens() {
    let opts = ProductOptions::default();
    for (name, wrt) in PRODUCT_AXES {
        for sfx in ["", ".w0"] {
            let path = root()
                .join("tests/goldens")
                .join(format!("{name}{}{sfx}.jvals.json", axistag(wrt)));
            if !path.exists() {
                continue;
            }
            let g: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
            let file = load(name);
            let sv = sysview(&file, None).unwrap();
            let mut rows: Vec<String> = g["u"].as_object().unwrap().keys().cloned().collect();
            rows.sort();
            let cols = match wrt {
                Wrt::States => rows.clone(),
                Wrt::Time => vec!["t".to_string()],
                _ => column_names(&jacobian_columns(&sv, wrt, None).unwrap()),
            };
            let ri: HashMap<&str, usize> = rows
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), i))
                .collect();
            let ci: HashMap<&str, usize> = cols
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), i))
                .collect();
            let mut jac = vec![vec![0.0; cols.len()]; rows.len()];
            for e in g["entries"].as_array().unwrap() {
                let (r, c) = (e[0].as_str().unwrap(), e[1].as_str().unwrap());
                jac[ri[r]][ci[c]] += e[2].as_f64().unwrap();
            }
            let v = seed(cols.len(), 1.3);
            let lam = seed(rows.len(), 0.7);
            let t = g["t"].as_f64().unwrap();

            let (doc, io) = jvp_document_view(&sv, wrt, &opts).unwrap();
            let inputs = cols
                .iter()
                .zip(&v)
                .map(|(c, x)| (doc_cell(&io.v, c), *x))
                .collect();
            let jv = eval_product(&doc, &io.model, &g["u"], &inputs, Some(&g["params"]), t);
            for (i, r) in rows.iter().enumerate() {
                let want: f64 = jac[i].iter().zip(&v).map(|(a, b)| a * b).sum();
                close(
                    jv(&doc_cell(&io.jvp, r)),
                    want,
                    &format!("{name}{sfx} Jv {r}"),
                );
            }

            let (doc, io) = vjp_document_view(&sv, wrt, &opts).unwrap();
            let inputs = rows
                .iter()
                .zip(&lam)
                .map(|(r, x)| (doc_cell(&io.lam, r), *x))
                .collect();
            let vj = eval_product(&doc, &io.model, &g["u"], &inputs, Some(&g["params"]), t);
            for (j, c) in cols.iter().enumerate() {
                let want: f64 = (0..rows.len()).map(|i| jac[i][j] * lam[i]).sum();
                close(
                    vj(&doc_cell(&io.vjp, c)),
                    want,
                    &format!("{name}{sfx} Jᵀλ {c}"),
                );
            }
        }
    }
}

#[test]
fn contraction_against_value_goldens() {
    let opts = ProductOptions::default();
    for (name, wrt) in SECOND_ORDER {
        let gd: Value =
            serde_json::from_str(&golden(&format!("{name}.{}.hvals.json", pairtag(wrt)))).unwrap();
        let file = load(name);
        let sv = sysview(&file, None).unwrap();
        let pairs = gd["pairs"].as_array().unwrap();
        for &form in forms(wrt) {
            let (doc, io) = hvp_document_view(&sv, wrt, pairs.len(), form, &opts).unwrap();
            let mut inputs = HashMap::new();
            for (i, pr) in pairs.iter().enumerate() {
                for (r, x) in pr["mu"].as_object().unwrap() {
                    inputs.insert(doc_cell(&io.mu[i], r), x.as_f64().unwrap());
                }
                match &pr["w"] {
                    Value::Object(w) => {
                        for (c, x) in w {
                            inputs.insert(doc_cell(&io.w[i], c), x.as_f64().unwrap());
                        }
                    }
                    x => {
                        inputs.insert(io.w[i]["t"].clone(), x.as_f64().unwrap());
                    }
                }
            }
            let h = eval_product(
                &doc,
                &io.model,
                &gd["u"],
                &inputs,
                None,
                gd["t"].as_f64().unwrap(),
            );
            // `g`: [cell, value] pairs
            let want: HashMap<&str, f64> = gd["g"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e[0].as_str().unwrap(), e[1].as_f64().unwrap()))
                .collect();
            let cells = if wrt.1 == Wrt::States {
                let ctx = earthsci_astdiff::ctx_of(&sv).unwrap();
                let vars: Vec<(String, Vec<i64>)> = io
                    .hvp
                    .keys()
                    .map(|n| (n.clone(), ctx.shapes.get(n).cloned().unwrap_or_default()))
                    .collect();
                column_names(&vars)
            } else {
                column_names(&jacobian_columns(&sv, wrt.1, None).unwrap())
            };
            for k in want.keys() {
                assert!(
                    cells.iter().any(|c| c == k),
                    "{name}: golden cell {k} not an output"
                );
            }
            for c in &cells {
                close(
                    h(&doc_cell(&io.hvp, c)),
                    want.get(c.as_str()).copied().unwrap_or(0.0),
                    &format!("{name}.{} {form:?} {c}", pairtag(wrt)),
                );
            }
        }
    }
}

// ── form ────────────────────────────────────────────────────────────────────

fn rhs_of<'a>(doc: &'a Value, model: &str, out: &str) -> &'a Value {
    doc["models"][model]["equations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|eq| eq["lhs"].get("args") == Some(&json!([out])))
        .map(|eq| &eq["rhs"])
        .unwrap()
}

#[test]
fn product_form() {
    let opts = ProductOptions::default();
    let file = load("adv_interior");
    let sv = sysview(&file, None).unwrap();
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    assert_eq!(io.model, "VjpEval");
    assert_eq!(io.lam, IoMap::from([("u".into(), "_lam_u".into())]));
    assert_eq!(io.vjp, IoMap::from([("u".into(), "_vjp_u".into())]));
    // the inputs are states with a zero derivative; the source's D(u) is zeroed
    let m = &doc["models"]["VjpEval"];
    for n in ["_lam_u", "_vjp_u"] {
        assert_eq!(
            m["variables"][n],
            json!({"type": "unknown", "default": 0.0, "shape": ["x"]})
        );
    }
    // two entries, a left fold of their terms; each column index is the row
    // name shifted, so each term is §9.3's gather form: the row box shifted
    // onto the column, no equality filter
    let rhs = rhs_of(&doc, "VjpEval", "_vjp_u");
    assert_eq!(rhs["op"], "+");
    assert_eq!(rhs["args"].as_array().unwrap().len(), 2);
    for a in rhs["args"].as_array().unwrap() {
        assert_eq!(a["op"], "makearray");
        assert_eq!(a["values"][0], json!(0.0));
        let f = &a["values"][1];
        assert_eq!(f["op"], "faq");
        assert_eq!(f["output_idx"], json!(["i"]));
        assert!(f.get("filter").is_none());
        assert_eq!(a["regions"][1], json!([f["ranges"]["i"]]));
        assert!([json!([1, 6]), json!([3, 8])].contains(&f["ranges"]["i"]));
    }
    // a column index that reads a contracted name keeps the scatter
    let co = load("contracting_observed");
    let svc = sysview(&co, None).unwrap();
    let (dco, _) = vjp_document_view(&svc, Wrt::States, &opts).unwrap();
    assert!(stable_json(&dco).contains("\"filter\""));
    // names already taken get `_` appended
    let mut d2: Value = serde_json::from_str(
        &fs::read_to_string(root().join("tests/valid/adv_interior.esm")).unwrap(),
    )
    .unwrap();
    d2["models"]["Adv"]["variables"]["_v_u"] = json!({"type": "parameter", "default": 0.0});
    let file2 = earthsci_ast::load_document(&d2).unwrap();
    let sv2 = sysview(&file2, None).unwrap();
    let entries2 = jacobian_bands_view(&sv2, Wrt::States, None).unwrap();
    let (_, io2) = jvp_document(&sv2, &entries2, Wrt::States, &opts).unwrap();
    assert_eq!(io2.v["u"], "_v_u_");
    assert_eq!(io2.jvp["u"], "_jvp_u");
}

#[test]
fn ifelse_guard_makes_every_reduced_name_occur() {
    // Reverse k in c = 2·Σ_k u[1,5-k] so the scalar contraction cannot
    // gather. The scatter reads k only in the column index.
    let mut source: Value = serde_json::from_str(
        &fs::read_to_string(root().join("tests/valid/contracting_observed.esm")).unwrap(),
    )
    .unwrap();
    let c = source["models"]["ContractingObserved"]["equations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|eq| eq["lhs"] == "c")
        .unwrap();
    c["rhs"]["args"][1]["expr"]["args"][2] = json!({"op": "-", "args": [5, "k"]});
    let file = earthsci_ast::load_document(&source).unwrap();
    let sv = sysview(&file, None).unwrap();
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &ProductOptions::default()).unwrap();
    let rhs = rhs_of(&doc, &io.model, &io.vjp["u"]);
    let scatter = rhs["args"]
        .as_array()
        .unwrap()
        .iter()
        .find(|term| term["expr"]["op"] == "ifelse")
        .unwrap();
    let outputs = scatter["output_idx"].as_array().unwrap();
    let reduced: Vec<_> = scatter["ranges"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|name| !outputs.contains(&json!(name)))
        .collect();
    assert_eq!(reduced.len(), 1);
    assert!(stable_json(&scatter["expr"]["args"][0]).contains(&stable_json(&json!(reduced[0]))));
}

#[test]
fn product_refusals() {
    let opts = ProductOptions::default();
    let file = load("bd_chem");
    let sv = sysview(&file, None).unwrap();
    let entries = jacobian_bands2(&file, None, SS).unwrap();
    assert!(hvp_document(&sv, &entries, SS, 0, HvpForm::Contract, &opts).is_err());
    let sp = (Wrt::States, Wrt::Parameters);
    let entries = jacobian_bands2(&file, None, sp).unwrap();
    assert!(hvp_document(&sv, &entries, sp, 2, HvpForm::Symmetric, &opts).is_err());
    // entries built under another forcing set than the document's: with no
    // forcing, `F` is a parameter column; the inferred set makes it forcing
    let file = load("forcing_bracket");
    let sv = sysview(&file, None).unwrap();
    let none: [String; 0] = [];
    let entries = jacobian_bands_view(&sv, Wrt::Parameters, Some(&none)).unwrap();
    assert!(entries.iter().any(|en| en.v == "F"));
    let err = vjp_document(&sv, &entries, Wrt::Parameters, &opts).unwrap_err();
    assert!(err.0.contains("forcing set"), "{}", err.0);
    assert!(jvp_document(&sv, &entries, Wrt::Parameters, &opts).is_err());
    let agree = ProductOptions {
        forcing: Some(&none),
        ..Default::default()
    };
    assert!(vjp_document(&sv, &entries, Wrt::Parameters, &agree).is_ok());
}

#[test]
fn rust_products_use_the_supplied_entries() {
    use common::docvals::{DocEval, Env};

    let file = earthsci_ast::load_document(&json!({
        "esm": "1.1.0",
        "metadata": {"name": "Supplied entries"},
        "models": {"M": {
            "variables": {"u": {"type": "unknown", "default": 2.0}},
            "equations": [
                {"lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                 "rhs": {"op": "*", "args": ["u", "u"]}}
            ]
        }}
    }))
    .unwrap();
    let sv = sysview(&file, None).unwrap();
    let opts = ProductOptions::default();
    let env = Env {
        states: HashMap::from([("u".into(), json!(2.0))]),
        params: HashMap::new(),
        t: 0.0,
    };

    let (doc, io) = jvp_document(&sv, &[], Wrt::States, &opts).unwrap();
    let (full, fi) = jvp_document_view(&sv, Wrt::States, &opts).unwrap();
    for (d, i, expected) in [(&doc, &io, 0.0), (&full, &fi, 12.0)] {
        let ev = DocEval::new(d, &i.model, &env);
        let du = ev.call(&HashMap::from([(i.v["u"].clone(), 3.0)]));
        assert_eq!(du.at(&i.jvp["u"]), expected);
    }

    let (doc, io) = vjp_document(&sv, &[], Wrt::States, &opts).unwrap();
    let (full, fi) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    for (d, i, expected) in [(&doc, &io, 0.0), (&full, &fi, 12.0)] {
        let ev = DocEval::new(d, &i.model, &env);
        let du = ev.call(&HashMap::from([(i.lam["u"].clone(), 3.0)]));
        assert_eq!(du.at(&i.vjp["u"]), expected);
    }

    let (doc, io) = hvp_document(&sv, &[], SS, 1, HvpForm::Contract, &opts).unwrap();
    let (full, fi) = hvp_document_view(&sv, SS, 1, HvpForm::Contract, &opts).unwrap();
    for (d, i, expected) in [(&doc, &io, 0.0), (&full, &fi, 6.0)] {
        let ev = DocEval::new(d, &i.model, &env);
        let du = ev.call(&HashMap::from([
            (i.mu[0]["u"].clone(), 1.0),
            (i.w[0]["u"].clone(), 3.0),
        ]));
        assert_eq!(du.at(&i.hvp["u"]), expected);
    }
}

// ── the reverse sweep (spec §9.1) ───────────────────────────────────────────

/// `param_chain` with `n` scalar parameters feeding the scalar observed `s`,
/// which feeds an `l`-level chain of array observed read by four state rows
/// (the reference's `_param_chain`).
fn param_chain(n: usize, l: usize) -> earthsci_ast::EsmFile {
    let text = fs::read_to_string(root().join("tests/valid/param_chain.esm")).unwrap();
    let mut d: Value = serde_json::from_str(&text).unwrap();
    let m = &mut d["models"]["Chain"];
    let vars = m["variables"].as_object_mut().unwrap();
    vars.retain(|k, _| !(k.starts_with('k') || (k.starts_with('o') && k != "o")));
    for i in 1..=n {
        let dflt = ((0.3 + 0.11 * i as f64) * 1e4).round() / 1e4;
        vars.insert(
            format!("k{i}"),
            json!({"type": "parameter", "default": dflt}),
        );
    }
    for j in 1..=l {
        vars.insert(format!("o{j}"), json!({"type": "unknown", "shape": ["x"]}));
    }
    let o = |op: &str, args: Vec<Value>| json!({"op": op, "args": args});
    let ix = |v: Value, i: Value| o("index", vec![v, i]);
    let faq = |e: Value| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
               "ranges": {"i": {"from": "x"}}, "expr": e})
    };
    let mut terms: Vec<Value> = (1..=n)
        .map(|i| {
            let k = json!(format!("k{i}"));
            if i % 2 == 1 {
                let c = (1e6 / i as f64).round() / 1e6;
                o(
                    "*",
                    vec![
                        json!(c),
                        k.clone(),
                        o("exp", vec![o("*", vec![json!(-0.1), k])]),
                    ],
                )
            } else {
                o("*", vec![k.clone(), k])
            }
        })
        .collect();
    terms.push(o("*", vec![json!(0.05), json!("t")]));
    // one n-ary `+` (the reference folds them left, which nests past
    // serde_json's parse depth at 64 parameters)
    let s = o("+", terms);
    let mut eqs = vec![json!({"lhs": "s", "rhs": s})];
    eqs.push(json!({"lhs": "o1", "rhs": faq(o("+", vec![
        o("*", vec![json!("s"), ix(json!("A"), json!("i"))]), json!("k1")]))}));
    for j in 2..=l {
        let p = ix(json!(format!("o{}", j - 1)), json!("i"));
        let rhs = if j % 2 == 0 {
            o(
                "+",
                vec![
                    o(
                        "*",
                        vec![
                            p.clone(),
                            o("exp", vec![o("*", vec![json!(-0.2), p.clone()])]),
                        ],
                    ),
                    o("*", vec![json!("s"), p]),
                ],
            )
        } else {
            o(
                "+",
                vec![
                    p.clone(),
                    o("*", vec![o("*", vec![p.clone(), p]), json!("k2")]),
                ],
            )
        };
        eqs.push(json!({"lhs": format!("o{j}"), "rhs": faq(rhs)}));
    }
    // the state equations, reading the last two levels and `o2`
    for eq in m["equations"].as_array().unwrap() {
        if !eq["lhs"].is_object() {
            continue;
        }
        let t = stable_json(eq)
            .replace("\"o4\"", &format!("\"o{l}\""))
            .replace("\"o3\"", &format!("\"o{}\"", l - 1));
        eqs.push(serde_json::from_str(&t).unwrap());
    }
    m["equations"] = Value::Array(eqs);
    earthsci_ast::load_string(&d.to_string()).expect("variant loads")
}

/// A cotangent that sums 1,000 terms is one flat `+` in equation order and
/// loads through `earthsci_ast::load_string` despite its JSON nesting limit.
/// The left fold yields `1` in equation order (`1e16, -1e16, 1`) and `0` in
/// name order (`1e16, 1, -1e16`).
#[test]
fn wide_array_cotangent_is_one_flat_sum_in_order() {
    const ROWS: usize = 1_000;
    let array = json!({"type": "unknown", "shape": ["x"]});
    let state = json!({"type": "unknown", "shape": ["x"], "default": 0.0});
    let derivative = |name: &str| json!({"op": "D", "args": [name], "wrt": "t"});
    let read = |name: &str| {
        json!({"op": "faq", "args": [], "output_idx": ["i"],
               "ranges": {"i": {"from": "x"}}, "expr": {"op": "index", "args": [name, "i"]}})
    };
    let mut variables =
        serde_json::Map::from_iter([("u".into(), state.clone()), ("o".into(), array)]);
    let mut equations = vec![
        json!({"lhs": derivative("u"), "rhs": 0.0}),
        json!({"lhs": "o", "rhs": read("u")}),
    ];
    let row_start = equations.len();
    for i in 0..ROWS {
        let row = format!("r{i:04}");
        equations.push(json!({"lhs": derivative(&row), "rhs": read("o")}));
        variables.insert(row, state.clone());
    }
    equations.swap(row_start + 16, row_start + 17);
    let file = earthsci_ast::load_document(&json!({
        "esm": "1.1.0", "metadata": {"name": "Wide array cotangent"},
        "index_sets": {"x": {"kind": "interval", "size": 2}},
        "models": {"M": {"variables": variables, "equations": equations}}
    }))
    .unwrap();
    let sv = sysview(&file, None).unwrap();
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &ProductOptions::default()).unwrap();

    let sum = doc["models"][&io.model]["equations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|eq| eq["lhs"] == "_vbar_o")
        .map(|eq| &eq["rhs"])
        .expect("the cotangent of `o`");
    assert_eq!(sum["op"], "+");
    let terms = sum["args"].as_array().unwrap();
    assert_eq!(terms.len(), ROWS);
    assert!(terms.iter().all(|term| term["op"] != "+"));

    let inputs = HashMap::from([
        (format!("{}[1]", io.lam["r0015"]), 1e16),
        (format!("{}[1]", io.lam["r0017"]), -1e16),
        (format!("{}[1]", io.lam["r0016"]), 1.0),
    ]);
    let du = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    assert_eq!(
        du(&format!("{}[1]", io.vjp["u"])).to_bits(),
        1.0f64.to_bits()
    );
}

/// Each node's cotangent is formed once, so a product document grows with
/// the size of the right-hand side (each extra parameter adds one term to
/// `s`, each extra level one observed), never with the number of parameters
/// times the levels they reach.
#[test]
fn a_reverse_sweep_sized_by_the_right_hand_side() {
    let opts = ProductOptions::default();
    let sz = |d: Value| stable_json(&d).len() as f64;
    let build = |k: usize, f: &earthsci_ast::EsmFile| -> f64 {
        let sv = sysview(f, None).unwrap();
        match k {
            0 => sz(vjp_document_view(&sv, Wrt::Parameters, &opts).unwrap().0),
            1 => sz(jvp_document_view(&sv, Wrt::Parameters, &opts).unwrap().0),
            2 => sz(hvp_document_view(
                &sv,
                (Wrt::States, Wrt::Parameters),
                1,
                HvpForm::Contract,
                &opts,
            )
            .unwrap()
            .0),
            _ => sz(hvp_document_view(
                &sv,
                (Wrt::Time, Wrt::Parameters),
                1,
                HvpForm::Contract,
                &opts,
            )
            .unwrap()
            .0),
        }
    };
    let mut sizes: HashMap<(usize, usize), Vec<f64>> = HashMap::new();
    for n in [4, 16, 64] {
        for l in [4, 8] {
            let f = param_chain(n, l);
            sizes.insert((n, l), (0..4).map(|k| build(k, &f)).collect());
        }
    }
    for k in 0..4 {
        // bytes per extra parameter: one term of `s` and its cotangent's
        // read, the same at either chain length
        let slope = |l: usize| (sizes[&(64, l)][k] - sizes[&(16, l)][k]) / 48.0;
        assert!(slope(4) < 600.0, "build {k}: slope {}", slope(4));
        assert!(slope(8) <= 1.05 * slope(4) + 10.0, "build {k}");
        assert!(
            (sizes[&(16, 4)][k] - sizes[&(4, 4)][k]) / 12.0 <= 1.05 * slope(4) + 10.0,
            "build {k}"
        );
    }
    // each extra level adds a constant amount, whatever the number of
    // parameters
    for n in [4, 64] {
        let s: Vec<f64> = [4, 8, 16]
            .iter()
            .map(|&l| build(0, &param_chain(n, l)))
            .collect();
        assert!(s[2] - s[1] <= 1.05 * 2.0 * (s[1] - s[0]) + 100.0, "{s:?}");
    }
}

#[test]
fn sweep_preserves_structural_zeros() {
    let file = load("product_support");
    let sv = sysview(&file, None).unwrap();
    let opts = ProductOptions::default();
    let (doc, io) = jvp_document_view(&sv, Wrt::States, &opts).unwrap();
    let inputs = HashMap::from([(doc_cell(&io.v, "u[1]"), 1.0)]);
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    assert_eq!(val(&io.jvp["r"]), 0.0);
    assert_eq!(val(&io.jvp["s"]), 0.5);

    let (doc, io) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    let inputs = HashMap::from([(io.lam["s"].clone(), 1.0), (io.lam["r"].clone(), 1.0)]);
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    assert_eq!(val(&doc_cell(&io.vjp, "u[1]")), 0.5);
    assert_eq!(val(&doc_cell(&io.vjp, "u[2]")), 0.0);

    for form in [HvpForm::Contract, HvpForm::Symmetric] {
        let (doc, io) = hvp_document_view(&sv, SS, 1, form, &opts).unwrap();
        let inputs = HashMap::from([
            (io.mu[0]["s"].clone(), 1.0),
            (io.mu[0]["r"].clone(), 1.0),
            (doc_cell(&io.w[0], "u[1]"), 1.0),
            (doc_cell(&io.w[0], "u[2]"), 1.0),
            (doc_cell(&io.w[0], "v[2]"), 1.0),
        ]);
        let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
        assert_eq!(val(&doc_cell(&io.hvp, "u[1]")), -0.25);
        for c in ["u[2]", "v[1]", "v[2]"] {
            assert_eq!(val(&doc_cell(&io.hvp, c)), 0.0, "{c}");
        }
    }
}

/// `g = ifelse(u > 1, u, 0)`: at cell 1 the guard is inactive, and the
/// cotangent of `g[1]` is infinite (`sqrt` at zero). The guard's literal
/// zero holds over it (§9.1): every product is exactly zero there.
#[test]
fn folded_guard_is_zero_over_a_nonfinite_cotangent() {
    let file = load("product_support_folded");
    let sv = sysview(&file, None).unwrap();
    let opts = ProductOptions::default();
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    let inputs = HashMap::from([(io.lam["s"].clone(), 1.0), (io.lam["r"].clone(), 1.0)]);
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    assert_eq!(val(&doc_cell(&io.vjp, "u[1]")), 0.0);
    assert_eq!(val(&doc_cell(&io.vjp, "u[2]")), 4.0);

    let (doc, io) = jvp_document_view(&sv, Wrt::States, &opts).unwrap();
    let inputs = HashMap::from([
        (doc_cell(&io.v, "u[1]"), 1.0),
        (doc_cell(&io.v, "u[2]"), 1.0),
    ]);
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    assert_eq!(val(&io.jvp["s"]), 0.0);
    assert_eq!(val(&io.jvp["r"]), 4.0);

    for form in [HvpForm::Contract, HvpForm::Symmetric] {
        let (doc, io) = hvp_document_view(&sv, SS, 1, form, &opts).unwrap();
        let inputs = HashMap::from([
            (io.mu[0]["s"].clone(), 1.0),
            (io.mu[0]["r"].clone(), 1.0),
            (doc_cell(&io.w[0], "u[1]"), 1.0),
            (doc_cell(&io.w[0], "u[2]"), 1.0),
        ]);
        let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
        assert_eq!(val(&doc_cell(&io.hvp, "u[1]")), 0.0);
        assert_eq!(val(&doc_cell(&io.hvp, "u[2]")), 2.0);
    }
}

#[test]
fn inactive_coefficient_guards_zero_intermediate_tangents() {
    let file = load("product_guarded_tangent");
    let sv = sysview(&file, None).unwrap();
    let opts = ProductOptions::default();
    let (doc, io) = jvp_document_view(&sv, Wrt::States, &opts).unwrap();
    let inputs = HashMap::from([(io.v["u"].clone(), 1.0)]);
    for (u, want) in [(0.5, 0.0), (4.0, 0.5)] {
        let val = eval_product(&doc, &io.model, &json!({"u": u}), &inputs, None, 0.0);
        assert_eq!(val(&io.jvp["r"]), want);
    }
    for form in [HvpForm::Contract, HvpForm::Symmetric] {
        let (doc, io) = hvp_document_view(&sv, SS, 1, form, &opts).unwrap();
        let inputs = HashMap::from([(io.mu[0]["r"].clone(), 1.0), (io.w[0]["u"].clone(), 1.0)]);
        for (u, want) in [(0.5, 0.0), (4.0, 0.25)] {
            let val = eval_product(&doc, &io.model, &json!({"u": u}), &inputs, None, 0.0);
            assert_eq!(val(&io.hvp["v"]), want);
        }
    }
}

#[test]
fn vjp_keeps_shared_coefficient_conditions_inside_band_filters() {
    let file = load("product_filtered_condition");
    let sv = sysview(&file, None).unwrap();
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &ProductOptions::default()).unwrap();
    let inputs = (1..=3)
        .map(|i| (doc_cell(&io.lam, &format!("u[{i}]")), 1.0))
        .collect();
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    for (name, expected) in [("u", [0.0, 1.0, 0.0]), ("v", [0.0, 2.0, 0.0])] {
        let got = [1, 2, 3].map(|i| val(&doc_cell(&io.vjp, &format!("{name}[{i}]"))));
        assert_eq!(got, expected);
    }
}

#[test]
fn direct_jvp_only_counts_emitted_support_tests() {
    let file = load("product_support_guards");
    let sv = sysview(&file, Some("Direct")).unwrap();
    let (doc, _) = jvp_document_view(&sv, Wrt::States, &ProductOptions::default()).unwrap();
    let inline = ProductOptions {
        cse: false,
        ..ProductOptions::default()
    };
    let (expected, _) = jvp_document_view(&sv, Wrt::States, &inline).unwrap();
    assert_eq!(doc, expected);
}

#[test]
fn vjp_keeps_nested_support_tests_inline() {
    let file = load("product_support_guards");
    let sv = sysview(&file, Some("Nested")).unwrap();
    let (doc, _) = vjp_document_view(&sv, Wrt::States, &ProductOptions::default()).unwrap();
    let inline = ProductOptions {
        cse: false,
        ..ProductOptions::default()
    };
    let (expected, _) = vjp_document_view(&sv, Wrt::States, &inline).unwrap();
    assert_eq!(doc, expected);
}

#[test]
fn hoist_observed_keeps_its_public_fields() {
    let file = load("minmod_adv");
    let sv = sysview(&file, None).unwrap();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let Hoisted {
        obs,
        obs_eqs,
        axes,
        coefs,
    } = hoist_observed(&entries, &sv, 12).unwrap();
    let hoisted = Hoisted {
        obs,
        obs_eqs,
        axes,
        coefs,
    };
    assert!(!hoisted.obs.is_empty());
    assert_eq!(hoisted.obs_eqs.len(), hoisted.obs.len());
    assert_eq!(hoisted.coefs.len(), entries.len());
}

#[test]
fn hvp_hoisted_clamp_support() {
    let file = load("product_support_hoisted");
    let sv = sysview(&file, None).unwrap();
    for form in [HvpForm::Contract, HvpForm::Symmetric] {
        let (doc, io) = hvp_document_view(&sv, SS, 1, form, &ProductOptions::default()).unwrap();
        let inputs = HashMap::from([
            (doc_cell(&io.mu[0], "u[2]"), 1.0),
            (doc_cell(&io.mu[0], "v[1]"), f64::INFINITY),
            (doc_cell(&io.mu[0], "v[3]"), f64::INFINITY),
            (doc_cell(&io.w[0], "u[1]"), 1.0),
            (doc_cell(&io.w[0], "u[2]"), 1.0),
            (doc_cell(&io.w[0], "u[3]"), 1.0),
        ]);
        let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
        // Only cell 2 is inside the clamp. The Hessian column of v * o
        // along u is (2v, 2u + 2v) there.
        for (c, want) in [
            ("u[1]", 0.0),
            ("u[2]", 1.0),
            ("u[3]", 0.0),
            ("v[1]", 0.0),
            ("v[2]", 3.0),
            ("v[3]", 0.0),
        ] {
            assert_eq!(val(&doc_cell(&io.hvp, c)), want, "{c}");
        }
    }
}

#[test]
fn mixed_sweep_ignores_unrelated_second_axis_derivatives() {
    let mut version = earthsci_ast::SCHEMA_VERSION.split('.');
    let major = version.next().and_then(|n| n.parse::<u32>().ok());
    let minor = version.next().and_then(|n| n.parse::<u32>().ok());
    if (major, minor) < (Some(2), Some(6)) {
        return;
    }
    let file = load("product_mixed_gamma");
    let sv = sysview(&file, None).unwrap();
    let pair = (Wrt::States, Wrt::Parameters);
    let (doc, io) =
        hvp_document_view(&sv, pair, 1, HvpForm::Contract, &ProductOptions::default()).unwrap();
    let inputs = HashMap::from([(io.mu[0]["u"].clone(), 1.0), (io.w[0]["u"].clone(), 1.0)]);
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    assert_eq!(val(&io.hvp["p"]), 0.0);
}

#[test]
fn shifted_gather_reindexes_nested_operator_arguments() {
    let file = load("product_shifted_ref");
    let sv = sysview(&file, None).unwrap();
    let opts = ProductOptions {
        cse: false,
        ..Default::default()
    };
    let (doc, io) = vjp_document_view(&sv, Wrt::States, &opts).unwrap();
    let cells = ["u[1]", "u[2]", "u[3]"];
    let inputs = cells.iter().map(|c| (doc_cell(&io.lam, c), 1.0)).collect();
    let val = eval_product(&doc, &io.model, &json!({}), &inputs, None, 0.0);
    for (cell, expected) in cells.into_iter().zip([0.0, 12.0, 27.0]) {
        assert_eq!(val(&doc_cell(&io.vjp, cell)), expected, "{cell}");
    }
}

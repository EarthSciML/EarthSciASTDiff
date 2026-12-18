//! Recurrence groups (esm-spec §4.3.1.2): two or more observeds that read
//! one another through `index`, each read strictly earlier along one shared
//! axis or, acyclically, at the cell being written. The band calculus
//! carries a group through one transfer (a §4.3.1.2 group of transfer
//! recurrences, one block per member pair) and through tangent and adjoint
//! sweeps that are groups themselves (EarthSciASTDiff#119).
//!
//! The values come from documents run through EarthSciAST: the materialized
//! bands (the evaluation document), the tangent sweeps (`JvpEval`), the
//! adjoint sweeps (`VjpEval`) and central differences of the SOURCE, which
//! EarthSciAST evaluates as a group itself. A group is also checked against
//! the single §4.3.1.1 recurrence it reduces to by hand substitution.

use std::collections::{BTreeMap, HashMap};

use earthsci_ast::precision::Precision;
use earthsci_ast::{
    rhs_program_with_options, Compiler, EsmFile, ProblemOptions, RhsOptions, RhsProgram,
    SimulateError,
};
use earthsci_astdiff::points::{cellname, foreach_point, outside};
use earthsci_astdiff::{
    ctx_of, evaluation_document, jacobian_bands, jacobian_bands_view, jacobian_structure,
    jvp_document, recurrences, sysview, sysview_flat, vjp_document, ProductOptions, Wrt,
};
use serde_json::{json, Value};

mod common;
use common::docvals::{column_cells, doc_cell, doc_jacobian, doc_vjp, DocEval, Env};

fn o(op: &str, a: Vec<Value>) -> Value {
    json!({"op": op, "args": a})
}

fn ix(v: &str, a: Vec<Value>) -> Value {
    let mut args = vec![json!(v)];
    args.extend(a);
    o("index", args)
}

fn km1() -> Value {
    o("-", vec![json!("k"), json!(1)])
}

/// `name ~ faq over k ∈ lev of body`.
fn def(name: &str, body: Value) -> Value {
    json!({"lhs": name, "rhs": {"op": "faq", "args": [], "output_idx": ["k"],
                                "ranges": {"k": {"from": "lev"}}, "expr": body}})
}

/// `D(x)[i] ~ rhs[i]` over `lev`.
fn tendency(rhs: Value) -> Value {
    json!({"lhs": {"op": "D", "args": ["x"], "wrt": "t"},
           "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
                   "ranges": {"i": {"from": "lev"}}, "expr": rhs}})
}

/// One model `R` over a `lev` of `n` cells: state `x[lev]` and an observed
/// `[lev]` per name of `observed`.
fn model(n: i64, observed: &[&str], equations: Vec<Value>) -> Value {
    let mut vars = serde_json::Map::new();
    vars.insert(
        "x".into(),
        json!({"type": "unknown", "shape": ["lev"], "default": 0.5}),
    );
    vars.insert("c".into(), json!({"type": "parameter", "default": 0.4}));
    for v in observed {
        vars.insert((*v).into(), json!({"type": "unknown", "shape": ["lev"]}));
    }
    json!({"esm": "1.1.0", "metadata": {"name": "R"},
        "index_sets": {"lev": {"kind": "interval", "size": n}},
        "models": {"R": {"variables": vars, "equations": equations}}})
}

fn file(doc: &Value) -> earthsci_ast::EsmFile {
    earthsci_ast::load_document(doc).expect("the document loads")
}

/// Whether the installed earthsci-ast evaluates a recurrence group (its
/// simulation refuses one before it implemented §4.3.1.2); the value tests
/// need it for the source's central differences.
fn evaluates_groups() -> bool {
    let doc = model(
        3,
        &["a", "b"],
        vec![
            def(
                "a",
                o(
                    "ifelse",
                    vec![
                        o("<=", vec![json!("k"), json!(1)]),
                        json!(1.0),
                        ix("b", vec![km1()]),
                    ],
                ),
            ),
            def("b", ix("a", vec![json!("k")])),
            tendency(ix("a", vec![json!("i")])),
        ],
    );
    let opts = earthsci_ast::ProblemOptions {
        compiler: Some(earthsci_ast::Compiler::Interpreter),
        ..Default::default()
    };
    let ok = earthsci_ast::esm_problem(&file(&doc), (0.0, 1.0), opts)
        .ok()
        .and_then(|p| earthsci_ast::rhs_program(&p).ok())
        .is_some();
    if !ok {
        eprintln!("skipped: this earthsci-ast does not evaluate recurrence groups");
    }
    ok
}

/// A point: `x[k] = 0.3 + 0.17 k` (cells off any tie).
fn env(n: usize) -> Env {
    let xs: Vec<Value> = (1..=n).map(|k| json!(0.3 + 0.17 * k as f64)).collect();
    Env {
        states: HashMap::from([("x".to_string(), Value::Array(xs))]),
        params: HashMap::new(),
        t: 0.0,
    }
}

/// `J` from the evaluation document's band fields: the materialized bands,
/// through the group's transfer.
fn materialized(f: &earthsci_ast::EsmFile, env: &Env) -> BTreeMap<(String, String), f64> {
    let sv = sysview(f, None).unwrap();
    let ctx = ctx_of(&sv).unwrap();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let (doc, names) = evaluation_document(&sv, &entries, true, 12).unwrap();
    let ev = DocEval::new(&doc, "JacobianEval", env);
    let du = ev.call(&HashMap::new());
    let mut out = BTreeMap::new();
    for (k, en) in entries.iter().enumerate() {
        let field = du.block(&names[k]);
        let mut fshape = ctx.shapes.get(&en.u).cloned().unwrap_or_default();
        fshape.extend(en.band.contracted.iter().map(|c| c.2));
        foreach_point(&en.band, &mut |cell, cc, _, cidx| {
            if outside(ctx.shapes.get(&en.v), cidx) {
                return Ok(());
            }
            let (mut f, mut st) = (0usize, 1usize);
            for (i, n) in cell.iter().chain(cc).zip(&fshape) {
                f += (*i as usize - 1) * st;
                st *= *n as usize;
            }
            *out.entry((cellname(&en.u, cell), cellname(&en.v, cidx)))
                .or_default() += field[f];
            Ok(())
        })
        .unwrap();
    }
    out
}

/// Central differences of the source right-hand side over every state cell.
fn central(doc: &Value, env: &Env) -> BTreeMap<(String, String), f64> {
    let ev = DocEval::new(doc, "R", env);
    let f = file(doc);
    let sv = sysview(&f, None).unwrap();
    let cells = column_cells(&sv, Wrt::States, None).unwrap();
    let mut out = BTreeMap::new();
    for col in &cells {
        let h = 1e-6;
        let (v, idx) = common::docvals::split_cell(col);
        let x0 = env.states[v][idx[0] - 1].as_f64().unwrap();
        let up = ev.call(&HashMap::from([(col.clone(), x0 + h)]));
        let dn = ev.call(&HashMap::from([(col.clone(), x0 - h)]));
        for row in &cells {
            out.insert(
                (row.clone(), col.clone()),
                (up.at(row) - dn.at(row)) / (2.0 * h),
            );
        }
    }
    out
}

/// Every derivation of `J` agrees: the materialized bands and the tangent
/// sweeps with central differences of the source (zero off the pattern),
/// and the adjoint sweeps with the tangent ones (`⟨J v, λ⟩ = ⟨v, Jᵀ λ⟩`).
/// Returns the materialized `J`.
fn check_values(doc: &Value, n: usize) -> BTreeMap<(String, String), f64> {
    let env = env(n);
    let f = file(doc);
    let mat = materialized(&f, &env);
    let fd = central(doc, &env);
    for (k, d) in &fd {
        let m = mat.get(k).copied().unwrap_or(0.0);
        assert!(
            (m - d).abs() <= 1e-7 * (1.0 + d.abs()),
            "J{k:?}: materialized {m}, central difference {d}"
        );
    }
    let sweep = doc_jacobian(&f, None, Wrt::States, None, &env).unwrap();
    for (k, v) in &sweep {
        let m = mat.get(k).copied().unwrap_or(0.0);
        assert!(
            (m - v).abs() <= 1e-12 * (1.0 + v.abs()),
            "J{k:?}: materialized {m}, tangent sweep {v}"
        );
    }
    let sv = sysview(&f, None).unwrap();
    let cells = column_cells(&sv, Wrt::States, None).unwrap();
    let lam: HashMap<String, f64> = cells
        .iter()
        .enumerate()
        .map(|(n, c)| (c.clone(), (0.7 * n as f64 + 0.3).sin()))
        .collect();
    let v: HashMap<String, f64> = cells
        .iter()
        .enumerate()
        .map(|(n, c)| (c.clone(), (0.4 * n as f64 + 1.1).cos()))
        .collect();
    let vjp = doc_vjp(&f, None, Wrt::States, None, &env, &lam).unwrap();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let (jdoc, io) = jvp_document(&sv, &entries, Wrt::States, &ProductOptions::default()).unwrap();
    let ev = DocEval::new(&jdoc, &io.model, &env);
    let inputs = v.iter().map(|(c, x)| (doc_cell(&io.v, c), *x)).collect();
    let du = ev.call(&inputs);
    let jv_lam: f64 = cells
        .iter()
        .map(|r| du.at(&doc_cell(&io.jvp, r)) * lam[r])
        .sum();
    let v_jtl: f64 = cells.iter().map(|c| v[c] * vjp[c]).sum();
    assert!(
        (jv_lam - v_jtl).abs() <= 1e-12 * jv_lam.abs().max(1.0),
        "<Jv, λ> = {jv_lam}, <v, Jᵀλ> = {v_jtl}"
    );
    mat
}

/// The repro of EarthSciASTDiff#119: New Tiedtke's updraught cloud-top
/// index, a two-member group. `kt_t` reads `kt` one cell back and `kt` reads
/// `kt_t` at the cell being written; `trig` reads the state.
fn kta() -> Value {
    json!({
      "esm": "2.4.0", "metadata": {"name": "kta", "license": "MIT"},
      "metaparameters": {"NX": {"type": "integer", "default": 5}},
      "index_sets": {"x": {"kind": "interval", "size": "NX"}},
      "models": {"M": {
        "variables": {
          "u": {"type": "unknown", "units": "1", "default": 1.0, "shape": ["x"]},
          "w": {"type": "parameter", "units": "1", "default": 0.1, "shape": ["x"]},
          "kt0": {"type": "parameter", "units": "1", "default": 0.0},
          "r": {"type": "parameter", "units": "1/s", "default": 1.0},
          "trig": {"type": "unknown", "units": "1", "shape": ["x"]},
          "kt_t": {"type": "unknown", "units": "1", "shape": ["x"]},
          "kt": {"type": "unknown", "units": "1", "shape": ["x"]}
        },
        "equations": [
          {"lhs": "trig", "rhs": {"op": "faq", "output_idx": ["j"], "args": [], "ranges": {"j": {"from": "x"}}, "expr": {"op": "*", "args": [{"op": "index", "args": ["w", "j"]}, {"op": "index", "args": ["u", "j"]}]}}},
          {"lhs": "kt_t", "rhs": {"op": "faq", "output_idx": ["j"], "args": [], "ranges": {"j": {"from": "x"}}, "expr": {"op": "ifelse", "args": [{"op": "<=", "args": ["j", 1]}, 0.0, {"op": "ifelse", "args": [{"op": ">", "args": [{"op": "index", "args": ["trig", "j"]}, 0.0]}, 3.0, {"op": "index", "args": ["kt", {"op": "-", "args": ["j", 1]}]}]}]}}},
          {"lhs": "kt", "rhs": {"op": "faq", "output_idx": ["j"], "args": [], "ranges": {"j": {"from": "x"}}, "expr": {"op": "ifelse", "args": [{"op": "<=", "args": ["j", 1]}, "kt0", {"op": "index", "args": ["kt_t", "j"]}]}}},
          {"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": {"op": "faq", "output_idx": ["j"], "args": [], "ranges": {"j": {"from": "x"}}, "expr": {"op": "*", "args": ["r", {"op": "index", "args": ["kt", "j"]}, {"op": "index", "args": ["u", "j"]}]}}}
        ]
      }}
    })
}

#[test]
fn the_issue_repro_is_recognized_as_one_group() {
    let f = file(&kta());
    let sv = sysview(&f, None).unwrap();
    let ctx = ctx_of(&sv).unwrap();
    let obs = earthsci_astdiff::system::observed_defs(&sv).unwrap();
    let recs = recurrences(&sv, &obs, &ctx).unwrap();
    let names: Vec<&str> = recs.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["kt_t", "kt"]);
    for r in &recs {
        // `kt` reads `kt_t` at the cell being written: `kt_t` first
        assert_eq!(r.group, ["kt_t", "kt"]);
        assert_eq!(r.dim, 0);
    }
}

#[test]
fn the_issue_repro_plans() {
    let f = file(&kta());
    // the full bands, the structure-only bands and the evaluation document
    // (with the group's transfer in its `auxiliary`), where the band
    // calculus used to stop with "cyclic observed definition through M.kt"
    let entries = jacobian_bands(&f, None, Wrt::States).unwrap();
    assert!(entries.iter().all(|en| en.v == "u"));
    jacobian_structure(&f, None, Wrt::States).unwrap();
    // `kt_t` reads `trig` only in a branch condition: no band reaches the
    // state through the group, which is no transfer to emit
    let block = earthsci_astdiff::jacobian_block(&f, None, Wrt::States, false, 12).unwrap();
    assert!(block.get("auxiliary").is_none());
    if !evaluates_groups() {
        return;
    }
    // kt is piecewise constant in u away from trig's sign change: J is r·kt
    // on the diagonal and zero elsewhere
    let env = Env {
        states: HashMap::from([("u".to_string(), json!([1.0, 0.5, -0.25, 2.0, 0.75]))]),
        params: HashMap::new(),
        t: 0.0,
    };
    let mat = materialized(&f, &env);
    let jac = doc_jacobian(&f, None, Wrt::States, None, &env).unwrap();
    // kt = [kt0, 3, kt[2], 3, 3] = [0, 3, 3, 3, 3]: trig[3] < 0 carries kt[2]
    let cells = column_cells(&sysview(&f, None).unwrap(), Wrt::States, None).unwrap();
    for (k, cell) in cells.iter().enumerate() {
        let want = if k == 0 { 0.0 } else { 3.0 };
        let key = (cell.clone(), cell.clone());
        assert_eq!(mat.get(&key).copied().unwrap_or(0.0), want, "J{key:?}");
        assert_eq!(jac.get(&key).copied().unwrap_or(0.0), want, "J{key:?}");
    }
}

/// A two-member group whose step is nonlinear: `h` reads `g` one cell back,
/// `g` reads `h` at the cell being written.
fn smooth_group() -> Value {
    let k = json!("k");
    model(
        5,
        &["h", "g"],
        vec![
            def(
                "h",
                o(
                    "ifelse",
                    vec![
                        o("<=", vec![k.clone(), json!(1)]),
                        ix("x", vec![json!(1)]),
                        o(
                            "+",
                            vec![
                                o("*", vec![json!("c"), ix("g", vec![km1()])]),
                                ix("x", vec![k.clone()]),
                            ],
                        ),
                    ],
                ),
            ),
            def("g", step_g(ix("h", vec![k.clone()]))),
            tendency(o(
                "*",
                vec![ix("h", vec![json!("i")]), ix("g", vec![json!("i")])],
            )),
        ],
    )
}

/// `g`'s step from `h` at the cell being written: `sin(h) + 0.3·x[k]·h`.
fn step_g(h: Value) -> Value {
    o(
        "+",
        vec![
            o("sin", vec![h.clone()]),
            o("*", vec![json!(0.3), ix("x", vec![json!("k")]), h]),
        ],
    )
}

/// [`smooth_group`] with `h` substituted into `g` by hand: `g` is a single
/// §4.3.1.1 recurrence and `h` an ordinary observed of it.
fn smooth_single() -> Value {
    let k = json!("k");
    let h = |at: Value| {
        o(
            "ifelse",
            vec![
                o("<=", vec![at.clone(), json!(1)]),
                ix("x", vec![json!(1)]),
                o(
                    "+",
                    vec![
                        o(
                            "*",
                            vec![
                                json!("c"),
                                ix("g", vec![o("-", vec![at.clone(), json!(1)])]),
                            ],
                        ),
                        ix("x", vec![at]),
                    ],
                ),
            ],
        )
    };
    model(
        5,
        &["h", "g"],
        vec![
            def("h", h(k.clone())),
            def("g", step_g(h(k))),
            tendency(o(
                "*",
                vec![ix("h", vec![json!("i")]), ix("g", vec![json!("i")])],
            )),
        ],
    )
}

#[test]
fn a_group_matches_its_hand_substituted_single_recurrence() {
    let single = file(&smooth_single());
    let sv = sysview(&single, None).unwrap();
    let obs = earthsci_astdiff::system::observed_defs(&sv).unwrap();
    let recs = recurrences(&sv, &obs, &ctx_of(&sv).unwrap()).unwrap();
    assert_eq!(recs.len(), 1);
    assert!(recs[0].group.is_empty(), "the substituted form is no group");
    if !evaluates_groups() {
        return;
    }
    // the group's transfer: every member's block of each source member some
    // coefficient reads (both members read `x` directly)
    let block =
        earthsci_astdiff::jacobian_block(&file(&smooth_group()), None, Wrt::States, false, 12)
            .unwrap();
    let mut aux: Vec<&str> = block["auxiliary"]
        .as_array()
        .expect("the group's transfer")
        .iter()
        .map(|a| a["name"].as_str().unwrap())
        .collect();
    aux.sort_unstable();
    assert_eq!(aux, ["_tr_g_g", "_tr_g_h", "_tr_h_g", "_tr_h_h"]);
    let g = check_values(&smooth_group(), 5);
    let s = materialized(&single, &env(5));
    let keys: Vec<_> = g.keys().chain(s.keys()).collect();
    assert!(g.values().any(|v| *v != 0.0));
    for k in keys {
        let (a, b) = (
            g.get(k).copied().unwrap_or(0.0),
            s.get(k).copied().unwrap_or(0.0),
        );
        assert!(
            (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
            "J{k:?}: group {a}, single recurrence {b}"
        );
    }
}

/// esm-spec §4.3.1.2's own example: `a` and `b` each read both one cell
/// back, nonlinearly, so neither reduces to a single recurrence. Also the
/// case `a_coupled_pair_is_refused` (tests/recurrence.rs) refused before.
#[test]
fn a_genuinely_coupled_pair_has_values() {
    let k = json!("k");
    let step = |a: &str, b: &str, w: f64| {
        o(
            "ifelse",
            vec![
                o("<=", vec![k.clone(), json!(1)]),
                ix("x", vec![json!(1)]),
                o(
                    "+",
                    vec![
                        ix("x", vec![k.clone()]),
                        o("*", vec![json!(w), ix(a, vec![km1()]), ix(b, vec![km1()])]),
                        o("*", vec![json!("c"), ix(b, vec![km1()])]),
                    ],
                ),
            ],
        )
    };
    let doc = model(
        4,
        &["a", "b"],
        vec![
            def("a", step("a", "b", 0.5)),
            def("b", step("b", "a", -0.25)),
            tendency(o(
                "-",
                vec![ix("a", vec![json!("i")]), ix("b", vec![json!("i")])],
            )),
        ],
    );
    let f = file(&doc);
    jacobian_structure(&f, None, Wrt::States).unwrap();
    if evaluates_groups() {
        check_values(&doc, 4);
    }
}

/// A ring of `m` members: `v1[k]` reads `vm[k − 1]`, every other `vj[k]`
/// reads `v(j−1)[k]` at the cell being written (the shape of a scheme's
/// per-level step written member by member).
fn ring(m: usize) -> Value {
    let k = json!("k");
    let names: Vec<String> = (1..=m).map(|j| format!("v{j}")).collect();
    let mut eqs = Vec::new();
    eqs.push(def(
        "v1",
        o(
            "ifelse",
            vec![
                o("<=", vec![k.clone(), json!(1)]),
                ix("x", vec![json!(1)]),
                o(
                    "+",
                    vec![
                        ix("x", vec![k.clone()]),
                        o("*", vec![json!("c"), ix(&names[m - 1], vec![km1()])]),
                    ],
                ),
            ],
        ),
    ));
    for j in 1..m {
        eqs.push(def(
            &names[j],
            o(
                "tanh",
                vec![o(
                    "+",
                    vec![ix(&names[j - 1], vec![k.clone()]), json!(0.1 * j as f64)],
                )],
            ),
        ));
    }
    eqs.push(tendency(ix(&names[m - 1], vec![json!("i")])));
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    model(4, &refs, eqs)
}

#[test]
fn rings_of_any_length_plan() {
    for m in [2, 3, 10, 30, 70] {
        let doc = ring(m);
        let f = file(&doc);
        let sv = sysview(&f, None).unwrap();
        let obs = earthsci_astdiff::system::observed_defs(&sv).unwrap();
        let recs = recurrences(&sv, &obs, &ctx_of(&sv).unwrap()).unwrap();
        assert_eq!(recs.len(), m, "ring of {m}");
        // the within-cell order is the ring's, whatever the equation order
        let want: Vec<String> = (1..=m).map(|j| format!("v{j}")).collect();
        assert_eq!(recs[0].group, want);
        jacobian_bands(&f, None, Wrt::States).unwrap();
        jacobian_structure(&f, None, Wrt::States).unwrap();
        if m <= 3 && evaluates_groups() {
            check_values(&doc, 4);
        }
    }
}

/// A candidate whose same-cell reads close a cycle (`a` reads `b[k]`, `b`
/// reads `a[k]`, held together with an offset read) is refused naming the
/// group and §4.3.1.2, not as a cyclic observed or an inlining limit.
#[test]
fn a_same_cell_cycle_is_refused_naming_the_group() {
    let k = json!("k");
    let doc = model(
        4,
        &["a", "b"],
        vec![
            def(
                "a",
                o(
                    "ifelse",
                    vec![
                        o("<=", vec![k.clone(), json!(1)]),
                        ix("x", vec![json!(1)]),
                        o("+", vec![ix("b", vec![k.clone()]), ix("a", vec![km1()])]),
                    ],
                ),
            ),
            def("b", o("*", vec![json!(2.0), ix("a", vec![k.clone()])])),
            tendency(ix("a", vec![json!("i")])),
        ],
    );
    let e = jacobian_bands(&file(&doc), None, Wrt::States).unwrap_err();
    assert!(e.0.contains("§4.3.1.2") && e.0.contains("cycle"), "{}", e.0);
    assert!(e.0.contains("`a`") && e.0.contains("`b`"), "{}", e.0);
}

/// a[k] carries earlier values of b, and b[k] adds the state at k.
fn peer_group(a: Value) -> Value {
    model(
        4,
        &["a", "b"],
        vec![
            a,
            def(
                "b",
                o(
                    "+",
                    vec![ix("x", vec![json!("k")]), ix("a", vec![json!("k")])],
                ),
            ),
            tendency(ix("b", vec![json!("i")])),
        ],
    )
}

fn earlier_peer() -> Value {
    o(
        "ifelse",
        vec![
            o("<=", vec![json!("k"), json!(1)]),
            json!(0),
            ix("b", vec![km1()]),
        ],
    )
}

#[test]
fn a_member_with_only_an_inferred_shape_returns_an_error() {
    let mut doc = peer_group(def("a", earlier_peer()));
    doc["models"]["R"]["variables"]["a"]
        .as_object_mut()
        .unwrap()
        .remove("shape");
    let err =
        earthsci_astdiff::jacobian_block(&file(&doc), None, Wrt::States, false, 12).unwrap_err();
    assert!(
        err.0.contains("`a`") && err.0.contains("declared shape"),
        "{err}"
    );
}

#[test]
fn joined_peer_bands_are_refused() {
    let mut a = def("a", earlier_peer());
    a["rhs"]["ranges"]["j"] = json!([1, 2]);
    a["rhs"]["ranges"]["l"] = json!([1, 2]);
    a["rhs"]["join"] = json!([{"on": [["j", "l"]]}]);
    let mut doc = peer_group(a);
    doc["esm"] = json!("2.0.0");
    let f = file(&doc);
    let sv = sysview(&f, None).unwrap();
    let opts = ProductOptions::default();
    for err in [
        earthsci_astdiff::jacobian_block(&f, None, Wrt::States, false, 12).unwrap_err(),
        jvp_document(&sv, &[], Wrt::States, &opts).unwrap_err(),
        vjp_document(&sv, &[], Wrt::States, &opts).unwrap_err(),
    ] {
        assert!(
            err.0.contains("joined") && err.0.contains("recurrence"),
            "{err}"
        );
    }
}

#[test]
fn single_transfer_definition_refuses_group_members() {
    let f = file(&peer_group(def("a", earlier_peer())));
    let sv = sysview(&f, None).unwrap();
    let ctx = ctx_of(&sv).unwrap();
    let obs = earthsci_astdiff::system::observed_defs(&sv).unwrap();
    let recs = recurrences(&sv, &obs, &ctx).unwrap();
    // a's only carried band here is a lagged peer read.
    let err = earthsci_astdiff::transfer_definition(
        &recs[0],
        &obs,
        &recs,
        &ctx,
        "_tr_a",
        &Default::default(),
    )
    .unwrap_err();
    assert!(
        err.0.contains("group") && err.0.contains("auxiliary"),
        "{err}"
    );
}

#[test]
fn indexed_lhs_group_member_keeps_the_rhs_contraction_and_filter() {
    let mut a = def("a", earlier_peer());
    a["lhs"] = def("a", ix("a", vec![json!("k")]))["rhs"].clone();
    a["lhs"]["ranges"]["k"] = json!([1, 4]);
    a["lhs"]["ranges"]["j"] = json!([1, 2]);
    a["rhs"]["ranges"]["d"] = json!([1, 3]);
    a["rhs"]["filter"] = o("<", vec![json!("d"), json!(3)]);
    let doc = peer_group(a);
    jacobian_bands(&file(&doc), None, Wrt::States).unwrap();
    if evaluates_groups() {
        let j = check_values(&doc, 4);
        assert_eq!(j[&("x[2]".into(), "x[1]".into())], 2.0);
    }
}

#[test]
fn a_nested_affine_peer_subscript_is_recognized() {
    let nested = o("-", vec![km1(), json!(1)]);
    let scaled = o(
        "-",
        vec![
            o("-", vec![o("*", vec![json!(2), json!("k")]), json!("k")]),
            json!(2),
        ],
    );
    let evaluate = evaluates_groups();
    for (n, subscript) in [(3, nested.clone()), (4, nested), (4, scaled)] {
        let mut doc = peer_group(def(
            "a",
            o(
                "ifelse",
                vec![
                    o("<=", vec![json!("k"), json!(2)]),
                    json!(0),
                    ix("b", vec![subscript]),
                ],
            ),
        ));
        doc["index_sets"]["lev"]["size"] = json!(n);
        jacobian_bands(&file(&doc), None, Wrt::States).unwrap();
        if evaluate {
            let j = check_values(&doc, n);
            assert_eq!(j[&("x[3]".into(), "x[1]".into())], 1.0);
        }
    }
}

/// A six-cell group with its peer read guarded to the last three cells.
fn lag_three_group(pos: Value) -> Value {
    let mut doc = peer_group(def(
        "a",
        o(
            "ifelse",
            vec![
                o("<=", vec![json!("k"), json!(3)]),
                json!(0),
                ix("b", vec![pos]),
            ],
        ),
    ));
    doc["index_sets"]["lev"]["size"] = json!(6);
    doc
}

fn lag_three_with_cancellation(m: i64) -> Value {
    lag_three_group(o(
        "-",
        vec![
            o("-", vec![o("+", vec![json!("k"), json!(m)]), json!(m)]),
            json!(3),
        ],
    ))
}

#[test]
fn a_peer_subscript_that_can_round_is_refused() {
    let m = 1i64 << 53;
    jacobian_bands(
        &file(&lag_three_with_cancellation(m - 6)),
        None,
        Wrt::States,
    )
    .unwrap();
    let doc = lag_three_with_cancellation(m);
    if evaluates_groups() {
        let fd = central(&doc, &env(6));
        // 5 + 2^53 rounds down, so row 5 reads b[1] instead of b[2].
        assert!((fd[&("x[5]".into(), "x[1]".into())] - 1.0).abs() < 1e-7);
        assert_eq!(fd[&("x[5]".into(), "x[2]".into())], 0.0);
    }
    // An n-ary sum also rounds after its first addition.
    let nary = lag_three_group(o("+", vec![json!("k"), json!(m), json!(-m), json!(-3)]));
    for doc in [doc, nary] {
        let err = jacobian_bands(&file(&doc), None, Wrt::States).unwrap_err();
        assert!(
            err.0.contains("`a`")
                && err.0.contains("`b`")
                && err.0.contains("exact in f64")
                && err.0.contains("§4.3.1.2"),
            "{err}"
        );
    }
}

fn lag_three_with_inexact_offset(m: i64) -> Value {
    // ((k - M) - 1) + (M - 2) is exact for k in 1..=6, but removing
    // k from the subscript would compute -M - 1 in the extracted offset.
    lag_three_group(o(
        "+",
        vec![
            o("-", vec![o("-", vec![json!("k"), json!(m)]), json!(1)]),
            json!(m - 2),
        ],
    ))
}

#[test]
fn the_extracted_lag_must_also_be_exact() {
    let doc = lag_three_with_inexact_offset(1i64 << 53);
    let err = jacobian_bands(&file(&doc), None, Wrt::States).unwrap_err();
    assert!(err.0.contains("exact in f64"), "{err}");
}

#[test]
fn peer_subscripts_respect_float32_precision() {
    let doc = lag_three_with_cancellation(1i64 << 24);
    jacobian_bands(&file(&doc), None, Wrt::States).unwrap();

    let mut domain = doc.clone();
    domain["domain"] = json!({"element_type": "Float32"});
    let mut members = doc;
    for v in ["a", "b"] {
        members["models"]["R"]["variables"][v]["element_type"] = json!("Float32");
    }
    for doc in [domain, members] {
        let err = jacobian_bands(&file(&doc), None, Wrt::States).unwrap_err();
        assert!(err.0.contains("exact in f32"), "{err}");
    }
}

fn build_rhs(source: &EsmFile, precision: Precision) -> Result<RhsProgram, SimulateError> {
    rhs_program_with_options(
        source,
        (0.0, 1.0),
        ProblemOptions {
            compiler: Some(Compiler::Interpreter),
            ..Default::default()
        },
        RhsOptions {
            unspecified_evaluation: precision,
        },
    )
}

#[test]
fn peer_subscripts_respect_runtime_rhs_precision() {
    if !evaluates_groups() {
        return;
    }
    let mut doc = lag_three_with_cancellation(1i64 << 24);
    doc["esm"] = json!("2.4.0");
    let source = file(&doc);
    let float64 = build_rhs(&source, Precision::Float64).unwrap();
    // EarthSciAST 0.21 refuses the binary32 build outright, since its
    // subscript arithmetic passes 2^24; earlier releases build it and round.
    let float32 = match build_rhs(&source, Precision::Float32) {
        Ok(prog) => Some(prog),
        Err(e) if format!("{e:?}").contains("Float32Unsupported") => None,
        Err(e) => panic!("{e:?}"),
    };

    // Give b[1] and b[2] distinct values. In f32, 5 + 2^24 rounds down
    // and the original subscript at row 5 reads b[1]; in f64 it reads b[2].
    for (prog, expected) in [(Some(&float64), 1.0), (float32.as_ref(), 2.0)] {
        let Some(prog) = prog else { continue };
        let (mut u, aux) = prog.default_state();
        u.copy_from_slice(&[2.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let mut du = vec![0.0; u.len()];
        prog.eval_into(
            &u,
            &aux,
            &prog.parameter_vector(&HashMap::new()).unwrap(),
            0.0,
            &prog.default_forcing(),
            &mut du,
            &mut prog.new_workspace(),
        )
        .unwrap();
        assert_eq!(du[4], expected);
    }

    let view64 = sysview_flat(float64.flattened()).unwrap();
    jacobian_bands_view(&view64, Wrt::States, None).unwrap();
    if let Some(float32) = float32 {
        let view32 = sysview_flat(float32.flattened()).unwrap();
        let err = jacobian_bands_view(&view32, Wrt::States, None).unwrap_err();
        assert!(err.0.contains("exact in f32"), "{err}");
    }
}

#[test]
fn extracted_peer_lags_respect_runtime_rhs_precision() {
    if !evaluates_groups() {
        return;
    }
    let mut doc = lag_three_with_inexact_offset(1i64 << 24);
    doc["esm"] = json!("2.4.0");
    let source = file(&doc);

    let float64 = build_rhs(&source, Precision::Float64).unwrap();
    let view64 = sysview_flat(float64.flattened()).unwrap();
    jacobian_bands_view(&view64, Wrt::States, None).unwrap();

    let float32 = build_rhs(&source, Precision::Float32).unwrap();
    let view32 = sysview_flat(float32.flattened()).unwrap();
    let err = jacobian_bands_view(&view32, Wrt::States, None).unwrap_err();
    assert!(err.0.contains("exact in f32"), "{err}");
}

#[test]
fn overflowing_peer_lag_bounds_return_an_error_even_for_an_unused_group() {
    let mut a = def(
        "a",
        ix(
            "b",
            vec![o(
                "-",
                vec![json!("k"), o("+", vec![json!("d"), json!(i64::MAX - 1)])],
            )],
        ),
    );
    a["rhs"]["ranges"]["d"] = json!([1, 2]);
    let mut doc = peer_group(a);
    doc["models"]["R"]["equations"][2] = tendency(ix("x", vec![json!("i")]));
    let err = jacobian_bands(&file(&doc), None, Wrt::States).unwrap_err();
    assert!(
        err.0.contains("`a`")
            && err.0.contains("`b`")
            && err.0.contains("overflow")
            && err.0.contains("§4.3.1.2"),
        "{err}"
    );
}

fn symbolic_peer_group(lo: i64, plus: bool) -> Value {
    let pos = if plus {
        o("+", vec![json!("k"), o("-", vec![json!(0), json!("d")])])
    } else {
        o("-", vec![json!("k"), json!("d")])
    };
    peer_group(def(
        "a",
        json!({"op": "faq", "args": [], "output_idx": [],
            "ranges": {"d": [lo, 2]},
            "expr": o("ifelse", vec![
                o(">=", vec![pos.clone(), json!(1)]),
                ix("b", vec![pos]),
                json!(0)
            ])
        }),
    ))
}

#[test]
fn positive_symbolic_peer_lags_compile_and_evaluate() {
    let doc = symbolic_peer_group(1, true);
    jacobian_bands(&file(&doc), None, Wrt::States).unwrap();
    if evaluates_groups() {
        let j = check_values(&doc, 4);
        assert_eq!(j[&("x[2]".into(), "x[1]".into())], 1.0);
        assert_eq!(j[&("x[3]".into(), "x[1]".into())], 2.0);
    }
}

#[test]
fn a_symbolic_peer_lag_that_can_be_zero_is_refused_in_its_scope() {
    let mut doc = symbolic_peer_group(0, false);
    // A nested contraction's d shadows the outer d, which is positive.
    doc["models"]["R"]["equations"][0]["rhs"]["ranges"]["d"] = json!([1, 2]);
    let f = file(&doc);
    let sv = sysview(&f, None).unwrap();
    let obs = earthsci_astdiff::system::observed_defs(&sv).unwrap();
    let err = recurrences(&sv, &obs, &ctx_of(&sv).unwrap()).unwrap_err();
    assert!(
        err.0.contains("`a`")
            && err.0.contains("`b`")
            && err.0.contains("strictly earlier")
            && err.0.contains("§4.3.1.2"),
        "{err}"
    );
}

/// The second-order contraction (spec §4.4, §9.7) through a group: its
/// tangent and adjoint sweeps are groups too. `g = ∇_x μᵀ J(x) w`, both
/// forms, against central differences of `μᵀ J w` from the tangent sweeps.
#[test]
fn the_contraction_through_a_group_matches_central_differences() {
    use common::docvals::doc_hvp;
    use earthsci_astdiff::HvpForm;
    if !evaluates_groups() {
        return;
    }
    let doc = smooth_group();
    let f = file(&doc);
    let env = env(5);
    let sv = sysview(&f, None).unwrap();
    let cells = column_cells(&sv, Wrt::States, None).unwrap();
    let mu: HashMap<String, f64> = cells
        .iter()
        .enumerate()
        .map(|(n, c)| (c.clone(), (0.9 * n as f64 + 0.2).sin()))
        .collect();
    let w: HashMap<String, f64> = cells
        .iter()
        .enumerate()
        .map(|(n, c)| (c.clone(), (0.3 * n as f64 + 0.5).cos()))
        .collect();
    let entries = jacobian_bands_view(&sv, Wrt::States, None).unwrap();
    let (jdoc, io) = jvp_document(&sv, &entries, Wrt::States, &ProductOptions::default()).unwrap();
    let phi = |x: &HashMap<String, f64>| -> f64 {
        let ev = DocEval::new(&jdoc, &io.model, &env);
        let mut inp = x.clone();
        for (c, v) in &w {
            inp.insert(doc_cell(&io.v, c), *v);
        }
        let du = ev.call(&inp);
        mu.iter()
            .map(|(r, m)| m * du.at(&doc_cell(&io.jvp, r)))
            .sum::<f64>()
    };
    for form in [HvpForm::Contract, HvpForm::Symmetric] {
        let g = doc_hvp(
            &f,
            None,
            (Wrt::States, Wrt::States),
            None,
            &env,
            &[(mu.clone(), w.clone())],
            form,
        )
        .unwrap();
        let h = 1e-5;
        for c in &cells {
            let (v, idx) = common::docvals::split_cell(c);
            let x0 = env.states[v][idx[0] - 1].as_f64().unwrap();
            let fd = (phi(&HashMap::from([(c.clone(), x0 + h)]))
                - phi(&HashMap::from([(c.clone(), x0 - h)])))
                / (2.0 * h);
            let gv = g.get(c).copied().unwrap_or(0.0);
            assert!(
                (gv - fd).abs() <= 1e-7 * (1.0 + fd.abs()),
                "{form:?} g[{c}] = {gv}, central difference {fd}"
            );
        }
    }
}

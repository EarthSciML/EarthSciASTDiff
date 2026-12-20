use earthsci_astdiff::earthsci_ast::{
    esm_problem, load_document, rhs_program, rhs_program_with_options, Compiler, ProblemOptions,
};
use earthsci_astdiff::{
    evaluation_document, jacobian_bands, jacobian_bands_view, sysview_flat, Wrt,
};
use serde_json::json;

#[test]
fn fractional_power_jacobian_at_zero() {
    let file = load_document(&json!({
        "esm": "2.4.0",
        "metadata": {"name": "Fractional power at zero"},
        "models": {"M": {
            "variables": {"x": {"type": "unknown", "units": "1", "default": 0.0}},
            "equations": [{
                "lhs": {"op": "D", "args": ["x"], "wrt": "t"},
                "rhs": {"op": "^", "args": ["x", 1.5]}
            }]
        }}
    }))
    .unwrap();
    let authored = jacobian_bands(&file, None, Wrt::States).unwrap();
    let build = ProblemOptions {
        compiler: Some(Compiler::Interpreter),
        #[cfg(feature = "power-lowering")]
        passes: earthsci_astdiff::earthsci_ast::PassSwitches::new()
            .with("power_lowering", false)
            .unwrap(),
        ..Default::default()
    };
    let rhs = rhs_program_with_options(&file, (0.0, 1.0), build, Default::default()).unwrap();
    let view = sysview_flat(rhs.flattened()).unwrap();
    let entries = jacobian_bands_view(&view, Wrt::States, None).unwrap();
    assert_eq!(authored.len(), 1);
    assert_eq!(entries.len(), 1);
    let (doc, fields) = evaluation_document(&view, &entries, false, 12).unwrap();
    let eval = load_document(&doc).unwrap();
    let opts = ProblemOptions {
        compiler: Some(Compiler::Interpreter),
        ..Default::default()
    };
    let program = rhs_program(&esm_problem(&eval, (0.0, 1.0), opts).unwrap()).unwrap();
    let (x, aux) = program.default_state();
    let field = format!("JacobianEval.{}", fields[0]);
    let slot = program
        .state_layout()
        .iter()
        .find(|block| block.name == field)
        .unwrap()
        .flat_offset;
    let mut du = vec![0.0; x.len()];
    program
        .eval_into(
            &x,
            &aux,
            &program.parameter_vector(&Default::default()).unwrap(),
            0.0,
            &program.default_forcing(),
            &mut du,
            &mut program.new_workspace(),
        )
        .unwrap();
    assert_eq!(du[slot], 0.0);
}

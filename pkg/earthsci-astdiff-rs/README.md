# earthsci-astdiff (Rust)

Rust binding of [EarthSciASTDiff](../../README.md): analytical sparse
Jacobians for `.esm` models by rule-based differentiation of the expression
AST, against the [`earthsci-ast`](../earthsci-ast-rs) types. Implements
[`esm-jacobian-spec.md`](../../esm-jacobian-spec.md) §3 (derivative rules)
and §4 (band entries incl. `contracted` dimensions, template CSE, structure
classification, block-LU factorization plans), gated byte-for-byte by the
same goldens as the Julia reference and the Python binding
(`tests/goldens/*.bands.json`, `*.block.json`) and by the cross-runtime
value goldens (`*.jvals.json`, exact key set + 1e-10 relative).

Import EarthSciAST through `earthsci_astdiff::earthsci_ast` to use the exact
types accepted by the differentiation API. With just the re-export, use
`cargo update -p earthsci-ast --precise 0.21.1` to pin to 0.21.1 when needed.
If you also depend on EarthSciAST directly, align both versions in your
lockfile. For example, with a direct `earthsci-ast = "0.21"` dependency,
run `cargo update -p earthsci-ast@0.22.0 --precise 0.21.1` if your lockfile
already contains 0.22.0, substituting the versions in your lockfile as needed.
Verify that `cargo tree -i earthsci-ast` reports a single version.

```rust
use earthsci_astdiff::earthsci_ast;

let file = earthsci_ast::load_path("model.esm")?;
let entries = earthsci_astdiff::jacobian_bands(&file, None, Wrt::States)?;
let text = earthsci_astdiff::stable_json(
    &serde_json::Value::Array(entries.iter().map(serialize_band).collect()));
```

When choosing working precision through EarthSciAST's `rhs_program_with_options`,
differentiate the compiled RHS's flattened system. Its domain carries the resolved
precision for recurrence subscript checks and derived evaluation and product documents.
Use the same view for differentiation and document generation.
On EarthSciAST 0.22 and 0.23, disable power lowering when building the RHS for this
view. Differentiating a lowered expression such as `abs(x * sqrt(x))` can
give NaN at zero, where the derivative of the authored `x^1.5` is zero.
When you do not need to choose working precision externally, use
`earthsci_ast::flatten(&file)?` and pass a reference to that flattened system
to `sysview_flat` to keep the authored powers.

```rust
use earthsci_ast::{rhs_program_with_options, PassSwitches, ProblemOptions};

let rhs = rhs_program_with_options(
    &file,
    tspan,
    ProblemOptions {
        passes: PassSwitches::new().with("power_lowering", false)?,
        ..Default::default()
    },
    rhs_options,
)?;
let view = earthsci_astdiff::sysview_flat(rhs.flattened())?
    .with_data_sources(file.data_sources.as_ref());
let entries = earthsci_astdiff::jacobian_bands_view(&view, Wrt::States, None)?;
```

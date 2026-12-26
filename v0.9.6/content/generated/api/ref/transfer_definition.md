---
title: "transfer_definition"
description: "Stable function · Differentiate a model"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** function · **Topic:** [Differentiate a model](/generated/api/topics/differentiate)

| Julia | Python | Rust |
|---|---|---|
| `transfer_definition` | `transfer_definition` | `transfer_definition` |


**Note:** The transfer recurrence T = (I − G)⁻¹ a block's `auxiliary` field carries (spec §4.5).


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
transfer_definition(rec::Recurrence, obs, recs::Vector{Recurrence}, ctx::EarthSciASTDiff.Ctx, tname::String; scalars)
```

```julia
transfer_definition(rec::Recurrence, obs, recs, ctx, tname; scalars) -> ASTExpr
```

The transfer recurrence `T` of `rec` (esm-jacobian-spec.md §4.5): over the
frame plus one output index `j` on the axis, `T[o, k, j] = [k == j] +
Σ_{self bands} coef · T[o, k − lag, j]`, so `T[o, ·, ·] = (I − G)⁻¹` on each
line. Lower triangular on each line. `scalars` names the view's variables declared
without a shape that are not observed (an elementwise observed read at a cell
in the definition reads them unchanged).

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/76f64826a44ae5882a622903af4bbcf9c5add43e/pkg/EarthSciASTDiff.jl/src/recurrence.jl#L436)

</div>

<div class="api-tab" data-lang="python" data-label="Python">
<p class="api-tab-label">Python</p>

```python
transfer_definition(rec: Recurrence, obs: dict, recs: list[Recurrence], ctx, tname: str, scalars=frozenset())
```

The transfer recurrence `T` of `rec` (spec §4.5): over the frame
plus one output index `j` on the axis, `T[o, k, j] = [k == j] + Σ_{self bands} coef · T[o, k − lag, j]`, so `T[o, ·, ·] = (I − G)⁻¹`
on each line. Lower triangular on each line. `scalars` names the view's
variables declared without a shape that are not observed.

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/76f64826a44ae5882a622903af4bbcf9c5add43e/pkg/earthsci-astdiff-py/src/earthsci_astdiff/recurrence.py#L501)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub fn transfer_definition(rec: &Recurrence, obs: &HashMap<String, Expr>, recs: &[Recurrence], ctx: &Ctx, tname: &str, scalars: &HashSet<String>) -> Result<Expr, BandError>
```

The transfer recurrence `T` of `rec` (spec §4.5): over the frame plus one
output index `j` on the axis,

```text
T[o, k, j] = [k == j] + Σ_{self bands} coef · T[o, k − lag, j]
```

so `T[o, ·, ·] = (I − G)⁻¹` on each line: `∂V[o, k] / ∂(source at [o, j])`.
Lower triangular on each line (zero for `j > k`). `scalars` names the
view's variables declared without a shape that are not observed (an
elementwise observed read at a cell in the definition reads them
unchanged). For a recurrence group use `auxiliary`, which emits the
coupled transfer definitions.

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/76f64826a44ae5882a622903af4bbcf9c5add43e/pkg/earthsci-astdiff-rs/src/recurrence.rs#L1365) · [Rust docs](https://docs.rs/earthsci-astdiff/latest/earthsci_astdiff/recurrence/fn.transfer_definition.html)

</div>

</div>

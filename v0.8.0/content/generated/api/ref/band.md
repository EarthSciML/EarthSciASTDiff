---
title: "band"
description: "Stable type · Differentiate a model"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Differentiate a model](/generated/api/topics/differentiate)

| Julia | Python | Rust |
|---|---|---|
| `Band` | `Band` | `Band` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct Band
Band(rows::Vector{Tuple{Int64, Int64}}, ridx::Vector{Union{Int64, String}}, cidx::Vector{EarthSciAST.ASTExpr}, coef::Union{Nothing, EarthSciAST.ASTExpr}, contracted::Vector{Tuple{String, Int64, Int64}}, guard::Union{Nothing, EarthSciAST.ASTExpr}, join::Union{Nothing, Tuple{Vector{Any}, Vector{Pair{String, Any}}}})
Band(rows, ridx, cidx, coef, contracted, guard, join)
Band(rows, ridx, cidx, coef)
Band(rows, ridx, cidx, coef, contracted)
Band(rows, ridx, cidx, coef, contracted, guard)
```

```julia
Band
```

One structured block of `∂(rhs of the equation for u)/∂v`:

  - `rows::Vector{Tuple{Int,Int}}` — a rectangular region of `u`'s index
    space, per-dimension inclusive `(lo, hi)`. Empty for a scalar `u`.
  - `ridx::Vector{Union{String,Int}}` — per-dimension row index: a free index
    NAME ranging over `rows[k]`, or a constant Int for a singleton dimension.
  - `cidx::Vector{ASTExpr}` — `v`'s column index expressions, one per
    dimension of `v`, in terms of the row index names. Empty for scalar `v`.
  - `coef::Union{Nothing,ASTExpr}` — scalar ESM coefficient expression in
    terms of the row index names (plus parameters and other states);
    `nothing` for a structure-only band (`coefficients = false`,
    esm-jacobian-spec.md §2.1), which carries the pattern and no value.
  - `contracted::Vector{Tuple{String,Int,Int}}` — free CONTRACTED column
    dimensions `(name, lo, hi)`: when non-empty the band denotes, for every
    row cell AND every value of the contracted names over their inclusive
    ranges, an entry `J[row, cidx(row, contracted…)] += coef(row,
    contracted…)` — entries meeting at one column ACCUMULATE (this is how a
    `reduce: "+"` faq node's sum over a gathered column materializes).
    Empty for ordinary bands.
  - `guard::Union{Nothing,ASTExpr}` — an exact point predicate (the block's
    `where` field) over the row and contracted index names, literals and
    `const` gathers: a point contributes iff it holds. What a filtered faq
    node's non-rectangular window (`gk < gke`) leaves after its box is split
    at affine breakpoints; `nothing` for every rectangular band.

The band is the symbolic, portable analogue of the tree-walk's `_AccDesc`
state-read descriptors: `cidx` of the form `row ± const` is an affine stencil
offset, `cidx == ridx` is a diagonal (per-cell) coupling, and a `cidx`
referencing a contracted name is an indirect/contracted gather
(source–receptor matrices, regrid joins, `conn[]`-table stencils).

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/3f965de91c724ff18b444120b720b276b0c4e754/pkg/EarthSciASTDiff.jl/src/bands.jl#L4)

</div>

<div class="api-tab" data-lang="python" data-label="Python">
<p class="api-tab-label">Python</p>

```python
class Band
Band(rows: list[tuple[int, int]], ridx: list, cidx: list, coef: Expr | None, contracted: list[tuple[str, int, int]] = list(), guard: Expr | None = None, join: tuple | None = None)
```

One structured block of ∂(rhs of the equation for u)/∂v — see the
Julia reference docstring and esm-jacobian-spec.md §4. `contracted`
holds free contracted column dimensions `(name, lo, hi)`; `guard` is
an exact point predicate (the entry's `where` field) over the row and
contracted index names — what a filtered faq node's non-rectangular
window leaves after its box is split at affine breakpoints — or `None`
for every rectangular band. Rebuild with `dataclasses.replace` so
the guard travels.

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/3f965de91c724ff18b444120b720b276b0c4e754/pkg/earthsci-astdiff-py/src/earthsci_astdiff/bands.py#L26)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct Band {
    pub rows: Vec<(i64, i64)>,
    pub ridx: Vec<RIdx>,
    pub cidx: Vec<Expr>,
    pub coef: Expr,
    pub contracted: Vec<(String, i64, i64)>,
    pub guard: Option<Expr>,
    pub join: Option<BandJoin>,
}
```

One rectangular region of a Jacobian block: the rows it covers
(`rows`, 1-based inclusive ranges, named by `ridx`), the column-index
expressions (`cidx`) and the coefficient expression (`coef`). `contracted`
lists extra column dimensions that accumulate (summed) at assembly.
`guard` is an exact point predicate (the entry's `where` field) over the
row and contracted index names, literals and `const` gathers: a point
contributes iff it holds. What a filtered faq node's non-rectangular
window (`gk < gke`) leaves after its box is split at affine breakpoints;
`None` for every rectangular band.

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/3f965de91c724ff18b444120b720b276b0c4e754/pkg/earthsci-astdiff-rs/src/bands.rs#L34) · [Rust docs](https://docs.rs/earthsci-astdiff/latest/earthsci_astdiff/bands/struct.Band.html)

</div>

</div>

"""
    EarthSciASTDiff

Symbolic differentiation of EarthSciAST (`.esm`) models by AST substitution.

Computes the analytical Jacobian of an ESM model's ODE right-hand side with
respect to its state variables (`wrt = :states`), its parameters
(`wrt = :parameters`, array-valued ones cell by cell), its forcing buffers
(`wrt = :forcing`, the cells of the live data buffers, record axis included)
or time (`wrt = :time`), as a list of structured **bands** ([`Band`](@ref)):
each band is a rectangular region of the equation's index space, symbolic
column-index expressions, and a scalar ESM coefficient expression. The band
list is itself serializable as an ESM-document block (the draft `"jacobians"`
top-level block, see `esm-jacobian-spec.md` at the repository root), so any
language binding that can evaluate ESM expressions can evaluate the Jacobian.

Layered API, lowest to highest:

  - [`dscalar`](@ref)              — derivative of one scalar expression w.r.t. a site
  - [`simplify_branches`](@ref)    — `ifelse`-aware simplification (swell control);
                                     [`cse_templates`](@ref) (emitted block) and
                                     [`hoist_observed`](@ref) (evaluation model)
                                     are the two CSE halves
  - [`jacobian_bands`](@ref)       — all bands of a model / flattened system
  - [`jacobian_document`](@ref)    — original document + serialized `"jacobians"` block
  - [`jacobian_pattern`](@ref)     — structural sparsity pattern (`SparseMatrixCSC{Bool}`)
  - [`detect_structure`](@ref)     — `:block_diagonal` / `:banded` / `:general`
                                     (`:column_block` given a `column_axis`,
                                     `:cell_block` given `cell_axes`)
  - [`plan_factorization`](@ref)   — symbolic factorization info (general interface;
                                     per-cell block LU is the first implementation)
  - [`evaluation_document`](@ref)  — the band fields of `J` as an ESM document
                                     an unmodified EarthSciAST evaluator runs
  - [`extended_bands`](@ref)       — the extended system through causal recurrences
                                     ([`recurrences`](@ref), spec §4.5)
  - [`jacobian_bands2`](@ref)      — second-order bands for an axis pair
                                     (Rosenbrock adjoints; never a tensor)
  - [`jvp_document`](@ref)         — `J v`, and [`vjp_document`](@ref) / [`hvp_document`](@ref)
                                     `Jᵀ λ` and the §4.4 contraction, as ESM documents
                                     an unmodified EarthSciAST evaluator runs (spec §9)
  - [`scatter_plan`](@ref)         — checked band-field → storage map (lane blocks,
                                     sparse lane blocks, column bands, CSR);
                                     [`bind_plan`](@ref) checks it against a source

This package evaluates nothing: every value (`J`, `J v`, `Jᵀ λ`, the
second-order contraction) comes from running one of its documents through
EarthSciAST, and executing a scatter plan is the consumer's work.

Differentiation runs on the lowered expression tree EarthSciAST builds, with
operator references (`apply_operator`) kept as references: each definition
is differentiated once into derived definitions and its bands composed at
every use (operator_refs.jl), never expanded. Sparsity is **structural**
(variable occurrence), never a numeric probe: `ifelse`/`min`/`max` branches
are unioned, so the pattern is point-independent and solver preparations can
be reused.
"""
module EarthSciASTDiff

using EarthSciAST
using EarthSciAST: ASTExpr, NumExpr, IntExpr, VarExpr, OpExpr, IndexSetRef,
    canonical_json, simplify, map_children, expression_from_json
using SparseArrays
using OrderedCollections: OrderedDict
using JSON3
using SHA: sha256

export Site, dscalar, simplify_branches,
    Band, JacEntry, bands, jacobian_bands, forcing_names, jacobian_columns,
    SysView, sysview, expanded_model, inlinable_observed,
    jacobian_document, parse_jacobian_block, parse_jacobian_blocks, stable_json,
    cse_templates, expand_templates, hoist_observed,
    jacobian_pattern, evaluation_document,
    JacEntry2, jacobian_bands2, col_idx, col2_idx,
    Recurrence, ExtendedBands, recurrences, extended_bands, transfer_definition,
    jvp_document, vjp_document, hvp_document,
    detect_structure, column_lines, cell_blocks, jac_prototype,
    FactorizationPlan, BlockDiagonalPlan, ColumnBlockPlan, CellBlockPlan, plan_factorization,
    serialize_plan, lu_fill,
    StorageLayout, LaneBlocks, LaneSparseBlocks, ColumnBanded, Csr,
    ScatterPlan, scatter_plan, serialize_scatter_plan,
    BoundScatter, bind_plan, scatter_targets

include("expr_helpers.jl")   # literal/constructor helpers, Site, occurrence
include("hashcons.jl")       # structural interning (size-independent equality)
include("simplify_branches.jl") # ifelse-aware simplification (swell control)
include("cse.jl")            # hash-consed template extraction (swell control)
include("scalar_rules.jl")   # dscalar: the per-op derivative table
include("loop_names.jl")     # loop symbols renamed apart from declared names and parameters
include("inline.jl")         # observed inlining, index-of-makearray lowering
include("bands.jl")          # Band + the array-level band calculus
include("reductions.jl")     # filters, max/min/* reductions, one-hot index reads
include("clip.jl")           # static region clipping + band re-merging
include("operator_refs.jl")  # operator references: derived definitions, composition
include("captures.jl")       # references whose arguments name an index of the definition
include("system.jl")         # SysView over Model / FlattenedSystem, expansion
include("elementwise.jl")    # scalar definitions applied to whole arrays
include("recurrence.jl")     # causal recurrences: extended system, transfer, sweeps
include("companions.jl")     # time companions: d/dt of each moving observed, named once
include("jacobian.jl")       # jacobian_bands driver
include("fold.jl")           # unread contracted indices summed into the coefficient
include("coalesce.jl")       # structure-only pieces coalesced through a recurrence
include("steps.jl")          # named steps: bands composed through the observed graph
include("eval_cse.jl")       # evaluation-model CSE (hoisted observed buffers)
include("emit.jl")           # "jacobians" document block: emit / parse / goldens
include("scans.jl")          # exclusion products read from prefix and suffix scans (§3.5.1)
include("assemble.jl")       # structural pattern over the source layout
include("structure.jl")      # structure detection + jac_prototype
include("factorization.jl")  # factorization-info interface + block-diagonal plan
include("second_order.jl")   # second-order bands (§4.4)
include("products.jl")       # product documents: Jv, Jᵀλ, hvp as ESM documents (§9)
include("stencil_nodes.jl")  # the scalar definitions a stencil shares between cells, as arrays (§3.6)
include("sum_terms.jl")      # the terms of a sum that read a column, as an array (§9.3)
include("adjoint_refs.jl")   # use nodes and adjoint definitions of the reverse sweep (§3.6, §9.3)
include("scatter.jl")        # scatter plans: band fields → consumer storage layouts

end # module

using Test
using EarthSciASTDiff
using EarthSciAST
using EarthSciAST: ASTExpr, NumExpr, IntExpr, VarExpr, OpExpr
using ForwardDiff
using SparseArrays
using LinearAlgebra

# conformance.yml pins one EarthSciAST release per job and sets this; the
# test sandbox Pkg.test builds is a separate resolve, so check it kept the pin.
if !isempty(get(ENV, "EARTHSCI_AST_VERSION", ""))
    want = VersionNumber(ENV["EARTHSCI_AST_VERSION"])
    got = pkgversion(EarthSciAST)
    got == want || error("the tests loaded EarthSciAST $got, but CI pinned $want")
end

const FIXTURES = joinpath(@__DIR__, "fixtures")
fixture(name) = EarthSciAST.load_path(joinpath(FIXTURES, name))

# EarthSciAST's tree-walk right-hand side of `input` as `(f!, u0, p, tspan,
# var_map)` (EarthSciAST `main` removed the `build_evaluator` alias these
# tests were written against).
tw_build(input; kw...) = EarthSciASTDiff._tree_walk_build(input; kw...)

include("docvals.jl")

# EarthSciAST before 0.16 refuses to build a setup variable that reads
# something moving with a state through a chain (fixed by EarthSciAST#819,
# released in 0.16.0), which the documents built from these fixtures carry:
# on 0.15 the tests that build them skip.
const ESAST_SETUP_GEOMETRY = pkgversion(EarthSciAST) >= v"0.16"
# the second-order (fixture, axis pair)s whose documents need it
const SETUP_GEOMETRY_PAIRS = (
    ("forcing_bracket", (:time, :parameters)),
    ("tgrad_named_steps", (:time, :parameters)),
    ("tgrad_data_fixed", (:states, :parameters)),
    ("tgrad_data_fixed", (:time, :parameters)),
)
needs_setup_geometry(name, wrt) = !ESAST_SETUP_GEOMETRY && (name, wrt) in SETUP_GEOMETRY_PAIRS

# The native compiler declines a model whose coefficients carry a filtered or
# non-`+` faq node (`compiler_refused_rule`); the interpreter evaluates them.
_hkw(name) = name in ("filtered_scan", "semiring_reduce") ?
    (compiler = :interpreter,) : NamedTuple()

# ForwardDiff oracle: dense Jacobian of the tree-walk RHS w.r.t. states.
function ad_jacobian(f!, u, p, t)
    du = similar(u)
    return sparse(ForwardDiff.jacobian((du, u) -> f!(du, u, p, t), du, u))
end

@testset verbose = true "EarthSciASTDiff" begin
    for file in (
            "faq_tag_test.jl",
            "scalar_rules_test.jl",
            "cse_test.jl",
            "hashcons_test.jl",
            "clip_test.jl",
            "inline_test.jl",
            "eval_cse_test.jl",
            "evaldoc_test.jl",
            "flat_evaldoc_test.jl",
            "data_fed_test.jl",
            "contracted_test.jl",
            "oracle_test.jl",
            "prune_test.jl",
            "observed_test.jl",
            "contracting_observed_test.jl",
            "reductions_test.jl",
            "roundtrip_test.jl",
            "structure_only_test.jl",
            "time_test.jl",
            "elementwise_aligned_test.jl",
            "forcing_test.jl",
            "second_order_test.jl",
            "products_test.jl",
            "recurrence_test.jl",
            "structure_test.jl",
            "factorization_test.jl",
            "cell_block_test.jl",
            "scatter_test.jl",
            "source_layout_test.jl",
            "operator_refs_test.jl",
            "steps_test.jl",
            "canonical_offsets_test.jl",
            "join_test.jl",
            "makearray_of_reads_test.jl",
            "guarded_quotient_test.jl",
            "zero_power_test.jl",
            "array_ifelse_test.jl",
            "gated_column_test.jl",
            "special_functions_test.jl",
            "index_sum_walk_test.jl",
            "singleton_output_idx_test.jl",
        )
        @testset "$file" begin
            include(file)
        end
    end
end

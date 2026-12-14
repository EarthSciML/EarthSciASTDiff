# The structure-only option "canonical offsets" (esm-jacobian-spec.md §2.1):
# column indices composed through a chain of observed stencils are written
# one way, so composites reading the same cells merge. The points are the
# default's.

using EarthSciASTDiff: serialize_band, stable_json

# u' = b[i+1] + b[i-1], b = a[i+1] + a[i-1], a = u[i+1] + u[i-1]: three
# levels of a centred stencil, each column offset reached by several chains,
# spelled differently by each (`(i + 1) - 1`, `(i - 1) + 1`, ...).
function _offsets_chain()
    ix(a, o) = Dict("op" => "index", "args" => Any[a, Dict("op" => o, "args" => Any["i", 1])])
    faq(lo, hi, a) = Dict(
        "op" => "faq", "output_idx" => ["i"], "args" => Any[],
        "ranges" => Dict("i" => [lo, hi]),
        "expr" => Dict("op" => "+", "args" => Any[ix(a, "+"), ix(a, "-")])
    )
    d = Dict(
        "esm" => "1.1.0", "metadata" => Dict("name" => "composed_offsets"),
        "index_sets" => Dict("x" => Dict("kind" => "interval", "size" => 10)),
        "models" => Dict(
            "M" => Dict(
                "variables" => Dict(
                    "u" => Dict("type" => "unknown", "shape" => ["x"], "default" => fill(0.1, 10)),
                    "a" => Dict("type" => "unknown", "shape" => ["x"]),
                    "b" => Dict("type" => "unknown", "shape" => ["x"])
                ),
                "equations" => Any[
                    Dict("lhs" => "a", "rhs" => faq(2, 9, "u")),
                    Dict("lhs" => "b", "rhs" => faq(3, 8, "a")),
                    Dict(
                        "lhs" => Dict("op" => "D", "args" => ["u"], "wrt" => "t"),
                        "rhs" => faq(4, 7, "b")
                    ),
                ]
            )
        )
    )
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end

function _offsets_points(entries)
    out = Set{Tuple{String, Vector{Int}, Vector{Int}}}()
    for en in entries
        EarthSciASTDiff._foreach_point(en.band) do cell, _, ci
            push!(out, ("$(en.u)/$(en.v)", collect(Int, cell), collect(Int, ci)))
        end
    end
    return out
end

_offsets_cidx(entries) = Set(stable_json(serialize_band(en)["col_idx"]) for en in entries)

@testset "canonical offsets: composites merge, points unchanged" begin
    sv = sysview(_offsets_chain(), "M")
    plain = jacobian_bands(sv; coefficients = false)
    canon = jacobian_bands(sv; coefficients = false, canonical_offsets = true)
    @test _offsets_points(canon) == _offsets_points(plain)
    # u reads itself at offsets -3, -1, +1, +3 through the chain
    @test Set(c[1] - r[1] for (_, r, c) in _offsets_points(canon)) == Set([-3, -1, 1, 3])
    @test length(canon) < length(plain)
    # one column index per offset, each written `x + k` or `x - k`
    written = _offsets_cidx(canon)
    @test length(written) == 4
    for w in written
        e = EarthSciASTDiff.JSON3.read(w)[1]
        @test e["op"] in ("+", "-") && e["args"][1] isa AbstractString && e["args"][2] > 0
    end
    # the default is unchanged after a call with the option
    again = jacobian_bands(sv; coefficients = false)
    @test _offsets_cidx(again) == _offsets_cidx(plain) && length(again) == length(plain)
    # an option of the structure-only mode only
    @test_throws ArgumentError jacobian_bands(sv; canonical_offsets = true)
end

@testset "canonical offsets: _canon_index" begin
    box = Dict("i" => (1, 10))
    ci(e) = EarthSciASTDiff._canon_index(e, box)
    V, I = EarthSciASTDiff.VarExpr, EarthSciASTDiff.IntExpr
    o(op, a...) = EarthSciASTDiff.op(op, a...)
    same(a, b) = EarthSciASTDiff.skey(a) == EarthSciASTDiff.skey(b)
    @test same(ci(o("-", o("+", o("+", V("i"), I(1)), I(1)), I(1))), o("+", V("i"), I(1)))
    @test same(ci(o("+", o("-", V("i"), I(1)), I(1))), V("i"))
    @test same(ci(o("+", V("i"), I(-2))), o("-", V("i"), I(2)))
    @test same(ci(o("-", o("-", V("i"), I(1)), I(2))), o("-", V("i"), I(3)))
    # already canonical: the same object
    e = o("+", V("i"), I(2))
    @test ci(e) === e
    # not x + k in one name: unchanged
    for e in (V("i"), I(3), o("+", V("i"), V("j")), o("*", I(2), V("i")), o("-", I(1), V("i")))
        @test ci(e) === e
    end
end

@testset "canonical offsets: common merge and point evaluation" begin
    file = EarthSciAST.load_string(read(joinpath(@__DIR__, "../../../tests/support/canonical_offsets.esm"), String))
    for model in ("mixed", "lossy", "fractional", "operators")
        sv = sysview(file, model)
        canon = jacobian_bands(sv; coefficients = false, canonical_offsets = true)
        plain = jacobian_bands(sv; coefficients = false)
        fresh = jacobian_bands(sysview(file, model); coefficients = false)
        @test _offsets_cidx(plain) == _offsets_cidx(fresh)
        @test length(plain) == length(fresh)
        @test _offsets_points(canon) == _offsets_points(plain)
        if model in ("mixed", "operators")
            @test length(canon) == length(plain) == 1
            @test _offsets_cidx(canon) != _offsets_cidx(plain)
        elseif model == "lossy"
            @test ("u/u", [3], [4]) in _offsets_points(plain)
            @test _offsets_cidx(canon) == _offsets_cidx(plain)
        else
            @test ("u/u", [1], [2]) in _offsets_points(plain)
        end
    end
end

@testset "canonical offsets: recurrence points" begin
    file = EarthSciAST.load_path(joinpath(@__DIR__, "../../../tests/valid/recurrence_sweep.esm"))
    sv = sysview(file, "RecurrenceSweep")
    canon = jacobian_bands(sv; coefficients = false, canonical_offsets = true)
    plain = jacobian_bands(sv; coefficients = false)
    @test _offsets_points(canon) == _offsets_points(plain)
end

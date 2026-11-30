# An array-level `ifelse` with a scalar condition around a discretized
# operator (issue #89, spec §3.5): each branch bands as itself, a `makearray`
# branch included, and its coefficients are gated by the condition. The
# shared fixture's goldens are byte-compared with the others (roundtrip,
# evaluation document, structure-only, products); here the values agree with
# ForwardDiff with either branch taken by each equation, and the condition's
# reads are structural only.

const _AI_PATH = joinpath(@__DIR__, "..", "..", "..", "tests", "valid", "array_ifelse.esm")

# array_ifelse with the parameter defaults in `defaults` replaced.
function _ai_variant(defaults)
    d = EarthSciASTDiff.JSON3.read(read(_AI_PATH, String), Dict{String, Any})
    vars = d["models"]["Col"]["variables"]
    for (k, v) in defaults
        vars[k]["default"] = v
    end
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end

@testset "array-level ifelse: branches band as themselves, gated" begin
    file = EarthSciAST.load_path(_AI_PATH)
    entries = jacobian_bands(sysview(file, "Col"))
    # the condition `temp[1] > thr` carries no derivative: no (s, temp) entry
    @test unique((en.u, en.v) for en in entries) == [("temp", "temp"), ("s", "s")]
    @test all(en -> occursin("ifelse", EarthSciASTDiff.skey(en.band.coef)), entries)
    # but its read is structural (spec §2.1): the column temp[1] of every row of s
    so = jacobian_bands(sysview(file, "Col"); coefficients = false)
    @test Set((en.u, en.v) for en in so) == Set([("temp", "temp"), ("s", "s"), ("s", "temp")])
    # each equation's condition true and false
    for (mask, thr) in ((1.0, 2.0), (0.0, 2.0), (1.0, 0.0), (0.0, 0.0))
        f = _ai_variant(Dict("ice_mask" => mask, "thr" => thr))
        f!, u0, p, _, _ = tw_build(f)
        for _ in 1:2
            u = 0.3 .+ rand(length(u0))
            res = doc_jacobian(f; u = u, p = p)
            @test all(isfinite, nonzeros(res.J))
            @test maximum(abs.(Matrix(res.J) .- Matrix(ad_jacobian(f!, u, p, 0.0)))) ≤ 1.0e-14
        end
    end
    # an array-valued condition is elementwise: read per cell (pushed index)
    # where its branches allow it, refused where a branch holds a makearray
    d = EarthSciASTDiff.JSON3.read(read(_AI_PATH, String), Dict{String, Any})
    d["models"]["Col"]["equations"][1]["rhs"]["args"][1]["args"][1] = "s"
    @test_throws EarthSciASTDiff.BandError jacobian_bands(
        sysview(EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d)), "Col")
    )
end

# array_ifelse_cells (spec §3.5): an `ifelse` at array level read per cell,
# broadcast, or branch by branch, its values those of the source.
const _AIC_PATH = joinpath(@__DIR__, "..", "..", "..", "tests", "valid", "array_ifelse_cells.esm")

@testset "array-level ifelse: per cell, broadcast, or branch by branch" begin
    file = EarthSciAST.load_path(_AIC_PATH)
    entries = jacobian_bands(sysview(file, "Col"))
    key(en) = (en.u, en.v)
    @test Set(key.(entries)) == Set(
        [
            ("c", "c"), ("c", "x"), ("x", "x"), ("u", "u"), ("u", "w"), ("w", "u"),
            ("w", "w"), ("s", "s"), ("s", "temp"), ("temp", "temp"), ("temp", "x"),
        ]
    )
    # a scalar-valued ifelse broadcasts: the scalar state `x` is read as
    # itself in every row of `c` (no identity column `[_r1]`)
    cx = only(en for en in entries if key(en) == ("c", "x"))
    @test isempty(EarthSciASTDiff.serialize_band(cx)["col_idx"])
    # `u`'s ifelse is read per cell: one band per column, the scalar rule's
    # coefficient at the cell
    @test count(en -> en.u == "u", entries) == 2
    # the scalar read `temp[1]` of the else-branch of `s`'s ifelse is read
    # as written: column `temp[1]` in every row
    st = only(en for en in entries if key(en) == ("s", "temp"))
    @test EarthSciASTDiff.serialize_band(st)["col_idx"] == [1]
    # each condition true and false
    for (m, thr, t0) in ((1.0, 0.0, -1.0), (0.0, 2.0, 1.0), (1.0, 2.0, 1.0), (0.0, 0.0, -1.0))
        d = EarthSciASTDiff.JSON3.read(read(_AIC_PATH, String), Dict{String, Any})
        vars = d["models"]["Col"]["variables"]
        vars["m"]["default"] = m; vars["thr"]["default"] = thr; vars["t0"]["default"] = t0
        f = EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
        f!, u0, p, _, _ = tw_build(f)
        for _ in 1:2
            u = 0.3 .+ rand(length(u0))
            res = doc_jacobian(f; u = u, p = p)
            @test all(isfinite, nonzeros(res.J))
            @test maximum(abs.(Matrix(res.J) .- Matrix(ad_jacobian(f!, u, p, 0.0)))) ≤ 1.0e-13
        end
    end
end

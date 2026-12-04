# A `faq` output index may be the singleton literal `1` (esm-spec §4.3.1): a
# dimension of extent one that no index names. EarthSciDiscretizations'
# tracer flux-boundary rule (varcoeff_face_laplacian_lev_tracer_frame), which
# vertical mixing lowers to, writes each boundary layer of a [lev, tracer]
# makearray as a faq with output_idx [1, s]; a column chemistry model reading
# that mixing (EqWeFiC's CBMZColumn) was refused with "singleton `1`
# output_idx entries not supported yet". The bands of such a faq are those of
# its named dimensions pinned to row 1 on each singleton dimension.

@testset "singleton output index: the tracer flux-boundary frame through a reference" begin
    file = fixture("singleton_output_idx.esm")
    flat = EarthSciAST.flatten(file)
    expanded = EarthSciAST.expand_flattened_refs(flat)
    sv = sysview(flat)
    goldens = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")
    so = jacobian_bands(sv; coefficients = false)
    @test stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in so]) ==
        read(joinpath(goldens, "singleton_output_idx.structure.bands.json"), String)
    entries = jacobian_bands(sv)
    @test stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in entries]) ==
        read(joinpath(goldens, "singleton_output_idx.bands.json"), String)
    f!, u0, p, _, _ = tw_build(flat)
    u = u0 .* (0.5 .+ rand(length(u0)))
    J = doc_jacobian(flat; u = u, p = p)
    Je = doc_jacobian(expanded; u = u, p = p)
    @test J.pattern == Je.pattern
    @test Matrix(J.J) ≈ Matrix(Je.J) rtol = 1.0e-12
    @test Matrix(J.J) ≈ Matrix(ad_jacobian(f!, u, p, 0.0)) rtol = 1.0e-10 atol = 1.0e-14
end

@testset "singleton output index: a makearray value and a right-hand side" begin
    O(kv...) = Dict{String, Any}(kv...)
    _u(i, j) = O("op" => "index", "args" => Any["u", i, j])
    # 2·u[3, j] as a faq over (1, j): the value fills row 2 (or the whole
    # right-hand side of a one-row state) reading row 3 (row 1)
    single(row) = O(
        "op" => "faq", "args" => Any[], "output_idx" => Any[1, "j"],
        "ranges" => O("j" => Any[1, 2]),
        "expr" => O("op" => "*", "args" => Any[2.0, _u(row, "j")])
    )
    docs = (
        # D(u) = makearray(0 over [1,3]×[1,2]; 2·u[3, j] over row 2)
        "makearray value" => (
            3, O(
                "op" => "makearray", "args" => Any[],
                "regions" => Any[Any[Any[1, 3], Any[1, 2]], Any[Any[2, 2], Any[1, 2]]],
                "values" => Any[0.0, single(3)]
            ),
        ),
        # D(u) = faq(1, j: 2·u[1, j]) for a one-row u
        "right-hand side" => (1, single(1)),
    )
    for (label, (nx, rhs)) in docs
        doc = O(
            "esm" => "1.1.0", "metadata" => O("name" => "S"),
            "index_sets" => O(
                "x" => O("kind" => "interval", "size" => nx),
                "y" => O("kind" => "interval", "size" => 2)
            ),
            "models" => O(
                "S" => O(
                    "variables" => O("u" => O("type" => "unknown", "shape" => Any["x", "y"], "default" => 0.5)),
                    "equations" => Any[O("lhs" => O("op" => "D", "args" => Any["u"], "wrt" => "t"), "rhs" => rhs)]
                )
            )
        )
        mktempdir() do d
            path = joinpath(d, "s.esm")
            open(io -> JSON3.write(io, doc), path, "w")
            file = EarthSciAST.load_path(path)
            if label == "right-hand side"
                # EarthSciAST's tree-walk builder refuses this document (it
                # counts only the named output indices), so the bands are
                # checked by hand: ∂ = 2 on the diagonal, the singleton row
                # pinned to 1
                es = jacobian_bands(sysview(file, "S"))
                @test length(es) == 1
                b = es[1].band
                @test b.rows == [(1, 1), (1, 2)] && b.ridx[1] == 1 && b.ridx[2] isa String
                d = EarthSciASTDiff.serialize_band(es[1])
                @test d["coef"] == 2 && d["col_idx"][1] == 1 && d["col_idx"][2] == d["row_idx"][2]
            else
                f!, u0, p, _, _ = tw_build(file)
                u = collect(range(0.3, 2.9; length = length(u0)))
                res = doc_jacobian(file; u = u, p = p)
                Jad = ad_jacobian(f!, u, p, 0.0)
                ok = maximum(abs.(Matrix(res.J) .- Matrix(Jad))) ≤ 1.0e-12
                ok || @info "singleton output index mismatch" label Matrix(res.J) Matrix(Jad)
                @test ok
                @test all((Jad .!= 0) .<= res.pattern)
            end
        end
    end
    # any other literal is not a dimension
    @test_throws EarthSciASTDiff.BandError EarthSciASTDiff._singleton_dims(Any[2, "j"])
end

@testset "singleton region overwrites a varying background and keeps its scale" begin
    O(kv...) = Dict{String, Any}(kv...)
    value = O(
        "op" => "faq", "args" => Any[], "output_idx" => Any[1, "j"],
        "ranges" => O("j" => Any[1, 2]),
        "expr" => O("op" => "index", "args" => Any["u", 3, "j"]),
    )
    rhs = O(
        "op" => "makearray", "args" => Any[],
        "regions" => Any[Any[Any[1, 3], Any[1, 2]], Any[Any[2, 2], Any[1, 2]]],
        "values" => Any["u", O("op" => "*", "args" => Any[2, value])],
    )
    doc = O(
        "esm" => "1.1.0", "metadata" => O("name" => "S"),
        "index_sets" => O(
            "x" => O("kind" => "interval", "size" => 3),
            "y" => O("kind" => "interval", "size" => 2),
        ),
        "models" => O(
            "S" => O(
                "variables" => O("u" => O("type" => "unknown", "shape" => Any["x", "y"], "default" => 0.5)),
                "equations" => Any[O("lhs" => O("op" => "D", "args" => Any["u"], "wrt" => "t"), "rhs" => rhs)],
            ),
        ),
    )
    sv = sysview(EarthSciAST.load_string(JSON3.write(doc)), "S")
    for co in (true, false)
        entries = jacobian_bands(sv; coefficients = co)
        got = Dict(en.band.rows[1][1] => EarthSciASTDiff.serialize_band(en) for en in entries)
        @test length(entries) == 3
        @test Set(keys(got)) == Set(1:3)
        for (row, col, coef) in ((1, 1, 1), (2, 3, 2), (3, 3, 1))
            b = got[row]
            @test b["rows"] == [[row, row], [1, 2]]
            @test b["row_idx"][1] == row
            @test b["col_idx"] == [col, b["row_idx"][2]]
            co && @test b["coef"] == coef
        end
    end
end

@testset "joined observed with a singleton output axis" begin
    file = fixture("join_regrid.esm")
    doc = JSON3.read(read(joinpath(FIXTURES, "join_regrid.esm"), String), Dict{String, Any})
    doc["index_sets"]["one"] = Dict("kind" => "interval", "size" => 1)
    model = doc["models"]["Regrid"]
    pushfirst!(model["variables"]["B"]["shape"], "one")
    pushfirst!(model["equations"][1]["rhs"]["output_idx"], 1)
    insert!(model["equations"][2]["rhs"]["expr"]["args"][1]["args"], 2, 1)
    singleton = EarthSciAST.load_string(JSON3.write(doc))
    for co in (true, false)
        bs(f) = stable_json(
            Any[
                EarthSciASTDiff.serialize_band(en)
                    for en in jacobian_bands(sysview(f, "Regrid"); coefficients = co)
            ]
        )
        @test bs(singleton) == bs(file)
    end
end

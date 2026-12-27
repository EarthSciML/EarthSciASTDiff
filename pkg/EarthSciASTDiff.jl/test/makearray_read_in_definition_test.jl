function check_makearray_products(f, nnz_expected)
    # Values: EarthSciAST's Julia evaluator does not call a definition whose
    # body reads a makearray, so the reference answer is AD of the expanded
    # system. The documents are those of the system that keeps references.
    flat = EarthSciAST.flatten(f)
    expanded = EarthSciAST.expand_flattened_refs(flat)
    f!, u0, p, _, _ = tw_build(expanded)
    u = u0 .+ 0.1 .* (1:length(u0)) .^ 2
    J = ad_jacobian(f!, u, p, 0.0)
    @test count(!iszero, J) == nnz_expected
    layout = _doc_source(expanded, nothing, NamedTuple())
    cells(names, x) = Dict(_doc_cell(names, r) => x[i] for (i, r) in enumerate(layout.rownames))
    function run(document, inputs, out)
        doc, io = document
        value = _doc_call(_doc_evaluator(doc, io.model), layout, u, p, 0.0, inputs(io))
        return [value(_doc_cell(out(io), r)) for r in layout.rownames]
    end
    λ = collect(range(-1.0, 2.0; length = length(u)))
    w = reverse(λ) .+ 0.5
    @test run(jvp_document(flat), io -> cells(io.v, w), io -> io.jvp) ≈ J * w rtol = 1.0e-12
    @test run(vjp_document(flat), io -> cells(io.lam, λ), io -> io.vjp) ≈ J' * λ rtol = 1.0e-12
    # the right-hand side is at most cubic, so its Jacobian's central
    # difference is exact
    want = map(eachindex(u)) do j
        up = copy(u); up[j] += 1.0
        down = copy(u); down[j] -= 1.0
        λ' * (ad_jacobian(f!, up, p, 0.0) - ad_jacobian(f!, down, p, 0.0)) * w / 2
    end
    pairs(io) = merge(cells(io.mu[1], λ), cells(io.w[1], w))
    return @test run(hvp_document(flat; stages = 1), pairs, io -> io.hvp) ≈ want rtol = 1.0e-10
end

# A `makearray` that a scalar definition's body reads at a cell (spec §3.6):
# its bands are composed with the body's, so the definition is not expanded.

@testset "a makearray read at a cell in a definition" begin
    name = "makearray_read_in_definition"
    golden(tag) = read(joinpath(@__DIR__, "..", "..", "..", "tests", "goldens", "$name.$tag.json"), String)
    f = fixture("$name.esm")
    sv = sysview(f, "M")
    text(es) = stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in es])
    es = jacobian_bands(sv)
    @test text(es) == golden("bands")
    @test text(jacobian_bands(sv; coefficients = false)) == golden("structure.bands")
    hvp(f) = hvp_document(f; stages = 1)
    for (kind, build) in (("jvp", jvp_document), ("vjp", vjp_document), ("hvp", hvp))
        @test stable_json(first(build(f))) == golden("$kind.evaldoc")
    end

    # the boundary flux is a column of the first row only, and a region covered
    # by a later one gives no entry
    @test [en.band.rows for en in es if en.u == "q" && en.v == "g"] == [[(1, 1)]]
    @test sort([(en.band.rows, en.band.cidx) for en in es if en.u == "r"]; by = string) ==
        [([(1, 2)], [IntExpr(1)]), ([(3, 4)], [IntExpr(1)]), ([(3, 4)], [IntExpr(3)])]
    # the derivatives stay references
    @test any(en -> occursin("gradient_at.d_c.s", string(EarthSciASTDiff.skey(en.band.coef))), es)

    check_makearray_products(f, 18)

    d = EarthSciASTDiff.JSON3.read(
        read(joinpath(FIXTURES, "$name.esm"), String), Dict{String, Any}
    )
    model = d["models"]["M"]
    # The interior reference spans FAQ indices 2:3.
    frame = model["operators"]["frame_at"]
    original = frame["body"]
    frame["body"] = Dict("op" => "^", "args" => Any[original, 2])
    check_makearray_products(EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d)), 18)
    frame["body"] = original

    patch = model["operators"]["patch_at"]
    push!(patch["params"], "g")
    model["equations"][2]["rhs"]["expr"]["bindings"]["g"] = "g"
    cell = patch["body"]
    cell["args"][1]["values"] = Any[
        Dict(
            "op" => "faq", "args" => Any[], "output_idx" => ["k"], "ranges" => Dict("k" => [1, 4]),
            "expr" => Dict("op" => "+", "args" => Any[Dict("op" => "index", "args" => ["u", "k"]), "g"])
        ),
        0,
    ]
    # Only the multiplier depends on g. Its partial retains the cell read.
    region = cell["args"][1]["values"][1]
    with_g = region["expr"]
    region["expr"] = with_g["args"][1]
    patch["body"] = Dict("op" => "*", "args" => Any["g", cell])
    check_makearray_products(EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d)), 16)

    # Square a read whose first region alone depends on the scalar g.
    region["expr"] = with_g
    patch["body"] = Dict("op" => "^", "args" => Any[cell, 2])
    squared = EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
    for co in (true, false)
        bs = jacobian_bands(sysview(squared, "M"); coefficients = co)
        @test [en.band.rows for en in bs if en.u == "r" && en.v == "g"] == [[(1, 2)]]
    end
    check_makearray_products(squared, 16)
end

# An array reference is read by position, whatever its definition's ranges
# (spec §3.6): a region value whose argument is named like the definition's own
# index, and `index` of the reference itself. The body is never written out.
@testset "an array reference whose range starts at 2" begin
    name = "makearray_read_by_position"
    golden(tag) = read(joinpath(@__DIR__, "..", "..", "..", "tests", "goldens", "$name.$tag.json"), String)
    f = fixture("$name.esm")
    sv = sysview(f, "M")
    text(es) = stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in es])
    es = jacobian_bands(sv)
    @test text(es) == golden("bands")
    @test text(jacobian_bands(sv; coefficients = false)) == golden("structure.bands")
    hvp(f) = hvp_document(f; stages = 1)
    for (kind, build) in (("jvp", jvp_document), ("vjp", vjp_document), ("hvp", hvp))
        @test stable_json(first(build(f))) == golden("$kind.evaldoc")
    end
    # the squared flux's derivative keeps the reference it reads
    kept = golden("jvp.evaldoc")
    @test occursin("\"name\":\"interior\"", kept)
    check_makearray_products(f, 24)
end

@testset "a makearray that reads an index bound around it" begin
    at(a, i...) = Dict{String, Any}("op" => "index", "args" => Any[a, i...])
    d = EarthSciASTDiff.JSON3.read(
        read(joinpath(FIXTURES, "makearray_read_in_definition.esm"), String), Dict{String, Any}
    )
    m = Dict{String, Any}(
        "op" => "makearray", "args" => Any[], "regions" => Any[Any[Any[1, 4]]],
        "values" => Any[at("u", "j")]
    )
    d["models"]["M"]["operators"]["patch_at"]["body"] = Dict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[], "ranges" => Dict("j" => Any[1, 4]),
        "expr" => Dict{String, Any}("op" => "*", "args" => Any[at(m, "j"), "at"])
    )
    f = EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
    @test_throws "`index` of a non-variable array expression" jacobian_bands(sysview(f, "M"))
end

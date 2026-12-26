# A whole-array expression read at a cell, `index(A, i…)` with the site in `A`
# (spec §3.2): `A` is read at the cell before it is differentiated
# (inline.jl `_read_elementwise`).

const _WAR_GOLDENS = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")

_war_bands(f; co = true) = stable_json(
    Any[EarthSciASTDiff.serialize_band(en) for en in jacobian_bands(sysview(f, "M"); coefficients = co)]
)

# Fixture `name` with `edit!(model_dict)` applied.
function _war_variant(edit!, name)
    d = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, "$name.esm"), String), Dict{String, Any})
    edit!(d["models"]["M"])
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end

_war_op(o, args...; kw...) =
    Dict{String, Any}("op" => o, "args" => Any[args...], (String(k) => v for (k, v) in kw)...)
_war_at(a, i...) = _war_op("index", a, i...)
_war_cells(e) = _war_op(
    "faq"; output_idx = Any["i"], ranges = Dict("i" => Dict("from" => "step")), expr = e
)
_war_ref(name; bindings...) = _war_op(
    "apply_operator"; name = name, bindings = Dict{String, Any}(String(k) => v for (k, v) in bindings)
)

@testset "a whole-array expression read at a cell: goldens" begin
    for name in ("whole_array_read", "whole_array_read_refs")
        f = fixture("$name.esm")
        @test _war_bands(f) == read(joinpath(_WAR_GOLDENS, "$name.bands.json"), String)
        @test _war_bands(f; co = false) == read(joinpath(_WAR_GOLDENS, "$name.structure.bands.json"), String)
    end
    # EarthSciASTDiff#141: `q = double(x = h)`, `D(x) = q[i]`
    es = jacobian_bands(sysview(fixture("whole_array_read.esm"), "M"))
    x = only(en for en in es if en.u == "x")
    @test x.v == "h" && isempty(x.band.cidx) && x.band.coef == IntExpr(2)
end

# EarthSciAST's Julia evaluator builds no array observed defined by a
# whole-array operator reference, so the values are those of the same system
# with each definition written per cell, which has the same bands.
@testset "a whole-array expression read at a cell: values" begin
    percell = (
        whole_array_read = m -> begin
            eq = m["equations"]
            eq[1]["rhs"] = _war_cells(_war_ref("double"; x = "h"))
            b = _war_at("B", "i")
            eq[6]["rhs"]["expr"] = _war_op("+", _war_op("*", b, "h"), "h", _war_op("^", b, 2))
            eq[7]["rhs"]["expr"] =
                _war_op("*", _war_op("+", _war_at("C", "i", "k"), b), _war_at("R", "k", "i"), "h")
        end,
        whole_array_read_refs = m -> begin
            eq = m["equations"]
            eq[1]["rhs"] = _war_cells(_war_ref("gain"; x = "h", w = "B"))
            eq[2]["rhs"] = _war_cells(
                _war_op("+", "h", _war_ref("gain"; x = _war_op("*", _war_at("B", "i"), "h"), w = "W"))
            )
        end,
    )
    for (name, edit!) in pairs(percell)
        f = _war_variant(edit!, name)
        for co in (true, false)
            @test _war_bands(f; co = co) == _war_bands(fixture("$name.esm"); co = co)
        end
        f!, u0, p, _, _ = tw_build(f)
        u = u0 .+ 0.1 .* (1:length(u0))
        @test Matrix(doc_jacobian(f; u = u, p = p).J) ≈ Matrix(ad_jacobian(f!, u, p, 0.0)) rtol = 1.0e-12
    end
end

@testset "a whole-array expression read at a cell: refusals" begin
    # `D(y)[i] = index(A, i…)`
    refused(read) = for co in (true, false)
        f = _war_variant(m -> m["equations"][6]["rhs"]["expr"] = read, "whole_array_read")
        err = try
            jacobian_bands(sysview(f, "M"); coefficients = co); nothing
        catch e
            e
        end
        @test err !== nothing &&
            occursin("`index` of a non-variable array expression", sprint(showerror, err))
    end
    # the site in the array and in the subscripts
    refused(_war_at(_war_op("*", "R", "h"), _war_op("+", _war_op("floor", "h"), 1), "i"))
    # an operand of another rank than the read
    refused(_war_at(_war_op("*", "R", "h"), "i"))
    # a shape operator
    refused(_war_at(_war_op("*", "h", _war_op("transpose", "R")), "i", 1))
end

@testset "local index and narrow operand first" begin
    f = _war_variant("whole_array_read") do m
        eq = m["equations"]
        eq[6]["rhs"]["expr"] = _war_at(_war_op("*", "B", "i"), "i")
        eq[7]["rhs"]["expr"] = _war_at(_war_op("+", "B", "C"), "i", "k")
    end
    bs = filter(en -> en.v == "B", jacobian_bands(sysview(f, "M")))
    @test [(en.u, en.band.cidx, en.band.coef) for en in bs] ==
        [("y", [VarExpr("i")], VarExpr("i")), ("z", [VarExpr("i")], IntExpr(1))]
end

@testset "shared scalar definitions are checked once per rank" begin
    registry = Dict{String, Any}("f0" => Dict("params" => ["x"], "body" => _war_at("x", 1)))
    for k in 1:24
        call = _war_ref("f$(k - 1)"; x = "x")
        registry["f$k"] = Dict("params" => ["x"], "body" => _war_op("+", call, call))
    end
    layer = EarthSciASTDiff.RefLayer(registry, Dict{String, Int}())
    d = EarthSciASTDiff._def!(layer, "f24")
    @test EarthSciASTDiff._scalar_definition(layer, d, Dict("x" => 1))
    @test length(layer.scalar_bodies) == 25
    @test !EarthSciASTDiff._scalar_definition(layer, d, Dict("x" => 2))
end

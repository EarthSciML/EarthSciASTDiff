# Operators whose bodies compute one number, given whole arrays (esm-spec
# §9.6.11; esm-jacobian-spec.md §3.6). The fixture's goldens are checked with
# every other fixture's; here are its reference values and what is refused.

const _EW = "elementwise_operators.esm"

@testset "elementwise operators: a model view reads what flatten writes" begin
    file = fixture(_EW)
    f!, u0, p, _, vm = tw_build(file)
    u = [0.2 + 0.6 * abs(sin(2.3 * i)) for i in eachindex(u0)]
    J = Matrix(ad_jacobian(f!, u, p, 0.7))
    got = Matrix(doc_jacobian(file; wrt = :states, u = u, t = 0.7).J)
    @test got ≈ J rtol = 1.0e-12
    @test count(!iszero, J) == 34
    # the flattened model has the same bands under its scoped names
    strip(x::AbstractString) = replace(x, "Box." => "")
    flat = [EarthSciASTDiff.serialize_band(en) for en in jacobian_bands(EarthSciAST.flatten(file))]
    model = [EarthSciASTDiff.serialize_band(en) for en in jacobian_bands(file, "Box")]
    @test strip(stable_json(Any[flat...])) == stable_json(Any[model...])
end

# The fixture with each `x_rate` written into its `D(x)`: EarthSciAST lifts an
# application in a differential equation from 0.23.1 on, and its Julia
# evaluator reads none before.
function _ew_direct()
    d = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, _EW), String), Dict{String, Any})
    m = d["models"]["Box"]
    rates = Dict(eq["lhs"] => eq["rhs"] for eq in m["equations"] if endswith(string(eq["lhs"]), "_rate"))
    filter!(eq -> !haskey(rates, eq["lhs"]), m["equations"])
    foreach(eq -> eq["rhs"] = get(rates, eq["rhs"], eq["rhs"]), m["equations"])
    foreach(x -> delete!(m["variables"], x), keys(rates))
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end

@testset "elementwise operators: an application in a differential equation" begin
    direct, named = _ew_direct(), fixture(_EW)
    lifts = any(
        eq -> eq.rhs isa OpExpr && eq.rhs.op == "faq" && EarthSciASTDiff.lhs_state(eq) == "Box.u",
        EarthSciAST.flatten(direct).equations
    )
    if lifts
        u = [0.2 + 0.6 * abs(sin(2.3 * i)) for i in eachindex(tw_build(direct)[2])]
        for wrt in (:states, :parameters)
            want = Matrix(doc_jacobian(named; wrt, u, t = 0.7).J)
            for input in (direct, EarthSciAST.flatten(direct))
                @test Matrix(doc_jacobian(input; wrt, u, t = 0.7).J) ≈ want rtol = 1.0e-12
            end
        end
    else
        @test_throws r"array_shape_mismatch: equation of `u`" vjp_document(direct)
    end
end

# the fixture with the right-hand side of `u_rate`, or of `D(u)`, replaced
function _ew_variant(rhs; at = "u_rate")
    d = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, _EW), String), Dict{String, Any})
    eqs = d["models"]["Box"]["equations"]
    eqs[findfirst(eq -> eq["lhs"] == "u_rate", eqs) + (at == "u_rate" ? 0 : 1)]["rhs"] = rhs
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end
_twice(f) = Dict{String, Any}(
    "op" => "apply_operator", "args" => Any[], "name" => "twice",
    "bindings" => Dict{String, Any}("f" => f, "by" => "b")
)

@testset "elementwise operators: an array with no element for a cell is refused" begin
    for f in (
            "w",                                                                  # over y too
            Dict{String, Any}("op" => "const", "args" => Any[], "value" => [1.0, 2.0, 3.0]),
            Dict{String, Any}(
                "op" => "faq", "args" => Any[], "output_idx" => Any["i"], "ranges" => Dict("i" => [1, 3]),
                "expr" => Dict{String, Any}("op" => "index", "args" => Any["u", "i"])
            ),
        )
        file = _ew_variant(_twice(f))
        for src in (file, EarthSciAST.flatten(file)), make in (vjp_document, jvp_document)
            @test_throws r"array_shape_mismatch: equation of `(Box\.)?u_rate`: operator `twice` reads its parameter `f`" make(src)
        end
    end
end

# The value of a `makearray` region holds an application as an equation does.
# EarthSciAST reads no such source model in Julia, so the products are checked
# against those of the same application written as the whole right-hand side.
@testset "elementwise operators: an application as the value of a makearray region" begin
    app = Dict{String, Any}("op" => "+", "args" => Any[_twice(Dict{String, Any}("op" => "^", "args" => Any["u", 2])), "p"])
    region = Dict{String, Any}("op" => "makearray", "args" => Any[], "regions" => Any[Any[Any[1, 3]]], "values" => Any[app])
    direct, inside = _ew_variant(app), _ew_variant(region; at = "D(u)")
    # a product document's outputs at one point, by name
    function outputs(doc)
        f!, x0, p, _, vm = tw_build(EarthSciAST.load_string(stable_json(doc)))
        names = sort!(collect(keys(vm)))
        x = similar(x0)
        for (i, n) in enumerate(names)
            x[vm[n]] = 0.2 + 0.6 * abs(sin(2.3 * i))
        end
        dx = zero(x)
        f!(dx, x, p, 0.7)
        return Dict(n => dx[vm[n]] for n in names)
    end
    for wrt in (:states, :parameters), make in (vjp_document, jvp_document)
        want, got = outputs(make(direct; wrt)[1]), outputs(make(inside; wrt)[1])
        @test count(!iszero, values(want)) > 3
        @test keys(got) == keys(want)
        @test all(isapprox(got[n], want[n]; rtol = 1.0e-12) for n in keys(want))
    end
    want, got = (outputs(hvp_document(f; stages = 1)[1]) for f in (direct, inside))
    @test count(!iszero, values(want)) > 3
    @test all(isapprox(got[n], want[n]; rtol = 1.0e-12) for n in keys(want))
    # a parameter read both at the element and as a whole has no single argument
    # to read at the cell
    shared = Dict{String, Any}("op" => "apply_operator", "args" => Any[], "name" => "share", "bindings" => Dict("f" => "u"))
    for value in (shared, _twice(shared))
        region["values"] = Any[value]
        @test_throws r"`share`, applied elementwise inside a `makearray` region, reads its parameter `f`" vjp_document(_ew_variant(region; at = "D(u)"))
    end
end

@testset "elementwise operators: region axes" begin
    function wbands(app, ny, wrt; region = true)
        d = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, _EW), String), Dict{String, Any})
        d["index_sets"]["y"]["size"] = ny
        eqs = d["models"]["Box"]["equations"]
        if region
            eqs[7]["rhs"] = Dict("op" => "makearray", "args" => Any[], "regions" => [[[1, 3], [1, ny]]], "values" => [app])
        else
            eqs[6]["rhs"] = app
        end
        file = EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
        return [EarthSciASTDiff.serialize_band(en) for en in jacobian_bands(file, "Box"; wrt) if en.u == "w"]
    end
    for f in ("w", "u")
        band = only(wbands(_twice(f), 1, :states))
        @test band["col_idx"] == band["row_idx"][1:(f == "w" ? 2 : 1)]
    end
    app = Dict("op" => "apply_operator", "args" => Any[], "name" => "growth", "bindings" => Dict("f" => "w", "g" => "p"))
    # Compare the column axis independently of the lift's local index names.
    function layout(region)
        band = only(wbands(app, 2, :parameters; region))
        return (band["rows"], band["col"], indexin(band["col_idx"], band["row_idx"]))
    end
    @test layout(true) == layout(false) == ([[1, 3], [1, 2]], "p", [1])
end

using EarthSciASTDiff: _product_scans!

@testset "scan eligibility in derived documents" begin
    node(op, args...) = Dict{String, Any}("op" => op, "args" => Any[args...])
    faq(output, ranges, body; fields...) = merge(
        node("faq"), Dict("output_idx" => output, "ranges" => ranges, "expr" => body),
        Dict(String(k) => v for (k, v) in fields),
    )
    product(split) = faq(
        String[], Dict("i" => [1, 16]), node("index", "m", "k", "i");
        reduce = "*", filter = node("!=", "i", split),
    )
    function scans(rhs; lhs = "obs")
        model = Dict{String, Any}(
            "equations" => [Dict{String, Any}("lhs" => lhs, "rhs" => rhs)],
            "variables" => Dict{String, Any}(),
        )
        _product_scans!(model, nothing)
        return length(model["variables"])
    end

    @testset "guaranteed split positions per outer tuple" begin
        products = node("+", product(1), product(2), product(3))
        guarded = node("ifelse", node("==", "k", 1), products, 0)
        @test scans(faq(["k"], Dict("k" => [1, 16]), guarded)) == 0
        @test scans(faq(["k"], Dict("k" => [1, 16], "j" => [1, 2]), product("j"))) == 0
        @test scans(faq(["k"], Dict("k" => [1, 16]), product("k"))) == 0
        @test scans(faq(["k"], Dict("k" => [1, 16]), products)) == 2
    end
    @testset "inferred output index" begin
        body = node("+", node("index", "q", "k"), product("j"))
        @test scans(faq(["k"], Dict("j" => [1, 16]), body)) == 0
        lhs = faq(["k"], Dict("k" => [1, 16]), node("index", "obs", "k"))
        @test scans(faq(String[], Dict("j" => [1, 16]), body); lhs) == 0
    end
    @testset "makearray interior followed by a boundary" begin
        body = product("j")
        body["expr"] = node("index", "m", "i")
        interior = faq(["j"], Dict("j" => [1, 15]), body)
        assemble(bounds...) = Dict{String, Any}(
            "op" => "makearray", "args" => Any[],
            "regions" => [[[1, 15]], ([collect(b)] for b in bounds)...],
            "values" => Any[deepcopy(interior), zeros(length(bounds))...],
        )
        @test scans(assemble((16, 16))) == 2
        @test scans(assemble((15, 15), (16, 16))) == 0
        @test scans(assemble((16, 16), (8, 7))) == 2
        @test scans(assemble(("lo", "hi"))) == 0
        @test scans(node("index", assemble((16, 16)), 16)) == 0
    end
    @testset "short-circuit operand binds its own split" begin
        later = node(">", faq(String[], Dict("j" => [1, 16]), product("j"); reduce = "+"), 0)
        @test scans(node("and", node(">", "k", 0), later)) == 0
    end
end

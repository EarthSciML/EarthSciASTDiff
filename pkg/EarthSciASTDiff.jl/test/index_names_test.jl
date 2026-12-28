# Loop symbols spelled like another name (spec §3.6 "Names of indices"). The
# expected derivatives are written by hand from what esm-spec §4.3 and §9.6.3
# say the equations mean.

function _check_named_jacobian(f, u, want; wrt = :states)
    r = doc_jacobian(f; wrt, u)
    λ = [0.3, -1.1, 0.7, 2.0, 0.9, -0.4, 1.7, 0.6, -0.8, 1.3, 0.2, -1.9, 1.1][1:length(r.rownames)]
    g, cols = doc_vjp(f, λ; wrt, u)
    @test cols == r.colnames
    J = [get(want, (a, b), 0.0) for a in r.rownames, b in r.colnames]
    @test Matrix(r.J) ≈ J rtol = 1.0e-13
    return @test g ≈ J' * λ rtol = 1.0e-13
end

_golden_text(name, tag) =
    read(joinpath(@__DIR__, "..", "..", "..", "tests", "goldens", "$name.$tag.json"), String)

function _check_index_goldens(name)
    f = fixture("$name.esm")
    for (co, tag) in ((true, "bands"), (false, "structure.bands"))
        es = jacobian_bands(sysview(f, "M"); coefficients = co)
        @test stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in es]) == _golden_text(name, tag)
    end
    @test stable_json(first(jvp_document(f))) == _golden_text(name, "jvp.evaldoc")
    return @test stable_json(first(vjp_document(f))) == _golden_text(name, "vjp.evaldoc")
end

@testset "an index named like a parameter or a variable" begin
    _check_index_goldens("index_named_as_name")
    f = fixture("index_named_as_name.esm")
    # D(u)[i] = 3 u[2] q u[i];  D(w)[k] = 3 q² w[k]²;  D(s) = 2 q s² + 3 s + v s
    q, v = 0.8, 0.6
    cells = Dict(
        "u[1]" => 1.4, "u[2]" => 2.0, "u[3]" => -2.8,
        "w[1]" => 0.5, "w[2]" => -1.5, "w[3]" => 2.5, "s" => 1.2
    )
    layout = _doc_source(f, nothing, NamedTuple())
    u = [cells[c] for c in layout.rownames]
    x(n) = cells[n]
    states = Dict{Tuple{String, String}, Float64}(("s", "s") => 4q * x("s") + 3 + v)
    params = Dict(("s", "q") => 2x("s")^2, ("s", "v") => x("s"))
    for i in 1:3
        states["u[$i]", "u[$i]"] = 3q * x("u[2]")
        states["u[$i]", "u[2]"] = get(states, ("u[$i]", "u[2]"), 0.0) + 3q * x("u[$i]")
        states["w[$i]", "w[$i]"] = 6q^2 * x("w[$i]")
        params["u[$i]", "q"] = 3x("u[2]") * x("u[$i]")
        params["w[$i]", "q"] = 6q * x("w[$i]")^2
    end
    _check_named_jacobian(f, u, states)
    _check_named_jacobian(f, u, params; wrt = :parameters)
end

@testset "an index bound over its whole equation" begin
    _check_index_goldens("index_over_equation")
    # D(r)[i] = i² r[i]², and the model's parameter `i` is read nowhere
    r = [1.4, 2.0, -2.8]
    f = fixture("index_over_equation.esm")
    _check_named_jacobian(f, r, Dict(("r[$i]", "r[$i]") => 2.0i^2 * r[i] for i in 1:3))
    @test isempty(jacobian_bands(sysview(f, "M"); wrt = :parameters))
end

@testset "an argument that names an index of the definition" begin
    _check_index_goldens("argument_names_index")
    f = fixture("argument_names_index.esm")
    # D(s) = Σ_{k=1:3} (k q s + Σ_{m=1:2} m (m q s)²) = 6 q s + 27 q² s²
    # w[i,j] = q j u[i] u[j]²;  D(u)[k] = q u[k] S, S = Σ_m m u[m]²
    # D(v)[i] = i v[i]²
    # r[i,j] = q i b[j]² for the point j in cell i: 1 in 1, and 2 and 3 in 2
    # D(b)[k] = Σ_m r[k,m];  D(h)[i] = q i h[i] for i = 1, 2;  D(h)[3] = h[3]²
    q, s = 0.8, 1.2
    u, v = [1.4, 2.0, -2.8], [0.5, -1.5, 2.5]
    b, h = [0.9, -1.1, 1.6], [2.1, 0.7, -1.3]
    S = sum(m * u[m]^2 for m in 1:3)
    states = Dict{Tuple{String, String}, Float64}(("s", "s") => 6q + 54q^2 * s)
    params = Dict(("s", "q") => 6s + 54q * s^2)
    for k in 1:3
        for l in 1:3
            states["u[$k]", "u[$l]"] = 2q * u[k] * l * u[l] + (k == l) * q * S
        end
        states["v[$k]", "v[$k]"] = 2k * v[k]
        params["u[$k]", "q"] = u[k] * S
    end
    for (i, j) in ((1, 1), (2, 2), (2, 3))
        states["b[$i]", "b[$j]"] = 2q * i * b[j]
        params["b[$i]", "q"] = get(params, ("b[$i]", "q"), 0.0) + i * b[j]^2
    end
    for i in 1:2
        states["h[$i]", "h[$i]"] = q * i
        params["h[$i]", "q"] = i * h[i]
    end
    states["h[3]", "h[3]"] = 2h[3]
    at = Dict("$n[$k]" => x[k] for (n, x) in ("u" => u, "v" => v, "b" => b, "h" => h) for k in 1:3)
    at["s"] = s
    x = [at[c] for c in _doc_source(f, nothing, NamedTuple()).rownames]
    _check_named_jacobian(f, x, states)
    _check_named_jacobian(f, x, params; wrt = :parameters)
end

@testset "an index with the name the reverse sweep gives its own" begin
    _check_index_goldens("index_named_as_generated")
    f = fixture("index_named_as_generated.esm")
    # total(v) = 3 v: D(y)[i] = 9 (y[i+1] + q) (y[i] + q) for i = 1, 2;
    # D(y)[3] = 3 y[3]
    q, y = 0.8, [1.4, 2.0, -2.8]
    states = Dict(("y[3]", "y[3]") => 3.0)
    params = Dict{Tuple{String, String}, Float64}()
    for i in 1:2
        states["y[$i]", "y[$i]"] = 9 * (y[i + 1] + q)
        states["y[$i]", "y[$(i + 1)]"] = 9 * (y[i] + q)
        params["y[$i]", "q"] = 9 * (y[i] + y[i + 1] + 2q)
    end
    _check_named_jacobian(f, y, states)
    _check_named_jacobian(f, y, params; wrt = :parameters)
end

@testset "permuted cells" begin
    f = EarthSciAST.load_path(joinpath(@__DIR__, "../../../tests/support/permuted_cells.esm"))
    want = Dict(("u[$i,$j]", "u[$i,$j]") => 10i + j for i in 1:2 for j in 1:3)
    _check_named_jacobian(f, ones(6), want)
end

@testset "fresh names only probe the taken set" begin
    node = Dict("ranges" => Dict("i" => [1, 2]))
    choose(taken) = EarthSciASTDiff._new_loop_names(node, ("i",), taken, ("_c2_i",))
    small = Set(["_c1_i"])
    large = union(small, Set("u$i" for i in 1:4096))
    @test choose(small) == choose(large) == Dict("i" => "_c3_i")
    @test (@allocated choose(large)) < 2 * (@allocated choose(small))
end

@testset "capture preflight scales with nested calls" begin
    function preflight_bytes(body, depth)
        reg = Dict("f" => Dict("params" => ["p"], "body" => body))
        e = VarExpr("u")
        for k in 1:depth
            e = OpExpr("+", ASTExpr[e, VarExpr("u$k")])
            e = OpExpr("apply_operator", ASTExpr[]; name = "f", bindings = Dict{String, ASTExpr}("p" => e))
        end
        eqs = [EarthSciAST.Equation(VarExpr("y"), e)]
        return @allocated EarthSciASTDiff._resolve_captures(reg, eqs)
    end
    for body in (
            "p", Dict(
                "op" => "faq", "args" => [], "output_idx" => [],
                "ranges" => Dict("i" => [1, 2]), "expr" => "p"
            ),
        )
        preflight_bytes(body, 1)
        @test preflight_bytes(body, 512) < 8 * preflight_bytes(body, 128)
    end
end

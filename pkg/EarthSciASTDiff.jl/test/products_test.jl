# Product documents (spec §9): `J v`, `Jᵀ λ` and the §4.4 contraction as
# derived ESM documents. Pinned byte-for-byte by
# tests/goldens/<fixture>[.<axis>].{jvp,vjp}.evaldoc.json and
# <fixture>.<a1>-<a2>.{hvp,hvp-sym}.evaldoc.json, which the other bindings
# must reproduce, and checked by value: each document is evaluated by
# EarthSciAST and compared with the product formed from the value goldens
# themselves (`*.jvals.json`, `*.hvals.json`), so no evaluator of this
# package takes part. Kept in step with scripts/regenerate-goldens.jl.

using EarthSciASTDiff: BandError

const _PRODUCT_DIR = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")

# Every axis with a value golden (spec §9.6), and the second-order pairs.
const PRODUCT_AXES = (
    ("bd_chem", :states), ("adv_interior", :states), ("contracted_ops", :states),
    ("flux_form_adv", :states), ("minmod_adv", :states),
    ("contracting_observed", :states), ("tgrad_photolysis", :states),
    ("forcing_bracket", :states), ("filtered_scan", :states),
    ("semiring_reduce", :states), ("tgrad_photolysis", :time),
    ("tgrad_named_steps", :time), ("tgrad_surface", :time), ("pre_operator", :states),
    ("array_ifelse", :states),
    ("array_ifelse_cells", :states),
    ("forcing_bracket", :forcing), ("forcing_bracket", :parameters),
    ("param_chain", :states), ("param_chain", :parameters),
    ("gated_column", :states), ("guarded_quotient", :states),
    ("product_support_hoisted", :states),
    ("hoist_inner_index", :states), ("zero_term_under_filter", :states),
    ("product_reduction_scan", :states),
    ("sum_terms", :states), ("sum_terms", :parameters),
    ("scalar_broadcast", :states), ("scalar_broadcast", :parameters), ("scalar_broadcast", :time),
    ("elementwise_operators", :states), ("elementwise_operators", :parameters),
    ("operator_cells", :states), ("operator_cells", :parameters),
)
_axistag(wrt::Symbol) = wrt == :states ? "" : ".$wrt"

# An equality-filtered `faq` is refused by EarthSciAST's native compiler until
# it implements §9.3's equality-filter scatter; the interpreter evaluates it.
function _eval_product(
        doc, model, u::AbstractDict, inputs::AbstractDict, t; params = nothing,
        compiler = :interpreter
    )
    f!, x0, p, _, vm = tw_build(
        EarthSciASTDiff.JSON3.read(stable_json(doc)); model_name = model, compiler
    )
    if params !== nothing
        for (k, v) in params
            @test getproperty(p, Symbol(k)) == v    # the goldens pin the defaults
        end
    end
    x = copy(x0)
    for (n, v) in u
        x[vm[String(n)]] = v
    end
    for (n, v) in inputs
        x[vm[n]] = v
    end
    du = zeros(length(x))
    f!(du, x, p, t)
    return n -> du[vm[n]]
end

_rowcells(g) = sort!([String(k) for k in keys(g.u)])
function _colcells(file, name, wrt, rows)
    wrt == :states && return rows
    wrt == :time && return ["t"]
    sv = sysview(file, first(keys(file.models)))
    return _column_names(jacobian_columns(sv; wrt = wrt))
end
_seed(n, a) = [sin(a * k + 0.4) for k in 1:n]

@testset "product documents: goldens" begin
    for (name, wrt) in PRODUCT_AXES
        file = fixture("$name.esm")
        for (kind, build) in (("jvp", jvp_document), ("vjp", vjp_document))
            doc, _ = build(file; wrt = wrt)
            @test stable_json(doc) ==
                read(joinpath(_PRODUCT_DIR, "$name$(_axistag(wrt)).$kind.evaldoc.json"), String)
        end
    end
    for (name, wrt) in SECOND_ORDER
        file = fixture("$name.esm")
        forms = wrt == (:states, :states) ? (:contract, :symmetric) : (:contract,)
        for form in forms
            doc, _ = hvp_document(file; stages = 2, wrt = wrt, form = form)
            kind = form == :contract ? "hvp" : "hvp-sym"
            @test stable_json(doc) ==
                read(joinpath(_PRODUCT_DIR, "$name.$(_pairtag(wrt)).$kind.evaldoc.json"), String)
        end
    end
end

@testset "product documents: J v and Jᵀ λ against the value goldens" begin
    for (name, wrt) in PRODUCT_AXES, sfx in ("", ".w0")
        path = joinpath(_PRODUCT_DIR, "$name$(_axistag(wrt))$sfx.jvals.json")
        isfile(path) || continue
        g = EarthSciASTDiff.JSON3.read(read(path, String))
        file = fixture("$name.esm")
        # the interpreter of EarthSciAST 0.21 reads no sum over an index set in
        # a definition that a definition refers to
        compiler = name == "operator_cells" ? :native : :interpreter
        rows = _rowcells(g)
        cols = _colcells(file, name, wrt, rows)
        J = zeros(length(rows), length(cols))
        ri = Dict(n => i for (i, n) in enumerate(rows))
        ci = Dict(n => i for (i, n) in enumerate(cols))
        for (r, c, v) in g.entries
            J[ri[String(r)], ci[String(c)]] += v
        end
        v = _seed(length(cols), 1.3)
        λ = _seed(length(rows), 0.7)
        doc, io = jvp_document(file; wrt = wrt)
        jv = _eval_product(
            doc, io.model, g.u, Dict(_doc_cell(io.v, c) => v[k] for (k, c) in enumerate(cols)),
            Float64(g.t); params = g.params, compiler
        )
        want = J * v
        for (k, r) in enumerate(rows)
            @test isapprox(jv(_doc_cell(io.jvp, r)), want[k]; rtol = 1.0e-10, atol = 1.0e-13)
        end
        doc, io = vjp_document(file; wrt = wrt)
        vj = _eval_product(
            doc, io.model, g.u, Dict(_doc_cell(io.lam, r) => λ[k] for (k, r) in enumerate(rows)),
            Float64(g.t); params = g.params, compiler
        )
        want = J' * λ
        for (k, c) in enumerate(cols)
            @test isapprox(vj(_doc_cell(io.vjp, c)), want[k]; rtol = 1.0e-10, atol = 1.0e-13)
        end
    end
end

@testset "product documents: the contraction against the value goldens" begin
    for (name, wrt) in SECOND_ORDER
        gd = EarthSciASTDiff.JSON3.read(
            read(joinpath(_PRODUCT_DIR, "$name.$(_pairtag(wrt)).hvals.json"), String),
            Dict{String, Any}
        )
        file = fixture("$name.esm")
        S = length(gd["pairs"])
        forms = wrt == (:states, :states) ? (:contract, :symmetric) : (:contract,)
        for form in forms
            doc, io = hvp_document(file; wrt = wrt, stages = S, form = form)
            inputs = Dict{String, Float64}()
            for (i, pr) in enumerate(gd["pairs"])
                for (r, x) in pr["mu"]
                    inputs[_doc_cell(io.mu[i], r)] = x
                end
                if pr["w"] isa Number
                    inputs[io.w[i]["t"]] = pr["w"]
                else
                    for (c, x) in pr["w"]
                        inputs[_doc_cell(io.w[i], c)] = x
                    end
                end
            end
            h = _eval_product(doc, io.model, gd["u"], inputs, Float64(gd["t"]))
            want = Dict{String, Float64}(String(n) => x for (n, x) in gd["g"])
            sv = sysview(file, first(keys(file.models)))
            a2 = wrt[2]
            cells = a2 == :states ? _column_names(
                    [(n, get(EarthSciASTDiff._ctx(sv).shapes, n, Int[])) for n in keys(io.hvp)]
                ) :
                _column_names(jacobian_columns(sv; wrt = a2))
            @test issubset(keys(want), cells)
            for c in cells
                @test isapprox(h(_doc_cell(io.hvp, c)), get(want, c, 0.0); rtol = 1.0e-10, atol = 1.0e-13)
            end
        end
    end
end

@testset "product documents: form" begin
    file = fixture("adv_interior.esm")
    doc, io = vjp_document(file)
    m = doc["models"]["VjpEval"]
    @test io == (model = "VjpEval", lam = Dict("u" => "_lam_u"), vjp = Dict("u" => "_vjp_u"))
    # the inputs are states with a zero derivative; the source's D(u) is zeroed
    for n in ("_lam_u", "_vjp_u")
        @test m["variables"][n] == Dict("type" => "unknown", "default" => 0.0, "shape" => ["x"])
    end
    rhs = only(eq["rhs"] for eq in m["equations"] if eq["lhs"] isa AbstractDict && eq["lhs"]["args"] == ["_vjp_u"])
    # two entries, a left fold of their terms; each column index is the row
    # name shifted, so each term is §9.3's gather form: the row box shifted
    # onto the column, no equality filter
    @test rhs["op"] == "+" && length(rhs["args"]) == 2
    for a in rhs["args"]
        @test a["op"] == "makearray" && a["values"][1] == 0.0
        f = a["values"][2]
        @test f["op"] == "faq" && f["output_idx"] == ["i"] && !haskey(f, "filter")
        @test a["regions"][2] == [f["ranges"]["i"]]
        @test f["ranges"]["i"] in ([1, 6], [3, 8])
    end
    # a column index that reads a contracted name keeps the scatter
    co = vjp_document(fixture("contracting_observed.esm"))[1]
    @test occursin("\"filter\"", stable_json(co))
    # names already taken get `_` appended
    sv = sysview(file, "Adv")
    d2 = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, "adv_interior.esm"), String), Dict{String, Any})
    d2["models"]["Adv"]["variables"]["_v_u"] = Dict("type" => "parameter", "default" => 0.0)
    _, io2 = jvp_document(EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d2)))
    @test io2.v["u"] == "_v_u_" && io2.jvp["u"] == "_jvp_u"
end

@testset "product documents: the ifelse guard makes every reduced name occur" begin
    # Reverse the four columns in c's sum so a shifted gather cannot apply.
    # The scatter reads k only in the column index, so its guard must mention k.
    path = joinpath(FIXTURES, "contracting_observed.esm")
    source = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    equations = source["models"]["ContractingObserved"]["equations"]
    c = only(eq["rhs"] for eq in equations if eq["lhs"] == "c")
    c["args"][2]["expr"]["args"][3] = Dict("op" => "-", "args" => Any[5, "k"])
    file = EarthSciAST.load_string(stable_json(source))
    doc, io = vjp_document(file)
    m = doc["models"][io.model]
    rhs = only(eq["rhs"] for eq in m["equations"] if eq["lhs"] isa AbstractDict && eq["lhs"]["args"] == [io.vjp["u"]])
    scatter = only(term for term in rhs["args"] if term["expr"]["op"] == "ifelse")
    reduced = only(setdiff(keys(scatter["ranges"]), scatter["output_idx"]))
    @test occursin(stable_json(reduced), stable_json(scatter["expr"]["args"][1]))
end

@testset "product documents: refusals" begin
    file = fixture("bd_chem.esm")
    @test_throws ArgumentError hvp_document(file; stages = 2, wrt = (:states, :parameters), form = :symmetric)
    @test_throws ArgumentError hvp_document(file; stages = 0)
    @test_throws ArgumentError hvp_document(file; stages = 2, form = :dense)
end

@testset "product documents: build-time extent decisions" begin
    using EarthSciASTDiff: _in_extent, _point_in_extent, _all_points, _rebuild
    i, k = VarExpr("i"), VarExpr("k")
    add(a, b) = OpExpr("+", ASTExpr[a, b]); sub(a, b) = OpExpr("-", ASTExpr[a, b])
    mul(a, b) = OpExpr("*", ASTExpr[a, b])
    one = NumExpr(1.0)
    rows(lo, hi) = Band([(lo, hi)], Union{String, Int}["i"], ASTExpr[i], one)
    walk(b, ci, n) = _all_points((_, _, c) -> all(1 .<= c .<= n), _rebuild(b; cidx = ci))
    # the bounds decide what a walk of every point would, both ways
    b = Band([(2, 7)], Union{String, Int}["i"], ASTExpr[i], one, [("k", 1, 3)])
    for e in (
            i, add(i, IntExpr(1)), sub(i, IntExpr(2)), add(i, k), sub(i, k),
            mul(IntExpr(2), i), sub(mul(IntExpr(2), i), k), sub(i, i), add(i, i),
        )
        for n in (5, 8, 10, 13)
            @test _in_extent(b, ASTExpr[e], [n]) === walk(b, ASTExpr[e], n)
        end
    end
    # a guard that drops the out-of-extent corner: decided by the walk
    gb = _rebuild(rows(1, 8); guard = OpExpr(">=", ASTExpr[i, IntExpr(2)]))
    @test _in_extent(gb, ASTExpr[sub(i, IntExpr(1))], [8]) === true
    @test _in_extent(rows(1, 8), ASTExpr[sub(i, IntExpr(1))], [8]) === false
    # an index through a table that is not `const` has no build-time answer
    gather = OpExpr("index", ASTExpr[VarExpr("tbl"), i])
    @test _in_extent(rows(1, 8), ASTExpr[gather], [8]) === nothing
    # a guard that is not closed cannot drop a point: only an all-inside box decides
    ob = _rebuild(rows(1, 8); guard = OpExpr(">", ASTExpr[VarExpr("u"), NumExpr(0.0)]))
    @test _in_extent(ob, ASTExpr[i], [8]) === true
    @test _in_extent(ob, ASTExpr[add(i, IntExpr(1))], [8]) === nothing
    # a real evaluation failure is not taken for "not closed"
    tbl = OpExpr("const", ASTExpr[]; value = [1, 2, 3])
    @test_throws BoundsError _in_extent(rows(1, 8), ASTExpr[OpExpr("index", ASTExpr[tbl, i])], [8])
    # a band with no index names: an open column index is §9.2's refusal,
    # not a raw evaluation error
    nb = Band([(3, 3)], Union{String, Int}[3], ASTExpr[OpExpr("index", ASTExpr[VarExpr("tbl"), IntExpr(2)])], one)
    @test_throws BandError _point_in_extent(nb, "v", nb.cidx, [8], :states)
    lit = Band([(3, 3)], Union{String, Int}[3], ASTExpr[IntExpr(9)], one)
    @test _point_in_extent(lit, "v", lit.cidx, [8], :states) === false
    @test_throws BandError _point_in_extent(lit, "v", lit.cidx, [8], :forcing)
    shut = _rebuild(lit; guard = OpExpr("<", ASTExpr[IntExpr(2), IntExpr(1)]))
    @test _point_in_extent(shut, "v", shut.cidx, [8], :forcing) === false   # no point
end

@testset "jacobian_document of a flattened system declares its content's version" begin
    flat = flatten(fixture("minmod_adv.esm"))
    doc = jacobian_document(flat)
    @test EarthSciASTDiff._has_units((doc["models"], doc["jacobians"]))
    @test doc["esm"] == "1.2.0"
    @test jacobian_document(flatten(fixture("bd_chem.esm")))["esm"] == "1.1.0"
end

@testset "jac_prototype keeps its docstring" begin
    @test occursin("freshly zeroed sparse prototype", string(@doc jac_prototype))
end

# The reverse sweep (spec §9.1): `param_chain` has N scalar parameters
# feeding a scalar observed `s`, which feeds an L-level chain of array
# observed read by four state rows. Each node's cotangent is formed once, so
# a product document grows with the size of the right-hand side (each extra
# parameter adds one term to `s`, each extra level one observed), never with
# the number of parameters times the levels they reach.
function _param_chain(N::Int, L::Int)
    d = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, "param_chain.esm"), String), Dict{String, Any})
    m = d["models"]["Chain"]
    V = m["variables"]
    for k in collect(keys(V))
        (startswith(k, "k") || (startswith(k, "o") && k != "o")) && delete!(V, k)
    end
    for i in 1:N
        V["k$i"] = Dict{String, Any}("type" => "parameter", "default" => round(0.3 + 0.11 * i; digits = 4))
    end
    for l in 1:L
        V["o$l"] = Dict{String, Any}("type" => "unknown", "shape" => ["x"])
    end
    o(op, args...) = Dict{String, Any}("op" => op, "args" => Any[args...])
    ix(v, i...) = o("index", v, i...)
    faq(e) = Dict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => ["i"],
        "ranges" => Dict("i" => Dict("from" => "x")), "expr" => e
    )
    terms = Any[isodd(i) ? o("*", round(1 / i; digits = 6), "k$i", o("exp", o("*", -0.1, "k$i"))) : o("*", "k$i", "k$i") for i in 1:N]
    push!(terms, o("*", 0.05, "t"))
    eqs = Any[Dict{String, Any}("lhs" => "s", "rhs" => foldl((a, b) -> o("+", a, b), terms))]
    push!(eqs, Dict{String, Any}("lhs" => "o1", "rhs" => faq(o("+", o("*", "s", ix("A", "i")), "k1"))))
    for l in 2:L
        p = ix("o$(l - 1)", "i")
        rhs = iseven(l) ? o("+", o("*", p, o("exp", o("*", -0.2, p))), o("*", "s", p)) :
            o("+", p, o("*", o("*", p, p), "k2"))
        push!(eqs, Dict{String, Any}("lhs" => "o$l", "rhs" => faq(rhs)))
    end
    # the state equations, reading the last two levels and `o2`
    for eq in m["equations"]
        eq["lhs"] isa AbstractDict || continue
        s = stable_json(eq)
        s = replace(s, "\"o4\"" => "\"o$L\"", "\"o3\"" => "\"o$(L - 1)\"")
        push!(eqs, EarthSciASTDiff.JSON3.read(s, Dict{String, Any}))
    end
    m["equations"] = eqs
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end

@testset "product documents: a reverse sweep, sized by the right-hand side" begin
    sz(doc) = length(stable_json(doc))
    builds = (
        f -> sz(first(vjp_document(f; wrt = :parameters))),
        f -> sz(first(jvp_document(f; wrt = :parameters))),
        f -> sz(first(hvp_document(f; stages = 1, wrt = (:states, :parameters)))),
        f -> sz(first(hvp_document(f; stages = 1, wrt = (:time, :parameters)))),
    )
    sizes = Dict((N, L) => [g(_param_chain(N, L)) for g in builds] for N in (4, 16, 64), L in (4, 8))
    for k in eachindex(builds)
        # bytes per extra parameter: one term of `s` and its cotangent's
        # read, the same at either chain length (a composed form adds a
        # chain of L intermediates per parameter: thousands of bytes, growing
        # with L)
        slope(L) = (sizes[(64, L)][k] - sizes[(16, L)][k]) / 48
        @test slope(4) < 600
        @test slope(8) <= 1.05 * slope(4) + 10
        @test (sizes[(16, 4)][k] - sizes[(4, 4)][k]) / 12 <= 1.05 * slope(4) + 10
    end
    # each extra level adds a constant amount, whatever the number of parameters
    for N in (4, 64)
        s4, s8, s16 = (first(builds)(_param_chain(N, L)) for L in (4, 8, 16))
        @test (s16 - s8) <= 1.05 * 2 * (s8 - s4) + 100
    end
end

@testset "a 1,000-term cotangent is one flat sum folded in order" begin
    # Rows 16–18 hold `1e16, -1e16, 1`: `1` as the left fold in row order, `0`
    # in any order that adds the `1` before the cancellation.
    rows = ["r" * lpad(i, 4, '0') for i in 0:999]
    arr = Dict("type" => "unknown", "shape" => ["x"])
    state = Dict("type" => "unknown", "shape" => ["x"], "default" => 0.0)
    deriv(n) = Dict("op" => "D", "args" => [n], "wrt" => "t")
    read(n) = Dict(
        "op" => "faq", "args" => [], "output_idx" => ["i"],
        "ranges" => Dict("i" => Dict("from" => "x")),
        "expr" => Dict("op" => "index", "args" => [n, "i"])
    )
    vars = Dict{String, Any}("o" => arr, "u" => state)
    eqs = Any[Dict("lhs" => deriv("u"), "rhs" => 0.0), Dict("lhs" => "o", "rhs" => read("u"))]
    for r in rows
        vars[r] = state
        push!(eqs, Dict("lhs" => deriv(r), "rhs" => read("o")))
    end
    src = Dict(
        "esm" => "1.1.0", "metadata" => Dict("name" => "Wide array cotangent"),
        "index_sets" => Dict("x" => Dict("kind" => "interval", "size" => 2)),
        "models" => Dict("M" => Dict("variables" => vars, "equations" => eqs))
    )
    doc, io = vjp_document(EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(src)))
    m = io.model
    sum = only(eq["rhs"] for eq in doc["models"][m]["equations"] if eq["lhs"] == "_vbar_o")
    @test sum["op"] == "+"
    @test length(sum["args"]) == length(rows)
    @test all(t -> !(t isa AbstractDict) || t["op"] != "+", sum["args"])
    inputs = Dict(io.lam[r] * "[1]" => v for (r, v) in zip(rows[16:18], (1.0e16, -1.0e16, 1.0)))
    du = _eval_product(doc, m, Dict{String, Float64}(), inputs, 0.0)
    @test du(io.vjp["u"] * "[1]") === 1.0
end

@testset "product documents preserve structural zeros through sweeps" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_support.esm"))
    doc, io = jvp_document(file; model_name = "Support")
    val = _eval_product(doc, io.model, Dict(), Dict(io.v["u"] * "[1]" => 1.0), 0.0)
    @test val(io.jvp["r"]) == 0.0
    @test val(io.jvp["s"]) == 0.5

    doc, io = vjp_document(file; model_name = "Support")
    val = _eval_product(doc, io.model, Dict(), Dict(io.lam["s"] => 1.0, io.lam["r"] => 1.0), 0.0)
    @test [val(io.vjp["u"] * "[$i]") for i in 1:2] == [0.5, 0.0]

    for form in (:contract, :symmetric)
        doc, io = hvp_document(file; model_name = "Support", stages = 1, form)
        vals = Dict(
            io.mu[1]["s"] => 1.0, io.mu[1]["r"] => 1.0, io.w[1]["u"] * "[1]" => 1.0,
            io.w[1]["u"] * "[2]" => 1.0, io.w[1]["v"] * "[2]" => 1.0
        )
        val = _eval_product(doc, io.model, Dict(), vals, 0.0)
        @test [val(io.hvp["u"] * "[$i]") for i in 1:2] == [-0.25, 0.0]
        @test [val(io.hvp["v"] * "[$i]") for i in 1:2] == [0.0, 0.0]
    end

end

@testset "a coefficient's inactive branch is zero over a nonfinite cotangent" begin
    # `g = ifelse(u > 1, u, 0)`: at cell 1 the guard is inactive, and the
    # cotangent of `g[1]` is infinite (`sqrt` at zero). The guard's literal
    # zero holds over it (§9.1): every product is exactly zero there.
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_support_folded.esm"))
    doc, io = vjp_document(file)
    val = _eval_product(doc, io.model, Dict(), Dict(io.lam["s"] => 1.0, io.lam["r"] => 1.0), 0.0)
    @test [val(io.vjp["u"] * "[$i]") for i in 1:2] == [0.0, 4.0]

    doc, io = jvp_document(file)
    val = _eval_product(doc, io.model, Dict(), Dict(io.v["u"] * "[$i]" => 1.0 for i in 1:2), 0.0)
    @test (val(io.jvp["s"]), val(io.jvp["r"])) == (0.0, 4.0)

    for form in (:contract, :symmetric)
        doc, io = hvp_document(file; stages = 1, form)
        vals = Dict(
            io.mu[1]["s"] => 1.0, io.mu[1]["r"] => 1.0,
            io.w[1]["u"] * "[1]" => 1.0, io.w[1]["u"] * "[2]" => 1.0
        )
        val = _eval_product(doc, io.model, Dict(), vals, 0.0)
        @test [val(io.hvp["u"] * "[$i]") for i in 1:2] == [0.0, 2.0]
    end
end

@testset "support tests read hoisted conditions" begin
    # `o` clamps a sum of products: the branch conditions of its derivative
    # are hoisted. The folded guards read them from the hoisted observed, so
    # the clamp's operand (holding 0.375) is written only where `o` and the
    # hoisted observed are defined and in the coefficient values, and no
    # support mask is written.
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_support_hoisted.esm"))
    hvp = hvp_document(file; stages = 1)
    for (doc, _) in (jvp_document(file), vjp_document(file), hvp)
        m = only(values(doc["models"]))
        @test !any(eq -> eq["lhs"] isa String && occursin("_support_", eq["lhs"]), m["equations"])
        @test count("0.375", stable_json(doc)) <= 5
    end

    # At the fixture defaults, cells 1 and 3 are clamped and cell 2 is
    # interior. Seed D(u) = v*o in each cell and differentiate along u.
    # At cell 2, v*∂²o/∂u² = 1 and ∂o/∂u + v*∂²o/∂u∂v = 3.
    # A clamped cell contributes zero even with a nonfinite direction.
    for (doc, io) in (hvp, hvp_document(file; stages = 1, cse = false))
        inputs = Dict(_doc_cell(io.mu[1], "u[$i]") => 1.0 for i in 1:3)
        for (i, w) in enumerate((Inf, 1.0, Inf))
            inputs[_doc_cell(io.w[1], "u[$i]")] = w
        end
        val = _eval_product(doc, io.model, Dict(), inputs, 0.0)
        @test [val(_doc_cell(io.hvp, "u[$i]")) for i in 1:3] == [0.0, 1.0, 0.0]
        @test [val(_doc_cell(io.hvp, "v[$i]")) for i in 1:3] == [0.0, 3.0, 0.0]
    end
end

@testset "inactive coefficient guards zero intermediate tangents" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_guarded_tangent.esm"))
    doc, io = jvp_document(file)
    for (u, want) in ((0.5, 0.0), (4.0, 0.5))
        val = _eval_product(doc, io.model, Dict("u" => u), Dict(io.v["u"] => 1.0), 0.0)
        @test val(io.jvp["r"]) == want
    end
    for form in (:contract, :symmetric)
        hdoc, hio = hvp_document(file; stages = 1, form)
        inputs = Dict(only(hio.mu)["r"] => 1.0, only(hio.w)["u"] => 1.0)
        for (u, want) in ((0.5, 0.0), (4.0, 0.25))
            val = _eval_product(hdoc, hio.model, Dict("u" => u), inputs, 0.0)
            @test val(hio.hvp["v"]) == want
        end
    end
end

@testset "VJP keeps shared coefficient conditions inside band filters" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_filtered_condition.esm"))
    doc, io = vjp_document(file)
    inputs = Dict(io.lam["u"] * "[$i]" => 1.0 for i in 1:3)
    val = _eval_product(doc, io.model, Dict(), inputs, 0.0)
    @test [val(io.vjp["u"] * "[$i]") for i in 1:3] == [0.0, 1.0, 0.0]
    @test [val(io.vjp["v"] * "[$i]") for i in 1:3] == [0.0, 2.0, 0.0]
end

@testset "support tests share a condition inside a hoisted guard" begin
    file = fixture("semiring_reduce.esm")
    # The filtered min used by the whole-guard coefficient and by both
    # output gates is defined once.
    min_filter = """{"args":[{"args":["c","k"],"op":"index"},0.3],"op":">"}"""
    for form in (:contract, :symmetric)
        doc, _ = hvp_document(file; stages = 2, form)
        @test count("\"filter\":$min_filter", stable_json(doc)) == 1
    end
end

@testset "product support preserves lazy coefficient branches" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_support_guards.esm"))
    doc, io = vjp_document(file; model_name = "Nested")
    # The u and y coefficients share the inner comparison, which reads log(x)
    # only inside x > 0. No eager buffer may evaluate that guarded arithmetic.
    for eq in only(values(doc["models"]))["equations"]
        eq["lhs"] isa String && startswith(eq["lhs"], "Jcse") || continue
        rhs = stable_json(eq["rhs"])
        @test !any(op -> occursin("\"op\":\"$op\"", rhs), ("log", "sin", "cos"))
    end
    u = Dict("x[$i]" => x for (i, x) in enumerate((-1.0, 1.0, 0.25)))
    inputs = Dict(io.lam["u"] * "[$i]" => 2.0 for i in 1:3)
    val = _eval_product(doc, io.model, u, inputs, 0.0; compiler = :native)
    @test [val(io.vjp["u"] * "[$i]") for i in 1:3] == [0.0, 2.0, 0.0]
    @test [val(io.vjp["y"] * "[$i]") for i in 1:3] == [0.0, 4.0, 0.0]
end

@testset "direct JVP only counts emitted support tests" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_support_guards.esm"))
    doc, _ = jvp_document(file; model_name = "Direct")
    @test stable_json(doc) == stable_json(first(jvp_document(file; model_name = "Direct", cse = false)))
end

@testset "HVP support at hoisted clamp conditions" begin
    file = fixture("product_support_hoisted.esm")
    for form in (:contract, :symmetric)
        doc, io = hvp_document(file; stages = 1, form)
        mu, w = only(io.mu), only(io.w)
        inputs = Dict(
            mu["u"] * "[2]" => 1.0,
            mu["v"] * "[1]" => Inf, mu["v"] * "[3]" => Inf,
            (w["u"] * "[$i]" => 1.0 for i in 1:3)...
        )
        val = _eval_product(doc, io.model, Dict(), inputs, 0.0)
        # Only cell 2 is inside the clamp. For D(u) = v * o there,
        # the Hessian column along u is (2v, 2u + 2v).
        @test [val(io.hvp["u"] * "[$i]") for i in 1:3] == [0.0, 1.0, 0.0]
        @test [val(io.hvp["v"] * "[$i]") for i in 1:3] == [0.0, 3.0, 0.0]
    end
end

@testset "mixed products differentiate only relevant second-axis rows" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_mixed_gamma.esm"))
    doc, io = hvp_document(file; stages = 1, wrt = (:states, :parameters))
    val = _eval_product(doc, io.model, Dict(), Dict(io.mu[1]["u"] => 1.0, io.w[1]["u"] => 1.0), 0.0)
    @test val(io.hvp["p"]) == 0.0
end

@testset "product gather shifts nested operator bindings" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "product_shifted_ref.esm"))
    doc, io = vjp_document(file; cse = false)
    val = _eval_product(doc, io.model, Dict(), Dict(io.lam["u"] * "[$i]" => 1.0 for i in 1:3), 0.0)
    @test [val(io.vjp["u"] * "[$i]") for i in 1:3] == [0.0, 12.0, 27.0]
end

# A stencil definition applied to several fields (spec §3.6, §9.1 use nodes,
# §9.3 adjoint terms): the `Jᵀλ` document reads each use through the
# definition's adjoint definition, written once, and gives the sums of the
# composed form.
@testset "Jᵀλ through use nodes and adjoint definitions" begin
    flat = EarthSciAST.flatten(fixture("coupled_chem_advection.esm"))
    sv = sysview(flat)
    for wrt in (:states, :parameters)
        tag = wrt == :states ? "" : ".$wrt"
        doc, io = vjp_document(flat; wrt = wrt)
        s = stable_json(doc)
        @test s == read(joinpath(_PRODUCT_DIR, "coupled_chem_advection$tag.vjp.evaldoc.json"), String)
        @test occursin("central_grad_lon_zero_grad_bc.vjp_", s)
        @test occursin("_vbar_central_grad_lon_zero_grad_bc_use1", s)
        # an adjoint definition is regenerated from its name alone, as a
        # fresh view of the system reads it
        ops = doc["models"][io.model]["operators"]
        L = sysview(EarthSciAST.flatten(fixture("coupled_chem_advection.esm"))).refs
        for n in keys(ops)
            occursin(".vjp_", n) || continue
            d = EarthSciASTDiff._def!(L, n)
            @test stable_json(d.entry) == stable_json(ops[n])
        end
        # the composed form (no use nodes) of the same pass; the parameter
        # axis's outputs read the stencil's value inside a reduction, which
        # the interpreter does not lift, so its values are checked on the
        # states axis only
        wrt == :states || continue
        info = EarthSciASTDiff._rec_info(sv)
        pp = EarthSciASTDiff._product_pass(sv, wrt, nothing, info; uses = false)
        cdoc, cio = EarthSciASTDiff._vjp_document(sv, pp, nothing)
        @test !occursin(".vjp_", stable_json(cdoc))
        g = EarthSciASTDiff.JSON3.read(read(joinpath(_PRODUCT_DIR, "coupled_chem_advection.jvals.json"), String))
        rows = _rowcells(g)
        λ = Dict(r => sin(0.7 * k + 0.4) for (k, r) in enumerate(rows))
        vals = map(((doc, io), (cdoc, cio))) do (d, i)
            _eval_product(d, i.model, g.u, Dict(_doc_cell(i.lam, r) => x for (r, x) in λ), Float64(g.t))
        end
        cols = rows
        for c in cols
            @test isapprox(vals[1](_doc_cell(io.vjp, c)), vals[2](_doc_cell(cio.vjp, c)); rtol = 1.0e-12, atol = 1.0e-14)
        end
        # and Jᵀλ of the value golden
        J = Dict{Tuple{String, String}, Float64}()
        for (r, c, v) in g.entries
            J[(String(r), String(c))] = get(J, (String(r), String(c)), 0.0) + v
        end
        for c in cols
            want = sum((get(J, (r, c), 0.0) * λ[r] for r in rows); init = 0.0)
            @test isapprox(vals[1](_doc_cell(io.vjp, c)), want; rtol = 1.0e-10, atol = 1.0e-13)
        end
    end
end

# The `Jᵀλ` document written without stencil nodes: every use composed over
# D's own bands (§9.1), the oracle of the sweep through them.
function _unswept_vjp(file, wrt)
    sv, _ = EarthSciASTDiff._sv_src(file, nothing)
    pp = EarthSciASTDiff._product_pass(sv, wrt, nothing, EarthSciASTDiff._rec_info(sv); uses = true)
    return EarthSciASTDiff._vjp_document(sv, pp, nothing)
end

# The document under test runs on EarthSciAST's default compiler, its oracle on
# the interpreter. Before EarthSciAST 0.23.0 (its 7e4a45920) the interpreter
# puts a named array's definition where a reference binds the name, and refuses
# some references then; the reverse product of two chained array operators
# meets that without stencil nodes too.
@testset "the reverse sweep through stencil nodes" begin
    for (name, nodes) in (
                "shared_stencil" => ["face", "slope"], "indexed_stencil" => ["rec", "wt"],
                "repeated_values" => ["weno5", "weno5_part1", "weno5_part3"],
                "scoped_stencils" => ["mid"], "sum_terms_ref" => [],
            ), wrt in (:states, :parameters)
        file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "$name.esm"))
        doc, io = vjp_document(file; wrt)
        tag = wrt == :states ? "" : ".$wrt"
        @test stable_json(doc) == read(joinpath(_PRODUCT_DIR, "$name$tag.vjp.evaldoc.json"), String)
        vars = keys(doc["models"][io.model]["variables"])
        # one cotangent per cell of each shared definition, nothing composed
        for S in nodes
            @test any(v -> occursin(Regex("^_vbar_.*_node\\d_$S\$"), v), vars)
        end
        # the composed parameter products of these hold a scalar sum over an
        # array definition's cells, which EarthSciAST's pointwise lift
        # refuses: the forward product below is their oracle
        name in ("repeated_values", "scoped_stencils") && wrt == :parameters && continue
        plain, pio = _unswept_vjp(file, wrt)
        @test !any(contains(".node_"), keys(plain["models"][pio.model]["operators"]))
        cells(d, names) = begin
            _, _, _, _, vm = tw_build(EarthSciASTDiff.JSON3.read(stable_json(d)); model_name = "VjpEval", compiler = :native)
            sort!([String(k) for k in keys(vm) if any(n -> k == n || startswith(k, n * "["), values(names))])
        end
        lam, out = cells(doc, io.lam), cells(doc, io.vjp)
        src = _doc_source(file, first(keys(file.models)), NamedTuple())
        near = Dict(r => 1.1 * src.u0[k] + 0.013 * k for (k, r) in enumerate(src.rownames))
        hot = src.rownames[6]
        # the defaults hold ties of the limiter's guard; a cell not finite and
        # zero cotangents: the same cells are not finite either way
        for (u, l) in (
                (Dict(), k -> 1.0 + 0.1k), (near, k -> isodd(k) ? 1.0 : -0.5), (near, k -> 0.0),
                (merge(near, Dict(hot => NaN)), k -> Float64(k % 2)),
                (merge(near, Dict(hot => Inf)), k -> Float64(k % 3 == 0)),
            )
            inputs = Dict(n => l(k) for (k, n) in enumerate(lam))
            a = _eval_product(doc, io.model, u, inputs, 0.0; compiler = :native)
            b = _eval_product(plain, pio.model, u, inputs, 0.0)
            for n in out
                @test isfinite(a(n)) == isfinite(b(n))
                isfinite(a(n)) && isfinite(b(n)) && @test a(n) ≈ b(n) rtol = 1.0e-11 atol = 1.0e-12
            end
        end
    end
end

# Which sums are written through the array of their terms (§9.3), and that a
# definition's name alone writes it again.
@testset "sum terms: which sums, and their definitions" begin
    ops(d, io) = get(d["models"][io.model], "operators", Dict())
    cots(d, io) = sort!([String(k) for k in keys(d["models"][io.model]["variables"]) if occursin(r"^_vbar_.*_terms\d+$", k)])
    guarded = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "support", "guarded_sum.esm"))
    doc, io = vjp_document(guarded)
    @test isempty(cots(doc, io))
    # the branch no row reaches keeps its sum, the one row 1 reaches does not
    nested = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "support", "nested_guards.esm"))
    doc, io = vjp_document(nested)
    @test cots(doc, io) == ["_vbar_q_terms1"]
    u = Dict("q[$i]" => -1.0 for i in 1:4)
    g = _eval_product(doc, io.model, u, Dict("$(io.lam["q"])[$i]" => 1.0 for i in 1:4), 0.0; compiler = :native)
    @test [g("$(io.vjp["q"])[$i]") for i in 1:4] ≈ [-9.0, -18.0, -18.0, -9.0]
    doc, io = vjp_document(fixture("sum_terms.esm"))
    @test cots(doc, io) == ["_vbar_$(v)_terms1" for v in ("a", "b", "d", "h")]
    doc, io = vjp_document(fixture("sum_terms_ref.esm"))
    names = keys(ops(doc, io))
    @test any(startswith("interp.summed.v@6,6x4"), names)
    @test !any(startswith("layer.summed"), names)
    # a field read at the number an argument gives: no loop over that axis
    @test !occursin("_oh1", stable_json(doc))
    sv = sysview(fixture("sum_terms_ref.esm"), "M")
    EarthSciASTDiff._with_layer(sv.refs) do
        # `outer` has the terms of its own sum and those of the definition inside
        d = EarthSciASTDiff._def!(sv.refs, "outer.summed.v@6,6x4")
        @test d.params == ["v", "w", "_s1", "_s2"] || d.params == ["w", "_s1", "_s2"]
        @test EarthSciASTDiff._def!(sv.refs, "interp.terms1.v@6,6x4").rank == 1
        @test_throws BandError EarthSciASTDiff._def!(sv.refs, "layer.summed.z@4x3")
        @test_throws BandError EarthSciASTDiff._def!(sv.refs, "interp.terms1.nope@6,6x4")
    end
end

@testset "sum terms: definition registration scales with the number of sums" begin
    function registration(n)
        sv = sysview(fixture("sum_terms_ref.esm"), "M")
        EarthSciASTDiff._with_layer(sv.refs) do
            outer = EarthSciASTDiff._def!(sv.refs, "outer")
            ref, term = outer.body.expr_body.args
            # Each local sum gets its own definition. Repeated nested references
            # all pass the same additional parameter.
            args = vcat(fill(term, n), ASTExpr[ref, ref])
            outer.body = EarthSciAST.reconstruct(outer.body; expr_body = OpExpr("+", args))
            d = EarthSciASTDiff._def!(sv.refs, "outer.summed.v@6,6x4")
            return count(p -> startswith(p, "_s"), d.params)
        end
    end
    @test registration(4) == 5
    small = @allocated registration(16)
    @test (@allocated registration(64)) < 7 * small
end

@testset "stencil nodes: scalar parameters against the forward product" begin
    for (name, states, n, ps) in (
            ("repeated_values", ("u", "m"), 12, ("c", "uin", "eps", "dx")),
            ("scoped_stencils", ("u", "v", "w", "m", "n", "r"), 8, ("c",)),
        )
        file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "$name.esm"))
        rev, vio = vjp_document(file; wrt = :parameters)
        fwd, jio = jvp_document(file; wrt = :parameters)
        cells = [(v, i) for v in states for i in 1:n]
        for (l, scale) in ((i -> 1.0 + 0.1i, 1.0), (i -> isodd(i) ? 1.0 : -0.5, 1.07), (i -> 0.0, 1.0))
            u = Dict("$v[$i]" => scale * (1.3 + sin(1.7i + length(v) + (v == "m"))) for (v, i) in cells)
            lam = Dict(c => l(k) for (k, c) in enumerate(cells))
            g = _eval_product(rev, vio.model, u, Dict("$(vio.lam[v])[$i]" => lam[(v, i)] for (v, i) in cells), 0.0; compiler = :native)
            for p in ps
                f = _eval_product(fwd, jio.model, u, Dict(n => Float64(q == p) for (q, n) in jio.v), 0.0)
                want = sum(lam[(v, i)] * f("$(jio.jvp[v])[$i]") for (v, i) in cells)
                @test g(vio.vjp[p]) ≈ want rtol = 1.0e-11 atol = 1.0e-13
            end
        end
    end
end

# Names and references a sweep must keep apart (`scoped_stencils` holds their
# values against the composed product).
@testset "stencil nodes: names and references" begin
    layer(path) = sysview(EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", path)), "M")
    swept(sv, name, tag) = begin
        D = EarthSciASTDiff._def!(sv.refs, name)
        EarthSciASTDiff._sweep_def!(sv.refs, D, EarthSciASTDiff._parse_shape_tag(D, tag, name))
    end
    sv = layer("valid/scoped_stencils.esm")
    EarthSciASTDiff._with_layer(sv.refs) do
        # `first` reads `mid` at two literal cells of a region one cell thick:
        # the offsets 0 and 1 of the other cells' reference
        w = swept(sv, "ends", "8")
        @test [(x.S, x.ext) for x in w.nodes] == [("mid", [7])]
        # `mid` at its own value cannot be read from an array of itself
        @test swept(sv, "nested", "8") === nothing
        # `row`'s sum has an index `k`, the name its parameter is given
        @test swept(sv, "summed", "8") === nothing
        # the region's index is `_n1`
        @test only(swept(sv, "named", "8").nodes).param == "_n1_"
        # and so is that of a sum in a scalar definition that reads one
        @test only(swept(sv, "tallied", "8").nodes).param == "_n1"
        @test EarthSciASTDiff._def!(sv.refs, "tally.on@mid").params == ["q", "_n1_"]
    end
    # A filter that reads an index may keep a body from the cells it cannot be
    # evaluated at; one that does not leaves the region as it is.
    src = read(joinpath(_PRODUCT_DIR, "..", "support", "projected_stencil.esm"), String)
    for (f, n) in ("\"mask\"" => 1, "\"i\"" => 0)
        x = sysview(EarthSciAST.load_string(replace(src, "\"args\": [\"mask\", 0]" => "\"args\": [$f, 1]")), "M")
        EarthSciASTDiff._with_layer(x.refs) do
            w = swept(x, "grid", "4,4")
            @test (w === nothing ? 0 : length(w.nodes)) == n
        end
    end
    # An array definition inside a definition is evaluated as written.
    sv = layer("support/nested_array_stencil.esm")
    EarthSciASTDiff._with_layer(sv.refs) do
        @test [x.S for x in swept(sv, "through", "8").nodes] == ["scaled"]
        @test EarthSciASTDiff._def!(sv.refs, "scaled.on@mid").params == ["q", "_n1"]
    end
    # no integer to read as an offset
    @test EarthSciASTDiff._affine(OpExpr("-", ASTExpr[VarExpr("x"), NumExpr(1.0e30)])) === nothing
end

@testset "stencil nodes: projected regions" begin
    path = joinpath(_PRODUCT_DIR, "..", "support", "projected_stencil.esm")
    sv = sysview(EarthSciAST.load_path(path), "M")
    EarthSciASTDiff._with_layer(sv.refs) do
        D = EarthSciASTDiff._def!(sv.refs, "grid")
        sk = EarthSciASTDiff._parse_shape_tag(D, "4,4", "grid")
        w = EarthSciASTDiff._sweep_def!(sv.refs, D, sk)
        # The two rows store b[1:4] and a[1:3] squared on the same axis.
        @test only(w.nodes).ext == [7]
        row = EarthSciASTDiff._def!(sv.refs, "grid.swept1@4,4").body
        @test row.filter.args[1] == VarExpr("wet")
        @test row.expr_body.args[1].args[2] == VarExpr("i")
    end

    # The enclosing mask parameter now shares the row index's name.
    src = replace(read(path, String), "wet" => "i")
    sv = sysview(EarthSciAST.load_string(src), "M")
    EarthSciASTDiff._with_layer(sv.refs) do
        D = EarthSciASTDiff._def!(sv.refs, "grid")
        sk = EarthSciASTDiff._parse_shape_tag(D, "4,4", "grid")
        @test EarthSciASTDiff._sweep_def!(sv.refs, D, sk) === nothing
    end
end

@testset "stencil nodes: discovery on long chains" begin
    path = joinpath(_PRODUCT_DIR, "..", "support", "projected_stencil.esm")
    sv = sysview(EarthSciAST.load_path(path), "M")
    ctx = EarthSciASTDiff._rec_info(sv).ctx
    obs = EarthSciASTDiff.OrderedDict("o$i" => VarExpr("o$(i - 1)") for i in 1000:-1:1)
    obs["p"] = VarExpr("o1000")
    sweep() = EarthSciASTDiff._stencil_view(sv, :time, nothing, (; ctx, obs))
    @test sweep() === sv
    obs["o0"] = VarExpr("t")
    @test sweep() !== sv

    S = EarthSciASTDiff._def!(sv.refs, "square")
    function allocated(n)
        S.body = foldl((x, _) -> OpExpr("sin", ASTExpr[x]), 1:n; init = VarExpr("v"))
        return @allocated EarthSciASTDiff._name_parts!(sv.refs, S)
    end
    allocated(8)
    @test allocated(256) < 8 * allocated(64)
end

@testset "stencil nodes: many references through one scalar definition" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "indexed_stencil.esm")
    function allocated(n)
        L = sysview(EarthSciAST.load_path(path), "M").refs
        E = EarthSciASTDiff
        E._with_layer(L) do
            W = E._SweepWalk(L, E._def!(L, "weno"), Set(["beta"]))
            wt = E._def!(L, "wt")
            wt.body = OpExpr(
                "+", ASTExpr[
                    E._ref_node(L, "beta", Dict{String, ASTExpr}("q" => VarExpr("q"), "i" => IntExpr(i)))
                        for i in 1:n
                ]
            )
            rec = E._def!(L, "rec")
            return @allocated E._on_nodes!(W, rec)
        end
    end
    allocated(8)
    @test allocated(256) < 8 * allocated(64)
end

@testset "stencil nodes: which definitions, and where" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "indexed_stencil.esm")
    source() = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    function swept(src, tag = "12,,")
        sv = sysview(EarthSciAST.load_string(stable_json(src)), "M")
        EarthSciASTDiff._with_layer(sv.refs) do
            D = EarthSciASTDiff._def!(sv.refs, "weno")
            EarthSciASTDiff._sweep_def!(sv.refs, D, EarthSciASTDiff._parse_shape_tag(D, tag, "weno")), sv.refs
        end
    end
    w, L = swept(source())
    # `beta` is evaluated once per cell of `wt`: composed. The boundary
    # region's `rec` at the literal cell 2 is a reference of its own: one cell
    # past the 10 of the interior, and two past the 11 of `wt`
    @test [(x.S, x.ext) for x in w.nodes] == [("rec", [11]), ("wt", [13])]
    # a definition written again from its name alone
    sv = sysview(EarthSciAST.load_path(path), "M")
    EarthSciASTDiff._with_layer(sv.refs) do
        for n in ("weno.node_rec@12,,", "weno.swept@12,,", "rec.on@wt")
            @test stable_json(EarthSciASTDiff._def!(sv.refs, n).entry) == stable_json(L.derived[n])
        end
    end
    # under a branch of an `ifelse` a definition is evaluated only there
    src = source()
    ops = src["models"]["M"]["operators"]
    ops["rec"]["body"] = Dict("op" => "ifelse", "args" => Any[Dict("op" => ">", "args" => Any["eps", 1]), 0.0, ops["rec"]["body"]])
    @test [x.S for x in first(swept(src)).nodes] == ["rec"]
    # one evaluation per cell: nothing is shared
    src = source()
    src["models"]["M"]["operators"]["weno"]["body"] = Dict(
        "op" => "faq", "args" => Any[], "output_idx" => Any["i"], "ranges" => Dict("i" => Any[1, 12]),
        "expr" => Dict(
            "op" => "apply_operator", "args" => Any[], "name" => "beta",
            "bindings" => Dict("q" => "q", "i" => "i")
        )
    )
    @test first(swept(src, "12")) === nothing
end

@testset "stencil nodes: the repeated values of a definition's body" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "repeated_values.esm")
    source() = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    o(op, args...) = Dict{String, Any}("op" => op, "args" => Any[args...])
    function swept(src)
        sv = sysview(EarthSciAST.load_string(stable_json(src)), "M")
        EarthSciASTDiff._with_layer(sv.refs) do
            D = EarthSciASTDiff._def!(sv.refs, "ddx")
            tag = join([p == "q" ? "12" : "" for p in D.params if p in D.array || p in D.structural], ",")
            EarthSciASTDiff._sweep_def!(sv.refs, D, EarthSciASTDiff._parse_shape_tag(D, tag, "ddx")), sv.refs
        end
    end
    part(w) = [x.S for x in w.nodes]
    w, L = swept(source())
    @test "weno5" in part(w) && "weno5.part1" in part(w)
    # every value of the reconstruction is over the same cells
    @test allunique(part(w)) && length(unique([x.ext for x in w.nodes])) == 1
    # definitions written again from their names alone, and the source's own
    # definition unchanged
    sv = sysview(EarthSciAST.load_path(path), "M")
    EarthSciASTDiff._with_layer(sv.refs) do
        on = only(k for k in keys(L.derived) if startswith(k, "weno5.on@"))
        for n in ("weno5.part2", "ddx.node_weno5.part1@12,,", on)
            @test stable_json(EarthSciASTDiff._def!(sv.refs, n).entry) == stable_json(L.derived[n])
        end
        @test !occursin("part", stable_json(EarthSciASTDiff._def!(sv.refs, "weno5").entry))
    end
    # a value of enough operations read twice, one of too few, and one read
    # under a branch
    function body(v; branch = false)
        src = source()
        ops = src["models"]["M"]["operators"]
        two = o("*", v, o("+", v, o("+", "b", o("+", "c", o("+", "d", "e")))))
        ops["weno5"]["body"] = branch ? o("ifelse", o(">", "eps", 1), o("*", "a", 2), two) : two
        return part(first(swept(src)))
    end
    sums(n) = foldl((x, _) -> o("+", x, "a"), 1:n; init = "eps")
    big, small = sums(EarthSciASTDiff._PART_MIN_OPS), sums(EarthSciASTDiff._PART_MIN_OPS - 1)
    @test body(big) == ["weno5", "weno5.part1"]
    @test body(small) == ["weno5"]
    @test body(big; branch = true) == ["weno5"]
    # a definition evaluated only at both ends of the row: its cells side by
    # side, not one array over the row
    src = source()
    ops = src["models"]["M"]["operators"]
    ops["end"] = Dict("params" => Any["a", "b"], "body" => o("*", "a", o("^", "b", 2)))
    q(k) = o("index", "q", k)
    call(j, k) = Dict("op" => "apply_operator", "args" => Any[], "name" => "end", "bindings" => Dict("a" => q(j), "b" => q(k)))
    ops["ddx"]["body"]["regions"] = Any[Any[Any[3, 10]], Any[Any[1, 1]], Any[Any[2, 2]], Any[Any[11, 11]], Any[Any[12, 12]]]
    row = Dict("op" => "faq", "args" => Any[], "output_idx" => Any["i"], "ranges" => Dict("i" => Any[3, 10]), "expr" => q("i"))
    ops["ddx"]["body"]["values"] = Any[row, o("*", "qb", call(1, 2)), o("-", call(1, 2), "eps"), o("/", call(11, 12), "dx"), call(11, 12)]
    w = first(swept(src))
    @test [(x.S, x.ext) for x in w.nodes] == [("end", [2])]
    # both cells hold their own value
    doc, io = vjp_document(EarthSciAST.load_string(stable_json(src)))
    plain, pio = _unswept_vjp(EarthSciAST.load_string(stable_json(src)), :states)
    lam = Dict("$(n)[$i]" => 1.0 + 0.1i for n in values(io.lam) for i in 1:12)
    a, b = _eval_product(doc, io.model, Dict(), lam, 0.0), _eval_product(plain, pio.model, Dict(), lam, 0.0)
    @test all(a("$n[$i]") ≈ b("$n[$i]") for n in values(io.vjp) for i in 1:12)
end

@testset "adjoint support omits normalized zero bands" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "adjoint_zero_band.esm")
    source = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    body = source["models"]["M"]["operators"]["Gate"]["body"]
    for all_zero in (false, true)
        all_zero && (body["values"][2] = 0.0)
        file = EarthSciAST.load_string(stable_json(source))
        doc, io = vjp_document(file; cse = false)
        val = _eval_product(doc, io.model, Dict(), Dict(io.lam["u"] * "[$i]" => 2.0 for i in 1:2), 0.0)
        @test [val(io.vjp["u"] * "[$i]") for i in 1:2] == [0.0, all_zero ? 0.0 : 0.5]
        ops = get(doc["models"][io.model], "operators", Dict())
        if all_zero
            @test !haskey(ops, "Gate.vjp_x@2")
        else
            @test ops["Gate.vjp_x@2"]["body"]["regions"] == [[[1, 2]], [[2, 2]]]
        end
    end
end

@testset "adjoint use preserves support under coefficient bindings" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "adjoint_bound_zero.esm")
    source = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    model = source["models"]["M"]
    bindings = model["equations"][2]["rhs"]["bindings"]
    gate = Dict("op" => "ifelse", "args" => [Dict("op" => ">", "args" => ["q", 0]), 2, 0])
    for (s, q, want, use_adjoint) in (
            (0, 0, 0.0, false),
            (Dict("op" => "-", "args" => [1, 1]), 0, 0.0, false),
            (2, 0, Inf, true),
            (Dict("op" => "/", "args" => [0, 0]), 0, NaN, true),
            (gate, 0, 0.0, false),
            (gate, 1, Inf, false),
        )
        bindings["s"] = s
        model["variables"]["q"]["default"] = q
        file = EarthSciAST.load_string(stable_json(source))
        doc, io = vjp_document(file; cse = false)
        u2 = isnan(want) ? 4.0 : 0.0  # Isolate NaN from the quotient with a finite sqrt derivative.
        val = _eval_product(doc, io.model, Dict("u[2]" => u2), Dict(io.lam["u"] * "[$i]" => 2.0 for i in 1:2), 0.0)
        @test val(io.vjp["u"] * "[1]") == 0.0
        @test isequal(val(io.vjp["u"] * "[2]"), want)
        ops = get(doc["models"][io.model], "operators", Dict())
        @test any(n -> startswith(n, "Gate.vjp_x"), keys(ops)) == use_adjoint
    end
end

@testset "adjoint eligibility classifies a shared binding once" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "adjoint_bound_zero.esm")
    source = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    bindings = source["models"]["M"]["equations"][2]["rhs"]["bindings"]
    bindings["s"] = Dict("op" => "+", "args" => fill(Dict("op" => "-", "args" => ["q"]), 512))
    sv = sysview(EarthSciAST.load_string(stable_json(source)), "M")
    st = EarthSciASTDiff._product_steps(sv, :states, nothing, EarthSciASTDiff._rec_info(sv))
    L = st.ctx.refs
    rhs = only(eq.rhs for eq in sv.equations if EarthSciASTDiff.lhs_state(eq) !== nothing)
    r = only(EarthSciASTDiff._use_candidates(L, rhs))
    k = EarthSciASTDiff.skey(r)
    U = EarthSciASTDiff._Uses(:states, Set{String}())
    EarthSciASTDiff._with_layer(L) do
        make_use() = EarthSciASTDiff._make_use(U, st, L, r, k)
        x = make_use()
        @test x !== nothing
        single = @allocated make_use()
        # Keep adjoint generation cached and vary just the bands the scan sees.
        bs = EarthSciASTDiff._def_bands!(L, x.D, x.sk, "x", true)
        band = only(b for b in bs if b.coef isa VarExpr && b.coef.name == "s")
        append!(bs, fill(band, 64))
        @test make_use() !== nothing
        @test (@allocated make_use()) < 4 * single
    end
end

@testset "inactive operator references need no output extents" begin
    file = EarthSciAST.load_path(joinpath(_PRODUCT_DIR, "..", "valid", "adjoint_inferred_extent.esm"))
    doc, io = vjp_document(file)
    val = _eval_product(doc, io.model, Dict(), Dict(io.lam["u"] * "[$i]" => 1.0 for i in 1:3), 0.0)
    @test [val(io.vjp["u"] * "[$i]") for i in 1:3] == zeros(3)
end

@testset "adjoint registry collision on retry" begin
    path = joinpath(_PRODUCT_DIR, "..", "valid", "adjoint_zero_band.esm")
    source = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    source["models"]["M"]["operators"]["Gate.vjp_x@2"] = Dict("params" => [], "body" => 0.0)
    sv = sysview(EarthSciAST.load_string(stable_json(source)), "M")
    info = EarthSciASTDiff._rec_info(sv)
    for _ in 1:2
        @test_throws "already a definition of the system" EarthSciASTDiff._product_pass(sv, :states, nothing, info; uses = true)
    end
end

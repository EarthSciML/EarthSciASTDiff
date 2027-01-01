# Coefficient-size control: branch-aware simplification (`simplify_branches`)
# and hash-consed template extraction (`cse_templates` / the
# `expression_templates` field of the emitted block). Regression target:
# `minmod_adv.esm`, a self-contained serialization of the EarthSciDiscretizations
# minmod-TVD periodic advection problem (N = 16) — the smallest fixture in
# the limiter family whose derivatives swell without these passes.

using EarthSciASTDiff: skey, _simp

@testset "simplify_branches" begin
    x = VarExpr("x"); y = VarExpr("y")
    c = OpExpr("<", ASTExpr[x, y])
    ife(cc, a, b) = OpExpr("ifelse", ASTExpr[cc, a, b])

    # equal branches collapse regardless of the condition
    @test simplify_branches(ife(c, x, x)) === x
    @test simplify_branches(ife(c, NumExpr(2.0), NumExpr(2.0))) isa NumExpr
    # equality is structural, with literals as a document writes them: 0.0 and
    # 0 are both `0` there, and 0.5 is not
    @test skey(simplify_branches(ife(c, NumExpr(0.0), IntExpr(0)))) == skey(NumExpr(0.0))
    r = simplify_branches(ife(c, NumExpr(0.5), IntExpr(0)))
    @test r isa OpExpr && r.op == "ifelse"
    # conditions are compared alike
    c0(z) = OpExpr(">", ASTExpr[x, z])
    @test skey(simplify_branches(ife(c0(IntExpr(0)), ife(c0(NumExpr(0.0)), x, y), y))) ==
        skey(ife(c0(IntExpr(0)), x, y))

    # literal conditions select a branch
    @test simplify_branches(ife(NumExpr(1.0), x, y)) === x
    @test simplify_branches(ife(IntExpr(0), x, y)) === y

    # same-condition pruning along a path (both branch sides)
    e = ife(c, ife(c, x, y), y)                # inner true-branch ifelse on c
    @test skey(simplify_branches(e)) == skey(ife(c, x, y))
    e = ife(c, x, ife(c, x, y))                # inner false-branch ifelse on c
    @test skey(simplify_branches(e)) == skey(ife(c, x, y))
    # pruning can expose an equal-branch collapse
    e = ife(c, ife(c, x, y), x)
    @test simplify_branches(e) === x
    # a test whose condition `_assume` rewrites (it held a test of the
    # pruned condition) still prunes under an enclosing test of the NEW
    # condition: inside `q`'s true side, `ifelse(q, x, y) < y` is `x < y`
    q = OpExpr(">", ASTExpr[VarExpr("z"), IntExpr(0)])
    cq = OpExpr("<", ASTExpr[ife(q, x, y), y])
    a, b, d, f = VarExpr("a"), VarExpr("b"), VarExpr("d"), VarExpr("f")
    e = ife(c, ife(q, ife(cq, a, b), d), f)
    @test skey(simplify_branches(e)) == skey(ife(c, ife(q, a, d), f))

    # non-ifelse trees pass through untouched (same structure)
    plain = OpExpr("*", ASTExpr[x, OpExpr("+", ASTExpr[y, NumExpr(2.0)])])
    @test skey(simplify_branches(plain)) == skey(plain)

    # via the derivative pipeline: d/dx of min(x + y, x + 2) has equal branch
    # derivatives (1 and 1), so the min's condition tree must not survive
    m = OpExpr(
        "min", ASTExpr[
            OpExpr("+", ASTExpr[x, y]),
            OpExpr("+", ASTExpr[x, NumExpr(2.0)]),
        ]
    )
    d = _simp(dscalar(m, Site(x)))
    @test d isa Union{NumExpr, IntExpr}   # collapsed to a literal one
    @test EarthSciAST.evaluate_expr(d, Dict{String, Float64}()) == 1.0
end

@testset "wire-canonical literals" begin
    # `simplify`'s mixed int/float constant fold yields a float literal
    # (`2 + 0.5 + 0.5` → `NumExpr(3.0)`), but on parse EarthSciAST reads an
    # integral float literal back as an INTEGER literal (CONFORMANCE_SPEC
    # §5.5.3.1 rule 1). `_simp` must therefore land on the parse-canonical
    # form, or emitted coefficients change their structural key on
    # round-trip (the PPM regression that motivated `_canon_lits`).
    folded = _simp(OpExpr("+", ASTExpr[IntExpr(2), NumExpr(0.5), NumExpr(0.5)]))
    @test folded isa IntExpr && folded.value == 3
    rt = EarthSciAST.expression_from_json(EarthSciAST.serialize_expression(folded))
    @test skey(rt) == skey(folded)
    # non-integral floats stay floats
    half = _simp(OpExpr("*", ASTExpr[NumExpr(0.5), IntExpr(3)]))
    @test half isa NumExpr && half.value == 1.5
    # normalization reaches nested positions
    nested = _simp(
        OpExpr(
            "exp", ASTExpr[
                OpExpr(
                    "+", ASTExpr[
                        VarExpr("x"), OpExpr("*", ASTExpr[IntExpr(4), NumExpr(0.5)]),
                    ]
                ),
            ]
        )
    )
    @test skey(
        EarthSciAST.expression_from_json(
            EarthSciAST.serialize_expression(nested)
        )
    ) == skey(nested)
end

@testset "cse_templates" begin
    x = VarExpr("x"); y = VarExpr("y")
    # a chunky repeated subtree (> min_nodes when threshold lowered)
    big = OpExpr(
        "*", ASTExpr[
            OpExpr("exp", ASTExpr[OpExpr("+", ASTExpr[x, y])]),
            OpExpr("log", ASTExpr[OpExpr("+", ASTExpr[x, NumExpr(2.0)])]),
        ]
    )
    e1 = OpExpr("+", ASTExpr[big, VarExpr("a")])
    e2 = OpExpr("-", ASTExpr[big, VarExpr("b")])
    tmpl, rw = cse_templates(ASTExpr[e1, e2]; min_nodes = 4)
    @test !isempty(tmpl)
    reg = Dict{String, ASTExpr}(tmpl)
    @test skey(expand_templates(rw[1], reg)) == skey(e1)
    @test skey(expand_templates(rw[2], reg)) == skey(e2)
    # the rewritten forms actually reference a template
    @test occursin(
        "apply_expression_template", stable_json(
            EarthSciAST.serialize_expression(rw[1])
        )
    )

    # nothing to share → identity
    tmpl0, rw0 = cse_templates(ASTExpr[e1]; min_nodes = 50)
    @test isempty(tmpl0) && skey(rw0[1]) == skey(e1)

    # unknown reference errors on expansion
    bad = OpExpr("apply_expression_template", ASTExpr[]; name = "nope")
    @test_throws ArgumentError expand_templates(bad, Dict{String, ASTExpr}())
end

@testset "cse_templates: the extraction rule (spec §4.1)" begin
    x = VarExpr("x"); y = VarExpr("y"); z = VarExpr("z")
    ref(n) = OpExpr("apply_expression_template", ASTExpr[]; name = n)
    B = OpExpr("exp", ASTExpr[OpExpr("+", ASTExpr[x, y])])
    C = OpExpr("log", ASTExpr[OpExpr("*", ASTExpr[x, NumExpr(2.0)])])
    A = OpExpr("+", ASTExpr[OpExpr("*", ASTExpr[B, B]), C])
    e1 = OpExpr("-", ASTExpr[A, VarExpr("a")])
    e2 = OpExpr("/", ASTExpr[A, VarExpr("b")])
    tmpl, rw = cse_templates(ASTExpr[e1, e2]; min_nodes = 4)
    # A occurs twice; B occurs twice in A's body, which is kept once, so it
    # still counts 2; C occurs once in A's body, so it counts 1 and stays.
    @test collect(keys(tmpl)) == ["jt1", "jt2"]
    @test skey(tmpl["jt1"]) == skey(OpExpr("+", ASTExpr[OpExpr("*", ASTExpr[ref("jt2"), ref("jt2")]), C]))
    @test skey(tmpl["jt2"]) == skey(B)
    @test skey(rw[1]) == skey(OpExpr("-", ASTExpr[ref("jt1"), VarExpr("a")]))
    @test skey(rw[2]) == skey(OpExpr("/", ASTExpr[ref("jt1"), VarExpr("b")]))
    # in memory, the same: the walk is by identity, the rule by structure
    A2 = OpExpr("+", ASTExpr[OpExpr("*", ASTExpr[B, deepcopy(B)]), deepcopy(C)])
    tmpl2, rw2 = cse_templates(ASTExpr[e1, OpExpr("/", ASTExpr[A2, VarExpr("b")])]; min_nodes = 4)
    @test [skey(v) for v in values(tmpl2)] == [skey(v) for v in values(tmpl)]
    @test skey.(rw2) == skey.(rw)
    # equal sizes: named in first-encounter post-order
    D = OpExpr("sin", ASTExpr[OpExpr("+", ASTExpr[x, z])])
    E = OpExpr("cos", ASTExpr[OpExpr("+", ASTExpr[y, z])])
    t3, _ = cse_templates(
        ASTExpr[OpExpr("*", ASTExpr[E, D]), OpExpr("-", ASTExpr[D, E])]; min_nodes = 4
    )
    @test [skey(t3["jt1"]), skey(t3["jt2"])] == [skey(E), skey(D)]
    # an integer leaf is not a float leaf
    P = OpExpr("exp", ASTExpr[OpExpr("+", ASTExpr[x, IntExpr(1)])])
    Q = OpExpr("exp", ASTExpr[OpExpr("+", ASTExpr[x, NumExpr(1.0)])])
    t4, _ = cse_templates(ASTExpr[OpExpr("*", ASTExpr[P, Q])]; min_nodes = 4)
    @test isempty(t4)
    # map-valued slots go by ascending key, whatever the Dict's order: the
    # "a" binding (E) is numbered before the "b" binding (D)
    tl = OpExpr(
        "apply_expression_template", ASTExpr[]; name = "t",
        bindings = Dict{String, ASTExpr}("b" => D, "a" => E)
    )
    t5, _ = cse_templates(ASTExpr[tl, OpExpr("*", ASTExpr[D, E])]; min_nodes = 4)
    @test [skey(t5["jt1"]), skey(t5["jt2"])] == [skey(E), skey(D)]
    # an operator with no children is extracted like any other
    Z = OpExpr("zarg", ASTExpr[])
    t6, rw6 = cse_templates(ASTExpr[OpExpr("*", ASTExpr[Z, Z])]; min_nodes = 1)
    @test collect(keys(t6)) == ["jt1"] && skey(t6["jt1"]) == skey(Z)
    @test skey(rw6[1]) == skey(OpExpr("*", ASTExpr[ref("jt1"), ref("jt1")]))
    # a deep chain needs no stack per level (sid and the CSE walk iterate)
    ch = x
    for _ in 1:200_000
        ch = OpExpr("+", ASTExpr[ch, IntExpr(1)])
    end
    t7, rw7 = cse_templates(ASTExpr[ch, ch]; min_nodes = 12)
    @test collect(keys(t7)) == ["jt1"] && t7["jt1"] === ch
    @test rw7[1].op == "apply_expression_template"
end

@testset "product CSE checks eager reachability per coefficient" begin
    shared = OpExpr("log", ASTExpr[VarExpr("x")])
    guard(flag) = OpExpr("ifelse", ASTExpr[VarExpr(flag), shared, IntExpr(0)])
    eager = OpExpr("+", ASTExpr[shared, guard("a")])
    templates, _ = cse_templates(ASTExpr[eager]; min_nodes = 2, support_conditions = ASTExpr[])
    @test collect(values(templates)) == [shared]

    # The first coefficient's eager read does not protect the second.
    templates, _ = cse_templates(ASTExpr[eager, guard("b")]; min_nodes = 2, support_conditions = ASTExpr[])
    @test isempty(templates)
end

@testset "a hoisted observed reads no index of an inner sum" begin
    sq(n) = OpExpr("sin", ASTExpr[OpExpr("*", ASTExpr[VarExpr("x"), VarExpr(n)])])
    total(n, body) = OpExpr(
        "faq", ASTExpr[]; output_idx = Any[], ranges = Dict{String, Any}(n => [1, 3]), expr_body = body
    )
    twice(e) = OpExpr("+", ASTExpr[OpExpr("exp", ASTExpr[e]), OpExpr("cos", ASTExpr[e])])
    hoisted(es...) = [
        skey(b) for b in values(first(cse_templates(ASTExpr[es...]; min_nodes = 2, observed = true)))
    ]
    # bound by the sum around it: stays; as a fragment it may go
    @test isempty(hoisted(total("p", twice(sq("p")))))
    @test !isempty(first(cse_templates(ASTExpr[total("p", twice(sq("p")))]; min_nodes = 2)))
    # free there, or the whole sum: moved out
    @test hoisted(total("p", twice(sq("i")))) == [skey(sq("i"))]
    @test hoisted(twice(total("p", sq("p")))) == [skey(total("p", sq("p")))]
    # Only the endpoint of the repeated inner sum reads p.
    inner = OpExpr(
        "faq", ASTExpr[]; output_idx = Any[], ranges = Dict{String, Any}("q" => Any[1, VarExpr("p")]),
        expr_body = VarExpr("q")
    )
    @test isempty(hoisted(total("p", twice(inner))))
    # one occurrence inside such a sum is enough to keep the others
    @test isempty(hoisted(total("p", sq("p")), sq("p")))

    # Distinct binders share n terms that read only the outer q. Measure only the scope walk.
    function scope_bytes(n)
        t = EarthSciASTDiff._CSEIndex()
        q = VarExpr("q")
        shared = OpExpr("+", ASTExpr[OpExpr("*", ASTExpr[q, VarExpr("x$i")]) for i in 1:n])
        for i in 1:n
            EarthSciASTDiff._cse_id!(t, total("q", total("p$i", shared)))
        end
        return @allocated EarthSciASTDiff._loop_bound_subtrees(t)
    end
    scope_bytes(1)
    @test scope_bytes(2048) < 3 * scope_bytes(1024)
end

@testset "minmod limiter: oracle + swell control" begin
    file = fixture("minmod_adv.esm")
    mname = first(keys(file.models))
    f!, u0, p0, _, _ = tw_build(file)
    entries = jacobian_bands(file, mname)

    # analytical J matches AD at non-smooth-friendly points; pattern ⊇ AD
    for k in 1:2
        u = 0.2 .+ 0.6 .* abs.(sin.((1:length(u0)) .* (1.3 + k)))
        r = doc_jacobian(file; u = u)
        Jad = ad_jacobian(f!, u, p0, 0.0)
        @test Matrix(r.J) ≈ Matrix(Jad) rtol = 1.0e-10
        @test all((Jad .!= 0) .<= r.pattern)
    end

    # swell regression: the summed coefficient text stays bounded
    # (measured 25,656 chars at introduction; slack for rule evolution)
    nchars = sum(
        length(stable_json(EarthSciAST.serialize_expression(e.band.coef)))
            for e in entries
    )
    @test nchars < 60_000

    # No block-local templates any more, whatever `cse` says: the block
    # holds the coefficients as produced, and round-trips exactly
    d1 = jacobian_document(file, mname)
    d0 = (@test_deprecated jacobian_document(file, mname; cse = true))
    b1 = d1["jacobians"][String(mname)]
    @test !haskey(b1, "expression_templates")
    @test stable_json(d1["jacobians"]) == stable_json(d0["jacobians"])
    _, ents = parse_jacobian_block(b1)
    @test length(ents) == length(entries)
    @test all(
        skey(ents[k].band.coef) == skey(entries[k].band.coef)
            for k in eachindex(entries)
    )
    # cse=false emits no templates and the same closed coefficients
    b0 = d0["jacobians"][String(mname)]
    @test !haskey(b0, "expression_templates")
    _, ents0 = parse_jacobian_block(b0)
    @test all(
        skey(ents0[k].band.coef) == skey(entries[k].band.coef)
            for k in eachindex(entries)
    )
end

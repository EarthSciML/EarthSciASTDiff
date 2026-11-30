# The special functions of esm 2.6.0 (spec §3.1). `erf` and `erfc` have
# rules: ±(2/√π)·exp(−a²)·d[a], the constant a literal. `gamma` and
# `loggamma` have none an esm document can write — their derivatives need the
# digamma function — so the full mode refuses them, naming digamma, and the
# structure-only mode (§2.1) reports their pattern. The shared fixtures
# (tests/valid/special_functions.esm, gamma_ops.esm) declare esm 2.6.0,
# which EarthSciAST loads from 0.17 on: on an older release their tests
# skip. The Rust and Python bindings check the same goldens.

const _SF_ROOT = joinpath(@__DIR__, "..", "..", "..")
const ESAST_SPECIAL_FUNCTIONS = pkgversion(EarthSciAST) >= v"0.17"
_sf_golden(name) = read(joinpath(_SF_ROOT, "tests", "goldens", name), String)
_sf_load(name) = EarthSciAST.load_path(joinpath(_SF_ROOT, "tests", "valid", "$name.esm"))
_sf_bands(entries) = stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in entries])

@testset "special functions: the rules" begin
    x = VarExpr("x"); k = VarExpr("k"); s = Site(x)
    o(op, a...) = OpExpr(op, ASTExpr[a...])
    sq = o("*", IntExpr(3), x)
    c = EarthSciASTDiff._TWO_OVER_SQRT_PI
    @test c == 2 / sqrt(Float64(pi))
    # erf: c·exp(−a²)·d[a]; erfc: its negation
    want_erf = EarthSciASTDiff.mul(
        EarthSciASTDiff.lit(c), o("exp", o("-", o("^", sq, IntExpr(2)))), IntExpr(3)
    )
    @test EarthSciASTDiff.skey(dscalar(o("erf", sq), s)) == EarthSciASTDiff.skey(want_erf)
    @test EarthSciASTDiff.skey(dscalar(o("erfc", sq), s)) ==
        EarthSciASTDiff.skey(o("-", want_erf))
    @test EarthSciASTDiff.iszero_lit(dscalar(o("erf", k), s))
    # gamma, loggamma: refused, naming digamma — unless the site does not
    # occur (structural short-circuit)
    for op in ("gamma", "loggamma")
        err = try
            dscalar(o(op, sq), s); nothing
        catch e
            e
        end
        @test err isa EarthSciASTDiff.DerivativeRuleError
        @test occursin("digamma", sprint(showerror, err))
        @test occursin("`$op`", sprint(showerror, err))
        @test occursin("underivable_operator", sprint(showerror, err))
        @test EarthSciASTDiff.iszero_lit(dscalar(o(op, k), s))
        # nested: refused through any rule above it
        @test_throws EarthSciASTDiff.DerivativeRuleError dscalar(o("*", k, o("exp", o(op, x))), s)
    end
    # the structure-only check: erf/erfc as `dscalar`; gamma/loggamma
    # nonzero where their operand's derivative is, and never refused
    sc() = EarthSciASTDiff._SiteScan(EarthSciASTDiff._OccIndex("x"), s)
    for e in (o("erf", sq), o("erfc", o("sign", x)), o("erf", k))
        @test EarthSciASTDiff.drule_check(e, s, sc()) == !EarthSciASTDiff.iszero_lit(dscalar(e, s, sc()))
    end
    for op in ("gamma", "loggamma")
        @test EarthSciASTDiff.drule_check(o(op, sq), s, sc())
        @test EarthSciASTDiff.drule_check(o("+", k, o(op, o("exp", x))), s, sc())
        @test !EarthSciASTDiff.drule_check(o(op, o("floor", x)), s, sc())
        @test !EarthSciASTDiff.drule_check(o(op, k), s, sc())
    end
end

@testset "special functions: never constant-folded" begin
    # each binding's evaluator computes them with its own library, none
    # correctly rounded, so a folded literal could differ by an ulp: the
    # coefficient simplifier keeps the node (its arguments simplified)
    x = VarExpr("x")
    o(op, a...) = OpExpr(op, ASTExpr[a...])
    key = EarthSciASTDiff.skey
    simp = EarthSciASTDiff._simp
    for op in ("gamma", "loggamma", "erf", "erfc")
        @test key(simp(o(op, NumExpr(2.5)))) == key(o(op, NumExpr(2.5)))
        @test key(simp(o("*", o(op, o("+", IntExpr(1), NumExpr(1.5))), x))) ==
            key(o("*", o(op, NumExpr(2.5)), x))
        @test key(simp(o("*", o(op, NumExpr(2.5)), IntExpr(1), x))) ==
            key(o("*", o(op, NumExpr(2.5)), x))
        @test EarthSciASTDiff.iszero_lit(simp(o("*", o(op, NumExpr(2.5)), IntExpr(0))))
    end
    nested = o("erf", o("gamma", NumExpr(2.5)))
    @test key(simp(o("+", nested, IntExpr(0)))) == key(nested)
    # every other op still folds
    @test simp(o("exp", IntExpr(0))) isa IntExpr
end

@testset "special functions: shared fixtures" begin
    if !ESAST_SPECIAL_FUNCTIONS
        @test_skip "esm 2.6.0 (gamma, loggamma, erf, erfc) needs EarthSciAST 0.17"
    else
        # special_functions: every golden, byte for byte
        name = "special_functions"
        file = _sf_load(name)
        mname = first(keys(file.models))
        @test _sf_bands(jacobian_bands(file, mname)) == _sf_golden("$name.bands.json")
        doc = jacobian_document(file, mname)
        @test stable_json(doc["jacobians"][mname]) == _sf_golden("$name.block.json")
        sv = sysview(file, mname)
        ev, _ = EarthSciASTDiff._evaluation_document(sv, jacobian_bands(sv))
        @test stable_json(ev) == _sf_golden("$name.evaldoc.json")
        # a derived document holding `erf` or `gamma` declares esm 2.6.0
        @test ev["esm"] == "2.6.0"
        for (kind, build) in (("jvp", jvp_document), ("vjp", vjp_document))
            pd, _ = build(file)
            @test pd["esm"] == "2.6.0"
            @test stable_json(pd) == _sf_golden("$name.$kind.evaldoc.json")
        end
        @test _sf_bands(jacobian_bands(sv; coefficients = false)) ==
            _sf_golden("$name.structure.bands.json")

        # values: the shared points (J, Jᵀλ) and ForwardDiff of the source
        g = EarthSciASTDiff.JSON3.read(_sf_golden("$name.points.json"), Dict{String, Any})
        f!, u0, p0, _, vm = tw_build(file)
        rn = first.(sort(collect(vm); by = last))
        λ = Float64[g["lambda"][n] for n in rn]
        for pt in g["points"]
            u = Float64[pt["u"][n] for n in rn]
            res = doc_jacobian(file; u = u, t = g["t"])
            @test res.rownames == rn
            @test all(isfinite, nonzeros(res.J))
            for (r, cn, v) in pt["entries"]
                got = res.J[findfirst(==(r), rn), findfirst(==(cn), rn)]
                @test isapprox(got, v; rtol = 1.0e-12)
            end
            Jad = ad_jacobian(f!, u, p0, g["t"])
            @test maximum(abs.(Matrix(res.J) .- Matrix(Jad))) ≤ 1.0e-14
            @test all((Jad .!= 0) .<= res.pattern)
            gv, gn = doc_vjp(file, λ; u = u, t = g["t"])
            @test gn == rn
            for (cn, v) in pt["vjp"]
                @test isapprox(gv[findfirst(==(cn), rn)], v; rtol = 1.0e-12)
            end
        end

        # gamma_ops: the full mode refuses, naming digamma; the
        # structure-only mode gives the pattern, which holds ForwardDiff's
        name = "gamma_ops"
        gfile = _sf_load(name)
        gm = first(keys(gfile.models))
        err = try
            jacobian_bands(gfile, gm); nothing
        catch e
            e
        end
        @test err isa EarthSciASTDiff.DerivativeRuleError
        @test occursin("digamma", sprint(showerror, err))
        @test_throws EarthSciASTDiff.DerivativeRuleError jacobian_document(gfile, gm)
        @test_throws EarthSciASTDiff.DerivativeRuleError jvp_document(gfile)
        gsv = sysview(gfile, gm)
        @test _sf_bands(jacobian_bands(gsv; coefficients = false)) ==
            _sf_golden("$name.structure.bands.json")
        pat = jacobian_pattern(gfile; coefficients = false)
        gf!, gu0, gp0, _, _ = tw_build(gfile)
        Jad = ad_jacobian(gf!, gu0, gp0, 0.0)
        @test Matrix(Jad .!= 0) == Matrix(pat.pattern)
    end
end

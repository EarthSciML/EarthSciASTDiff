# A gated column (spec §4.5, the composition, step 3; EarthSciASTDiff#90):
# the tendency reads an observed divergence only through two terms gated on
# the ice thickness, ifelse(thck > thklim, div, 0)/rhoc −
# ifelse(thck > thklim, q·div, 0). At thck = 0 the gate is closed and the
# divergence and its composed derivative _du_div are not finite (1/dz with
# dz = 0): the derivative through div is a sum of guarded terms, and its
# product with _du_div must keep each guard outside, never 0·NaN. The shared
# golden (tests/goldens/gated_column.points.json) holds J and Jᵀλ with the
# gate closed and open (matching central differences there); the Rust and
# Python bindings check it too.

const _GC_ROOT = joinpath(@__DIR__, "..", "..", "..")

@testset "guards of a sum hold over a composed derivative" begin
    file = EarthSciAST.load_path(joinpath(_GC_ROOT, "tests", "valid", "gated_column.esm"))
    g = EarthSciASTDiff.JSON3.read(
        read(joinpath(_GC_ROOT, "tests", "goldens", "gated_column.points.json"), String), Dict{String, Any}
    )
    close(got, want) = want == 0 ? (@test got == 0) : (@test isapprox(got, want; rtol = 1.0e-12))
    names = doc_jacobian(file).rownames
    λ = Float64[g["lambda"][n] for n in names]
    for pt in g["points"]
        u = Float64[pt["u"][n] for n in names]
        res = doc_jacobian(file; u = u, t = g["t"])
        @test all(isfinite, nonzeros(res.J))
        for e in pt["entries"]
            r, c, v = e[1], e[2], e[3]
            close(res.J[findfirst(==(r), res.rownames), findfirst(==(c), res.colnames)], v)
        end
        vjp, cols = doc_vjp(file, λ; u = u, t = g["t"])
        @test all(isfinite, vjp)
        for (c, v) in pt["vjp"]
            close(vjp[findfirst(==(c), cols)], v)
        end
    end

    # The rule: every guard of the outer coefficient stays outside the
    # product — of a sum, a difference, a negation, a quotient's numerator,
    # a product's factor and a branch of an `ifelse` that is not itself a
    # guard — and nothing else is guarded.
    eop, elit = EarthSciASTDiff.op, EarthSciASTDiff.lit
    c = eop(">", VarExpr("h"), VarExpr("h0"))
    gd(a) = eop("ifelse", c, a, elit(0))
    y = eop("/", elit(1), VarExpr("h"))         # 1/0 = Inf where the guard closes
    at(e, h) = evaluate_expr(EarthSciASTDiff._simp(e), Dict("h" => h, "h0" => 1.0, "a" => 2.0, "b" => 3.0))
    gm = EarthSciASTDiff.guarded_mul
    a, b = VarExpr("a"), VarExpr("b")
    for outer in (
            eop("+", gd(a), gd(b)),
            eop("-", gd(a), gd(b)),
            eop("-", gd(a)),
            eop("/", gd(a), b),
            eop("*", b, eop("+", gd(a), gd(elit(1)))),
            eop("/", eop("+", gd(a), eop("-", gd(b))), b),
            # an `ifelse` with no literal-zero branch whose branch holds
            # guards: open (h < 5) at both points, and closed at h = 2
            # (h < 1.5), where its other branch is the plain product
            eop("ifelse", eop("<", VarExpr("h"), elit(5)), eop("+", gd(a), gd(b)), b),
            eop("ifelse", eop("<", VarExpr("h"), elit(1.5)), eop("+", gd(a), gd(b)), b),
            eop("*", b, eop("ifelse", eop("<", VarExpr("h"), elit(5)), eop("-", gd(a)), b)),
        )
        @test at(gm(outer, y), 0.0) == 0
        @test at(gm(outer, y), 2.0) ≈ at(outer, 2.0) * 0.5
    end
    # an outer coefficient without a guard is a plain product
    @test EarthSciASTDiff.skey(gm(eop("+", a, b), y)) == EarthSciASTDiff.skey(eop("*", eop("+", a, b), y))
end

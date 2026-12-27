# Named steps (esm-jacobian-spec.md §4.6): bands composed through the
# observed graph. Structure-only passes compose; their points equal the
# inlining path's, and a chain with many paths stays linear.

using EarthSciASTDiff: serialize_band

# (row cell, column cell) of every band point
function _step_points(sv, entries)
    out = Set{Tuple{String, String}}()
    for en in entries
        EarthSciASTDiff._foreach_point(en.band) do cell, _, ci
            push!(out, (EarthSciASTDiff._cellname(en.u, cell), EarthSciASTDiff._cellname(en.v, collect(ci))))
        end
    end
    return out
end

@testset "named steps: a diamond chain composes, linear in its levels" begin
    file = fixture("diamond_chain.esm")
    sv = sysview(file, "Chain")
    entries = jacobian_bands(sv; coefficients = false)
    @test stable_json(Any[serialize_band(en) for en in entries]) ==
        read(joinpath(FIXTURES, "..", "..", "..", "..", "tests", "goldens", "diamond_chain.structure.bands.json"), String)
    # the inlining path (2^12 paths) gives the same points
    old = EarthSciASTDiff._extended_pass(
        sv, EarthSciASTDiff._ctx(sv), EarthSciASTDiff._observed_defs(sv), :states, nothing, String[];
        coefficients = false, steps = false
    )
    @test _step_points(sv, entries) == _step_points(sv, old.rows)
    # u reads a12 pointwise (diagonal in u and v); v reads it through a sum
    # over k as well (dense in u and v)
    pts = _step_points(sv, entries)
    @test ("u[1]", "v[2]") ∉ pts && ("u[1]", "v[1]") in pts && ("v[1]", "u[3]") in pts
    # every structure-only fixture: the composed points are the inlining path's
    for name in (STRUCTURE_FIXTURES..., "pbl_rank1", "tgrad_named_steps", "elementwise_aligned")
        src = EarthSciAST.load_path(joinpath(FIXTURES, "..", "..", "..", "..", "tests", "valid", "$name.esm"))
        v = name == "coupled_chem_advection" ? sysview(EarthSciAST.flatten(src)) : sysview(src, first(keys(src.models)))
        for wrt in (:states, :parameters, :forcing)
            args = (v, EarthSciASTDiff._ctx(v), EarthSciASTDiff._observed_defs(v), wrt, nothing, String[])
            o = try
                EarthSciASTDiff._extended_pass(args...; coefficients = false, steps = false)
            catch
                nothing
            end
            o === nothing && continue
            n = EarthSciASTDiff._extended_pass(args...; coefficients = false)
            @test _step_points(v, n.rows) == _step_points(v, o.rows)
        end
    end
end

@testset "named steps: time companions align elementwise operands by index set" begin
    # w = c·q + k·t + r over [x, y], q over [y], k over [x], r over [y, x]:
    # its companion `_dt_w` = k read at the x index, aligned by name (#84)
    d = EarthSciASTDiff.JSON3.read(read(joinpath(FIXTURES, "elementwise_aligned.esm"), String), Dict{String, Any})
    eq = only(e for e in d["models"]["Box"]["equations"] if e["lhs"] == "w")
    eq["rhs"]["args"][2] = Dict("op" => "*", "args" => Any["k", "t"])
    file = EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
    blk = jacobian_document(file, "Box"; wrt = :time)["jacobians"]["Box"]
    comps = blk["intermediates"]
    @test [c["name"] for c in comps] == ["_dt_w"]
    rhs = EarthSciASTDiff.expression_from_json(comps[1]["rhs"])
    @test EarthSciASTDiff.free_variables(rhs) ⊆ Set(["k", "i", "j", "_r1", "_r2"])
    @test "k" in EarthSciASTDiff.free_variables(rhs)
end

# A source observed spelled like a named intermediate (`_du_x_1`, as a derived
# document's intermediate is once that document is differentiated again) is
# an ordinary observed: this pass names its own intermediates clear of it.
const _INTER_NAMED_DOC = """
{"esm": "1.1.0", "metadata": {"name": "inter_named"},
 "index_sets": {"x": {"kind": "interval", "size": 3}},
 "models": {"M": {
   "variables": {
     "u": {"type": "unknown", "shape": ["x"], "default": [0.3, 0.5, 0.7]},
     "_du_x_1": {"type": "unknown", "shape": ["x"]},
     "k": {"type": "parameter", "default": 0.4}},
   "equations": [
     {"lhs": "_du_x_1", "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "x"}},
       "expr": {"op": "*", "args": [2, {"op": "index", "args": ["u", "i"]}, {"op": "index", "args": ["u", "i"]}]}}},
     {"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": {"op": "faq", "output_idx": ["i"], "args": [], "ranges": {"i": {"from": "x"}},
       "expr": {"op": "*", "args": [-1, "k", {"op": "index", "args": ["_du_x_1", "i"]}, {"op": "index", "args": ["u", "i"]}]}}}]}}}
"""

@testset "named steps: a source observed spelled like an intermediate" begin
    file = EarthSciAST.load_string(_INTER_NAMED_DOC)
    sv = sysview(file, "M")
    inters = EarthSciASTDiff._intermediates(sv, jacobian_bands(sv))
    @test all(x -> x[1] != "_du_x_1", inters) && any(x -> x[2] == "_du_x_1", inters)
    doc = jacobian_document(file, "M")
    @test haskey(doc["jacobians"], "M")
    f!, u0, p, _, _ = tw_build(file)
    @test Matrix(doc_jacobian(file).J) ≈ Matrix(ad_jacobian(f!, u0, p, 0.0)) rtol = 1.0e-12
end

@testset "named steps: one name as a string or a symbol" begin
    file = fixture("forcing_bracket.esm")
    sv = sysview(file, "Bracket")
    ser(es) = stable_json(Any[serialize_band(en) for en in es])
    for wrt in (:states, :parameters, :forcing)
        @test ser(jacobian_bands(sv; wrt = wrt, forcing = :F)) == ser(jacobian_bands(sv; wrt = wrt, forcing = "F"))
    end
    @test ser(jacobian_bands(sysview(file, "Bracket"); wrt = :parameters, parameters = :k)) ==
        ser(jacobian_bands(sysview(file, "Bracket"); wrt = :parameters, parameters = "k"))
    @test jacobian_document(file, "Bracket"; wrt = :parameters, parameters = :k) ==
        jacobian_document(file, "Bracket"; wrt = :parameters, parameters = ["k"])
end

@testset "named steps: tasks on one view share its layout" begin
    file = fixture("diamond_chain.esm")
    sv = sysview(file, "Chain")
    want = stable_json(Any[serialize_band(en) for en in jacobian_bands(sysview(file, "Chain"))])
    got = fetch.([Threads.@spawn stable_json(Any[serialize_band(en) for en in jacobian_bands(sv)]) for _ in 1:4])
    @test all(==(want), got)
    @test length(EarthSciASTDiff._STEP_CACHE) <= EarthSciASTDiff._STEP_CACHE_SIZE
end

@testset "named steps: direct partials stay inside domain guards" begin
    file = EarthSciAST.load_string(
        """
        {"esm": "1.1.0", "metadata": {"name": "GuardedPartial"},
         "index_sets": {"cell": {"kind": "interval", "size": 2}},
         "models": {"M": {
           "variables": {
             "x": {"type": "unknown", "shape": ["cell"], "default": [-1.0, 2.0]},
             "v": {"type": "unknown", "shape": ["cell"]},
             "o": {"type": "unknown", "shape": ["cell"]}},
           "equations": [
             {"lhs": "v", "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
               "ranges": {"i": {"from": "cell"}},
               "expr": {"op": "*", "args": [2, {"op": "index", "args": ["x", "i"]}]}}},
             {"lhs": "o", "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
               "ranges": {"i": {"from": "cell"}},
               "expr": {"op": "ifelse", "args": [
                 {"op": ">", "args": [{"op": "index", "args": ["v", "i"]}, 0]},
                 {"op": "sqrt", "args": [{"op": "index", "args": ["v", "i"]}]}, 0]}}},
             {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": "o"}]}}}
        """
    )
    flat = EarthSciAST.flatten(file)
    sv = sysview(flat)
    inters = EarthSciASTDiff._intermediates(sv, jacobian_bands(sv))
    # the partial is named once, with the condition it stands under
    partial = only(it for it in inters if startswith(it[1], "M._ddu_o_"))
    body = partial[3].expr_body
    @test body.op == "ifelse" && body.args[1].op == ">" && EarthSciASTDiff.iszero_lit(body.args[3])
    J, _ = flat_band_jacobian(flat; u = Dict("M.x[1]" => -1.0, "M.x[2]" => 2.0))
    @test J[("M.x[1]", "M.x[1]")] == 0.0
    @test J[("M.x[2]", "M.x[2]")] == 0.5
end

@testset "named steps: partials under conditions named once, conditions of a sum merged" begin
    file = fixture("guarded_partials.esm")
    sv = sysview(file, "M")
    defs = Dict(it[1] => it[3] for it in EarthSciASTDiff._intermediates(sv, jacobian_bands(sv)))
    outputs(n) = String[string(i) for i in defs[n].output_idx]
    # `a != 1` selects rows of `p`: a partial that does not read `a` leaves it out
    @test outputs("_ddu_p_1") == ["c"]
    @test outputs("_ddu_p_3") == ["c", "a"]
    # `a == 1` and `a == 2` share the name `a` and select rows alone: both are
    # left out. `w[a,1] > thr` is kept, reads `a`, and so keeps `a != 3` and
    # the chain's two conditions
    @test outputs("_ddu_q_1") == ["c"]
    @test outputs("_ddu_q_2") == ["c"]
    @test outputs("_ddu_q_3") == ["c", "a"]
    kept = EarthSciASTDiff.stable_json(EarthSciAST.serialize_expression(defs["_ddu_q_3"].expr_body))
    @test count("ifelse", kept) == 4
    # two terms of one sum under `tot > thr` are one `ifelse` over their sum
    coef = defs["_du_o_4"].expr_body
    guards = [x for x in coef.args if x isa OpExpr && x.op == "ifelse"]
    @test coef.op == "+" && length(guards) == 1 && only(guards).args[2].op == "+"
    # values with each condition true and false: `tot` above both thresholds,
    # between them, and below both
    bkw = (compiler = :interpreter,)
    f!, u, p, _, vm = tw_build(file; bkw...)
    for (x, y) in ((0.6, 0.1), (0.5, 0.03), (0.2, 0.1))
        for s in 1:3
            u[vm["x[1,$s]"]] = 0.7 + 0.05s
            u[vm["x[2,$s]"]] = x
        end
        u[vm["y[1]"]] = 0.2
        u[vm["y[2]"]] = y
        res = doc_jacobian(file; u = u, p = p, build_kwargs = bkw)
        @test Matrix(res.J) ≈ Matrix(ad_jacobian(f!, u, p, 0.0)) rtol = 1.0e-12
    end
end

@testset "named steps: an array every path passes is a narrow step" begin
    for (name, cut) in (("narrow_step", true), ("narrow_step_bypassed", false), ("narrow_step_shared", true))
        file = fixture("$name.esm")
        sv = sysview(file, "M")
        inters = EarthSciASTDiff._intermediates(sv, jacobian_bands(sv))
        # `act` is read over the two ion amounts, not the five salts
        ext = [maximum(r[2] for r in values(x[3].ranges) if r isa AbstractVector; init = 0) for x in inters if x[2] == "act"]
        @test !isempty(ext)
        @test (maximum(ext) < 5) == cut
        # the other path (`pull`, one salt per row) and the tendency's own
        # salt keep their bands
        bkw = (compiler = :interpreter,)
        f!, u, p, _, _ = tw_build(file; bkw...)
        res = doc_jacobian(file; u = u, p = p, build_kwargs = bkw)
        @test Matrix(res.J) ≈ Matrix(ad_jacobian(f!, u, p, 0.0)) rtol = 1.0e-12
    end
end

@testset "named steps: direct partials avoid padding $region" for (region, row_lo, j_lo) in (
        ("contraction windows", 1, 15),
        ("clipped rows", 15, 1),
    )
    file = EarthSciAST.load_string(
        """
        {"esm": "1.1.0", "metadata": {"name": "WindowPartial"},
         "index_sets": {"cell": {"kind": "interval", "size": 16}},
         "models": {"M": {
           "variables": {
             "x": {"type": "unknown", "default": 1.0},
             "y": {"type": "unknown", "shape": ["cell"], "default": 0.0},
             "a": {"type": "parameter", "shape": ["cell"], "default": 0.5},
             "b": {"type": "parameter", "shape": ["cell"], "default": 2.0},
             "v": {"type": "unknown", "shape": ["cell"]},
             "o": {"type": "unknown", "shape": ["cell"]}},
           "equations": [
             {"lhs": "v", "rhs": {"op": "faq", "args": [], "output_idx": ["j"],
               "ranges": {"j": {"from": "cell"}},
               "expr": {"op": "*", "args": ["x", {"op": "index", "args": ["b", "j"]}]}}},
             {"lhs": "o", "rhs": {"op": "faq", "args": [], "output_idx": ["i"],
               "ranges": {"i": {"from": "cell"}, "j": [$j_lo, 16]}, "reduce": "+",
               "expr": {"op": "ifelse", "args": [{"op": ">=", "args": ["i", $row_lo]},
                 {"op": "exp", "args": [{"op": "*", "args": [
                   {"op": "index", "args": ["a", "i"]}, {"op": "index", "args": ["v", "j"]}]}]}, 0]}}},
             {"lhs": {"op": "D", "args": ["x"], "wrt": "t"}, "rhs": 0},
             {"lhs": {"op": "D", "args": ["y"], "wrt": "t"}, "rhs": "o"}]}}}
        """
    )
    sv = sysview(file, "M")
    entries = jacobian_bands(sv)
    band = only(entries).band
    @test band.rows == [(row_lo, 16)]
    @test isempty(band.contracted)
    inters = EarthSciASTDiff._intermediates(sv, entries)
    @test any(it -> it[1] == "_du_o_1", inters)
    @test all(it -> !startswith(it[1], "_ddu_o_"), inters)
    u = Dict("M.y[$i]" => 0.0 for i in 1:16)
    u["M.x"] = 1.0
    J, _ = flat_band_jacobian(EarthSciAST.flatten(file); u)
    @test all(i -> J[("M.y[$i]", "M.x")] ≈ (17 - j_lo) * exp(1), row_lo:16)
end

@testset "direct product steps skip narrow discovery" begin
    sv = sysview(fixture("narrow_step.esm"), "M")
    info = EarthSciASTDiff._rec_info(sv)
    product = EarthSciASTDiff._product_steps(sv, :states, nothing, info)
    @test isempty(product.narrow)
    composed = EarthSciASTDiff._steps_pass(
        sv, info.ctx, info.obs, info.recs, :states, nothing, ["salt"], product.scalars, true
    )
    @test composed.narrow == Dict("ion" => Set(["salt"]))
end

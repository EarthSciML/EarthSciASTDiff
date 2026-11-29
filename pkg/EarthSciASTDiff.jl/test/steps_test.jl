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

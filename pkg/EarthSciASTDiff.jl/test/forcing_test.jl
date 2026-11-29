# Forcing-buffer and array-parameter columns (spec §4, §4.3): the
# `wrt = :forcing` axis over the cells of live data buffers (record axis
# included) and array parameters as real columns of `wrt = :parameters`.
# Pinned byte-for-byte by tests/goldens/forcing_bracket.{forcing,parameters}.*
# and by value in the matching `*.jvals.json`, which the other bindings must
# reproduce. Kept in step with scripts/regenerate-goldens.jl.

using EarthSciASTDiff: _evaluation_document, BandError

const FORCING_AXES = (:forcing, :parameters)

# The oracle: the same document with the named parameters promoted to states
# whose derivative is zero, so ForwardDiff through the tree-walk RHS with
# respect to the state vector differentiates with respect to the buffer
# contents too.
function _promoted(path, model, names)
    d = EarthSciASTDiff.JSON3.read(read(path, String), Dict{String, Any})
    m = d["models"][model]
    for n in names
        v = m["variables"][n]
        v["type"] = "unknown"
        delete!(v, "update")
        shape = [d["index_sets"][s]["size"] for s in v["shape"]]
        push!(
            m["equations"], Dict(
                "lhs" => Dict("op" => "D", "args" => [n], "wrt" => "t"),
                "rhs" => Dict(
                    "op" => "makearray", "args" => [],
                    "regions" => [[[1, k] for k in shape]], "values" => [0.0]
                )
            )
        )
    end
    return EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(d))
end

const BRACKET = joinpath(FIXTURES, "forcing_bracket.esm")

# A one-model document around `F` (shape [2, 5]) and a state `c` (shape [4])
# with the given `D(c)` body over `i`; `extra` adds variables.
function _bracket_doc(body; extra = Dict{String, Any}())
    O(kv...) = Dict{String, Any}(kv...)
    vars = O(
        "c" => O("type" => "unknown", "shape" => Any["x"], "default" => 0.5),
        "F" => O("type" => "parameter", "shape" => Any["rec", "xf"], "default" => 1.0),
    )
    merge!(vars, extra)
    return EarthSciAST.load_document(
        O(
            "esm" => "1.1.0", "metadata" => O("name" => "B"),
            "index_sets" => O(
                "x" => O("kind" => "interval", "size" => 4),
                "xf" => O("kind" => "interval", "size" => 5),
                "rec" => O("kind" => "interval", "size" => 2)
            ),
            "models" => O(
                "B" => O(
                    "variables" => vars,
                    "equations" => Any[
                        O(
                            "lhs" => O("op" => "D", "args" => Any["c"], "wrt" => "t"),
                            "rhs" => O(
                                "op" => "faq", "args" => Any[], "output_idx" => Any["i"],
                                "ranges" => O("i" => O("from" => "x")), "expr" => body
                            )
                        ),
                    ]
                )
            )
        )
    )
end
_ix(v, i...) = Dict{String, Any}("op" => "index", "args" => Any[v, i...])
_op(o, a...) = Dict{String, Any}("op" => o, "args" => Any[a...])

@testset "forcing: the forcing set" begin
    sv = sysview(fixture("forcing_bracket.esm"), "Bracket")
    # inferred: the array parameters with a `data` update; E (no update) and
    # the scalars stay on the parameters axis
    @test forcing_names(sv) == ["F", "G"]
    @test jacobian_columns(sv; wrt = :forcing) == [("F", [2, 5]), ("G", [2, 3])]
    @test jacobian_columns(sv; wrt = :parameters) ==
        [("E", [4]), ("dt", Int[]), ("k", Int[]), ("t_ref", Int[])]
    # an explicit set (a planner that builds the providers itself)
    @test forcing_names(sv, ["G"]) == ["G"]
    @test first.(jacobian_columns(sv; wrt = :parameters, forcing = ["G"])) ==
        ["E", "F", "dt", "k", "t_ref"]
    # a name that resolves to no buffer throws, never an empty axis
    @test_throws ArgumentError forcing_names(sv, ["F", "nope"])
    @test_throws ArgumentError jacobian_bands(sv; wrt = :forcing, forcing = ["c"])
end

@testset "forcing: goldens" begin
    golden_dir = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")
    file = fixture("forcing_bracket.esm")
    sv = sysview(file, "Bracket")
    for wrt in FORCING_AXES
        gold(kind) = joinpath(golden_dir, "forcing_bracket.$wrt.$kind.json")
        entries = jacobian_bands(sv; wrt = wrt)
        @test !isempty(entries)
        @test stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in entries]) ==
            read(gold("bands"), String)
        block = jacobian_document(file, "Bracket"; wrt = wrt)["jacobians"]["Bracket"]
        @test block["wrt"] == String(wrt)
        @test haskey(block, "columns") && !haskey(block, "structure")
        @test stable_json(block) == read(gold("block"), String)
        doc, _ = _evaluation_document(sv, entries)
        @test stable_json(doc) == read(gold("evaldoc"), String)
        doc0, _ = _evaluation_document(sv, entries; cse = false)
        p0 = isfile(gold("evaldoc-nocse")) ? gold("evaldoc-nocse") : gold("evaldoc")
        @test stable_json(doc0) == read(p0, String)
        w, back = parse_jacobian_block(block)
        @test w == wrt && length(back) == length(entries)
    end
    # the bracket: each record is its own column, the blend weight a factor
    # of the coefficient, and the regrid a contracted band over one record
    fb = jacobian_bands(sv; wrt = :forcing)
    cols = Set((en.u, en.v, stable_json(EarthSciASTDiff._ser_expr(en.band.cidx[1]))) for en in fb)
    @test ("c", "F", "1") in cols && ("c", "F", "2") in cols && ("S", "F", "1") in cols
    @test any(en -> en.v == "G" && !isempty(en.band.contracted), fb)
end

@testset "forcing: values against ForwardDiff through the RHS" begin
    if ESAST_SETUP_GEOMETRY
        file = fixture("forcing_bracket.esm")
        _, u00, _, _, vm0 = tw_build(file)
        rows = first.(sort(collect(vm0), by = last))
        u = [0.2 + 0.6 * abs(sin(2.3 * i)) for i in eachindex(u00)]
        for (wrt, names) in ((:forcing, ["F", "G"]), (:parameters, ["E"]))
            pf = _promoted(BRACKET, "Bracket", names)
            f!, uf, pp, _, vm = tw_build(pf)
            x = copy(uf)
            for (i, r) in enumerate(rows)
                x[vm[r]] = u[i]
            end
            # t = 0.37: w = 0.37; t = 2.0: w = 0 exactly (the record time)
            for t in (0.37, 2.0)
                Jad = ForwardDiff.jacobian((du, y) -> f!(du, y, pp, t), similar(x), x)
                res = doc_jacobian(file; wrt = wrt, u = u, t = t)
                @test res.rownames == rows
                checked = 0
                for (j, cn) in enumerate(res.colnames)
                    haskey(vm, cn) || continue
                    for (i, r) in enumerate(rows)
                        ad = Jad[vm[r], vm[cn]]
                        @test res.J[i, j] ≈ ad atol = 1.0e-12 * max(1.0, abs(ad))
                        ad != 0 && @test res.pattern[i, j]   # global ⊇ local
                    end
                    checked += 1
                end
                shapes = Dict(jacobian_columns(sysview(file, "Bracket"); wrt = wrt))
                @test checked == sum(n -> prod(shapes[n]), names)   # every promoted cell
            end
        end
        # the scalar parameter columns against ForwardDiff over `p`
        f!, u0, p, _, _ = tw_build(file)
        res = doc_jacobian(file; wrt = :parameters, u = u, p = p, t = 0.37)
        Jp = ForwardDiff.jacobian(collect(Float64, p)) do q
            du = similar(q, length(u)); f!(du, u, NamedTuple{keys(p)}(Tuple(q)), 0.37); du
        end
        for (k, n) in enumerate(keys(p))
            j = findfirst(==(String(n)), res.colnames)
            @test Vector(res.J[:, j]) ≈ Jp[:, k] atol = 1.0e-12
        end
    else
        @test_skip "needs EarthSciAST 0.16 (EarthSciAST#819)"
    end
end

@testset "forcing: value goldens reproduce" begin
    if ESAST_SETUP_GEOMETRY
        golden_dir = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")
        file = fixture("forcing_bracket.esm")
        for wrt in FORCING_AXES, sfx in ("", ".w0")
            g = EarthSciASTDiff.JSON3.read(
                read(joinpath(golden_dir, "forcing_bracket.$wrt$sfx.jvals.json"), String)
            )
            res0 = doc_jacobian(file; wrt = wrt)
            u = [Float64(g.u[Symbol(n)]) for n in res0.rownames]
            res = doc_jacobian(file; wrt = wrt, u = u, t = Float64(g.t))
            I, J, V = findnz(res.J)
            got = Dict((res.rownames[I[k]], res.colnames[J[k]]) => V[k] for k in eachindex(I))
            want = Dict((String(e[1]), String(e[2])) => Float64(e[3]) for e in g.entries)
            @test keys(got) == keys(want)
            @test all(isapprox(got[k], want[k]; rtol = 1.0e-10, atol = 1.0e-14) for k in keys(want))
        end
    else
        @test_skip "needs EarthSciAST 0.16 (EarthSciAST#819)"
    end
end

@testset "parameters: array-parameter columns are real (no silent drop)" begin
    if ESAST_SETUP_GEOMETRY
        file = fixture("forcing_bracket.esm")
        res = doc_jacobian(file; wrt = :parameters, t = 0.37)
        for i in 1:4
            j = findfirst(==("E[$i]"), res.colnames)
            @test j !== nothing
            @test res.J[findfirst(==("c[$i]"), res.rownames), j] == 1.0
        end
        @test res.colnames ==
            EarthSciASTDiff._column_names(jacobian_columns(sysview(file, "Bracket"); wrt = :parameters))
    else
        @test_skip "needs EarthSciAST 0.16 (EarthSciAST#819)"
    end
end

@testset "forcing: the Jᵀλ document is the transposed product" begin
    if ESAST_SETUP_GEOMETRY
        file = fixture("forcing_bracket.esm")
        _, u0, p, _, _ = tw_build(file)
        u = u0 .* (0.5 .+ rand(length(u0)))
        λ = randn(length(u0))
        for wrt in FORCING_AXES
            J = doc_jacobian(file; wrt = wrt, u = u, p = p, t = 0.37)
            g, cols = doc_vjp(file, λ; wrt = wrt, u = u, p = p, t = 0.37)
            @test cols == J.colnames
            @test g ≈ Matrix(J.J)' * λ atol = 1.0e-13
        end
    else
        @test_skip "needs EarthSciAST 0.16 (EarthSciAST#819)"
    end
end

@testset "forcing: live buffers through param_arrays" begin
    # The forcing buffers of a product document are bound like any array
    # parameter: read live, by reference, from `param_arrays`.
    file = fixture("forcing_bracket.esm")
    F = [1.0 1.25 1.5 1.75 2.0; 1.5 1.25 2.0 1.0 0.75]
    G = [0.2 0.4 0.6; 0.3 0.5 0.1]
    bufs = Dict{String, Any}("F" => copy(F), "G" => copy(G))
    kw = (param_arrays = bufs,)
    layout = _doc_source(file, nothing, kw)
    doc, io = jvp_document(file; wrt = :forcing)
    ev = _doc_evaluator(doc, io.model; build_kwargs = kw)
    dir = Dict(_doc_cell(io.v, "F[1,1]") => 1.0)
    iS = findfirst(==("S"), layout.rownames)
    col(u) = _doc_call(ev, layout, u, layout.p, 0.37, dir)(io.jvp["S"])
    @test col(layout.u0) ≈ -2 * 1.0 * layout.u0[iS]
    # S's row reads F[1,1]²: refill the buffer in place, as a provider does
    bufs["F"][1, 1] = 3.0
    # a bare build reads its buffers live: no refresh to announce
    @test col(layout.u0) ≈ -2 * 3.0 * layout.u0[iS]
end

@testset "forcing: several axes in one jacobians entry" begin
    file = fixture("forcing_bracket.esm")
    doc = jacobian_document(file, "Bracket"; wrt = [:states, :forcing])
    blocks = doc["jacobians"]["Bracket"]
    @test blocks isa AbstractVector && length(blocks) == 2
    @test [b["wrt"] for b in blocks] == ["states", "forcing"]
    golden_dir = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")
    @test stable_json(blocks[1]) == read(joinpath(golden_dir, "forcing_bracket.block.json"), String)
    @test stable_json(blocks[2]) ==
        read(joinpath(golden_dir, "forcing_bracket.forcing.block.json"), String)
    parsed = parse_jacobian_blocks(blocks)
    @test first.(parsed) == [:states, :forcing]
    @test first.(parse_jacobian_blocks(blocks[2])) == [:forcing]
    @test_throws ArgumentError jacobian_document(file, "Bracket"; wrt = [:states, :states])
    @test_throws ArgumentError parse_jacobian_blocks([blocks[2], blocks[2]])
end

@testset "forcing: refused rather than silently wrong" begin
    # a column index that reads a parameter is integer-valued, so piecewise
    # constant: its dimension becomes one-hot over the buffer's extent, every
    # point of which is a placeable column (spec §3.5)
    off = Dict{String, Any}("off" => Dict{String, Any}("type" => "parameter", "default" => 1))
    hot = _bracket_doc(_op("*", _ix("c", "i"), _ix("F", 1, _op("+", "i", "off"))); extra = off)
    en = only(jacobian_bands(hot, "B"; wrt = :forcing, forcing = ["F"]))
    @test [n for (n, _, _) in en.band.contracted] == ["_oh2"]
    @test en.band.cidx[2] == EarthSciAST.VarExpr("_oh2")
    # a literal offset is closed
    ok = _bracket_doc(_op("*", _ix("c", "i"), _ix("F", 2, _op("+", "i", 1))))
    @test length(jacobian_bands(ok, "B"; wrt = :forcing, forcing = ["F"])) == 1
    # a column outside the buffer's extent is an error, not a ghost skip.
    # EarthSciAST already refuses to build that RHS, so the assembly check is
    # reached with the (state-identical) layout of the in-range document.
    past = _bracket_doc(_op("*", _ix("c", "i"), _ix("F", 1, _op("+", "i", 2))))
    @test length(jacobian_bands(past, "B"; wrt = :forcing, forcing = ["F"])) == 1
    _, u0, _, _, vm = tw_build(ok)
    lay = (u0 = u0, var_map = vm)
    @test jacobian_pattern(ok; wrt = :forcing, forcing = ["F"], source_layout = lay).pattern |>
        nnz == 4
    @test_throws BandError jacobian_pattern(
        past; wrt = :forcing, forcing = ["F"], source_layout = lay
    )
    @test_throws BandError jvp_document(past; wrt = :forcing, forcing = ["F"])
    @test_throws BandError vjp_document(past; wrt = :forcing, forcing = ["F"])
    # a model that does not read the forcing set at all has an empty block
    none = _bracket_doc(_op("*", -1, _ix("c", "i")))
    @test isempty(jacobian_bands(none, "B"; wrt = :forcing, forcing = ["F"]))
end

@testset "parameters: an array parameter read past its extent is a ghost read" begin
    ok = _bracket_doc(_op("*", _ix("c", "i"), _ix("F", 2, _op("+", "i", 1))))
    _, u0, _, _, vm = tw_build(ok)
    lay = (u0 = u0, var_map = vm)
    # an array parameter read past its extent (F is not data-fed here) is a
    # ghost read, as the same stencil on a state is: i = 4 reads F[1,6]
    past = _bracket_doc(_op("*", _ix("c", "i"), _ix("F", 1, _op("+", "i", 2))))
    @test nnz(jacobian_pattern(past; wrt = :parameters, source_layout = lay).pattern) == 3
    # the Jv document guards that read with the in-extent conjuncts (spec
    # §9.1), so the ghost point contributes nothing and is never read
    doc, io = jvp_document(past; wrt = :parameters)
    rhs = only(
        eq["rhs"] for eq in doc["models"][io.model]["equations"]
            if eq["lhs"] isa AbstractDict && eq["lhs"]["args"] == [io.jvp["c"]]
    )
    @test occursin("\"<=\"", stable_json(rhs))
    f!, x0, pd, _, vm = _doc_evaluator(doc, io.model)
    x = copy(x0)
    for i in 1:4
        x[vm["c[$i]"]] = 1.0
    end
    for c in CartesianIndices((2, 5))
        x[vm["$(io.v["F"])[$(c[1]),$(c[2])]"]] = 1.0
    end
    du = zeros(length(x)); f!(du, x, pd, 0.0)
    @test [du[vm["$(io.jvp["c"])[$i]"]] for i in 1:4] == [1.0, 1.0, 1.0, 0.0]
    ghost = _bracket_doc(_op("*", -1, _ix("c", _op("+", "i", 1))))
    @test nnz(jacobian_pattern(ghost; source_layout = lay).pattern) == 3
end

@testset "forcing: an identically-zero derivative is an empty block" begin
    # forcing read only where the derivative is 0 (inside a piecewise-
    # constant op, or as an `ifelse` condition) yields no band and no error
    flr = _bracket_doc(_op("*", _ix("c", "i"), _op("floor", _ix("F", 1, "i"))))
    @test isempty(jacobian_bands(flr, "B"; wrt = :forcing, forcing = ["F"]))
    cond = _bracket_doc(
        _op("ifelse", _op(">", _ix("F", 1, "i"), 0), _op("*", -1, _ix("c", "i")), 0)
    )
    @test isempty(jacobian_bands(cond, "B"; wrt = :forcing, forcing = ["F"]))
    doc = jacobian_document(cond, "B"; wrt = [:states, :forcing], forcing = ["F"])
    states, forcing = doc["jacobians"]["B"]
    @test length(states["entries"]) == 1 && isempty(forcing["entries"])
end

@testset "forcing: one name or axis as a String" begin
    ok = _bracket_doc(_op("*", _ix("c", "i"), _ix("F", 2, _op("+", "i", 1))))
    sv = sysview(ok, "B")
    @test forcing_names(sv, "F") == forcing_names(sv, :F) == ["F"]
    sb = EarthSciASTDiff.serialize_band
    @test sb.(jacobian_bands(ok, "B"; wrt = :forcing, forcing = "F")) ==
        sb.(jacobian_bands(ok, "B"; wrt = :forcing, forcing = ["F"]))
    @test jacobian_document(ok, "B"; wrt = "forcing", forcing = "F")["jacobians"]["B"] ==
        jacobian_document(ok, "B"; wrt = :forcing, forcing = ["F"])["jacobians"]["B"]
    @test jacobian_document(ok, "B"; wrt = "states")["jacobians"]["B"]["wrt"] == "states"
end

@testset "forcing: rectangular axes carry no structure class" begin
    if ESAST_SETUP_GEOMETRY
        file = fixture("forcing_bracket.esm")
        @test doc_jacobian(file; wrt = :forcing).structure === nothing
        @test doc_jacobian(file; wrt = :parameters).structure === nothing
        @test doc_jacobian(file).structure isa Symbol
    else
        @test_skip "needs EarthSciAST 0.16 (EarthSciAST#819)"
    end
end

@testset "forcing: the evaluation document keeps array defaults row-major" begin
    # an array parameter's inline default is row-major nested JSON; written
    # flat (JSON3's column-major view of the loaded Array) it reloads rank-less
    file = fixture("forcing_bracket.esm")
    sv = sysview(file, "Bracket")
    doc, _ = _evaluation_document(sv, jacobian_bands(sv; wrt = :forcing))
    vars = doc["models"]["JacobianEval"]["variables"]
    @test vars["F"]["default"] == Any[Any[1.0, 1.25, 1.5, 1.75, 2.0], Any[1.5, 1.25, 2.0, 1.0, 0.75]]
    back = EarthSciAST.load_string(EarthSciASTDiff.JSON3.write(doc))
    for n in ("E", "F", "G")
        @test back.models["JacobianEval"].variables[n].default == sv.variables[n].default
    end
end

@testset "parameters: a chosen parameter set (spec §4.3)" begin
    file = fixture("forcing_bracket.esm")
    sv = sysview(file, "Bracket")
    golden_dir = joinpath(@__DIR__, "..", "..", "..", "tests", "goldens")
    sub = jacobian_bands(sv; wrt = :parameters, parameters = ["E", "k"])
    @test stable_json(Any[EarthSciASTDiff.serialize_band(en) for en in sub]) ==
        read(joinpath(golden_dir, "forcing_bracket.parameters-subset.bands.json"), String)
    @test stable_json(jacobian_document(file, "Bracket"; wrt = :parameters, parameters = ["E", "k"])["jacobians"]["Bracket"]) ==
        read(joinpath(golden_dir, "forcing_bracket.parameters-subset.block.json"), String)
    @test sort(unique([en.v for en in sub])) == ["E", "k"]
    # the chosen columns' entries are the full set's
    full = jacobian_bands(sv; wrt = :parameters)
    @test [EarthSciASTDiff.serialize_band(en) for en in full if en.v in ("E", "k")] ==
        [EarthSciASTDiff.serialize_band(en) for en in sub]
    @test_throws EarthSciASTDiff.BandError jacobian_bands(sv; wrt = :parameters, parameters = ["F"])
    @test_throws EarthSciASTDiff.BandError jacobian_bands(sv; wrt = :parameters, parameters = ["c"])
end

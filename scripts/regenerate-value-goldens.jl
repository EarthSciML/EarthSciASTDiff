# Regenerate tests/goldens/*.jvals.json — Jacobian VALUES at a pinned state —
# and *.hvals.json. The values come from EarthSciAST evaluating the Julia
# reference's product documents (pkg/EarthSciASTDiff.jl/test/docvals.jl): this
# package evaluates nothing itself. Other bindings compare against these with
# a tolerance (evaluation order makes bit-equality across runtimes
# unrealistic), and must produce EXACTLY the same (row, col) key set. Run
# after an intended rule change, like regenerate-goldens.jl.
using Pkg
using EarthSciAST, EarthSciASTDiff, OrderedCollections, SparseArrays
root = normpath(joinpath(@__DIR__, ".."))
# EarthSciAST's tree-walk right-hand side, as the test suite builds it
# (runtests.jl): EarthSciAST `main` removed the `build_evaluator` alias.
tw_build(input; kw...) = EarthSciASTDiff._tree_walk_build(input; kw...)
include(joinpath(root, "pkg", "EarthSciASTDiff.jl", "test", "docvals.jl"))
# `<name>.<axis>.jvals.json` for the other axes: wrt = :time (the single
# column `t`) at the same pinned point, and the forcing / parameter axes of
# the forcing fixture (canonical column space, spec §4) at two points of its
# frac-blend weight w = t - floor(t): t = 0.37 (`w = 0.37`) and t = 2.0
# (`.w0.`, w = 0 exactly: both bracket records still read, the second with a
# zero coefficient). The buffers and the array parameter take the document
# defaults, so the golden needs no array values of its own.
const STATE_NAMES = (
    "bd_chem", "adv_interior", "contracted_ops", "flux_form_adv",
    "minmod_adv", "contracting_observed", "tgrad_photolysis", "forcing_bracket",
    "filtered_scan", "semiring_reduce", "faq_operand_list",
    "pre_operator", "recurrence_sweep", "pbl_rank1", "array_ifelse",
    "array_ifelse_cells",
    "elementwise_quotient",
    "faq_elementwise",
    "guarded_partials",
    "narrow_step",
    "narrow_step_bypassed",
    "narrow_step_shared",
    "faq_elementwise_alignment",
    "param_chain",
    "gated_column",
    "guarded_quotient",
    "product_support_hoisted",
    "hoist_inner_index",
    "zero_term_under_filter",
    "product_reduction_scan",
    "sum_terms",
    "scalar_broadcast",
    "elementwise_operators",
    "operator_cells",
)
# The native compiler declines a derived model whose coefficients carry a sum,
# a filter or a non-`+` reduction (`compiler_refused_rule`); the interpreter
# evaluates them.
const INTERPRETED = ("contracted_ops", "contracting_observed", "filtered_scan", "semiring_reduce", "product_reduction_scan", "guarded_partials", "narrow_step", "narrow_step_bypassed", "sum_terms", "hoist_inner_index", "zero_term_under_filter")
for (name, wrt, t, tag) in Iterators.flatten(
        (
            ((n, :states, 0.7, "") for n in STATE_NAMES),
            (("tgrad_photolysis", :time, 0.7, ".time"), ("tgrad_named_steps", :time, 0.7, ".time"), ("tgrad_surface", :time, 0.7, ".time"), ("scalar_broadcast", :time, 0.7, ".time")),
            (("recurrence_sweep", :parameters, 0.7, ".parameters"), ("param_chain", :parameters, 0.7, ".parameters"), ("sum_terms", :parameters, 0.7, ".parameters"), ("scalar_broadcast", :parameters, 0.7, ".parameters"), ("elementwise_operators", :parameters, 0.7, ".parameters"), ("operator_cells", :parameters, 0.7, ".parameters")),
            (
                ("forcing_bracket", w, t, ".$w$sfx") for w in (:forcing, :parameters)
                    for (t, sfx) in ((0.37, ""), (2.0, ".w0"))
            ),
        )
    )
    file = EarthSciAST.load_path(joinpath(root, "tests", "valid", "$name.esm"))
    mname = first(keys(file.models))
    bkw = name in INTERPRETED ? (compiler = :interpreter,) : NamedTuple()
    source = EarthSciAST.load_path(written_out(joinpath(root, "tests", "valid"), name))
    f!, u0, p0, _, vm = tw_build(source; bkw...)
    n = length(u0)
    u = [0.2 + 0.6 * abs(sin(2.3 * i)) for i in 1:n]
    res = doc_jacobian(file; wrt = wrt, u = u, t = t, build_kwargs = bkw, source = source)
    rn, cn = res.rownames, res.colnames
    entries = Any[]
    I, J, V = findnz(res.J)
    for k in eachindex(I)
        push!(entries, Any[rn[I[k]], cn[J[k]], V[k]])
    end
    sort!(entries; by = e -> (e[1], e[2]))
    doc = OrderedDict{String, Any}(
        "t" => t,
        "u" => OrderedDict{String, Any}(rn[i] => u[i] for i in 1:n),
        "params" => p0 === nothing ? OrderedDict{String, Any}() :
            OrderedDict{String, Any}(String(k) => v for (k, v) in pairs(p0)),
        "entries" => entries
    )
    path = joinpath(root, "tests", "goldens", "$name$tag.jvals.json")
    write(path, stable_json(doc))
    println("wrote ", path, " (", length(entries), " stored entries)")
end
# The second columns a point of the pair's bands reaches with both of its
# columns inside their extents (a ghost point reaches nothing): structural,
# read off the bands by a point walk. Through a recurrence (spec §4.5) a
# second column may be a recurrence, which is no column of the axis, and the
# second axis's recurrence rows carry the contraction on to their columns.
function _reached2(file, wrt)
    sv = sysview(file, first(keys(file.models)))
    shapes = EarthSciASTDiff._ctx(sv).shapes
    inext(v, c) = all(1 <= c[d] <= get(shapes, v, Int[])[d] for d in eachindex(c))
    e2 = extended_bands(sv; wrt = wrt[2], second = wrt[1])
    isrec(v) = EarthSciASTDiff._is_recurrence(e2, v)
    out = Set{String}()
    for en in jacobian_bands2(sv; wrt = wrt)
        isrec(en.w) && continue
        EarthSciASTDiff._foreach_point(en.band) do _, _, c
            c1, c2 = c[1:(en.ncol)], c[(en.ncol + 1):end]
            inext(en.v, c1) && inext(en.w, c2) &&
                push!(out, EarthSciASTDiff._cellname(en.w, c2))
        end
    end
    for en in e2.rec_rows
        isrec(en.v) && continue
        EarthSciASTDiff._foreach_point(en.band) do _, _, c
            inext(en.v, c) && push!(out, EarthSciASTDiff._cellname(en.v, c))
        end
    end
    return out
end
# `<name>.<a1>-<a2>.hvals.json`: the second-order contraction (spec §4.4)
# `g = ∇_{a2} Σᵢ μᵢᵀ J wᵢ` (on a time pair `∇_{a2} (Σᵢ wᵢ μᵢ)ᵀ f_t`) at the
# pinned state and two pinned stage pairs, all carried in the golden by name.
# `g` lists every second column a band point reaches (the exact key set),
# sorted by name. Parameters take the document defaults.
for (name, wrt, t) in (
        ("bd_chem", (:states, :states), 0.7),
        ("arrhenius_chem", (:states, :states), 0.7),
        ("arrhenius_chem", (:states, :parameters), 0.7),
        ("forcing_bracket", (:states, :forcing), 0.37),
        ("forcing_bracket", (:time, :states), 0.37),
        ("forcing_bracket", (:time, :parameters), 0.37),
        ("forcing_bracket", (:time, :forcing), 0.37),
        ("tgrad_named_steps", (:time, :states), 0.7),
        ("tgrad_named_steps", (:time, :parameters), 0.7),
        ("tgrad_named_steps", (:time, :forcing), 0.7),
        ("tgrad_photolysis", (:time, :states), 0.7),
        ("minmod_adv", (:states, :states), 0.7),
        ("filtered_scan", (:states, :states), 0.7),
        ("semiring_reduce", (:states, :states), 0.7),
        ("pre_operator", (:states, :states), 0.7),
        ("recurrence_sweep", (:states, :states), 0.7),
        ("recurrence_sweep", (:states, :parameters), 0.7),
        ("tgrad_data_fixed", (:states, :parameters), 0.7),
        ("tgrad_data_fixed", (:time, :parameters), 0.7),
        ("param_chain", (:states, :states), 0.7),
        ("param_chain", (:states, :parameters), 0.7),
        ("param_chain", (:time, :states), 0.7),
        ("param_chain", (:time, :parameters), 0.7),
        ("narrow_step", (:states, :states), 0.7),
        ("narrow_step_shared", (:states, :states), 0.7),
        ("elementwise_operators", (:states, :states), 0.7),
        ("operator_cells", (:states, :states), 0.7),
        ("elementwise_operators", (:states, :parameters), 0.7),
        ("operator_cells", (:states, :parameters), 0.7),
    )
    file = EarthSciAST.load_path(joinpath(root, "tests", "valid", "$name.esm"))
    bkw = name in INTERPRETED ? (compiler = :interpreter,) : NamedTuple()
    source = EarthSciAST.load_path(written_out(joinpath(root, "tests", "valid"), name))
    rn = _doc_source(source, nothing, bkw).rownames
    cn = wrt[1] == :time ? ["t"] : rn
    u = [0.2 + 0.6 * abs(sin(2.3 * i)) for i in eachindex(rn)]
    ps = [
        (
            [sin(1.7 * k + 0.9 * s) for k in eachindex(rn)],
            wrt[1] == :time ? 0.5 + 0.25 * s : [cos(0.6 * k + 1.1 * s) for k in eachindex(cn)],
        ) for s in 1:2
    ]
    g, gn = doc_hvp(file, ps; wrt = wrt, u = u, t = t, build_kwargs = bkw, source = source)
    reached = sort!(
        [findfirst(==(c), gn) for c in _reached2(file, wrt)]; by = c -> gn[c]
    )
    doc = OrderedDict{String, Any}(
        "wrt" => Any[String(wrt[1]), String(wrt[2])],
        "t" => t,
        "u" => OrderedDict{String, Any}(rn[i] => u[i] for i in eachindex(rn)),
        "pairs" => Any[
            OrderedDict{String, Any}(
                "mu" => OrderedDict{String, Any}(rn[i] => μ[i] for i in eachindex(rn)),
                "w" => w isa Number ? w : OrderedDict{String, Any}(cn[i] => w[i] for i in eachindex(cn)),
            ) for (μ, w) in ps
        ],
        "g" => Any[Any[gn[c], g[c]] for c in reached],
    )
    path = joinpath(root, "tests", "goldens", "$name.$(wrt[1])-$(wrt[2]).hvals.json")
    write(path, stable_json(doc))
    println("wrote ", path, " (", length(reached), " second columns)")
end
# Flattened (coupled) fixtures: `<name>.jvals.json` from the evaluation
# document of the flattened system (spec §8.1), evaluated by EarthSciAST in
# one right-hand-side call and placed by each band point
# (test/docvals.jl `flat_band_jacobian`). The state cells take the canonical state order
# of spec §8; the parameters keep the document defaults.
for name in ("coupled_chem_advection", "lift_same_size_index_sets")
    flat = EarthSciAST.flatten(EarthSciAST.load_path(joinpath(root, "tests", "valid", "$name.esm")))
    t = 0.7
    cells = flat_state_cells(flat)
    u = OrderedDict{String, Any}(c => 0.2 + 0.6 * abs(sin(2.3 * i)) for (i, c) in enumerate(cells))
    J, _ = flat_band_jacobian(flat; u = u, t = t)
    entries = Any[Any[r, c, v] for ((r, c), v) in J]
    sort!(entries; by = e -> (e[1], e[2]))
    doc = OrderedDict{String, Any}(
        "t" => t, "u" => u, "params" => OrderedDict{String, Any}(), "entries" => entries,
    )
    path = joinpath(root, "tests", "goldens", "$name.jvals.json")
    write(path, stable_json(doc))
    println("wrote ", path, " (", length(entries), " stored entries)")
end
# `zero_power_product.points.json`: the power rule at a zero base (spec §3,
# `^`), J at the singular point m[1] = 0 (exponents 0 and a state exponent
# there, where the unguarded rule forms 0·0^(−1) and 0·log(0)) and at a point
# away from it. Every entry must be finite and match central differences of
# the source right-hand side, checked here before the golden is written.
let name = "zero_power_product"
    file = EarthSciAST.load_path(joinpath(root, "tests", "valid", "$name.esm"))
    # The native compiler declines a non-`+` reduction in a derived model.
    bkw = (compiler = :interpreter,)
    f!, u0, p0, _, vm = tw_build(file; bkw...)
    rn = first.(sort(collect(vm); by = last))
    t = 0.0
    function fd(u, j; h = 1.0e-6)
        up, um = copy(u), copy(u)
        up[j] += h; um[j] -= h
        dp, dm = zeros(length(u)), zeros(length(u))
        f!(dp, up, p0, t); f!(dm, um, p0, t)
        return (dp .- dm) ./ (2h)
    end
    points = Any[]
    for m1 in (0.0, 0.3)
        u = copy(u0)
        u[vm["m[1]"]] = m1
        res = doc_jacobian(file; u = u, t = t, build_kwargs = bkw)
        @assert res.rownames == rn
        I, J, V = findnz(res.J)
        all(isfinite, V) || error("$name: a non-finite entry at m[1] = $m1")
        for j in unique(J)
            c = fd(u, j)
            for k in findall(==(j), J)
                isapprox(V[k], c[I[k]]; rtol = 1.0e-6, atol = 1.0e-8) || error(
                    "$name: J[$(rn[I[k]]), $(rn[j])] = $(V[k]) at m[1] = $m1, central differences $(c[I[k]])"
                )
            end
        end
        entries = sort!(Any[Any[rn[I[k]], rn[J[k]], V[k]] for k in eachindex(I)]; by = e -> (e[1], e[2]))
        push!(
            points, OrderedDict{String, Any}(
                "u" => OrderedDict{String, Any}(rn[i] => u[i] for i in eachindex(rn)),
                "entries" => entries,
            )
        )
    end
    doc = OrderedDict{String, Any}(
        "description" => "Exact derivatives of $name.esm at the singular point m[1] = 0 and at a point away from it, where they match central differences (checked by scripts/regenerate-value-goldens.jl); params at the document defaults.",
        "params" => OrderedDict{String, Any}(String(k) => v for (k, v) in pairs(p0)),
        "t" => t,
        "points" => points,
    )
    path = joinpath(root, "tests", "goldens", "$name.points.json")
    write(path, stable_json(doc))
    println("wrote ", path, " (", sum(p -> length(p["entries"]), points), " stored entries)")
end
# `gated_column.points.json`: a tendency gated on the ice thickness that
# reads an observed divergence through two guarded terms (spec §4.5, the
# composition, step 3; EarthSciASTDiff#90), J and Jᵀλ at thck = 0, where the
# gate is closed and the divergence and its derivatives are not finite, and
# at thck = 3, where it is open. J must be finite and match central
# differences of the source right-hand side, and Jᵀλ must be J's transpose
# times λ, checked here before the golden is written.
let name = "gated_column"
    file = EarthSciAST.load_path(joinpath(root, "tests", "valid", "$name.esm"))
    f!, u0, p0, _, vm = tw_build(file)
    rn = first.(sort(collect(vm); by = last))
    t = 0.0
    function fd(u, j; h = 1.0e-6)
        up, um = copy(u), copy(u)
        up[j] += h; um[j] -= h
        dp, dm = zeros(length(u)), zeros(length(u))
        f!(dp, up, p0, t); f!(dm, um, p0, t)
        return (dp .- dm) ./ (2h)
    end
    λ = [0.5 + 0.25 * k for k in eachindex(rn)]
    points = Any[]
    for thck in (0.0, 3.0)
        u = copy(u0)
        u[vm["thck"]] = thck
        res = doc_jacobian(file; u = u, t = t)
        @assert res.rownames == rn
        I, J, V = findnz(res.J)
        all(isfinite, V) || error("$name: a non-finite entry at thck = $thck")
        for j in eachindex(rn)
            c = fd(u, j)
            for i in eachindex(rn)
                isapprox(res.J[i, j], c[i]; rtol = 1.0e-6, atol = 1.0e-8) || error(
                    "$name: J[$(rn[i]), $(rn[j])] = $(res.J[i, j]) at thck = $thck, central differences $(c[i])"
                )
            end
        end
        g, gn = doc_vjp(file, λ; u = u, t = t)
        @assert gn == rn
        all(isfinite, g) || error("$name: a non-finite Jᵀλ at thck = $thck")
        isapprox(g, transpose(Matrix(res.J)) * λ; rtol = 1.0e-12, atol = 1.0e-14) ||
            error("$name: Jᵀλ at thck = $thck is not J's transpose times λ")
        entries = sort!(Any[Any[rn[I[k]], rn[J[k]], V[k]] for k in eachindex(I)]; by = e -> (e[1], e[2]))
        push!(
            points, OrderedDict{String, Any}(
                "u" => OrderedDict{String, Any}(rn[i] => u[i] for i in eachindex(rn)),
                "entries" => entries,
                "vjp" => Any[Any[rn[i], g[i]] for i in eachindex(rn)],
            )
        )
    end
    doc = OrderedDict{String, Any}(
        "description" => "Exact derivatives of $name.esm with the gate closed (thck = 0, where the divergence the tendency reads is not finite) and open (thck = 3): J, matching central differences, and Jᵀλ (checked by scripts/regenerate-value-goldens.jl); params at the document defaults.",
        "params" => OrderedDict{String, Any}(String(k) => v for (k, v) in pairs(p0)),
        "t" => t,
        "lambda" => OrderedDict{String, Any}(rn[i] => λ[i] for i in eachindex(rn)),
        "points" => points,
    )
    path = joinpath(root, "tests", "goldens", "$name.points.json")
    write(path, stable_json(doc))
    println("wrote ", path, " (", sum(p -> length(p["entries"]), points), " stored entries)")
end
# `special_functions.points.json`: the esm 2.6.0 error functions (spec §3.1),
# J and Jᵀλ at the document defaults and at a second point, where u[1] − v
# changes sign (erfc's argument). J must match central differences of the
# source right-hand side and Jᵀλ must be J's transpose times λ, checked here
# before the golden is written.
let name = "special_functions"
    file = EarthSciAST.load_path(joinpath(root, "tests", "valid", "$name.esm"))
    f!, u0, p0, _, vm = tw_build(file)
    rn = first.(sort(collect(vm); by = last))
    t = 0.0
    function fd(u, j; h = 1.0e-6)
        up, um = copy(u), copy(u)
        up[j] += h; um[j] -= h
        dp, dm = zeros(length(u)), zeros(length(u))
        f!(dp, up, p0, t); f!(dm, um, p0, t)
        return (dp .- dm) ./ (2h)
    end
    λ = [0.5 + 0.25 * k for k in eachindex(rn)]
    points = Any[]
    for (u1, v) in ((nothing, nothing), (0.9, 0.1))
        u = copy(u0)
        u1 === nothing || (u[vm["u[1]"]] = u1)
        v === nothing || (u[vm["v"]] = v)
        res = doc_jacobian(file; u = u, t = t)
        @assert res.rownames == rn
        I, J, V = findnz(res.J)
        all(isfinite, V) || error("$name: a non-finite entry at u = $u")
        for j in eachindex(rn)
            c = fd(u, j)
            for i in eachindex(rn)
                isapprox(res.J[i, j], c[i]; rtol = 1.0e-6, atol = 1.0e-8) || error(
                    "$name: J[$(rn[i]), $(rn[j])] = $(res.J[i, j]) at u = $u, central differences $(c[i])"
                )
            end
        end
        g, gn = doc_vjp(file, λ; u = u, t = t)
        @assert gn == rn
        isapprox(g, transpose(Matrix(res.J)) * λ; rtol = 1.0e-12, atol = 1.0e-14) ||
            error("$name: Jᵀλ at u = $u is not J's transpose times λ")
        entries = sort!(Any[Any[rn[I[k]], rn[J[k]], V[k]] for k in eachindex(I)]; by = e -> (e[1], e[2]))
        push!(
            points, OrderedDict{String, Any}(
                "u" => OrderedDict{String, Any}(rn[i] => u[i] for i in eachindex(rn)),
                "entries" => entries,
                "vjp" => Any[Any[rn[i], g[i]] for i in eachindex(rn)],
            )
        )
    end
    doc = OrderedDict{String, Any}(
        "description" => "Exact derivatives of $name.esm (erf, erfc; gamma and loggamma of a parameter) at the document defaults and at u[1] = 0.9, v = 0.1: J, matching central differences, and Jᵀλ (checked by scripts/regenerate-value-goldens.jl); params at the document defaults.",
        "params" => OrderedDict{String, Any}(String(k) => v for (k, v) in pairs(p0)),
        "t" => t,
        "lambda" => OrderedDict{String, Any}(rn[i] => λ[i] for i in eachindex(rn)),
        "points" => points,
    )
    path = joinpath(root, "tests", "goldens", "$name.points.json")
    write(path, stable_json(doc))
    println("wrote ", path, " (", sum(p -> length(p["entries"]), points), " stored entries)")
end

# Second-order bands (esm-jacobian-spec.md §4.4): the band calculus applied
# once more, to the coefficients of the first-order bands. A Rosenbrock step
# contains J(uₙ) explicitly, so its discrete adjoint needs ∇(μᵀ J(u) w) once
# per step; that is a contraction of these entries, never a Hessian tensor.

"""
    JacEntry2

One second-order band: `∂²(equation for u)/∂v ∂w`. `band` is the first-order
entry's band with its coefficient replaced by `∂coef/∂(site of w)`: the same
`rows`, `ridx` and `contracted` (plus any dimensions the second site adds
under a nested sum), and `cidx` holding `v`'s column indices FOLLOWED by
`w`'s. The first `ncol` of them are `v`'s ([`col_idx`](@ref) /
[`col2_idx`](@ref) split them). Keeping both in one `Band` lets clipping,
merging and normalization run unchanged.
"""
struct JacEntry2
    u::String
    v::String
    w::String
    band::Band
    ncol::Int
end

col_idx(en::JacEntry2) = en.band.cidx[1:(en.ncol)]
col2_idx(en::JacEntry2) = en.band.cidx[(en.ncol + 1):end]

# A second-order `wrt` is a pair: the first derivative's axis, then the
# second's (esm-jacobian-spec.md §4.4).
_axis_pair(wrt::Pair) = _axis_pair((wrt.first, wrt.second))
function _axis_pair(wrt)::Tuple{Symbol, Symbol}
    (wrt isa Union{Tuple, AbstractVector} && length(wrt) == 2) ||
        throw(ArgumentError("a second-order wrt is a pair (a1, a2), got $wrt"))
    a1, a2 = Symbol(wrt[1]), Symbol(wrt[2])
    a1 in (:states, :time) ||
        throw(ArgumentError("the first axis of a pair must be :states or :time, got $a1"))
    a2 in (:states, :parameters, :forcing) || throw(
        ArgumentError("the second axis of a pair must be :states, :parameters or :forcing, got $a2")
    )
    return (a1, a2)
end

"""
    jacobian_bands2(file::EsmFile, model_name; wrt = (:states, :states), forcing = nothing) -> Vector{JacEntry2}
    jacobian_bands2(flat::FlattenedSystem;    wrt = (:states, :states), forcing = nothing) -> Vector{JacEntry2}
    jacobian_bands2(sv::SysView;              wrt = (:states, :states), forcing = nothing) -> Vector{JacEntry2}

Second-order bands for the axis pair `wrt = (a1, a2)`, `a1 ∈ (:states, :time)`
and `a2 ∈ (:states, :parameters, :forcing)`: every first-order entry of the
`a1` axis ([`jacobian_bands`](@ref)) with its coefficient differentiated by
the same calculus with respect to every site of every `a2` target, broadcast
over the entry's rows with region clipping and re-merging. No new rules: the
non-smooth policy (spec §3.2) applies again, and the pattern is the global
structural union over branches.

A time pair `(:time, a2)` with no active recurrence takes `t` second
(spec §4.4: with branches frozen the mixed partials commute): the time bands
of each first-order `a2` entry's coefficient, through the time companions
(spec §4.2), so the chain through the observed that move with `t` is written
once rather than inlined into every row.

`(r, c, s)` and `(r, s, c)` come out independently, from distinct first-order
entries; consumers must not assume either is deduplicated. On the
`:parameters` and `:forcing` second axes every `col2_idx` must be closed at
build time, as on the first-order axes (esm-jacobian-spec.md §4.3).
"""
jacobian_bands2(file::EarthSciAST.EsmFile, model_name; kw...) =
    jacobian_bands2(sysview(file, model_name); kw...)
jacobian_bands2(flat::EarthSciAST.FlattenedSystem; kw...) =
    jacobian_bands2(sysview(flat); kw...)
jacobian_bands2(sv::SysView; wrt = (:states, :states), forcing = nothing, parameters = nothing) =
    last(_bands2(_with_parameters(sv, parameters), _axis_pair(wrt)..., forcing))

# (extended first-order system, second-order entries). The first-order pass
# inlines the observed that move with EITHER axis: one that reads only
# parameters (an Arrhenius rate) is opaque on the state axis, and would hide
# its parameter sites from the second derivative. A recurrence is a second
# column too (esm-jacobian-spec.md §4.5): the rows and columns are the
# extended system's. `memo` shares that pass with the other blocks of one
# emission.
function _bands2(sv::SysView, a1::Symbol, a2::Symbol, forcing, memo::_FirstOrder = _FirstOrder())
    ctx = _ctx(sv)
    t2 = _targets(sv, a2, forcing, a2 == :states ? _observed_defs(sv) : nothing)
    # A time pair takes `t` second, through the companions (companions.jl);
    # through an active recurrence it inlines, as below.
    if a1 == :time
        tp = _time_pair_bands(sv, a2, forcing, memo, t2)
        if tp !== nothing
            a2 in (:parameters, :forcing) && foreach(_check_closed_col2, tp)
            t = _Interner()
            tp = JacEntry2[JacEntry2(en.u, en.v, en.w, _intern_band(t, en.band), en.ncol) for en in tp]
            return ExtendedBands(Recurrence[], JacEntry[], JacEntry[], Int[], Dict{String, String}()), tp
        end
    end
    # A pair with no active recurrence keeps both axes' named steps (§4.4).
    pp = _pair_steps_bands(sv, a1, a2, forcing, memo, t2)
    if pp !== nothing
        e1, ps = pp
        a2 in (:parameters, :forcing) && foreach(_check_closed_col2, ps)
        t = _Interner()
        ps = JacEntry2[JacEntry2(en.u, en.v, en.w, _intern_band(t, en.band), en.ncol) for en in ps]
        return e1, ps
    end
    e1 = _first_order_ext!(memo, sv, a1, a2, forcing, t2)
    tset = union(Set{String}(t2), Set{String}(r.name for r in e1.recurrences))
    out = JacEntry2[]
    for en in Iterators.flatten((e1.rows, e1.rec_rows))
        for w in sort!(String[x for x in free_variables(en.band.coef) if x in tset])
            for b in merge_bands(_coef_bands(en.band, w, ctx))
                push!(out, JacEntry2(en.u, en.v, w, normalize_band(b), length(en.band.cidx)))
            end
        end
    end
    if a2 in (:parameters, :forcing)
        for en in out
            _is_recurrence(e1, en.w) || _check_closed_col2(en)
        end
    end
    # The second derivatives repeat the first-order coefficients' shared
    # subtrees band after band: intern them as the first-order pass is.
    t = _Interner()
    out = JacEntry2[JacEntry2(en.u, en.v, en.w, _intern_band(t, en.band), en.ncol) for en in out]
    return e1, out
end

# A pair `[a1, a2]` (a1 not `"time"`) by named steps (§4.4, §4.6): the `a1`
# pass keeps its named steps, and its named intermediates are observed of a
# named-steps pass over the `a2` targets. Each first-order coefficient's
# bands with respect to an `a2` target are its own; with respect to an
# observed or intermediate that moves with `a2`, they are composed with that
# column's composed `a2` bands — nothing is inlined. The first-order column
# indices come first in every band's `cidx` (the pair's `col_idx`). Bands of
# one entry and second column are combined and merged as on a first-order
# row. `nothing` when a recurrence is active on either axis: that pair keeps
# the inlining path.
function _pair_steps_bands(sv::SysView, a1::Symbol, a2::Symbol, forcing, memo, t2)
    info = _rec_info!(memo, sv)
    if !isempty(info.recs)
        t1 = _targets(sv, a1, forcing, info.obs)
        isempty(_active(info.recs, info.obs, union(Set{String}(t1), Set{String}(t2)))) || return nothing
    end
    ext = _extended_pass(sv, info.ctx, info.obs, a1, forcing, String[]; info = info)
    e1 = ext.rows
    inter = Dict{String, ASTExpr}(
        n => d for (n, _, d, k) in _intermediates(sv, e1; forcing = forcing, info = info) if k == 1
    )
    rn = Set{String}(r.name for r in info.recs)
    obs = Dict{String, ASTExpr}(k => v for (k, v) in info.obs if !(k in rn))
    scalars = _declared_scalars(sv, info.obs)
    # the narrow steps of the second axis's own pass, so that an observed's
    # intermediates are the same ones
    narrow = _narrow_steps(sv, info.ctx, obs, t2, scalars)
    merge!(obs, inter)
    st = _steps_setup(
        sv, info.ctx, obs, t2, scalars, true; letter = _STEP_LETTER[a2], narrow = narrow
    )
    ctx = st.ctx
    out = JacEntry2[]
    for en in e1
        b = en.band
        n = length(b.cidx)
        coef = _with_layer(ctx.refs) do
            inline_observed(
                b.coef, st.inline; shapes = ctx.shapes, axes = ctx.axes,
                rank_obs = merge(info.obs, inter), scalars = st.scalars
            )
        end
        b0 = _rebuild(b; coef = coef)
        bycol = Dict{String, Vector{Band}}()
        # the bands `bs` onto observed `x` (their first `n` column indices the
        # first axis's) composed with `x`'s own: onto the targets a narrow step
        # `x` ends (`ended`), or onto the other columns
        function through!(acc, x, bs, ended)
            ends = get(Set{String}, st.narrow, x)
            inner = JacEntry[e for e in _steps_composed!(st, x) if (e.v in ends) == ended]
            outer = Band[_rebuild(y; cidx = y.cidx[(n + 1):end]) for y in bs]
            for w in sort!(unique(String[e.v for e in inner]))
                ib = Band[e.band for e in inner if e.v == w]
                for z in _compose(outer, ib, w, ctx, true)
                    push!(get!(acc, w, Band[]), _steps_sum_free(_rebuild(z; cidx = vcat(b.cidx, z.cidx)), true))
                end
            end
            return acc
        end
        for x in sort!(String[v for v in free_variables(coef) if v in st.targets || v in st.cols])
            bs = _coef_bands(b0, x, ctx)
            (x in st.targets || haskey(st.narrow, x)) && append!(get!(bycol, x, Band[]), bs)
            x in st.targets || through!(bycol, x, bs, false)
        end
        # the bands onto a narrow step pass through it to its targets (§4.6)
        for x in sort!(collect(keys(st.narrow)))
            haskey(bycol, x) || continue
            through!(bycol, x, merge_bands(_steps_combine(pop!(bycol, x), true)), true)
        end
        for w in sort!(collect(keys(bycol)))
            for y in merge_bands(_steps_combine(bycol[w], true))
                push!(out, JacEntry2(en.u, en.v, w, normalize_band(y), n))
            end
        end
    end
    return ext, out
end

# One band per site of `w` in a first-order coefficient, broadcast over the
# entry's rows: `_scalar_bands!` with the entry's contracted names bound too.
# A coefficient may hold operator references (operator_refs.jl): scalar ones
# are differentiated by the derivative table's reference row under the view's
# layer; an array one is read as an intermediate, its bands with respect to
# `w` composed with the coefficient's with respect to it (as `_ref_bands`).
function _coef_bands(b::Band, w::String, ctx::Ctx)
    L = ctx.refs
    L === nothing && return _coef_site_bands(b, clip_regions(b.coef, b.ridx, b.rows), w, ctx)
    return _with_layer(L) do
        out = Band[]
        for (rows2, body) in clip_regions(b.coef, b.ridx, b.rows)
            # a band's row and contracted names index its coefficient as an
            # enclosing faq's would: a reference reading them is an
            # intermediate over them (§3.6)
            scope = Pair{String, Any}[]
            for (k, r) in enumerate(b.ridx)
                r isa String && push!(scope, r => Any[rows2[k][1], rows2[k][2]])
            end
            for (n, lo, hi) in b.contracted
                push!(scope, n => Any[lo, hi])
            end
            body2, ps = _abstract_refs(L, body, ctx; v = w, scope = scope)
            if isempty(ps)
                append!(out, _coef_site_bands(b, [(rows2, body)], w, ctx))
                continue
            end
            shapes = copy(ctx.shapes); origins = copy(ctx.origins)
            for (n, P) in ps
                isempty(P.ext) && continue
                shapes[n] = P.ext; origins[n] = P.org
            end
            ctx2 = Ctx(ctx.index_sets, shapes, ctx.params, L, origins, ctx.axes)
            fv = free_variables(body2)
            got = Band[]
            w in fv && append!(got, _coef_site_bands(b, [(rows2, body2)], w, ctx2))
            for (n, P) in ps
                (n in fv && w in free_variables(P.ref)) || continue
                inner = _ref_value_bands(L, P.ref, w, ctx, true)
                isempty(inner) && continue
                inner = Band[_one_hot_band(_with_scope(x, P), w, ctx) for x in inner]
                # the bands of the coefficient with respect to the
                # intermediate, their columns its cells only
                outer = Band[
                    _rebuild(x; cidx = x.cidx[(length(b.cidx) + 1):end])
                        for x in _coef_site_bands(b, [(rows2, body2)], n, ctx2)
                ]
                for x in _compose(outer, inner, w, ctx, true)
                    push!(got, _rebuild(x; cidx = vcat(b.cidx, x.cidx)))
                end
            end
            append!(out, Band[_restore(x, ps) for x in got])
        end
        return out
    end
end

# The bands of the sites of `w` in the clipped regions `pieces` (row box,
# coefficient body) of b's coefficient.
function _coef_site_bands(b::Band, pieces, w::String, ctx::Ctx)
    out = Band[]
    outer = String[[r for r in b.ridx if r isa String]; [n for (n, _, _) in b.contracted]]
    occ = _OccIndex(w)                 # one occurrence index for every region
    for (rows2, body) in pieces
        nested = _nested_sums(body, w, outer)
        taken = Ref{Union{Nothing, Set{String}}}(nothing)
        for s in sorted_sites(body, w)
            s.expr isa VarExpr && is_array(ctx, w) && throw(
                BandError("whole-array reference to `$w` in a band coefficient")
            )
            c2 = s.expr isa VarExpr ? ASTExpr[] : ASTExpr[s.expr.args[2:end]...]
            c2, d, extra, g = _lift_nested(nested, s, body, c2, dscalar(body, s, _SiteScan(occ, s)), ctx, outer, taken)
            coef2 = _simp(d)
            iszero_lit(coef2) && continue
            c2, coef2, contracted = _one_hot(c2, coef2, vcat(b.contracted, extra), b.ridx, w, ctx)
            push!(
                out, Band(
                    rows2, b.ridx, vcat(b.cidx, c2), coef2, contracted, _conj(b.guard, g), b.join
                )
            )
        end
    end
    return out
end

_check_closed_col2(en::JacEntry2) = _check_closed(
    en.band, col2_idx(en),
    c -> "second column index $(_json(c)) of `$(en.w)` in ∂²($(en.u))/∂$(en.v)∂$(en.w)"
)

# `:block_diagonal` when the first-order state block is and every second
# column sits on the row's own cell, so the contraction is lane-local;
# `nothing` (field omitted) otherwise, and always on a time pair.
function _structure2(
        e1::Vector{JacEntry}, entries::Vector{JacEntry2}, sv::SysView, a1::Symbol,
        memo::_FirstOrder = _FirstOrder()
    )
    a1 == :states || return nothing
    _structure!(memo, e1, sv) == :block_diagonal || return nothing
    ctx = _ctx(sv)
    for en in entries
        haskey(ctx.shapes, en.u) == haskey(ctx.shapes, en.w) || return nothing
        c2 = col2_idx(en)
        isempty(c2) && continue
        length(c2) == length(en.band.ridx) || return nothing
        _positional(ctx, en.u, en.w) || return nothing
        all(((c, r),) -> _offset_class(c, r) == :diag, zip(c2, en.band.ridx)) ||
            return nothing
    end
    return :block_diagonal
end

# ── emission ─────────────────────────────────────────────────────────────────

function serialize_band(en::JacEntry2)
    b = en.band
    d = OrderedDict{String, Any}(
        "row" => en.u,
        "col" => en.v,
        "col2" => en.w,
        "rows" => Any[Any[lo, hi] for (lo, hi) in b.rows],
        "row_idx" => Any[b.ridx...],
        "col_idx" => Any[_ser_expr(c) for c in col_idx(en)],
        "col2_idx" => Any[_ser_expr(c) for c in col2_idx(en)],
        "coef" => _ser_expr(b.coef),
    )
    isempty(b.contracted) ||
        (d["contracted"] = Any[Any[n, lo, hi] for (n, lo, hi) in b.contracted])
    b.guard === nothing || (d["where"] = _ser_expr(b.guard))
    if b.join !== nothing
        d["join"] = b.join[1]
        d["join_ranges"] = OrderedDict{String, Any}(b.join[2]...)
    end
    return d
end

function parse_band2(d::AbstractDict)::JacEntry2
    en = parse_band(d)
    c2 = ASTExpr[expression_from_json(c) for c in d["col2_idx"]]
    b = en.band
    return JacEntry2(
        en.u, en.v, String(d["col2"]),
        _rebuild(b; cidx = vcat(b.cidx, c2)), length(b.cidx)
    )
end

_with_band(en::JacEntry2, b::Band) = JacEntry2(en.u, en.v, en.w, b, en.ncol)

# The `"jacobians"` block of one axis pair (esm-jacobian-spec.md §4.4): no
# factorization, `structure` only when the contraction is lane-local, and the
# second axis's `columns` when it is a parameter or forcing axis.
function _jacobian_block(
        sv::SysView, wrt::Tuple{Symbol, Symbol}, memo::_FirstOrder = _FirstOrder();
        forcing = nothing, cse::Bool = false, cse_min_nodes::Int = 12,
        column_axis = nothing,      # a pair block has no structure class to refine
        cell_axes = nothing
    )
    a1, a2 = wrt
    e1, entries = _bands2(sv, a1, a2, forcing, memo)
    through = !isempty(e1.recurrences)
    block = _block(
        Any[String(a1), String(a2)], entries,
        a2 in (:parameters, :forcing) ? _columns_field(sv, a2, forcing) : nothing,
        # through a recurrence the contraction is not lane-local (§4.5)
        through ? nothing : _structure2(e1.rows, entries, sv, a1, memo), cse, cse_min_nodes
    )
    through && (block["recurrences"] = _recurrences_field(e1.recurrences))
    comps = _intermediates(sv, entries; forcing = forcing, info = _rec_info!(memo, sv))
    isempty(comps) || (block["intermediates"] = _companions_field(comps))
    return block
end

# A pair block's `recurrences` field (esm-jacobian-spec.md §4.5): each active
# recurrence's name and its 1-based recurrence dimension, in recurrence
# order. Entries naming one as `row`, `col` or `col2` are terms of the chain
# rule through it, which only the §9.7 contraction completes.
_recurrences_field(recs::Vector{Recurrence}) = Any[
    OrderedDict{String, Any}("name" => r.name, "dim" => r.dim) for r in recs
]

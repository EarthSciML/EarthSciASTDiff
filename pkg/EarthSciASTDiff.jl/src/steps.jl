# Named steps on every axis (esm-jacobian-spec.md §4.6): the bands of a row
# are composed through the observed graph rather than read off the row with
# every observed inlined. Each observed that moves with the axis is a column
# of the band calculus; its own definition is differentiated once, and its
# bands onto the axis's targets are composed once and memoized, so the cost
# grows with the number of observed, not with the number of paths through
# them. Nothing is inlined and then deduplicated, and there is no threshold.
# (The time companions, companions.jl, are this mechanism's time case.)

"""
    _Steps

One pass's named-step layout: `targets` the axis's columns; `cols` the
observed that move with them and are columns too (those a column index does
not need inlined); `inline` the pass's inlining map (the observed a column
index reads); `ctx` the band context with every column's extents; `composed`
the bands of each observed onto the targets, memoized by offset mode (`JacEntry(o, v,
band)`, `v` a target), each coefficient (full mode) a read of the band's
named intermediate; `letter` the axis letter of the intermediates' names
(`u`, `p`, `f`); `inters` every intermediate named so far, name → (observed,
definition, 1: declared without a shape); `partials` the reads of the named
direct partials (§4.6), by observed, column, direct band and position, and
`npartials` how many each observed has; `taken` the names an
intermediate's name must be clear of; `narrow` the narrow steps
(`_narrow_steps`), each with the targets whose bands end on it. A layout is shared through `_STEP_CACHE`, so `lock` guards everything that fills `composed`, `inters`,
`taken` and `busy` (`_steps_row`, `_steps_composed!`): two tasks on one
layout take turns, and neither sees the other's half-composed observed.
"""
struct _Steps
    narrow::Dict{String, Set{String}}
    letter::String
    taken::Set{String}
    inters::Dict{String, Tuple{String, ASTExpr, Int}}
    targets::Set{String}
    cols::Set{String}
    inline::Dict{String, ASTExpr}
    obs::Dict{String, ASTExpr}
    ctx::Ctx
    scalars::Set{String}
    co::Bool
    canonical_offsets::Bool
    composed::Dict{Tuple{String, Bool}, Vector{JacEntry}}
    direct::Dict{String, Vector{JacEntry}}
    partials::Dict{Tuple{String, String, Int, Int}, ASTExpr}
    npartials::Dict{String, Int}
    busy::Set{String}
    lock::ReentrantLock
end

# The layout of a pass over `targets`. `obs` is every observed definition
# with the recurrences left out; `scalars` the declared scalars that are not
# observed.
function _steps_setup(
        sv::SysView, ctx::Ctx, obs::Dict{String, ASTExpr}, targets, scalars, co::Bool;
        letter::String = "u", canonical_offsets::Bool = false, narrow::Dict{String, Set{String}} = Dict{String, Set{String}}()
    )
    taken = Set{String}(String(n) for n in keys(sv.variables))
    union!(taken, String(n) for n in keys(sv.index_sets))
    tset = Set{String}(targets)
    moving = _moving_observed(obs, tset)
    sub = _subscript_observed!(Set{String}(), obs, sv.equations, moving)
    cols = setdiff(moving, sub)
    shapes = copy(ctx.shapes)
    memo = Dict{String, Vector{Int}}()
    for o in sort!(collect(cols))
        ext = _obs_extents(o, sv, obs, ctx, memo, Set{String}())
        isempty(ext) || (shapes[o] = ext)
    end
    ctx2 = Ctx(ctx.index_sets, shapes, ctx.params, ctx.refs, ctx.origins, ctx.axes)
    return _Steps(
        narrow, letter, taken, Dict{String, Tuple{String, ASTExpr, Int}}(), tset, cols, Dict{String, ASTExpr}(n => obs[n] for n in sub), obs, ctx2,
        Set{String}(scalars), co, canonical_offsets, Dict{Tuple{String, Bool}, Vector{JacEntry}}(),
        Dict{String, Vector{JacEntry}}(), Dict{Tuple{String, String, Int, Int}, ASTExpr}(),
        Dict{String, Int}(), Set{String}(), ReentrantLock()
    )
end

# The layout `base` of the target `s` alone, whose bands end on `w`: the
# observed that do not move with `s` are no columns, and the bands `base` holds
# of an observed that does not read `w` are kept.
function _ending_on(base::_Steps, w::String, s::String, with_s::Set{String}, behind)
    composed = Dict{Tuple{String, Bool}, Vector{JacEntry}}(
        k => JacEntry[e for e in es if e.v == s]
            for (k, es) in base.composed if k[1] in with_s && !(k[1] in behind)
    )
    return _Steps(
        Dict{String, Set{String}}(w => Set{String}((s,))), base.letter, copy(base.taken),
        Dict{String, Tuple{String, ASTExpr, Int}}(), Set{String}((s,)), intersect(base.cols, with_s),
        base.inline, base.obs, base.ctx, base.scalars, base.co, base.canonical_offsets, composed,
        Dict{String, Vector{JacEntry}}(), Dict{Tuple{String, String, Int, Int}, ASTExpr}(),
        Dict{String, Int}(), Set{String}(), ReentrantLock()
    )
end

# The narrow steps of a single axis's pass over `targets` (§4.6), at most one
# per target: the smallest array observed that moves with the target, holds
# fewer values than it, and through which the target reaches every other
# observed, but for the observed the array is formed from and for bands that
# read one entry of the target per row. Another target's bands pass through
# it. Chosen from the source's observed graph, their shapes and the structure
# of their bands, never from a value. `obs` is every observed definition of the source with the
# recurrences left out.
function _narrow_steps(sv::SysView, ctx::Ctx, obs::Dict{String, ASTExpr}, targets, scalars)::Dict{String, Set{String}}
    size_of(c, n) = prod(get(c.shapes, n, Int[]); init = 1)
    out = Dict{String, Set{String}}()
    tset = Set{String}(targets)
    # a sum over the target: not one entry per row, nor only the pairs a join
    # or a condition keeps
    sums(b) = !isempty(b.contracted) && b.join === nothing && b.guard === nothing
    wide(e, s) = e.v == s && !isempty(e.band.contracted)
    base = nothing
    arrays = sort!(String[t for t in tset if size_of(ctx, t) > 1])
    isempty(arrays) && return out
    deps = Dict(n => free_variables(e) for (n, e) in obs)
    readers = Dict{String, Vector{String}}()
    for (n, names) in deps, m in names
        push!(get!(readers, m, String[]), n)
    end
    function reachable(edges, start)
        seen = Set{String}()
        stack = String[start]
        while !isempty(stack)
            for m in get(edges, pop!(stack), ())
                m in seen && continue
                push!(seen, m)
                push!(stack, m)
            end
        end
        return seen
    end
    for s in arrays
        with_s = reachable(readers, s)
        isempty(with_s) && continue
        base === nothing && (base = _steps_setup(sv, ctx, obs, tset, scalars, false))
        found = String[w for w in with_s if w in base.cols && haskey(base.ctx.shapes, w) && size_of(base.ctx, w) < size_of(ctx, s)]
        isempty(found) && continue
        reads = Dict(o => String[m for m in deps[o] if m in with_s] for o in with_s)
        # Only counts enter the §4.6 ordering. Count distinct ancestors at
        # joins, then propagate counts down single-parent chains.
        counts = Dict{String, Int}()
        work = String[o for o in with_s if length(reads[o]) != 1]
        while !isempty(work)
            o = pop!(work)
            parents = reads[o]
            counts[o] = length(parents) == 1 ? counts[only(parents)] + 1 : length(reachable(reads, o))
            for n in get(readers, o, ())
                length(reads[n]) == 1 && push!(work, n)
            end
        end
        # Leave cycles to the usual composition error.
        for o in with_s
            haskey(counts, o) || (counts[o] = length(reachable(reads, o)))
        end
        for w in sort!(found; by = w -> (size_of(base.ctx, w), counts[w], w))
            own = JacEntry[e for e in _steps_composed!(base, w) if e.v == s]
            (isempty(own) || !all(e -> sums(e.band), own)) && continue
            before = reachable(reads, w)
            behind_w = reachable(readers, w)
            rest = [(counts[o], o, o in behind_w) for o in with_s if o != w && !(o in before) && o in base.cols]
            sort!(rest)
            # a path beside the array: the observed that do not read it have the
            # bands of the pass without a narrow step
            any(((_, o, behind),) -> !behind && any(e -> wide(e, s), _steps_composed!(base, o)), rest) && continue
            # those that read it, onto this target alone
            st = _ending_on(base, w, s, with_s, behind_w)
            through = beside = false
            for (_, o, behind) in rest
                behind || continue
                bands = _steps_composed!(st, o)
                through |= any(e -> e.v == w, bands)
                beside = any(e -> wide(e, s), bands)
                beside && break
            end
            if through && !beside
                push!(get!(Set{String}, out, w), s)
                break
            end
        end
    end
    return out
end

# The bands of one row (`rhs`, rows `u` of shape `shape_u`) onto the
# targets: its direct bands onto each target, and each direct band onto an
# observed column composed with that observed's composed bands. Columns in
# code-point order; within a column the direct bands, then the composites in
# the order of the observed they pass through; merged and normalized.
function _steps_row(st::_Steps, u::String, rhs::ASTExpr, inl, shape_u::Vector{Int}; canonical_offsets = st.canonical_offsets)
    return lock(st.lock) do
        out = _steps_row_locked(st, u, rhs, inl, shape_u, canonical_offsets)
        any(e -> haskey(st.narrow, e.v), out) || return out
        # a row's bands onto a narrow step pass through it to its targets
        bycol = Dict{String, Vector{Band}}()
        through = Dict{String, Vector{Band}}()
        for e in out
            push!(get!(haskey(st.narrow, e.v) ? through : bycol, e.v, Band[]), e.band)
        end
        for v in sort!(collect(keys(through)))
            bs = through[v]
            inner = _steps_composed!(st, v; canonical_offsets = canonical_offsets && _exact_columns(bs))
            _compose_onto!(bycol, bs, JacEntry[e for e in inner if e.v in st.narrow[v]], st)
        end
        _steps_collect(u, bycol, canonical_offsets, st.co)
    end
end

# Whether every column index of `bs` is a canonical inner band's at integer
# index bindings: otherwise the original spelling is kept, since the read can
# substitute other values.
_exact_columns(bs::Vector{Band}) = all(bs) do b
    box = _index_box(b)
    all(c -> _exact_index_magnitude(c, box) !== nothing, b.cidx)
end

# `bs` composed with the inner entries, added to `bycol` by column, in column
# order.
function _compose_onto!(bycol, bs::Vector{Band}, inner::Vector{JacEntry}, st::_Steps)
    for w in sort!(unique(String[e.v for e in inner]))
        ib = Band[e.band for e in inner if e.v == w]
        for x in _compose(bs, ib, w, st.ctx, st.co)
            push!(get!(bycol, w, Band[]), _steps_sum_free(x, st.co))
        end
    end
    return bycol
end

# The bands of row `u` collected by column: those of one structure combined,
# merged and normalized.
function _steps_collect(u::String, bycol, canonical_offsets::Bool, co::Bool)::Vector{JacEntry}
    out = JacEntry[]
    for w in sort!(collect(keys(bycol)))
        bs = bycol[w]
        # Direct and composed bands must use the same column spelling.
        if canonical_offsets
            for (k, b) in enumerate(bs)
                box = _index_box(b)
                bs[k] = _rebuild(b; cidx = ASTExpr[_canon_index(c, box) for c in b.cidx])
            end
        end
        for b in merge_bands(_steps_combine(bs, co))
            push!(out, JacEntry(u, w, normalize_band(b)))
        end
    end
    return out
end

# `name_partials` (an observed's own row, full mode): each direct band's
# coefficient onto a column observed is written over named direct partials
# (`_steps_partials!`) before it is composed.
function _steps_row_locked(
        st::_Steps, u::String, rhs::ASTExpr, inl, shape_u::Vector{Int}, canonical_offsets::Bool;
        name_partials::Bool = false
    )
    ctx = st.ctx
    # inlined, and the operands of a whole-array term aligned with `u` by
    # index-set name (`_inline_row`), as on every axis
    rhs = _inline_row(rhs, u, inl, ctx; rank_obs = st.obs, scalars = st.scalars)
    bycol = Dict{String, Vector{Band}}()
    for v in sort!(String[x for x in free_variables(rhs) if x in st.targets || x in st.cols])
        bs = Band[normalize_band(b) for b in merge_bands(_ref_bands(rhs, v, ctx, shape_u, st.co))]
        if v in st.targets
            append!(get!(bycol, v, Band[]), bs)
            continue
        end
        _check_cell_read(bs, v, ctx)
        # A canonical inner band is equivalent at integer index bindings.
        # Keep the original spelling if this read can substitute other values.
        exact = canonical_offsets && _exact_columns(bs)
        ends = get(st.narrow, v, nothing)
        inner = _steps_composed!(st, v; canonical_offsets = exact)
        ends === nothing || (inner = JacEntry[e for e in inner if !(e.v in ends)])
        name_partials && !isempty(inner) && (bs = _steps_partials!(st, u, v, bs, shape_u))
        _compose_onto!(bycol, bs, inner, st)
        ends === nothing || append!(get!(bycol, v, Band[]), bs)
    end
    return _steps_collect(u, bycol, canonical_offsets, st.co)
end

# The DIRECT bands of one row (`rhs`, rows `u` of shape `shape_u`) onto the
# pass's columns, targets and column observed alike, nothing composed
# (§4.6's direct bands): what a product document reads (§9.1), each observed
# a node of it. Columns in code-point order, each column's bands merged and
# normalized.
_steps_direct_row(st::_Steps, u::String, rhs::ASTExpr, inl, shape_u::Vector{Int}) =
    lock(() -> _steps_direct_row_locked(st, u, rhs, inl, shape_u), st.lock)

function _steps_direct_row_locked(st::_Steps, u::String, rhs::ASTExpr, inl, shape_u::Vector{Int})
    ctx = st.ctx
    rhs = _inline_row(rhs, u, inl, ctx; rank_obs = st.obs, scalars = st.scalars)
    out = JacEntry[]
    for v in sort!(String[x for x in free_variables(rhs) if x in st.targets || x in st.cols])
        bs = Band[normalize_band(b) for b in merge_bands(_ref_bands(rhs, v, ctx, shape_u, st.co))]
        v in st.targets || _check_cell_read(bs, v, ctx)
        for b in bs
            push!(out, JacEntry(u, v, b))
        end
    end
    return out
end

# The direct bands of column observed `o`'s own row, computed once.
_steps_direct!(st::_Steps, o::String)::Vector{JacEntry} = lock(st.lock) do
    get!(st.direct, o) do
        rhs, inl, shape = _steps_obs_row(st, o)
        _steps_direct_row_locked(st, o, rhs, inl, shape)
    end
end

# A kept observed `v` is read with one index per dimension of its shape: a
# read of another arity selects no cell of it, refused as inlining refuses
# it (`_gather_cell`).
function _check_cell_read(bs::Vector{Band}, v::String, ctx::Ctx)
    sh = get(ctx.shapes, v, nothing)
    sh === nothing && return nothing
    for b in bs
        length(b.cidx) == length(sh) || throw(
            InlineError(
                "observed `$v` of rank $(length(sh)) is read at a cell with " *
                    "$(length(b.cidx)) indices"
            )
        )
    end
    return nothing
end

# A composite's contracted names that its column indices do not read are
# summed into its coefficient: a scalar `faq` (reduce `+`) over their ranges
# whose filter is the `where` conjuncts that read them (in order); the other
# conjuncts stay the band's `where`. The band keeps only the contracted
# dimensions a column index reads, as a band read off an inlined right-hand
# side does (§3.5), so the structure passes see the same form.
function _steps_sum_free(b::Band, co::Bool)
    isempty(b.contracted) && return b
    read = Set{String}(_join_names(b))      # a joined name is never summed away
    for c in b.cidx
        union!(read, free_variables(c))
    end
    free = Set{String}(n for (n, _, _) in b.contracted if !(n in read))
    isempty(free) && return b
    keep = ASTExpr[]; filt = ASTExpr[]
    if b.guard !== nothing
        for c in _conjuncts(b.guard)
            push!(isdisjoint(free_variables(c), free) ? keep : filt, c)
        end
    end
    con = Tuple{String, Int, Int}[x for x in b.contracted if !(x[1] in free)]
    coef = co ? OpExpr(
            "faq", ASTExpr[];
            output_idx = Any[], reduce = "+", expr_body = b.coef,
            ranges = Dict{String, Any}(n => Any[lo, hi] for (n, lo, hi) in b.contracted if n in free),
            filter = isempty(filt) ? nothing : _conj(filt)
        ) : nothing
    return normalize_band(
        Band(b.rows, b.ridx, b.cidx, coef, con, isempty(keep) ? nothing : _conj(keep), b.join)
    )
end

# Bands of one column with the same structure (rows, row names, column
# indices, contracted dimensions and `where`), reached by different paths
# through the observed graph, combined into the first of them: their
# coefficients summed (an n-ary `+`, in order) and the terms on one condition
# merged (`_merge_conditions`), or, structure-only, kept once. This is what keeps a row's bands linear in the observed rather than
# in the paths.
function _steps_combine(bs::Vector{Band}, co::Bool)
    keys_ = Any[]
    groups = Dict{Any, Vector{Int}}()
    for (i, b) in enumerate(bs)
        k = (
            b.rows, b.ridx, String[skey(c) for c in b.cidx], b.contracted,
            b.guard === nothing ? nothing : skey(b.guard), b.join,
        )
        haskey(groups, k) || push!(keys_, k)
        push!(get!(groups, k, Int[]), i)
    end
    out = Band[]
    for k in keys_
        idx = groups[k]
        b = bs[idx[1]]
        co || (push!(out, b); continue)
        coef = length(idx) == 1 ? b.coef : op("+", ASTExpr[bs[i].coef for i in idx]...)
        push!(out, _rebuild(b; coef = _merge_conditions(coef)))
    end
    return out
end

# `e` with the terms of each sum that are an `ifelse` on one condition
# written as one `ifelse` (§4.6): at the place of the first, each branch the
# sum of the terms' branches in order, itself merged. A sum no two terms of
# which share a condition is kept as it is written.
_merge_conditions(e::ASTExpr) = _merge_conditions(e, StructIndex())
function _merge_conditions(e::ASTExpr, ix::StructIndex)::ASTExpr
    e isa OpExpr || return e
    r = map_children(x -> _merge_conditions(x, ix), e)
    return r.op == "+" && length(r.args) > 1 ? _merge_sum(r, ix) : r
end

function _merge_sum(e::OpExpr, ix::StructIndex)::ASTExpr
    terms = ASTExpr[]
    for a in e.args
        a isa OpExpr && a.op == "+" ? append!(terms, a.args) : push!(terms, a)
    end
    at = Dict{Int, Int}()                   # condition → its place in `groups`
    groups = Vector{ASTExpr}[]
    for x in terms
        k = x isa OpExpr && x.op == "ifelse" ? get!(at, sid(ix, x.args[1]), length(groups) + 1) : length(groups) + 1
        k > length(groups) ? push!(groups, ASTExpr[x]) : push!(groups[k], x)
    end
    length(groups) == length(terms) && return e
    function branch(g, i)
        s = add(ASTExpr[x.args[i] for x in g]...)
        return s isa OpExpr && s.op == "+" ? _merge_sum(s, ix) : s
    end
    return add(ASTExpr[length(g) == 1 ? g[1] : op("ifelse", g[1].args[1], branch(g, 2), branch(g, 3)) for g in groups]...)
end

# The composed bands of observed `o` onto the targets, computed once: the
# bands of `o`'s own row (its definition over its shape, as a companion row
# is written, §4.2) by `_steps_row`.
function _steps_composed!(st::_Steps, o::String; canonical_offsets = st.canonical_offsets)::Vector{JacEntry}
    return lock(() -> _steps_composed_locked!(st, o, canonical_offsets), st.lock)
end

function _steps_composed_locked!(st::_Steps, o::String, canonical_offsets::Bool)::Vector{JacEntry}
    key = (o, canonical_offsets)
    hit = get(st.composed, key, nothing)
    hit === nothing || return hit
    o in st.busy && throw(BandError("cyclic observed definition through `$o`"))
    push!(st.busy, o)
    rhs, inl, shape = _steps_obs_row(st, o)
    out = try
        _steps_row_locked(st, o, rhs, inl, shape, canonical_offsets; name_partials = st.co)
    finally
        delete!(st.busy, o)
    end
    st.co && (out = _steps_name!(st, o, shape, out))
    st.composed[key] = out
    return out
end

# The row of observed `o` (its definition over its shape, as a companion row
# is written, §4.2): `(rhs, inlining map, shape)`.
function _steps_obs_row(st::_Steps, o::String)
    shape = get(st.ctx.shapes, o, Int[])
    def = st.obs[o]
    inl = copy(st.inline)
    rhs = if def isa OpExpr && def.op == "faq" && def.join !== nothing &&
            !isempty(shape) && length(something(def.output_idx, Any[])) == length(shape)
        # Keep the joined definition's binders and any literal singleton
        # axes. A cell read would try to β-reduce the join (§3.5).
        def
    else
        inl[o] = def
        if isempty(shape)
            VarExpr(o)
        else
            names = _row_names_of(def, length(shape))
            OpExpr(
                "faq", ASTExpr[];
                output_idx = Any[names...],
                expr_body = op("index", VarExpr(o), ASTExpr[VarExpr(n) for n in names]...),
                ranges = Dict{String, Any}(n => Any[1, shape[d]] for (d, n) in enumerate(names))
            )
        end
    end
    return rhs, inl, shape
end

# ── named intermediates (full mode) ──────────────────────────────────────────

# The composed bands of observed `o` in their canonical order (the code-point
# order of each band's structure-only entry written as stable JSON, §2.1,
# §5), each coefficient that is not a literal written once as a named
# intermediate `_d<letter>_<o>_<k>` (k its 1-based position) and replaced by
# a read of it at the band's row and contracted names. One intermediate per
# BAND, never one per (column, column index): two bands of one column index
# may overlap with different `where`, and a summed definition read by each
# would count the overlap twice.
function _steps_name!(st::_Steps, o::String, shape::Vector{Int}, bands::Vector{JacEntry})
    keyof(en) = stable_json(serialize_band(JacEntry(en.u, en.v, _rebuild(en.band; coef = nothing))))
    sorted = sort(bands; by = keyof)
    out = JacEntry[]
    for (k, en) in enumerate(sorted)
        b = en.band
        if b.coef isa IntExpr || b.coef isa NumExpr
            push!(out, en)
            continue
        end
        name = _inter_name!(st, o, k)
        dims = _inter_dims(b, shape)
        st.inters[name] = (o, _inter_definition(b, dims), 1)
        push!(out, JacEntry(en.u, en.v, _rebuild(b; coef = _inter_read(name, dims))))
    end
    return out
end

# `_d<letter>_<o>_<k>`; for a scoped `P.v`, `P._d<letter>_<v>_<k>` (in `o`'s
# component); `_` appended until clear of every variable and index-set name
# of the source.
function _inter_name!(st::_Steps, o::String, k::Int)
    i = findlast('.', o)
    base = i === nothing ? "_d$(st.letter)_$(o)_$k" :
        "$(o[1:prevind(o, i)])._d$(st.letter)_$(o[nextind(o, i):end])_$k"
    return _fresh!(st.taken, base, "_")
end

# The dimensions of a band's intermediate: the band's row names (in row
# order) and then contracted names that its coefficient or `where` reads,
# each with its box and its whole extent (a row dimension's extent is the
# observed's, a contracted one's its upper bound). Only those: an
# intermediate depends on what its coefficient depends on, so a read of it
# carries no dependence the coefficient lacks (a rank-one term still splits,
# §6) and it holds no more values than it varies over.
function _inter_dims(b::Band, shape::Vector{Int})
    fv = free_variables(b.coef)
    b.guard === nothing || union!(fv, free_variables(b.guard))
    dims = Tuple{String, Tuple{Int, Int}, Int}[]
    for (d, r) in enumerate(b.ridx)
        r isa String && r in fv && push!(dims, (r, b.rows[d], shape[d]))
    end
    for (n, lo, hi) in b.contracted
        n in fv && push!(dims, (n, (lo, hi), hi))
    end
    return dims
end

# The read of intermediate `name` at its dimensions' names; the bare name
# when it has none.
_inter_read(name::String, dims) =
    isempty(dims) ? VarExpr(name) : op("index", VarExpr(name), ASTExpr[VarExpr(n) for (n, _, _) in dims]...)

# The definition of a band's intermediate over its dimensions (`dims`): the
# coefficient, gated by the band's `where`. A band whose box is the whole
# extent on every dimension is one `faq`; one whose box is narrower is the
# `makearray` of zero over the whole extent and the box over it, read at each
# cell of the extent (`_region_array`), so a reader never needs a gate.
function _inter_definition(b::Band, dims; sets = nothing)
    body = b.guard === nothing ? b.coef : op("ifelse", b.guard, b.coef, lit(0))
    isempty(dims) && return body
    names = String[n for (n, _, _) in dims]
    box = Tuple{Int, Int}[bx for (_, bx, _) in dims]
    full = Int[n for (_, _, n) in dims]
    rng(i, lo, hi) = sets === nothing || sets[i] === nothing ? Any[lo, hi] :
        EarthSciAST.IndexSetRef(sets[i])
    faq(bx) = OpExpr(
        "faq", ASTExpr[];
        output_idx = Any[names...], expr_body = body,
        ranges = Dict{String, Any}(n => rng(i, lo, hi) for (i, (n, (lo, hi))) in enumerate(zip(names, bx)))
    )
    all(((bx, n),) -> bx[1] == 1 && bx[2] == n, zip(box, full)) && return faq(box)
    return _region_array(
        Vector{Vector{Any}}[
            Vector{Any}[Any[1, n] for n in full], Vector{Any}[Any[lo, hi] for (lo, hi) in box],
        ],
        ASTExpr[lit(0), faq(box)], full
    )
end

# ── direct partials named once (full mode) ───────────────────────────────────

# The direct bands `bs` of observed `o`'s row (shape `shape`) onto column
# observed `v`, each coefficient written over named direct partials: its
# maximal sub-terms that hold no guard are replaced by reads of an
# intermediate `_dd<letter>_<o>_<k>` over the band's names that the partial
# reads (§4.6), a sub-term under guards named together with them. The
# coefficient keeps its guards, so each composite keeps the
# guarded form of §4.6's composition, and the partial is computed once, over
# its own names, however many composites read it and whatever dimensions
# the inner bands add. A band carrying a join or a `where` keeps its coefficient.
function _steps_partials!(st::_Steps, o::String, v::String, bs::Vector{Band}, shape::Vector{Int})
    out = Band[]
    for (j, b) in enumerate(bs)
        if b.coef === nothing || b.join !== nothing || b.guard !== nothing
            push!(out, b)
            continue
        end
        pos = Ref(0)
        names = Dict{String, Tuple{Int, Int}}(r => b.rows[d] for (d, r) in enumerate(b.ridx) if r isa String)
        for (n, lo, hi) in b.contracted
            names[n] = (lo, hi)
        end
        function namer(x, held)
            _plain_term(x) && return x
            return _partial_read!(st, o, (o, v, j, (pos[] += 1)), x, _under(held, x, names), b, shape)
        end
        push!(out, _rebuild(b; coef = _name_partials(b.coef, namer, ())))
    end
    return out
end

# `e` with its maximal sub-terms that hold no guard replaced by `namer(x,
# held)`, `held` the conditions `x` stands under, innermost first, each with
# the branch it is in. A product with a guard factor is written with its
# other factors in the guard's branches first, as `guarded_mul` composes it.
function _name_partials(e::ASTExpr, namer, held)
    _holds_guard(e) || return namer(e, held)
    if e.op == "ifelse"
        c = e.args[1]
        return op(
            "ifelse", c, _name_partials(e.args[2], namer, ((c, true), held...)),
            _name_partials(e.args[3], namer, ((c, false), held...))
        )
    elseif e.op == "*" && any(_is_guard, e.args)
        k = findfirst(_is_guard, e.args)
        g = e.args[k]
        branch(x) = mul(e.args[1:(k - 1)]..., x, e.args[(k + 1):end]...)
        return _name_partials(op("ifelse", g.args[1], branch(g.args[2]), branch(g.args[3])), namer, held)
    elseif e.op == "/"
        num = _name_partials(e.args[1], namer, held)
        return op("/", num, namer(e.args[2], held))
    end
    return op(e.op, ASTExpr[_name_partials(a, namer, held) for a in e.args]...)
end

# Leave independent row equalities to the reader only if their selected
# branches have a common witness in the band's interval.
function _under(held, x::ASTExpr, names)
    isempty(held) && return x
    reads = Set{String}(free_variables(x))
    groups = Dict{String, Vector{Tuple{Int, Int, Bool}}}()
    kept = trues(length(held))
    for (i, (c, taken)) in enumerate(held)
        if c isa OpExpr && c.op in ("==", "!=")
            n, k = c.args
            if n isa VarExpr && haskey(names, n.name) && k isa IntExpr
                push!(get!(groups, n.name, Tuple{Int, Int, Bool}[]), (i, k.value, taken == (c.op == "==")))
                continue
            end
        end
        union!(reads, free_variables(c))
    end
    for (n, group) in groups
        n in reads && continue
        lo, hi = names[n]
        excluded = Set{Int}()
        for (_, k, equal) in group
            if equal
                lo, hi = max(lo, k), min(hi, k)
            else
                push!(excluded, k)
            end
        end
        if lo <= hi && count(k -> lo <= k <= hi, excluded) <= hi - lo
            for (i, _, _) in group
                kept[i] = false
            end
        end
    end
    for ((c, taken), k) in zip(held, kept)
        k || continue
        x = taken ? op("ifelse", c, x, lit(0)) : op("ifelse", c, lit(0), x)
    end
    return x
end

# Whether `x` is a literal, a name or a read of a variable at names and
# literals: a sub-term that is read as it is, never named.
_plain_term(x) = x isa IntExpr || x isa NumExpr || x isa VarExpr ||
    (
    x isa OpExpr && x.op == "index" && !isempty(x.args) && x.args[1] isa VarExpr &&
        all(a -> a isa VarExpr || a isa IntExpr, x.args[2:end])
)

# The read of the direct partial of sub-term `x` of band `b` of observed `o`,
# defined as `gated` (`x` under its conditions) and named once at `key`
# (observed, column, band, position).
function _partial_read!(st::_Steps, o::String, key, x::ASTExpr, gated::ASTExpr, b::Band, shape::Vector{Int})
    hit = get(st.partials, key, nothing)
    hit === nothing || return hit
    pb = Band(b.rows, b.ridx, b.cidx, gated, b.contracted, nothing, nothing)
    dims = _inter_dims(pb, shape)
    # A partial that varies over a contracted name would materialize the
    # padded row or contraction box before composition can sum it out.
    if any(((_, box, extent),) -> box != (1, extent), dims) &&
            any(((n, _, _),) -> any(d -> d[1] == n, dims), b.contracted)
        return x
    end
    name = _partial_name!(st, o)
    sets = _partial_sets(st.ctx, o, key[2], pb, dims)
    st.inters[name] = (o, _inter_definition(pb, dims; sets), 1)
    read = _inter_read(name, dims)
    st.partials[key] = read
    return read
end

# The next name `_dd<letter>_<o>_<k>` of observed `o`'s named direct partials.
function _partial_name!(st::_Steps, o::String)
    k = get(st.npartials, o, 0) + 1
    st.npartials[o] = k
    i = findlast('.', o)
    base = i === nothing ? "_dd$(st.letter)_$(o)_$k" :
        "$(o[1:prevind(o, i)])._dd$(st.letter)_$(o[nextind(o, i):end])_$k"
    return _fresh!(st.taken, base, "_")
end

# The index set each dimension of a direct partial of observed `o` onto
# column `v` runs over, when the partial runs over the whole of every
# dimension: a row dimension runs over the set `o`'s axis names there
# (`ctx.axes`), a contracted one over the set `v`'s axis names where the
# band's column index is that name, each when the set's size is the
# dimension's extent; any other over its interval (`nothing`). A partial's
# definition may read its names only through operator references, so its
# ranges name the sets a reader would otherwise find from a subscripted
# read (esm-spec §4.3.4). `nothing` when a box is narrower than its
# dimension.
function _partial_sets(ctx::Ctx, o::String, v::String, b::Band, dims)
    all(((_, bx, n),) -> bx == (1, n), dims) || return nothing
    ao = get(ctx.axes, o, String[])
    av = get(ctx.axes, v, String[])
    out = Union{Nothing, String}[]
    for (n, _, ext) in dims
        d = findfirst(==(n), b.ridx)
        set = if d !== nothing
            d <= length(ao) ? ao[d] : nothing
        else
            c = findfirst(x -> x isa VarExpr && x.name == n, b.cidx)
            c !== nothing && c <= length(av) ? av[c] : nothing
        end
        push!(out, set !== nothing && get(ctx.index_sets, set, -1) == ext ? set : nothing)
    end
    return all(isnothing, out) ? nothing : out
end

# ── one pass per (view, axis, forcing set), shared ───────────────────────────

# The axis letter of an intermediate's name.
# (`t`: the time pass of a product document, §9.1, which names none)
const _STEP_LETTER = Dict(:states => "u", :parameters => "p", :forcing => "f", :time => "t")

# The named-steps layouts already built, keyed by the view, the axis, the
# forcing set and the mode, so that the derived documents of a block read the
# very intermediates its pass named. The most recently used few views at a
# time (each layout holds its view's observed and extents, not the view), so
# what the cache keeps alive is bounded. `_STEP_LOCK` guards the list: tasks
# differentiating at once share it; each layout guards itself (`_Steps`).
const _STEP_CACHE = Pair{Any, _Steps}[]
const _STEP_LOCK = ReentrantLock()
const _STEP_CACHE_SIZE = 8

# `columns` names the active recurrences of a single axis's pass (jacobian.jl
# `_extended_pass`, either mode): columns of the pass like the targets.
function _steps_pass(
        sv::SysView, ctx::Ctx, src_obs, recs, wrt::Symbol, forcing, targets, scalars, co::Bool;
        columns::Vector{String} = String[], canonical_offsets::Bool = false, direct_only::Bool = false
    )
    # the forcing set as `forcing_names` reads it: one name (a string or a
    # symbol) or a collection of names
    fl = forcing === nothing ? nothing :
        forcing isa Union{AbstractString, Symbol} ? [String(forcing)] :
        sort!(String[String(x) for x in forcing])
    key = (wrt, fl, co, columns, canonical_offsets, direct_only)
    return lock(_STEP_LOCK) do
        i = findfirst(kv -> kv[1][1] === sv && kv[1][2] == key, _STEP_CACHE)
        if i !== nothing
            # most recently used last
            hit = _STEP_CACHE[i]
            deleteat!(_STEP_CACHE, i)
            push!(_STEP_CACHE, hit)
            return hit[2]
        end
        rn = Set{String}(r.name for r in recs)
        nr = Dict{String, ASTExpr}(k => v for (k, v) in src_obs if !(k in rn))
        narrow = !direct_only && isempty(columns) ? _narrow_steps(sv, ctx, nr, targets, scalars) : Dict{String, Set{String}}()
        st = _steps_setup(
            sv, ctx, nr, isempty(columns) ? targets : vcat(targets, columns), scalars, co;
            letter = _STEP_LETTER[wrt], canonical_offsets = canonical_offsets, narrow = narrow
        )
        push!(_STEP_CACHE, (sv, key) => st)
        length(_STEP_CACHE) > _STEP_CACHE_SIZE && popfirst!(_STEP_CACHE)
        st
    end
end

# ── the intermediates a band list reads ──────────────────────────────────────

const _INTER_RE = r"^_dd?([upf])_(.*)_([0-9]+)_*$"

# The axis and observed of intermediate name `n`, or `nothing`.
# The observed a companion name `_dt_<o>` (`P._dt_<v>` for `P.v`) is of, or
# `nothing` for another name.
function _dt_observed(n::AbstractString)
    i = findlast('.', n)
    scope, base = i === nothing ? ("", n) : (n[1:i], n[nextind(n, i):end])
    startswith(base, "_dt_") || return nothing
    return scope * base[5:end]
end

function _inter_parse(n::AbstractString)
    i = findlast('.', n)
    scope, base = i === nothing ? ("", n) : (n[1:i], n[nextind(n, i):end])
    m = match(_INTER_RE, base)
    m === nothing && return nothing
    wrt = Dict("u" => :states, "p" => :parameters, "f" => :forcing)[m.captures[1]]
    return wrt, scope * m.captures[2]
end

"""
    _intermediates(sv, entries; forcing = nothing, info = nothing) -> Vector{Tuple{String, String, ASTExpr, Int}}

Every named intermediate the coefficients and `where` of `entries` read,
directly or through another intermediate's definition, as `(name, observed,
definition, 0 for a time companion (declared with the observed's shape) or 1
for a named step (declared without one))`, in the code-point order of the
observed, then of the name: the time companions (§4.2) and the named steps
of the other axes (§4.6). What a block's `intermediates` field and every
derived document of the list carry.
"""
function _intermediates(sv::SysView, entries; forcing = nothing, info = nothing)
    # A name of the intermediates' form that is a variable of the view (a
    # derived document's intermediate, now an ordinary observed of a document
    # differentiated again) is that variable: this pass named its own
    # intermediates clear of it (`_inter_name!`).
    isinter(n) = !haskey(sv.variables, n) && _inter_parse(n) !== nothing
    work = String[]
    for en in entries, x in (en.band.coef, en.band.guard)
        x === nothing && continue
        for n in free_variables(x)
            isinter(n) && push!(work, n)
            # a time pair's companion of a named intermediate (§4.4)
            o = _dt_observed(n)
            o === nothing || !isinter(o) || push!(work, o)
        end
    end
    if isempty(work)
        return Tuple{String, String, ASTExpr, Int}[
            (n, o, d, 0) for (n, o, d) in _time_companions(sv, entries; info = info)
        ]
    end
    ctx = _ctx(sv)
    obs = _observed_defs(sv)
    recs = recurrences(sv, obs, ctx)
    scalars = _declared_scalars(sv, obs)
    defs = Dict{String, Tuple{String, ASTExpr, Int}}()
    # A pair's second-axis step of a first-axis intermediate (§4.4) is named
    # after that intermediate (`_dp__du_o_1_1`): the intermediates whose
    # observed is a source observed are resolved first, then those over them,
    # each level's passes taking the levels below as observed.
    level(n) = (o = _inter_parse(n)[2]; isinter(o) ? 1 + level(o) : 0)
    passes = Dict{Tuple{Symbol, Int}, _Steps}()
    active(wrt) = isempty(recs) ? String[] :
        String[r.name for r in _active(recs, obs, Set{String}(_targets(sv, wrt, forcing, obs)))]
    # a nested name's own observed is an intermediate of the level below
    function chain!(acc, n)
        push!(acc, n)
        o = _inter_parse(n)[2]
        isinter(o) && chain!(acc, o)
        return acc
    end
    pending = String[]
    foreach(n -> chain!(pending, n), work)
    while !isempty(pending)
        lv = minimum(level, pending)
        # passes over this level's names are rebuilt with the levels below
        filter!(kv -> kv[1][2] <= lv, passes)
        here = String[n for n in pending if level(n) == lv]
        filter!(n -> level(n) != lv, pending)
        while !isempty(here)
            n = pop!(here)
            haskey(defs, n) && continue
            wrt, o = _inter_parse(n)
            st = get!(passes, (wrt, lv)) do
                obs2 = Dict{String, ASTExpr}(k => v for (k, v) in obs if !(k in Set(r.name for r in recs)))
                lv == 0 || merge!(obs2, Dict{String, ASTExpr}(m => d for (m, (_, d, _)) in defs))
                # a single axis's pass has its active recurrences as columns
                # (jacobian.jl `_extended_pass`): the same pass, so the same names
                lv == 0 ? _steps_pass(
                        sv, ctx, obs, recs, wrt, forcing, _targets(sv, wrt, forcing, obs), scalars, true;
                        columns = active(wrt)
                    ) :
                    # the same narrow steps as the passes that named the levels below
                    _steps_setup(
                        sv, ctx, obs2, _targets(sv, wrt, forcing, obs), scalars, true; letter = _STEP_LETTER[wrt],
                        narrow = _steps_pass(sv, ctx, obs, recs, wrt, forcing, _targets(sv, wrt, forcing, obs), scalars, true; columns = active(wrt)).narrow
                    )
            end
            hit = lock(st.lock) do
                haskey(st.inters, n) || _steps_composed!(st, o)
                get(st.inters, n, nothing)
            end
            hit === nothing && throw(BandError("no named intermediate `$n` (observed `$o`, $(wrt))"))
            defs[n] = hit
            for m in free_variables(hit[2])
                (!isinter(m) || haskey(defs, m)) && continue
                level(m) == lv ? push!(here, m) : chain!(pending, m)
            end
        end
    end
    extra = Dict{String, ASTExpr}(n => d for (n, (_, d, _)) in defs)
    out = Tuple{String, String, ASTExpr, Int}[
        (n, o, d, 0) for (n, o, d) in _time_companions(sv, entries; info = info, extra = extra)
    ]
    axis = sort!([(o, n, d, c) for (n, (o, d, c)) in defs])
    append!(out, Tuple{String, String, ASTExpr, Int}[(n, o, d, c) for (o, n, d, c) in axis])
    return sort!(out; by = x -> (x[2], x[1]))
end

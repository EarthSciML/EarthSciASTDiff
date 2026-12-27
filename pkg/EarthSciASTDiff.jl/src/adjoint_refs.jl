# Operator-use nodes and adjoint definitions (esm-jacobian-spec.md §3.6,
# §9.1, §9.3): the reverse sweep through an array operator reference
# without expanding it.
#
# The pass of a product document composes an array reference's bands into
# every reader (§3.6): each reader band times each of the definition's
# bands, written once per reader. A stencil applied to many fields then
# writes its transposed stencil once per field, sub-region and band. In the
# `Jᵀλ` document (§9.3) an array reference whose arguments read the pass's
# columns only as bare names is instead a node of the pass, a **use node**:
# its cotangent is formed once from its readers' bands (as an observed
# node's is), and carried onto each argument's column by ONE reference to
# the definition's **adjoint definition** `<D>.vjp_<p>@<shape>`, the §9.3
# terms of D's own bands with respect to `p` written once in D's index
# space, generic in D's parameter names, with the cotangent a parameter.

# ── adjoint definitions (§3.6) ──────────────────────────────────────────────

"""
    _adjoint_def!(L, D, sk, p; strong = false) -> Union{String, Nothing}

The adjoint definition of array definition `D`'s bands with respect to its
parameter `p` at binding shape `sk` (§3.6): `<D>.vjp_<p>@<shape>`, over the
parameters of D its body reads and a cotangent parameter (`cot`, `_`
appended until clear of D's names and the bands' names), last. Each band
`k` (`_def_bands!`, in order) contributes `a_k · index(cot, ρ_k)` (strong in
the cotangent read with `strong`, `<D>.vjp_<p>.strong@<shape>`, §9.1
guards) to the cells of `p` its column indices read:

  * `p` an array parameter (its extents `n` in `sk`): every column index
    must be a distinct row name shifted by an integer literal or an integer
    literal, so cell `J` reads row point `r_d = J_d - c_d` (the gather form
    of §9.3) over the band's box shifted and clipped to `n`. The body is a
    `makearray` of `0.0` over `n` with one region per cell of the grid the
    boxes' bounds cut `n` into that some box holds (in lexicographic order
    of their lower corners), each a `faq` over the region with output
    indices `J = (_j1, …)` whose `expr` is the left fold of the
    contributions of the bands holding it, a contribution with names the
    gather does not bind (other row names, contracted names) reduced by a
    scalar `faq` over them;
  * `p` a value parameter (a scalar): the left fold of each band's
    contribution reduced over its names (a scalar `faq` over its box), or
    the contribution itself when it has none.

`nothing` when no band has a cell in extent, or when a band has a `where`,
a join, a column index of another form, or a reduced name its contribution
does not read: the use is then composed (adjoint_refs.jl). Registered once.
"""
function _adjoint_def!(L::RefLayer, D::_DefInfo, sk, p::String; strong::Bool = false)
    key = (D.name, sk, p, strong)
    haskey(L.adjoint, key) && return L.adjoint[key]
    # Memoize ineligibility only when generation returns normally.
    return L.adjoint[key] = _build_adjoint_def!(L, D, sk, p, strong)
end

function _build_adjoint_def!(L::RefLayer, D::_DefInfo, sk, p::String, strong::Bool)
    D.rank > 0 || throw(BandError("`$(D.name)` is a scalar definition; it has no adjoint definition"))
    bs = filter(b -> !iszero_lit(b.coef), _def_bands!(L, D, sk, p, true))
    shape_p = p in D.array ? collect(Int, Dict(sk)[p]) : Int[]
    taken = Set{String}(D.params)
    for b in bs
        (b.guard === nothing && b.join === nothing && length(b.cidx) == length(shape_p)) || return nothing
        union!(taken, _row_names(b))
        union!(taken, first.(b.contracted))
        _all_names!(taken, b.coef)
        for c in b.cidx
            union!(taken, free_variables(c))
        end
    end
    cot = _fresh!(taken, "cot", "_")
    J = String[_fresh!(taken, "_j$d", "_") for d in eachindex(shape_p)]
    pieces = Tuple{Vector{Tuple{Int, Int}}, Any}[]
    for b in bs
        lam = _sread(cot, _rho(b))
        # the coefficient's guards folded in (§9.1, structural support)
        body = _guard_fold(b.coef, b.coef) do x
            prod = _sop("*", _ser_expr(x), deepcopy(lam))
            strong ? _strong_zero(deepcopy(lam), prod) : prod
        end
        coefnames = _names_of((b.coef,))
        rown = _row_names(b)
        box = _index_box(b)
        any(((lo, hi),) -> lo > hi, values(box)) && continue
        sub = Dict{String, Any}()
        obox = Tuple{Int, Int}[]
        dead = false
        for (d, e) in enumerate(b.cidx)
            x = e isa IntExpr ? ("", Int(e.value)) : _shift_of(e, rown)
            (x === nothing || (x[1] != "" && haskey(sub, x[1]))) && return nothing
            r, c = x
            lo, hi = r == "" ? (c, c) : (box[r][1] + c, box[r][2] + c)
            lo, hi = max(lo, 1), min(hi, shape_p[d])
            lo > hi && (dead = true)
            push!(obox, (lo, hi))
            r == "" || (sub[r] = c == 0 ? J[d] : _sop("-", J[d], c))
        end
        dead && continue
        red = OrderedDict{String, Any}()
        for (k, r) in enumerate(b.ridx)
            r isa String && !haskey(sub, r) && (red[r] = Any[b.rows[k]...])
        end
        for (n, lo, hi) in b.contracted
            n in coefnames || return nothing
            red[n] = Any[lo, hi]
        end
        body2 = isempty(sub) ? body : _ssubst(body, sub)
        body2 === nothing && return nothing
        isempty(red) || (
            body2 = OrderedDict{String, Any}(
                "op" => "faq", "args" => Any[], "output_idx" => Any[], "ranges" => red, "expr" => body2
            )
        )
        push!(pieces, (obox, body2))
    end
    isempty(pieces) && return nothing
    body = if isempty(shape_p)
        _sfold("+", Any[x for (_, x) in pieces])
    else
        cuts = Vector{Vector{Tuple{Int, Int}}}()
        for (d, n) in enumerate(shape_p)
            c = Set{Int}([1])
            for (bx, _) in pieces
                push!(c, bx[d][1])
                bx[d][2] < n && push!(c, bx[d][2] + 1)
            end
            cs = sort!(collect(c))
            push!(cuts, [(cs[i], i < length(cs) ? cs[i + 1] - 1 : n) for i in eachindex(cs)])
        end
        # Visit only the cells each box holds, adding contributions in band order.
        occupied = Dict{Tuple, Vector{Any}}()
        starts = [first.(axis) for axis in cuts]
        for (bx, x) in pieces
            inside = map(cuts, starts, bx) do axis, cs, (lo, hi)
                return view(axis, searchsortedfirst(cs, lo):searchsortedlast(cs, hi))
            end
            for cell in Iterators.product(inside...)
                push!(get!(() -> Any[], occupied, cell), x)
            end
        end
        regions = Any[Any[Any[1, n] for n in shape_p]]
        vals = Any[0.0]
        for cell in sort!(collect(keys(occupied)))
            push!(regions, Any[Any[lo, hi] for (lo, hi) in cell])
            push!(
                vals, OrderedDict{String, Any}(
                    "op" => "faq", "args" => Any[], "output_idx" => Any[J...],
                    "ranges" => OrderedDict{String, Any}(J[d] => Any[cell[d]...] for d in eachindex(J)),
                    "expr" => _sfold("+", deepcopy(occupied[cell]))
                )
            )
        end
        OrderedDict{String, Any}("op" => "makearray", "args" => Any[], "regions" => regions, "values" => vals)
    end
    body = expression_from_json(body)
    name = D.name * ".vjp_" * _adjoint_param_tag(p) * (strong ? ".strong" : "") * "@" * _shape_tag(D, sk)
    params = vcat(_used_params(body, D.params), [cot])
    _register_derived!(L, name, params, body, "the transpose of ∂$(D.name)/∂$(p)")
    return name
end

# ── use nodes (§9.1) ────────────────────────────────────────────────────────

# A use node: the array reference `ref` (definition `D`, binding shape `sk`,
# extents `ext`), and per parameter whose argument is a column of the pass,
# in D's parameter order, `(parameter, column, adjoint definition)`.
struct _UseNode
    name::String
    ref::OpExpr
    key::String
    D::_DefInfo
    sk::Any
    ext::Vector{Int}
    args::Vector{Tuple{String, String, String}}
end

# The use nodes of one pass: by (provisional) name in the order they are
# met, the name of each reference met (`""`: not a use node), the
# references kept composed (`exclude`), and each column observed's direct
# bands with use nodes.
mutable struct _Uses
    wrt::Symbol
    exclude::Set{String}
    byname::OrderedDict{String, _UseNode}
    bykey::Dict{String, String}
    direct::Dict{String, Vector{JacEntry}}
end

_Uses(wrt::Symbol, exclude::Set{String}) = _Uses(
    wrt, exclude, OrderedDict{String, _UseNode}(), Dict{String, String}(), Dict{String, Vector{JacEntry}}()
)

# The use nodes the pass's bands reach, named (§9.1): `D_use<n>`, `n`
# counting D's use nodes in the code-point order of their references'
# canonical JSON, `_` appended until clear of `taken` (the system's
# variable and index-set names) and of the names made before it (all of
# one definition's, definitions in code-point order); the bands with their
# columns renamed. `nodes`: the pass's column observed.
function _use_names(U::_Uses, taken::Set{String}, bandsets, nodes)
    reached = Set{String}(n for n in nodes if haskey(U.byname, n))
    for es in bandsets, en in es
        haskey(U.byname, en.v) && push!(reached, en.v)
    end
    byD = Dict{String, Vector{_UseNode}}()
    taken = copy(taken)
    ren = Dict{String, String}()
    uses = OrderedDict{String, Any}()
    for n in sort!(collect(reached))
        x = U.byname[n]
        # a stencil node's observed is its own use node
        n in nodes ? (uses[n] = x) : push!(get!(byD, _written_name(x.D), _UseNode[]), x)
    end
    for D in sort!(collect(keys(byD)))
        for (k, x) in enumerate(sort!(byD[D]; by = x -> x.key))
            nm = _fresh!(taken, D * "_use" * string(k), "_")
            ren[x.name] = nm
            uses[nm] = _UseNode(nm, x.ref, x.key, x.D, x.sk, x.ext, x.args)
        end
    end
    rn(es) = JacEntry[haskey(ren, en.v) ? JacEntry(en.u, ren[en.v], en.band) : en for en in es]
    return uses, rn
end

# The array references of `rhs` that may be use nodes, each once, in the
# code-point order of their canonical JSON (`skey`): those read outside
# every reference's bindings whose bindings read no index bound around
# them. A reference that also occurs inside a binding, or under an index it
# reads, is not one (its every path composes, §3.6).
function _use_candidates(L::RefLayer, rhs::ASTExpr)
    order = OpExpr[]
    seen = Set{String}()
    bad = Set{String}()
    function record(r::OpExpr, bound::Set{String}, inref::Bool)
        k = skey(r)
        if inref || !isdisjoint(free_variables(r), bound)
            push!(bad, k)
        elseif !(k in seen)
            push!(seen, k)
            push!(order, r)
        end
        return
    end
    function walk(e, bound::Set{String}, inref::Bool)
        e isa OpExpr || return
        if e.op == "index" && _is_ref(e.args[1]) && _def!(L, e.args[1].name).rank > 0
            r = e.args[1]
            record(r, bound, inref)
            for (_, b) in sort!(collect(r.bindings); by = first)
                walk(b, bound, true)
            end
            for x in e.args[2:end]
                walk(x, bound, inref)
            end
            return
        end
        if _is_ref(e)
            _def!(L, e.name).rank > 0 && record(e, bound, inref)
            for (_, b) in sort!(collect(something(e.bindings, Dict{String, ASTExpr}())); by = first)
                walk(b, bound, true)
            end
            return
        end
        if e.op == "faq"
            bound = union(bound, Set{String}(_binders(e)))
        end
        map_children(c -> (walk(c, bound, inref); c), e)
        return
    end
    walk(rhs, Set{String}(), false)
    keep = [(skey(r), r) for r in order if !(skey(r) in bad)]
    return OpExpr[r for (_, r) in sort!(keep; by = first)]
end

# The use node of reference `r`, made on first meeting, or `nothing` when
# `r` is kept composed: its cells start at 1, every argument that reads a
# column of the pass is that column's bare name at the extents the
# definition's parameter takes (a scalar for a value parameter), not a
# forcing buffer, and the definition has an adjoint definition there. The
# use stays composed when binding a bare coefficient parameter gives a
# literal zero or a guard. At least one argument reads a column.
function _use_node!(U::_Uses, st::_Steps, L::RefLayer, r::OpExpr, name = nothing)
    k = skey(r)
    hit = get(U.bykey, k, nothing)
    hit === nothing || return hit == "" ? nothing : U.byname[hit]
    x = _make_use(U, st, L, r, k, name)
    U.bykey[k] = x === nothing ? "" : x.name
    x === nothing || (U.byname[x.name] = x)
    return x
end

function _make_use(U::_Uses, st::_Steps, L::RefLayer, r::OpExpr, k::String, name = nothing)
    k in U.exclude && return nothing
    ctx = st.ctx
    D = _def!(L, r.name)
    B = r.bindings
    active = Tuple{String, String}[]
    for p in D.params
        b = B[p]
        any(x -> x in st.targets || x in st.cols, free_variables(b)) || continue
        (p in D.structural && !(p in D.value) && !(p in D.array)) && return nothing
        b isa VarExpr || return nothing
        U.wrt == :forcing && b.name in st.targets && return nothing
        push!(active, (p, b.name))
    end
    isempty(active) && return nothing
    sk = _shapekey(L, D, B, ctx)
    ext, org = _ref_extents(L, D, B, ctx)
    all(==(1), org) || return nothing
    args = Tuple{String, String, String}[]
    bound_inactive = Dict{String, Bool}()
    for (p, c) in active
        want = p in D.array ? collect(Int, Dict(sk)[p]) : Int[]
        get(ctx.shapes, c, Int[]) == want || return nothing
        # The generic adjoint's support cannot see a zero or a guard
        # introduced by an argument. Compose so the sweep can use that support.
        needs_composition = any(_def_bands!(L, D, sk, p, true)) do b
            b.coef isa VarExpr || return false
            n = b.coef.name
            haskey(B, n) && !(n in b.ridx) && !any(c -> c[1] == n, b.contracted) || return false
            return get!(bound_inactive, n) do
                coef = _simp(B[n])
                iszero_lit(coef) || _holds_guard(coef)
            end
        end
        needs_composition && return nothing
        T = _adjoint_def!(L, D, sk, p)
        T === nothing && return nothing
        push!(args, (p, c, T))
    end
    # a provisional name (`§` occurs in no ESM name); `_use_names` names
    # the use nodes the pass reaches
    name = something(name, "§use" * string(length(U.byname) + 1))
    return _UseNode(name, r, k, D, sk, ext, args)
end

# The direct bands of one row (§9.1) with use nodes: each use node of the
# row a column (its bands those of the row with respect to the use, read as
# an intermediate array), never composed into the columns its arguments
# read. Columns in code-point order, then the row's use nodes in the order
# they are met.
function _uses_direct_row(st::_Steps, U::_Uses, u::String, rhs::ASTExpr, inl, shape_u::Vector{Int})
    return lock(st.lock) do
        ctx = st.ctx
        rhs = _inline_row(rhs, u, inl, ctx; rank_obs = st.obs, scalars = st.scalars)
        L = ctx.refs
        found = _UseNode[]
        if L !== nothing
            _with_layer(L) do
                for r in _use_candidates(L, rhs)
                    x = _use_node!(U, st, L, r)
                    x === nothing || push!(found, x)
                end
            end
        end
        skip = Set{String}(x.key for x in found)
        out = JacEntry[]
        for v in sort!(String[x for x in free_variables(rhs) if x in st.targets || x in st.cols])
            bs = Band[normalize_band(b) for b in merge_bands(_ref_bands(rhs, v, ctx, shape_u, st.co; skip = skip))]
            v in st.targets || _check_cell_read(bs, v, ctx)
            for b in bs
                push!(out, JacEntry(u, v, b))
            end
        end
        isempty(found) && return out
        _with_layer(L) do
            rhs2, ps = _abstract_refs(L, rhs, ctx)
            shapes = copy(ctx.shapes); origins = copy(ctx.origins)
            for (n, P) in ps
                isempty(P.ext) && continue
                shapes[n] = P.ext; origins[n] = P.org
            end
            ctx2 = Ctx(ctx.index_sets, shapes, ctx.params, L, origins, ctx.axes)
            byk = Dict{String, String}(skey(P.ref) => n for (n, P) in ps if isempty(P.scope))
            for x in found
                raw = bands(rhs2, byk[x.key], ctx2; shape_u = shape_u, coefficients = st.co)
                for b in merge_bands(Band[_restore(b, ps) for b in raw])
                    push!(out, JacEntry(u, x.name, normalize_band(b)))
                end
            end
        end
        return out
    end
end

# A column observed's direct bands with use nodes, computed once per pass.
function _uses_direct!(st::_Steps, U::_Uses, o::String)
    hit = get(U.direct, o, nothing)
    hit === nothing || return hit
    rhs, inl, shape = lock(() -> _steps_obs_row(st, o), st.lock)
    # The observed holding a stencil node, or the array read through them
    # (§9.3), is the use node of its definition: the adjoint terms read its own
    # cotangent. Of two observed holding the same reference the first met is; the
    # other reads it.
    if _is_ref(st.obs[o]) && occursin(_SWEEP_NAME, st.obs[o].name)
        x = lock(st.lock) do
            r = _whole_ref(_inline_row(rhs, o, inl, st.ctx; rank_obs = st.obs, scalars = st.scalars))
            _with_layer(() -> _use_node!(U, st, st.ctx.refs, r, o), st.ctx.refs)
        end
        x === nothing || x.name != o || return U.direct[o] = JacEntry[]
    end
    return U.direct[o] = _uses_direct_row(st, U, o, rhs, inl, shape)
end

# The array reference the row `faq{ index(ref, r…) }` over its shape (§4.6)
# reads whole.
_whole_ref(row::OpExpr) = row.expr_body.args[1]

# `_node_closure` with use nodes: a use node's argument columns that are
# column observed are nodes too.
function _uses_closure(st::_Steps, U::_Uses, bands)
    out = Dict{String, Vector{JacEntry}}()
    work = String[]
    function reach!(en, fresh::Bool)
        if en.v in st.cols
            (fresh || !haskey(out, en.v)) && push!(work, en.v)
        elseif haskey(U.byname, en.v)
            for (_, c, _) in U.byname[en.v].args
                c in st.cols && !haskey(out, c) && push!(work, c)
            end
        end
        return
    end
    for en in bands
        reach!(en, true)
    end
    while !isempty(work)
        o = pop!(work)
        haskey(out, o) && continue
        es = _uses_direct!(st, U, o)
        out[o] = es
        for en in es
            reach!(en, false)
        end
        if haskey(U.byname, o)
            for (_, c, _) in U.byname[o].args
                c in st.cols && !haskey(out, c) && push!(work, c)
            end
        end
    end
    return out
end

# The node orders (§9.1) over the column observed and the use nodes: a use
# node's dependencies are its argument columns that are nodes.
function _uses_orders(node_rows::Dict{String, Vector{JacEntry}}, uses::AbstractDict)
    isnode(v) = haskey(node_rows, v) || haskey(uses, v)
    deps = Dict{String, Set{String}}(
        o => Set{String}(en.v for en in es if isnode(en.v)) for (o, es) in node_rows
    )
    for (n, x) in uses
        deps[n] = Set{String}(c for (_, c, _) in x.args if isnode(c))
    end
    readers = Dict{String, Set{String}}(o => Set{String}() for o in keys(deps))
    for (o, ds) in deps, d in ds
        push!(readers[d], o)
    end
    return _kahn(deps, readers), _kahn(readers, deps)
end

# ── support through a use node (§9.1, structural support) ───────────────────

# The box of `p`'s cells (clipped to `shape`) that band `b` of a definition
# reads: `nothing` when it reads none (a range of it is empty, or the box
# clips away); `false` when the band has a `where` or a join, or a column
# index that is not a distinct row name shifted by an integer literal or an
# integer literal (its cells are no box).
function _read_box(b::Band, shape::Vector{Int})
    (b.guard === nothing && b.join === nothing && length(b.cidx) == length(shape)) || return false
    (all(((lo, hi),) -> lo <= hi, b.rows) && all(((_, lo, hi),) -> lo <= hi, b.contracted)) || return nothing
    names = _row_names(b)
    box = _index_box(b)
    used = Set{String}()
    out = Tuple{Int, Int}[]
    for (e, n) in zip(b.cidx, shape)
        lo, hi = if e isa IntExpr
            (Int(e.value), Int(e.value))
        else
            s = _shift_of(e, names)
            s === nothing && return false
            r, c = s
            r in used && return false
            push!(used, r)
            (box[r][1] + c, box[r][2] + c)
        end
        lo, hi = max(lo, 1), min(hi, n)
        lo > hi && return nothing
        push!(out, (lo, hi))
    end
    return out
end

# Whether the union of `boxes` is the whole of `shape`: every cell of the
# grid the boxes' bounds cut `shape` into lies in one of them.
function _boxes_cover(boxes::Vector{Vector{Tuple{Int, Int}}}, shape::Vector{Int})
    isempty(boxes) && return false
    isempty(shape) && return true
    cuts = Vector{Vector{Int}}()
    for (d, n) in enumerate(shape)
        c = Set{Int}([1])
        for bx in boxes
            push!(c, bx[d][1])
            bx[d][2] < n && push!(c, bx[d][2] + 1)
        end
        push!(cuts, sort!(collect(c)))
    end
    for pt in Iterators.product(cuts...)
        any(bx -> all(d -> bx[d][1] <= pt[d] <= bx[d][2], eachindex(shape)), boxes) || return false
    end
    return true
end

# The distinct boxes of column `c`'s cells (`shape`) that use node `x`
# reaches through its definition's bands, in band order (parameters in
# order), and whether every band's cells are a box (`_read_box`).
function _use_boxes(L::RefLayer, x::_UseNode, c::String, shape::Vector{Int})
    boxes = Vector{Tuple{Int, Int}}[]
    exact = true
    for (p, col, _) in x.args
        col == c || continue
        for b in _def_bands!(L, x.D, x.sk, p, true)
            iszero_lit(b.coef) && continue
            bx = _read_box(b, shape)
            bx === false && (exact = false; continue)
            bx === nothing || bx in boxes || push!(boxes, bx)
        end
    end
    return boxes, exact
end

# Whether use node `x` reaches every cell of column `c` (its cotangent
# supported everywhere): `c` then has full support.
_use_covers(L::RefLayer, x::_UseNode, c::String, shape::Vector{Int}) =
    _boxes_cover(first(_use_boxes(L, x, c, shape)), shape)

# The use nodes landing on each column, in node order, each with the
# parameters whose argument it is.
function _use_landing(pp)
    out = Dict{String, Vector{Tuple{String, String, String}}}()
    for n in pp.nodes
        x = get(pp.uses, n, nothing)
        x === nothing && continue
        for (p, c, T) in x.args
            push!(get!(out, c, Tuple{String, String, String}[]), (n, p, T))
        end
    end
    return out
end

# The references of `pp`'s use nodes that must stay composed (§9.1,
# structural support): a use node no single band covers (its cotangent
# would lack full support), and a use node landing on a node without full
# support (neither a single band nor its use nodes cover it) through a band
# whose cells are no box (`_read_box`).
function _use_demotions(pp, ctx::Ctx)
    isempty(pp.uses) && return Set{String}()
    L = ctx.refs
    list = _band_list(pp)
    bycol = Dict{String, Vector{Int}}()
    for (k, en) in enumerate(list)
        push!(get!(bycol, en.v, Int[]), k)
    end
    landing = _use_landing(pp)
    needs = Set{String}()
    for o in pp.rev
        shape = get(ctx.shapes, o, Int[])
        full(k) = let en = list[k]
            !(en.u in needs) && !_holds_guard(en.band.coef) && _covers_column(en.band, en.band.cidx, shape)
        end
        cov = any(full, get(bycol, o, Int[])) || any(
            ((n, _, _),) -> !(n in needs) && _use_covers(L, pp.uses[n], o, shape), get(landing, o, ())
        )
        cov || push!(needs, o)
    end
    out = Set{String}()
    for (n, x) in pp.uses
        n in needs && push!(out, x.key)
    end
    for (c, ls) in landing
        c in needs || continue
        for (n, _, _) in ls
            last(_use_boxes(L, pp.uses[n], c, get(ctx.shapes, c, Int[]))) || push!(out, pp.uses[n].key)
        end
    end
    return out
end

# The arguments the adjoint terms of `pp`'s use nodes read (§9.3): the
# observed they read are kept in the document as a coefficient's are.
function _uses_reads(pp)
    out = ASTExpr[]
    isempty(pp.uses) && return out
    L = pp.st.ctx.refs
    for (_, x) in pp.uses, (_, _, T) in x.args
        for q in L.defs[T].params[1:(end - 1)]
            push!(out, x.ref.bindings[q])
        end
    end
    return out
end

# The band context `ctx` with each use node's extents.
function _uses_ctx(ctx::Ctx, uses::AbstractDict)
    isempty(uses) && return ctx
    shapes = copy(ctx.shapes)
    for (n, x) in uses
        shapes[n] = x.ext
    end
    return Ctx(ctx.index_sets, shapes, ctx.params, ctx.refs, ctx.origins, ctx.axes)
end

# One adjoint term (§9.3): the adjoint definition of use node `x` with
# respect to `p` (strong in the cotangent when a guard can make the use's
# cotangent zero, §9.1) bound to the use's arguments, its cotangent
# parameter to the use's cotangent `cot`.
function _adjoint_term(L::RefLayer, x::_UseNode, p::String, cot::String, strong::Bool)
    T = _adjoint_def!(L, x.D, x.sk, p; strong = strong)
    d = L.defs[T]
    bind = OrderedDict{String, Any}()
    for q in d.params[1:(end - 1)]
        bind[q] = _ser_expr(x.ref.bindings[q])
    end
    bind[d.params[end]] = cot
    return OrderedDict{String, Any}("op" => L.refop, "args" => Any[], "name" => T, "bindings" => bind)
end

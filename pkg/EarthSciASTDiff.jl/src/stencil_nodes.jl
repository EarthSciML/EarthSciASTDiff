# Stencil nodes (esm-jacobian-spec.md §3.6): the scalar definitions an array
# definition evaluates at more than one of its cells, each made an array.
#
# A stencil written with scalar definitions evaluates some of them again and
# again: a flux-form operator evaluates each face's flux in the two cells it
# separates, each flux the edge values it shares with its neighbours, each
# edge value the slopes of two cells. Composing the stencil's bands writes
# the derivative through every one of those paths, once per offset. Here the
# definition is written as arrays instead: `D.node_<S>@<shape>` holds every
# cell of the scalar definition `S` that D evaluates, `D.swept@<shape>` is D
# with those values read, and `X.on@<S…>` is a scalar definition X with the
# values of the `S…` it reaches made parameters. The reverse sweep then has
# one cotangent per cell of each array.
#
# Definitions stay references: only the ARGUMENTS of references are composed
# (as `_bind` does), never a body.

# A box of integer ranges, one per row dimension.
const _Box = Vector{Tuple{Int, Int}}

# One reference to a scalar definition as the walk meets it: who evaluates it
# (`reader`: `""` for D's own regions, else the stencil node), over which
# cells (`boxes`, in the reader's cell coordinates), its arguments (over D's
# array and value parameters read at the coordinates `§1 … §n`), and whether
# it cannot be placed on an array.
struct _Occ1
    reader::String
    rkey::String
    boxes::Vector{_Box}
    ref::OpExpr
    bad::Bool
end

# One class of references to `S`: those equal up to an integer shift of the
# coordinates, over cells that touch. `ref` has the least offset along each
# dimension it reads zero; `cells` are the coordinates it is evaluated at;
# `at[d]` is `nothing` where it reads dimension `d`, else the one coordinate
# it is given there; `low` is the least cell reading it. `shift` takes a
# coordinate to a cell of the node's array.
mutable struct _Class
    ref::OpExpr
    cells::Vector{_Box}
    at::Vector{Union{Nothing, Int}}
    low::Vector{Int}
    shift::Vector{Int}
end

struct _StencilNode
    S::String                      # the scalar definition
    def::String                    # the array definition holding its cells
    param::String                  # the parameter readers read it by
    ext::Vector{Int}
end

struct _Swept
    def::String                    # D with its stencil nodes read
    nodes::Vector{_StencilNode}    # in code-point order of `S`
end

_coord(d::Int) = "§$d"
_dim_of(n::String) = parse(Int, chopprefix(n, "§"))

# `e` as `name + c` (`("", c)` for an integer constant), or `nothing`.
function _affine(e)
    e isa IntExpr && return ("", Int(e.value))
    e isa NumExpr && return isinteger(e.value) && abs(e.value) < 2.0^53 ? ("", Int(e.value)) : nothing
    e isa VarExpr && return (e.name, 0)
    e isa OpExpr && e.op in ("+", "-") && !isempty(e.args) || return nothing
    n, c = "", 0
    for (k, a) in enumerate(e.args)
        x = _affine(a)
        x === nothing && return nothing
        neg = e.op == "-" && (k > 1 || length(e.args) == 1)
        if x[1] != ""
            (n != "" || neg) && return nothing
            n = x[1]
        end
        c += neg ? -x[2] : x[2]
    end
    return (n, c)
end

# The coordinate and offset of `§d + c`, or `nothing`.
function _coord_at(e)
    e isa VarExpr || (e isa OpExpr && e.op in ("+", "-")) || return nothing
    x = _affine(e)
    return x !== nothing && startswith(x[1], "§") ? (_dim_of(x[1]), x[2]) : nothing
end

_shifted(n::String, c::Int) = c == 0 ? VarExpr(n) :
    c > 0 ? op("+", VarExpr(n), lit(c)) : op("-", VarExpr(n), lit(-c))

# The disjoint boxes covering the union of `boxes`: the cells of the grid
# their bounds cut that some box holds, neighbours along the last dimension
# merged first, then along each earlier one; in lexicographic order.
function _disjoint(boxes::Vector{_Box})
    isempty(boxes) && return _Box[]
    n = length(boxes[1])
    cuts = [sort!(unique!(vcat(Int[b[d][1] for b in boxes], Int[b[d][2] + 1 for b in boxes]))) for d in 1:n]
    out = Set{_Box}()
    for b in boxes
        axes = [[(c[i], c[i + 1] - 1) for i in 1:(length(c) - 1) if b[d][1] <= c[i] && c[i + 1] - 1 <= b[d][2]] for (d, c) in enumerate(cuts)]
        for cell in Iterators.product(axes...)
            push!(out, collect(Tuple{Int, Int}, cell))
        end
    end
    cur = sort!(collect(out))
    for d in n:-1:1
        sort!(cur; by = b -> (b[1:(d - 1)], b[(d + 1):n], b[d]))
        merged = _Box[]
        for b in cur
            if !isempty(merged)
                a = merged[end]
                if a[d][2] + 1 == b[d][1] && all(k -> k == d || a[k] == b[k], 1:n)
                    merged[end] = _Box(vcat(a[1:(d - 1)], [(a[d][1], b[d][2])], a[(d + 1):n]))
                    continue
                end
            end
            push!(merged, b)
        end
        cur = merged
    end
    return sort!(cur)
end

_box_cells(boxes) = sum(b -> prod(hi - lo + 1 for (lo, hi) in b; init = 1), _disjoint(boxes); init = 0)
_meet(a::_Box, b::_Box, dims = eachindex(a)) = all(d -> a[d][1] <= b[d][2] && b[d][1] <= a[d][2], dims)
_moved(b::_Box, s) = _Box([(lo + s[d], hi + s[d]) for (d, (lo, hi)) in enumerate(b)])

# ── the walk of one array definition ────────────────────────────────────────

mutable struct _SweepWalk
    L::RefLayer
    D::_DefInfo
    n::Int
    axis::Dict{Tuple{String, Int}, Int}    # (array parameter, axis) → the row dimension it follows (0: several)
    occ::Dict{String, Vector{_Occ1}}
    nodes::Set{String}
    classes::Dict{String, OrderedDict{String, Vector{_Class}}}
    reach::Dict{String, Vector{OpExpr}}
    split::Dict{String, _DefInfo}          # a stencil node with its repeated values named
end

_SweepWalk(L::RefLayer, D::_DefInfo, nodes::Set{String}) = _SweepWalk(
    L, D, D.rank, Dict{Tuple{String, Int}, Int}(), Dict{String, Vector{_Occ1}}(), nodes,
    Dict{String, OrderedDict{String, Vector{_Class}}}(), Dict{String, Vector{OpExpr}}(), Dict{String, _DefInfo}()
)

# The scalar definition `n` as the walk reads it: a stencil node's with its
# repeated values named.
_read_def!(W::_SweepWalk, n::String) = n in W.nodes ? _split_def!(W, _def!(W.L, n)) : _def!(W.L, n)

_split_def!(W::_SweepWalk, S::_DefInfo) = get!(() -> _name_parts!(W.L, S), W.split, S.name)

# Scalar definition S with each value its body computes more than once a
# definition of its own, `S.part<k>`: an expression of at least
# `_PART_MIN_OPS` operations (those of a value it reads that is itself a part
# not counted) that two places of the body read, none under a branch of an
# `ifelse`, in an array, a reduction or a reference's bindings; `k` in the
# order the body evaluates them. S itself when there is none. A smaller value
# does not repay its array and its cotangent's.
const _PART_MIN_OPS = 10
const _PART_NAME = r"^(.+)\.part\d+$"
function _name_parts!(L::RefLayer, S::_DefInfo)
    ix = StructIndex()
    uses = Dict{Int, Int}()
    first = OrderedDict{Int, OpExpr}()      # innermost first
    bad = Set{Int}()
    function look(e, out::Bool)
        e isa OpExpr || return
        k = sid(ix, e)
        out && push!(bad, k)
        uses[k] = get(uses, k, 0) + 1
        (uses[k] > 1 && !out) && return
        out2 = out || e.op in ("faq", "makearray", "const", "index") || _is_ref(e)
        for (j, a) in enumerate(_native_children(e))
            look(a, out2 || (e.op == "ifelse" && j > 1))
        end
        out || haskey(first, k) || (first[k] = e)
        return
    end
    look(S.body, false)
    params = Set{String}(S.params)
    names = Dict{Int, OpExpr}()
    whole = sid(ix, S.body)
    put(e, top) = !(e isa OpExpr) ? e : (!top && haskey(names, sid(ix, e))) ? names[sid(ix, e)] : map_children(c -> put(c, false), e)
    count(e) = !(e isa OpExpr) || haskey(names, sid(ix, e)) || _is_ref(e) || e.op == "index" ? 0 : 1 + sum(count, _native_children(e); init = 0)
    n = 0
    for (k, e) in first
        (uses[k] > 1 && !(k in bad) && k != whole && !isdisjoint(free_variables(e), params)) || continue
        (e.op in ("faq", "makearray", "const", "index") || _is_ref(e)) && continue
        1 + sum(count, _native_children(e); init = 0) >= _PART_MIN_OPS || continue
        n += 1
        body = put(e, true)
        name = "$(S.name).part$n"
        ps = _used_params(body, S.params)
        _register_derived!(L, name, ps, body, "a value $(S.name) reads more than once")
        names[k] = _ref_node(L, name, _identity_bindings(ps))
    end
    n == 0 && return S
    return _DefInfo(S.name, S.params, put(S.body, true), S.entry, S.derived, S.value, S.array, S.whole, S.structural, S.rank)
end

# The regions of D's body: `(boxes, faq, names bound to D's parameters)`, or
# `nothing` when the body has another form. Each is a `faq` (its own, or that
# of an array definition the region references, read under the reference's
# bindings, which must be bare names or literals), or an expression, one
# value for the region's cells.
function _sweep_regions(L::RefLayer, D::_DefInfo, sk)
    body = _specialized(D, sk)
    ctx = _def_ctx(L, D, sk)
    vals = body isa OpExpr && body.op == "makearray" ? ASTExpr[something(body.values, ASTExpr[])...] : ASTExpr[body]
    regions = body isa OpExpr && body.op == "makearray" ? body.regions : nothing
    out = Any[]
    for (k, v) in enumerate(vals)
        env = Dict{String, ASTExpr}()
        x = v
        while _is_ref(x)
            A = _def!(L, x.name)
            A.rank > 0 || break       # one value for the region's cells
            all(b -> b isa VarExpr || b isa IntExpr, values(x.bindings)) || return nothing
            env2 = Dict{String, ASTExpr}(p => _subst_names(b, env) for (p, b) in x.bindings)
            lits = Dict{String, Any}()
            for p in A.structural
                lv = _literal(env2[p])
                lv === nothing && return nothing
                lits[p] = lv
            end
            env = env2
            x = isempty(lits) ? A.body : _specialize(A.body, lits)
        end
        if !(x isa OpExpr)
            push!(out, nothing)       # a literal region evaluates nothing
            continue
        end
        if x === v && regions !== nothing && x.op != "faq" && x.op != "makearray" && x.op != "const"
            # one value for the region's cells
            push!(out, (_Box([(Int(lo), Int(hi)) for (lo, hi) in regions[k]]), x, env))
            continue
        end
        x.op == "faq" && x.expr_body !== nothing || return nothing
        oidx = something(x.output_idx, Any[])
        all(o -> o isa AbstractString, oidx) && !any(_singleton_dims(oidx)) && length(oidx) == D.rank || return nothing
        ranges = something(x.ranges, Dict{String, Any}())
        all(o -> haskey(ranges, String(o)), oidx) || return nothing
        inds = _index_names(x)
        any(b -> b isa VarExpr && b.name in inds, values(_reads(x, env))) && return nothing
        box = _Box([_range_of(ranges[String(o)], ctx) for o in oidx])
        push!(out, (box, x, env))
    end
    return out
end

# The index names of `e` and of every array or reduction inside it.
_index_names(e::ASTExpr) = _bound_names!(Set{String}(), e)

# The arguments `env` binds the parameters `e` reads to. One bound to a name
# that is also an index of `e` or inside it cannot be written there: the index
# would capture it, or stand beside a parameter of its own name.
function _reads(e::ASTExpr, env::AbstractDict, bound::Vector{String} = String[], out = Dict{String, ASTExpr}())
    if e isa VarExpr
        e.name in bound || !haskey(env, e.name) || (out[e.name] = env[e.name])
    elseif e isa OpExpr
        e.op == "faq" && (bound = vcat(bound, _binders(e)))
        foreach(c -> _reads(c, env, bound, out), _native_children(e))
    end
    return out
end

# The reads of D's array parameters in `e`, for `axis`.
function _scan_axes!(W::_SweepWalk, e, env, rows::Dict{String, Int})
    e isa OpExpr || return
    if e.op == "index" && e.args[1] isa VarExpr
        p = get(env, e.args[1].name, e.args[1])
        if p isa VarExpr && p.name in W.D.array
            for (a, x) in enumerate(e.args[2:end])
                f = _affine(x)
                (f === nothing || !haskey(rows, f[1])) && continue
                k = (p.name, a)
                W.axis[k] = get(W.axis, k, rows[f[1]]) == rows[f[1]] ? rows[f[1]] : 0
            end
        end
    end
    map_children(c -> (_scan_axes!(W, c, env, rows); c), e)
    return
end

# `e` with each integer shift of a coordinate written `§d + c`, and each
# constant index a literal (on the one row of a region one cell thick, along
# the row dimension its axis follows, that row's offset); `nothing` when a
# part of it is an array, a reduction or a table of its own.
function _coords(W::_SweepWalk, e::ASTExpr, box)
    x = _coord_at(e)
    x === nothing || return _shifted(_coord(x[1]), x[2])
    e isa OpExpr || return e
    e.op in ("faq", "makearray", "const") && return nothing
    if e.op == "index"
        a = e.args[1]
        a isa VarExpr && a.name in W.D.array || return nothing
        ix = ASTExpr[a]
        for (k, x) in enumerate(e.args[2:end])
            f = _affine(x)
            if f !== nothing && f[1] == ""
                d = get(W.axis, (a.name, k), 0)
                push!(ix, box !== nothing && d > 0 && box[d][1] == box[d][2] ? _shifted(_coord(d), f[2] - box[d][1]) : lit(f[2]))
            else
                y = _coords(W, x, box)
                y === nothing && return nothing
                push!(ix, y)
            end
        end
        return OpExpr("index", ix)
    end
    ok = true
    out = map_children(e) do c
        x = _coords(W, c, box)
        x === nothing && (ok = false; return c)
        return x
    end
    return ok ? out : nothing
end

_one_box(boxes) = length(boxes) == 1 ? boxes[1] : nothing

# Meet the references of `e` (a body read under `env`, evaluated at the cells
# `boxes` of `reader`). `bad`: under a branch of an `ifelse`, inside an
# array or a reduction of its own, or not evaluated at every cell.
function _meet!(W::_SweepWalk, e, env, boxes, reader, rkey, bad::Bool)
    e isa OpExpr || return
    if _is_ref(e)
        S = _def!(W.L, e.name)
        for (_, b) in sort!(collect(e.bindings); by = first)
            _meet!(W, b, env, boxes, reader, rkey, bad || S.rank > 0)
        end
        S.rank > 0 && return
        r = _subst_names(e, env)::OpExpr
        if !bad && isempty(S.structural)
            c = _coords(W, r, _one_box(boxes))
            c === nothing || (push!(get!(W.occ, e.name, _Occ1[]), _Occ1(reader, rkey, boxes, c, false)); return)
        end
        push!(get!(W.occ, e.name, _Occ1[]), _Occ1(reader, rkey, boxes, r, true))
        return
    end
    if e.op == "ifelse"
        _meet!(W, e.args[1], env, boxes, reader, rkey, bad)
        for x in e.args[2:end]
            _meet!(W, x, env, boxes, reader, rkey, true)
        end
        return
    end
    inner = bad || e.op in ("faq", "makearray") || (e.op == "index" && !(e.args[1] isa VarExpr))
    map_children(c -> (_meet!(W, c, env, boxes, reader, rkey, inner); c), e)
    return
end

# The least offset at which `ref` reads along each dimension (`nothing`: it
# does not), and `ref` moved so each is zero.
function _based(ref::ASTExpr, n::Int)
    base = Vector{Union{Nothing, Int}}(nothing, n)
    function look(e)
        x = _coord_at(e)
        if x !== nothing
            d, c = x
            base[d] = base[d] === nothing ? c : min(base[d], c)
            return
        end
        e isa OpExpr && map_children(c -> (look(c); c), e)
        return
    end
    look(ref)
    return base, _move(ref, [b === nothing ? 0 : -b for b in base], _coord)
end

# `e` with each coordinate `§d + c` written `name(d) + c + s[d]`.
function _move(e::ASTExpr, s, name)
    x = _coord_at(e)
    x === nothing || return _shifted(name(x[1]), x[2] + s[x[1]])
    return e isa OpExpr ? map_children(c -> _move(c, s, name), e) : e
end

# The parts of `boxes` no two of which touch (share a face, an edge or a
# corner), each in lexicographic order, in the order of their first boxes.
function _parts(boxes::Vector{_Box})
    left = copy(boxes)
    out = Vector{_Box}[]
    while !isempty(left)
        part = _Box[popfirst!(left)]
        k = 1
        while k <= length(part)
            grown = _Box([(lo - 1, hi + 1) for (lo, hi) in part[k]])
            near = findall(b -> _meet(grown, b), left)
            append!(part, left[near])
            deleteat!(left, near)
            k += 1
        end
        push!(out, sort!(part))
    end
    return out
end

# The classes of `S`'s references, in the order met, one per touching part of
# the cells.
function _classes(W::_SweepWalk, occs::Vector{_Occ1})
    out = OrderedDict{String, _Class}()
    reads = Dict{String, Vector{Any}}()
    for o in occs
        base, ref = _based(o.ref, W.n)
        k = skey(ref)
        lo = [minimum(b[d][1] for b in o.boxes) for d in 1:W.n]
        K = get!(() -> _Class(ref, _Box[], Union{Nothing, Int}[b === nothing ? lo[d] : nothing for (d, b) in enumerate(base)], copy(lo), zeros(Int, W.n)), out, k)
        for d in 1:W.n
            K.low[d] = min(K.low[d], lo[d])
        end
        push!(get!(reads, k, Any[]), (o, base))
    end
    shared = false
    for (k, K) in out
        for d in 1:W.n
            K.at[d] === nothing || (K.at[d] = K.low[d])
        end
        seen = Any[]
        for (o, base) in reads[k]
            boxes = _Box[[K.at[d] === nothing ? (b[d][1] + base[d], b[d][2] + base[d]) : (K.at[d], K.at[d]) for d in 1:W.n] for b in o.boxes]
            id = (o.reader, o.rkey, base)
            # a cell two evaluations read: S is shared
            shared |= any(((i, bs),) -> i != id && any(x -> any(y -> _meet(x, y), bs), boxes), seen)
            push!(seen, (id, boxes))
            append!(K.cells, boxes)
        end
        K.cells = _disjoint(K.cells)
    end
    parts = OrderedDict{String, Vector{_Class}}(
        k => _Class[_Class(K.ref, c, K.at, K.low, zeros(Int, W.n)) for c in _parts(K.cells)] for (k, K) in out
    )
    return parts, shared
end

# Place the classes on one array: the largest where it is, each other one
# where most of its arguments read what the largest's read there (at its own
# coordinates when none says), or, where a cell of that is taken or the array
# would be mostly cells nothing evaluates, past the end of the array on its
# side.
# Returns the dimensions the array has and its extents.
function _place!(W::_SweepWalk, cls::OrderedDict{String, Vector{_Class}}, S::_DefInfo)
    list = reduce(vcat, values(cls))
    dims = Int[d for d in 1:W.n if any(K -> K.at[d] === nothing, list)]
    big = argmax([_box_cells(K.cells) for K in list])      # the first of the largest
    M = list[big]
    filled = _box_cells(M.cells)
    placed = Tuple{_Box, Int}[(b, big) for b in M.cells]
    bound(d) = (minimum(b[d][1] for (b, _) in placed), maximum(b[d][2] for (b, _) in placed))
    for (i, K) in enumerate(list)
        i == big && continue
        s = zeros(Int, W.n)
        votes = [Dict{Int, Int}() for _ in 1:W.n]
        for p in S.params
            x, y = K.ref.bindings[p], M.ref.bindings[p]
            (x isa OpExpr && y isa OpExpr && x.op == "index" == y.op && x.args[1] == y.args[1] && length(x.args) == length(y.args)) || continue
            for (u, v) in zip(x.args[2:end], y.args[2:end])
                (nu, cu), (nv, cv) = something(_affine(u), ("", 0)), something(_affine(v), ("", 0))
                (nu == nv && startswith(nu, "§")) || continue
                d = _dim_of(nu)
                votes[d][cu - cv] = get(votes[d], cu - cv, 0) + 1
            end
        end
        for d in dims
            isempty(votes[d]) || (s[d] = first(sort!(collect(votes[d]); by = ((c, n),) -> (-n, abs(c), c)))[1])
        end
        lo = [minimum(b[d][1] for b in K.cells) for d in 1:W.n]
        hi = [maximum(b[d][2] for b in K.cells) for d in 1:W.n]
        filled += _box_cells(K.cells)
        span(d) = max(bound(d)[2], hi[d] + s[d]) - min(bound(d)[1], lo[d] + s[d]) + 1
        if prod(Int[span(d) for d in dims]) > 2 * filled ||
                any(((b, _),) -> any(c -> _meet(b, _moved(c, s), dims), K.cells), placed)
            # the dimension along which the array grows by the fewest cells
            wide(d) = bound(d)[2] - bound(d)[1] + 1
            d = dims[argmin([(hi[d] - lo[d] + 1) * prod(Int[wide(k) for k in dims if k != d]) for d in dims])]
            s[d] = K.low[d] < M.low[d] ? bound(d)[1] - 1 - hi[d] : bound(d)[2] + 1 - lo[d]
        end
        K.shift = s
        append!(placed, (_moved(c, s), i) for c in K.cells)
    end
    for d in dims
        t = 1 - bound(d)[1]
        foreach(K -> (K.shift[d] += t), list)
    end
    return dims, Int[bound(d)[2] - bound(d)[1] + 1 for d in dims]
end

# The references to stencil nodes `X`'s body reaches without passing another
# one, over X's parameters, each once, in the code-point order of their
# canonical JSON.
function _reached_nodes!(W::_SweepWalk, X::_DefInfo)
    X.rank > 0 && return OpExpr[]     # an array definition is evaluated as it is
    memo, nodes = W.reach, W.nodes
    hit = get(memo, X.name, nothing)
    hit === nothing || return hit
    found = Dict{String, OpExpr}()
    function look(e)
        e isa OpExpr || return
        if _is_ref(e)
            if e.name in nodes
                found[skey(e)] = e
                return
            end
            for o in _reached_nodes!(W, _read_def!(W, e.name))
                x = _subst_names(o, e.bindings)::OpExpr
                found[skey(x)] = x
            end
        end
        map_children(c -> (look(c); c), e)
        return
    end
    look(X.body)
    return memo[X.name] = OpExpr[found[k] for k in sort!(collect(keys(found)))]
end

# `X.on@<S…>`: scalar definition X with each reference to a stencil node it
# reaches a parameter `_n<k>` (`_` appended until clear of X's), after X's
# own, `k` in `_reached_nodes!` order. Returns its definition.
function _on_nodes!(W::_SweepWalk, X::_DefInfo)
    L, nodes = W.L, W.nodes
    occ = _reached_nodes!(W, X)
    names = sort!(unique!(String[r.name for r in occ]))
    name = X.name * ".on@" * join(names, ",")
    d = get(L.defs, name, nothing)
    d === nothing || return d
    ps = _node_params(X, length(occ))
    of = Dict{String, String}(skey(r) => ps[k] for (k, r) in enumerate(occ))
    function f(e::ASTExpr)
        e isa OpExpr || return e
        _is_ref(e) || return map_children(f, e)
        e.name in nodes && return VarExpr(of[skey(e)])
        Y = _read_def!(W, e.name)
        inner = _reached_nodes!(W, Y)
        b = Dict{String, ASTExpr}(p => f(x) for (p, x) in e.bindings)
        isempty(inner) && return EarthSciAST.reconstruct(e; bindings = b)
        Z = _on_nodes!(W, Y)
        params = _node_params(Y, length(inner))
        for (k, o) in enumerate(inner)
            b[params[k]] = VarExpr(of[skey(_subst_names(o, e.bindings))])
        end
        return _ref_node(L, Z.name, Dict{String, ASTExpr}(p => b[p] for p in Z.params))
    end
    body = f(X.body)
    return _register_derived!(L, name, _used_params(body, vcat(X.params, ps)), body, "$(X.name) at given $(join(names, ", "))")
end

# The names of the stencil nodes scalar definition `X` reads: clear of its
# parameters and of the index names of its body, under which it may read one.
_node_params(X::_DefInfo, n::Int) = _node_params(union(X.params, _index_names(X.body)), n)

function _node_params(params::Vector{String}, n::Int)
    taken = Set{String}(params)
    return String[_fresh!(taken, "_n$k", "_") for k in 1:n]
end

# Array definition `D` at binding shape `sk` written through its stencil nodes
# (§3.6), a `_Swept`, or `nothing` when it has none. Registered once.
function _sweep_def!(L::RefLayer, D::_DefInfo, sk)
    key = (D.name, sk)
    haskey(L.sweep, key) && return L.sweep[key]
    return L.sweep[key] = _build_sweep_def!(L, D, sk)
end

function _build_sweep_def!(L::RefLayer, D::_DefInfo, sk)
    D.rank > 0 || return nothing
    regs = _sweep_regions(L, D, sk)
    regs === nothing && return nothing
    W = _SweepWalk(L, D, Set{String}())
    rows(x) = x.op == "faq" ? Dict{String, Int}(String(o) => d for (d, o) in enumerate(x.output_idx)) : Dict{String, Int}()
    value(x) = x.op == "faq" ? x.expr_body : x
    for r in regs
        r === nothing || _scan_axes!(W, value(r[2]), r[3], rows(r[2]))
    end
    rowenvs = Any[]
    for (k, r) in enumerate(regs)
        r === nothing && (push!(rowenvs, nothing); continue)
        box, x, env = r
        e2 = copy(env)
        for n in keys(something(x.op == "faq" ? x.ranges : nothing, Dict{String, Any}()))
            delete!(e2, String(n))
        end
        rowenv = Dict{String, ASTExpr}(o => VarExpr(_coord(d)) for (o, d) in rows(x))
        push!(rowenvs, rowenv)
        merge!(e2, rowenv)
        any(((lo, hi),) -> lo > hi, box) && continue
        # a filter that reads an index may keep the body from cells it cannot
        # be evaluated at
        some = x.op == "faq" && (
            length(x.ranges) > length(x.output_idx) ||
                (x.filter !== nothing && any(n -> haskey(x.ranges, n), free_variables(x.filter)))
        )
        _meet!(W, value(x), e2, _Box[box], "", string(k), some)
        x.filter === nothing || _meet!(W, x.filter, e2, _Box[box], "", string(k), true)
    end
    # callers before the definitions they reference, so that every reference
    # to a definition has been met when it is decided
    deps = Dict{String, Set{String}}()
    work = collect(keys(W.occ))
    while !isempty(work)
        n = pop!(work)
        haskey(deps, n) && continue
        deps[n] = Set{String}()
        d = _def!(L, n)
        for b in (d.rank == 0 ? (d.body, _split_def!(W, d).body) : (d.body,))
            _foreach_ref(b) do r
                push!(deps[n], r.name)
                push!(work, r.name)
            end
        end
    end
    callers = Dict{String, Set{String}}(n => Set{String}() for n in keys(deps))
    for (n, ds) in deps, d in ds
        push!(callers[d], n)
    end
    # Only argument edges can point back in Kahn order. Record accepted
    # ones in deps. No unprocessed definition can reach the current one.
    processed = Set{String}()
    function loops(n, held)
        isempty(held) && return false
        seen, todo = Set{String}(), collect(held)
        while !isempty(todo)
            x = pop!(todo)
            x == n && return true
            x in processed && !(x in seen) || continue
            push!(seen, x)
            append!(todo, deps[x])
        end
        return false
    end
    for n in _kahn(callers, deps)
        push!(processed, n)
        occs = get(W.occ, n, nothing)
        occs === nothing && continue
        S = _def!(L, n)
        S.rank == 0 || continue
        if !any(o -> o.bad, occs)
            cls, shared = _classes(W, occs)
            # a value a stencil node reads more than once is one too
            part = S.derived && occursin(_PART_NAME, n)
            held = Set{String}()
            for o in occs, b in values(o.ref.bindings)
                _foreach_ref(r -> push!(held, r.name), b)
            end
            if (shared || part) && any(Ks -> any(isnothing, Ks[1].at), values(cls)) && !loops(n, held)
                union!(deps[n], held)
                push!(W.nodes, n)
                W.classes[n] = cls
                for (k, Ks) in cls, (i, K) in enumerate(Ks)
                    _meet!(W, _read_def!(W, n).body, K.ref.bindings, K.cells, n, "$i $k", false)
                end
                continue
            end
        end
        for o in occs
            _meet!(W, S.body, o.ref.bindings, o.boxes, o.reader, o.rkey, o.bad)
        end
    end
    isempty(W.nodes) && return nothing
    return _write_sweep!(W, sk, regs, rowenvs)
end

function _write_sweep!(W::_SweepWalk, sk, regs, rowenvs)
    L, D = W.L, W.D
    tag = _shape_tag(D, sk)
    names = sort!(collect(W.nodes))
    # clear of the regions' index names too: a node is read under them
    inds = mapreduce(r -> r === nothing ? Set{String}() : _index_names(r[2]), union, regs; init = Set{String}())
    par = Dict{String, String}(zip(names, _node_params(union(D.params, inds), length(names))))
    dims = Dict{String, Vector{Int}}()
    ext = Dict{String, Vector{Int}}()
    for n in names
        dims[n], ext[n] = _place!(W, W.classes[n], _def!(L, n))
    end
    # A reference over the coordinates, written for a reader whose index names
    # are `name` at `coordinate = index - s`; `boxes` are the cells it reads at.
    function put(e::ASTExpr, s, name, boxes)
        (e isa OpExpr && _coord_at(e) === nothing) || return _move(e, s, name)
        _is_ref(e) || return map_children(c -> put(c, s, name, boxes), e)
        if e.name in W.nodes
            base, r = _based(e, W.n)
            at = Int[lo for (lo, _) in boxes[1]]
            cell = _Box([base[d] === nothing ? (0, 0) : (at[d] + base[d], at[d] + base[d]) for d in 1:W.n])
            K = only(
                K for K in W.classes[e.name][skey(r)]
                    if any(c -> all(d -> base[d] === nothing || c[d][1] <= cell[d][1] <= c[d][2], 1:W.n), K.cells)
            )
            ix = ASTExpr[
                K.at[d] === nothing ? _shifted(name(d), base[d] + K.shift[d] + s[d]) : lit(K.at[d] + K.shift[d])
                    for d in dims[e.name]
            ]
            return op("index", VarExpr(par[e.name]), ix...)
        end
        X = _read_def!(W, e.name)
        inner = _reached_nodes!(W, X)
        b = Dict{String, ASTExpr}(p => put(x, s, name, boxes) for (p, x) in e.bindings)
        isempty(inner) && return EarthSciAST.reconstruct(e; bindings = b)
        return on(X, inner, e.bindings, b, s, name, boxes)
    end
    function on(X, inner, args, b, s, name, boxes)
        Z = _on_nodes!(W, X)
        ps = _node_params(X, length(inner))
        for (k, o) in enumerate(inner)
            b[ps[k]] = put(_coords(W, _subst_names(o, args), _one_box(boxes)), s, name, boxes)
        end
        return _ref_node(L, Z.name, Dict{String, ASTExpr}(p => b[p] for p in Z.params))
    end
    allp = vcat(D.params, String[par[n] for n in names])
    taken = Set{String}(allp)
    idx = String[_fresh!(taken, "_i$d", "_") for d in 1:W.n]
    nodes = _StencilNode[]
    for n in names
        S = _read_def!(W, n)
        ds = dims[n]
        # the cells of each value, equal values together
        vals = OrderedDict{String, Tuple{ASTExpr, Vector{_Box}}}()
        for Ks in values(W.classes[n]), K in Ks
            s = Int[-K.shift[d] for d in 1:W.n]
            nm(d) = idx[d]
            b = Dict{String, ASTExpr}(p => put(x, s, nm, K.cells) for (p, x) in K.ref.bindings)
            inner = _reached_nodes!(W, S)
            v = isempty(inner) ? _ref_node(L, n, b) : on(S, inner, K.ref.bindings, b, s, nm, K.cells)
            append!(get!(() -> (v, _Box[]), vals, skey(v))[2], (_moved(c, K.shift)[ds] for c in K.cells))
        end
        parts = Tuple{_Box, ASTExpr}[(c, v) for (v, cs) in values(vals) for c in _disjoint(cs)]
        sort!(parts; by = first)
        faq(c, v) = OpExpr(
            "faq", ASTExpr[]; output_idx = Any[idx[d] for d in ds],
            ranges = Dict{String, Any}(idx[d] => Any[c[j]...] for (j, d) in enumerate(ds)), expr_body = v
        )
        whole = _Box([(1, x) for x in ext[n]])
        body = if length(parts) == 1 && parts[1][1] == whole
            faq(whole, parts[1][2])
        else
            regions = [[Any[lo, hi] for (lo, hi) in c] for (c, _) in parts]
            vs = ASTExpr[faq(c, v) for (c, v) in parts]
            if _box_cells(_Box[c for (c, _) in parts]) < prod(ext[n])
                pushfirst!(regions, [Any[1, x] for x in ext[n]])
                pushfirst!(vs, lit(0.0))
            end
            OpExpr("makearray", ASTExpr[]; regions = regions, values = vs)
        end
        name = D.name * ".node_" * n * "@" * tag
        _register_derived!(L, name, _used_params(body, allp), body, "$n at the cells $(D.name) evaluates it")
        push!(nodes, _StencilNode(n, name, par[n], ext[n]))
    end
    # D itself, its references to the nodes read
    body = _specialized(D, sk)
    vals = body isa OpExpr && body.op == "makearray" ? ASTExpr[body.values...] : ASTExpr[body]
    out = ASTExpr[]
    for (k, v) in enumerate(vals)
        r = regs[k]
        if r === nothing || any(((lo, hi),) -> lo > hi, r[1])
            push!(out, v)
            continue
        end
        box, x, env = r
        isfaq = x.op == "faq"
        rnames = isfaq ? String[String(o) for o in x.output_idx] : String[_coord(d) for d in 1:W.n]
        zero_s = zeros(Int, W.n)
        changed = false
        function f(e::ASTExpr)
            e isa OpExpr || return e
            _is_ref(e) || return map_children(f, e)
            _def!(L, e.name).rank > 0 && return EarthSciAST.reconstruct(e; bindings = Dict{String, ASTExpr}(p => f(b) for (p, b) in e.bindings))
            hit = e.name in W.nodes || !isempty(_reached_nodes!(W, _read_def!(W, e.name)))
            hit || return EarthSciAST.reconstruct(e; bindings = Dict{String, ASTExpr}(p => f(b) for (p, b) in e.bindings))
            changed = true
            y = put(_coords(W, _subst_names(e, rowenvs[k]), box), zero_s, d -> rnames[d], _Box[box])
            return isfaq ? y : _at_cell(y, box)
        end
        # D's parameter names for the region definition's, then the nodes read
        y = if isfaq
            free = filter(kv -> !haskey(x.ranges, kv[1]), env)
            EarthSciAST.reconstruct(
                x; args = ASTExpr[], expr_body = f(_subst_names(x.expr_body, free)),
                filter = x.filter === nothing ? nothing : _subst_names(x.filter, free)
            )
        else
            f(x)
        end
        if !changed
            push!(out, v)
        elseif x !== v
            name = D.name * ".swept" * string(k) * "@" * tag
            inds = _index_names(y)
            ps = filter(p -> !(p in inds), _used_params(y, allp))
            _register_derived!(L, name, ps, y, "region $k of $(D.name) with its stencil nodes read")
            push!(out, _ref_node(L, name, _identity_bindings(ps)))
        else
            push!(out, y)
        end
    end
    swept = body isa OpExpr && body.op == "makearray" ? EarthSciAST.reconstruct(body; values = out) : out[1]
    name = D.name * ".swept@" * tag
    _register_derived!(L, name, _used_params(swept, allp), swept, "$(D.name) with its stencil nodes read")
    return _Swept(name, nodes)
end

# `e` with its coordinates those of the one cell of `box`.
function _at_cell(e::ASTExpr, box::_Box)
    x = _coord_at(e)
    x === nothing || return lit(box[x[1]][1] + x[2])
    return e isa OpExpr ? map_children(c -> _at_cell(c, box), e) : e
end

# The definition a stencil-node name denotes, written again from the name
# alone, or `nothing` when `name` is not one.
function _stencil_def!(L::RefLayer, name::String)
    m = match(_ON_NODES_NAME, name)
    if m !== nothing
        nodes = Set{String}(String.(split(m.captures[2], ",")))
        X = _def!(L, m.captures[1])
        W = _SweepWalk(L, X, nodes)
        _on_nodes!(W, any(startswith(n, X.name * ".part") for n in nodes) ? _split_def!(W, X) : X)
        return get(L.defs, name, nothing)
    end
    m = match(_PART_NAME, name)
    if m !== nothing
        _name_parts!(L, _def!(L, m.captures[1]))
        return get(L.defs, name, nothing)
    end
    m = match(_SWEEP_NAME, name)
    m === nothing && return nothing
    D = _def!(L, m.captures[1])
    _sweep_def!(L, D, _parse_shape_tag(D, String(m.captures[2]), name))
    return get(L.defs, name, nothing)
end

# ── the system written through its stencil nodes (§9.3) ─────────────────────

# `e` with each reference of `map` (by `skey`) replaced, outside every
# reference's bindings; one read cell by cell as `cell` has it, when it does.
function _replace_refs(e::ASTExpr, map::Dict{String, ASTExpr}, cell::Dict{String, ASTExpr})
    e isa OpExpr || return e
    _is_ref(e) && return get(map, skey(e), e)
    if e.op == "index" && _is_ref(e.args[1])
        v = get(cell, skey(e.args[1]), nothing)
        v === nothing || return OpExpr("index", ASTExpr[v; [_replace_refs(c, map, cell) for c in e.args[2:end]]])
    end
    return map_children(c -> _replace_refs(c, map, cell), e)
end

# `sv` with each array reference that has stencil nodes (§3.6) and may be a use
# node (§9.1) written through them: one observed per stencil node, its
# definition the node's array definition at the reference's arguments, and the
# reference that of the swept definition reading them, itself one more observed
# when an equation reads it cell by cell (so that an equation reading several
# is not cut at the boundary pieces of all of them together). `sv` itself when
# there is none.
function _stencil_view(sv::SysView, wrt::Symbol, forcing, info)
    L = sv.refs
    L === nothing && return sv
    ctx = info.ctx
    targets = Set{String}(_targets(sv, wrt, forcing, info.obs))
    # the names that depend on a target through the observed
    active = union!(_reader_closure(info.obs, targets), targets)
    return _with_layer(L) do
        # each such reference, and the component of the first equation reading it
        found = Dict{String, Tuple{OpExpr, _Swept, String}}()
        for eq in sv.equations
            eq.lhs isa OpExpr && eq.lhs.op == "ic" && continue
            for r in _use_candidates(L, eq.rhs)
                k = skey(r)
                haskey(found, k) && continue
                w = _stencil_use(L, r, ctx, active, targets, wrt)
                w === nothing && continue
                s = something(_lhs_subject(_ser_expr(eq.lhs)), "")
                found[k] = (r, w, _is_scoped(s) ? first(_split_scoped(s)) * "." : "")
            end
        end
        isempty(found) && return sv
        variables = Dict{String, Any}(sv.variables)
        index_sets = Dict{String, Any}(sv.index_sets)
        equations = collect(Any, sv.equations)
        taken = Set{String}(String(n) for n in keys(variables))
        union!(taken, String(n) for n in keys(index_sets))
        # the references an equation reads cell by cell
        celled = Set{String}()
        function cells(e)
            e isa OpExpr || return
            e.op == "index" && _is_ref(e.args[1]) && push!(celled, skey(e.args[1]))
            _is_ref(e) || foreach(cells, _native_children(e))
            return
        end
        foreach(eq -> cells(eq.rhs), sv.equations)
        function declare(nm, ext)
            shape = String[]
            for n in ext
                ax = _jcax_name(a -> haskey(index_sets, a) && index_sets[a].size != n, n)
                haskey(index_sets, ax) || (index_sets[ax] = EarthSciAST.IndexSet("interval"; size = n))
                push!(shape, ax)
            end
            variables[nm] = EarthSciAST.ModelVariable(EarthSciAST.UnknownVariable; shape = shape)
            return
        end
        repl, cell = Dict{String, ASTExpr}(), Dict{String, ASTExpr}()
        count = Dict{String, Int}()
        extra = Any[]
        for (k, (r, w, scope)) in sort!(collect(found); by = ((k, (r, _, _)),) -> (r.name, k))
            c = count[r.name] = get(count, r.name, 0) + 1
            b = Dict{String, ASTExpr}(r.bindings)
            for x in w.nodes
                nm = _fresh!(taken, scope * replace("$(r.name)_node$(c)_$(x.S)", '.' => '_'), "_")
                b[x.param] = VarExpr(nm)
                declare(nm, x.ext)
            end
            at(def) = _ref_node(L, def, Dict{String, ASTExpr}(p => b[p] for p in _def!(L, def).params))
            for x in w.nodes
                push!(extra, EarthSciAST.Equation(b[x.param], at(x.def)))
            end
            repl[k] = at(w.def)
            if k in celled
                nm = _fresh!(taken, scope * replace("$(r.name)_value$(c)", '.' => '_'), "_")
                declare(nm, _ref_extents(L, _def!(L, r.name), r.bindings, ctx)[1])
                push!(extra, EarthSciAST.Equation(VarExpr(nm), repl[k]))
                cell[k] = VarExpr(nm)
            end
        end
        for (i, eq) in enumerate(equations)
            eq.lhs isa OpExpr && eq.lhs.op == "ic" && continue
            rhs = _replace_refs(eq.rhs, repl, cell)
            rhs === eq.rhs || (equations[i] = EarthSciAST.Equation(eq.lhs, rhs; _comment = eq._comment))
        end
        return SysView(
            variables, append!(equations, extra), index_sets, sv.domain, sv.data_sources, L, sv.parameters
        )
    end
end

# The stencil nodes of reference `r`, or `nothing` when it has none or cannot
# be a use node whatever its adjoint definitions (§9.1): no argument reads a
# column, or one that does is not a bare name at its parameter's extents.
function _stencil_use(L::RefLayer, r::OpExpr, ctx::Ctx, active, targets, wrt::Symbol)
    D = _def!(L, r.name)
    some = false
    for p in D.params
        b = r.bindings[p]
        isdisjoint(free_variables(b), active) && continue
        b isa VarExpr || return nothing
        (p in D.structural && !(p in D.value) && !(p in D.array)) && return nothing
        wrt == :forcing && b.name in targets && return nothing
        some = true
    end
    some || return nothing
    sk = _shapekey(L, D, r.bindings, ctx)
    _, org = _ref_extents(L, D, r.bindings, ctx)
    all(==(1), org) || return nothing
    return _sweep_def!(L, D, sk)
end

# The definition a use node is named after (§9.1): D for `D.swept@<shape>`.
_written_name(D::_DefInfo) = (D.derived && (m = match(r"^(.+)\.swept@", D.name)) !== nothing) ? String(m.captures[1]) : D.name

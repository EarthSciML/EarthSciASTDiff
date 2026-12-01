# Structure-only entries through a recurrence (esm-jacobian-spec.md §2.1):
# coalescing the pieces a composition left apart. Composed through a transfer
# (§4.5), one band of an inner definition split at its breakpoints (a
# spectral interval, a layer range) gives one composite per piece; where the
# composites read the same column cells, the pieces differ only in their
# `where` guards. Their points are the union of the guards' points, which is
# again a box when the pieces tile an interval: the bands are merged into it,
# exactly, never padded. Only interval conjuncts of integer-valued index
# expressions merge (adjacent integer intervals have no gap); conjuncts that
# hold everywhere (a clamp's own bounds) are dropped from a merged guard.

const _INF_LO = typemin(Int) ÷ 4
const _INF_HI = typemax(Int) ÷ 4

# The static range of an index expression: literals, and `min` / `max` of
# operands with known bounds; `(-∞, ∞)` for anything else.
function _static_range(e)
    e isa IntExpr && return (Int(e.value), Int(e.value))
    if e isa OpExpr && e.op in ("min", "max") && !isempty(e.args)
        rs = map(_static_range, e.args)
        f = e.op == "min" ? minimum : maximum
        return (f(first.(rs)), f(last.(rs)))
    end
    return (_INF_LO, _INF_HI)
end

# Whether conjunct `c` holds everywhere by the static range of its sides.
function _tautology(c)
    (c isa OpExpr && length(c.args) == 2 && c.op in ("<=", ">=", "<", ">")) || return false
    a, b = c.op in ("<=", "<") ? (c.args[1], c.args[2]) : (c.args[2], c.args[1])
    (la, ha), (lb, hb) = _static_range(a), _static_range(b)
    (ha >= _INF_HI || lb <= _INF_LO) && return false
    return c.op in ("<=", ">=") ? ha <= lb : ha < lb
end

# Whether index expression `e` takes only integer values: integer literals,
# the band's index names, `+ - *`, `min`, `max`, `abs`, `floor`, `ceil`, and
# operator references whose bodies are (their parameters bound to such).
function _int_valued(e, ints::Set{String}, L, seen = Set{String}())
    e isa IntExpr && return true
    e isa VarExpr && return e.name in ints
    e isa OpExpr || return false
    e.op in ("floor", "ceil") && return true
    if e.op in ("+", "-", "*", "neg", "min", "max", "abs")
        return all(x -> _int_valued(x, ints, L, seen), e.args)
    end
    if _is_ref(e) && L !== nothing
        e.name in seen && return false
        D = _def!(L, e.name)
        D.rank == 0 || return false
        B = something(e.bindings, Dict{String, ASTExpr}())
        ps = Set{String}(p for p in D.params if haskey(B, p) && _int_valued(B[p], ints, L, seen))
        return _int_valued(D.body, ps, L, union(seen, [e.name]))
    end
    return false
end

# A guard conjunct `e ⋈ c` with `c` an integer literal and `e` an
# integer-valued index expression, as `(e, lo, hi)`; `nothing` for another.
function _interval(c, ints, L)
    (c isa OpExpr && length(c.args) == 2 && c.op in ("<=", ">=", "<", ">", "==")) ||
        return nothing
    a, b = c.args
    if b isa IntExpr && !(a isa IntExpr)
        e, v, o = a, Int(b.value), c.op
    elseif a isa IntExpr && !(b isa IntExpr)
        # `v ⋈ e` read as `e ⋈' v`
        e, v = b, Int(a.value)
        o = Dict("<=" => ">=", ">=" => "<=", "<" => ">", ">" => "<", "==" => "==")[c.op]
    else
        return nothing
    end
    _int_valued(e, ints, L) || return nothing
    o == ">=" && return (e, v, _INF_HI)
    o == ">" && return (e, v + 1, _INF_HI)
    o == "<=" && return (e, _INF_LO, v)
    o == "<" && return (e, _INF_LO, v - 1)
    return (e, v, v)
end

mutable struct _GBox
    iv::Dict{String, Tuple{Int, Int}}
    members::Vector{Int}
end

# The bands of one merge group (one row equation, one column), with the
# pieces that differ only in their `where` coalesced (above). Unchanged, in
# order, when nothing merges; otherwise each merged box takes the place of
# its first piece.
function _coalesce_guards(bs::Vector{Band}, L)
    got = _coalesce_indexed(bs, L)
    return got === nothing ? bs : Band[b for (_, b) in got]
end

# `_coalesce_guards` for an entry list (a recurrence's rows, or the bands of
# `dV/dx`), each row and column a group of its own: the list as it was when
# nothing merges, else each merged box in the place of its first piece.
function _coalesce_entries(es::Vector{JacEntry}, L)
    groups = OrderedDict{Tuple{String, String}, Vector{Int}}()
    for (k, en) in enumerate(es)
        push!(get!(groups, (en.u, en.v), Int[]), k)
    end
    keep = Dict{Int, Band}()
    dropped = Set{Int}()
    touched = false
    for (_, ks) in groups
        got = _coalesce_indexed(Band[es[k].band for k in ks], L)
        got === nothing && continue
        touched = true
        alive = Set{Int}(ks[j] for (j, _) in got)
        union!(dropped, (k for k in ks if !(k in alive)))
        for (j, b) in got
            keep[ks[j]] = b
        end
    end
    touched || return es
    return JacEntry[
        JacEntry(en.u, en.v, get(keep, k, en.band)) for (k, en) in enumerate(es) if !(k in dropped)
    ]
end

# `_coalesce_guards` with each surviving band's position in `bs`; `nothing`
# when nothing merges.
function _coalesce_indexed(bs::Vector{Band}, L)
    length(bs) < 2 && return nothing
    fkey(b) = (b.rows, b.ridx, map(skey, b.cidx), b.contracted, b.join)
    groups = OrderedDict{Any, Vector{Int}}()
    for (k, b) in enumerate(bs)
        b.guard === nothing && continue
        push!(get!(groups, fkey(b), Int[]), k)
    end
    replace = Dict{Int, Band}()
    drop = Set{Int}()
    for (_, ks) in groups
        length(ks) < 2 && continue
        # each piece: its interval conjuncts by expression, the rest by key
        exprs = Dict{String, ASTExpr}()
        order = Dict{Int, Vector{String}}()       # interval keys, in order
        rest = Dict{Int, Vector{ASTExpr}}()
        classes = OrderedDict{Any, Vector{_GBox}}()
        for k in ks
            b = bs[k]
            ints = Set{String}(r for r in b.ridx if r isa String)
            union!(ints, first.(b.contracted))
            iv = Dict{String, Tuple{Int, Int}}()
            ord = String[]
            rs = ASTExpr[]
            for c in _conjuncts(b.guard)
                _tautology(c) && continue
                t = _interval(c, ints, L)
                if t === nothing
                    push!(rs, c)
                    continue
                end
                e, lo, hi = t
                ke = skey(e)
                exprs[ke] = e
                haskey(iv, ke) || push!(ord, ke)
                l0, h0 = get(iv, ke, (_INF_LO, _INF_HI))
                iv[ke] = (max(l0, lo), min(h0, hi))
            end
            order[k] = ord
            rest[k] = rs
            ck = (sort!(map(skey, rs)), sort!(collect(keys(iv))))
            push!(get!(classes, ck, _GBox[]), _GBox(iv, [k]))
        end
        for (ck, boxes) in classes
            dims = ck[2]
            changed = true
            while changed && length(boxes) > 1
                changed = false
                for d in dims
                    # boxes equal on every other dimension, swept along `d`
                    lines = OrderedDict{Any, Vector{_GBox}}()
                    for bx in boxes
                        push!(get!(lines, [bx.iv[x] for x in dims if x != d], _GBox[]), bx)
                    end
                    out = _GBox[]
                    for (_, line) in lines
                        sort!(line; by = bx -> (bx.iv[d]..., minimum(bx.members)))
                        cur = line[1]
                        for bx in line[2:end]
                            (lo, hi), (clo, chi) = bx.iv[d], cur.iv[d]
                            if lo <= chi + 1
                                cur.iv[d] = (clo, max(chi, hi))
                                append!(cur.members, bx.members)
                                changed = true
                            else
                                push!(out, cur)
                                cur = bx
                            end
                        end
                        push!(out, cur)
                    end
                    boxes = out
                end
            end
            for bx in boxes
                length(bx.members) < 2 && continue
                k0 = minimum(bx.members)
                cs = copy(rest[k0])
                for ke in order[k0]
                    lo, hi = bx.iv[ke]
                    e = exprs[ke]
                    if lo == hi
                        push!(cs, op("==", e, lit(lo)))
                    else
                        lo > _INF_LO && push!(cs, op(">=", e, lit(lo)))
                        hi < _INF_HI && push!(cs, op("<=", e, lit(hi)))
                    end
                end
                b0 = bs[k0]
                replace[k0] = Band(b0.rows, b0.ridx, b0.cidx, b0.coef, b0.contracted, _conj(cs), b0.join)
                for m in bx.members
                    m == k0 || push!(drop, m)
                end
            end
        end
    end
    isempty(replace) && return nothing
    return Tuple{Int, Band}[(k, get(replace, k, b)) for (k, b) in enumerate(bs) if !(k in drop)]
end

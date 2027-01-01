# The array-level band calculus: differentiate an array-valued RHS w.r.t. one
# variable, producing a list of structured bands.

"""
    Band

One structured block of `∂(rhs of the equation for u)/∂v`:

  - `rows::Vector{Tuple{Int,Int}}` — a rectangular region of `u`'s index
    space, per-dimension inclusive `(lo, hi)`. Empty for a scalar `u`.
  - `ridx::Vector{Union{String,Int}}` — per-dimension row index: a free index
    NAME ranging over `rows[k]`, or a constant Int for a singleton dimension.
  - `cidx::Vector{ASTExpr}` — `v`'s column index expressions, one per
    dimension of `v`, in terms of the row index names. Empty for scalar `v`.
  - `coef::Union{Nothing,ASTExpr}` — scalar ESM coefficient expression in
    terms of the row index names (plus parameters and other states);
    `nothing` for a structure-only band (`coefficients = false`,
    esm-jacobian-spec.md §2.1), which carries the pattern and no value.
  - `contracted::Vector{Tuple{String,Int,Int}}` — free CONTRACTED column
    dimensions `(name, lo, hi)`: when non-empty the band denotes, for every
    row cell AND every value of the contracted names over their inclusive
    ranges, an entry `J[row, cidx(row, contracted…)] += coef(row,
    contracted…)` — entries meeting at one column ACCUMULATE (this is how a
    `reduce: "+"` faq node's sum over a gathered column materializes).
    Empty for ordinary bands.
  - `guard::Union{Nothing,ASTExpr}` — an exact point predicate (the block's
    `where` field) over the row and contracted index names, literals and
    `const` gathers: a point contributes iff it holds. What a filtered faq
    node's non-rectangular window (`gk < gke`) leaves after its box is split
    at affine breakpoints; `nothing` for every rectangular band.

The band is the symbolic, portable analogue of the tree-walk's `_AccDesc`
state-read descriptors: `cidx` of the form `row ± const` is an affine stencil
offset, `cidx == ridx` is a diagonal (per-cell) coupling, and a `cidx`
referencing a contracted name is an indirect/contracted gather
(source–receptor matrices, regrid joins, `conn[]`-table stencils).
"""
struct Band
    rows::Vector{Tuple{Int, Int}}
    ridx::Vector{Union{String, Int}}
    cidx::Vector{ASTExpr}
    coef::Union{Nothing, ASTExpr}
    contracted::Vector{Tuple{String, Int, Int}}
    guard::Union{Nothing, ASTExpr}
    # The relational join of the faq node the band was read off (spec §3.5):
    # `nothing`, or `(clauses, ranges)` with the node's `join` clauses as
    # serialized and the range of each of the node's index names that is a
    # row or contracted name of the band (an `{"from": set}` range kept as
    # such, the join resolves its sides through it).
    join::Union{Nothing, Tuple{Vector{Any}, Vector{Pair{String, Any}}}}
end
Band(rows, ridx, cidx, coef) = Band(rows, ridx, cidx, coef, Tuple{String, Int, Int}[])
Band(rows, ridx, cidx, coef, contracted) = Band(rows, ridx, cidx, coef, contracted, nothing)
Band(rows, ridx, cidx, coef, contracted, guard) = Band(rows, ridx, cidx, coef, contracted, guard, nothing)

# A copy of `b` with some fields replaced; the guard travels unless replaced,
# so no rebuild can drop it silently.
_rebuild(
    b::Band; rows = b.rows, ridx = b.ridx, cidx = b.cidx, coef = b.coef,
    contracted = b.contracted, guard = b.guard, join = b.join
) = Band(rows, ridx, cidx, coef, contracted, guard, join)

# A JSON value as plain `Dict{String, Any}` / `Vector{Any}` / `String`
# (joins compare and hash by content whatever read them).
_plain(x) = x isa AbstractDict ? Dict{String, Any}(String(k) => _plain(v) for (k, v) in pairs(x)) :
    x isa AbstractVector ? Any[_plain(y) for y in x] :
    x isa AbstractString ? String(x) : x

# The index names a band's join reads (none without a join).
_join_names(b::Band) = b.join === nothing ? String[] : String[first(p) for p in b.join[2]]

# A join with its index names renamed by `m` (old => new name).
function _rename_join(j, m::AbstractDict)
    j === nothing && return nothing
    isempty(m) && return j
    ren(x) = x isa AbstractString ? String(get(m, String(x), x)) : x
    walk(x) = x isa AbstractDict ? Dict{String, Any}(String(k) => walk(v) for (k, v) in x) :
        x isa AbstractVector ? Any[walk(y) for y in x] : ren(x)
    return (Any[walk(c) for c in j[1]], Pair{String, Any}[String(get(m, k, k)) => v for (k, v) in j[2]])
end

# The joins of a band that passes through two joined sums (§3.5): every
# clause of both, which one product `faq` carries as a conjunction, and the
# range of each name either binds (a name both bind must have one range).
function _merge_joins(a, b)
    a === nothing && return b
    b === nothing && return a
    ranges = Dict{String, Any}()
    for (k, v) in Iterators.flatten((a[2], b[2]))
        old = get(ranges, k, nothing)
        # by content: a range spec's keys in any order (a Dict's serialized
        # order follows its hash layout)
        old === nothing || isequal(_plain(old), _plain(v)) || throw(
            BandError("two joins bind the index `$k` over different ranges")
        )
        ranges[k] = v
    end
    return (
        vcat(Any[c for c in a[1]], Any[c for c in b[1]]),
        Pair{String, Any}[k => ranges[k] for k in sort!(collect(keys(ranges)))],
    )
end

"""
Differentiation context: index-set sizes, array-variable shapes, parameter
names, the system's operator-reference layer (`refs`, `nothing` without
definitions) and the first index value of each array whose cells do not
start at 1 (`origins`: the placeholder of an array reference whose body is a
`faq` over a shifted range; operator_refs.jl), and the index-set names of each
array variable declared over named index sets (`axes`), by which an
elementwise observed read at a cell aligns its operands (esm-spec §4.3.4).
"""
struct Ctx
    index_sets::Dict{String, Int}
    shapes::Dict{String, Vector{Int}}
    params::Set{String}
    refs::Any
    origins::Dict{String, Vector{Int}}
    axes::Dict{String, Vector{String}}
end
Ctx(index_sets, shapes, params) = Ctx(index_sets, shapes, params, nothing)
Ctx(index_sets, shapes, params, refs) =
    Ctx(index_sets, shapes, params, refs, Dict{String, Vector{Int}}())
Ctx(index_sets, shapes, params, refs, origins) =
    Ctx(index_sets, shapes, params, refs, origins, Dict{String, Vector{String}}())
is_array(ctx::Ctx, name) = haskey(ctx.shapes, name)

"""
    BandError(msg)

An expression has a form the band calculus cannot differentiate (for example a
filtered `faq` node or a non-`"+"` semiring).
"""
struct BandError <: Exception
    msg::String
end
Base.showerror(io::IO, e::BandError) = print(io, "BandError: ", e.msg)

function _range_of(r, ctx::Ctx)::Tuple{Int, Int}
    if r isa IndexSetRef
        return (1, _set_size(r.from, ctx))
    elseif r isa AbstractVector
        return (_region_bound(r[1]), _region_bound(r[end]))
    elseif r isa AbstractDict
        return (1, _set_size(String(r["from"]), ctx))
    end
    throw(BandError("unsupported range spec $r"))
end

_set_size(name, ctx::Ctx)::Int = haskey(ctx.index_sets, name) ? ctx.index_sets[name] :
    throw(BandError("range over undeclared index set `$name`"))

# All distinct sites of `v` inside a scalar body: the bare VarExpr and every
# `index(v, …)` node, keyed by canonical JSON. A `faq` node's `args` is its
# operand list (esm-spec §4.3.1), a serializer's copy of the arrays its `expr`
# reads: it reads nothing itself, so it holds no site (spec §3.5). Walking it
# would see each listed array as a whole-array reference.
function sites_of(e::ASTExpr, v::String, acc = Dict{String, Site}())
    if e isa VarExpr && e.name == v
        s = Site(e); acc[s.key] = s
    elseif e isa OpExpr && e.op == "index" && e.args[1] isa VarExpr && e.args[1].name == v
        s = Site(e); acc[s.key] = s
    elseif e isa OpExpr && e.op == "faq" && !isempty(e.args)
        sites_of(EarthSciAST.reconstruct(e; args = ASTExpr[]), v, acc)
    elseif e isa OpExpr
        map_children(x -> (sites_of(x, v, acc); x), e)
    end
    return acc
end

# For each site of `v` under a scalar `faq` sum nested in a body (where a
# contracting observed's sum survives inlining), the indices the sums
# ENCLOSING that site bind: name → range spec. Position-aware, so a sum
# elsewhere in the body binding the same name does not affect a site outside
# it. `:ambiguous` marks a name whose free occurrence in the site's
# derivative could mean two indices — also bound by the band's own row or
# contraction indices (`outer`), bound twice on the way down, or bound over
# different ranges at different occurrences of the site — which
# `_lift_nested` refuses if the column reads it. The inliner renames apart
# every such shadowing it produces, so this fires only on a hand-written
# shadowing sum. Each site under a sum also keeps the filters of the sums
# around it (`filters`): the same list at every such occurrence, or `:mixed`
# — compared by structural id (`fids`, one `StructIndex` per walk), so an
# occurrence costs no re-serialization of its filters.
struct _Nested
    ranges::Dict{String, Dict{String, Any}}
    filters::Dict{String, Any}            # site key → Vector{ASTExpr} | :mixed
    fids::Dict{String, Vector{Int}}       # site key → sid of each filter
    ix::StructIndex
end

# Two range specs that say the same thing: an `IndexSetRef` compares by
# identity in its fields, so two sums over the same index set written twice
# compare by value here.
_same_range(a, b) = a == b || (
    typeof(a) == typeof(b) && !(a isa AbstractString) &&
        all(f -> getfield(a, f) == getfield(b, f), fieldnames(typeof(a)))
)

function _nested_sums(e::ASTExpr, v::String, outer)
    acc = _Nested(
        Dict{String, Dict{String, Any}}(), Dict{String, Any}(),
        Dict{String, Vector{Int}}(), StructIndex()
    )
    _nested_sums!(acc, e, v, Set{String}(outer), Pair{String, Any}[], ASTExpr[], Int[])
    return acc
end

function _nested_sums!(
        acc::_Nested, e::ASTExpr, v::String, outer::Set{String}, stack, fstack, fids
    )
    if (e isa VarExpr && e.name == v) || (
            e isa OpExpr && e.op == "index" &&
                e.args[1] isa VarExpr && e.args[1].name == v
        )
        isempty(stack) && return
        key = Site(e).key
        f = get(acc.filters, key, nothing)
        if f === nothing
            acc.filters[key] = copy(fstack)
            acc.fids[key] = copy(fids)
        elseif f !== :mixed && acc.fids[key] != fids
            acc.filters[key] = :mixed
        end
        d = get!(() -> Dict{String, Any}(), acc.ranges, key)
        seen = Set{String}()
        for (n, r) in stack
            d[n] = n in outer || n in seen || (haskey(d, n) && !_same_range(d[n], r)) ? :ambiguous : r
            push!(seen, n)
        end
        return
    end
    e isa OpExpr || return
    pushed = 0
    filtered = false
    if e.op == "faq" && isempty(something(e.output_idx, Any[])) && e.ranges !== nothing
        for (n, r) in e.ranges
            push!(stack, String(n) => r)
            pushed += 1
        end
        e.filter === nothing || (
            push!(fstack, e.filter); push!(fids, sid(acc.ix, e.filter)); filtered = true
        )
    end
    map_children(x -> (_nested_sums!(acc, x, v, outer, stack, fstack, fids); x), e)
    for _ in 1:pushed
        pop!(stack)
    end
    filtered && (pop!(fstack); pop!(fids))
    return
end

# Substitution that does not descend into a faq node for the names it binds.
function _subst_free(e::ASTExpr, m::Dict{String, ASTExpr})::ASTExpr
    e isa VarExpr && return get(m, e.name, e)
    e isa OpExpr || return e
    if e.op == "faq"
        bound = _binders(e)
        if any(n -> haskey(m, n), bound)
            m = Dict{String, ASTExpr}(k => v for (k, v) in m if !(k in bound))
            isempty(m) && return e
        end
    end
    return map_children(x -> _subst_free(x, m), e)
end

# A site under a nested sum whose column reads the sum's index (`u[i,k]` in
# Σ_k u[i,k]): `dscalar` leaves k free in the derivative (`_dsum`), and here
# it becomes a CONTRACTED column dimension of the band — entries for every k
# accumulating on their columns, exactly as for a contracted index of the
# enclosing faq. It is renamed apart in `cidx` and in the FREE occurrences of
# the coefficient, because the coefficient may still carry the sum itself
# (the chain rule through f(Σ_k …)) binding the same name, and assembly
# substitutes contracted values without regard to binders. The sums'
# index-only filter conjuncts over a lifted name become the band's guard
# (`_nested_guard`). `nested` is `_nested_sums` of `body`, and `taken` a
# lazily filled cache of its names; both are per body, not per site.
function _lift_nested(
        nested::_Nested, s::Site, body::ASTExpr, cidx::Vector{ASTExpr},
        coef::ASTExpr, ctx::Ctx, outer, taken
    )
    none = Tuple{String, Int, Int}[]
    d = get(nested.ranges, s.key, nothing)
    d === nothing && return cidx, coef, none, nothing
    read = Set{String}()
    for c in cidx
        union!(read, free_variables(c))
    end
    names = sort!([n for n in keys(d) if n in read])
    isempty(names) && return cidx, coef, none, nothing
    taken[] === nothing && (taken[] = _all_names!(Set{String}(String.(outer)), body))
    ren = Dict{String, ASTExpr}(); extra = Tuple{String, Int, Int}[]
    for n in names
        d[n] === :ambiguous && throw(
            BandError(
                "a column reads `$n`, which the sums around it bind ambiguously " *
                    "(shadowing an enclosing index, or over two different ranges)"
            )
        )
        f = n * "_j"
        while f in taken[] || any(x -> x.name == f, values(ren))
            f *= "_j"
        end
        ren[n] = VarExpr(f)
        push!(extra, (f, _range_of(d[n], ctx)...))
    end
    guard = _nested_guard(get(nested.filters, s.key, :mixed), d, names, outer, ren)
    return ASTExpr[substitute(c, ren) for c in cidx], _subst_free(coef, ren), extra, guard
end

# The index-only conjuncts of the filters around a site that read a lifted
# name — and no name a sum around it still binds — renamed like the column:
# the band's guard. The coefficient keeps them too (as the remaining sum's
# filter, or as an `ifelse` once every bound name is lifted), so the guard
# only makes the pattern exact; a site under different filters at different
# occurrences gets none.
function _nested_guard(filters, d, lifted, outer, ren)
    filters === :mixed && return nothing
    ok = union(Set{String}(String.(outer)), lifted)
    gs = ASTExpr[]
    for f in filters, c in _conjuncts(f)
        fv = free_variables(c)
        any(in(fv), lifted) || continue
        issubset(fv, ok) || continue
        any(n -> haskey(d, n) && !(n in lifted), fv) && continue
        push!(gs, substitute(c, ren))
    end
    return _conj(gs)
end

"Sites of `v` in `e`, in deterministic (sorted canonical-key) order."
function sorted_sites(e::ASTExpr, v::String)
    d = sites_of(e, v)
    return [d[k] for k in sort!(collect(keys(d)))]
end

"Does an expression have array shape (vs scalar) in this context?"
function is_array_expr(e::ASTExpr, ctx::Ctx)::Bool
    e isa VarExpr && return is_array(ctx, e.name)
    e isa OpExpr || return false
    # `arrayop` is deliberately absent: it was REMOVED at esm 0.8.0 and is not
    # a deprecated alias, so EarthSciAST's parser rejects it by name
    # (`[E_REMOVED_OP]`) and no tree reaching here can carry it. `faq` is the
    # unified query node; its old spelling `aggregate` was removed the same
    # way at esm 2.0.0.
    e.op in (
        "faq", "makearray", "broadcast",
        "reshape", "transpose", "concat",
    ) && return true
    e.op == "index" && return false
    if _is_ref(e)
        D = _def!(_layer(), e.name)
        # a scalar definition that reads an array by value applies elementwise
        # (esm-spec §9.6.11)
        return D.rank > 0 || any(b -> is_array_expr(b, ctx), _value_args(e, D))
    end
    return any(x -> is_array_expr(x, ctx), e.args)
end

"""
    bands(rhs, v, ctx; shape_u = Int[], coefficients = true) -> Vector{Band}

Differentiate the RHS of an equation for a variable of shape `shape_u`
(`Int[]` for scalar) with respect to variable `v`. `rhs` must already be
inlined ([`inline_observed`](@ref)).

With `coefficients = false` the bands are structure-only
(esm-jacobian-spec.md §2.1): regions are clipped and sites found as in the
full mode, but no derivative is taken, every band's `coef` is `nothing`, and
none is dropped for a coefficient that would simplify to zero.
"""
function bands(
        rhs::ASTExpr, v::String, ctx::Ctx; shape_u::Vector{Int} = Int[],
        coefficients::Bool = true
    )::Vector{Band}
    out = _bands(rhs, v, ctx, shape_u, coefficients)
    coefficients && return out
    return Band[_rebuild(b; coef = nothing) for b in out]
end

# In the structure-only mode (`co = false`) the calculus runs on the literal
# placeholder `_ONE` instead of each derivative: everything that builds a
# band's structural fields is unchanged (clipping, sites, nested-sum and
# one-hot lifting), and `bands` drops the placeholder before returning.
const _ONE = IntExpr(1)

# A site's derivative and whether it may be nonzero. The structure-only mode
# takes no derivative, but refuses what the full mode refuses: `drule_check`
# throws the `DerivativeRuleError` `dscalar` would, and says whether the
# derivative is a literal 0 (on which the full mode skips its window check).
function _site_deriv(co::Bool, e::ASTExpr, s::Site, occ::_OccIndex)
    sc = _SiteScan(occ, s)
    co || return _ONE, drule_check(e, s, sc)
    d = dscalar(e, s, sc)
    return d, !iszero_lit(d)
end

function _bands(rhs::ASTExpr, v::String, ctx::Ctx, shape_u::Vector{Int}, co::Bool)
    out = Band[]
    if isempty(shape_u)
        nested = _nested_sums(rhs, v, String[])
        taken = Ref{Union{Nothing, Set{String}}}(nothing)
        occ = _OccIndex(v)
        for s in sorted_sites(rhs, v)
            cidx = s.expr isa VarExpr ? ASTExpr[] : ASTExpr[s.expr.args[2:end]...]
            cidx, d, extra, g = _lift_nested(
                nested, s, rhs, cidx, _site_deriv(co, rhs, s, occ)[1],
                ctx, String[], taken
            )
            coef = co ? _simp(d) : _ONE
            iszero_lit(coef) && continue
            _push_band!(out, Tuple{Int, Int}[], Union{String, Int}[], cidx, coef, extra, g, v, ctx)
        end
        return out
    end
    _bands_array!(out, rhs, v, ctx, shape_u, ASTExpr[lit(1)], co)
    return out
end

# Push one band, its value-reading column dimensions made one-hot first.
function _push_band!(out, rows, ridx, cidx, coef, contracted, guard, v::String, ctx::Ctx; join = nothing)
    ridx = collect(Union{String, Int}, ridx)
    cidx, coef, contracted = _one_hot(cidx, coef, contracted, ridx, v, ctx)
    push!(out, Band(collect(Tuple{Int, Int}, rows), ridx, cidx, coef, contracted, guard, join))
    return
end

# The join a band read off faq node `e` carries (spec §3.5): its clauses and
# the range of each of its index names, as serialized; `nothing` without a
# join.
function _node_join(e::OpExpr)
    e.join === nothing && return nothing
    d = EarthSciAST.serialize_expression(e)
    rs = d["ranges"]
    return (
        Any[_plain(c) for c in d["join"]],
        Pair{String, Any}[String(n) => _plain(rs[n]) for n in sort!(collect(String, keys(rs)))],
    )
end

# Emit one band per site of a scalar-valued expression broadcast over `rows`,
# statically clipping decidable region guards first (clip.jl) so membership
# `ifelse` never reaches the coefficients and the pattern is per-subrange
# exact.
function _scalar_bands!(out, e::ASTExpr, v::String, ctx::Ctx, rows, ridx, scale, co::Bool)
    outer = String[r for r in ridx if r isa String]
    occ = _OccIndex(v)                 # one occurrence index for every region
    sm = _SimpMemo()
    regions = clip_summands(e, ridx, rows)
    length(regions) > 1 && _scope!(occ, e)
    # Each region is released once done (`_end_region!`, and popped so the
    # list does not keep every rebuilt body alive).
    reverse!(regions)
    while !isempty(regions)
        rows2, body = pop!(regions)
        _scalar_region!(out, body, rows2, v, ctx, ridx, outer, scale, co, occ, sm)
        _end_region!(occ, body, sm)
    end
    return
end

function _scalar_region!(out, body, rows2, v, ctx, ridx, outer, scale, co, occ, sm)
    nested = _nested_sums(body, v, outer)
    taken = Ref{Union{Nothing, Set{String}}}(nothing)
    for s in sorted_sites(body, v)
        cidx = s.expr isa VarExpr ? ASTExpr[] : ASTExpr[s.expr.args[2:end]...]
        cidx, d, extra, g = _lift_nested(
            nested, s, body, cidx, _site_deriv(co, body, s, occ)[1],
            ctx, outer, taken
        )
        coef = co ? _simp(mul(d, scale...), sm) : _ONE
        iszero_lit(coef) && continue
        _push_band!(out, rows2, ridx, cidx, coef, extra, g, v, ctx)
    end
    return
end

# `scale` accumulates elementwise scalar multipliers from enclosing `*`, `-`,
# `/`, and `neg` nodes on the way down to array leaves.
function _bands_array!(
        out, e::ASTExpr, v::String, ctx::Ctx, shape_u, scale::Vector{ASTExpr}, co::Bool
    )
    if e isa VarExpr
        e.name == v || return out
        is_array(ctx, v) || return _broadcast_bands!(out, e, v, ctx, shape_u, scale, co)
        names = ["_r$k" for k in 1:length(shape_u)]           # identity band
        org = get(ctx.origins, v, nothing)
        push!(
            out, Band(
                org === nothing ? [(1, n) for n in shape_u] :
                    [(o, o + n - 1) for (o, n) in zip(org, shape_u)],
                Union{String, Int}[names...],
                ASTExpr[VarExpr(n) for n in names], co ? mul(scale...) : _ONE
            )
        )
        return out
    end
    e isa OpExpr || return out
    o = e.op
    if o == "+"
        for x in e.args
            _bands_array!(out, x, v, ctx, shape_u, scale, co)
        end
    elseif o == "-" && length(e.args) == 1
        _bands_array!(out, e.args[1], v, ctx, shape_u, vcat(scale, [lit(-1)]), co)
    elseif o == "-"
        _bands_array!(out, e.args[1], v, ctx, shape_u, scale, co)
        _bands_array!(out, e.args[2], v, ctx, shape_u, vcat(scale, [lit(-1)]), co)
    elseif o == "neg"
        _bands_array!(out, e.args[1], v, ctx, shape_u, vcat(scale, [lit(-1)]), co)
    elseif o == "*"
        arr = [x for x in e.args if is_array_expr(x, ctx)]
        isempty(arr) && return _broadcast_bands!(out, e, v, ctx, shape_u, scale, co)
        if length(arr) == 1
            sc = [x for x in e.args if !is_array_expr(x, ctx)]
            if !any(x -> occurs_var(x, v), sc)
                return _bands_array!(out, arr[1], v, ctx, shape_u, vcat(scale, sc), co)
            end
        end
        return _bands_array!(out, _cells(e, ctx, shape_u, scale), v, ctx, shape_u, scale, co)
    elseif o == "/" && !is_array_expr(e.args[2], ctx) && !occurs_var(e.args[2], v)
        _bands_array!(
            out, e.args[1], v, ctx, shape_u,
            vcat(scale, [op("/", lit(1), e.args[2])]), co
        )
    elseif o == "makearray"
        _bands_makearray!(out, e, v, ctx, scale, co)
    elseif o == "faq"
        _bands_faq!(out, e, v, ctx, shape_u, scale, co)
    elseif o == "index"
        # A scalar read of some array in an array-level position: a broadcast.
        names = ["_r$k" for k in 1:length(shape_u)]
        _scalar_bands!(out, e, v, ctx, [(1, n) for n in shape_u], names, scale, co)
    elseif o == "ifelse" && length(e.args) == 3 && is_array_expr(e, ctx) &&
            !is_array_expr(e.args[1], ctx) && !_pushable(e, ctx)
        _bands_ifelse!(out, e, v, ctx, shape_u, scale, co)
    else
        if is_array_expr(e, ctx)
            # Generic elementwise op over whole arrays (exp(c), c^2, ifelse):
            # push the index inward, then recurse as a faq node.
            _bands_array!(out, _cells(e, ctx, shape_u, scale), v, ctx, shape_u, scale, co)
        else
            # Scalar expression broadcast over u's shape.
            names = ["_r$k" for k in 1:length(shape_u)]
            _scalar_bands!(out, e, v, ctx, [(1, n) for n in shape_u], names, scale, co)
        end
    end
    return out
end

# A scalar term `e` of an array-level expression, the same value in every
# cell (spec §3.5): each of its sites is one band over the whole of `shape_u`
# whose column reads no row index, a scalar's `cidx` being empty.
function _broadcast_bands!(out, e::ASTExpr, v::String, ctx::Ctx, shape_u, scale, co::Bool)
    _scalar_bands!(out, e, v, ctx, [(1, n) for n in shape_u], _cell_names(e, shape_u, scale), scale, co)
    return out
end

# The elementwise array expression `e` read per cell: the `faq` over the row
# variable's cells (`_r1…`) of `e` with the index pushed inward.
function _cells(e::ASTExpr, ctx::Ctx, shape_u, scale)
    names = _cell_names(e, shape_u, scale)
    idx = ASTExpr[VarExpr(n) for n in names]
    return _cell_faq(_push_index(e, idx, ctx), names, shape_u)
end

# These indices bind both the cell expression and its eventual coefficient.
function _cell_names(e, shape_u, scale = ())
    taken = _all_names!(Set{String}(), e)
    for x in scale
        _all_names!(taken, x)
    end
    names = String[]
    for k in eachindex(shape_u)
        n = "_r$k"
        while n in taken
            n *= "_"
        end
        push!(names, n)
    end
    return names
end

_cell_faq(body, names, shape_u) = OpExpr(
    "faq", ASTExpr[];
    output_idx = Any[names...], expr_body = body,
    ranges = Dict{String, Any}(n => Any[1, shape_u[k]] for (k, n) in enumerate(names))
)

# An array-level `ifelse(c, a, b)` with a scalar condition (spec §3.5) that
# cannot be read per cell (a branch holds a `makearray` or `faq`, which no
# index can be pushed into). It selects a whole array, so each branch bands
# as itself: at array level, or per cell (`_cells`) where the array-level
# calculus refuses an elementwise branch, or broadcast where the branch
# is a scalar. Each of its bands is gated by
# the condition, as the scalar rule `ifelse(c, d[a], d[b])` (§3.2) gates it:
# `ifelse(c, coef, 0)` for `a`'s, `ifelse(c, 0, coef)` for `b`'s. The pattern
# is the union of the branches (§2). The condition carries no derivative; its
# reads are structural, so they band as the sites of `ifelse(c, 0, 0)`
# broadcast over the rows: a band in the structure-only mode, a zero dropped
# in the full one.
function _bands_ifelse!(out, e::OpExpr, v::String, ctx::Ctx, shape_u, scale, co::Bool)
    c = e.args[1]
    rows = [(1, n) for n in shape_u]
    names = ["_r$k" for k in 1:length(shape_u)]
    for (k, x) in ((2, e.args[2]), (3, e.args[3]))
        sub = Band[]
        if !is_array_expr(x, ctx)
            _scalar_bands!(sub, x, v, ctx, rows, names, scale, co)
        elseif _pushable(x, ctx)
            try
                _bands_array!(sub, x, v, ctx, shape_u, scale, co)
            catch err
                err isa BandError || rethrow()
                empty!(sub)
                _bands_array!(sub, _cells(x, ctx, shape_u, (scale..., c)), v, ctx, shape_u, scale, co)
            end
        else
            _bands_array!(sub, x, v, ctx, shape_u, scale, co)
        end
        for b in sub
            if co
                coef = _simp(k == 2 ? op("ifelse", c, b.coef, lit(0)) : op("ifelse", c, lit(0), b.coef))
                iszero_lit(coef) && continue
                b = _rebuild(b; coef = coef)
            end
            push!(out, b)
        end
    end
    if occurs_var(c, v)
        _scalar_bands!(out, op("ifelse", c, lit(0), lit(0)), v, ctx, rows, names, scale, co)
    end
    return out
end

# A faq node at array level. Each site of its body differentiates as a term
# of the node's reduction over its window (reductions.jl): the derivative is
# weighted per term (`_window_weight`), and the filter's index-only conjuncts
# split the band box (`_split_guard`) while its value-dependent conjuncts
# gate the coefficient. Per box piece, a site whose column reads no
# contracted name yields one band whose coefficient sums the weighted
# derivative over the piece's contraction (filtered by the residual guard's
# contracted conjuncts; its row-only conjuncts guard the band); a gathered
# column yields a band with contracted dimensions and the whole residual
# guard.
function _bands_faq!(out, e::OpExpr, v::String, ctx::Ctx, shape_u, scale, co::Bool)
    eoidx = something(e.output_idx, Any[])
    if isempty(eoidx) && !isempty(shape_u)
        # a scalar sum, the same value in every cell: its bands on every row
        sub = Band[]
        _bands_faq_named!(sub, e, String[], v, ctx, Int[], scale, co)
        names = Union{String, Int}[_cell_names(e, shape_u, scale)...]
        append!(out, Band[_rebuild(b; rows = [(1, n) for n in shape_u], ridx = names) for b in sub])
        return
    end
    single = _singleton_dims(eoidx)
    any(single) || return _bands_faq_named!(
        out, e, String[String(x) for x in eoidx], v, ctx, shape_u, scale, co
    )
    # A singleton `1` entry (esm-spec §4.3.1) is a dimension of extent one
    # that no index names: the body is the same at its one position. The
    # bands are those of the named dimensions, each pinned to row 1 on every
    # singleton dimension.
    named = String[String(x) for (x, s) in zip(eoidx, single) if !s]
    sub = Band[]
    _bands_faq_named!(sub, e, named, v, ctx, [n for (n, s) in zip(shape_u, single) if !s], scale, co)
    for b in sub
        rows = Tuple{Int, Int}[]; ridx = Union{String, Int}[]; k = 0
        for s in single
            if s
                push!(rows, (1, 1)); push!(ridx, 1)
            else
                k += 1
                push!(rows, b.rows[k]); push!(ridx, b.ridx[k])
            end
        end
        push!(out, Band(rows, ridx, b.cidx, b.coef, b.contracted, b.guard, b.join))
    end
    return
end

# Which `output_idx` entries are the singleton literal `1` (esm-spec §4.3.1:
# an entry is an index name or that literal). Any other literal is not a
# dimension.
function _singleton_dims(oidx)::Vector{Bool}
    return Bool[_is_singleton(x) for x in oidx]
end

function _is_singleton(x)::Bool
    x isa AbstractString && return false
    x isa Integer && x == 1 && return true
    throw(
        BandError(
            "faq output_idx literal `$x`: the only literal entry is the singleton `1` (esm-spec §4.3.1)"
        )
    )
end

# `_bands_faq!` over the node's named output indices `oidx` (every entry of
# its `output_idx` but the singletons), `shape_u` their extents.
function _bands_faq_named!(out, e::OpExpr, oidx::Vector{String}, v::String, ctx::Ctx, shape_u, scale, co::Bool)
    red = _reduce_op(e, BandError)
    ranges = e.ranges === nothing ? Dict{String, Any}() : e.ranges
    cnames = sort!([String(n) for n in keys(ranges) if !(String(n) in oidx)])
    crange0 = Tuple{String, Int, Int}[
        (n, _range_of(ranges[n], ctx)...) for n in cnames
    ]
    rows0 = Tuple{Int, Int}[]
    for (k, n) in enumerate(oidx)
        push!(rows0, haskey(ranges, n) ? _range_of(ranges[n], ctx) : (1, shape_u[k]))
    end
    outer = vcat(oidx, cnames)
    gidx = ASTExpr[]; gval = ASTExpr[]
    e.filter === nothing || for c in _conjuncts(e.filter)
        push!(_index_only(c, outer) ? gidx : gval, c)
    end
    pieces = if isempty(gidx)
        [(rows0, crange0, nothing)]
    else
        no = length(oidx)
        box = vcat(rows0, Tuple{Int, Int}[(lo, hi) for (_, lo, hi) in crange0])
        [
            (
                cell[1:no],
                Tuple{String, Int, Int}[(n, cell[no + k]...) for (k, n) in enumerate(cnames)],
                g,
            ) for (cell, g) in _split_guard(_conj(gidx), outer, box)
        ]
    end
    vfilt = _conj(gval)
    body = e.expr_body
    occ = _OccIndex(v)                 # one occurrence index for every region
    sm = _SimpMemo()
    scoped = false
    # Each summand group clips on its own axes (`clip_summands`) when the
    # bands are linear in the body: a `+` window, or no contraction.
    # The plan (breakpoints, summands) is the body's, shared by every piece.
    plan = _SummandPlan(body, oidx; split = red == "+" || isempty(cnames))
    for (rows_p, crange, guard) in pieces
        regions = clip_summands(plan, oidx, rows_p)
        # Each region is released once done (`_end_region!`, and popped so
        # the list does not keep every rebuilt body alive).
        if !scoped && (length(regions) > 1 || length(pieces) > 1)
            _scope!(occ, body)
            scoped = true
        end
        reverse!(regions)
        while !isempty(regions)
            rows2, body2 = pop!(regions)
            _faq_region!(
                out, e, body2, rows2, crange, guard, v, ctx, oidx, outer, cnames,
                red, vfilt, scale, co, occ, sm
            )
            _end_region!(occ, body2, sm)
        end
    end
    return
end

function _faq_region!(
        out, e, body2, rows2, crange, guard, v, ctx, oidx, outer, cnames, red, vfilt,
        scale, co, occ, sm
    )
    nested = _nested_sums(body2, v, outer)
    taken = Ref{Union{Nothing, Set{String}}}(nothing)
    for s in sorted_sites(body2, v)
        if s.expr isa VarExpr && is_array(ctx, v)
            dead = _dead_bare_binding(body2, v)
            dead === nothing &&
                throw(BandError("whole-array reference to `$v` inside a faq body"))
            throw(BandError(_dead_binding_message(v, dead...)))
        end
        cidx = s.expr isa VarExpr ? ASTExpr[] : ASTExpr[s.expr.args[2:end]...]
        d0, nz = _site_deriv(co, body2, s, occ)
        cidx, d, extra, g = _lift_nested(nested, s, body2, cidx, d0, ctx, outer, taken)
        if co
            d = _window_weight(red, e, cnames, d, BandError)
            vfilt === nothing || iszero_lit(d) || (d = op("ifelse", vfilt, d, lit(0)))
        elseif nz
            _check_window(red, cnames, BandError)   # what `_window_weight` refuses
        end
        jn = _node_join(e)
        if isempty(crange)
            coef = co ? _simp(mul(d, scale...), sm) : _ONE
            iszero_lit(coef) && continue
            _push_band!(out, rows2, oidx, cidx, coef, extra, _conj(guard, g), v, ctx; join = jn)
        elseif jn === nothing && !any(
                n -> any(c -> n in free_variables(c), cidx),
                first.(crange)
            )
            # The column is independent of every contracted index: a
            # plain band whose coefficient is the (scalar) `reduce: "+"`
            # of the site derivative over the contraction. A guard
            # conjunct reading a contracted name — the piece's own, or a
            # nested sum's filter tied to it (`Σ_k Σ_{j≤k}`) — is no
            # condition on the band's point: it filters that sum.
            gc = ASTExpr[]; gr = ASTExpr[]
            gg = _conj(guard, g)
            gg === nothing || for c in _conjuncts(gg)
                push!(any(n -> n in cnames, free_variables(c)) ? gc : gr, c)
            end
            coef = if co
                red_sum = OpExpr(
                    "faq", ASTExpr[];
                    output_idx = Any[], reduce = "+", expr_body = d,
                    ranges = Dict{String, Any}(
                        n => Any[lo, hi] for (n, lo, hi) in crange
                    ),
                    filter = _conj(gc)
                )
                _simp(mul(red_sum, scale...), sm)
            else
                _ONE
            end
            iszero_lit(coef) && continue
            _push_band!(out, rows2, oidx, cidx, coef, extra, _conj(gr), v, ctx)
        else
            # A gathered column (`u[j]`, `u[i+k]`, `u[conn[i,k]]`): a band
            # with free contracted column dimensions; entries landing on
            # one column accumulate at assembly. A joined node always takes
            # this form: its join reads every contracted name (§3.5).
            coef = co ? _simp(mul(d, scale...), sm) : _ONE
            iszero_lit(coef) && continue
            _push_band!(out, rows2, oidx, cidx, coef, vcat(crange, extra), _conj(guard, g), v, ctx; join = jn)
        end
    end
    return
end

# Keep the original box along a joined row name: the join resolves its
# axis against the entire index set. Restrict that axis with a row guard.
function _push_visible!(out, b::Band, visible, region)
    if length(visible) == 1 && only(visible) == region
        push!(out, b)
        return
    end
    joined = _join_names(b)
    for box in visible
        rows = _box_intersection(b.rows, box)
        rows === nothing && continue
        conds = ASTExpr[]
        for (d, r) in enumerate(b.ridx)
            r isa String && r in joined || continue
            lo, hi = rows[d]
            a, z = b.rows[d]
            a < lo && push!(conds, op(">=", VarExpr(r), lit(lo)))
            hi < z && push!(conds, op("<=", VarExpr(r), lit(hi)))
            rows[d] = (a, z)
        end
        push!(out, _rebuild(b; rows = rows, guard = _conj(b.guard, _conj(conds))))
    end
    return
end

# Scalar scales preserve their sole array operand's layout, including the
# origin of each faq axis.
function _makearray_value_frame(val, ctx)
    while true
        k = _scaled_array_arg(val, x -> is_array_expr(x, ctx))
        k === nothing && return val
        val = val.args[k]
    end
    return
end

# Widest operand read at the cell of an elementwise application.
function _operand_rank(e, ctx)
    e isa VarExpr && return length(get(ctx.shapes, e.name, ()))
    e isa OpExpr || return 0
    e.op == "index" && return 0
    e.op == "faq" && return length(something(e.output_idx, ()))
    args = _is_ref(e) ? _value_args(e, _def!(_layer(), e.name)) : e.args
    return maximum(a -> _operand_rank(a, ctx), args; init = 0)
end

function _bands_makearray!(out, e::OpExpr, v::String, ctx::Ctx, scale, co::Bool)
    boxes = [Tuple{Int, Int}[(_region_bound(r[1]), _region_bound(r[2])) for r in region] for region in e.regions]
    for (rows, val, visible) in zip(boxes, e.values, _visible_regions(boxes))
        isempty(visible) && continue
        nonsing = [k for (k, (lo, hi)) in enumerate(rows) if hi > lo]
        if is_array_expr(val, ctx)
            sub = Band[]
            # A FULL-RANK value spans every region dim, singleton dims
            # included; a reduced-rank one only the non-singleton dims. The
            # rank is a faq node's output arity, a makearray's region arity,
            # or an array variable's declared rank (the inliner's
            # `_value_rank` reads it the same way).
            frame = _makearray_value_frame(val, ctx)
            val_rank = if frame isa OpExpr && frame.op == "faq"
                length(something(frame.output_idx, Any[]))
            elseif frame isa OpExpr && frame.op == "makearray" &&
                    frame.regions !== nothing && !isempty(frame.regions)
                length(frame.regions[1])
            elseif frame isa VarExpr && haskey(ctx.shapes, frame.name)
                length(ctx.shapes[frame.name])
            elseif _is_ref(frame) && _def!(_layer(), frame.name).rank > 0
                _def!(_layer(), frame.name).rank
            else
                nothing
            end
            val_fullrank = val_rank == length(rows)
            sub_shape = val_fullrank ?
                [hi - lo + 1 for (lo, hi) in rows] :
                [rows[k][2] - rows[k][1] + 1 for k in nonsing]
            _bands_array!(sub, val, v, ctx, sub_shape, scale, co)
            # The value's bands are in the value's OWN index values (an
            # faq node ranging i ∈ [olo, ohi] fills region positions
            # lo..lo+(ohi−olo)); shift each dim by (lo − origin), where the
            # ORIGIN is the value range's start — NOT the band's own row
            # start, which for a region-clipped sub-band (clip.jl) sits past
            # the origin. Singletons are pinned.
            origins = if frame isa OpExpr && frame.op == "faq" && val_rank > 0
                vr = frame.ranges === nothing ? Dict{String, Any}() : frame.ranges
                Int[
                    n isa AbstractString && haskey(vr, n) ? _range_of(vr[n], ctx)[1] : 1
                        for n in something(frame.output_idx, Any[])
                ]
            elseif frame isa VarExpr && haskey(ctx.origins, frame.name)
                ctx.origins[frame.name]        # a reference's placeholder
            else
                ones(Int, length(sub_shape))   # identity/broadcast bands are 1-based
            end
            for b in sub
                ridx = Union{String, Int}[]; subst = Dict{String, ASTExpr}()
                rows2 = Tuple{Int, Int}[]
                fullrank = length(b.ridx) == length(rows)
                length(b.ridx) == length(origins) &&
                    (fullrank || length(b.ridx) == length(nonsing)) || throw(
                    BandError("a makearray region value's bands do not match its rank")
                )
                kk = 0
                for (k, (lo, hi)) in enumerate(rows)
                    if fullrank || hi > lo
                        kk += 1
                        r = b.ridx[kk]; rlo, rhi = b.rows[kk]
                        shift = lo - origins[kk]
                        if r isa String
                            push!(ridx, r)
                            shift != 0 && (subst[r] = add(VarExpr(r), lit(-shift)))
                            push!(rows2, (rlo + shift, rhi + shift))
                        else
                            push!(ridx, r + shift); push!(rows2, (r + shift, r + shift))
                        end
                    else
                        push!(ridx, lo); push!(rows2, (lo, lo))
                    end
                end
                coef = isempty(subst) || b.coef === _ONE ? b.coef : substitute(b.coef, subst)
                cidx = isempty(subst) ? b.cidx :
                    ASTExpr[substitute(c, subst) for c in b.cidx]
                guard = isempty(subst) || b.guard === nothing ? b.guard :
                    substitute(b.guard, subst)
                b.join === nothing || isdisjoint(keys(subst), _join_names(b)) || throw(
                    BandError("a joined faq value shifted inside a makearray region is not supported")
                )
                _push_visible!(out, Band(rows2, ridx, cidx, coef, b.contracted, guard, b.join), visible, rows)
            end
        else
            # Scalar value broadcast over the region.
            sub = Band[]
            names = _cell_names(val, rows, scale)
            ridx = Union{String, Int}[lo == hi ? lo : names[d] for (d, (lo, hi)) in enumerate(rows)]
            _scalar_bands!(sub, val, v, ctx, rows, ridx, scale, co)
            for b in sub
                _push_visible!(out, b, visible, rows)
            end
        end
    end
    return
end

# Index-pushdown for bare elementwise array expressions: A ↦ index(A, idx…),
# or A ↦ index(A, at(A)…) where `at` gives the indices of an operand aligned
# by index-set name (`align_whole`; `nothing` reads it at `idx`).
# A scalar read (an `index` of an array variable at every one of its
# dimensions) under an elementwise op is read as written, the same in every
# cell. A `faq` takes the index by β-reduction (`_faq_at`); a `makearray` or
# any other `index` cannot take it.
function _push_index(e::ASTExpr, idx::Vector{ASTExpr}, ctx::Ctx, at = _ -> nothing)::ASTExpr
    if e isa VarExpr
        is_array(ctx, e.name) || return e
        ix = at(e)
        return op("index", e, (ix === nothing ? idx : ix)...)
    elseif e isa OpExpr
        _scalar_read(e, ctx) && return e
        if e.op == "faq"
            isempty(something(e.output_idx, Any[])) && return e     # a scalar sum
            ix = at(e)
            return _faq_at(e, ix === nothing ? idx : ix, ctx)
        end
        e.op in ("makearray", "index") &&
            throw(
            BandError(
                "cannot push an index into `$(e.op)` " *
                    "nested under an elementwise op"
            )
        )
        read(x) = _push_index(x, idx, ctx, at)
        if _is_ref(e)
            D = _def!(_layer(), e.name)
            D.rank == 0 && return _ref_at_cell(e, D, ctx, read)
        end
        return map_children(read, e)
    end
    return e
end

# The application `e` of a scalar definition `D` read at a cell: each argument
# read by value through `read`, each read only as an array kept whole
# (esm-spec §9.6.11).
function _ref_at_cell(e::OpExpr, D, ctx::Ctx, read)
    at = Dict{String, ASTExpr}()
    for (p, b) in e.bindings
        whole = p in D.structural || (p in D.array && !(p in D.value))
        at[p] = whole ? b : read(b)
    end
    return EarthSciAST.reconstruct(e; bindings = at)
end

# Substitute the operand's cell indices into the body and filter. A singleton
# range always reads at 1. Keep the contracted indices bound in a scalar faq
# when a reduction or filter remains.
function _faq_at(e::OpExpr, idx::Vector{ASTExpr}, ctx::Ctx)::ASTExpr
    refuse(why) = throw(
        BandError("cannot push an index into `faq` nested under an elementwise op: " * why)
    )
    oidx = something(e.output_idx, Any[])
    length(oidx) == length(idx) ||
        refuse("its rank $(length(oidx)) is not the rank $(length(idx)) of the cell it is read at")
    e.join === nothing || refuse("it carries a join")
    ranges = e.ranges === nothing ? Dict{String, Any}() : e.ranges
    m = Dict{String, ASTExpr}()
    for (o, x, s) in zip(oidx, idx, _singleton_dims(oidx))
        s && continue
        o = String(o)
        r = get(ranges, o, nothing)
        if r !== nothing && !_from_one(r)
            refuse("its output index `$o` ranges over positions that are not 1, 2, …")
        end
        m[o] = r !== nothing && _range_of(r, ctx) == (1, 1) ? lit(1) : x
    end
    red = sort!([String(k) for k in keys(ranges) if !(String(k) in oidx)])
    for k in red
        r = ranges[k]
        if r isa AbstractVector && length(r) == 3 && _region_bound(r[2]) != 1
            refuse("its reduced index `$k` has a strided range")
        end
        any(p -> haskey(m, p), _range_parents(r)) &&
            refuse("its reduced index `$k` ranges over a set dependent on an output index")
    end
    bound = Set{String}(red)
    _bound_names!(bound, e.expr_body)
    e.filter === nothing || _bound_names!(bound, e.filter)
    for x in idx, c in free_variables(x)
        c in bound && refuse("the cell index `$c` would be captured by its binder")
    end
    body = _subst_free(e.expr_body, m)
    isempty(red) && e.filter === nothing && return body
    return EarthSciAST.reconstruct(
        e; output_idx = Any[], ranges = Dict{String, Any}(k => ranges[k] for k in red),
        expr_body = body, filter = e.filter === nothing ? nothing : _subst_free(e.filter, m)
    )
end

# Whether range `r` binds its index to the positions 1, 2, … of the array it
# spans: an index set (not dependent on another index) or an interval from 1.
_from_one(r) = r isa IndexSetRef ? isempty(r.of) :
    r isa AbstractDict ? isempty(get(r, "of", Any[])) :
    r isa AbstractVector && length(r) == 2 && _region_bound(r[1]) == 1

# The parent indices a dependent range (`{"from": X, "of": [...]}`) names.
_range_parents(r) = r isa IndexSetRef ? r.of :
    r isa AbstractDict ? String[String(x) for x in get(r, "of", Any[])] : String[]

# Every index name a `faq` node in `e` binds.
function _bound_names!(acc::Set{String}, e::ASTExpr)
    e isa OpExpr || return acc
    e.op == "faq" && union!(acc, _binders(e))
    map_children(x -> (_bound_names!(acc, x); x), e)
    return acc
end

# Whether `e` is read per cell as written: no `faq`, `makearray` or partial
# `index` operand. `_push_index` also β-reduces a `faq` operand, but a caller
# choosing between the array-level calculus and a per-cell read keeps a `faq`
# whole where the calculus bands it as itself.
_pushable(e::ASTExpr, ctx::Ctx) = !(e isa OpExpr) || _scalar_read(e, ctx) ||
    (!(e.op in ("faq", "makearray", "index")) && all(x -> _pushable(x, ctx), e.args))

# `index(A, i…)` reading array variable `A` at all of its dimensions, at
# indices that are not arrays: a scalar.
_scalar_read(e::OpExpr, ctx::Ctx) =
    e.op == "index" && !isempty(e.args) && e.args[1] isa VarExpr &&
    is_array(ctx, e.args[1].name) && length(e.args) - 1 == length(ctx.shapes[e.args[1].name]) &&
    !any(x -> is_array_expr(x, ctx), @view e.args[2:end])

# A faq names its axes when every output ranges over an index set.
function _faq_axes(e::OpExpr)
    (e.ranges === nothing || e.output_idx === nothing || isempty(e.output_idx)) && return nothing
    axes = String[]
    for o in e.output_idx
        o isa AbstractString || return nothing
        r = get(e.ranges, o, nothing)
        name = r isa IndexSetRef ? r.from : r isa AbstractDict ? get(r, "from", nothing) : nothing
        name isa AbstractString || return nothing
        push!(axes, name)
    end
    return axes
end

"""
    align_whole(rhs, u, ctx) -> ASTExpr

The right-hand side of row variable `u` with the array operands of its
whole-array (array-level) terms aligned with `u` by index-set name (esm-spec
§4.3.4): an operand over a subset of `u`'s index sets is read at those of the
row's indices and repeats along the others, and one over `u`'s index sets in
another order is read in its own order. Such an operand, alone or under an
elementwise op, becomes the `faq` over `u`'s cells (`_r1…`) the calculus
would build for it, its read indexed by name; an operand already over `u`'s
index sets in `u`'s order is left as it is, so a right-hand side needing no
alignment is returned unchanged. An operand over an index set `u` is not
shaped over is refused, and so is one of another rank when either side's
index-set names are not known (`ctx.axes`): those align by position, which
needs equal rank. The walk stops at the bodies of array constructors, at
indexed reads and at operator references. A named faq operand takes its
aligned cell indices.
"""
function align_whole(rhs::ASTExpr, u::String, ctx::Ctx)::ASTExpr
    shape_u = get(ctx.shapes, u, nothing)
    (shape_u === nothing || isempty(shape_u)) && return rhs
    axu = get(ctx.axes, u, nothing)
    names = _cell_names(rhs, shape_u)
    rvars = ASTExpr[VarExpr(n) for n in names]
    # The row indices at which an operand is read, `nothing` for `rvars`.
    function at(e::OpExpr)
        oax = _faq_axes(e)
        (axu === nothing || oax === nothing || oax == axu) && return nothing
        return _aligned_row_idx(oax, axu, rvars, u, "faq")
    end
    function at(e::VarExpr)
        n = e.name
        oax = get(ctx.axes, n, nothing)
        if axu !== nothing && oax !== nothing
            oax == axu && return nothing
            return _aligned_row_idx(oax, axu, rvars, u, n)
        end
        r = length(ctx.shapes[n])
        r == length(shape_u) && return nothing
        throw(
            BandError(
                "`$n` of rank $r is read at array level in the equation for `$u` of rank " *
                    "$(length(shape_u)), and the index sets of " *
                    (axu === nothing ? "`$u`" : "`$n`") *
                    " are not known, so it cannot be aligned by index set"
            )
        )
    end
    # Region cells use local coordinates. Keep singleton axes when a value
    # operand spans the full rank, otherwise use just the free dimensions.
    function region_value(val, region)
        isempty(_applied!(OpExpr[], val, ctx.refs.registry)) && return val
        is_array_expr(val, ctx) || return val
        shape = [_region_bound(hi) - _region_bound(lo) + 1 for (lo, hi) in region]
        dims = findall(>(1), shape)
        if length(dims) == length(shape) || _operand_rank(val, ctx) == length(shape)
            dims = collect(eachindex(shape))
        end
        axes = axu === nothing || length(axu) != length(shape) ? nothing : axu[dims]
        local_names = _cell_names(val, shape[dims])
        idx = ASTExpr[VarExpr(n) for n in local_names]
        function local_at(x)
            axes === nothing && return nothing
            oax = x isa VarExpr ? get(ctx.axes, x.name, nothing) : _faq_axes(x)
            (oax === nothing || oax == axes) && return nothing
            return _aligned_row_idx(oax, axes, idx, u, x isa VarExpr ? x.name : "faq")
        end
        return _cell_faq(_push_index(val, idx, ctx, local_at), local_names, shape[dims])
    end
    leafop(e) = e.op in ("faq", "makearray", "index") || _is_ref(e)
    function needs(e)
        e isa VarExpr && return is_array(ctx, e.name) && at(e) !== nothing
        e isa OpExpr || return false
        e.op == "faq" && return at(e) !== nothing
        e.op == "makearray" && return ctx.refs !== nothing &&
            any(v -> !isempty(_applied!(OpExpr[], v, ctx.refs.registry)), e.values)
        return !leafop(e) && any(needs, e.args)
    end
    (rhs isa OpExpr && rhs.op == "faq" || !needs(rhs)) && return rhs
    function walk(e)
        if e isa VarExpr
            is_array(ctx, e.name) || return e
            ix = at(e)
            ix === nothing && return e
            return _cell_faq(op("index", e, ix...), names, shape_u)
        elseif e isa OpExpr
            if e.op == "faq"
                ix = at(e)
                return ix === nothing ? e : _cell_faq(_faq_at(e, ix, ctx), names, shape_u)
            end
            if e.op == "makearray" && ctx.refs !== nothing
                vals = ASTExpr[region_value(v, r) for (v, r) in zip(e.values, e.regions)]
                return EarthSciAST.reconstruct(e; values = vals)
            end
            leafop(e) && return e
            e.op in ("+", "-", "neg") && return map_children(walk, e)
            needs(e) || return e
            # Keep independent constant multipliers on the array fast path.
            # Otherwise align pushable products and quotients as a single cell.
            if e.op == "*" && count(x -> is_array_expr(x, ctx), e.args) == 1 &&
                    all(x -> is_array_expr(x, ctx) || isempty(free_variables(x)), e.args)
                return map_children(walk, e)
            end
            if e.op == "/" && !is_array_expr(e.args[2], ctx) && isempty(free_variables(e.args[2]))
                return map_children(walk, e)
            end
            e.op in ("*", "/") && !_pushable(e, ctx) && return map_children(walk, e)
            return _cell_faq(_push_index(e, rvars, ctx, at), names, shape_u)
        end
        return e
    end
    return walk(rhs)
end

# The row indices (`rvars`, one per dimension of the row variable `u` over
# `axu`) at which an operand `n` over `oax` is read (esm-spec §4.3.4): the
# k-th dimension of the operand on index set X takes the row index of the
# k-th dimension of `u` on X. An index set `u` does not have (or has fewer
# times) is refused.
function _aligned_row_idx(oax, axu, rvars, u::String, n::String)
    out = ASTExpr[]
    for (d, X) in enumerate(oax)
        k = count(==(X), oax[1:d])
        hits = findall(==(X), axu)
        k <= length(hits) || throw(
            BandError(
                "the equation for `$u` over ($(join(axu, ", "))) reads `$n` over " *
                    "($(join(oax, ", "))) at array level, whose index set `$X` `$u` " *
                    "is not shaped over"
            )
        )
        push!(out, rvars[hits[k]])
    end
    return out
end

"""
    normalize_band(b::Band) -> Band

Pin any free row index whose range is a single cell (a periodic wrap region,
a one-cell boundary face) to that constant, substituting it through `cidx`,
`coef` and `guard`. Keeps emitted coefficient faq nodes rank-consistent.
"""
function normalize_band(b::Band)::Band
    subst = Dict{String, ASTExpr}(); ridx = Union{String, Int}[]
    # a name the band's join reads is never pinned: the join reads it
    jn = _join_names(b)
    for (k, r) in enumerate(b.ridx)
        lo, hi = b.rows[k]
        if r isa String && lo == hi && !(r in jn)
            subst[r] = lit(lo); push!(ridx, lo)
        else
            push!(ridx, r)
        end
    end
    contracted = Tuple{String, Int, Int}[]
    for (n, lo, hi) in b.contracted           # a one-value contraction pins too
        lo == hi && !(n in jn) ? (subst[n] = lit(lo)) : push!(contracted, (n, lo, hi))
    end
    isempty(subst) && return b
    return Band(
        b.rows, ridx,
        ASTExpr[_canon_lits(_simplify(substitute(c, subst))) for c in b.cidx],
        b.coef === nothing ? nothing : _simp(substitute(b.coef, subst)), contracted,
        b.guard === nothing ? nothing : _canon_lits(_simplify(substitute(b.guard, subst))),
        b.join
    )
end

# Product documents (esm-jacobian-spec.md §9): derived ESM documents whose
# right-hand side, evaluated once by an unmodified EarthSciAST evaluator,
# yields `J v`, `Jᵀ λ` or the §4.4 second-order contraction. Like the
# evaluation document (emit.jl), they are ASTs only: this file evaluates
# nothing at run time. The one numeric step is §9.1's build-time decision of
# which points read a column inside its extent, over closed column indices.

_sop(op, args...) = OrderedDict{String, Any}("op" => op, "args" => Any[args...])

# `index(v, idx…)`, or the bare name for a scalar read.
_sread(v::String, idx) = isempty(idx) ? v : _sop("index", v, idx...)

# An n-ary `+` (or `*`) over terms, flat and in the order given: esm-spec
# evaluates it as the left fold over `args`, so the association is fixed
# (§9.1). One term is itself; there is no fold of no term.
function _sfold(op, xs)
    isempty(xs) && throw(ArgumentError("a fold over no term"))
    return length(xs) == 1 ? only(xs) : _sop(op, xs...)
end

_sand(cs) = length(cs) == 1 ? only(cs) : _sop("and", cs...)

# Every name of a derived document (§9.1): the variable and index-set names,
# every `ranges` key, and every string its equations hold other than an `op`.
function _doc_names(doc)::Set{String}
    taken = Set{String}(keys(doc["index_sets"]))
    for (_, m) in doc["models"]
        union!(taken, keys(m["variables"]))
        _collect_names!(taken, m["equations"])
    end
    return taken
end
_collect_names!(s, x::AbstractString) = push!(s, String(x))
_collect_names!(s, x::AbstractVector) = foreach(v -> _collect_names!(s, v), x)
_collect_names!(s, x) = nothing
function _collect_names!(s, x::AbstractDict)
    for (k, v) in x
        k == "op" && continue
        k == "ranges" && union!(s, String.(keys(v)))
        _collect_names!(s, v)
    end
    return
end

# An input or output name of a product document: `base` with every `.` of the
# source name it holds made `_`, then fresh (§9.1). A flattened system's
# column `SimpleOzone.O3` gives `_v_SimpleOzone_O3`, an unscoped name of the
# derived model, which a dotted name would not be (§8.1).
_iofresh!(taken::Set{String}, base::String) = _fresh!(taken, replace(base, '.' => '_'), "_")

# The column variables of one first-order axis, in canonical order (§9.1).
function _column_vars(sv::SysView, wrt::Symbol, forcing)::Vector{String}
    wrt == :time && return ["t"]
    wrt == :states && return view_states(sv)
    return first.(jacobian_columns(sv; wrt = wrt, forcing = forcing))
end

# Declare an input or output of the product document: an unknown shaped like
# `like` (`"t"`: a scalar) with default 0 and the equation `D(name) = rhs`,
# `rhs === nothing` meaning zero.
function _declare!(m, sv::SysView, ctx, name::String, like::String, rhs)
    d = OrderedDict{String, Any}("type" => "unknown", "default" => 0.0)
    shape = get(ctx.shapes, like, Int[])
    isempty(shape) || (d["shape"] = Any[x for x in sv.variables[like].shape])
    m["variables"][name] = d
    rhs === nothing && (rhs = _zeros(ctx, like))
    push!(
        m["equations"], OrderedDict{String, Any}(
            "lhs" => OrderedDict{String, Any}("op" => "D", "args" => Any[name], "wrt" => "t"),
            "rhs" => rhs
        )
    )
    return
end

# The zero value shaped like variable `name`: `0.0`, or a zero `makearray`
# over its shape.
function _zeros(ctx, name::String)
    shape = get(ctx.shapes, name, Int[])
    isempty(shape) && return 0.0
    return OrderedDict{String, Any}(
        "op" => "makearray", "args" => Any[],
        "regions" => Any[Any[Any[1, n] for n in shape]], "values" => Any[0.0]
    )
end

# Base of every product document (§9.1): keep the observed read by the
# coefficients, column indices, `where` guards and extra `reads`, and
# optionally hoist the coefficients. Returns (doc, model, ctx, coefficients,
# the hoisted observed's definitions).
function _product_base(
        sv::SysView, name::String, entries::Vector{JacEntry}, cse::Bool, cse_min_nodes::Int;
        forcing = nothing, ctx = _ctx(sv), intermediates::Bool = true, support_entries = entries,
        reads = ASTExpr[]
    )
    doc = _base_document(sv, name)
    m = doc["models"][name]
    roots = ASTExpr[reads...]
    for en in entries
        push!(roots, en.band.coef)
        append!(roots, en.band.cidx)
        en.band.guard === nothing || push!(roots, en.band.guard)
    end
    # the direct bands of a product pass (§9.1) read no named step and no
    # companion: only the §9.7 sweeps' composed bands do
    comps = intermediates ? _intermediates(sv, entries; forcing = forcing) :
        Tuple{String, String, ASTExpr, Int}[]
    append!(roots, ASTExpr[c[3] for c in comps])
    _zero_source_derivatives!(m, sv, ctx, roots)
    _add_companions!(m, sv, comps)
    # Only the direct-band sweeps propagate structural support.
    support_conditions = intermediates ? nothing : ASTExpr[]
    if cse && support_conditions !== nothing
        for en in support_entries
            (en.band.guard === nothing && en.band.join === nothing) || continue
            mask = _coefficient_support_expr(en.band.coef)
            _support_conditions!(support_conditions, mask)
        end
    end
    return doc, m, ctx, _hoist!(doc, m, sv, entries, cse, cse_min_nodes; support_conditions)...
end

# A band's index names (row names, then contracted names) and their ranges.
function _index_box(b::Band)::Dict{String, Tuple{Int, Int}}
    box = Dict{String, Tuple{Int, Int}}()
    for (k, r) in enumerate(b.ridx)
        r isa String && (box[r] = b.rows[k])
    end
    for (n, lo, hi) in b.contracted
        box[n] = (lo, hi)
    end
    return box
end

# Bounds `(lo, hi, exact)` of an index expression over `box`, by interval
# arithmetic over the integer `+`, `-`, `*` core; `nothing` outside it (a
# `const` gather, a division, …). The bounds always enclose every value.
# `exact` when they are also attained at corners of the box: an affine
# expression reading each name at most once. Returns the names read too.
function _index_bounds(e::ASTExpr, box)
    if e isa IntExpr
        return (Int(e.value), Int(e.value), true, String[])
    elseif e isa NumExpr
        isinteger(e.value) || return nothing
        return (Int(e.value), Int(e.value), true, String[])
    elseif e isa VarExpr
        haskey(box, e.name) || return nothing
        lo, hi = box[e.name]
        return (lo, hi, true, [e.name])
    elseif e isa OpExpr && e.op in ("+", "-", "*") && !isempty(e.args)
        parts = [_index_bounds(a, box) for a in e.args]
        any(isnothing, parts) && return nothing
        lo, hi, ex, ns = parts[1]
        ns = copy(ns)
        if e.op == "-" && length(parts) == 1
            return (-hi, -lo, ex, ns)
        end
        for (plo, phi, pex, pns) in parts[2:end]
            if e.op == "+"
                lo, hi = lo + plo, hi + phi
            elseif e.op == "-"
                lo, hi = lo - phi, hi - plo
            else
                # affine only while one factor is a constant
                ex &= isempty(ns) || isempty(pns)
                c = (lo * plo, lo * phi, hi * plo, hi * phi)
                lo, hi = minimum(c), maximum(c)
            end
            ex &= pex
            append!(ns, pns)
        end
        return (lo, hi, ex && allunique(ns), ns)
    end
    return nothing
end

# Whether every point of `b` reads `ci` inside `shape`; `nothing` when that
# has no build-time answer: an index not closed (a gather through a table
# that is not `const`), or a `where` guard not closed that a point outside
# the extent depends on. Decided from the indices' bounds where they settle
# it (§9.1's affine breakpoints), by walking the band's points otherwise.
function _in_extent(b::Band, ci::Vector{ASTExpr}, shape::Vector{Int})
    isempty(ci) && return true
    box = _index_box(b)
    any(((lo, hi),) -> lo > hi, values(box)) && return true   # no points
    names = keys(box)
    all(e -> _index_only(e, names), ci) || return nothing
    bounds = [_index_bounds(e, box) for e in ci]
    if !any(isnothing, bounds)
        all(d -> 1 <= bounds[d][1] && bounds[d][2] <= shape[d], eachindex(ci)) &&
            return true
        # a corner outside the extent is a point of the band unless a guard
        # may drop it
        b.guard === nothing && all(x -> x[3], bounds) && return false
    end
    inside(_, _, c) = all(d -> 1 <= c[d] <= shape[d], eachindex(c))
    b.guard === nothing || _index_only(b.guard, names) ||
        return _all_points(inside, _rebuild(b; cidx = ci, guard = nothing)) ? true : nothing
    return _all_points(inside, _rebuild(b; cidx = ci))
end

# The forcing axis has no ghost read (§9.1): a point outside its buffer is
# refused rather than dropped.
function _forcing_ghost(v::String, ok)
    why = ok === nothing ?
        " or where that is not decidable at build time (an index or `where` guard not closed)" : ""
    throw(
        BandError(
            "a point of a band reads forcing buffer `$v` outside its extent$why; " *
                "a product document would drop it (esm-jacobian-spec.md §9.1)"
        )
    )
end

# Refuse a read of `v` with more indices than its shape has dimensions.
function _check_rank(v::String, ci::Vector{ASTExpr}, shape::Vector{Int})
    length(ci) > length(shape) && throw(
        BandError(
            "a band reads `$v` with $(length(ci)) indices, but it has " *
                "$(length(shape)) dimensions"
        )
    )
    return
end

# §9.1's ghost rule for a read of column variable `v` at `ci` on axis `wrt`:
# whether a point may read outside `v`'s extent, so the read must be filtered
# by the in-extent conjuncts `1 <= ci_d <= shape_d`. A ghost read on the
# forcing axis is refused.
function _needs_ghost(b::Band, v::String, ci::Vector{ASTExpr}, shape::Vector{Int}, wrt::Symbol)
    _check_rank(v, ci, shape)
    ok = _in_extent(b, ci, shape)
    ok === true && return false
    wrt == :forcing && _forcing_ghost(v, ok)
    return true
end

# The in-extent conjuncts `G` of `_needs_ghost`, as `(conjunct, names)`
# pairs; none when every point is in extent (the region split then leaves
# the box whole).
function _ghost_conjuncts(b::Band, v::String, ci::Vector{ASTExpr}, shape::Vector{Int}, wrt::Symbol)
    _needs_ghost(b, v, ci, shape, wrt) || return Tuple{Any, Set{String}}[]
    out = Tuple{Any, Set{String}}[]
    for (d, e) in enumerate(ci)
        ns = Set{String}(free_variables(e))
        push!(out, (_sop("<=", 1, _ser_expr(e)), ns))
        push!(out, (_sop("<=", _ser_expr(e), shape[d]), ns))
    end
    return out
end

# A band with no index names has one point (none when its closed `where`
# fails), and §9.2 has its column indices closed: whether that point exists
# and reads `v` inside its extent. A ghost is dropped, except on the forcing
# axis, where it is refused. Decided from the literal indices, no walk.
function _point_in_extent(b::Band, v::String, ci::Vector{ASTExpr}, shape::Vector{Int}, wrt::Symbol)
    _check_rank(v, ci, shape)
    all(e -> isempty(free_variables(e)), ci) || throw(
        BandError(
            "a band with no index names reads `$v` at an index not closed at build " *
                "time (esm-jacobian-spec.md §9.2)"
        )
    )
    _closed_point(b) || return false
    ok = _in_extent(_rebuild(b; guard = nothing), ci, shape)::Bool
    ok || wrt != :forcing || _forcing_ghost(v, ok)
    return ok
end

# Fresh output-index names `_j1 … _jn`, clear of the entry's and the
# document's names (§9.1).
function _jnames(taken::Set{String}, b::Band, coef::ASTExpr, n::Int)
    # the document's names are looked up, never copied: a per-entry copy of
    # the document-wide set makes the build quadratic
    local_taken = union(_row_names(b), first.(b.contracted), _names_of((coef, b.cidx...)))
    b.guard === nothing || union!(local_taken, free_variables(b.guard))
    out = String[]
    for d in 1:n
        nm = "_j$d"
        while nm in taken || nm in local_taken
            nm *= "_"
        end
        push!(local_taken, nm)
        push!(out, nm)
    end
    return out
end

# The `faq` of one entry's term: `ranges` (the output names first, then the
# row names, then the contracted names), the `filter` conjunction, and `body`
# under §9.1's `ifelse` guard when a reduced name would not occur in it.
function _term_faq(b::Band, output_idx, outranges, conj, body, bodynames::Set{String}; ctx = nothing)
    ranges = OrderedDict{String, Any}(n => Any[lo, hi] for (n, lo, hi) in outranges)
    for (k, r) in enumerate(b.ridx)
        r isa String && (ranges[r] = Any[b.rows[k][1], b.rows[k][2]])
    end
    for (n, lo, hi) in b.contracted
        ranges[n] = Any[lo, hi]
    end
    _join_ranges!(ranges, b, ctx)
    outnames = Set{String}(x for x in output_idx if x isa String)
    miss = [n for n in keys(ranges) if !(n in outnames) && !(n in bodynames)]
    expr = body
    if !isempty(miss)
        phi = [c for (c, ns) in conj if any(in(ns), miss)]
        all(n -> any(((_, ns),) -> n in ns, conj), miss) || throw(
            BandError(
                "the reduced index name(s) $(miss) occur neither in the product's body " *
                    "nor in its filter (esm-jacobian-spec.md §9.1)"
            )
        )
        expr = _sop("ifelse", _sand(phi), body, 0.0)
    end
    f = OrderedDict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[output_idx...],
        "ranges" => ranges
    )
    isempty(conj) || (f["filter"] = _sand(first.(conj)))
    b.join === nothing || (f["join"] = b.join[1])
    f["expr"] = expr
    return f
end

# A joined band's names take their join ranges (`{"from": set}`, through
# which the join resolves its sides, §3.5) in place of the band's box, which
# must be that whole set: a narrower box on a joined name is refused.
function _join_ranges!(ranges, b::Band, ctx)
    b.join === nothing && return ranges
    for (n, spec) in b.join[2]
        haskey(ranges, n) || throw(BandError("a join reads `$n`, no index name of its band"))
        lo, hi = ranges[n]
        ctx === nothing || (lo, hi) == _range_of(spec, ctx) || throw(
            BandError("a joined band narrower than its join's index set on `$n` is not supported")
        )
        ranges[n] = spec
    end
    return ranges
end

_row_names(b::Band) = Set{String}(r for r in b.ridx if r isa String)
_has_names(b::Band) = any(r -> r isa String, b.ridx) || !isempty(b.contracted)
_where_conj(b::Band) = b.guard === nothing ? Tuple{Any, Set{String}}[] :
    Tuple{Any, Set{String}}[(_ser_expr(b.guard), Set{String}(free_variables(b.guard)))]
_names_of(es) = Set{String}(n for e in es for n in free_variables(e))

# Whether a band with no index names has its one point: its `where` guard,
# which §9.2 has closed, holds.
function _closed_point(b::Band)
    b.guard === nothing && return true
    isempty(free_variables(b.guard)) || throw(
        BandError(
            "a band with no index names has a `where` guard not closed at build " *
                "time (esm-jacobian-spec.md §9.2)"
        )
    )
    return _eval_guard(b.guard, Dict{String, Float64}())
end

# ── Jv (§9.2) ───────────────────────────────────────────────────────────────

# `strong` in the coefficient (§9.1, guards), `partial` in the tangent read
# (§9.1, structural support). Passing `defs` folds guards when forming a
# node's tangent.
function _jvp_term(
        en::JacEntry, coef::ASTExpr, vin::String, ctx, wrt::Symbol;
        strong::Bool = false, partial::Bool = false, defs = nothing
    )
    b = en.band
    shape_v = get(ctx.shapes, en.v, Int[])
    read() = _sread(vin, Any[_ser_expr(e) for e in b.cidx])
    function leaf(x)
        body = _sop("*", _ser_expr(x), read())
        partial && (body = _strong_zero(read(), body))
        return strong ? _strong_zero(_ser_expr(x), body) : body
    end
    body = defs === nothing ? leaf(coef) : _guard_fold(leaf, b.coef, coef, defs)
    shape_u = get(ctx.shapes, en.u, Int[])
    val = if _has_names(b)
        conj = vcat(_where_conj(b), _ghost_conjuncts(b, en.v, b.cidx, shape_v, wrt))
        bodynames = union(_names_of((coef, b.cidx...)), _row_names(b))
        out = isempty(shape_u) ? Any[] : Any[r isa String ? r : 1 for r in b.ridx]
        _term_faq(b, out, (), conj, body, bodynames; ctx = ctx)
    else
        # no index names: `where` and the column are closed, decided here
        _point_in_extent(b, en.v, b.cidx, shape_v, wrt) || return nothing
        body
    end
    isempty(shape_u) && return val
    return OrderedDict{String, Any}(
        "op" => "makearray", "args" => Any[],
        "regions" => Any[Any[Any[1, n] for n in shape_u], Any[Any[lo, hi] for (lo, hi) in b.rows]],
        "values" => Any[0.0, val]
    )
end

# ── the equality-filter scatter (§9.3, §9.4) ─────────────────────────────────

# The shift `c` of a column index `r + c` (`r`, `r + c`, `c + r`, `r - c`,
# `c` an integer literal) on a row name `r`, or `nothing`.
function _shift_of(e, rownames)
    e isa VarExpr && e.name in rownames && return (e.name, 0)
    e isa OpExpr && length(e.args) == 2 || return nothing
    a, c = e.args
    if e.op == "+"
        a isa IntExpr && ((a, c) = (c, a))
        a isa VarExpr && a.name in rownames && c isa IntExpr && return (a.name, Int(c.value))
    elseif e.op == "-"
        a isa VarExpr && a.name in rownames && c isa IntExpr && return (a.name, -Int(c.value))
    end
    return nothing
end

# `x` (a serialized expression) with each variable `r` of `sub` read as
# `sub[r]`; `nothing` when a name of `sub` is bound inside `x`.
function _ssubst(x, sub::Dict{String, Any})
    x isa AbstractString && return get(sub, x, x)
    x isa AbstractVector && return (ys = Any[_ssubst(y, sub) for y in x]; any(isnothing, ys) ? nothing : ys)
    x isa AbstractDict || return x
    for k in ("ranges", "output_idx")
        haskey(x, k) || continue
        bound = k == "ranges" ? keys(x[k]) : x[k]
        any(n -> n isa AbstractString && haskey(sub, n), bound) && return nothing
    end
    get(x, "var", nothing) in keys(sub) && return nothing
    y = OrderedDict{String, Any}()
    for (k, v) in x
        if k == "bindings"
            bs = OrderedDict{String, Any}(p => _ssubst(arg, sub) for (p, arg) in v)
            any(isnothing, values(bs)) && return nothing
            y[k] = bs
        else
            y[k] = k in ("args", "expr", "filter", "values", "key", "lower", "upper", "regions") ?
                _ssubst(v, sub) : v
        end
        y[k] === nothing && v !== nothing && return nothing
    end
    return y
end

# The gather form of a scatter (§9.3): when each column index is a distinct
# row name shifted by an integer literal, or an integer literal, the column
# point `j` is the row point `j - c` (a literal pins its dimension), so the
# term is gathered at every column point, the band's rows renamed onto the
# columns, without an equality filter. `:scatter`
# when it does not apply, `nothing` when the term has no point inside the
# column's extent.
function _gather_form(b::Band, ci, shape_o, conj, body, bodynames)
    (isempty(shape_o) || !_has_names(b) || b.guard !== nothing || b.join !== nothing) && return :scatter
    # For a scalar row, the contraction itself is the gather box.
    if isempty(b.rows)
        rows = [(lo, hi) for (_, lo, hi) in b.contracted]
        b = Band(rows, first.(b.contracted), b.cidx, b.coef)
    end
    rown = _row_names(b)
    sh = Tuple{String, Int}[]       # a shifted row name, or ("", k) at a literal k
    for e in ci
        x = e isa IntExpr ? ("", Int(e.value)) : _shift_of(e, rown)
        (x === nothing || (x[1] != "" && any(((r, _),) -> r == x[1], sh))) && return :scatter
        push!(sh, x)
    end
    box = Dict{String, Tuple{Int, Int}}()
    for (k, r) in enumerate(b.ridx)
        r isa String && (box[r] = (b.rows[k][1], b.rows[k][2]))
    end
    sub = Dict{String, Any}(r => _sop("-", r, c) for (r, c) in sh if r != "" && c != 0)
    body2 = isempty(sub) ? body : _ssubst(body, sub)
    conj2 = Any[]
    for (c, _) in conj
        c2 = isempty(sub) ? c : _ssubst(c, sub)
        c2 === nothing && return :scatter
        push!(conj2, c2)
    end
    body2 === nothing && return :scatter
    outn = Set{String}(r for (r, _) in sh if r != "")
    for n in vcat([r for r in b.ridx if r isa String && !(r in outn)], [n for (n, _, _) in b.contracted])
        n in bodynames || any(((_, ns),) -> n in ns, conj) || return :scatter
    end
    ranges = OrderedDict{String, Any}()
    obox = Tuple{Int, Int}[]
    for (d, (r, c)) in enumerate(sh)
        lo, hi = r == "" ? (c, c) : (max(1, box[r][1] + c), min(shape_o[d], box[r][2] + c))
        (lo > hi || lo < 1 || hi > shape_o[d]) && return nothing
        r == "" || (ranges[r] = Any[lo, hi])
        push!(obox, (lo, hi))
    end
    for r in b.ridx
        r isa String && !(r in outn) && (ranges[r] = Any[box[r]...])
    end
    for (n, lo, hi) in b.contracted
        ranges[n] = Any[lo, hi]
    end
    f = OrderedDict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[r == "" ? 1 : r for (r, _) in sh], "ranges" => ranges
    )
    isempty(conj2) || (f["filter"] = _sand(conj2))
    f["expr"] = body2
    all(d -> obox[d] == (1, shape_o[d]), eachindex(shape_o)) && return f
    return OrderedDict{String, Any}(
        "op" => "makearray", "args" => Any[],
        "regions" => Any[Any[Any[1, n] for n in shape_o], Any[Any[lo, hi] for (lo, hi) in obox]],
        "values" => Any[0.0, f]
    )
end

# One entry's term landing in output variable `out` (shape `shape_o`) at
# column index `ci`: Σ over the points with `ci == j` of `body`, under the
# extra filter conjuncts `conj`.
function _scatter_term(
        b::Band, coef::ASTExpr, out::String, ci::Vector{ASTExpr}, shape_o::Vector{Int},
        wrt::Symbol, conj, body, bodynames::Set{String}, taken::Set{String}; ctx = nothing
    )
    _check_rank(out, ci, shape_o)
    # the equality drops every ghost, but on the forcing axis a dropped
    # point is a lost gradient
    wrt == :forcing && _ghost_conjuncts(b, out, ci, shape_o, wrt)
    !_has_names(b) && isempty(shape_o) && return _closed_point(b) ? body : nothing
    g = _gather_form(b, ci, shape_o, conj, body, bodynames)
    g === :scatter || return g
    j = _jnames(taken, b, coef, length(shape_o))
    eqs = Tuple{Any, Set{String}}[
        (_sop("==", _ser_expr(e), j[d]), push!(Set{String}(free_variables(e)), j[d]))
            for (d, e) in enumerate(ci)
    ]
    return _term_faq(
        b, j, ((j[d], 1, shape_o[d]) for d in eachindex(j)),
        vcat(_where_conj(b), conj, eqs), body, bodynames; ctx = ctx
    )
end

_rho(b::Band) = Any[r for r in b.ridx]

# One band's §9.3 term, `coef · λ[row]` scattered onto its column, with the
# cotangent read at the row point given: an input, a node's cotangent
# (§9.1), or a reversed adjoint sweep (§9.7). `coef` is the band's hoisted
# coefficient, `defs` the hoisted observed's definitions. `strong` in the
# cotangent read: a guard can make it zero, or its node has no full support
# (§9.1); with `sweep`, the coefficient's guards are folded in.
function _vjp_term_read(
        en::JacEntry, coef::ASTExpr, lam, ctx, wrt::Symbol, taken;
        strong::Bool = false, sweep::Bool = false, defs = _NO_DEFS
    )
    b = en.band
    function leaf(x)
        prod = _sop("*", _ser_expr(x), deepcopy(lam))
        return strong ? _strong_zero(deepcopy(lam), prod) : prod
    end
    body = sweep ? _guard_fold(leaf, b.coef, coef, defs) : leaf(coef)
    bodynames = union(_names_of((coef,)), _row_names(b))
    return _scatter_term(
        b, coef, en.v, b.cidx, get(ctx.shapes, en.v, Int[]), wrt,
        Tuple{Any, Set{String}}[], body, bodynames, taken; ctx = ctx
    )
end

# ── the documents ────────────────────────────────────────────────────────────

# Each output's equation: the left fold of its entries' terms (§9.1).
# `owner` yields `(k, the output variable entry k lands in)`.
# `extra(c)` the terms after the entries' (a use node's adjoint terms, §9.3).
function _outputs!(m, sv, ctx, outs::OrderedDict{String, String}, term, owner; extra = c -> ())
    landing = Dict{String, Vector{Int}}()
    for (k, o) in owner
        push!(get!(landing, o, Int[]), k)
    end
    for (c, nm) in outs
        terms = Any[]
        for k in get(landing, c, Int[])
            t = term(k)
            t === nothing || push!(terms, t)
        end
        append!(terms, extra(c))
        _declare!(m, sv, ctx, nm, c, isempty(terms) ? nothing : _sfold("+", terms))
    end
    return
end

# ── the pass of a product document (§9.1): direct bands and nodes ───────────

"""
    _ProductPass

One axis's pass as a product document reads it (esm-jacobian-spec.md §9.1):
the named-steps layout `st` (§4.6: the axis's targets and its column
observed), the DIRECT bands of every state equation (`rows`, equation order)
and of every node (`node_rows`), and the nodes — the column observed the
states' direct bands reach — in node order (`nodes`, dependencies first) and
reverse node order (`rev`, readers first). Nothing is composed: the product's
tangents and cotangents run through the nodes instead.
"""
struct _ProductPass
    wrt::Symbol
    st::_Steps
    rows::Vector{JacEntry}
    nodes::Vector{String}
    rev::Vector{String}
    node_rows::Dict{String, Vector{JacEntry}}
    uses::OrderedDict{String, Any}       # use nodes (adjoint_refs.jl), by name
end

_is_node(pp::_ProductPass, v::String) = haskey(pp.node_rows, v) || haskey(pp.uses, v)

# The band list (§9.1): the states' direct bands, then each node's, nodes in
# node order (a use node has none).
_band_list(pp::_ProductPass) = vcat(
    pp.rows, JacEntry[en for o in pp.nodes if haskey(pp.node_rows, o) for en in pp.node_rows[o]]
)

# Whether an active recurrence (§4.5) moves with `targets`: the product is
# then the §9.7 sweeps over the extended system.
function _through_recurrence(info, targets)
    isempty(info.recs) && return false
    return !isempty(_active(info.recs, info.obs, Set{String}(targets)))
end

# The pass of axis `wrt` (no active recurrence): the state equations' direct
# bands, then the closure of the nodes they reach, each node's own direct
# bands computed once (the layout is `_steps_pass`'s, shared).
function _product_steps(sv::SysView, wrt::Symbol, forcing, info)
    ctx, obs, recs = info.ctx, info.obs, info.recs
    targets = _targets(sv, wrt, forcing, obs)
    return _steps_pass(sv, ctx, obs, recs, wrt, forcing, targets, _declared_scalars(sv, obs), true; direct_only = true)
end

function _product_pass(sv::SysView, wrt::Symbol, forcing, info; uses::Bool = false)
    st = _product_steps(sv, wrt, forcing, info)
    uses && st.co && st.ctx.refs !== nothing && return _uses_pass(sv, st, wrt)
    rows = JacEntry[]
    for eq in sv.equations
        u = lhs_state(eq)
        if u === nothing
            _is_derivative(eq) && throw(
                BandError(
                    "unsupported derivative LHS $(JSON3.write(EarthSciAST.serialize_expression(eq.lhs))) " *
                        "(a state's derivative is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                )
            )
            continue
        end
        append!(rows, _steps_direct_row(st, u, eq.rhs, st.inline, get(st.ctx.shapes, u, Int[])))
    end
    node_rows = _node_closure(st, rows)
    _check_product_columns(wrt, st, Iterators.flatten((rows, Iterators.flatten(values(node_rows)))))
    t = _Interner()
    rows = _intern_entries(rows, t)
    for o in sort!(collect(keys(node_rows)))
        node_rows[o] = _intern_entries(node_rows[o], t)
    end
    nodes, rev = _node_orders(node_rows)
    return _ProductPass(wrt, st, rows, nodes, rev, node_rows, OrderedDict{String, Any}())
end

# The pass with use nodes (§9.1): built with every eligible array reference a
# use node, then again with those `_use_demotions` keeps composed, until
# none is.
function _uses_pass(sv::SysView, st::_Steps, wrt::Symbol)
    names = Set{String}(String(n) for n in keys(sv.variables))
    union!(names, String(n) for n in keys(sv.index_sets))
    exclude = Set{String}()
    while true
        U = _Uses(wrt, exclude)
        rows = JacEntry[]
        for eq in sv.equations
            u = lhs_state(eq)
            if u === nothing
                _is_derivative(eq) && throw(
                    BandError(
                        "unsupported derivative LHS $(JSON3.write(EarthSciAST.serialize_expression(eq.lhs))) " *
                            "(a state's derivative is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                    )
                )
                continue
            end
            append!(rows, _uses_direct_row(st, U, u, eq.rhs, st.inline, get(st.ctx.shapes, u, Int[])))
        end
        node_rows = _uses_closure(st, U, rows)
        uses, rn = _use_names(U, names, Iterators.flatten(((rows,), values(node_rows))), keys(node_rows))
        rows = rn(rows)
        for o in collect(keys(node_rows))
            node_rows[o] = rn(node_rows[o])
        end
        _check_product_columns(wrt, st, Iterators.flatten((rows, Iterators.flatten(values(node_rows)))))
        t = _Interner()
        rows = _intern_entries(rows, t)
        for o in sort!(collect(keys(node_rows)))
            node_rows[o] = _intern_entries(node_rows[o], t)
        end
        nodes, rev = _uses_orders(node_rows, uses)
        pp = _ProductPass(wrt, st, rows, nodes, rev, node_rows, uses)
        d = _use_demotions(pp, _uses_ctx(st.ctx, uses))
        isempty(d) && return pp
        union!(exclude, d)
    end
    return
end

function _check_product_columns(wrt, st, bands)
    _closed_axis(wrt) || return
    for en in bands
        en.v in st.targets && _check_closed_columns(en)
    end
    return
end

# The nodes `bands` reach (their column observed, `extra` too) and every
# node those nodes' direct bands reach, each with its direct bands.
function _node_closure(st::_Steps, bands, extra = String[])
    out = Dict{String, Vector{JacEntry}}()
    work = String[x for x in extra if x in st.cols]
    for en in bands
        en.v in st.cols && push!(work, en.v)
    end
    while !isempty(work)
        o = pop!(work)
        haskey(out, o) && continue
        es = _steps_direct!(st, o)
        out[o] = es
        for en in es
            en.v in st.cols && !haskey(out, en.v) && push!(work, en.v)
        end
    end
    return out
end

# The node order and the reverse node order (§9.1): repeatedly the
# code-point least node whose dependencies (the nodes its direct bands read)
# are all placed, resp. whose readers (the nodes with a direct band onto it)
# are. A cycle through observed is refused.
function _node_orders(node_rows::Dict{String, Vector{JacEntry}})
    deps = Dict{String, Set{String}}(
        o => Set{String}(en.v for en in es if haskey(node_rows, en.v)) for (o, es) in node_rows
    )
    readers = Dict{String, Set{String}}(o => Set{String}() for o in keys(node_rows))
    for (o, ds) in deps, d in ds
        push!(readers[d], o)
    end
    return _kahn(deps, readers), _kahn(readers, deps)
end

# The nodes `seeds` reach through the direct bands of the pass, themselves
# included: `:down` along the nodes each one reads, `:up` along its readers.
function _node_reach(pp::_ProductPass, seeds, dir::Symbol)
    nxt = Dict{String, Vector{String}}()
    for (o, es) in pp.node_rows, en in es
        _is_node(pp, en.v) || continue
        dir == :down ? push!(get!(nxt, o, String[]), en.v) : push!(get!(nxt, en.v, String[]), o)
    end
    out = Set{String}()
    work = collect(String, seeds)
    while !isempty(work)
        o = pop!(work)
        o in out && continue
        push!(out, o)
        append!(work, get(nxt, o, String[]))
    end
    return out
end

function _kahn(before::Dict{String, Set{String}}, after::Dict{String, Set{String}})
    left = Dict{String, Int}(o => length(ds) for (o, ds) in before)
    ready = sort!(String[o for (o, n) in left if n == 0])
    out = String[]
    while !isempty(ready)
        o = popfirst!(ready)
        push!(out, o)
        for r in after[o]
            left[r] -= 1
            if left[r] == 0
                insert!(ready, searchsortedfirst(ready, r), r)
            end
        end
    end
    if length(out) < length(left)
        bad = minimum(o for (o, n) in left if n > 0)
        throw(BandError("cyclic observed definition through `$bad`"))
    end
    return out
end

# A guard's zero is strong (§9.1, guards): `ifelse(x == 0, 0, body)`, so
# `body` (a product with factor `x`) is zero where `x` is, whatever its other
# factor — the guard of a coefficient (§4.5, the composition, step 3) also
# holds over a node's tangent or cotangent that is not finite there.
_strong_zero(x, body) = _sop("ifelse", _sop("==", x, 0.0), 0.0, body)

# Whether a band's coefficient holds a guard (§4.5, step 3) and its column is
# a node: its tangent term is strong in the coefficient (§9.1).
_strong_gather(pp::_ProductPass, en::JacEntry) = _is_node(pp, en.v) && _holds_guard(en.band.coef)

# The nodes whose cotangent a guard can make zero (§9.1): those a band with
# a guard lands on, or a band read from such a node, in reverse node order.
# The terms read from their cotangent are strong in it.
# A use node landing on a node (`landing`, adjoint_refs.jl) reads onto it
# as a band from the use would.
function _guarded_nodes(list, rev; landing = Dict{String, Vector{Tuple{String, String, String}}}())
    bycol = Dict{String, Vector{JacEntry}}()
    for en in list
        push!(get!(bycol, en.v, JacEntry[]), en)
    end
    out = Set{String}()
    for o in rev
        hit = any(en -> _holds_guard(en.band.coef) || en.u in out, get(bycol, o, JacEntry[])) ||
            any(((n, _, _),) -> n in out, get(landing, o, ()))
        hit && push!(out, o)
    end
    return out
end

# Structural support (§9.1): a product term whose path has no structural
# connection is exactly zero, whatever its other factors. A cell of a node's
# tangent or cotangent that no path reaches holds an exact zero, so a read of
# a node without full support is tested on the value it reads (strong in the
# read, `_strong_zero`); a coefficient's inactive branch is folded into the
# term (`_guard_fold`).

# A clipped band may keep a coefficient guard when the condition is not
# decidable over its box. Track its branches, without treating cancellation
# or a numerical zero of an otherwise live coefficient as absent.
#
# `h` is `coef` as the document writes it (its hoisted form, §9.1): the same
# tree with repeated subtrees read from the hoisted observed whose
# definitions are `defs`. Each condition is taken from it, so a test reads a
# hoisted condition rather than repeating it.
function _coefficient_support(coef, h = coef, defs = _NO_DEFS)
    mask = _coefficient_support_expr(coef, h, defs)
    return mask === nothing ? nothing : _ser_expr(mask)
end

function _coefficient_support_expr(coef, h = coef, defs = _NO_DEFS)
    iszero_lit(coef) && return NumExpr(0.0)
    _holds_guard(coef) || return nothing
    h = _hoisted_form(coef, h, defs)
    if coef.op == "ifelse"
        yes, no = _coefficient_support_expr.(coef.args[2:3], h.args[2:3], Ref(defs))
        yes === nothing && no === nothing && return nothing
        return op("ifelse", h.args[1], something(yes, NumExpr(1.0)), something(no, NumExpr(1.0)))
    elseif coef.op == "*"
        ms = filter(!isnothing, _coefficient_support_expr.(coef.args, h.args, Ref(defs)))
        return isempty(ms) ? nothing : foldl((a, b) -> op("*", a, b), ms)
    elseif coef.op in ("+", "-")
        ms = _coefficient_support_expr.(coef.args, h.args, Ref(defs))
        return any(isnothing, ms) ? nothing : foldl((a, b) -> op("+", a, b), ms)
    else
        return _coefficient_support_expr(coef.args[1], h.args[1], defs)
    end
end

# Count the eager condition reads of the support expression.
function _support_conditions!(out, mask)
    mask isa OpExpr || return
    if mask.op == "ifelse"
        push!(out, mask.args[1])
    else
        foreach(a -> _support_conditions!(out, a), mask.args)
    end
    return
end

# A term `leaf(h)` (the product of a band's hoisted coefficient `h` and the
# reads it scales) with the coefficient's guards folded in (§9.1): each
# guard's condition, read from `h`, selects the term with the guard replaced
# by its branch, and an inactive literal-zero branch is the literal zero.
# `ifelse(c, a, 0) · λ` is `ifelse(c, a · λ, 0)`; a guard factor of a
# product, a negation or a quotient's numerator takes the whole term into its
# branches. Every live branch computes the operations `leaf(h)` does with the
# guard's value, so the folded term has the same value bits wherever the
# coefficient is live. Where `h` reads the guard from a hoisted observed, the
# conditions are read from its definition (`_hoisted_form`) and each live
# branch is `leaf(h)`, which has the branch's value there. An `ifelse` with
# two live branches, and a sum whose every term holds a guard, are tested once
# on the coefficient's support instead (`ifelse(s > 0, leaf(h), 0)`,
# `_coefficient_support`).
function _guard_fold(leaf, coef, h, defs = _NO_DEFS)
    iszero_lit(coef) && return 0.0
    _holds_guard(coef) || return leaf(h)
    if !(h isa OpExpr && h.op == coef.op && length(h.args) == length(coef.args))
        return _guard_fold(_ -> leaf(h), coef, _hoisted_form(coef, h, defs), defs)
    elseif coef.op in ("+", "-")
        return _support_gate(leaf, coef, h, defs)
    elseif coef.op == "ifelse" && !iszero_lit(coef.args[2]) && !iszero_lit(coef.args[3])
        # both branches live: one test of the term rather than a copy in each
        return _support_gate(leaf, coef, h, defs)
    elseif coef.op == "ifelse"
        return _sop(
            "ifelse", _ser_expr(h.args[1]),
            _guard_fold(leaf, coef.args[2], h.args[2], defs),
            _guard_fold(leaf, coef.args[3], h.args[3], defs)
        )
    elseif coef.op == "*"
        any(iszero_lit, coef.args) && return 0.0
        return _fold_factors(leaf, coef, ASTExpr[a for a in h.args], defs, 1)
    elseif coef.op == "/"
        return _guard_fold(x -> leaf(OpExpr("/", ASTExpr[x, h.args[2]])), coef.args[1], h.args[1], defs)
    else    # `neg`
        return _guard_fold(x -> leaf(OpExpr(h.op, ASTExpr[x])), coef.args[1], h.args[1], defs)
    end
end

# `leaf(h)` where the coefficient has structural support, else zero.
function _support_gate(leaf, coef, h, defs)
    sup = _coefficient_support(coef, h, defs)
    sup === nothing && return leaf(h)
    return _sop("ifelse", _sop(">", sup, 0.0), leaf(h), 0.0)
end

# The product of `hargs` with the guards of factors `j` onward folded in.
function _fold_factors(leaf, coef, hargs, defs, j)
    k = findnext(_holds_guard, coef.args, j)
    k === nothing && return leaf(OpExpr("*", hargs))
    return _guard_fold(coef.args[k], hargs[k], defs) do x
        a = copy(hargs)
        a[k] = x
        _fold_factors(leaf, coef, a, defs, k + 1)
    end
end

const _NO_DEFS = Dict{String, ASTExpr}()

# `h` where it has the shape of `coef`'s node; where `coef`'s node was hoisted
# whole, the definition `h` reads, in turn; else `coef`.
function _hoisted_form(coef::OpExpr, h, defs)
    while !(h isa OpExpr && h.op == coef.op && length(h.args) == length(coef.args))
        n = h isa VarExpr ? h.name :
            h isa OpExpr && h.op == "index" && h.args[1] isa VarExpr ? h.args[1].name : nothing
        n !== nothing && haskey(defs, n) || return coef
        h = defs[n]
    end
    return h
end

function _unguarded_box(b::Band)
    return b.guard === nothing && b.join === nothing &&
        all(((lo, hi),) -> lo <= hi, b.rows) && all(((_, lo, hi),) -> lo <= hi, b.contracted)
end

function _column_inside(b::Band, ci, shape)
    length(ci) == length(shape) || return false
    box = _index_box(b)
    for (e, n) in zip(ci, shape)
        bound = _index_bounds(e, box)
        (bound !== nothing && 1 <= bound[1] && bound[2] <= n) || return false
    end
    return true
end

function _covers_rows(b::Band, shape)
    return _unguarded_box(b) && length(b.rows) == length(shape) &&
        all(d -> b.rows[d] == (1, shape[d]), eachindex(shape))
end

function _covers_column(b::Band, ci, shape)
    _unguarded_box(b) && length(ci) == length(shape) || return false
    names = _row_names(b)
    box = _index_box(b)
    used = Set{String}()
    for (e, n) in zip(ci, shape)
        e isa IntExpr && e.value == n == 1 && continue
        shift = _shift_of(e, names)
        shift === nothing && return false
        r, c = shift
        r in used && return false
        push!(used, r)
        lo, hi = box[r]
        lo + c <= 1 && n <= hi + c || return false
    end
    return true
end

# The nodes whose tangent can have a cell with no support path, in `nodes`
# order. A single fully covering band, unguarded and read from an input or a
# node with full support, proves full support for the node, regardless of the
# other bands.
function _tangent_partial(list, nodes, byrow, ctx)
    partial = Set{String}()
    for o in nodes
        full(k) = let en = list[k]
            !(en.v in partial) && !_holds_guard(en.band.coef) && _covers_rows(en.band, get(ctx.shapes, o, Int[])) &&
                _column_inside(en.band, en.band.cidx, get(ctx.shapes, en.v, Int[]))
        end
        any(full, get(byrow, o, Int[])) || push!(partial, o)
    end
    return partial
end

# The same for a cotangent, over `nodes` in reverse node order. `covered(o,
# partial)`: whether use nodes cover node `o` (adjoint_refs.jl).
function _cotangent_partial(list, nodes, bycol, ctx; covered = (o, partial) -> false)
    partial = Set{String}()
    for o in nodes
        full(k) = let en = list[k]
            !(en.u in partial) && !_holds_guard(en.band.coef) && _covers_column(en.band, en.band.cidx, get(ctx.shapes, o, Int[]))
        end
        (any(full, get(bycol, o, Int[])) || covered(o, partial)) || push!(partial, o)
    end
    return partial
end

# Declare a node's tangent or cotangent (§9.1): an observed `{"type":
# "unknown"}` with the observed's declared shape when it has one, else, when
# its extents (read off its definition) are not scalar, the `jcax<size>`
# axis index sets of those extents (§8.1's naming rule, added to the
# document's index sets as the hoisted observed's are), defined by a
# bare-LHS equation.
function _node!(doc, m, sv::SysView, ctx, name::String, o::String, rhs)
    d = OrderedDict{String, Any}("type" => "unknown")
    var = get(sv.variables, o, nothing)
    shp = var === nothing ? nothing : var.shape
    if shp !== nothing && !isempty(shp)
        d["shape"] = Any[x for x in shp]
    else
        ext = get(ctx.shapes, o, Int[])
        isempty(ext) || (get!(OrderedDict{String, Any}, doc, "index_sets"); d["shape"] = Any[_axis_name!(doc, n) for n in ext])
    end
    m["variables"][name] = d
    push!(m["equations"], OrderedDict{String, Any}("lhs" => name, "rhs" => rhs))
    return
end

# A tangent `Σ a_k · dir[col_k]` over a row's bands `ks` (indices into `list`,
# coefficients `coefs`), written as §9.2 writes an output: `dir(en)` the name
# a column reads (an input or a node's tangent), `axis(en)` its ghost rule.
function _gather_sum(list, coefs, ks, dir, axis, ctx, like::String, strong, partial, defs)
    terms = Any[]
    for k in ks
        en = list[k]
        t = _jvp_term(en, coefs[k], dir(en), ctx, axis(en); strong = strong(en), partial = en.v in partial, defs)
        t === nothing || push!(terms, t)
    end
    return isempty(terms) ? _zeros(ctx, like) : _sfold("+", terms)
end

# The §9.2 / §9.3 documents over a pass without an active recurrence.
function _jvp_document(sv::SysView, pp::_ProductPass, forcing; cse::Bool = true, cse_min_nodes::Int = 12)
    wrt = pp.wrt
    list = _band_list(pp)
    byrow = Dict{String, Vector{Int}}()
    for (k, en) in enumerate(list)
        push!(get!(byrow, en.u, Int[]), k)
    end
    axis(en) = _is_node(pp, en.v) ? :states : wrt
    # Folding can reuse the coefficient's condition in the same term (§9.1).
    doc, m, ctx, coefs, defs = _product_base(
        sv, "JvpEval", list, cse, cse_min_nodes; ctx = pp.st.ctx, intermediates = false,
        support_entries = JacEntry[]
    )
    taken = _doc_names(doc)
    vin = OrderedDict{String, String}(c => _iofresh!(taken, "_v_$c") for c in _column_vars(sv, wrt, forcing))
    vdot = OrderedDict{String, String}(o => _iofresh!(taken, "_vdot_$o") for o in pp.nodes)
    out = OrderedDict{String, String}(r => _iofresh!(taken, "_jvp_$r") for r in view_states(sv))
    for (c, nm) in vin
        _declare!(m, sv, ctx, nm, c, nothing)
    end
    dir(en) = _is_node(pp, en.v) ? vdot[en.v] : vin[en.v]
    strong(en) = _strong_gather(pp, en)
    partial = _tangent_partial(list, pp.nodes, byrow, ctx)
    for o in pp.nodes
        _node!(doc, m, sv, ctx, vdot[o], o, _gather_sum(list, coefs, get(byrow, o, Int[]), dir, axis, ctx, o, strong, partial, defs))
    end
    nr = length(pp.rows)
    _outputs!(
        m, sv, ctx, out,
        k -> _jvp_term(
            list[k], coefs[k], dir(list[k]), ctx, axis(list[k]);
            strong = strong(list[k]), partial = list[k].v in partial
        ),
        ((k, list[k].u) for k in 1:nr)
    )
    return _finish_derived!(doc, sv, "JvpEval"), (model = "JvpEval", v = vin, jvp = out)
end

function _vjp_document(sv::SysView, pp::_ProductPass, forcing; cse::Bool = true, cse_min_nodes::Int = 12)
    wrt = pp.wrt
    list = _band_list(pp)
    doc, m, ctx, coefs, defs = _product_base(
        sv, "VjpEval", list, cse, cse_min_nodes; ctx = pp.st.ctx, intermediates = false,
        reads = _uses_reads(pp)
    )
    ctx = _uses_ctx(ctx, pp.uses)
    taken = _doc_names(doc)
    lam = OrderedDict{String, String}(r => _iofresh!(taken, "_lam_$r") for r in view_states(sv))
    vbar = OrderedDict{String, String}(o => _iofresh!(taken, "_vbar_$o") for o in pp.rev)
    out = OrderedDict{String, String}(c => _iofresh!(taken, "_vjp_$c") for c in _column_vars(sv, wrt, forcing))
    for (r, nm) in lam
        _declare!(m, sv, ctx, nm, r, nothing)
    end
    cot(en) = _sread(_is_node(pp, en.u) ? vbar[en.u] : lam[en.u], _rho(en.band))
    landing = _use_landing(pp)
    gn = _guarded_nodes(list, pp.rev; landing)
    bycol = Dict{String, Vector{Int}}()
    for (k, en) in enumerate(list)
        push!(get!(bycol, en.v, Int[]), k)
    end
    # a use node's adjoint terms land on its argument columns (§9.3), after
    # the bands', use nodes in node order
    L = ctx.refs
    covered(o, ps) = any(
        ((n, _, _),) -> !(n in ps) && _use_covers(L, pp.uses[n], o, get(ctx.shapes, o, Int[])),
        get(landing, o, ())
    )
    adj(c) = Any[_adjoint_term(L, pp.uses[n], p, vbar[n], n in gn) for (n, p, _) in get(landing, c, ())]
    partial = _cotangent_partial(list, pp.rev, bycol, ctx; covered)
    term(k, a) = _vjp_term_read(
        list[k], coefs[k], cot(list[k]), ctx, a, taken;
        strong = list[k].u in gn || list[k].u in partial, sweep = true, defs
    )
    for o in pp.rev
        terms = Any[]
        for k in get(bycol, o, Int[])
            t = term(k, :states)
            t === nothing || push!(terms, t)
        end
        append!(terms, adj(o))
        _node!(doc, m, sv, ctx, vbar[o], o, isempty(terms) ? _zeros(ctx, o) : _sfold("+", terms))
    end
    _outputs!(
        m, sv, ctx, out, k -> term(k, wrt),
        ((k, en.v) for (k, en) in enumerate(list) if !_is_node(pp, en.v)); extra = adj
    )
    return _finish_derived!(doc, sv, "VjpEval"), (model = "VjpEval", lam = lam, vjp = out)
end

# ── second order (§9.4) by forward-over-reverse through the nodes ───────────

# The second-order bands of a pair (§9.4): for each band of the first pass's
# band list, in order, the bands of its coefficient with respect to every
# column of the second pass it reads (a target or a column observed of that
# pass, in code-point order), nothing composed. The second pass's column
# observed a column index needs are inlined into the coefficient first.
function _second_direct(st2::_Steps, a2::Symbol, list1, ctx::Ctx)
    out = JacEntry2[]
    for en in list1
        b = en.band
        n = length(b.cidx)
        coef = isempty(st2.inline) ? b.coef : _with_layer(ctx.refs) do
                inline_observed(
                    b.coef, st2.inline; shapes = ctx.shapes, axes = ctx.axes,
                    rank_obs = st2.obs, scalars = st2.scalars
                )
        end
        b0 = coef === b.coef ? b : _rebuild(b; coef = coef)
        for x in sort!(String[v for v in free_variables(coef) if v in st2.targets || v in st2.cols])
            for y in merge_bands(_coef_bands(b0, x, ctx))
                push!(out, JacEntry2(en.u, en.v, x, normalize_band(y), n))
            end
        end
    end
    if _closed_axis(a2)
        foreach(en -> en.w in st2.targets && _check_closed_col2(en), out)
    end
    t = _Interner()
    return JacEntry2[JacEntry2(en.u, en.v, en.w, _intern_band(t, en.band), en.ncol) for en in out]
end

# The §9.4 contraction without an active recurrence: per stage, the tangent
# of the stage vector and the cotangent of the stage cotangent through the
# first pass's nodes; the second-order bands contracted with them, scattered
# by their second column (the first, `:symmetric`) onto an output or the
# second-order cotangent `_hbar_<o>` of a second-pass node, which that
# pass's direct bands carry back to its columns.
function _hvp_reverse(
        sv::SysView, info, (a1, a2)::Tuple{Symbol, Symbol}, forcing, stages::Int,
        form::Symbol, model::String, cse::Bool, cse_min::Int
    )
    p1 = _product_pass(sv, a1, forcing, info)
    st2 = a2 == a1 ? p1.st : _product_steps(sv, a2, forcing, info)
    shapes = merge(p1.st.ctx.shapes, st2.ctx.shapes)
    c0 = p1.st.ctx
    ctx = Ctx(c0.index_sets, shapes, c0.params, c0.refs, c0.origins, c0.axes)
    list1 = _band_list(p1)
    e2 = _second_direct(st2, a2, list1, ctx)
    sym = form == :symmetric
    # the column each second-order band scatters by, and the one it gathers
    scat(en) = sym ? en.v : en.w
    # the second pass's nodes: those a second-order band scatters onto, and
    # every node their direct bands reach in that pass
    seeds = sort!(unique(String[scat(en) for en in e2 if scat(en) in st2.cols]))
    rows2 = _node_closure(st2, JacEntry[], seeds)
    _check_product_columns(a2, st2, Iterators.flatten(values(rows2)))
    _, rev2 = _node_orders(rows2)
    if sym
        for en in e2
            en.w in p1.st.cols && !_is_node(p1, en.w) && throw(
                BandError(
                    "second-order band of `$(en.u)` reads observed `$(en.w)`, which no first-order " *
                        "band reaches (esm-jacobian-spec.md §9.4)"
                )
            )
        end
    end
    # Only the tangents and cotangents the contraction reads (§9.4): the
    # first-pass nodes a second-order band gathers, with every node they
    # depend on, and the nodes that are a second-order band's row, with every
    # node that reads them.
    gath(en) = sym ? en.w : en.v
    tanset = _node_reach(p1, String[gath(en) for en in e2 if _is_node(p1, gath(en))], :down)
    cotset = _node_reach(p1, String[en.u for en in e2 if _is_node(p1, en.u)], :up)
    tnodes = String[o for o in p1.nodes if o in tanset]
    cnodes = String[o for o in p1.rev if o in cotset]
    # the first list's bands they read: a tangent's own, and those onto a
    # cotangent's node
    sel = JacEntry[en for en in list1 if en.u in tanset || en.v in cotset]
    pos = IdDict{JacEntry, Int}()
    for (k, en) in enumerate(sel)
        pos[en] = k
    end
    # the back bands; when the passes are one, a node's bands are the first
    # pass's, and those already listed are read from the first list
    back_src = JacEntry[]
    for o in rev2
        append!(back_src, a2 == a1 && _is_node(p1, o) ? p1.node_rows[o] : rows2[o])
    end
    list2 = JacEntry[en for en in back_src if !haskey(pos, en)]
    n2, ns = length(e2), length(sel)
    doc, m, _, coefs, defs = _product_base(
        sv, model, vcat(JacEntry[JacEntry(en.u, en.v, en.band) for en in e2], sel, list2),
        cse, cse_min; ctx = ctx, intermediates = false
    )
    c2s = coefs[1:n2]
    c1s = coefs[(n2 + 1):(n2 + ns)]
    back = Tuple{JacEntry, ASTExpr}[]
    k2 = n2 + ns
    for en in back_src
        if haskey(pos, en)
            push!(back, (en, c1s[pos[en]]))
        else
            k2 += 1
            push!(back, (en, coefs[k2]))
        end
    end
    taken = _doc_names(doc)
    states = view_states(sv)
    cols1 = a1 == :time ? ["t"] : states
    mu = OrderedDict{String, String}[]
    w = OrderedDict{String, String}[]
    for i in 1:stages
        push!(mu, OrderedDict{String, String}(r => _iofresh!(taken, "_mu$(i)_$r") for r in states))
        push!(w, OrderedDict{String, String}(c => _iofresh!(taken, "_w$(i)_$c") for c in cols1))
    end
    vdot = OrderedDict{String, String}[]
    vbar = OrderedDict{String, String}[]
    for i in 1:stages
        push!(vdot, OrderedDict{String, String}(o => _iofresh!(taken, "_vdot$(i)_$o") for o in tnodes))
        push!(vbar, OrderedDict{String, String}(o => _iofresh!(taken, "_vbar$(i)_$o") for o in cnodes))
    end
    hbar = OrderedDict{String, String}(o => _iofresh!(taken, "_hbar_$o") for o in rev2)
    cols2 = sym ? states : _column_vars(sv, a2, forcing)
    out = OrderedDict{String, String}(c => _iofresh!(taken, "_hvp_$c") for c in cols2)
    for i in 1:stages
        for (r, nm) in mu[i]
            _declare!(m, sv, ctx, nm, r, nothing)
        end
        for (c, nm) in w[i]
            _declare!(m, sv, ctx, nm, c, nothing)
        end
    end
    byrow = Dict{String, Vector{Int}}()
    bycol = Dict{String, Vector{Int}}()
    for (k, en) in enumerate(sel)
        push!(get!(byrow, en.u, Int[]), k)
        push!(get!(bycol, en.v, Int[]), k)
    end
    node1(v) = _is_node(p1, v)
    strong1(en) = _strong_gather(p1, en)
    g1 = _guarded_nodes(sel, cnodes)
    axis1(en) = node1(en.v) ? :states : a1
    node2(v) = haskey(rows2, v)
    at2 = Dict{String, Vector{Int}}()
    atback = Dict{String, Vector{Int}}()
    for (k, en) in enumerate(e2)
        push!(get!(at2, scat(en), Int[]), k)
    end
    for (k, (en, _)) in enumerate(back)
        push!(get!(atback, en.v, Int[]), k)
    end
    # Structural support (§9.1): the nodes that can have a cell no path
    # reaches, whose reads are strong
    tpartial = _tangent_partial(sel, tnodes, byrow, ctx)
    cpartial = _cotangent_partial(sel, cnodes, bycol, ctx)
    hpartial = Set{String}()
    for o in rev2
        shape = get(ctx.shapes, o, Int[])
        full2(k) = let en = e2[k], ci = sym ? col2_idx(e2[k]) : col_idx(e2[k])
            v = gath(en)
            !(en.u in cpartial) && !(v in tpartial) && !_holds_guard(en.band.coef) &&
                _column_inside(en.band, ci, get(ctx.shapes, v, Int[])) &&
                _covers_column(en.band, sym ? col_idx(en) : col2_idx(en), shape)
        end
        fullback(k) = let en = back[k][1]
            !(en.u in hpartial) && !_holds_guard(en.band.coef) && _covers_column(en.band, en.band.cidx, shape)
        end
        any(full2, get(at2, o, Int[])) || any(fullback, get(atback, o, Int[])) || push!(hpartial, o)
    end
    for i in 1:stages
        dir(en) = node1(en.v) ? vdot[i][en.v] : w[i][en.v]
        for o in tnodes
            _node!(doc, m, sv, ctx, vdot[i][o], o, _gather_sum(sel, c1s, get(byrow, o, Int[]), dir, axis1, ctx, o, strong1, tpartial, defs))
        end
        for o in cnodes
            terms = Any[]
            for k in get(bycol, o, Int[])
                en = sel[k]
                cr = _sread(node1(en.u) ? vbar[i][en.u] : mu[i][en.u], _rho(en.band))
                t = _vjp_term_read(
                    en, c1s[k], cr, ctx, :states, taken;
                    strong = en.u in g1 || en.u in cpartial, sweep = true, defs
                )
                t === nothing || push!(terms, t)
            end
            _node!(doc, m, sv, ctx, vbar[i][o], o, isempty(terms) ? _zeros(ctx, o) : _sfold("+", terms))
        end
    end
    cot(i, en) = _sread(node1(en.u) ? vbar[i][en.u] : mu[i][en.u], _rho(en.band))
    dirr(i, v, ci) = _sread(node1(v) ? vdot[i][v] : w[i][v], Any[_ser_expr(e) for e in ci])
    # guards (§9.1): a second-order coefficient with a guard is strong over
    # a node's tangent it multiplies, and a cotangent a guard can make zero
    # is strong over the rest of its product
    function sz(c2, z1, x, body)
        z1 && (body = _strong_zero(_ser_expr(c2), body))
        return x === nothing ? body : _strong_zero(x, body)
    end
    zc(en, v) = _holds_guard(en.band.coef) && node1(v)
    function term2(k)
        en = e2[k]
        b = en.band
        coef = c2s[k]
        ci, c2 = col_idx(en), col2_idx(en)
        outv, sci = sym ? (en.v, ci) : (en.w, c2)
        inv, gci = sym ? (en.w, c2) : (en.v, ci)
        ga = sym || node1(inv) ? :states : a1
        sa = sym || node2(outv) ? :states : a2
        shape1 = get(ctx.shapes, inv, Int[])
        g = if _has_names(b)
            _ghost_conjuncts(b, inv, gci, shape1, ga)
        else
            _point_in_extent(b, inv, gci, shape1, ga) || return nothing
            Tuple{Any, Set{String}}[]
        end
        bodynames = union(_names_of((coef, ci..., c2...)), _row_names(b))
        gz = en.u in g1
        # strong in a read of a node without full support (§9.1)
        cz = gz || en.u in cpartial
        dz(i, v, ci, p) = v in tpartial ? _strong_zero(dirr(i, v, ci), p) : p
        # the term with second-order coefficient `x`; the coefficient's
        # guards are folded in (§9.1)
        function leaf(x)
            !sym || return _sfold(
                "+", [
                    sz(
                        x, zc(en, en.w), cz ? cot(i, en) : nothing,
                        dz(i, en.w, c2, _sop("*", cot(i, en), _ser_expr(x), dirr(i, en.w, c2)))
                    ) for i in 1:stages
                ]
            )
            mm = _sfold(
                "+", [
                    (p = dz(i, en.v, ci, _sop("*", cot(i, en), dirr(i, en.v, ci))); cz ? _strong_zero(cot(i, en), p) : p)
                        for i in 1:stages
                ]
            )
            mz = cz || en.v in tpartial
            return sz(x, zc(en, en.v), mz ? deepcopy(mm) : nothing, _sop("*", _ser_expr(x), mm))
        end
        body = _guard_fold(leaf, b.coef, coef, defs)
        return _scatter_term(
            b, coef, outv, sci, get(ctx.shapes, outv, Int[]), sa, g,
            body, bodynames, taken; ctx = ctx
        )
    end
    # the second-pass nodes whose second-order cotangent a guard can make
    # zero: a second-order band with a guard or read from a cotangent a guard
    # can make zero lands on it, or a back band with a guard or read from such
    # a node; the back terms read from it are strong in it
    g2 = Set{String}()
    for o in rev2
        hit = any(k -> _holds_guard(e2[k].band.coef) || e2[k].u in g1, get(at2, o, Int[])) ||
            any(k -> _holds_guard(back[k][1].band.coef) || back[k][1].u in g2, get(atback, o, Int[]))
        hit && push!(g2, o)
    end
    function back_term(k, a)
        en, coef = back[k]
        idx = _rho(en.band)
        return _vjp_term_read(
            en, coef, _sread(hbar[en.u], idx), ctx, a, taken;
            strong = en.u in g2 || en.u in hpartial, sweep = true, defs
        )
    end
    for o in rev2
        i2, ib = get(at2, o, Int[]), get(atback, o, Int[])
        terms = Any[]
        for k in i2
            t = term2(k)
            t === nothing || push!(terms, t)
        end
        for k in ib
            t = back_term(k, :states)
            t === nothing || push!(terms, t)
        end
        _node!(doc, m, sv, ctx, hbar[o], o, isempty(terms) ? _zeros(ctx, o) : _sfold("+", terms))
    end
    owner = vcat(
        Tuple{Int, String}[(k, scat(e2[k])) for k in 1:n2 if !node2(scat(e2[k]))],
        Tuple{Int, String}[(n2 + k, en.v) for (k, (en, _)) in enumerate(back) if !node2(en.v)]
    )
    _outputs!(m, sv, ctx, out, k -> k <= n2 ? term2(k) : back_term(k - n2, sym ? :states : a2), owner)
    return _finish_derived!(doc, sv, model), (model = model, mu = mu, w = w, hvp = out)
end

function _check_hvp_args(a1::Symbol, a2::Symbol, form::Symbol, stages::Int)
    form in (:contract, :symmetric) ||
        throw(ArgumentError("form must be :contract or :symmetric, got :$form"))
    form == :symmetric && (a1, a2) != (:states, :states) && throw(
        ArgumentError("form = :symmetric needs a (:states, :states) pair, got ($a1, $a2)")
    )
    stages >= 1 || throw(ArgumentError("a contraction needs at least one stage, got $stages"))
    return
end

# The §4.4 contraction through an active recurrence (§9.7): the sweeps over
# the extended systems of the pair.
function _hvp_document(
        sv::SysView, entries::Vector{JacEntry2}, (a1, a2)::Tuple{Symbol, Symbol}, forcing,
        stages::Int; form::Symbol = :contract, cse::Bool = true, cse_min_nodes::Int = 12,
        memo::_FirstOrder = _FirstOrder()
    )
    _check_hvp_args(a1, a2, form, stages)
    model = form == :contract ? "HvpEval" : "HvpEvalSymmetric"
    pe = _pair_extended(sv, a1, a2, forcing, memo)
    pe === nothing && throw(ArgumentError("no active recurrence: the contraction is `_hvp_reverse`'s"))
    return _hvp_sweeps(sv, entries, pe, (a1, a2), forcing, stages, form, model, cse, cse_min_nodes)
end

# ── recurrences: tangent and adjoint sweeps (§9.7) ───────────────────────────

# The extended system of axis `wrt` (§4.5): with an active recurrence the
# document is the §9.7 sweeps over it, never the materialized bands (the
# sweeps need no transfer recurrence); without one its `rows` are
# `jacobian_bands`'s list.
_first_pass(sv::SysView, wrt::Symbol, forcing) =
    _extended_pass(sv, _ctx(sv), _observed_defs(sv), wrt, forcing, String[]; companions = true)

# The two extended systems of a pair with an active recurrence: the first
# axis's (seeded with the second axis's targets, as `jacobian_bands2`
# differentiates it — `memo` shares that pass) and the second axis's (its
# recurrence rows carry the adjoint back to the second axis's columns), both
# over the recurrences that move with either axis. `nothing` without one.
function _pair_extended(sv::SysView, a1::Symbol, a2::Symbol, forcing, memo::_FirstOrder)
    info = _rec_info!(memo, sv)
    isempty(info.recs) && return nothing
    obs = info.obs
    t1 = _targets(sv, a1, forcing, obs)
    t2 = _targets(sv, a2, forcing, obs)
    e1 = _first_order_ext!(memo, sv, a1, a2, forcing, t2)
    isempty(e1.recurrences) && return nothing
    e2 = a1 == a2 ? e1 : _first_order_ext!(memo, sv, a2, a1, forcing, t1)
    return e1, e2
end

# §9.1's ghost rule for a read of `v` at `ci` from band `b`, as expression
# conjuncts over the substituted indices `ci_sub` (the forcing axis refuses).
function _ghost_exprs(b::Band, v::String, ci, ci_sub, shape::Vector{Int}, wrt::Symbol)
    out = ASTExpr[]
    _needs_ghost(b, v, ci, shape, wrt) || return out
    for (e, n) in zip(ci_sub, shape)
        push!(out, op(">=", e, lit(1)))
        push!(out, op("<=", e, lit(n)))
    end
    return out
end

# Declare an intermediate of the product document (§9.7): an observed
# unknown shaped like recurrence `like`, defined by `name ~ rhs`.
function _observe!(m, sv::SysView, name::String, like::String, rhs)
    shape = something(sv.variables[like].shape, Any[])
    m["variables"][name] = OrderedDict{String, Any}(
        "type" => "unknown", "shape" => Any[string(x) for x in shape]
    )
    push!(m["equations"], OrderedDict{String, Any}("lhs" => name, "rhs" => rhs))
    return
end

# The forward sweep variable of `rec` (`target`): its own bands among `rows`
# (with their hoisted coefficients), reading a target column through `dir`
# and another recurrence's sweep through `sweeps`.
function _tangent(rec::Recurrence, rows, coefs, target::String, dir, sweeps, ctx, wrt::Symbol)
    own = Band[]
    cols = String[]
    for (en, c) in zip(rows, coefs)
        en.u == rec.name || continue
        push!(own, _rebuild(en.band; coef = c))
        push!(cols, en.v)
    end
    function col(b, c, ci)
        shape = get(ctx.shapes, c, Int[])
        nm, w = haskey(sweeps, c) ? (sweeps[c], :states) : (dir[c], wrt)
        return _index(nm, ci), _ghost_exprs(b, c, b.cidx, ci, shape, w)
    end
    return _ser_expr(_forward_sweep(rec, own, cols, target, col, lit(0)))
end

# The adjoint sweep variable of `rec` (`target`, reversed axis) fed by the
# cotangent source `src`: `rec`'s self bands among `rows`.
function _adjoint(rec::Recurrence, rows, coefs, target::String, src::String)
    own = Band[
        _rebuild(en.band; coef = c) for (en, c) in zip(rows, coefs)
            if en.u == rec.name && en.v == rec.name
    ]
    src_read = _reversed_read(rec, src, rec.frame)
    return _ser_expr(_adjoint_sweep(rec, own, target, src_read, lit(0)))
end

# A cotangent read at the row point of `b`: a plain input (a state row) or a
# reversed adjoint sweep (a recurrence row).
function _cot_read(b::Band, u::String, plain, rev, ext::ExtendedBands)
    rec = _recurrence(ext, u)
    rec !== nothing && haskey(rev, u) && return _ser_expr(_reversed_read(rec, rev[u], b.ridx))
    return _sread(plain[u], _rho(b))
end

# The cotangent source of recurrence `v`: Σ over the bands reading `v` (other
# than `v`'s own) of `coef · λ[row]`, scattered onto `v`'s cells (an
# equality-filter scatter, §9.3); zero when none reads it.
function _cot_source(v::String, entries, coefs, lam, rev, ext::ExtendedBands, ctx, taken)
    terms = Any[]
    for (en, c) in zip(entries, coefs)
        (en.v != v || en.u == v) && continue
        t = _vjp_term_read(en, c, _cot_read(en.band, en.u, lam, rev, ext), ctx, :states, taken)
        t === nothing || push!(terms, t)
    end
    return isempty(terms) ? _zeros(ctx, v) : _sfold("+", terms)
end

_rec_names(taken::Set{String}, ext::ExtendedBands, tag::String) = OrderedDict{String, String}(
    r.name => _iofresh!(taken, "_$(tag)_$(r.name)") for r in ext.recurrences
)

function _jvp_sweeps(sv::SysView, ext::ExtendedBands, wrt::Symbol, forcing, cse::Bool, cse_min_nodes::Int)
    every = vcat(ext.rows, ext.rec_rows)
    doc, m, ctx, coefs = _product_base(sv, "JvpEval", every, cse, cse_min_nodes; forcing = forcing)
    taken = _doc_names(doc)
    vin = OrderedDict{String, String}(c => _iofresh!(taken, "_v_$c") for c in _column_vars(sv, wrt, forcing))
    vdot = _rec_names(taken, ext, "vdot")
    out = OrderedDict{String, String}(r => _iofresh!(taken, "_jvp_$r") for r in view_states(sv))
    for (c, nm) in vin
        _declare!(m, sv, ctx, nm, c, nothing)
    end
    nrow = length(ext.rows)
    for rec in ext.recurrences
        t = _tangent(
            rec, every[(nrow + 1):end], coefs[(nrow + 1):end], vdot[rec.name], vin, vdot, ctx, wrt
        )
        _observe!(m, sv, vdot[rec.name], rec.name, t)
    end
    function term(k)
        en = ext.rows[k]
        haskey(vdot, en.v) && return _jvp_term(en, coefs[k], vdot[en.v], ctx, :states)
        return _jvp_term(en, coefs[k], vin[en.v], ctx, wrt)
    end
    _outputs!(m, sv, ctx, out, term, ((k, en.u) for (k, en) in enumerate(ext.rows)))
    return _finish_derived!(doc, sv, "JvpEval"), (model = "JvpEval", v = vin, jvp = out)
end

function _vjp_sweeps(sv::SysView, ext::ExtendedBands, wrt::Symbol, forcing, cse::Bool, cse_min_nodes::Int)
    every = vcat(ext.rows, ext.rec_rows)
    doc, m, ctx, coefs = _product_base(sv, "VjpEval", every, cse, cse_min_nodes; forcing = forcing)
    taken = _doc_names(doc)
    lam = OrderedDict{String, String}(r => _iofresh!(taken, "_lam_$r") for r in view_states(sv))
    vbar = _rec_names(taken, ext, "vbar")
    vrev = _rec_names(taken, ext, "vrev")
    out = OrderedDict{String, String}(c => _iofresh!(taken, "_vjp_$c") for c in _column_vars(sv, wrt, forcing))
    for (r, nm) in lam
        _declare!(m, sv, ctx, nm, r, nothing)
    end
    nrow = length(ext.rows)
    for rec in ext.recurrences
        v = rec.name
        _observe!(m, sv, vbar[v], v, _cot_source(v, every, coefs, lam, vrev, ext, ctx, taken))
        _observe!(
            m, sv, vrev[v], v,
            _adjoint(rec, every[(nrow + 1):end], coefs[(nrow + 1):end], vrev[v], vbar[v])
        )
    end
    function term(k)
        en = every[k]
        lr = _cot_read(en.band, en.u, lam, vrev, ext)
        return _vjp_term_read(en, coefs[k], lr, ctx, wrt, taken)
    end
    _outputs!(m, sv, ctx, out, term, ((k, en.v) for (k, en) in enumerate(every)))
    return _finish_derived!(doc, sv, "VjpEval"), (model = "VjpEval", lam = lam, vjp = out)
end

# The §4.4 contraction through recurrences (§9.7): per stage i, the tangent
# sweep of w_i and the adjoint sweep of μ_i over the first axis's extended
# system make the contraction's M read a recurrence row's cotangent and a
# recurrence column's direction; the second-order bands scattered onto a
# recurrence column feed one more adjoint sweep Ĥ, which the second axis's
# recurrence rows carry back to its columns.
function _hvp_sweeps(
        sv::SysView, entries::Vector{JacEntry2}, pe, (a1, a2)::Tuple{Symbol, Symbol}, forcing,
        stages::Int, form::Symbol, model::String, cse::Bool, cse_min::Int
    )
    e1, e2 = pe
    first_ = vcat(e1.rows, e1.rec_rows)
    nrow = length(e1.rows)
    # on a pair of one axis the second pass IS the first: its recurrence rows
    # (and their hoisted coefficients) are shared, not emitted twice
    shared = e2 === e1
    back = shared ? first_[(nrow + 1):end] : copy(e2.rec_rows)
    n2 = length(entries)
    nf = length(first_)
    doc, m, ctx, coefs = _product_base(
        sv, model,
        vcat(JacEntry[JacEntry(en.u, en.v, en.band) for en in entries], first_, shared ? JacEntry[] : back),
        cse, cse_min; forcing = forcing
    )
    c2s = coefs[1:n2]
    c1s = coefs[(n2 + 1):(n2 + nf)]
    cbs = shared ? c1s[(nrow + 1):end] : coefs[(n2 + nf + 1):end]
    taken = _doc_names(doc)
    states = view_states(sv)
    cols1 = a1 == :time ? ["t"] : states
    mu = OrderedDict{String, String}[]
    w = OrderedDict{String, String}[]
    for i in 1:stages
        push!(mu, OrderedDict{String, String}(r => _iofresh!(taken, "_mu$(i)_$r") for r in states))
        push!(w, OrderedDict{String, String}(c => _iofresh!(taken, "_w$(i)_$c") for c in cols1))
    end
    vdot = OrderedDict{String, String}[]
    vbar = OrderedDict{String, String}[]
    vrev = OrderedDict{String, String}[]
    for i in 1:stages
        push!(vdot, _rec_names(taken, e1, "vdot$i"))
        push!(vbar, _rec_names(taken, e1, "vbar$i"))
        push!(vrev, _rec_names(taken, e1, "vrev$i"))
    end
    hbar = _rec_names(taken, e1, "hbar")
    hrev = _rec_names(taken, e1, "hrev")
    cols2 = form == :contract ? _column_vars(sv, a2, forcing) : states
    out = OrderedDict{String, String}(c => _iofresh!(taken, "_hvp_$c") for c in cols2)
    for i in 1:stages
        for (r, nm) in mu[i]
            _declare!(m, sv, ctx, nm, r, nothing)
        end
        for (c, nm) in w[i]
            _declare!(m, sv, ctx, nm, c, nothing)
        end
    end
    own1, oc1 = first_[(nrow + 1):end], c1s[(nrow + 1):end]
    for i in 1:stages, rec in e1.recurrences
        v = rec.name
        _observe!(m, sv, vdot[i][v], v, _tangent(rec, own1, oc1, vdot[i][v], w[i], vdot[i], ctx, a1))
        _observe!(m, sv, vbar[i][v], v, _cot_source(v, first_, c1s, mu[i], vrev[i], e1, ctx, taken))
        _observe!(m, sv, vrev[i][v], v, _adjoint(rec, own1, oc1, vrev[i][v], vbar[i][v]))
    end
    cot(i, b, u) = _cot_read(b, u, mu[i], vrev[i], e1)
    dirr(i, v, ci) = _sread(haskey(vdot[i], v) ? vdot[i][v] : w[i][v], Any[_ser_expr(e) for e in ci])
    axis(v, a) = _is_recurrence(e1, v) ? :states : a
    function term2(k)
        en = entries[k]
        b = en.band
        coef = c2s[k]
        ci, c2 = col_idx(en), col2_idx(en)
        bodynames = union(_names_of((coef, ci..., c2...)), _row_names(b))
        if form == :contract
            mm = _sfold("+", [_sop("*", cot(i, b, en.u), dirr(i, en.v, ci)) for i in 1:stages])
            shape1 = get(ctx.shapes, en.v, Int[])
            a = axis(en.v, a1)
            g = if _has_names(b)
                _ghost_conjuncts(b, en.v, ci, shape1, a)
            else
                _point_in_extent(b, en.v, ci, shape1, a) || return nothing
                Tuple{Any, Set{String}}[]
            end
            return _scatter_term(
                b, coef, en.w, c2, get(ctx.shapes, en.w, Int[]), axis(en.w, a2), g,
                _sop("*", _ser_expr(coef), mm), bodynames, taken
            )
        end
        body = _sfold(
            "+", [_sop("*", cot(i, b, en.u), _ser_expr(coef), dirr(i, en.w, c2)) for i in 1:stages]
        )
        shape2 = get(ctx.shapes, en.w, Int[])
        g = if _has_names(b)
            _ghost_conjuncts(b, en.w, c2, shape2, :states)
        else
            _point_in_extent(b, en.w, c2, shape2, :states) || return nothing
            Tuple{Any, Set{String}}[]
        end
        return _scatter_term(
            b, coef, en.v, ci, get(ctx.shapes, en.v, Int[]), :states, g, body, bodynames, taken
        )
    end
    owner2 = String[form == :contract ? en.w : en.v for en in entries]
    function back_term(k)
        en = back[k]
        lr = _cot_read(en.band, en.u, Dict{String, String}(), hrev, e2)
        return _vjp_term_read(en, cbs[k], lr, ctx, axis(en.v, a2), taken)
    end
    for rec in e1.recurrences
        v = rec.name
        terms = Any[]
        for k in 1:n2
            owner2[k] == v || continue
            t = term2(k)
            t === nothing || push!(terms, t)
        end
        for (k, en) in enumerate(back)
            (en.v == v && en.u != v) || continue
            t = back_term(k)
            t === nothing || push!(terms, t)
        end
        _observe!(m, sv, hbar[v], v, isempty(terms) ? _zeros(ctx, v) : _sfold("+", terms))
        _observe!(m, sv, hrev[v], v, _adjoint(rec, back, cbs, hrev[v], hbar[v]))
    end
    owner = vcat(
        Tuple{Int, String}[(k, owner2[k]) for k in 1:n2],
        Tuple{Int, String}[(n2 + k, en.v) for (k, en) in enumerate(back)]
    )
    _outputs!(m, sv, ctx, out, k -> k <= n2 ? term2(k) : back_term(k - n2), owner)
    return _finish_derived!(doc, sv, model), (model = model, mu = mu, w = w, hvp = out)
end

"""
    jvp_document(input; wrt = :states, model_name = nothing, forcing = nothing,
                 cse = true) -> (doc, io)
    vjp_document(input; …) -> (doc, io)

The product documents of esm-jacobian-spec.md §9.2 / §9.3 for one
first-order axis: a derived ESM document (model `"JvpEval"` / `"VjpEval"`)
whose right-hand side, evaluated by an unmodified EarthSciAST evaluator at
`(u, inputs, p, t)`, leaves `J v` (resp. `Jᵀ λ`) in the derivative slots of
its outputs. `input` is an `EsmFile` or a `FlattenedSystem`, as for
[`jacobian_bands`](@ref).

`io` names the inputs and outputs: `io.v` maps each column variable to its
direction input and `io.jvp` each state to its output (`io.lam` / `io.vjp`
for `vjp_document`). The consumer writes the inputs into the evaluator's
state slots beside the source states and reads the outputs from `du`
through the evaluator's variable map.

A `VjpEval` document is an equality-filtered `faq` scatter: correct under
any evaluator, linear-time only under one that implements §9.3's
equality-filter scatter.
"""
function jvp_document(
        input; wrt::Symbol = :states, model_name = nothing, forcing = nothing,
        cse::Bool = true, cse_min_nodes::Int = 12, data_sources = nothing, parameters = nothing
    )
    sv, _ = _sv_src(input, model_name; data_sources = data_sources, parameters = parameters)
    _check_axis(wrt)
    info = _rec_info(sv)
    _through_recurrence(info, _targets(sv, wrt, forcing, info.obs)) &&
        return _jvp_sweeps(sv, _first_pass(sv, wrt, forcing), wrt, forcing, cse, cse_min_nodes)
    sw = _sum_view(sv, wrt, forcing, info; reverse = false)
    sw === sv || ((sv, info) = (sw, _rec_info(sw)))
    return _jvp_document(sv, _product_pass(sv, wrt, forcing, info), forcing; cse = cse, cse_min_nodes = cse_min_nodes)
end

@doc (@doc jvp_document) function vjp_document(
        input; wrt::Symbol = :states, model_name = nothing, forcing = nothing,
        cse::Bool = true, cse_min_nodes::Int = 12, data_sources = nothing, parameters = nothing
    )
    sv, _ = _sv_src(input, model_name; data_sources = data_sources, parameters = parameters)
    _check_axis(wrt)
    info = _rec_info(sv)
    _through_recurrence(info, _targets(sv, wrt, forcing, info.obs)) &&
        return _vjp_sweeps(sv, _first_pass(sv, wrt, forcing), wrt, forcing, cse, cse_min_nodes)
    # each array definition with stencil nodes read through them (§9.3)
    sw = _stencil_view(sv, wrt, forcing, info)
    sw === sv || ((sv, info) = (sw, _rec_info(sw)))
    # the sums that read a column through an array of their terms
    sw = _sum_view(sv, wrt, forcing, info; reverse = true)
    sw === sv || ((sv, info) = (sw, _rec_info(sw)))
    return _vjp_document(sv, _product_pass(sv, wrt, forcing, info; uses = true), forcing; cse = cse, cse_min_nodes = cse_min_nodes)
end

"""
    hvp_document(input; stages, wrt = (:states, :states), form = :contract,
                 model_name = nothing, forcing = nothing, cse = true) -> (doc, io)

The second-order product document of esm-jacobian-spec.md §9.4 for the
axis pair `wrt` and `stages` stage pairs: its right-hand side leaves
`g = ∇_{a2} Σᵢ μᵢᵀ J(u) wᵢ` (`∇_{a2} (Σᵢ wᵢ μᵢ)ᵀ f_t` on a time pair) in
the derivative slots of its outputs. `io.mu[i]` / `io.w[i]` map each state
(each first-axis column variable; `"t"` on a time pair) to stage `i`'s
inputs and `io.hvp` each second-axis column variable to its output.
`form = :symmetric` (a `(:states, :states)` pair only) scatters by the
first column instead (model `"HvpEvalSymmetric"`); both forms give the same
`g`.
"""
function hvp_document(
        input; stages::Int, wrt = (:states, :states), form::Symbol = :contract,
        model_name = nothing, forcing = nothing, cse::Bool = true, cse_min_nodes::Int = 12,
        data_sources = nothing, parameters = nothing
    )
    a1, a2 = _axis_pair(wrt)
    _check_hvp_args(a1, a2, form, stages)
    sv, _ = _sv_src(input, model_name; data_sources = data_sources, parameters = parameters)
    memo = _FirstOrder()   # the first pass, shared with the sweeps' (§9.7)
    info = _rec_info!(memo, sv)
    t12 = vcat(_targets(sv, a1, forcing, info.obs), _targets(sv, a2, forcing, info.obs))
    if !_through_recurrence(info, t12)
        model = form == :contract ? "HvpEval" : "HvpEvalSymmetric"
        return _hvp_reverse(sv, info, (a1, a2), forcing, stages, form, model, cse, cse_min_nodes)
    end
    _, entries = _bands2(sv, a1, a2, forcing, memo)
    return _hvp_document(
        sv, entries, (a1, a2), forcing, stages;
        form = form, cse = cse, cse_min_nodes = cse_min_nodes, memo = memo
    )
end

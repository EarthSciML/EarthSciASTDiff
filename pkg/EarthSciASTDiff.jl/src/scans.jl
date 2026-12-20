# Prefix and suffix products in derived documents (esm-jacobian-spec.md §3.5.1).
#
# The derivative of a product reduction `Π_c b(o, c)` weights each term's
# derivative by the exclusion product `E(o, c) = Π_{c' ≠ c} b(o, c')` (§3.5),
# which costs one factor per term of the window for each term. A derived
# document (§8.1, §9.1) instead reads `E(o, X)` as `L(o, X) · R(o, X)`, the
# exclusive forward and reverse scans of the same factors, each an observed
# that an evaluator sweeps once (esm-spec §4.3.1) and every read shares. The
# rewrite works on the written model, where the binders and gates around each
# exclusion product are explicit. Blocks (§4) keep `E`.

const _SCAN_FIELDS = ("args", "expr", "filter", "values")

# A faq's output names can be bound even when their ranges are inferred.
struct _ScanBinder
    names::Vector{String}
    ranges::AbstractDict
end

function _scan_binder_of(binders, name::AbstractString)
    for b in Iterators.reverse(binders)
        name in b.names && return b
    end
    return nothing
end

_scan_int(x) = x isa Integer && !(x isa Bool)

"""
    _product_scans!(model, index_sets)

Rewrite the exclusion products of the derived `model` (spec §3.5.1): every
eligible one is read from a pair of scan observeds, declared and defined after
the model's equations in code-point order of their names.
"""
function _product_scans!(model, index_sets)
    isets = index_sets isa AbstractDict ? index_sets : Dict{String, Any}()
    eqs = get(model, "equations", nothing)
    eqs isa AbstractVector || return model
    uses = Dict{String, Any}()
    defs = Dict{String, Any}()
    found = c -> begin
        u = get!(() -> Dict{String, Any}("lits" => Set{Int}(), "named" => false), uses, c.key)
        if _scan_int(c.x)
            push!(u["lits"], Int(c.x))
        elseif c.has_three_splits
            u["named"] = true
        end
        haskey(defs, c.key) || (defs[c.key] = (c.scope, c.l, c.r))
        nothing
    end
    for eq in eqs
        owner = _scan_owner(get(eq, "lhs", nothing))
        owner === nothing && continue
        _scan_walk(deepcopy(get(eq, "rhs", nothing)), _ScanBinder[], owner, isets, found; whole_rhs = true)
    end
    vars = get(model, "variables", nothing)
    taken = Set{String}(vars isa AbstractDict ? String.(collect(keys(vars))) : String[])
    union!(taken, String.(collect(keys(isets))))
    names = Dict{String, Tuple{String, String}}()
    out = Dict{String, Any}()
    for key in sort!(collect(keys(uses)))
        u = uses[key]
        # Every counted split runs on the full outer box. Per outer tuple,
        # 2n ≤ reads*(n−1) requires at least three splits for n ≥ 3.
        (u["named"] || length(u["lits"]) >= 3) || continue
        scope, l, r = defs[key]
        ln = _scan_name(scope, "_scanl_", l, taken)
        rn = _scan_name(scope, "_scanr_", r, taken)
        out[ln] = l
        out[rn] = r
        names[key] = (ln, rn)
    end
    isempty(names) && return model
    rewrite = c -> begin
        nm = get(names, c.key, nothing)
        nm === nothing ? nothing : _scan_reads(nm[1], nm[2], c.d, c.x, c.xoff)
    end
    for eq in eqs
        haskey(eq, "rhs") || continue
        owner = _scan_owner(get(eq, "lhs", nothing))
        owner === nothing && continue
        r = _scan_walk(eq["rhs"], _ScanBinder[], owner, isets, rewrite; whole_rhs = true)
        r === nothing || (eq["rhs"] = OrderedDict{String, Any}("op" => "*", "args" => r))
    end
    on = sort!(collect(keys(out)))
    if vars isa AbstractDict
        for n in on
            vars[n] = OrderedDict{String, Any}("type" => "unknown")
        end
    end
    for n in on
        push!(eqs, OrderedDict{String, Any}("lhs" => n, "rhs" => out[n]))
    end
    return model
end

# The component prefix (through its last `.`) of an equation's subject.
# A lifted LHS can bind indices and restrict the tuples visited on the RHS.
function _scan_owner(lhs)
    name = ""
    if lhs isa AbstractString
        name = String(lhs)
    elseif lhs isa AbstractDict
        get(lhs, "op", nothing) == "faq" && return nothing
        a = get(lhs, "args", nothing)
        if a isa AbstractVector && !isempty(a) && first(a) isa AbstractString
            name = String(first(a))
        end
    end
    k = findlast('.', name)
    return k === nothing ? "" : name[1:k]
end

function _scan_name(scope, pre, rhs, taken::Set{String})
    h = bytes2hex(sha256(stable_json(rhs)))[1:16]
    n = string(scope, pre, h)
    while n in taken
        n *= "_"
    end
    push!(taken, n)
    return n
end

# A position along a range whose lowest value is `off + 1`: a scan's output
# positions count from 1 along each of its ranges.
_scan_position(v, off) = off == 0 ? v :
    _scan_int(v) ? v - off : OrderedDict{String, Any}("op" => "-", "args" => Any[v, off])

function _scan_reads(ln, rn, d, x, xoff)
    pos = Any[_scan_position(nm, off) for (nm, off) in d]
    return Any[
        OrderedDict{String, Any}("op" => "index", "args" => Any[nm, pos..., _scan_position(x, xoff)])
            for nm in (ln, rn)
    ]
end

# Walk `x` in scope `sc`. `visit` sees every exclusion product that qualifies
# and returns the reads that replace it, if any; the walk returns those reads
# when `x` itself is replaced, for its parent to splice into a `*` (or wrap in
# one).
function _scan_walk(x, sc::Vector{_ScanBinder}, owner, isets, visit; whole_rhs = false)
    x isa AbstractDict || return nothing
    op = get(x, "op", nothing)
    op isa AbstractString || return nothing
    c = _scan_candidate(x, sc, owner, isets)
    if c !== nothing
        r = visit(c)
        r === nothing || return r
    end
    if op in ("apply_operator", "apply_expression_template")
        return nothing
    elseif op == "faq"
        # A filter or join can reduce the visited box to an unknown subset.
        get(x, "filter", nothing) === nothing && get(x, "join", nothing) === nothing || return nothing
        b = _scan_binder(x)
        # An inferred or empty range cannot establish even one visit.
        for nm in b.names
            iv = _scan_interval(get(b.ranges, nm, nothing), isets)
            (iv !== nothing && iv[1] <= iv[2]) || return nothing
        end
        push!(sc, b)
        haskey(x, "expr") && _scan_child!(x, "expr", sc, owner, isets, visit)
        pop!(sc)
    elseif op == "ifelse"
        a = get(x, "args", nothing)
        if a isa AbstractVector && length(a) == 3
            _scan_child!(a, 1, sc, owner, isets, visit)
        end
    elseif op == "makearray"
        # Visit only whole regions, so a region's faq runs over all its ranges.
        vs = get(x, "values", nothing)
        rs = get(x, "regions", nothing)
        if isempty(sc) && vs isa AbstractVector && rs isa AbstractVector &&
                !isempty(vs) && length(vs) == length(rs) && last(rs) isa AbstractVector
            rank = length(last(rs))
            # Unknown bounds may overwrite any earlier region. An embedded
            # makearray may be read at selected cells, so keep its last-value rule.
            start = lastindex(rs) + 1
            while start > firstindex(rs) && _scan_region(rs[start - 1], rank)
                start -= 1
                whole_rhs || break
            end
            # A leading scalar fill can neither contain a scan nor clip later values.
            while start <= lastindex(vs) && !(vs[start] isa AbstractDict)
                start += 1
            end
            visible = _visible_regions(view(rs, start:lastindex(rs)); whole_only = true)
            for (k, pieces) in enumerate(visible)
                isempty(pieces) || _scan_child!(vs, start + k - 1, sc, owner, isets, visit)
            end
        end
    elseif op in ("and", "or")
        a = get(x, "args", nothing)
        if a isa AbstractVector && !isempty(a)
            _scan_child!(a, firstindex(a), sc, owner, isets, visit)
        end
    else
        a = get(x, "args", nothing)
        if a isa AbstractVector
            out = Any[]
            for v in a
                r = _scan_walk(v, sc, owner, isets, visit)
                if r === nothing
                    push!(out, v)
                elseif op == "*"
                    append!(out, r)
                else
                    push!(out, OrderedDict{String, Any}("op" => "*", "args" => r))
                end
            end
            x["args"] = out
        end
    end
    return nothing
end

# `_scan_walk` at a position that is not an operand of a `*`: a replaced node
# becomes a `*` of its reads.
function _scan_child!(parent, k, sc, owner, isets, visit)
    r = _scan_walk(parent[k], sc, owner, isets, visit)
    r === nothing || (parent[k] = OrderedDict{String, Any}("op" => "*", "args" => r))
    return nothing
end

function _scan_binder(m)
    ranges = get(m, "ranges", nothing)
    ranges isa AbstractDict || (ranges = Dict{String, Any}())
    oidx = get(m, "output_idx", nothing)
    names = String[]
    if oidx isa AbstractVector
        for s in oidx
            s isa AbstractString && push!(names, String(s))
        end
    end
    append!(names, sort!([String(k) for k in keys(ranges) if !(String(k) in names)]))
    return _ScanBinder(names, ranges)
end

_scan_region(r, rank) = r isa AbstractVector && length(r) == rank && all(
    a -> a isa AbstractVector && length(a) == 2 &&
        _scan_int(a[1]) && _scan_int(a[2]), r,
)

# The integer interval a range spans: `[lo, hi]`, or `{"from": S}` of a set
# `S` with an integer size and no `of` (not ragged).
function _scan_interval(r, isets)
    if r isa AbstractVector && length(r) == 2
        return _scan_int(r[1]) && _scan_int(r[2]) ? (Int(r[1]), Int(r[2])) : nothing
    elseif r isa AbstractDict && length(r) == 1 && get(r, "from", nothing) isa AbstractString
        s = get(isets, r["from"], nothing)
        (s isa AbstractDict && !haskey(s, "of") && _scan_int(get(s, "size", nothing))) || return nothing
        return (1, Int(s["size"]))
    end
    return nothing
end

# Every string an expression reads (variables and index names alike).
function _scan_names_in!(acc::Set{String}, x)
    if x isa AbstractString
        push!(acc, String(x))
    elseif x isa AbstractVector
        foreach(v -> _scan_names_in!(acc, v), x)
    elseif x isa AbstractDict
        for k in _SCAN_FIELDS
            haskey(x, k) && _scan_names_in!(acc, x[k])
        end
    end
    return acc
end

# The exclusion product at `m`, if it is one the scans can replace in scope
# `sc` (spec §3.5.1, "When").
function _scan_candidate(m, sc::Vector{_ScanBinder}, owner, isets)
    get(m, "op", nothing) == "faq" && get(m, "reduce", nothing) == "*" || return nothing
    get(m, "semiring", nothing) === nothing && get(m, "join", nothing) === nothing || return nothing
    oidx = get(m, "output_idx", nothing)
    oidx === nothing || (oidx isa AbstractVector && isempty(oidx)) || return nothing
    ranges = get(m, "ranges", nothing)
    ranges isa AbstractDict && length(ranges) == 1 || return nothing
    cp, crange = String(first(keys(ranges))), first(values(ranges))
    f = get(m, "filter", nothing)
    f isa AbstractDict && get(f, "op", nothing) == "!=" || return nothing
    fa = get(f, "args", nothing)
    fa isa AbstractVector && length(fa) == 2 && fa[1] == cp || return nothing
    x = fa[2]
    x == cp && return nothing
    iv = _scan_interval(crange, isets)
    iv === nothing && return nothing
    lo, hi = iv
    n = hi - lo + 1
    n < 3 && return nothing
    split_count = 1
    if _scan_int(x)
        lo <= x <= hi || return nothing
    elseif x isa AbstractString
        b = _scan_binder_of(sc, x)
        b === nothing && return nothing
        bx = _scan_interval(get(b.ranges, x, nothing), isets)
        (bx === nothing || bx[1] < lo || bx[2] > hi) && return nothing
        split_count = bx[2] - bx[1] + 1
    else
        return nothing
    end
    body = get(m, "expr", nothing)
    body === nothing && return nothing
    read = _scan_names_in!(Set{String}(), body)
    delete!(read, cp)
    dset = Set{String}(s for s in read if _scan_binder_of(sc, s) !== nothing)
    d = String[]
    for b in sc
        for nm in b.names
            nm in dset && _scan_binder_of(sc, nm) === b && !(nm in d) && push!(d, nm)
        end
    end
    allnames = push!(_scan_names_in!(Set{String}(), m), cp)
    cs = cp * "_s"
    while cs in allnames || cs in d
        cs *= "_s"
    end
    rng = OrderedDict{String, Any}()
    doff = Tuple{String, Int}[]
    for nm in d
        r = get(_scan_binder_of(sc, nm).ranges, nm, nothing)
        iv = _scan_interval(r, isets)
        iv === nothing && return nothing
        push!(doff, (nm, iv[1] - 1))
        rng[nm] = r
    end
    rng[cs] = crange
    rng[cp] = crange
    scan(cmp) = OrderedDict{String, Any}(
        "op" => "faq", "args" => Any[], "output_idx" => Any[d..., cs],
        "ranges" => deepcopy(rng),
        "filter" => OrderedDict{String, Any}("op" => cmp, "args" => Any[cp, cs]),
        "reduce" => "*", "expr" => deepcopy(body),
    )
    l, r = scan("<"), scan(">")
    return (
        key = string(owner, '\0', stable_json(l)), scope = owner, l = l, r = r,
        d = doff, x = x, xoff = lo - 1, has_three_splits = split_count >= 3 && !(x in d),
    )
end

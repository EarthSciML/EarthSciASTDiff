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

# A faq node's names as the scans order them: its `output_idx` names, then the
# rest of its `ranges` keys in code-point order. `usable` is false once a
# lazily evaluated position (a `makearray` value, a later `and`/`or` operand, a
# joined body) lies between the binder and the node.
struct _ScanBinder
    names::Vector{String}
    ranges::AbstractDict
    usable::Bool
end

# binders outermost first; gates `(predicate, arm)` outermost first, `true`
# the taken arm of an `ifelse` or a faq filter
struct _ScanScope
    binders::Vector{_ScanBinder}
    gates::Vector{Tuple{Any, Bool}}
end
_ScanScope() = _ScanScope(_ScanBinder[], Tuple{Any, Bool}[])

function _scan_binder_of(sc::_ScanScope, name::AbstractString)
    for b in Iterators.reverse(sc.binders)
        haskey(b.ranges, name) && return b
    end
    return nothing
end

_scan_poisoned(sc::_ScanScope) =
    _ScanScope([_ScanBinder(b.names, b.ranges, false) for b in sc.binders], copy(sc.gates))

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
        u = get!(() -> Dict{String, Any}("n" => c.n, "lits" => Set{Int}(), "named" => false), uses, c.key)
        u["n"] = c.n
        if _scan_int(c.x)
            push!(u["lits"], Int(c.x))
        else
            u["named"] = true
        end
        haskey(defs, c.key) || (defs[c.key] = (c.scope, c.l, c.r))
        nothing
    end
    for eq in eqs
        _scan_walk(deepcopy(get(eq, "rhs", nothing)), _ScanScope(), _scan_owner(get(eq, "lhs", nothing)), isets, found)
    end
    vars = get(model, "variables", nothing)
    taken = Set{String}(vars isa AbstractDict ? String.(collect(keys(vars))) : String[])
    union!(taken, String.(collect(keys(isets))))
    names = Dict{String, Tuple{String, String}}()
    out = Dict{String, Any}()
    for key in sort!(collect(keys(uses)))
        u = uses[key]
        n = u["n"]
        reads = u["named"] ? n : length(u["lits"])
        2 * n > reads * (n - 1) && continue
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
        r = _scan_walk(eq["rhs"], _ScanScope(), _scan_owner(get(eq, "lhs", nothing)), isets, rewrite)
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
function _scan_owner(lhs)
    name = ""
    if lhs isa AbstractString
        name = String(lhs)
    elseif lhs isa AbstractDict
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
function _scan_walk(x, sc::_ScanScope, owner, isets, visit)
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
        b = _scan_binder(x)
        inner = _ScanScope(copy(sc.binders), copy(sc.gates))
        if b !== nothing
            push!(inner.binders, _ScanBinder(b.names, b.ranges, get(x, "join", nothing) === nothing))
        end
        haskey(x, "filter") && _scan_child!(x, "filter", inner, owner, isets, visit)
        f = get(x, "filter", nothing)
        f === nothing || push!(inner.gates, (f, true))
        haskey(x, "expr") && _scan_child!(x, "expr", inner, owner, isets, visit)
    elseif op == "ifelse"
        a = get(x, "args", nothing)
        if a isa AbstractVector && length(a) == 3
            p = deepcopy(a[1])
            _scan_child!(a, 1, sc, owner, isets, visit)
            _scan_child!(a, 2, _ScanScope(copy(sc.binders), vcat(sc.gates, [(p, true)])), owner, isets, visit)
            _scan_child!(a, 3, _ScanScope(copy(sc.binders), vcat(sc.gates, [(p, false)])), owner, isets, visit)
        end
    elseif op == "makearray"
        vs = get(x, "values", nothing)
        if vs isa AbstractVector
            lazy = _scan_poisoned(sc)
            for k in eachindex(vs)
                _scan_child!(vs, k, lazy, owner, isets, visit)
            end
        end
    elseif op in ("and", "or")
        a = get(x, "args", nothing)
        if a isa AbstractVector
            lazy = _scan_poisoned(sc)
            for k in eachindex(a)
                _scan_child!(a, k, k == firstindex(a) ? sc : lazy, owner, isets, visit)
            end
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
    ranges isa AbstractDict || return nothing
    oidx = get(m, "output_idx", nothing)
    names = String[]
    if oidx isa AbstractVector
        for s in oidx
            s isa AbstractString && haskey(ranges, s) && push!(names, String(s))
        end
    end
    append!(names, sort!([String(k) for k in keys(ranges) if !(String(k) in names)]))
    return _ScanBinder(names, ranges, true)
end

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
function _scan_candidate(m, sc::_ScanScope, owner, isets)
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
    iv = _scan_interval(crange, isets)
    iv === nothing && return nothing
    lo, hi = iv
    n = hi - lo + 1
    n < 1 && return nothing
    if _scan_int(x)
        lo <= x <= hi || return nothing
    elseif x isa AbstractString
        b = _scan_binder_of(sc, x)
        (b === nothing || !b.usable) && return nothing
        bx = _scan_interval(b.ranges[x], isets)
        (bx === nothing || bx[1] < lo || bx[2] > hi) && return nothing
    else
        return nothing
    end
    body = get(m, "expr", nothing)
    body === nothing && return nothing
    read = _scan_names_in!(Set{String}(), body)
    delete!(read, cp)
    dset = Set{String}(s for s in read if _scan_binder_of(sc, s) !== nothing)
    any(s -> !_scan_binder_of(sc, s).usable, dset) && return nothing
    d = String[]
    for (k, b) in enumerate(sc.binders)
        for nm in b.names
            innermost = !any(c -> haskey(c.ranges, nm), sc.binders[(k + 1):end])
            innermost && nm in dset && !(nm in d) && push!(d, nm)
        end
    end
    for (p, _) in sc.gates
        any(s -> _scan_binder_of(sc, s) !== nothing && !(s in d), _scan_names_in!(Set{String}(), p)) &&
            return nothing
    end
    g = deepcopy(body)
    for (p, arm) in Iterators.reverse(sc.gates)
        g = OrderedDict{String, Any}("op" => "ifelse", "args" => arm ? Any[p, g, 1] : Any[p, 1, g])
    end
    allnames = push!(_scan_names_in!(Set{String}(), m), cp)
    cs = cp * "_s"
    while cs in allnames || cs in d
        cs *= "_s"
    end
    rng = OrderedDict{String, Any}()
    doff = Tuple{String, Int}[]
    for nm in d
        r = _scan_binder_of(sc, nm).ranges[nm]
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
        "reduce" => "*", "expr" => deepcopy(g),
    )
    l, r = scan("<"), scan(">")
    return (key = string(owner, '\0', stable_json(l)), scope = owner, l = l, r = r, d = doff, x = x, xoff = lo - 1, n = n)
end

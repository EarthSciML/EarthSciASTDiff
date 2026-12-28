# References whose arguments name an index of the definition.
#
# A reference denotes its expansion, and the substitution of an argument into
# a body is syntactic (esm-spec §9.6.3 constraint 5): a name that the argument
# reads and a loop around the parameter binds is that loop's index there, and
# a parameter in an `output_idx` entry is the name of the index. An operator
# library writes its own reductions this way: `pairs(area = cell(i, j))`,
# whose loops over `i` and `j` are in `pairs`.
#
# The calculus differentiates a definition once, generic in its parameters: an
# argument is then a value at the site, and cannot name an index of the
# definition. So such a reference is taken, where the equations and the
# registry enter, as a reference to a definition of its own,
# `<name>.captured<k>`: the body with those arguments in the place of their
# parameters, over the other parameters and the names the arguments read
# besides. Its references are taken the same way, so in what follows an
# argument never names an index. A body still holds references, one per
# distinct set of such arguments; nothing else is expanded.
#
# Works on the wire form, whose fields are the ones substitution reaches.

mutable struct _Captures
    defs::Dict{String, Tuple{Vector{String}, Any}}        # name → parameters, body
    names::Dict{String, Dict{String, Set{String}}}        # name → parameter → the loops around it
    outputs::Dict{String, Set{String}}                    # name → the parameters in an `output_idx`
    made::Dict{String, String}                            # (name, text of the new body) → its name
    count::Dict{String, Int}
    out::OrderedDict{String, Any}                         # the new entries
end

_wire_ref(x::AbstractDict) = get(x, "op", nothing) in _REF_OPS && get(x, "name", nothing) isa AbstractString
_wire_bindings(x) = something(get(x, "bindings", nothing), Dict{String, Any}())

# The names `x` reads that no loop around the read binds. An `overlap` clause
# names variables; the strings of a join's `on` are index names.
function _wire_reads!(acc::Set{String}, x, bound = Set{String}())
    if x isa AbstractString
        x in bound || push!(acc, String(x))
    elseif x isa AbstractVector
        foreach(y -> _wire_reads!(acc, y, bound), x)
    elseif x isa AbstractDict
        inner = union(bound, _wire_loops(x))
        for k in _WIRE_EXPRS
            _wire_reads!(acc, get(x, k, nothing), inner)
        end
        foreach(b -> _wire_reads!(acc, b, inner), values(_wire_bindings(x)))
        for r in values(something(get(x, "ranges", nothing), Dict()))
            _wire_reads!(acc, r isa AbstractDict ? get(r, "of", nothing) : r, inner)
        end
        for c in something(get(x, "join", nothing), [])
            o = c isa AbstractDict ? get(c, "overlap", nothing) : nothing
            o isa AbstractDict || continue
            foreach(k -> _wire_reads!(acc, get(o, k, nothing)), ("src_env", "tgt_env"))
        end
    end
    return acc
end
_wire_reads(x) = _wire_reads!(Set{String}(), x)

# Per parameter of definition `name`, the loops around an occurrence of it, in
# its body and in the bodies the body passes it on to.
function _capture_names(C::_Captures, name::String)
    return get!(C.names, name) do
        params, body = C.defs[name]
        out = Dict{String, Set{String}}(p => Set{String}() for p in params)
        function walk(x, around)
            if x isa AbstractString
                haskey(out, x) && union!(out[x], around)
            elseif x isa AbstractVector
                foreach(y -> walk(y, around), x)
            elseif x isa AbstractDict
                around = union(around, (n for n in _wire_loops(x) if !_fills_output(x, n, out)))
                ref = _wire_ref(x)
                callee = ref && haskey(C.defs, x["name"]) ? _capture_names(C, String(x["name"])) : nothing
                for (k, v) in x
                    k in ("op", "name") && continue
                    if ref && k == "bindings"
                        for (q, b) in something(v, Dict())
                            inside = callee === nothing ? Set{String}() : get(callee, String(q), Set{String}())
                            walk(b, union(around, inside))
                        end
                    else
                        walk(v, around)
                    end
                end
            end
            return
        end
        walk(body, Set{String}())
        out
    end
end

# Whether `n` stands in node `x`'s `output_idx` as one of `params` and is no
# range of the node: then the argument, not `n`, is the index.
_fills_output(x, n, params) = haskey(params, n) &&
    !haskey(something(get(x, "ranges", nothing), Dict()), n)

# The parameters of definition `name` that fill an entry of an `output_idx`.
_output_params(C::_Captures, name::String) = get!(C.outputs, name) do
    params, body = C.defs[name]
    out = Set{String}()
    walk(x::AbstractVector) = foreach(walk, x)
    walk(x) = nothing
    function walk(x::AbstractDict)
        for s in something(get(x, "output_idx", nothing), [])
            s isa AbstractString && s in params && push!(out, String(s))
        end
        return foreach(walk, values(x))
    end
    walk(body)
    out
end

# The parameters of the definition `x` references whose arguments name an
# index of it. A name of `params`, those of the definition `x` stands in, is
# none: its own argument takes its place first.
function _captured(C::_Captures, x, params)
    name = String(x["name"])
    haskey(C.defs, name) || return String[]
    around = _capture_names(C, name)
    outs = _output_params(C, name)
    B = _wire_bindings(x)
    return String[
        p for p in C.defs[name][1] if haskey(B, p) &&
            (p in outs || any(n -> n in around[p] && !(n in params), _wire_reads(B[p])))
    ]
end

# `x` with every reference that `_captured` names something of taken as one to
# a definition of its own; `x` itself when it holds none.
function _uncaptured(C::_Captures, x, params)
    if x isa AbstractVector
        ys = Any[_uncaptured(C, y, params) for y in x]
        return all(((a, b),) -> a === b, zip(x, ys)) ? x : ys
    end
    x isa AbstractDict || return x
    out = OrderedDict{String, Any}(String(k) => x[k] for k in sort!(collect(keys(x))))
    same = true
    for (k, v) in out
        out[k] = _uncaptured(C, v, params)
        same &= out[k] === v
    end
    if _wire_ref(x)
        ps = _captured(C, out, params)
        isempty(ps) || return _captured_ref(C, out, ps)
    end
    return same ? x : out
end

# The reference `x` with the arguments of its parameters `ps` in the body.
function _captured_ref(C::_Captures, x, ps)
    name = String(x["name"])
    params, body = C.defs[name]
    B = _wire_bindings(x)
    site = Dict{String, Any}()              # the new definition's parameters at the site
    taken = _strings!(Set{String}(params), body)
    sub = Dict{String, Any}()
    # A dotted name is a variable, never an index: it is passed as a parameter
    # with a plain name.
    dotted = sort!(String[n for n in union((_wire_reads(B[p]) for p in ps)...) if occursin('.', n)])
    plain = Dict{String, String}()
    foreach(p -> _strings!(taken, B[p]), ps)
    for n in dotted
        plain[n] = _plain_name(n, taken)
        push!(taken, plain[n])
        site[plain[n]] = n
    end
    for p in ps
        sub[p] = isempty(plain) ? B[p] : _wire_subst(B[p], plain)
    end
    # A parameter that stays is renamed where its name is an index of the body
    # or a name the arguments read.
    clash = _all_wire_loops!(Set{String}(), body)
    foreach(p -> _strings!(clash, sub[p]), ps)
    rest = String[]
    for q in params
        q in ps && continue
        q2 = q in clash ? _loop_name(q, taken) : q
        q2 == q || (sub[q] = q2; push!(taken, q2))
        push!(rest, q2)
        site[q2] = B[q]
    end
    body2 = _uncaptured(C, _wire_subst(body, sub), rest)
    reads = setdiff(_wire_reads(body2), rest)
    for n in reads
        haskey(site, n) || (site[n] = n)
    end
    append!(rest, sort!(collect(reads)))
    e = _distinct_loops(expression_from_json(body2), reads)
    body2 = EarthSciAST.serialize_expression(e)
    key = stable_json(Any[name, rest, body2])
    name2 = get!(C.made, key) do
        n2 = ""
        while isempty(n2) || haskey(C.defs, n2)
            k = C.count[name] = get(C.count, name, 0) + 1
            n2 = "$name.captured$k"
        end
        C.defs[n2] = (rest, body2)
        C.out[n2] = OrderedDict{String, Any}(
            "params" => Any[rest...], "body" => body2,
            "description" => "$name with $(join(("`$p`" for p in ps), ", ")) in terms of its indices",
            "reference_only" => true
        )
        n2
    end
    out = OrderedDict{String, Any}(String(k) => v for (k, v) in x)
    out["name"] = name2
    out["bindings"] = OrderedDict{String, Any}(p => site[p] for p in rest)
    return out
end

function _plain_name(n::String, taken)
    base = replace(n, "." => "_")
    c, k = base, 1
    while c in taken
        k += 1
        c = "$(base)_$k"
    end
    return c
end

function _all_wire_loops!(acc, x)
    if x isa AbstractVector
        foreach(y -> _all_wire_loops!(acc, y), x)
    elseif x isa AbstractDict
        union!(acc, _wire_loops(x))
        foreach(y -> _all_wire_loops!(acc, y), values(x))
    end
    return acc
end

# Substitution as esm-spec §9.6.3 constraint 5 defines it: every string that
# is a key of `sub`, except a node's `op`, a reference's `name`, and keys.
function _wire_subst(x, sub)
    x isa AbstractString && return get(sub, String(x), x)
    x isa AbstractVector && return Any[_wire_subst(y, sub) for y in x]
    x isa AbstractDict || return x
    return OrderedDict{String, Any}(
        String(k) => String(k) in ("op", "name") ? v : _wire_subst(v, sub) for (k, v) in x
    )
end

# The registry and equations with every reference `_captured` names something
# of taken as one to a definition of its own.
function _resolve_captures(reg, eqs)
    C = _Captures(Dict(), Dict(), Dict(), Dict(), Dict(), OrderedDict{String, Any}())
    for (n, e) in pairs(reg)
        body = _entry_get(e, "body")
        (body === nothing || _entry_get(e, "match") !== nothing) && continue
        params = String[String(p) for p in something(_entry_get(e, "params"), Any[])]
        C.defs[String(n)] = (params, EarthSciAST.serialize_expression(expression_from_json(body)))
    end
    # Nested calls share argument subtrees. Keep only possible index reads in
    # the memo so distinct state names don't accumulate at every ancestor.
    indices = Set{String}()
    for (_, body) in values(C.defs)
        _all_wire_loops!(indices, body)
    end
    memo = IdDict{OpExpr, Set{String}}()
    function reads(b::OpExpr)
        return get!(memo, b) do
            names = Set{String}()
            for c in EarthSciAST.child_exprs(b)
                if c isa OpExpr
                    union!(names, reads(c))
                elseif c isa VarExpr && c.name in indices
                    push!(names, c.name)
                end
            end
            setdiff!(names, EarthSciAST._bound_symbols(b))
            b.wrt in indices && push!(names, b.wrt)
            names
        end
    end
    reads(b) = free_variables(b)
    function names_an_index(r::OpExpr)
        n = String(r.name)
        haskey(C.defs, n) && r.bindings !== nothing || return false
        around, outs = _capture_names(C, n), _output_params(C, n)
        return any(r.bindings) do (p, b)
            p in outs || haskey(around, p) && !isempty(around[p]) && !isdisjoint(reads(b), around[p])
        end
    end
    function resolved(e::ASTExpr)
        empty!(memo)
        found = Ref(false)
        _foreach_ref(r -> (found[] = found[] || names_an_index(r)), e)
        found[] || return e
        return expression_from_json(_uncaptured(C, EarthSciAST.serialize_expression(e), ()))
    end
    eqs2 = map(eqs) do eq
        lhs, rhs = resolved(eq.lhs), resolved(eq.rhs)
        lhs === eq.lhs && rhs === eq.rhs ? eq :
            EarthSciAST.Equation(lhs, rhs; _comment = eq._comment)
    end
    bodies = Dict{String, Any}()
    for n in sort!(collect(keys(C.defs)))
        haskey(C.out, n) && continue
        params, body = C.defs[n]
        body2 = _uncaptured(C, body, params)
        body2 === body || (bodies[n] = body2)
    end
    isempty(C.out) && return reg, eqs
    reg2 = OrderedDict{String, Any}()
    for (n, e) in pairs(reg)
        reg2[String(n)] = haskey(bodies, String(n)) ?
            merge!(OrderedDict{String, Any}(String(k) => v for (k, v) in pairs(e)), Dict("body" => bodies[String(n)])) : e
    end
    return merge!(reg2, C.out), eqs2
end

"""
    _separate_loops!(doc, key) -> doc

The finished document `doc`, whose models hold their definitions under `key`,
with no argument of a reference naming an index of the definition. The calculus
means every argument it writes as a value at the site, but names its indices
without regard to the loops of the definitions it passes them to: where an
argument would name such a loop, the loop is renamed, in every model alike, to
a name the document does not hold.
"""
function _separate_loops!(doc, key)
    C = _Captures(Dict(), Dict(), Dict(), Dict(), Dict(), OrderedDict{String, Any}())
    blocks = [m[key] for m in values(doc["models"]) if get(m, key, nothing) isa AbstractDict]
    for block in blocks, (n, e) in block
        params = String[String(p) for p in something(_entry_get(e, "params"), Any[])]
        C.defs[String(n)] = (params, _entry_get(e, "body"))
    end
    hit = Set{String}()
    function walk(x, params)
        if x isa AbstractVector
            foreach(y -> walk(y, params), x)
        elseif x isa AbstractDict
            if _wire_ref(x) && haskey(C.defs, x["name"])
                around = _capture_names(C, String(x["name"]))
                for (p, b) in _wire_bindings(x)
                    loops = get(around, String(p), nothing)
                    (loops === nothing || isempty(loops)) && continue
                    union!(hit, (n for n in _wire_reads(b) if n in loops && !(n in params)))
                end
            end
            foreach(y -> walk(y, params), values(x))
        end
        return
    end
    foreach(((params, body),) -> walk(body, params), values(C.defs))
    for m in values(doc["models"]), (k, v) in m
        k == key || walk(v, ())
    end
    isempty(hit) && return doc
    taken = _strings!(Set{String}(), doc)
    for n in sort!(collect(keys(C.defs)))
        params, body = C.defs[n]
        isdisjoint(_all_wire_loops!(Set{String}(), body), hit) && continue
        body = _params_wire(body, Set{String}(params), taken, String[])
        _strings!(taken, body)
        body = _loops_wire(body, hit, taken, Dict{String, String}())
        _strings!(taken, body)
        for block in blocks
            haskey(block, n) || continue
            block[n] = OrderedDict{String, Any}(
                String(k) => String(k) == "body" ? body : v for (k, v) in pairs(block[n])
            )
        end
    end
    return doc
end

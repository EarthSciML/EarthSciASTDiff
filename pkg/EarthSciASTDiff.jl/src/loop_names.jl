# Loop symbols apart from the names around them.
#
# Which meaning a name has when a loop symbol is spelled like something else
# depends on where it stands, and the two rules are opposite:
#
#   * In a model's equation the LOOP SYMBOL wins: a name a node binds denotes
#     that index everywhere under the node, whatever the component declares
#     (esm-spec §4.3 "Shadowing").
#   * In a definition's body the PARAMETER wins: substitution is position-blind,
#     so every occurrence of a parameter's name is the argument, under a loop
#     of that name too, and the loop's own symbol is then read nowhere
#     (esm-spec §9.6.3 constraint 5). A `ranges` key is not an occurrence.
#
# The calculus reads names without asking which rule applies: it looks for a
# site by its name, substitutes index values by name, and joins the bands of a
# definition with those of its caller. So both cases are settled where an
# expression enters, by renaming the loop symbol: after `_distinct_loops` (an
# equation, against the names its system declares) and `_distinct_params` (a
# body, against its definition's parameters) no loop symbol has the name of
# anything else in scope, and nothing after them needs either rule.
#
# Both rewrite the wire form, where a node's every field is in sight (a join
# names loop symbols as strings), and only an expression with such a loop
# symbol: any other is returned as it is.

# The names of `names` a node of `e` binds as a loop symbol: whether any.
function _binds_one_of(e, names)::Bool
    seen = IdDict{OpExpr, Nothing}()
    function walk(x)::Bool
        x isa OpExpr || return false
        haskey(seen, x) && return false
        seen[x] = nothing
        x.ranges === nothing || any(n -> String(n) in names, keys(x.ranges)) && return true
        x.output_idx === nothing ||
            any(n -> n isa AbstractString && String(n) in names, x.output_idx) && return true
        x.int_var === nothing || String(x.int_var) in names && return true
        found = false
        map_children(c -> (found = found || walk(c); c), x)
        return found
    end
    return walk(e)
end

# Every string and object key of a wire form.
function _strings!(acc::Set{String}, x)
    if x isa AbstractString
        push!(acc, String(x))
    elseif x isa AbstractVector
        foreach(y -> _strings!(acc, y), x)
    elseif x isa AbstractDict
        for (k, v) in x
            push!(acc, String(k))
            _strings!(acc, v)
        end
    end
    return acc
end

# A new name for the loop symbol `n`, clear of `taken`, spelled as the
# inliner's renamed indices are (`_Fresh`).
function _loop_name(n::String, taken, outer = (), local_names = ())
    base = replace(n, r"^_c\d+_" => "")
    k = 1
    while true
        candidate = "_c$(k)_$base"
        candidate in taken || candidate in outer || candidate in local_names || return candidate
        k += 1
    end
    return
end

_wire_loops(x::AbstractDict) = String[
    (String(k) for k in keys(something(get(x, "ranges", nothing), Dict())))...,
    (String(s) for s in something(get(x, "output_idx", nothing), []) if s isa AbstractString)...,
    (get(x, "var", nothing) isa AbstractString ? (String(x["var"]),) : ())...,
]

# The names given to the loop symbols of node `x` that `names` holds. An
# enclosing loop's new name (`outer`) is not taken again.
function _new_loop_names(x, names, taken, outer)
    new = Dict{String, String}()
    for n in sort!(unique!(_wire_loops(x)))
        n in names || continue
        new[n] = _loop_name(n, taken, outer, values(new))
    end
    return new
end

"""
    _distinct_loops(e, names; beside = nothing) -> ASTExpr

`e`, an expression of a model, with every loop symbol that is one of `names`
renamed, with the reads it binds (esm-spec §4.3 "Shadowing"). The new names are
clear of those in `beside` too.
"""
function _distinct_loops(e::ASTExpr, names; beside = nothing)::ASTExpr
    _binds_one_of(e, names) || return e
    wire = EarthSciAST.serialize_expression(e)
    taken = _strings!(Set{String}(names), wire)
    beside === nothing || _strings!(taken, EarthSciAST.serialize_expression(beside))
    return expression_from_json(_loops_wire(wire, names, taken, Dict{String, String}()))
end

const _WIRE_EXPRS = ("args", "values", "expr", "filter", "key", "lower", "upper")

function _loops_wire(x, names, taken, ren::Dict{String, String})
    x isa AbstractString && return get(ren, String(x), x)
    x isa AbstractVector && return Any[_loops_wire(y, names, taken, ren) for y in x]
    x isa AbstractDict || return x
    own = _wire_loops(x)
    ren = filter(kv -> !(first(kv) in own), ren)
    merge!(ren, _new_loop_names(x, names, taken, values(ren)))
    sub(y) = _loops_wire(y, names, taken, ren)
    nm(n) = get(ren, String(n), String(n))
    # an `overlap` clause names factor variables, never a loop symbol
    strs(y) = y isa AbstractString ? nm(y) : y isa AbstractVector ? Any[strs(z) for z in y] :
        y isa AbstractDict ?
        OrderedDict{String, Any}(String(k) => String(k) == "overlap" ? v : strs(v) for (k, v) in y) : y
    range(r) = r isa AbstractDict ?
        OrderedDict{String, Any}(String(k) => String(k) == "of" ? strs(v) : v for (k, v) in r) : sub(r)
    out = OrderedDict{String, Any}()
    for (k, v) in x
        k = String(k)
        out[k] = if v === nothing
            v
        elseif k in _WIRE_EXPRS
            sub(v)
        elseif k == "bindings"
            OrderedDict{String, Any}(String(p) => sub(b) for (p, b) in v)
        elseif k == "ranges"
            OrderedDict{String, Any}(nm(n) => range(r) for (n, r) in v)
        elseif k in ("output_idx", "var", "join")
            strs(v)
        else
            v
        end
    end
    return out
end

"""
    _distinct_params(body, params) -> ASTExpr

A definition's `body` with every loop symbol that is one of its `params`
renamed in its `ranges`, the one place that binds it: each other occurrence of
the name is the parameter (esm-spec §9.6.3 constraint 5). An output index
spelled like a parameter is an occurrence too, which the argument names; no
reference reaches such a body (`_resolve_captures`).
"""
function _distinct_params(body::ASTExpr, params)::ASTExpr
    ps = Set{String}(params)
    _binds_one_of(body, ps) || return body
    wire = EarthSciAST.serialize_expression(body)
    return expression_from_json(_params_wire(wire, ps, _strings!(copy(ps), wire), String[]))
end

function _params_wire(x, params, taken, outer)
    x isa AbstractVector && return Any[_params_wire(y, params, taken, outer) for y in x]
    x isa AbstractDict || return x
    ranges = something(get(x, "ranges", nothing), Dict{String, Any}())
    new = _new_loop_names(Dict("ranges" => ranges), params, taken, outer)
    outer = vcat(outer, collect(values(new)))
    out = OrderedDict{String, Any}()
    for (k, v) in x
        out[String(k)] = String(k) == "ranges" && v !== nothing ?
            OrderedDict{String, Any}(get(new, String(n), String(n)) => r for (n, r) in v) :
            _params_wire(v, params, taken, outer)
    end
    return out
end

# The equations of a view as the calculus takes them: a right-hand side that
# reads the output symbols of its left-hand `faq` is a `faq` over them (§4.3:
# they are bound over the whole equation), and no loop symbol has the name of
# anything the view declares, or of `t`.
function _distinct_equations(eqs, variables, refs)
    names = Set{String}(String(n) for n in keys(variables))
    push!(names, "t")
    return [_distinct_equation(eq, names, refs) for eq in eqs]
end

function _distinct_equation(eq, names, refs)
    # new names clear of both sides, so that `faq{i}(y[i]) ~ faq{i}(…)` keeps
    # one name for its `i`
    lhs = _distinct_loops(eq.lhs, names; beside = eq.rhs)
    rhs = _distinct_loops(_at_cells(_in_lhs_loops(eq.lhs, eq.rhs), refs), names; beside = eq.lhs)
    lhs === eq.lhs && rhs === eq.rhs && return eq
    return EarthSciAST.Equation(lhs, rhs; _comment = eq._comment)
end

# `flatten` writes this form from EarthSciAST 0.23.1 on.
function _in_lhs_loops(lhs::ASTExpr, rhs::ASTExpr)::ASTExpr
    lhs isa OpExpr && lhs.op == "faq" && lhs.output_idx !== nothing || return rhs
    own = String[String(s) for s in lhs.output_idx if s isa AbstractString]
    (isempty(own) || isdisjoint(own, free_variables(rhs))) && return rhs
    ranges = lhs.ranges === nothing ? nothing :
        Dict{String, Any}(String(n) => r for (n, r) in lhs.ranges if String(n) in own)
    return OpExpr("faq", ASTExpr[]; output_idx = copy(lhs.output_idx), ranges, expr_body = rhs)
end

# A right-hand `faq` with every array operand of its body's elementwise
# operators that spans the same index sets read at the cell: an array operand
# is aligned by the names of its index sets (esm-spec §4.3.4).
function _at_cells(rhs::ASTExpr, refs)::ASTExpr
    axes = _axes_of(rhs, refs)
    (axes === nothing || rhs.op != "faq" || !allunique(axes)) && return rhs
    cell = Dict(a => VarExpr(String(s)) for (a, s) in zip(axes, rhs.output_idx))
    function at(e)
        e isa OpExpr || return e
        a = _axes_of(e, refs)
        if a !== nothing
            length(a) == length(axes) && issetequal(a, axes) || return e
            return op("index", e, (cell[n] for n in a)...)
        end
        (e.op in ("index", "makearray") || _is_ref(e) || e.expr_body !== nothing) && return e
        return map_children(at, e)
    end
    body = at(rhs.expr_body)
    return body === rhs.expr_body ? rhs : EarthSciAST.reconstruct(rhs; expr_body = body)
end

# The index sets that a `faq`, or a reference to a definition whose body is
# one, spans; `nothing` for any other expression.
function _axes_of(e, refs)
    e isa OpExpr || return nothing
    e.op == "faq" && return _faq_axes(e)
    (refs !== nothing && _is_ref(e)) || return nothing
    entry = get(refs.registry, String(e.name), nothing)
    body = entry === nothing ? nothing : _entry_get(entry, "body")
    return body === nothing ? nothing : _axes_of(expression_from_json(body), refs)
end

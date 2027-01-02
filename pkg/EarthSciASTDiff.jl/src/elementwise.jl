# ============================================================================
# Operator applications given whole arrays (esm-spec §9.6.11), in one model
# ============================================================================
#
# `twice(u, b)`, with `twice(f, by) = 2 f - by` and `u` an array, applies a
# scalar definition elementwise: its element at a cell is the definition at
# `u`'s element there. `flatten` writes that meaning into the equation, as a
# `faq` over the result's index sets whose body is the right-hand side read at
# the cell, and every analysis here reads that form. A view of a single model
# is built without `flatten`, so the equations that hold such an application
# are taken from the flattened model here. The rule, its broadcasting by
# index-set name and the cellwise variants of a definition are EarthSciAST's;
# none is repeated.

# The references `e` holds in elementwise position, where the lift reaches them
# (esm-spec §9.6.11, "Realization"), whose definition has no array body.
function _applied!(out::Vector{OpExpr}, e, raw)
    e isa OpExpr || return out
    if _is_ref(e)
        _has_array_body(String(e.name), raw) || push!(out, e)
    elseif !(e.op in _NOT_ELEMENTWISE || e.op == "index") || e.op == "broadcast"
        foreach(a -> _applied!(out, a, raw), e.args)
    end
    return out
end

function _has_array_body(name::String, raw)
    d = get(raw, name, nothing)
    b = d === nothing ? nothing : _entry_get(d, "body")
    b === nothing && return false
    o = _entry_get(b, "op")
    o == "makearray" && return true
    # definitions refer to each other without a cycle (esm-spec §9.7.3)
    o in _REF_OPS && return _has_array_body(String(_entry_get(b, "name")), raw)
    oi = o == "faq" ? _entry_get(b, "output_idx") : nothing
    return !(oi === nothing || isempty(oi))
end

# What a whole-array equation gives a value to: (differentiated, name).
function _whole_target(eq)
    l = eq.lhs
    l isa VarExpr && return (false, l.name)
    l isa OpExpr && l.op == "D" && l.args[1] isa VarExpr && return (true, l.args[1].name)
    return nothing
end

# Which of a model's equations may apply a definition elementwise: one that
# holds an application in elementwise position, for a target that is not a
# scalar.
function _may_be_elementwise(eq, vars, raw)
    t = _whole_target(eq)
    t === nothing && return false
    var = get(vars, t[2], nothing)
    var === nothing && return false
    (t[1] ? isempty(something(var.shape, ())) : var.shape !== nothing && isempty(var.shape)) &&
        return false
    return !isempty(_applied!(OpExpr[], eq.rhs, raw))
end

# The equations and definitions of model `name`, with each elementwise
# application lifted as `flatten` lifts it.
function _lift_applications(file::EarthSciAST.EsmFile, name::String, eqs, vars, raw)
    todo = findall(eq -> _may_be_elementwise(eq, vars, raw), eqs)
    (isempty(todo) || !any(v -> !isempty(something(v.shape, ())), values(vars))) && return eqs, raw
    # a flattened system written as one model is lifted already, and its scoped
    # names are not ones `flatten` takes in a declaration (esm-spec §4.9.1.3)
    any(n -> occursin('.', n), keys(vars)) && return eqs, raw
    flat = EarthSciAST.flatten(_single_model(file, name))
    prefix = name * "."
    lifted = Dict{Any, ASTExpr}()
    for eq in flat.equations
        t = _whole_target(eq)
        # a state the pointwise lift put on a grid is an array only there
        (t === nothing || haskey(flat.lifted_shapes, t[2])) && continue
        eq.rhs isa OpExpr && eq.rhs.op == "faq" && (lifted[(t[1], _unscoped(t[2], prefix))] = eq.rhs)
    end
    out = collect(eqs)
    reached = Set{String}()
    for i in todo
        rhs = get(lifted, _whole_target(eqs[i]), nothing)
        rhs === nothing && continue
        new = expression_from_json(_unscoped(EarthSciAST.serialize_expression(rhs), prefix))
        out[i] = EarthSciAST.Equation(eqs[i].lhs, new; _comment = eqs[i]._comment)
        _reach!(reached, EarthSciAST.serialize_expression(new), flat.template_registry)
    end
    extra = [k for k in keys(flat.template_registry) if String(k) in reached && !haskey(raw, String(k))]
    isempty(extra) && return out, raw
    defs = OrderedDict{String, Any}(String(k) => v for (k, v) in raw)
    for k in extra
        defs[String(k)] = _unscoped(flat.template_registry[k], prefix)
    end
    return out, defs
end

# The definitions the references of `x` reach in `reg`.
function _reach!(acc::Set{String}, x, reg)
    for (n, _) in _raw_refs!(Tuple{String, Any}[], x)
        (n in acc || !haskey(reg, n)) && continue
        push!(acc, n)
        _reach!(acc, EarthSciAST.serialize_expression(expression_from_json(_entry_get(reg[n], "body"))), reg)
    end
    return acc
end

# `file` uncoupled, as the view of model `name` reads it: the model alone, or
# with the file's other components when it reads one by its scoped name.
function _single_model(file::EarthSciAST.EsmFile, name::String)
    others = String[
        String(k) for d in (file.models, file.reaction_systems) if d !== nothing for k in keys(d) if String(k) != name
    ]
    whole = any(eq -> any(x -> _reads_component(x, others), (eq.lhs, eq.rhs)), file.models[name].equations)
    dropped = whole ? (:coupling,) : (:models, :reaction_systems, :coupling, :component_templates)
    kept = Dict{Symbol, Any}(
        f => getfield(file, f) for f in fieldnames(EarthSciAST.EsmFile) if !(f in (:esm, :metadata) || f in dropped)
    )
    whole && return EarthSciAST.EsmFile(file.esm, file.metadata; kept...)
    return EarthSciAST.EsmFile(
        file.esm, file.metadata; models = Dict(name => file.models[name]),
        component_templates = OrderedDict{String, Any}("models.$name" => file.component_templates["models.$name"]),
        kept...
    )
end

# Whether `e` reads a variable of one of the components `names`.
function _reads_component(e, names)
    e isa VarExpr && return any(n -> startswith(e.name, n * "."), names)
    e isa OpExpr || return false
    found = false
    EarthSciAST.foreach_child(c -> (found = found || _reads_component(c, names)), e)
    return found
end

# A JSON value of the flattened model in the model's own names.
_unscoped(x::AbstractString, prefix) = startswith(x, prefix) ? String(x[(ncodeunits(prefix) + 1):end]) : String(x)
_unscoped(x::AbstractDict, prefix) =
    OrderedDict{String, Any}(_unscoped(String(k), prefix) => _unscoped(v, prefix) for (k, v) in pairs(x))
_unscoped(x::AbstractVector, prefix) = Any[_unscoped(v, prefix) for v in x]
_unscoped(x, prefix) = x

# An application in elementwise position that still reads a whole array where
# its definition reads a number has no element `flatten` could give a cell: the
# array has no index sets, or one the equation's target lacks
# (`array_shape_mismatch`, esm-spec §9.6.11). Its derivative at a cell does not
# exist either, so the view is refused.
#
# The value of a `makearray` region is not lifted: the band calculus reads it at
# the cell (`_ref_at_cell`). A parameter read both at the element and as a whole
# would need two arguments there, which one reference cannot give, so such an
# application is refused.
function _refuse_whole_arrays(sv::SysView)
    sv.refs === nothing && return sv
    raw = sv.refs.registry
    todo = Tuple{String, OpExpr}[
        (something(_defined_name(eq), lhs_state(eq), "?"), r) for eq in sv.equations
            for r in _applied!(OpExpr[], eq.rhs, raw)
    ]
    inside = OpExpr[]
    foreach(eq -> _applied_in_regions!(inside, eq.rhs, raw), sv.equations)
    isempty(todo) && isempty(inside) && return sv
    ctx = _ctx(sv)
    _with_layer(sv.refs) do
        foreach(((target, r),) -> _refuse_whole_arrays(r, ctx, target), todo)
        foreach(r -> _refuse_two_reads(r, ctx), inside)
    end
    return sv
end

# The applications in elementwise position of a `makearray` region's value.
function _applied_in_regions!(out::Vector{OpExpr}, e, raw)
    e isa OpExpr || return out
    e.op == "makearray" && foreach(v -> _applied!(out, v, raw), e.values)
    EarthSciAST.foreach_child(c -> _applied_in_regions!(out, c, raw), e)
    return out
end

function _refuse_two_reads(r::OpExpr, ctx)
    L = _layer()
    D = _def!(L, r.name)
    D.rank == 0 || return
    for arg in _value_args(r, D), nested in _applied!(OpExpr[], arg, L.registry)
        _refuse_two_reads(nested, ctx)
    end
    for p in D.params
        (p in D.value && p in D.array) || continue
        b = get(something(r.bindings, Dict{String, ASTExpr}()), p, nothing)
        (b === nothing || !is_array_expr(b, ctx)) && continue
        throw(
            BandError(
                "operator `$(D.name)`, applied elementwise inside a `makearray` region, reads its " *
                    "parameter `$p` both at the element and as a whole; define an observed by " *
                    "the application and read that (esm-spec §9.6.11)"
            )
        )
    end
    return
end

function _refuse_whole_arrays(r::OpExpr, ctx, target::String)
    L = _layer()
    D = _def!(L, r.name)
    D.rank == 0 || return
    for p in D.params
        (p in D.value && !(p in D.structural)) || continue
        b = get(something(r.bindings, Dict{String, ASTExpr}()), p, nothing)
        s = b === nothing ? nothing : _expr_shape(L, b, ctx)
        # extents that are not static are refused where they are needed
        (s === nothing || isempty(s)) && continue
        throw(
            BandError(
                "array_shape_mismatch: equation of `$target`: operator `$(D.name)` reads its parameter " *
                    "`$p` as a number and is given a whole array; an array given there must be declared " *
                    "over index sets, each one of the equation's target (esm-spec §9.6.11), and " *
                    "EarthSciAST before 0.23.1 takes such an application in no differential equation"
            )
        )
    end
    return
end

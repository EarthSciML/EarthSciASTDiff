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

# Of a definition of the system, or one derived from it.
_has_array_body(name::String, L::RefLayer) =
    haskey(L.registry, name) ? _has_array_body(name, L.registry) : _def!(L, name).rank > 0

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
function _refuse_whole_arrays(sv::SysView)
    sv.refs === nothing && return sv
    raw = sv.refs.registry
    todo = Tuple{String, OpExpr}[
        (something(_defined_name(eq), lhs_state(eq), "?"), r) for eq in sv.equations
            for r in _applied!(OpExpr[], eq.rhs, raw)
    ]
    isempty(todo) && return sv
    ctx = _ctx(sv)
    _with_layer(sv.refs) do
        foreach(((target, r),) -> _refuse_whole_arrays(r, ctx, target), todo)
    end
    return sv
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

# ── applications the lift does not reach ────────────────────────────────────
#
# An application is an elementwise array expression wherever it is written
# (esm-spec §9.6.11), and three places hold one that `flatten` leaves as it is:
# the value of a `makearray` region, the array an `index` reads, and an argument
# that a definition reads only as an array. Each is written here per cell, as the
# lift writes an equation: a region's value as the `faq` over the region's cells
# of the value read at each, an argument as the `faq` over its index sets, and
# `index(twice(u, b), i)` as `twice(index(u, i), b)`. An operand is read by
# index-set name (esm-spec §4.3.4).

_view_at_cells(sv::SysView) = _read_at_cells(_refuse_whole_arrays(sv))

function _read_at_cells(sv::SysView)
    sv.refs === nothing && return sv
    L = sv.refs
    _with_layer(() -> any(eq -> _unlifted(eq.rhs, L), sv.equations), L) || return sv
    ctx = _ctx(sv)
    eqs = _with_layer(L) do
        map(sv.equations) do eq
            _unlifted(eq.rhs, L) || return eq
            target = something(_defined_name(eq), lhs_state(eq), "?")
            rhs = _cells_of(eq.rhs, get(ctx.axes, target, nothing), ctx, target)
            return EarthSciAST.Equation(eq.lhs, rhs; _comment = eq._comment)
        end
    end
    return SysView(
        sv.variables, eqs, sv.index_sets, sv.domain, sv.data_sources, sv.refs, sv.parameters
    )
end

# Whether `e` holds an application in one of these places.
function _unlifted(e, L::RefLayer)
    e isa OpExpr || return false
    held = e.op == "makearray" ? e.values : e.op == "index" ? e.args[1:1] : _is_ref(e) ? _whole_args(e, L) : ()
    any(x -> !isempty(_applied!(OpExpr[], x, L)), held) && return true
    found = false
    EarthSciAST.foreach_child(c -> (found = found || _unlifted(c, L)), e)
    return found
end

# The arguments of reference `r` that its definition reads only as an array.
function _whole_args(r::OpExpr, L::RefLayer)
    D = _def!(L, r.name)
    bs = something(r.bindings, Dict{String, ASTExpr}())
    return ASTExpr[bs[p] for p in D.params if haskey(bs, p) && p in D.array && !(p in D.value)]
end

# `e` with every such application read per cell. `axes` are the index sets of
# the array `e` is an elementwise part of, `nothing` when it names none.
function _cells_of(e, axes, ctx::Ctx, target::String)
    e isa OpExpr || return e
    L = ctx.refs
    if e.op == "makearray"
        vals = ASTExpr[_region_cells(v, r, axes, ctx, target) for (v, r) in zip(e.values, e.regions)]
        return EarthSciAST.reconstruct(e; values = vals)
    elseif e.op == "index"
        args = ASTExpr[_cells_of(a, nothing, ctx, target) for a in e.args]
        if !isempty(_applied!(OpExpr[], args[1], L)) && is_array_expr(args[1], ctx)
            idx = args[2:end]
            return _push_index(args[1], idx, ctx, _aligned_reads(args[1], idx, _operand_axes(args[1], ctx), ctx, target))
        end
        return EarthSciAST.reconstruct(e; args = args)
    elseif _is_ref(e)
        whole = _whole_args(e, L)
        return map_children(e) do c
            b = _cells_of(c, nothing, ctx, target)
            any(x -> x === c, whole) ? _argument_cells(b, ctx, target) : b
        end
    elseif e.op == "faq"
        return map_children(c -> _cells_of(c, nothing, ctx, target), e)
    end
    return map_children(c -> _cells_of(c, axes, ctx, target), e)
end

# The array argument `e`, over the union of its operands' index sets.
function _argument_cells(e, ctx::Ctx, target::String)
    (isempty(_applied!(OpExpr[], e, ctx.refs)) || _holds_makearray(e)) && return e
    axes = _operand_axes(e, ctx)
    shape = if axes === nothing
        # Specialized definition parameters have extents but no axis names.
        shapes = [_expr_shape(ctx.refs, x, ctx) for x in _operands!(ASTExpr[], e, ctx)]
        allequal(shapes) || return e
        first(shapes)
    else
        Int[_set_size(a, ctx) for a in axes]
    end
    isempty(shape) && return e
    names = _cell_names(e, shape)
    idx = ASTExpr[VarExpr(n) for n in names]
    return _cell_faq(_push_index(e, idx, ctx, _aligned_reads(e, idx, axes, ctx, target)), names, shape)
end

# The value `val` of `region`, whose dimensions are over `axes`. A value spans
# the region's dimensions, or those of more than one cell (esm-spec §4.3.2).
function _region_cells(val, region, axes, ctx::Ctx, target::String)
    shape = Int[_region_bound(r[2]) - _region_bound(r[1]) + 1 for r in region]
    axes === nothing || length(axes) == length(shape) || (axes = nothing)
    extents(names) = Int[get(ctx.index_sets, a, 0) for a in names]
    spanned(full) = full ? collect(eachindex(shape)) : findall(>(1), shape)
    function walk(e)
        e isa OpExpr || return e
        if isempty(_applied!(OpExpr[], e, ctx.refs)) || !is_array_expr(e, ctx)
            (e.op == "makearray" && axes !== nothing && !isempty(e.regions)) ||
                return _cells_of(e, nothing, ctx, target)
            return _cells_of(e, axes[spanned(length(e.regions[1]) == length(shape))], ctx, target)
        end
        # an operand no index can be pushed into keeps its own cells
        _holds_makearray(e) && return map_children(walk, e)
        # one value, at every cell of the region
        _operand_rank(e, ctx) == 0 && return _cells_of(e, nothing, ctx, target)
        own = _operand_axes(e, ctx)
        dims = spanned(
            own === nothing ? _operand_rank(e, ctx) == length(shape) :
                axes === nothing ? length(own) == length(shape) : extents(axes) == shape
        )
        over = own === nothing || axes === nothing ? own : axes[dims]
        shape1 = shape[dims]
        over === nothing || extents(over) == shape1 || throw(
            BandError(
                "array_shape_mismatch: equation of `$target`: an operator application over " *
                    "($(join(over, ", "))), of extents $(join(extents(over), " x ")), is the value of a " *
                    "`makearray` region of $(join(shape, " x ")) cells (esm-spec §4.3.2)"
            )
        )
        names = _cell_names(e, shape1)
        idx = ASTExpr[VarExpr(n) for n in names]
        at = _aligned_reads(e, idx, over, ctx, target)
        return _cell_faq(_push_index(_cells_of(e, nothing, ctx, target), idx, ctx, at), names, shape1)
    end
    return walk(val)
end

# Whether elementwise expression `e` has a `makearray` operand.
_holds_makearray(e) = e isa OpExpr && (
    e.op == "makearray" ||
        (!(e.op in ("faq", "index")) && !_is_ref(e) && any(_holds_makearray, e.args))
)

# The array operands read at the cell of elementwise expression `e`.
function _operands!(out::Vector{ASTExpr}, e, ctx::Ctx)
    if e isa VarExpr
        is_array(ctx, e.name) && push!(out, e)
    elseif e isa OpExpr && e.op == "faq"
        isempty(something(e.output_idx, ())) || push!(out, e)
    elseif e isa OpExpr && e.op != "index"
        foreach(a -> _operands!(out, a, ctx), _is_ref(e) ? _value_args(e, _def!(_layer(), e.name)) : e.args)
    end
    return out
end

_named_axes(x, ctx::Ctx) = x isa VarExpr ? get(ctx.axes, x.name, nothing) : _faq_axes(x)

_operand_rank(e, ctx::Ctx) = maximum(
    x -> x isa VarExpr ? length(ctx.shapes[x.name]) : length(x.output_idx), _operands!(ASTExpr[], e, ctx); init = 0
)

# The union of the operands' index sets in order of first appearance (esm-spec
# §4.3.4); `nothing` when an operand names none.
function _operand_axes(e, ctx::Ctx)
    named = Any[_named_axes(x, ctx) for x in _operands!(ASTExpr[], e, ctx)]
    any(isnothing, named) && return nothing
    return length(unique(named)) == 1 ? named[1] : unique(String[a for axes in named for a in axes])
end

# The indices at which the operands of `e` are read at cell `idx` of its
# result over `axes`. Without `axes` they are read by position.
function _aligned_reads(e, idx, axes, ctx::Ctx, target::String)
    refuse(what) = throw(
        BandError("array_shape_mismatch: equation of `$target`: an operator application reads $what (esm-spec §9.6.11)")
    )
    axes === nothing || length(axes) == length(idx) ||
        refuse("operands over ($(join(axes, ", "))) at $(length(idx)) indices")
    return function (x)
        name = x isa VarExpr ? x.name : "faq"
        own = axes === nothing ? nothing : _named_axes(x, ctx)
        at = own === nothing || own == axes ? idx : _aligned_row_idx(own, axes, idx, target, name)
        rank = x isa VarExpr ? length(ctx.shapes[name]) : length(at)
        rank == length(at) || refuse("`$name` of rank $rank at $(length(at)) indices")
        return at
    end
end

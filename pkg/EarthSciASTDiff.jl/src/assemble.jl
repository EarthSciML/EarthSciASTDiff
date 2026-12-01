# The structural pattern: every band point placed at its (row, column) slot of
# the source model's layout. No value is computed here; the values of `J` and
# its products are EarthSciAST's to evaluate, from the documents of emit.jl
# and products.jl.

_cellname(v::String, cell) = isempty(cell) ? v : "$(v)[$(join(cell, ","))]"

# Column-index evaluation. `evaluate_expr` covers the scalar core; a literal
# `index(const, …)` gather (a `conn[]` connectivity table) is folded here
# first, because the tree-walk's inline-const branch is a build-time resolve,
# not a runtime read.
function _fold_const_gathers(e::ASTExpr, bind::Dict{String, Float64})::ASTExpr
    e isa OpExpr || return e
    if e.op == "index" && e.args[1] isa OpExpr && (e.args[1]::OpExpr).op == "const"
        v = (e.args[1]::OpExpr).value
        for x in e.args[2:end]
            v = v[_eval_cidx(x, bind)]
        end
        return v isa Integer ? IntExpr(Int64(v)) : NumExpr(Float64(v))
    end
    return map_children(x -> _fold_const_gathers(x, bind), e)
end
_eval_cidx(c::ASTExpr, bind::Dict{String, Float64})::Int =
    Int(round(evaluate_expr(_fold_const_gathers(c, bind), bind)))
_eval_guard(g::ASTExpr, bind::Dict{String, Float64})::Bool =
    evaluate_expr(_fold_const_gathers(_fold_index_sums(g, bind), bind), bind) != 0

# A scalar `reduce: "+"` faq node over literal index ranges (the count of a
# folded contraction's tuples in a `where` guard, esm-jacobian-spec.md §4
# `contracted`): one `_fold_index_sums` folds to its value at a point.
_is_index_sum(e) =
    e isa OpExpr && e.op == "faq" && isempty(something(e.output_idx, Any[])) &&
    e.ranges !== nothing && !isempty(e.ranges) && something(e.reduce, "+") == "+" &&
    all(r -> r isa AbstractVector && length(r) == 2 && all(x -> x isa Integer, r), values(e.ranges))

# One index-sum's body at the binding `b2`.
_index_sum_body(body, b2) = body isa IntExpr ? Float64(body.value) :
    evaluate_expr(_fold_const_gathers(_fold_index_sums(body, b2), b2), b2)

# Every scalar index sum (`_is_index_sum`) in `e` folded to its value at the
# point: its index tuples enumerated, its `filter` decided at each, its body
# summed. Index arithmetic, like the rest of the walk.
function _fold_index_sums(e::ASTExpr, bind::Dict{String, Float64})::ASTExpr
    e isa OpExpr || return e
    if _is_index_sum(e)
        names = sort!(collect(keys(e.ranges)))
        b2 = copy(bind)
        total = 0.0
        for tup in Iterators.product((Int(e.ranges[n][1]):Int(e.ranges[n][2]) for n in names)...)
            for (n, v) in zip(names, tup)
                b2[n] = v
            end
            e.filter === nothing || _eval_guard(e.filter, b2) || continue
            total += _index_sum_body(e.expr_body, b2)
        end
        return NumExpr(total)
    end
    return map_children(x -> _fold_index_sums(x, bind), e)
end

# One index sum of a band guard, evaluated across a point walk. Its value
# depends on the point only through `keys` (every name it reads but binds),
# so it is enumerated once per distinct binding of those, not once per point.
# When its `filter` has a conjunct `lhs == c` with `c` a name nothing else in
# the sum reads (a folded column dimension's `cidx == _c`), `c` leaves the key:
# one enumeration buckets the tuples by `lhs`'s value, and each `c` reads its
# bucket. A remapped band's walk then costs what the unfolded band's did.
struct _IndexSum
    slot::String
    node::OpExpr
    names::Vector{String}
    keys::Vector{String}
    c::Union{Nothing, String}
    lhs::Union{Nothing, ASTExpr}
    rest::Union{Nothing, ASTExpr}
    memo::Dict{Vector{Float64}, Any}
end

function _IndexSum(slot::String, e::OpExpr)
    names = sort!(collect(keys(e.ranges)))
    bound = Set{String}(names)
    reads = Set{String}()
    _all_names!(reads, e.expr_body)
    e.filter === nothing || _all_names!(reads, e.filter)
    ks = sort!([n for n in reads if !(n in bound)])
    cs = e.filter === nothing ? ASTExpr[] : _conjuncts(e.filter)
    for (k, cj) in enumerate(cs)
        (cj isa OpExpr && cj.op == "==" && length(cj.args) == 2) || continue
        for (a, l) in ((cj.args[2], cj.args[1]), (cj.args[1], cj.args[2]))
            (a isa VarExpr && !(a.name in bound)) || continue
            others = Set{String}()
            _all_names!(others, e.expr_body)
            _all_names!(others, l)
            foreach(j -> j == k || _all_names!(others, cs[j]), eachindex(cs))
            a.name in others && continue
            rest = _conj(ASTExpr[cs[j] for j in eachindex(cs) if j != k])
            return _IndexSum(
                slot, e, names, filter(!=(a.name), ks), a.name, l, rest,
                Dict{Vector{Float64}, Any}()
            )
        end
    end
    return _IndexSum(slot, e, names, ks, nothing, nothing, nothing, Dict{Vector{Float64}, Any}())
end

function _index_sum_value(s::_IndexSum, bind::Dict{String, Float64})::Float64
    s.c === nothing || haskey(bind, s.c) ||
        return (_fold_index_sums(s.node, bind)::NumExpr).value
    key = Float64[get(bind, n, NaN) for n in s.keys]
    tab = get!(s.memo, key) do
        b2 = copy(bind)
        e = s.node
        total = 0.0
        buckets = Dict{Float64, Float64}()
        for tup in Iterators.product((Int(e.ranges[n][1]):Int(e.ranges[n][2]) for n in s.names)...)
            for (n, v) in zip(s.names, tup)
                b2[n] = v
            end
            f = s.c === nothing ? e.filter : s.rest
            f === nothing || _eval_guard(f, b2) || continue
            if s.c === nothing
                total += _index_sum_body(e.expr_body, b2)
            else
                # `lhs == c` holds exactly where `c` is `lhs`'s value
                v = evaluate_expr(_fold_const_gathers(_fold_index_sums(s.lhs, b2), b2), b2)
                isnan(v) && continue
                v += 0.0
                buckets[v] = get(buckets, v, 0.0) + _index_sum_body(e.expr_body, b2)
            end
        end
        s.c === nothing ? total : buckets
    end
    s.c === nothing && return tab::Float64
    return get(tab::Dict{Float64, Float64}, bind[s.c] + 0.0, 0.0)
end

# A band guard prepared for a point walk: each index sum replaced by a fresh
# slot name, bound at each point to the sum's memoized value.
struct _GuardPlan
    guard::ASTExpr
    sums::Vector{_IndexSum}
end

function _guard_plan(b::Band)::_GuardPlan
    taken = Set{String}(r for r in b.ridx if r isa String)
    union!(taken, first.(b.contracted))
    _all_names!(taken, b.guard)
    sums = _IndexSum[]
    function rw(e)
        e isa OpExpr || return e
        if _is_index_sum(e)
            s = _IndexSum(_fresh!(taken, "_sum$(length(sums) + 1)", "_"), e)
            push!(sums, s)
            return VarExpr(s.slot)
        end
        # an index sum inside another faq reads that faq's indices: left to
        # `_fold_index_sums`, as the faq around it is
        e.op == "faq" && return e
        return map_children(rw, e)
    end
    return _GuardPlan(rw(b.guard), sums)
end

function _eval_guard(p::_GuardPlan, bind::Dict{String, Float64})::Bool
    isempty(p.sums) && return _eval_guard(p.guard, bind)
    b2 = copy(bind)
    for s in p.sums
        b2[s.slot] = _index_sum_value(s, bind)
    end
    return _eval_guard(p.guard, b2)
end

# Every point of one band: `f(cell, cc, cidx)` per (row cell, contracted cell),
# first index fastest, with the column index evaluated there. Column index
# expressions are evaluated per cell ONCE (build-time, not solve-time). A
# point the band's guard (`where`) excludes is not a point of the band.
_foreach_point(f, b::Band) = (_all_points((a...) -> (f(a...); true), b); nothing)

# As `_foreach_point`, stopping at the first point where `f` returns false;
# whether it never did.
function _all_points(f, b::Band)::Bool
    rowcells = isempty(b.rows) ? [Int[]] :
        [collect(c) for c in Iterators.product(((lo:hi) for (lo, hi) in b.rows)...)]
    ccells = isempty(b.contracted) ? [Int[]] :
        [
            collect(c) for c in
            Iterators.product(((lo:hi) for (_, lo, hi) in b.contracted)...)
        ]
    plan = b.guard === nothing ? nothing : _guard_plan(b)
    for cell in rowcells, cc in ccells
        bind = Dict{String, Float64}(
            r => Float64(cell[k2]) for (k2, r) in enumerate(b.ridx) if r isa String
        )
        for (k2, (n, _, _)) in enumerate(b.contracted)
            bind[n] = Float64(cc[k2])
        end
        plan === nothing || _eval_guard(plan, bind) || continue
        f(cell, cc, [_eval_cidx(c, bind) for c in b.cidx]) || return false
    end
    return true
end

# Every band point's (row cell name, column cell name), band by band.
function _scatter_pairs(sv::SysView, entries::Vector{JacEntry})
    pairs = Vector{Tuple{String, String}}()
    for en in entries
        _foreach_point(en.band) do cell, _, cidx
            push!(pairs, (_cellname(en.u, cell), _cellname(en.v, cidx)))
        end
    end
    return pairs
end

# Column slot lookup: state columns index the state vector; time is the
# single column `t`; parameter and forcing columns index the axis's CANONICAL
# column space (esm-jacobian-spec.md §4: the column variables sorted by name,
# each one's cells column-major), built from the system's declared shapes, so
# an array parameter's cells are real columns rather than names the scalar
# `p` NamedTuple cannot hold.
function _colmap(vm0, cols, wrt::Symbol)
    if wrt == :time
        return name -> name == "t" ? 1 : 0, 1, ["t"]
    elseif wrt == :states
        # A cell past a state's extent is a ghost read (0); a column variable
        # with no cell in the layout at all is not a state the layout holds
        # (-1), which `_colslot` refuses rather than skip.
        vars = Set{String}(first(split(String(n), '[')) for n in keys(vm0))
        slot(name) = (
            j = get(vm0, name, 0);
            j != 0 ? j : first(split(name, '[')) in vars ? 0 : -1
        )
        return slot, length(vm0), first.(sort(collect(vm0), by = last))
    else
        cnames = _column_names(cols)
        lut = Dict(n => i for (i, n) in enumerate(cnames))
        return name -> get(lut, name, 0), length(cnames), cnames
    end
end

# The canonical column names of a `jacobian_columns` space, in ordinal order.
function _column_names(cols)::Vector{String}
    names = String[]
    for (v, shape) in cols
        if isempty(shape)
            push!(names, v)
        else
            for c in Iterators.product((1:n for n in shape)...)
                push!(names, _cellname(v, collect(c)))
            end
        end
    end
    return names
end

# The column slot of one scatter pair. A state column whose variable the
# layout does not hold at all resolves nowhere — an observed the band
# calculus took for a state, say — and is an error on every axis rather than
# a silently dropped derivative. On the forcing axis a column is a cell
# of a live buffer, and the ghost-read skip that is legitimate for a stencil
# reading past the domain is not: an unresolvable column there would silently
# drop a gradient, so it is an error (esm-jacobian-spec.md §4). The parameters
# axis follows the state axis: an array parameter read past its extent (a
# face coefficient `K[i+1]` beside `c[i+1]`) is a ghost read.
function _colslot(colslot, colname::String, rowname::String, wrt::Symbol)
    cs = colslot(colname)
    cs == -1 && throw(
        BandError(
            "column `$colname` (row `$rowname`) names no state of the layout; a band " *
                "column must resolve to a state slot or read past a state's extent"
        )
    )
    cs == 0 && wrt == :forcing && throw(
        BandError(
            "column `$colname` (row `$rowname`) is outside the declared extent of its " *
                "variable; on the $wrt axis every column must resolve (no ghost skip)"
        )
    )
    return cs
end

# --------------------------------------------------------------------------- #
# The SOURCE-model layout: `(n, p0, vm0)`.
#
# `jacobian_pattern` needs three things about the source model -- its state
# count, its scalar-parameter NamedTuple and its name -> state-slot map -- and
# by default gets them by running a COMPLETE `build_evaluator` of the source
# and throwing the RHS away, a cost that grows with the grid.
#
# A caller that has ALREADY built the source evaluator can hand the layout in
# and skip the rebuild. That is a sharp edge: a layout from a build with
# different `build_kwargs` (different `const_arrays`, `parameter_overrides`,
# metaparameters, ...) would put every band in the wrong cell with no visible
# symptom -- so the hand-in carries a contract (see `jacobian_pattern`), the
# cheap structural half of which is checked here and the name half at the use
# site.
#
# `source_layout = (u0 = …, p = …, var_map = …)` is that hand-in: the 2nd, 3rd
# and 5th returns of `EarthSciAST.build_evaluator`. `nothing` (the default)
# rebuilds, which is exactly the historical behavior.
function _source_layout(src, model_name, build_kwargs, layout, wrt::Symbol)
    if layout === nothing
        _, u00, p0, _, vm0 = _build_eval(src, model_name; build_kwargs...)
        return (length(u00), p0, vm0)
    end
    for f in (:u0, :var_map)
        hasproperty(layout, f) || throw(
            ArgumentError(
                "source_layout must carry (u0, var_map[, p]); `$f` is missing"
            )
        )
    end
    u0 = getproperty(layout, :u0)
    vm0 = getproperty(layout, :var_map)
    p0 = hasproperty(layout, :p) ? getproperty(layout, :p) : nothing
    n = length(u0)
    length(vm0) == n || throw(
        ArgumentError(
            "source_layout: length(u0) = $n but length(var_map) = $(length(vm0)). " *
                "The layout must come from a `build_evaluator` of the same source with " *
                "the same build_kwargs."
        )
    )
    slots = sort!(collect(values(vm0)))
    slots == 1:n || throw(
        ArgumentError(
            "source_layout: var_map values are not a permutation of 1:$n, so it is " *
                "not a state layout of this model."
        )
    )
    return (n, p0, vm0)
end

# Name lookup with a legible failure: a `source_layout` from the wrong build
# shows up here first, as a name that resolves nowhere.
function _slot(map, name::String, what::String)
    j = get(map, name, 0)
    j == 0 && throw(
        ArgumentError(
            "`$name` is not in the $what model's variable map -- if `source_layout` " *
                "was passed, it does not match a `build_evaluator` of this source with " *
                "these build_kwargs."
        )
    )
    return j
end

# The ROW slot of one scatter pair. A row whose column fell outside the layout
# is never used, so an unresolvable name there is (historically) silent -- but
# with a caller-supplied layout it is the loudest evidence available that the
# layout is from the wrong build, and a layout whose names ALL miss would
# otherwise assemble a silently EMPTY pattern. So under `strict` every row name
# must resolve, column or no column.
function _rowslot(vm0, rowname::String, cs::Int, strict::Bool)
    r = get(vm0, rowname, 0)
    (r == 0 && (strict || cs != 0)) && _slot(vm0, rowname, "source")
    return r
end

"""
    jacobian_pattern(input; wrt = :states, forcing = nothing, coefficients = true) -> (pattern, rownames, colnames, entries)

The structural (global, point-independent) sparsity pattern of the Jacobian
as a `SparseMatrixCSC{Bool}`. `input` is an `EsmFile` + model name pair
(pass a `Tuple`), an `EsmFile` with a single model, or a `FlattenedSystem`.
On the `:parameters` and `:forcing` axes the columns are the canonical column
space of [`jacobian_columns`](@ref).

`coefficients = false` builds the pattern from structure-only entries
(esm-jacobian-spec.md §2.1), which costs no differentiation: a superset of
the default pattern, equal to it unless a band's coefficient simplifies to
zero. `entries` are then the structure-only entries.

The pattern needs the source model's state layout (the name → slot map),
and by default learns it by running a complete `build_evaluator` of the
source and discarding the right-hand side. A caller that has already built
the source evaluator can skip that build by passing its layout:

    # u0, p, var_map: build_evaluator's 2nd, 3rd and 5th returns
    source_layout = (u0 = u0, p = p, var_map = var_map)

!!! warning "Contract"
    The layout MUST come from a `build_evaluator` of the SAME source (same
    document / `FlattenedSystem`, same `model_name`) with the SAME
    `build_kwargs`. Only the cheap parts of that are checked (the state count,
    that the slots are a permutation, that every row name resolves); a layout
    from a build that merely *differs* — other `const_arrays`, other
    `parameter_overrides`, another grid — would put entries in the wrong cells
    with no visible symptom. The default, `nothing`, rebuilds.
"""
function jacobian_pattern(
        input; wrt::Symbol = :states, model_name = nothing, forcing = nothing,
        build_kwargs = NamedTuple(), source_layout = nothing, coefficients::Bool = true
    )
    sv, src = _sv_src(input, model_name)
    entries = jacobian_bands(sv; wrt = wrt, forcing = forcing, coefficients = coefficients)
    _, _, vm0 = _source_layout(src, model_name, build_kwargs, source_layout, wrt)
    colslot, ncol, colnames = _colmap(vm0, _axis_columns(sv, wrt, forcing), wrt)
    n = length(vm0)
    strict = source_layout !== nothing
    I = Int[]; J = Int[]
    for (rowname, colname) in _scatter_pairs(sv, entries)
        r = _rowslot(vm0, rowname, colslot(colname), strict)  # a wrong layout first
        cs = _colslot(colslot, colname, rowname, wrt)
        cs == 0 && continue                          # ghost / out-of-layout column
        push!(I, r); push!(J, cs)
    end
    pattern = sparse(I, J, trues(length(I)), n, ncol, |)
    return (
        pattern = pattern,
        rownames = first.(sort(collect(vm0), by = last)),
        colnames = colnames, entries = entries,
    )
end

_axis_columns(sv::SysView, wrt::Symbol, forcing) =
    wrt in (:parameters, :forcing) ? jacobian_columns(sv; wrt = wrt, forcing = forcing) :
    nothing

# `data_sources = nothing` is the input's own: the document's for an `EsmFile`,
# none for a `FlattenedSystem`, which does not carry them.
_sv_src(file::EarthSciAST.EsmFile, model_name; data_sources = nothing, parameters = nothing) = (
    _with_parameters(
        sysview(
            file, model_name === nothing ? _only_model(file) : model_name;
            data_sources = data_sources === nothing ? file.data_sources : data_sources
        ), parameters
    ), file,
)
_sv_src(flat::EarthSciAST.FlattenedSystem, ::Any; data_sources = nothing, parameters = nothing) =
    (_with_parameters(sysview(flat; data_sources = data_sources), parameters), flat)

# Build the ordinary RHS evaluator for the SAME model `_sv_src` selected: an
# `EsmFile`'s selected model (its only one when none is named), whose names
# the view uses unqualified; a `FlattenedSystem` has no model to name.
function _build_eval(src::EarthSciAST.EsmFile, model_name; kw...)
    name = model_name === nothing ? (length(src.models) == 1 ? first(keys(src.models)) : nothing) :
        String(model_name)
    return _tree_walk_build(src; model_name = name, kw...)
end
_build_eval(src, model_name; kw...) = _tree_walk_build(src; kw...)

# The right-hand side EarthSciAST builds for `input` (a document, a native
# Dict or a flattened system), as the five values the layout and the tests
# read: `(f!, u0, p, tspan, var_map)`. The build is EarthSciAST's
# `Internal.build`: it flattens the document whole, applies the run path's
# shape transforms (an observed declared without a shape takes the union of
# its operands' index sets, esm-spec §4.3.4) and builds, so every name it
# takes and gives is qualified (`Box.c[1,1]`). With `model_name`, that
# model's names are the caller's own: the keys of `param_arrays`,
# `parameter_overrides`, `initial_conditions` and `const_arrays` that name
# its variables are qualified on the way in, and `var_map` and `p` are given
# back unqualified, with the returned `f!` taking `p` by those names (or by
# the qualified ones, or only some of them: the rest at their defaults). A
# flattened system is built as it is, its names already scoped.
const _NAMED_BUILD_KWARGS = (:param_arrays, :parameter_overrides, :initial_conditions, :const_arrays)
_model_variable_names(input::EarthSciAST.EsmFile, m) = Set{String}(keys(input.models[m].variables))
function _model_variable_names(input::AbstractDict, m)
    # a native Dict keys by String, a JSON3 object by Symbol
    g(d, k) = haskey(d, k) ? d[k] : d[Symbol(k)]
    return Set{String}(String(k) for k in keys(g(g(g(input, "models"), m), "variables")))
end
_model_variable_names(input, m) = Set{String}()
function _tree_walk_build(input; model_name = nothing, kw...)
    if input isa EarthSciAST.EsmFile && model_name === nothing && length(input.models) == 1
        model_name = first(keys(input.models))
    end
    if model_name !== nothing
        declared = _model_variable_names(input, String(model_name))
        q(k) = String(k) in declared ? String(model_name) * "." * String(k) : k
        kw = (;
            (
                k => (k in _NAMED_BUILD_KWARGS && v isa AbstractDict ? Dict(q(a) => x for (a, x) in v) : v)
                    for (k, v) in pairs(kw)
            )...,
        )
    end
    b = EarthSciAST.Internal.build(input; kw...)
    model_name === nothing && return (b.f!, b.u0, b.p, b.tspan, b.var_map)
    pre = String(model_name) * "."
    local_name(n) = startswith(n, pre) ? n[(ncodeunits(pre) + 1):end] : n
    vm = Dict{String, Int}(local_name(String(k)) => v for (k, v) in b.var_map)
    # a model without parameters has none to rename (`b.p === nothing`)
    b.p isa NamedTuple || return (b.f!, b.u0, b.p, b.tspan, vm)
    ks = Tuple(Symbol(local_name(String(k))) for k in keys(b.p))
    p = NamedTuple{ks}(Tuple(values(b.p)))
    qk = keys(b.p)
    f0 = b.f!
    p0 = b.p
    # a parameter NamedTuple is read by name (any order, any element type,
    # e.g. dual numbers) and handed on by the qualified names: each parameter
    # by the view's name, else by its qualified one (as EarthSciAST's own
    # `f!` takes it), else at the built default (a NamedTuple of some only)
    pick(pp, k, q) = haskey(pp, k) ? pp[k] : haskey(pp, q) ? pp[q] : p0[q]
    f!(du, u, pp, t) = f0(du, u, pp isa NamedTuple ? NamedTuple{qk}(map((k, q) -> pick(pp, k, q), ks, qk)) : pp, t)
    return (f!, b.u0, p, b.tspan, vm)
end

function _only_model(file::EarthSciAST.EsmFile)
    length(file.models) == 1 ||
        throw(ArgumentError("document has $(length(file.models)) models; pass model_name"))
    return first(keys(file.models))
end

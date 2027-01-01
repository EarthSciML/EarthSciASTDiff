# Sum terms (esm-jacobian-spec.md §9.3): the part of a sum's summand that
# reads the columns, made an array over the indices it uses.
#
# A summand `w · g`, `g` reading a field at several cells (an interpolation's
# source values with their edge rules) under weights `w` that read none, has
# one band per read, each with the whole `w`: the reverse sweep computes the
# weighted sum of the cotangent once per read. Here `g` is an array of its
# own, over exactly the indices it uses. Its cotangent is that weighted sum,
# computed once, and each read takes its share from there.
#
# The sum may be written in an equation, or in an array definition an equation
# references: `D.terms<k>.<p…>@<shape>` holds the k-th such part of D's body,
# `D.summed.<p…>@<shape>` is D with those arrays read, `<p…>` the parameters
# whose arguments read a column. Definitions stay references.

# One array of sum terms: the parameter its reader reads it by, its value (over
# the reader's own names) and its extents.
struct _SumTerm
    param::String
    value::ASTExpr
    ext::Vector{Int}
end

struct _Summed
    def::String
    terms::Vector{_SumTerm}
end

# The most cells of an array of sum terms per cell of the arrays it reads.
const _TERM_CELLS = 8

const _SUMMED_NAME = r"^(.+)\.(?:summed|terms\d+)\.([^.@]+)@(.*)$"

# The walk of one array expression. `act`: the names that depend on a column.
mutable struct _SumWalk
    L::RefLayer
    ctx::Ctx
    act::Set{String}
    activity::IdDict{OpExpr, Bool}
    make::Any                               # (value, extents, the definition it is from) -> the name it is read by
end

# The indices bound around an expression, outermost first, and those a branch around it selects points by.
struct _Around
    names::Vector{String}
    spec::Dict{String, Any}
    gated::Set{String}
end

function _around(a::_Around, e::OpExpr)
    out = String[String(o) for o in something(e.output_idx, Any[]) if o isa AbstractString]
    names = vcat(out, String[n for n in _binders(e) if !(n in out)])
    spec = copy(a.spec)
    for n in names
        spec[n] = get(something(e.ranges, Dict{String, Any}()), n, nothing)
    end
    gated = setdiff(a.gated, names)
    return _Around(vcat(String[n for n in a.names if !(n in names)], names), spec, gated)
end

# Cache by identity for both the walk and the descent through linear operands.
function _reads_act(W::_SumWalk, e)::Bool
    e isa OpExpr || return e isa VarExpr && e.name in W.act
    return get!(W.activity, e) do
        if e.int_var in W.act || !isdisjoint(_binders(e), W.act)
            return !isdisjoint(free_variables(e), W.act)
        end
        e.wrt in W.act || any(c -> _reads_act(W, c), _native_children(e))
    end
end

# The distinct reads of the names `act` in scalar expression `e`, those inside
# the definitions it references at the reference's arguments: canonical JSON =>
# (read, name). `nothing` when it reads one otherwise (a whole array).
function _term_reads(L::RefLayer, e::ASTExpr, act::Set{String})
    out = Dict{String, Tuple{ASTExpr, String}}()
    ok = true
    function walk(x)
        ok || return
        if x isa VarExpr
            x.name in act && (out[x.name] = (x, x.name))
            return
        end
        x isa OpExpr || return
        if x.op == "index" && x.args[1] isa VarExpr
            x.args[1].name in act && (out[skey(x)] = (x, x.args[1].name))
            foreach(walk, x.args[2:end])
            return
        end
        _is_ref(x) || return foreach(walk, _native_children(x))
        D = _def!(L, x.name)
        ps = Set{String}(p for p in D.params if !isdisjoint(free_variables(x.bindings[p]), act))
        isempty(ps) && return
        D.rank == 0 || (ok = false; return)
        inner = get!(() -> _term_reads(L, D.body, ps), L.sweep, (:reads, D.name, sort!(collect(ps))))
        inner === nothing && (ok = false; return)
        for (r, p) in values(inner)
            b = x.bindings[p]
            if r isa VarExpr
                walk(b)
            elseif b isa VarExpr
                y = _subst_names(r, x.bindings)
                out[skey(y)] = (y, b.name)
            else
                ok = false
            end
        end
        return
    end
    walk(e)
    return ok ? out : nothing
end

# The part of summand `e` that reads a column: through products, quotients,
# signs, sums and nested `+` reductions, in each of which it is linear and the
# only operand that reads one. Returns `(part, indices around it, how to write
# `e` with the part replaced)`.
function _sum_part(W::_SumWalk, e::ASTExpr, a::_Around)
    e isa OpExpr || return e, a, identity
    on = Int[k for (k, c) in enumerate(e.args) if _reads_act(W, c)]
    if e.op in ("*", "+", "-") && length(on) == 1 || e.op == "/" && on == [1]
        k = only(on)
        part, b, put = _sum_part(W, e.args[k], a)
        return part, b, x -> OpExpr(e.op, ASTExpr[j == k ? put(x) : c for (j, c) in enumerate(e.args)])
    elseif _plain_sum(W, e) && isempty(something(e.output_idx, Any[]))
        part, b, put = _sum_part(W, e.expr_body, _around(a, e))
        return part, b, x -> EarthSciAST.reconstruct(e; args = ASTExpr[], expr_body = put(x))
    end
    return e, a, identity
end

# Whether `e` is a `faq` that adds, without a filter or join.
_plain_sum(W::_SumWalk, e::OpExpr) = e.op == "faq" && e.expr_body !== nothing &&
    something(e.reduce, "+") == "+" && something(e.semiring, "sum_product") == "sum_product" &&
    e.filter === nothing && e.join === nothing

# The array of the sum `e`'s terms and `e` with it read, or `nothing` where the
# present form is kept (§9.3, the conditions).
function _sum_terms(W::_SumWalk, e::OpExpr, a::_Around)
    _plain_sum(W, e) || return nothing
    part, b, put = _sum_part(W, e.expr_body, _around(a, e))
    part isa OpExpr || return nothing
    fv = free_variables(part)
    I = String[n for n in b.names if n in fv]
    (isempty(I) || !isdisjoint(b.gated, I) || !isdisjoint(_bound_names!(Set{String}(), part), I)) && return nothing
    reads = _term_reads(W.L, part, W.act)
    (reads === nothing || length(reads) < 2) && return nothing
    range(n) = (s = b.spec[n]; s === nothing || !_static_range(s, W.ctx) ? nothing : _range_of(s, W.ctx))
    box = Dict{String, Any}(n => range(n) for n in b.names)
    any(n -> box[n] === nothing, I) && return nothing
    size(ns) = prod(Int[max(0, box[n][2] - box[n][1] + 1) for n in ns]; init = 1)
    cells = size(I)
    # the points the sum evaluates its terms at: at least those over the
    # indices nothing selects by
    points = size(String[n for n in b.names if !(n in b.gated) && box[n] !== nothing])
    r = length(reads)
    (cells > 0 && r * cells < (r - 1) * points) || return nothing
    held = sum(prod(get(W.ctx.shapes, v, Int[]); init = 1) for v in unique!(sort!(String[v for (_, v) in values(reads)])))
    cells <= _TERM_CELLS * held || return nothing
    value = OpExpr(
        "faq", ASTExpr[]; output_idx = Any[I...],
        ranges = Dict{String, Any}(n => Any[1, box[n][2] - box[n][1] + 1] for n in I),
        expr_body = _subst_names(part, Dict{String, ASTExpr}(n => _shifted(n, box[n][1] - 1) for n in I if box[n][1] != 1))
    )
    nm = W.make(value, Int[box[n][2] - box[n][1] + 1 for n in I], nothing)
    read = op("index", VarExpr(nm), ASTExpr[_shifted(n, 1 - box[n][1]) for n in I]...)
    return EarthSciAST.reconstruct(e; args = ASTExpr[], expr_body = put(read))
end

# Whether range `s` is an interval of integers or a declared index set.
function _static_range(s, ctx::Ctx)
    s isa EarthSciAST.IndexSetRef && return haskey(ctx.index_sets, s.from) && isempty(something(s.of, ()))
    s isa AbstractDict && return haskey(ctx.index_sets, String(get(s, "from", ""))) && isempty(something(get(s, "of", nothing), ()))
    s isa AbstractVector || return false
    return length(s) == 2 && all(x -> x isa Integer || x isa IntExpr || x isa NumExpr && isinteger(x.value), s)
end

# `e` with the sums inside it written through their terms' arrays. A
# reference's arguments are left as they are.
function _lift_sums(W::_SumWalk, e::ASTExpr, a::_Around)
    e isa OpExpr && _reads_act(W, e) || return e
    if _is_ref(e)
        D = _def!(W.L, e.name)
        (D.rank > 0 && isdisjoint(free_variables(e), a.names)) || return e
        act = String[p for p in D.params if !isdisjoint(free_variables(e.bindings[p]), W.act)]
        all(p -> e.bindings[p] isa VarExpr && !(p in D.structural), act) || return e
        w = _summed_def!(W.L, D, _shapekey(W.L, D, e.bindings, W.ctx), act)
        w === nothing && return e
        b = Dict{String, ASTExpr}(e.bindings)
        for t in w.terms
            b[t.param] = VarExpr(W.make(_subst_names(t.value, e.bindings), t.ext, D.name))
        end
        return _ref_node(W.L, w.def, Dict{String, ASTExpr}(p => b[p] for p in _def!(W.L, w.def).params))
    end
    if e.op == "faq"
        (e.filter === nothing && e.join === nothing) || return e
        x = _sum_terms(W, e, a)
        x === nothing || return x
        e.expr_body === nothing && return e
        return EarthSciAST.reconstruct(e; args = ASTExpr[], expr_body = _lift_sums(W, e.expr_body, _around(a, e)))
    elseif e.op == "ifelse"
        # The same lower corner must witness every enclosing branch.
        corner = Dict{String, Tuple{Int, Int}}()
        for n in a.names
            _static_range(a.spec[n], W.ctx) || return e
            lo, hi = _range_of(a.spec[n], W.ctx)
            lo <= hi || return e
            corner[n] = (lo, lo)
        end
        truth = _uniform(e.args[1], corner)
        truth === nothing && return e
        b = _Around(a.names, a.spec, union(a.gated, free_variables(e.args[1])))
        args = copy(e.args)
        k = truth ? 2 : 3
        args[k] = _lift_sums(W, args[k], b)
        return OpExpr("ifelse", args)
    end
    return map_children(c -> _lift_sums(W, c, a), e)
end

_no_around() = _Around(String[], Dict{String, Any}(), Set{String}())

# Array definition `D` at binding shape `sk` with the sums of its body that
# read the parameters `act` written through their terms' arrays, a `_Summed`,
# or `nothing` when it has none. Registered once.
function _summed_def!(L::RefLayer, D::_DefInfo, sk, act::Vector{String})
    return get!(() -> _build_summed_def!(L, D, sk, act), L.sweep, (:summed, D.name, sk, act))
end

function _build_summed_def!(L::RefLayer, D::_DefInfo, sk, act::Vector{String})
    body = _specialized(D, sk)
    tag = join(_adjoint_param_tag.(act), ",") * "@" * _shape_tag(D, sk)
    taken = union(Set{String}(D.params), _index_names(body))
    terms = _SumTerm[]
    made = Dict{String, String}()
    own = 0
    function make(value, ext, from)
        if from === nothing
            own += 1
            name = "$(D.name).terms$own.$tag"
            ps = _used_params(value, D.params)
            _register_derived!(L, name, ps, value, "the terms of a sum of $(D.name) that read $(join(act, ", "))")
            value = _ref_node(L, name, _identity_bindings(ps))
        end
        return get!(made, skey(value)) do
            push!(terms, _SumTerm(_fresh!(taken, "_s$(length(terms) + 1)", "_"), value, ext))
            terms[end].param
        end
    end
    W = _SumWalk(L, _def_ctx(L, D, sk), Set{String}(act), IdDict{OpExpr, Bool}(), make)
    out = _lift_sums(W, body, _no_around())
    isempty(terms) && return nothing
    name = "$(D.name).summed.$tag"
    ps = _used_params(out, vcat(D.params, String[t.param for t in terms]))
    _register_derived!(L, name, ps, out, "$(D.name) with the terms of its sums read")
    return _Summed(name, terms)
end

# The definition a sum-terms name denotes, written again from the name alone.
function _summed_from_name!(L::RefLayer, name::String)
    m = match(_SUMMED_NAME, name)
    m === nothing && return nothing
    D = _def!(L, m.captures[1])
    tags = split(m.captures[2], ",")
    act = String[p for p in D.params if _adjoint_param_tag(p) in tags]
    length(act) == length(tags) || return nothing
    _summed_def!(L, D, _parse_shape_tag(D, String(m.captures[3]), name), act)
    return get(L.defs, name, nothing)
end

# A scalar reduction broadcast to an array needs one tangent and one
# cotangent. Stay outside index binders and conditional branches.
function _lift_broadcasts(W::_SumWalk, e::ASTExpr)
    e isa OpExpr || return e
    if e.op == "faq" && isempty(something(e.output_idx, Any[])) && _reads_act(W, e)
        return VarExpr(W.make(e, Int[], nothing))
    end
    e.op in ("+", "-", "*", "/", "^", "makearray") || return e
    return map_children(c -> _lift_broadcasts(W, c), e)
end

# `sv` with the sums of its equations written through their terms' arrays, each
# one more observed; `sv` itself when there is none.
function _sum_view(sv::SysView, wrt::Symbol, forcing, info; reverse::Bool)
    targets = Set{String}(_targets(sv, wrt, forcing, info.obs))
    active = union!(_reader_closure(info.obs, targets), targets)
    wrt == :forcing && setdiff!(active, targets)
    L = sv.refs === nothing ? RefLayer(OrderedDict{String, Any}(), info.ctx.index_sets) : sv.refs
    return _with_layer(L) do
        variables = Dict{String, Any}(sv.variables)
        index_sets = Dict{String, Any}(sv.index_sets)
        equations = collect(Any, sv.equations)
        taken = Set{String}(String(n) for n in keys(variables))
        union!(taken, String(n) for n in keys(index_sets))
        extra = Any[]
        made = Dict{String, String}()
        count = Dict{String, Int}()
        for (i, eq) in enumerate(equations)
            eq.lhs isa OpExpr && eq.lhs.op == "ic" && continue
            s = something(_lhs_subject(_ser_expr(eq.lhs)), "")
            scope, own = _is_scoped(s) ? (first(_split_scoped(s)) * ".", last(_split_scoped(s))) : ("", s)
            function make(value, ext, from)
                return get!(made, skey(value)) do
                    base = scope * replace(something(from, own), r"[^A-Za-z0-9_]" => "_")
                    count[base] = get(count, base, 0) + 1
                    nm = _fresh!(taken, base * "_terms" * string(count[base]), "_")
                    shape = String[]
                    for n in ext
                        ax = _jcax_name(a -> haskey(index_sets, a) && index_sets[a].size != n, n)
                        haskey(index_sets, ax) || (index_sets[ax] = EarthSciAST.IndexSet("interval"; size = n))
                        push!(shape, ax)
                    end
                    variables[nm] = EarthSciAST.ModelVariable(EarthSciAST.UnknownVariable; shape = shape)
                    push!(extra, EarthSciAST.Equation(VarExpr(nm), value))
                    nm
                end
            end
            W = _SumWalk(L, info.ctx, active, IdDict{OpExpr, Bool}(), make)
            rhs = isempty(get(info.ctx.shapes, s, Int[])) ? eq.rhs : _lift_broadcasts(W, eq.rhs)
            reverse && (rhs = _lift_sums(W, rhs, _no_around()))
            rhs === eq.rhs || (equations[i] = EarthSciAST.Equation(eq.lhs, rhs; _comment = eq._comment))
        end
        isempty(extra) && return sv
        return SysView(
            variables, append!(equations, extra), index_sets, sv.domain, sv.data_sources, sv.refs, sv.parameters
        )
    end
end

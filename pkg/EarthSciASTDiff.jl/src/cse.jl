# Hash-consed common-subexpression extraction over emitted band coefficients
# — the template half of the coefficient-size control roadmap item.
#
# Repeated coefficient subtrees (across bands, and repeated occurrences
# within one band) are hoisted into zero-parameter, match-less
# `expression_templates` entries carried INSIDE the `jacobians` block
# (esm-jacobian-spec.md §4); each occurrence is replaced by an
# `apply_expression_template` reference. This reuses the format's single
# structural-substitution mechanism (esm-spec §9.6) rather than inventing a
# new sharing construct: a zero-param template is a fixed named fragment,
# references may form a DAG (template body referencing an earlier template),
# and expansion is pure syntactic substitution — so
# [`expand_templates`](@ref) reproduces the original trees exactly.
#
# Free index names inside a hoisted fragment (band row indices, faq
# output indices) stay free in the template body and re-bind at the
# reference site after expansion — deliberate capture, since extraction is
# exact subtree factoring, not hygienic abstraction.

# ── interning ────────────────────────────────────────────────────────────────
#
# Every structurally distinct subtree gets a dense CSE id (1, 2, …) in
# first-encounter post-order over the inputs, a node's CHILD SLOTS in the
# order esm-jacobian-spec §4.1 fixes (`_cse_children`), so a child's id is
# always smaller than its parent's and every binding numbers alike. Equality
# is the structural id of hashcons.jl ([`sid`](@ref), whose identity memo
# also means a subtree the inputs share in memory is keyed once); the CSE id
# is a dense renumbering of the structural ids in that walk order. A subtree
# already numbered is not walked again, so the walk visits each distinct
# subtree once.

struct _CSEIndex
    ix::StructIndex
    dense::Vector{Int}              # structural id → CSE id (0: not yet)
    reps::Vector{ASTExpr}           # representative subtree per CSE id
    kids::Vector{Vector{Int}}       # child CSE ids per CSE id, in slot order
    nnodes::Vector{Int}             # full subtree node count per CSE id
end
_CSEIndex() = _CSEIndex(StructIndex(), Int[], ASTExpr[], Vector{Int}[], Int[])

# The field `s` of `e`, or `nothing` when this EarthSciAST's `OpExpr` has no
# such field (`hasfield` on the type folds to a constant).
_cse_field(e::OpExpr, s::Symbol) = hasfield(OpExpr, s) ? getfield(e, s) : nothing

"""
    _cse_children(e::OpExpr) -> Vector{ASTExpr}

The child slots of `e` in the order of esm-jacobian-spec §4.1: `args`,
`lower`, `upper`, `expr`, `filter`, `values`, `key`,
`bindings` by ascending key. Expressions inside `ranges` are part of the node,
not slots. Throws if `map_children` reaches a child this list misses (a field
a newer EarthSciAST added), rather than silently numbering it differently
from the other bindings.
"""
function _cse_children(e::OpExpr)::Vector{ASTExpr}
    cs = Vector{ASTExpr}(e.args)
    for f in (:lower, :upper, :expr_body, :filter)
        c = _cse_field(e, f)
        c === nothing || push!(cs, c)
    end
    v = _cse_field(e, :values)
    v === nothing || append!(cs, v)
    kx = _cse_field(e, :key)
    kx === nothing || push!(cs, kx)
    b = _cse_field(e, :bindings)
    if b !== nothing
        for name in sort!(collect(keys(b)))
            push!(cs, b[name])
        end
    end
    nnative = length(_native_children(e))
    rg = _cse_field(e, :ranges)
    nrange = 0
    if rg !== nothing
        for r in values(rg)
            r isa AbstractVector && (nrange += count(x -> x isa ASTExpr, r))
        end
    end
    nnative == length(cs) + nrange || throw(
        ArgumentError(
            "cse_templates: `$(e.op)` node has an expression child outside the " *
                "child slots of esm-jacobian-spec §4.1"
        )
    )
    return cs
end

function _cse_fresh!(t::_CSEIndex, s::Int, e::ASTExpr, kids::Vector{Int})::Int
    nn = 1
    for k in kids
        nn += t.nnodes[k]
    end
    push!(t.reps, e); push!(t.kids, kids); push!(t.nnodes, nn)
    length(t.dense) < s && append!(t.dense, zeros(Int, s - length(t.dense)))
    t.dense[s] = length(t.reps)
    return length(t.reps)
end

_cse_dense(t::_CSEIndex, s::Int) = s <= length(t.dense) ? t.dense[s] : 0

# CSE id of `e`, numbering every subtree not seen before. Iterative: a deep
# chain costs no stack.
function _cse_id!(t::_CSEIndex, e::ASTExpr)::Int
    s = sid(t.ix, e)                        # keys the whole tree (iterative)
    d = _cse_dense(t, s)
    d == 0 || return d
    e isa OpExpr || return _cse_fresh!(t, s, e, Int[])
    # frame: (node, its structural id, child slots, child CSE ids so far)
    stack = Tuple{OpExpr, Int, Vector{ASTExpr}, Vector{Int}}[(e, s, _cse_children(e), Int[])]
    id = 0
    while !isempty(stack)
        n, sn, cs, kids = stack[end]
        if length(kids) < length(cs)
            c = cs[length(kids) + 1]
            sc = sid(t.ix, c)               # memo hit / leaf lookup
            dc = _cse_dense(t, sc)
            if dc != 0
                push!(kids, dc)
            elseif c isa OpExpr
                push!(stack, (c, sc, _cse_children(c), Int[]))
            else
                push!(kids, _cse_fresh!(t, sc, c, Int[]))
            end
            continue
        end
        pop!(stack)
        id = _cse_fresh!(t, sn, n, kids)
        isempty(stack) || push!(stack[end][4], id)
    end
    return id
end

# ── extraction ───────────────────────────────────────────────────────────────

# A product's observed buffers are filled eagerly. For each distinct
# coefficient, exclude subtrees reached only through a lazy operand.
# A subtree also read on an eager path of that coefficient is safe there.
function _conditional_subtrees(t::_CSEIndex, roots, min_nodes, conditions)
    n = length(t.reps)
    eager_slots = [
        r isa OpExpr && r.op in ("ifelse", "and", "or") ? min(1, length(kids)) : length(kids)
            for (r, kids) in zip(t.reps, t.kids)
    ]
    # Share reachability over all roots first. Only candidates reached both
    # eagerly and lazily need a coefficient-specific check.
    eager, lazy = falses(n), falses(n)
    eager[roots] .= true
    for id in n:-1:1
        for (slot, k) in enumerate(t.kids[id])
            if slot <= eager_slots[id]
                eager[k] |= eager[id]
                lazy[k] |= lazy[id]
            else
                lazy[k] |= eager[id] || lazy[id]
            end
        end
    end
    inline, mixed = falses(n), falses(n)
    for id in 1:n
        lazy[id] || continue
        r = t.reps[id]
        if t.nnodes[id] + (id in conditions ? 3 : 0) >= min_nodes &&
                r isa OpExpr && r.op != "apply_expression_template"
            inline[id] = !eager[id]
            mixed[id] = eager[id]
        end
    end
    any(mixed) || return inline

    # Cache which shared subgraphs can reach a mixed candidate. The eager
    # walk needs only those candidates and the guards that can defer them.
    contains_mixed, eager_work = falses(n), falses(n)
    scan_root = zeros(Int, n)
    for id in 1:n
        kids, split = t.kids[id], eager_slots[id]
        eager_kids, lazy_kids = @view(kids[1:split]), @view(kids[(split + 1):end])
        contains_mixed[id] = mixed[id] || any(k -> contains_mixed[k], kids)
        if any(k -> contains_mixed[k], lazy_kids)
            scan_root[id] = id
        else
            slot = findfirst(k -> scan_root[k] != 0, eager_kids)
            if slot !== nothing
                child = eager_kids[slot]
                # A sibling with eager work may make a lazy candidate safe.
                scan_root[id] = all(k -> k == child || !eager_work[k], eager_kids) ?
                    scan_root[child] : id
            end
        end
        eager_work[id] = mixed[id] || scan_root[id] != 0 || any(k -> eager_work[k], eager_kids)
    end
    visited = zeros(Int, n)
    stack, branches = Int[], Int[]
    for root in unique(scan_root[roots])
        root == 0 && continue
        push!(stack, root)
        while !isempty(stack)
            id = pop!(stack)
            (visited[id] == root || !eager_work[id]) && continue
            visited[id] = root
            kids, split = t.kids[id], eager_slots[id]
            append!(stack, @view kids[1:split])
            append!(branches, @view kids[(split + 1):end])
        end
        while !isempty(branches)
            id = pop!(branches)
            (visited[id] == root || !contains_mixed[id]) && continue
            visited[id] = root
            inline[id] |= mixed[id]
            append!(branches, t.kids[id])
        end
    end
    return inline
end

# The subtrees with an occurrence under a loop of a coefficient's own that binds
# an index they read, such as a term of an inner sum. An observed has only the
# axes of the band, and no value for that index.
function _loop_bound_subtrees(t::_CSEIndex)
    n = length(t.reps)
    own = [r isa OpExpr ? _binders(r) : String[] for r in t.reps]
    names = Set{String}(Iterators.flatten(own))
    bound = falses(n)
    isempty(names) && return bound
    none = Set{String}()
    reads = fill(none, n)                # the indices of `names` each reads, less its own
    for id in 1:n
        r = t.reps[id]
        r isa VarExpr && r.name in names && (reads[id] = Set{String}((r.name,)))
        r isa OpExpr || continue
        s = union(none, (reads[k] for k in t.kids[id])...)
        # Interval endpoints are part of the shell, outside the CSE child slots.
        for rg in values(something(r.ranges, Dict{String, Any}()))
            if rg isa AbstractVector
                for x in rg
                    x isa ASTExpr && union!(s, free_variables(x))
                end
            else
                union!(s, _range_parents(rg))
            end
        end
        r.ranges === nothing || intersect!(s, names)
        setdiff!(s, own[id])
        isempty(s) || (reads[id] = s)
    end
    around = [Set{String}() for _ in 1:n]               # the indices bound around some occurrence
    for id in n:-1:1
        bound[id] = !isempty(around[id])
        inner = union!(around[id], own[id])
        isempty(inner) && continue
        for k in t.kids[id]
            # Keep only binders the child reads, even when many loops share it.
            small, large = length(inner) < length(reads[k]) ? (inner, reads[k]) : (reads[k], inner)
            for name in small
                name in large && push!(around[k], name)
            end
        end
    end
    return bound
end

"""
    cse_templates(exprs; min_nodes = 12, prefix = "jt")
        -> (templates::OrderedDict{String,ASTExpr}, rewritten::Vector{ASTExpr})

Extract repeated subtrees of `exprs` by the rule of esm-jacobian-spec §4.1.
Every structurally distinct subtree is visited once, largest first (ties in
first-encounter post-order over the inputs). Its count is its number of
occurrences that remain once every larger extracted subtree is replaced by a
reference and kept once as a template body. A subtree that spans at least
`min_nodes` AST nodes and still counts at least 2 is extracted, named
`"\$(prefix)\$k"` in visiting order, and every occurrence (in the inputs and
in larger template bodies) is replaced by an `apply_expression_template`
reference. The result is a reference DAG, acyclic by strict containment, and
a body only references templates named after it. Θ(distinct subtrees ·
log) after one walk of the inputs (a subtree shared in memory is walked
once).

With `observed`, the extracted subtrees are to be variables rather than
fragments put back where they were, and a subtree that reads an index bound by
a loop around it inside its input stays where it is.
"""
function cse_templates(
        exprs::Vector{ASTExpr}; min_nodes::Int = 12,
        prefix::String = "jt", support_conditions::Union{Nothing, Vector{ASTExpr}} = nothing,
        observed::Bool = support_conditions !== nothing
    )
    t = _CSEIndex()
    roots = Int[_cse_id!(t, e) for e in exprs]
    n = length(t.reps)
    # Largest first; equal sizes cannot contain one another, so the tie order
    # only decides names, and first encounter (id order) settles it.
    order = sortperm(t.nnodes; rev = true, alg = Base.Sort.DEFAULT_STABLE)
    uses = zeros(Int, n)
    # Support tests read these existing subtrees even when a containing
    # guard is extracted. For a condition read by multiple support tests,
    # count the three other nodes of the support ifelse toward its threshold.
    conditions = BitSet()
    for e in something(support_conditions, ())
        id = _cse_dense(t, sid(t.ix, e))
        uses[id] >= 1 && push!(conditions, id)
        uses[id] += 1
    end
    # Even an empty support list selects product observed hoisting.
    inline = support_conditions === nothing ? falses(n) :
        _conditional_subtrees(t, roots, min_nodes, conditions)
    observed && (inline .|= _loop_bound_subtrees(t))
    for r in roots
        uses[r] += 1
    end
    name = Vector{String}(undef, n)
    extracted = falses(n)
    names = String[]
    for id in order
        # Nothing from here on is large enough to extract, and a count only
        # decides extraction, so the rest need no counts.
        t.nnodes[id] + (isempty(conditions) ? 0 : 3) < min_nodes && break
        r = t.reps[id]
        if !inline[id] && uses[id] >= 2 && t.nnodes[id] + (id in conditions ? 3 : 0) >= min_nodes &&
                r isa OpExpr && r.op != "apply_expression_template"
            extracted[id] = true
            push!(names, "$(prefix)$(length(names) + 1)")
            name[id] = names[end]
        end
        # An extracted subtree's body is kept once; any other is inlined
        # wherever it occurs.
        w = extracted[id] ? 1 : uses[id]
        for k in t.kids[id]
            uses[k] += w
        end
    end
    isempty(names) && return OrderedDict{String, ASTExpr}(), ASTExpr[exprs...]
    # Rewrite bottom-up in id order (children first): `body[id]` is the
    # subtree with its children rewritten, `out[id]` what a parent holds.
    body = Vector{ASTExpr}(undef, n)
    out = Vector{ASTExpr}(undef, n)
    for id in 1:n
        r = t.reps[id]
        b = isempty(t.kids[id]) ? r : _cse_rebuild(r, t.kids[id], out)
        body[id] = b
        out[id] = extracted[id] ?
            OpExpr("apply_expression_template", ASTExpr[]; name = name[id]) : b
    end
    templates = OrderedDict{String, ASTExpr}()
    for id in order
        extracted[id] && (templates[name[id]] = body[id])
    end
    return templates, ASTExpr[out[r] for r in roots]
end

# `r` with each child slot replaced by `out` of its CSE id. `map_children`
# visits fields in its own order, so a child is matched to its slot by
# identity; a child that is no slot (inside `ranges`) is kept. Identity-
# preserving: an unchanged node is returned as is.
function _cse_rebuild(r::OpExpr, ks::Vector{Int}, out::Vector{ASTExpr})::ASTExpr
    cs = _cse_children(r)
    slot = IdDict{Any, Int}()
    for (j, c) in enumerate(cs)
        get!(slot, c, j)
    end
    return map_children(c -> (j = get(slot, c, 0); j == 0 ? c : out[ks[j]]), r)
end

"""
    expand_templates(e::ASTExpr, registry) -> ASTExpr

Inverse of [`cse_templates`](@ref): substitute every zero-parameter
`apply_expression_template` reference by its body from `registry`
(name → body `ASTExpr`), recursively (the registry is a DAG). Throws
`ArgumentError` on a reference to a name the registry does not contain.
"""
function expand_templates(e::ASTExpr, registry::AbstractDict{String, ASTExpr})::ASTExpr
    e isa OpExpr || return e
    if e.op == "apply_expression_template"
        e.name !== nothing && haskey(registry, e.name) || throw(
            ArgumentError(
                "apply_expression_template reference `$(e.name)` not in the block's " *
                    "expression_templates"
            )
        )
        return expand_templates(registry[e.name], registry)
    end
    return map_children(x -> expand_templates(x, registry), e)
end

# Branch-aware simplification — the `ifelse` half of the coefficient-size
# control for limiter-heavy schemes (README roadmap). `EarthSciAST.simplify`
# folds constants and algebraic identities but treats `ifelse` as an opaque
# operator, so two dominant swell sources survive it untouched:
#
#   1. the min/max left-fold derivative rule keeps the FULL condition tree
#      even when both branch derivatives agree (often both a literal, e.g.
#      the two branches of d(min(2u,3u))/dv for an unrelated v);
#   2. `index(makearray…)` region lowering nests region-membership `ifelse`
#      chains, and the product rule replicates them — along one path the
#      same condition then appears many times, each occurrence carrying a
#      dead (path-inconsistent) branch.
#
# Both are exact, point-independent rewrites: an ESM expression is pure, so
# within one evaluation a repeated condition subtree has one value, and an
# `ifelse` whose branches are structurally equal is that branch. Dropping a
# dead branch can only REMOVE structurally unreachable sites, so the global
# (branch-union) sparsity pattern remains valid and point-independent.

"""
    simplify_branches(e::ASTExpr) -> ASTExpr

Conditional-specific simplification, complementing `EarthSciAST.simplify`:

  * `ifelse(lit, a, b)` → `a` (lit ≠ 0) or `b` (lit == 0);
  * `ifelse(c, a, a)`   → `a` when the branches are structurally equal;
  * same-condition pruning along a path: inside the true branch of
    `ifelse(c, …)` any nested `ifelse(c, a₂, b₂)` collapses to `a₂`, inside
    the false branch to `b₂` (conditions compared structurally).

Bottom-up; nodes are rebuilt only where something changed.

STRUCTURAL EQUALITY, AND ITS COST. Conditions and branches are compared by
structure, and the pass asks for that comparison at every `ifelse` node it
meets. Doing it with [`skey`](@ref) — a full re-serialization of the subtree
— makes the pass Θ(n·depth): each of the `k` levels of an `index(makearray…)`
region chain re-serializes the whole chain below it, and the product rule
replicates such chains along a path. The
comparisons therefore go through hashcons.jl: a [`shash`](@ref) mismatch —
O(1) per node — settles the common case where the two differ, and only a
match pays for the exact answer from [`StructIndex`](@ref), whose bottom-up
interning keys a node from its own shell plus its children's ids (Θ(n) for
the tree, O(1) per compare) and memoizes on node identity, so the
identity-preserving rewrites below re-key nothing they did not change. Same
equality relation as `skey`, so the pass is unchanged.

The second Θ(n·depth) term is `_assume`, which re-descends a branch looking
for a condition that is usually not there at all. A running count of the
conditions the bottom-up pass has already built decides that in O(1) at the
branch, so a `k`-level chain costs Θ(n) instead of Θ(n·k); see `_sbr`.
"""
simplify_branches(e::ASTExpr)::ASTExpr = _sbr(e, _SbrCtx())

struct _SbrCtx
    ix::StructIndex
    hx::StructHash
    seen::Dict{UInt, Int}   # condition hash → surviving `ifelse` nodes already built
end
# `_simp` ends by writing each literal as a document does, so two branches or
# conditions that differ only there (`0` and `0.0`) are already one.
_SbrCtx() = _SbrCtx(StructIndex(; wire = true), StructHash(; wire = true), Dict{UInt, Int}())

_skc(e::ASTExpr, cx::_SbrCtx) = sid(cx.ix, e)
_note!(cx::_SbrCtx, h::UInt) = (cx.seen[h] = get(cx.seen, h, 0) + 1)

# Structural equality, filtered. Identity settles the shared case, the
# structural hash settles the (overwhelmingly common) unequal case in one
# `UInt` compare, and only a hash match pays for interning. Exact — `shash`
# is a filter, never the answer (hashcons.jl).
_same(x::ASTExpr, y::ASTExpr, cx::_SbrCtx) =
    x === y || (shash(cx.hx, x) == shash(cx.hx, y) && _skc(x, cx) == _skc(y, cx))

function _sbr(e::ASTExpr, cx::_SbrCtx)::ASTExpr
    e isa OpExpr || return e
    e2 = map_children(x -> _sbr(x, cx), e)
    (e2.op == "ifelse" && length(e2.args) == 3) || return e2
    c, a, b = e2.args
    if c isa NumExpr || c isa IntExpr
        return iszero_lit(c) ? b : a
    end
    hck = shash(cx.hx, c)
    # SAME-CONDITION PRUNING, SKIPPED WHEN THERE IS NOTHING TO PRUNE. `_assume`
    # re-descends a whole branch hunting for a nested test of THIS condition,
    # so a `k`-deep `ifelse` chain costs a full sub-chain walk at every level —
    # Θ(n·k) — and `index(makearray…)` lowering (inline.jl) builds exactly that
    # chain, one level per `makearray` REGION (a stencil scheme's interior plus
    # each boundary face), with the product rule replicating it. `cx.seen` says
    # when the descent cannot find anything: the pass is bottom-up, so every
    # `ifelse` surviving into either branch has already been built and counted
    # here (or, given a new condition by `_assume`, counted there), and a
    # condition with no count has no nested twin to collapse — `_assume` would
    # have returned the branch unchanged (its rewrite goes through the
    # identity-preserving `map_children`).
    # Counting by `shash` rather than by id keeps the census O(1) per node; a
    # collision can only put us back on the walk we would always have taken.
    if get(cx.seen, hck, 0) == 0
        a2, b2 = a, b
    else
        ck = _skc(c, cx)
        a2 = _assume(a, hck, ck, true, cx)
        b2 = _assume(b, hck, ck, false, cx)
    end
    _same(a2, b2, cx) && return a2
    _note!(cx, hck)                    # this `ifelse` survives into the result
    return (a2 === a && b2 === b) ? e2 : op("ifelse", c, a2, b2)
end

# Rewrite `e` under the assumption that the condition identified by
# (`hck`, `ck`) has the truth value `val`: every `ifelse` on that same
# condition collapses to the corresponding branch. `hck` filters, `ck` decides.
function _assume(e::ASTExpr, hck::UInt, ck::Int, val::Bool, cx::_SbrCtx)::ASTExpr
    e isa OpExpr || return e
    if e.op == "ifelse" && length(e.args) == 3 &&
            shash(cx.hx, e.args[1]) == hck && _skc(e.args[1], cx) == ck
        return _assume(e.args[val ? 2 : 3], hck, ck, val, cx)
    end
    r = map_children(x -> _assume(x, hck, ck, val, cx), e)
    # An `ifelse` whose condition held a test of this one now has a new
    # condition, which no count covers: count it, or an enclosing test of
    # that new condition would skip a descent that has something to prune.
    if r !== e && r.op == "ifelse" && length(r.args) == 3 && r.args[1] !== e.args[1]
        _note!(cx, shash(cx.hx, r.args[1]))
    end
    return r
end

# Wire-canonical literal normalization. On parse, EarthSciAST turns an
# integral Int64-representable float literal into an INTEGER literal
# (CONFORMANCE_SPEC §5.5.3.1 rule 1), while `simplify`'s mixed int/float
# constant folds produce float literals (`2 * 1.0` → `NumExpr(2.0)`). Keep
# in-memory coefficients in the parse-canonical form, or emit→parse
# round-trips (and cross-binding goldens) change the structural key.
#
# A NON-FINITE literal has no JSON spelling, so it goes back to the quotient
# that folded to it, as ESM writes one (the esm:std calendar templates'
# out-of-range branch is `0/0`): NaN is `0/0`, ±Inf is `±1/0`. `simplify`
# refolds it, and every simplification here ends in this normalization.
_canon_lit(e::ASTExpr) = e
function _canon_lit(e::NumExpr)
    x = e.value
    isnan(x) && return op("/", IntExpr(0), IntExpr(0))
    isinf(x) && return op("/", IntExpr(x > 0 ? 1 : -1), IntExpr(0))
    return _wire_leaf(e)
end
function _canon_lits(e::ASTExpr)::ASTExpr
    e isa OpExpr && return map_children(_canon_lits, e)
    return _canon_lit(e)
end

# `EarthSciAST.simplify` with the special functions held out of constant
# folding (spec §3.1). The simplifier folds an all-literal node through the
# evaluator, and the bindings' evaluators compute `gamma`/`loggamma`/`erf`/
# `erfc` with different libraries (SpecialFunctions, Python `math`, Rust
# `libm`), none correctly rounded: a folded `gamma(2.5)` could differ by an
# ulp between bindings. Each such node (its arguments simplified first) is
# swapped for a placeholder name the simplifier cannot fold, then put back.
# A name and a non-literal node meet the same algebraic rules, so nothing
# else changes. The Python and Rust ports decline the fold directly.
const NOFOLD_OPS = ("gamma", "loggamma", "erf", "erfc")

function _hold_nofold!(held::Dict{String, ASTExpr}, e::ASTExpr)::ASTExpr
    e isa OpExpr || return e
    e2 = map_children(c -> _hold_nofold!(held, c), e)
    e2.op in NOFOLD_OPS || return e2
    name = "__nofold⟦$(length(held) + 1)⟧"
    held[name] = map_children(simplify, e2)
    return VarExpr(name)
end

function _simplify(e::ASTExpr)::ASTExpr
    held = Dict{String, ASTExpr}()
    h = _hold_nofold!(held, e)
    isempty(held) && return simplify(e)
    return _restore_nofold(held, simplify(h))
end

# A held node can hold another (`erf(gamma(2.5))`): put back recursively.
function _restore_nofold(held::Dict{String, ASTExpr}, e::ASTExpr)::ASTExpr
    e isa VarExpr && haskey(held, e.name) && return _restore_nofold(held, held[e.name])
    e isa OpExpr || return e
    return map_children(c -> _restore_nofold(held, c), e)
end

# The coefficient simplifier used throughout the band calculus: algebraic
# pass, branch pass, a final algebraic pass to fold whatever the branch
# collapse exposed (e.g. an `ifelse` that became a literal inside a sum),
# then literal normalization to the wire-canonical form.
_simp(e::ASTExpr)::ASTExpr = _canon_lits(_simplify(simplify_branches(_simplify(e))))

# `_simp` memoized on structure, for the coefficients of one band
# computation. A clipped body yields one coefficient per region and site, and
# the regions of a stencil operator mostly agree (ReSEACT's advection term:
# ~6000 coefficients, ~500 bands once merged), so most are a coefficient
# already simplified. `_simp` is a function of structure alone, so a
# structural id (`sid`, which interns each distinct node once and sees the
# sharing the derivative memo leaves between regions) decides the repeat.
# The inputs of the current region are recorded (`pending`) so that
# `_end_region!` (expr_helpers.jl) can evict the ids of their region-local
# nodes once the region is done.
struct _SimpMemo
    ix::StructIndex
    out::Dict{Int, ASTExpr}
    pending::Vector{OpExpr}
end
_SimpMemo() = _SimpMemo(StructIndex(), Dict{Int, ASTExpr}(), OpExpr[])
function _simp(e::ASTExpr, m::_SimpMemo)::ASTExpr
    e isa OpExpr || return _simp(e)
    push!(m.pending, e)
    return get!(() -> _simp(e), m.out, sid(m.ix, e))
end

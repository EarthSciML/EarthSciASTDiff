"""Named steps on every axis (spec §4.6; the reference's steps.jl).

The bands of a row are composed through the observed graph rather than read
off the row with every observed inlined. Each observed that moves with the
axis is a column of the band calculus; its own definition is differentiated
once, and its bands onto the axis's targets are composed once and memoized,
so the cost grows with the number of observed, not with the number of paths
through them. Nothing is inlined and then deduplicated, and there is no
threshold.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace

from earthsci_ast.esm_types import ExprNode
from earthsci_ast.expr_walk import map_children
from earthsci_ast.expression import free_variables

from .bands import (
    Band,
    BandError,
    Ctx,
    bands_in,
    join_key,
    join_names,
    merge_bands,
    merge_joins,
    normalize_band,
    rename_join,
)
from .clip import _exact_index_magnitude, _index_box, canon_index
from .companions import _faq_over, _obs_extents, _row_names_of, region_array
from .expr_helpers import add, is_zero, mul, op, skey, stable_json
from .inline import InlineError, all_names, subst_free
from .reductions import conj, conj_list, conjuncts, fresh, split_guard
from .simplify_branches import canon_lits, simp
from .simplify_port import simplify_jl
from .system import _moving_observed, _opaque_deps, _subscript_observed

_CMP = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
}


class Steps:
    """One pass's named-step layout (steps.jl ``_Steps``): ``targets`` the
    axis's columns; ``cols`` the observed that move with them and are columns
    too (those a column index does not need inlined); ``inline`` the pass's
    inlining map (the observed a column index reads); ``ctx`` the band
    context with every column's extents; ``composed`` the bands of each
    observed onto the targets, memoized by offset mode; ``partials`` the
    reads of the named direct partials (§4.6), by observed, column, direct
    band and position, and ``npartials`` how many each observed has."""

    def __init__(
        self,
        targets,
        cols,
        inline,
        obs,
        ctx,
        scalars,
        co,
        letter="u",
        taken=None,
        *,
        canonical_offsets=False,
        narrow=(),
    ):
        # each narrow step with the targets whose bands end on it
        self.narrow = dict(narrow)
        self.letter = letter
        self.taken = taken if taken is not None else set()
        self.inters: dict = {}
        self.targets = targets
        self.cols = cols
        self.inline = inline
        self.obs = obs
        self.ctx = ctx
        self.scalars = scalars
        self.co = co
        self.canonical_offsets = canonical_offsets
        self.composed: dict = {}
        self.direct: dict = {}
        self.partials: dict = {}
        self.npartials: dict = {}
        self.busy: set = set()


def steps_setup(
    sv,
    ctx: Ctx,
    obs: dict,
    targets,
    scalars,
    co: bool,
    letter: str = "u",
    *,
    canonical_offsets: bool = False,
    narrow=(),
) -> Steps:
    """The layout of a pass over ``targets``. ``obs`` is every observed
    definition with the recurrences left out; ``scalars`` the declared
    scalars that are not observed."""
    tset = set(targets)
    moving = _moving_observed(obs, tset)
    sub = _subscript_observed(set(), obs, sv.equations, sorted(moving))
    cols = moving - sub
    shapes = dict(ctx.shapes)
    memo: dict = {}
    for o in sorted(cols):
        ext = _obs_extents(o, sv, obs, ctx, memo, set())
        if ext:
            shapes[o] = ext
    taken = {str(n) for n in sv.variables} | {str(n) for n in sv.index_sets}
    return Steps(
        tset,
        cols,
        {n: obs[n] for n in sub},
        obs,
        replace(ctx, shapes=shapes),
        set(scalars),
        co,
        letter,
        taken,
        canonical_offsets=canonical_offsets,
        narrow=narrow,
    )


def _ending_on(base: Steps, w: str, s: str, with_s: set, behind: set) -> Steps:
    """The layout ``base`` of the target ``s`` alone, whose bands end on
    ``w``: the observed that do not move with ``s`` are no columns, and the
    bands ``base`` holds of an observed that does not read ``w`` are kept
    (steps.jl ``_ending_on``)."""
    st = Steps(
        {s},
        base.cols & with_s,
        base.inline,
        base.obs,
        base.ctx,
        base.scalars,
        base.co,
        base.letter,
        set(base.taken),
        canonical_offsets=base.canonical_offsets,
        narrow={w: {s}},
    )
    for (o, exact), es in base.composed.items():
        if o in with_s and o not in behind:
            st.composed[o, exact] = [e for e in es if e.v == s]
    return st


def narrow_steps(sv, ctx: Ctx, obs: dict, targets, scalars) -> dict:
    """The narrow steps of a single axis's pass over ``targets`` (§4.6), each
    with the targets whose bands end on it, at most one per target: the
    smallest array observed that moves with the target, holds fewer values
    than it, and through which the target reaches every other observed, but
    for the observed the array is formed from and for bands that read one
    entry of the target per row. Another target's bands pass through it.
    Chosen from the source's observed graph, their shapes and the structure
    of their bands, never from a value. ``obs`` is every observed definition
    of the source with the recurrences left out (steps.jl
    ``_narrow_steps``)."""

    def size(c: Ctx, n: str) -> int:
        return math.prod(c.shapes.get(n, []))

    def sums(b: Band) -> bool:
        # a sum over the target: not one entry per row, nor only the pairs a
        # join or a condition keeps
        return bool(b.contracted) and b.join is None and b.guard is None

    def wide(e, s: str) -> bool:
        return e.v == s and bool(e.band.contracted)

    out: dict = {}
    tset = set(targets)
    base = None
    arrays = sorted(t for t in tset if size(ctx, t) > 1)
    if not arrays:
        return out
    deps = {o: free_variables(e) for o, e in obs.items()}
    opaque = {o for o, e in obs.items() if _opaque_deps(e)}
    readers: dict = {}
    for o, names in deps.items():
        for m in names:
            readers.setdefault(m, []).append(o)

    def reachable(edges, starts):
        seen = set()
        work = list(starts)
        while work:
            for n in edges.get(work.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    work.append(n)
        return seen

    always = opaque | reachable(readers, opaque)
    for s in arrays:
        with_s = reachable(readers, [s]) | always
        if not with_s:
            continue
        if base is None:
            base = steps_setup(sv, ctx, obs, tset, scalars, False)
        found = [
            w
            for w in with_s
            if w in base.cols and w in base.ctx.shapes and size(base.ctx, w) < size(ctx, s)
        ]
        if not found:
            continue
        reads = {o: deps[o] & with_s for o in with_s}
        # Count distinct ancestors at joins, then propagate counts down chains.
        counts = {}
        work = [o for o in with_s if len(reads[o]) != 1]
        while work:
            o = work.pop()
            parents = reads[o]
            counts[o] = (
                len(reachable(reads, [o])) if len(parents) != 1 else counts[next(iter(parents))] + 1
            )
            work.extend(n for n in readers.get(o, ()) if len(reads[n]) == 1)
        # Leave cycles to the usual composition error.
        for o in with_s - counts.keys():
            counts[o] = len(reachable(reads, [o]))
        for w in sorted(found, key=lambda w: (size(base.ctx, w), counts[w], w)):
            own = [e for e in steps_composed(base, w) if e.v == s]
            if not own or not all(sums(e.band) for e in own):
                continue
            behind = reachable(readers, [w])
            rest = sorted(
                (o for o in with_s - reachable(reads, [w]) - {w} if o in base.cols),
                key=lambda o: (counts[o], o),
            )
            # a path beside the array: the observed that do not read it have
            # the bands of the pass without a narrow step
            if any(wide(e, s) for o in rest if o not in behind for e in steps_composed(base, o)):
                continue
            # those that read it, onto this target alone
            st = _ending_on(base, w, s, with_s, behind)
            through = beside = False
            for o in rest:
                if o not in behind:
                    continue
                bands = steps_composed(st, o)
                through |= any(e.v == w for e in bands)
                beside = any(wide(e, s) for e in bands)
                if beside:
                    break
            if through and not beside:
                out.setdefault(w, set()).add(s)
                break
    return out


def steps_row(
    st: Steps,
    u: str,
    rhs,
    inl: dict,
    shape_u: list,
    *,
    canonical_offsets: bool | None = None,
    name_partials: bool = False,
) -> list:
    """The bands of one row (``rhs``, rows ``u`` of shape ``shape_u``) onto
    the targets: its direct bands onto each target, and each direct band onto
    an observed column composed with that observed's composed bands. Columns
    in code-point order; within a column the direct bands, then the
    composites in the order of the observed they pass through; merged and
    normalized. With ``name_partials`` (an observed's own row, full mode)
    each direct band's coefficient onto a column observed is written over
    named direct partials (:func:`_steps_partials`) before it is composed."""
    from .jacobian import inline_row

    ctx = st.ctx
    if canonical_offsets is None:
        canonical_offsets = st.canonical_offsets
    # inlined, and the operands of a whole-array term aligned with `u` by
    # index-set name (``inline_row``), as on every axis
    rhs = inline_row(rhs, u, inl, ctx, rank_obs=st.obs, scalars=st.scalars)
    bycol: dict = {}
    for v in sorted(x for x in free_variables(rhs) if x in st.targets or x in st.cols):
        raw = bands_in(rhs, v, ctx, shape_u, st.co)
        if not st.co:
            raw = [replace(b, coef=None) for b in raw]
        bs = [normalize_band(b) for b in merge_bands(raw)]
        if v in st.targets:
            bycol.setdefault(v, []).extend(bs)
            continue
        _check_cell_read(bs, v, ctx)
        # A canonical inner band is equivalent at integer index bindings.
        # Keep the original spelling if this read can substitute other values.
        exact = canonical_offsets and all(_exact_column_indices(b) for b in bs)
        ends = st.narrow.get(v, ())
        inner = [e for e in steps_composed(st, v, canonical_offsets=exact) if e.v not in ends]
        if name_partials and inner:
            bs = _steps_partials(st, u, v, bs, shape_u)
        _compose_onto(bycol, bs, inner, st.co)
        if v in st.narrow:
            bycol.setdefault(v, []).extend(bs)
    out = _steps_collect(u, bycol, canonical_offsets, st.co)
    if u in st.obs or not any(e.v in st.narrow for e in out):
        return out
    # a row's bands onto a narrow step pass through it to its targets
    bycol, through = {}, {}
    for e in out:
        (through if e.v in st.narrow else bycol).setdefault(e.v, []).append(e.band)
    for v, bs in sorted(through.items()):
        exact = canonical_offsets and all(_exact_column_indices(b) for b in bs)
        inner = steps_composed(st, v, canonical_offsets=exact)
        _compose_onto(bycol, bs, [e for e in inner if e.v in st.narrow[v]], st.co)
    return _steps_collect(u, bycol, canonical_offsets, st.co)


def _compose_onto(bycol: dict, bs: list, inner: list, co: bool) -> None:
    """``bs`` composed with the inner entries, added to ``bycol`` by column,
    in column order."""
    for w in sorted({e.v for e in inner}):
        ib = [e.band for e in inner if e.v == w]
        bycol.setdefault(w, []).extend(_steps_sum_free(x, co) for x in compose(bs, ib, co))


def _steps_collect(u: str, bycol: dict, canonical_offsets: bool, co: bool) -> list:
    """The bands of row ``u`` collected by column: those of one structure
    combined, merged and normalized."""
    from .jacobian import JacEntry

    out = []
    for w, bs in sorted(bycol.items()):
        # Direct and composed bands must use the same column spelling.
        if canonical_offsets:
            for k, b in enumerate(bs):
                box = _index_box(b)
                bs[k] = replace(b, cidx=[canon_index(c, box) for c in b.cidx])
        for b in merge_bands(_steps_combine(bs, co)):
            out.append(JacEntry(u, w, normalize_band(b)))
    return out


def _exact_column_indices(b: Band) -> bool:
    box = _index_box(b)
    return all(_exact_index_magnitude(c, box) is not None for c in b.cidx)


def _steps_sum_free(b: Band, co: bool) -> Band:
    """A composite's contracted names that its column indices do not read are
    summed into its coefficient: a scalar ``faq`` (reduce ``+``) over their
    ranges whose filter is the ``where`` conjuncts that read them (in order);
    the other conjuncts stay the band's ``where`` (steps.jl
    ``_steps_sum_free``)."""
    if not b.contracted:
        return b
    read: set = set(join_names(b))  # a joined name is never summed away
    for c in b.cidx:
        read |= set(free_variables(c))
    free = {n for n, _, _ in b.contracted if n not in read}
    if not free:
        return b
    keep, filt = [], []
    if b.guard is not None:
        for c in conjuncts(b.guard):
            (filt if set(free_variables(c)) & free else keep).append(c)
    con = [x for x in b.contracted if x[0] not in free]
    coef = None
    if co:
        coef = ExprNode(
            op="faq",
            args=[],
            output_idx=[],
            reduce="+",
            expr=b.coef,
            ranges={n: [lo, hi] for n, lo, hi in b.contracted if n in free},
            filter=conj_list(filt),
        )
    return normalize_band(
        Band(list(b.rows), list(b.ridx), list(b.cidx), coef, con, conj_list(keep), b.join)
    )


def _steps_combine(bs: list, co: bool) -> list:
    """Bands of one column with the same structure (rows, row names, column
    indices, contracted dimensions and ``where``), reached by different paths
    through the observed graph, combined into the first of them: their
    coefficients summed (an n-ary ``+``, in order) and the terms on one
    condition merged (:func:`_merge_conditions`), or, structure-only, kept
    once (steps.jl ``_steps_combine``)."""
    order: list = []
    groups: dict = {}
    for i, b in enumerate(bs):
        k = (
            tuple(tuple(r) for r in b.rows),
            tuple(b.ridx),
            tuple(skey(c) for c in b.cidx),
            tuple(tuple(c) for c in b.contracted),
            None if b.guard is None else skey(b.guard),
            join_key(b.join),
        )
        if k not in groups:
            order.append(k)
            groups[k] = []
        groups[k].append(i)
    out = []
    for k in order:
        idx = groups[k]
        b = bs[idx[0]]
        if co:
            coef = b.coef if len(idx) == 1 else op("+", *(bs[i].coef for i in idx))
            b = replace(b, coef=_merge_conditions(coef))
        out.append(b)
    return out


def _merge_conditions(e):
    """``e`` with the terms of each sum that are an ``ifelse`` on one
    condition written as one ``ifelse`` (§4.6): at the place of the first,
    each branch the sum of the terms' branches in order, itself merged. A sum
    no two terms of which share a condition is kept as it is written
    (steps.jl ``_merge_conditions``)."""
    if not isinstance(e, ExprNode):
        return e
    r = map_children(e, _merge_conditions)
    return _merge_sum(r) if r.op == "+" and len(r.args) > 1 else r


def _merge_sum(e):
    terms: list = []
    for a in e.args:
        if isinstance(a, ExprNode) and a.op == "+":
            terms.extend(a.args)
        else:
            terms.append(a)
    groups: dict = {}  # by condition, any other term by its place
    for i, x in enumerate(terms):
        cond = isinstance(x, ExprNode) and x.op == "ifelse"
        groups.setdefault(skey(x.args[0]) if cond else i, []).append(x)
    if len(groups) == len(terms):
        return e

    def branch(g, i):
        s = add(*(x.args[i] for x in g))
        return _merge_sum(s) if isinstance(s, ExprNode) and s.op == "+" else s

    return add(
        *(
            g[0] if len(g) == 1 else op("ifelse", g[0].args[0], branch(g, 1), branch(g, 2))
            for g in groups.values()
        )
    )


def _check_cell_read(bs: list, v: str, ctx: Ctx) -> None:
    """A kept observed ``v`` is read with one index per dimension of its
    shape: a read of another arity selects no cell of it, refused as
    inlining refuses it (steps.jl ``_check_cell_read``)."""
    sh = ctx.shapes.get(v)
    if sh is None:
        return
    for b in bs:
        if len(b.cidx) != len(sh):
            raise InlineError(
                f"observed `{v}` of rank {len(sh)} is read at a cell with {len(b.cidx)} indices"
            )


def steps_direct_row(st: Steps, u: str, rhs, inl: dict, shape_u: list) -> list:
    """The DIRECT bands of one row (``rhs``, rows ``u`` of shape ``shape_u``)
    onto the pass's columns, targets and column observed alike, nothing
    composed (§4.6's direct bands): what a product document reads (§9.1),
    each observed a node of it. Columns in code-point order, each column's
    bands merged and normalized (steps.jl ``_steps_direct_row``)."""
    from .jacobian import JacEntry, inline_row

    ctx = st.ctx
    rhs = inline_row(rhs, u, inl, ctx, rank_obs=st.obs, scalars=st.scalars)
    out = []
    for v in sorted(x for x in free_variables(rhs) if x in st.targets or x in st.cols):
        raw = bands_in(rhs, v, ctx, shape_u, st.co)
        if not st.co:
            raw = [replace(b, coef=None) for b in raw]
        bs = [normalize_band(b) for b in merge_bands(raw)]
        if v not in st.targets:
            _check_cell_read(bs, v, ctx)
        out.extend(JacEntry(u, v, b) for b in bs)
    return out


def steps_direct(st: Steps, o: str) -> list:
    """The direct bands of column observed ``o``'s own row, computed once
    (steps.jl ``_steps_direct!``)."""
    hit = st.direct.get(o)
    if hit is None:
        rhs, inl, shape = _steps_obs_row(st, o)
        hit = st.direct[o] = steps_direct_row(st, o, rhs, inl, shape)
    return hit


def steps_composed(st: Steps, o: str, *, canonical_offsets: bool = False) -> list:
    """The composed bands of observed ``o`` onto the targets, computed once:
    the bands of ``o``'s own row (its definition over its shape, as a
    companion row is written, §4.2) by :func:`steps_row`."""
    key = (o, canonical_offsets)
    hit = st.composed.get(key)
    if hit is not None:
        return hit
    if o in st.busy:
        raise BandError(f"cyclic observed definition through `{o}`")
    st.busy.add(o)
    rhs, inl, shape = _steps_obs_row(st, o)
    try:
        out = steps_row(
            st, o, rhs, inl, shape, canonical_offsets=canonical_offsets, name_partials=st.co
        )
    finally:
        st.busy.discard(o)
    if st.co:
        out = _steps_name(st, o, shape, out)
    st.composed[key] = out
    return out


def _steps_obs_row(st: Steps, o: str):
    """The row of observed ``o`` (its definition over its shape, as a
    companion row is written, §4.2): ``(rhs, inlining map, shape)``."""
    shape = st.ctx.shapes.get(o, [])
    d = st.obs[o]
    inl = dict(st.inline)
    if (
        isinstance(d, ExprNode)
        and d.op == "faq"
        and d.join is not None
        and shape
        and len(d.output_idx or []) == len(shape)
    ):
        # Keep the joined definition's binders and literal singleton axes.
        rhs = d
    else:
        inl[o] = d
        if not shape:
            rhs = o
        else:
            names = _row_names_of(d, len(shape))
            rhs = _faq_over(names, shape, op("index", o, *names))
    return rhs, inl, shape


# ── named intermediates (full mode) ──────────────────────────────────────────


def _steps_name(st: Steps, o: str, shape: list, bands: list) -> list:
    """The composed bands of observed ``o`` in their canonical order (the
    code-point order of each band's structure-only entry written as stable
    JSON), each coefficient that is not a literal written once as a named
    intermediate ``_d<letter>_<o>_<k>`` (k its 1-based position) and replaced
    by a read of it at the band's row and contracted names. One intermediate
    per BAND, never one per (column, column index): two bands of one column
    index may overlap with different ``where``, and a summed definition read
    by each would count the overlap twice (steps.jl ``_steps_name!``)."""
    from .emit import serialize_band
    from .jacobian import JacEntry

    def key(en):
        d = serialize_band(en)
        d.pop("coef", None)
        return stable_json(d)

    out = []
    for k, en in enumerate(sorted(bands, key=key), start=1):
        b = en.band
        if isinstance(b.coef, (int, float)) and not isinstance(b.coef, bool):
            out.append(en)
            continue
        name = _inter_name(st, o, k)
        dims = _inter_dims(b, shape)
        st.inters[name] = (o, _inter_definition(b, dims), 1)
        out.append(JacEntry(en.u, en.v, replace(b, coef=_inter_read(name, dims))))
    return out


def _inter_name(st: Steps, o: str, k: int) -> str:
    i = o.rfind(".")
    base = f"_d{st.letter}_{o}_{k}" if i < 0 else f"{o[:i]}._d{st.letter}_{o[i + 1 :]}_{k}"
    return fresh(st.taken, base, "_")


def _inter_dims(b: Band, shape: list) -> list:
    """The dimensions of a band's intermediate: the band's row names (in row
    order) and then contracted names that its coefficient or ``where`` reads,
    each with its box and its whole extent. Only those: an intermediate
    depends on what its coefficient depends on (steps.jl ``_inter_dims``)."""
    fv = set(free_variables(b.coef))
    if b.guard is not None:
        fv |= set(free_variables(b.guard))
    dims = []
    for d, r in enumerate(b.ridx):
        if isinstance(r, str) and r in fv:
            dims.append((r, tuple(b.rows[d]), shape[d]))
    for n, lo, hi in b.contracted:
        if n in fv:
            dims.append((n, (lo, hi), hi))
    return dims


def _inter_read(name: str, dims: list):
    return op("index", name, *[n for n, _, _ in dims]) if dims else name


def _inter_definition(b: Band, dims: list, sets=None):
    """The definition of a band's intermediate over its dimensions: one
    ``faq`` when the box is the whole extent, else the ``makearray`` of zero
    over the whole extent and the box over it, read at each cell (steps.jl
    ``_inter_definition``)."""
    body = b.coef if b.guard is None else op("ifelse", b.guard, b.coef, 0)
    if not dims:
        return body
    names = [n for n, _, _ in dims]
    box = [bx for _, bx, _ in dims]
    full = [n for _, _, n in dims]

    def faq(bx):
        return ExprNode(
            op="faq",
            args=[],
            output_idx=list(names),
            expr=body,
            ranges={
                n: [lo, hi] if sets is None or sets[i] is None else {"from": sets[i]}
                for i, (n, (lo, hi)) in enumerate(zip(names, bx, strict=True))
            },
        )

    if all(lo == 1 and hi == n for (lo, hi), n in zip(box, full, strict=True)):
        return faq(box)
    return region_array([[[1, n] for n in full], [[lo, hi] for lo, hi in box]], [0, faq(box)], full)


# ── direct partials named once (full mode) ───────────────────────────────────


def _steps_partials(st: Steps, o: str, v: str, bs: list, shape: list) -> list:
    """The direct bands ``bs`` of observed ``o``'s row (shape ``shape``) onto
    column observed ``v``, each coefficient written over named direct
    partials: its maximal sub-terms that hold no guard are replaced by reads
    of an intermediate ``_dd<letter>_<o>_<k>`` over the band's names that the
    partial reads (§4.6), a sub-term under guards named together with them.
    The coefficient keeps its guards, so each composite keeps the guarded
    form of §4.6's composition, and the partial is computed once, over its
    own names, however many composites read it and whatever dimensions the
    inner bands add. A band carrying a join or a ``where`` keeps its
    coefficient (steps.jl ``_steps_partials!``)."""
    out = []
    for j, b in enumerate(bs, start=1):
        if b.coef is None or b.join is not None or b.guard is not None:
            out.append(b)
            continue
        pos = [0]
        names = {r: b.rows[d] for d, r in enumerate(b.ridx) if isinstance(r, str)}
        names.update({n: (lo, hi) for n, lo, hi in b.contracted})

        def namer(x, held, j=j, b=b, pos=pos, names=names):
            if _plain_term(x):
                return x
            pos[0] += 1
            return _partial_read(st, o, (o, v, j, pos[0]), x, _under(held, x, names), b, shape)

        out.append(replace(b, coef=_name_partials(b.coef, namer, ())))
    return out


def _name_partials(e, namer, held):
    """``e`` with its maximal sub-terms that hold no guard replaced by
    ``namer(x, held)``, ``held`` the conditions ``x`` stands under, innermost
    first, each with the branch it is in. A product with a guard factor is
    written with its other factors in the guard's branches first, as
    ``guarded_mul`` composes it (steps.jl ``_name_partials``)."""
    if not _holds_guard(e):
        return namer(e, held)
    if e.op == "ifelse":
        c, a, b = e.args
        return op(
            "ifelse",
            c,
            _name_partials(a, namer, ((c, True), *held)),
            _name_partials(b, namer, ((c, False), *held)),
        )
    if e.op == "*":
        k = next((i for i, a in enumerate(e.args) if _is_guard(a)), None)
        if k is not None:
            c, a, b = e.args[k].args
            moved = [mul(*e.args[:k], x, *e.args[k + 1 :]) for x in (a, b)]
            return _name_partials(op("ifelse", c, *moved), namer, held)
    if e.op == "/":
        return op("/", _name_partials(e.args[0], namer, held), namer(e.args[1], held))
    return op(e.op, *[_name_partials(a, namer, held) for a in e.args])


def _under(held, x, names: dict):
    """Leave independent row equalities to the reader only if their
    selected branches have a common witness in the band's interval."""
    if not held:
        return x
    reads = set(free_variables(x))
    groups = {}
    kept = [True] * len(held)
    for i, (c, taken) in enumerate(held):
        if isinstance(c, ExprNode) and c.op in ("==", "!="):
            n, k = c.args
            if isinstance(n, str) and n in names and type(k) is int:
                groups.setdefault(n, []).append((i, k, taken == (c.op == "==")))
                continue
        reads.update(free_variables(c))
    for n, group in groups.items():
        if n in reads:
            continue
        lo, hi = names[n]
        excluded = set()
        for _, k, equal in group:
            if equal:
                lo, hi = max(lo, k), min(hi, k)
            else:
                excluded.add(k)
        if sum(lo <= k <= hi for k in excluded) < hi - lo + 1:
            for i, _, _ in group:
                kept[i] = False
    for (c, taken), keep in zip(held, kept, strict=True):
        if not keep:
            continue
        x = op("ifelse", c, x, 0) if taken else op("ifelse", c, 0, x)
    return x


def _plain_term(x) -> bool:
    """Whether ``x`` is a literal, a name or a read of a variable at names
    and literals: a sub-term that is read as it is, never named."""
    if isinstance(x, (int, float, str)):
        return True
    return (
        isinstance(x, ExprNode)
        and x.op == "index"
        and bool(x.args)
        and isinstance(x.args[0], str)
        and all(
            isinstance(a, str) or (isinstance(a, int) and not isinstance(a, bool))
            for a in x.args[1:]
        )
    )


def _partial_read(st: Steps, o: str, key, x, gated, b: Band, shape: list):
    """The read of the direct partial of sub-term ``x`` of band ``b`` of
    observed ``o``, defined as ``gated`` (``x`` under its conditions) and
    named once at ``key`` (observed, column, band, position) (steps.jl
    ``_partial_read!``)."""
    hit = st.partials.get(key)
    if hit is not None:
        return hit
    pb = replace(b, coef=gated, guard=None, join=None)
    dims = _inter_dims(pb, shape)
    if any(box != (1, extent) for _, box, extent in dims) and any(
        any(d[0] == n for d in dims) for n, _, _ in b.contracted
    ):
        return x
    k = st.npartials.get(o, 0) + 1
    st.npartials[o] = k
    i = o.rfind(".")
    base = f"_dd{st.letter}_{o}_{k}" if i < 0 else f"{o[:i]}._dd{st.letter}_{o[i + 1 :]}_{k}"
    name = fresh(st.taken, base, "_")
    sets = _partial_sets(st.ctx, o, key[1], pb, dims)
    st.inters[name] = (o, _inter_definition(pb, dims, sets), 1)
    read = _inter_read(name, dims)
    st.partials[key] = read
    return read


def _partial_sets(ctx: Ctx, o: str, v: str, b: Band, dims: list):
    """The index set each dimension of a direct partial of observed ``o``
    onto column ``v`` runs over, when the partial runs over the whole of
    every dimension: a row dimension runs over the set ``o``'s axis names
    there (``ctx.axes``), a contracted one over the set ``v``'s axis names
    where the band's column index is that name, each when the set's size is
    the dimension's extent; any other over its interval (``None``). A
    partial's definition may read its names only through operator
    references, so its ranges name the sets a reader would otherwise find
    from a subscripted read (esm-spec §4.3.4). ``None`` when a box is
    narrower than its dimension (steps.jl ``_partial_sets``)."""
    if not all(tuple(bx) == (1, n) for _, bx, n in dims):
        return None
    ao = ctx.axes.get(o, [])
    av = ctx.axes.get(v, [])
    out = []
    for n, _, ext in dims:
        d = next((k for k, r in enumerate(b.ridx) if r == n), None)
        if d is not None:
            s = ao[d] if d < len(ao) else None
        else:
            c = next((k for k, x in enumerate(b.cidx) if isinstance(x, str) and x == n), None)
            s = av[c] if c is not None and c < len(av) else None
        out.append(s if s is not None and ctx.index_sets.get(s, -1) == ext else None)
    return None if all(x is None for x in out) else out


# ── the intermediates a band list reads ──────────────────────────────────────

# a named step ``_d<letter>_…`` or a named direct partial ``_dd<letter>_…``
_INTER_RE = re.compile(r"^_dd?([upf])_(.*)_([0-9]+)_*$")
_AXIS = {"u": "states", "p": "parameters", "f": "forcing"}


def dt_observed(n: str):
    """The observed a companion name ``_dt_<o>`` (``P._dt_<v>`` for ``P.v``)
    is of, or ``None`` for another name (steps.jl ``_dt_observed``)."""
    i = n.rfind(".")
    scope, base = ("", n) if i < 0 else (n[: i + 1], n[i + 1 :])
    return scope + base[4:] if base.startswith("_dt_") else None


def inter_parse(n: str):
    """The axis and observed of intermediate name ``n``, or ``None``."""
    i = n.rfind(".")
    scope, base = ("", n) if i < 0 else (n[: i + 1], n[i + 1 :])
    m = _INTER_RE.match(base)
    if m is None:
        return None
    return _AXIS[m.group(1)], scope + m.group(2)


def intermediates(sv, bands: list, forcing=None) -> list:
    """Every named intermediate the coefficients and ``where`` of ``bands``
    read, directly or through another intermediate's definition, as
    ``(name, observed, definition, added contracted dimensions)``, in the
    code-point order of the observed, then of the name: the time companions
    (§4.2) and the named steps of the other axes (§4.6) (steps.jl
    ``_intermediates``)."""
    from .companions import time_companions
    from .jacobian import _targets, declared_scalars
    from .recurrence import recurrences
    from .system import ctx_of, observed_defs

    # A name of the intermediates' form that is a variable of the view (a
    # derived document's intermediate, now an ordinary observed of a document
    # differentiated again) is that variable: this pass named its own
    # intermediates clear of it (``_inter_name``).
    def isinter(n):
        return n not in sv.variables and inter_parse(n) is not None

    work = []
    for b in bands:
        for x in (b.coef, b.guard):
            if x is None:
                continue
            for n in free_variables(x):
                if isinter(n):
                    work.append(n)
                # a time pair's companion of a named intermediate (§4.4)
                o = dt_observed(n)
                if o is not None and isinter(o):
                    work.append(o)
    if not work:
        return [(n, o, d, 0) for n, o, d in time_companions(sv, bands)]
    ctx = ctx_of(sv)
    obs = observed_defs(sv)
    recs = recurrences(sv, obs, ctx)
    rn = {r.name for r in recs}
    scalars = declared_scalars(sv, obs)

    # A pair's second-axis step of a first-axis intermediate (§4.4) is named
    # after that intermediate (`_dp__du_o_1_1`): the intermediates whose
    # observed is a source observed are resolved first, then those over them,
    # each level's passes taking the levels below as observed (steps.jl).
    def level(n):
        o = inter_parse(n)[1]
        return 1 + level(o) if isinter(o) else 0

    def chain(acc, n):
        acc.append(n)
        o = inter_parse(n)[1]
        if isinter(o):
            chain(acc, o)

    passes: dict = {}
    narrow: dict = {}
    defs: dict = {}
    pending: list = []
    for n in work:
        chain(pending, n)
    base = {k: v for k, v in obs.items() if k not in rn}
    while pending:
        lv = min(level(n) for n in pending)
        passes = {k: v for k, v in passes.items() if k[1] <= lv}
        here = [n for n in pending if level(n) == lv]
        pending = [n for n in pending if level(n) != lv]
        while here:
            n = here.pop()
            if n in defs:
                continue
            wrt, o = inter_parse(n)
            if (wrt, lv) not in passes:
                letter = {"states": "u", "parameters": "p", "forcing": "f"}[wrt]
                o2 = dict(base)
                if lv > 0:
                    o2.update({m: d for m, (_, d, _) in defs.items()})
                tg = list(_targets(sv, wrt, forcing, obs))
                act: list = []
                if recs:
                    from .recurrence import active

                    act = [r.name for r in active(recs, obs, set(tg))]
                # the same narrow steps as the pass that named `n`
                if wrt not in narrow:
                    narrow[wrt] = {} if act else narrow_steps(sv, ctx, base, tg, scalars)
                if lv == 0:
                    # a single axis's pass has its active recurrences as
                    # columns (jacobian.py `_extended_pass`): the same pass,
                    # so the same names
                    tg += act
                passes[(wrt, lv)] = steps_setup(
                    sv, ctx, o2, tg, scalars, True, letter, narrow=narrow[wrt]
                )
            st = passes[(wrt, lv)]
            if n not in st.inters:
                steps_composed(st, o)
            hit = st.inters.get(n)
            if hit is None:
                raise BandError(f"no named intermediate `{n}` (observed `{o}`)")
            for m in free_variables(hit[1]):
                if not isinter(m) or m in defs:
                    continue
                if level(m) == lv:
                    here.append(m)
                else:
                    chain(pending, m)
            defs[n] = hit
    extra = {n: d for n, (_, d, _) in defs.items()}
    out = [(n, o, d, 0) for n, o, d in time_companions(sv, bands, extra)]
    out += [(n, o, d, c) for n, (o, d, c) in defs.items()]
    return sorted(out, key=lambda x: (x[1], x[0]))


def _int_lit(e):
    if isinstance(e, bool):
        return None
    if isinstance(e, int):
        return e
    if isinstance(e, float) and e.is_integer():
        return int(e)
    return None


def _is_guard(e) -> bool:
    """Whether ``e`` is an ``ifelse`` with a literal-zero branch: a guard."""
    return (
        isinstance(e, ExprNode)
        and e.op == "ifelse"
        and len(e.args) == 3
        and (is_zero(e.args[1]) or is_zero(e.args[2]))
    )


def _holds_guard(e) -> bool:
    """Whether ``e`` holds a guard that ``guarded_mul`` keeps outside a
    product with it: ``e`` is a guard, a sum, difference, negation or
    product with such a term or factor, a quotient with such a numerator,
    or an ``ifelse`` with such a branch."""
    if _is_guard(e):
        return True
    if not isinstance(e, ExprNode):
        return False
    if e.op in ("+", "-", "*"):
        return any(_holds_guard(a) for a in e.args)
    if e.op == "neg":
        return _holds_guard(e.args[0])
    if e.op == "/" and len(e.args) == 2:
        return _holds_guard(e.args[0])
    if e.op == "ifelse" and len(e.args) == 3:
        return _holds_guard(e.args[1]) or _holds_guard(e.args[2])
    return False


def guarded_mul(outer, inner):
    """``outer · inner``, with every guard of ``outer`` (an ``ifelse`` with a
    literal-zero branch) kept outside the product: ``ifelse(c, a, 0) · y`` is
    ``ifelse(c, a · y, 0)``. A guard that is ``outer`` itself, an
    ``ifelse`` a branch of which holds a guard, or the first guard factor of
    a product takes the whole product into its branches; otherwise the
    product is taken into each term of a sum or difference, into a negation,
    into a quotient's numerator and into the first factor of a product that
    holds a guard, each guarded the same way in turn. The guard of a
    definition (``ifelse(s > 0, …/s, …)``, ``ifelse(h > h₀, a/h, 0) +
    ifelse(h > h₀, b/h, 0)``) then also guards its composed derivative where
    the inner derivative ``y`` is not finite (spec §4.5, the composition,
    step 3).

    ``inner`` is not copied: every guarded term holds the one ``inner``
    object, so the coefficient grows by one product per guard of ``outer``
    (never with the nesting depth: a sum of sums puts one product at each
    leaf). In the named steps ``inner`` is a read of the inner band's named
    intermediate (``index(_du_div_1, i)``), a few nodes; an emitted
    coefficient that repeats a larger ``inner`` is shared again by the
    emitted block's CSE templates and the evaluation model's hoisted
    observed."""
    if _is_guard(outer) or (
        isinstance(outer, ExprNode) and outer.op == "ifelse" and _holds_guard(outer)
    ):
        return op(
            "ifelse",
            outer.args[0],
            guarded_mul(outer.args[1], inner),
            guarded_mul(outer.args[2], inner),
        )
    if not _holds_guard(outer):
        return mul(outer, inner)
    if outer.op == "*":
        k = next((i for i, a in enumerate(outer.args) if _is_guard(a)), None)
        if k is not None:
            g = outer.args[k]

            def branch(x):
                return guarded_mul(mul(*outer.args[:k], x, *outer.args[k + 1 :]), inner)

            return op("ifelse", g.args[0], branch(g.args[1]), branch(g.args[2]))
        k = next(i for i, a in enumerate(outer.args) if _holds_guard(a))
        return mul(*outer.args[:k], guarded_mul(outer.args[k], inner), *outer.args[k + 1 :])
    if outer.op == "/":
        return op("/", guarded_mul(outer.args[0], inner), outer.args[1])
    # ``+``, ``-`` (either arity), ``neg``
    return op(outer.op, *(guarded_mul(a, inner) for a in outer.args))


def compose(outer: list, inner: list, co: bool) -> list:
    """The chain rule through an intermediate array ``W`` (operator_refs.jl
    ``_compose``): ``outer`` are bands of an expression with respect to ``W``
    (their column indices are cells of ``W``), ``inner`` the bands of ``W``
    (rows: cells of ``W``). Each pair gives the bands of the expression
    where the outer column lands in the inner row box: inner row names read
    the outer column indices, the coefficients multiply, contractions
    concatenate (the inner's renamed apart), and the row-box membership joins
    the guard, decided over the outer box as far as it can be."""
    out = []
    for o in outer:
        for b in inner:
            if len(o.cidx) != len(b.ridx):
                raise BandError(
                    "composing through an intermediate array: a read of rank "
                    f"{len(o.cidx)} of an array of rank {len(b.ridx)}"
                )
            taken = {r for r in o.ridx if isinstance(r, str)}
            taken |= {n for n, _, _ in o.contracted}
            for c in o.cidx:
                taken |= set(free_variables(c))
            if o.coef is not None:
                all_names(o.coef, taken)
            sigma: dict = {}
            bcon = []
            for n, lo, hi in b.contracted:
                if n in taken:
                    f = fresh(taken, n + "_c", "_c")
                else:
                    taken.add(n)
                    f = n
                if f != n:
                    sigma[n] = f
                bcon.append((f, lo, hi))
            conds = []
            dead = False
            jnames = join_names(b)
            tie = []
            # the bare names joined row names have landed on: a second joined
            # row name read at the same bare name (`w[i, i]`) is tied to it,
            # so every name the join binds stays distinct
            landed = set()
            for d, r in enumerate(b.ridx):
                lo, hi = b.rows[d]
                if (
                    isinstance(r, str)
                    and r in jnames
                    and (not isinstance(o.cidx[d], str) or o.cidx[d] in landed)
                ):
                    # a joined row name read at a non-bare index (or at a bare
                    # name another joined row name already reads) stays a name
                    # of the composite (the join reads it): contracted over
                    # its row range, tied to the index by an equality (§3.5)
                    if r in taken:
                        f = fresh(taken, r + "_c", "_c")
                    else:
                        taken.add(r)
                        f = r
                    sigma[r] = f
                    bcon.append((f, lo, hi))
                    tie.append(op("==", f, o.cidx[d]))
                elif isinstance(r, str):
                    sigma[r] = o.cidx[d]
                    if r in jnames:
                        landed.add(o.cidx[d])
                x = _int_lit(o.cidx[d])
                for cmp, bound in ((">=", lo), ("<=", hi)):
                    if x is not None:
                        if not _CMP[cmp](x, bound):
                            dead = True
                            break
                        continue
                    conds.append(op(cmp, o.cidx[d], bound))
                if dead:
                    break
            if dead:
                continue

            def sub(x, sigma=sigma):
                return x if x is None or not sigma else subst_free(x, sigma)

            # a join travels with the band it gates (§3.5): the inner's names
            # renamed as the composite reads them; a composite through two
            # joined sums carries both joins' clauses (``merge_joins``)
            jn = o.join
            if b.join is not None:
                jm = {}
                for n in join_names(b):
                    x = sigma.get(n, n)
                    if not isinstance(x, str):
                        raise BandError(
                            "a joined band composed at a non-bare index is not supported"
                        )
                    jm[n] = x
                if len(set(jm.values())) != len(jm):
                    raise BandError(
                        "a joined band composed with two of its join's names on one name"
                    )
                jn = merge_joins(o.join, rename_join(b.join, jm))
            g = conj(o.guard, sub(b.guard))
            if conds:
                g = conj(g, conj_list(conds))
            if tie:
                g = conj(g, conj_list(tie))
            cidx = [canon_lits(simplify_jl(sub(c))) for c in b.cidx]
            coef = simp(guarded_mul(o.coef, sub(b.coef))) if co else None
            if co and is_zero(coef):
                continue
            contracted = list(o.contracted) + bcon
            names = [r for r in o.ridx if isinstance(r, str)]
            nr = len(names)
            names += [n for n, _, _ in contracted]
            box = [o.rows[k] for k, r in enumerate(o.ridx) if isinstance(r, str)]
            box += [(lo, hi) for _, lo, hi in contracted]
            pieces = [(box, None)] if g is None else split_guard(g, names, box)
            for cell, g2 in pieces:
                rows = list(o.rows)
                j = 0
                for k, r in enumerate(o.ridx):
                    if isinstance(r, str):
                        rows[k] = cell[j]
                        j += 1
                con = [(n, *cell[nr + i]) for i, (n, _, _) in enumerate(contracted)]
                out.append(normalize_band(Band(rows, list(o.ridx), cidx, coef, con, g2, jn)))
    return out

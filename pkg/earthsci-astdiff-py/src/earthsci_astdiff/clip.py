"""Static region clipping (clip.jl): decidable membership guards are decided
exactly by splitting band row ranges at their affine breakpoints. Everything
here is conservative — an undecidable condition contributes no breakpoints
and the result degrades to branch-union behavior."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import accumulate, product

from earthsci_ast.esm_types import Expr, ExprNode
from earthsci_ast.expr_walk import map_children
from earthsci_ast.expression import free_variables

from .expr_helpers import op

_CMP_OPS = ("<", "<=", ">", ">=")

_EXACT_INDEX_LIMIT = 1 << 53


def _exact_index_magnitude(e: Expr, box: dict[str, tuple[int, int]]) -> int | None:
    """Conservative bound for every intermediate in evaluation order.

    Use a name magnitude of at least one to also bound the affine
    coefficients before collecting terms.
    """
    if isinstance(e, str):
        bounds = box.get(e)
        if bounds is None:
            return None
        mag = max(1, abs(bounds[0]), abs(bounds[1]))
        return mag if mag <= _EXACT_INDEX_LIMIT else None
    if isinstance(e, bool):
        return None
    if isinstance(e, int) or (isinstance(e, float) and e.is_integer()):
        return abs(int(e)) if abs(e) <= _EXACT_INDEX_LIMIT else None
    if not isinstance(e, ExprNode) or e.op not in ("+", "-", "*"):
        return None
    product = e.op == "*"
    mag = 1 if product else 0
    for x in e.args:
        part = _exact_index_magnitude(x, box)
        if part is None:
            return None
        mag = mag * part if product else mag + part
        if mag > _EXACT_INDEX_LIMIT:
            return None
    return mag


def canon_index(e: Expr, box: dict[str, tuple[int, int]]) -> Expr:
    """Rewrite a closed affine offset only when both spellings evaluate
    exactly using the point walk's float bindings over this band's box.
    """
    if not isinstance(e, ExprNode) or e.op not in ("+", "-", "*"):
        return e
    fv = free_variables(e)
    if len(fv) != 1:
        return e
    x = next(iter(fv))
    if x not in box:
        return e
    lo, hi = box[x]
    mag = max(1, abs(lo), abs(hi))
    if mag > _EXACT_INDEX_LIMIT or _exact_index_magnitude(e, box) is None:
        return e
    t = _affine(e, x)
    if t is None or t[0] != 1:
        return e
    k = t[1]
    if mag + abs(k) > _EXACT_INDEX_LIMIT:
        return e
    if k == 0:
        return x
    o = "+" if k > 0 else "-"
    a = e.args
    written = (
        e.op == o
        and len(a) == 2
        and a[0] == x
        and isinstance(a[1], int)
        and not isinstance(a[1], bool)
        and a[1] == abs(k)
    )
    return e if written else op(o, x, abs(k))


def box_intersection(a, b):
    box = [(max(lo, low), min(hi, high)) for (lo, hi), (low, high) in zip(a, b, strict=True)]
    return None if any(lo > hi for lo, hi in box) else box


def _subtract_box(out, box, cut):
    overlap = box_intersection(box, cut)
    if overlap is None:
        out.append(box)
        return
    rest = list(box)
    for k, (lo, hi) in enumerate(overlap):
        a, b = rest[k]
        if a < lo:
            rest[k] = (a, lo - 1)
            out.append(list(rest))
        if hi < b:
            rest[k] = (hi + 1, b)
            out.append(list(rest))
        rest[k] = (lo, hi)


def visible_regions(boxes, *, whole_only=False):
    """The portions of each makearray region that survive later assignments.

    With whole_only, a region is kept only if it survives in full.
    """
    live = [k for k, box in enumerate(boxes) if all(lo <= hi for lo, hi in box)]
    visible = [[] for _ in boxes]
    if not live:
        return visible
    # Bound the candidates by the projected starts and prefix maxima of the ends.
    axis = max(
        range(len(boxes[live[0]])), key=lambda d: len({boxes[k][d][0] for k in live}), default=None
    )

    def interval(k):
        return (1, 1) if axis is None else boxes[k][axis]

    live.sort(key=lambda k: (interval(k)[0], k))
    starts = [interval(k)[0] for k in live]
    ends = list(accumulate((interval(k)[1] for k in live), max))
    for k in live:
        lo, hi = interval(k)
        pieces = [boxes[k]]
        for i in range(bisect_right(starts, hi) - 1, bisect_left(ends, lo) - 1, -1):
            j = live[i]
            if j <= k:
                continue
            if whole_only:
                if any(a[1] < b[0] or b[1] < a[0] for a, b in zip(boxes[k], boxes[j], strict=True)):
                    continue
                pieces = []
                break
            remainder = []
            for box in pieces:
                _subtract_box(remainder, box, boxes[j])
            pieces = remainder
            if not pieces:
                break
        visible[k] = pieces
    return visible


def _affine(e: Expr, name: str):
    """``e`` as (α, β) over α·name + β, integer arithmetic only; else None."""
    if isinstance(e, str):
        return (1, 0) if e == name else None
    if isinstance(e, bool):
        return None
    if isinstance(e, int):
        return (0, e)
    if isinstance(e, float):
        return (0, int(e)) if e.is_integer() else None
    if isinstance(e, ExprNode):
        a = e.args
        if e.op == "+":
            al, be = 0, 0
            for x in a:
                t = _affine(x, name)
                if t is None:
                    return None
                al += t[0]
                be += t[1]
            return (al, be)
        if e.op == "-" and len(a) == 1:
            t = _affine(a[0], name)
            return None if t is None else (-t[0], -t[1])
        if e.op == "-" and len(a) == 2:
            t1 = _affine(a[0], name)
            t2 = _affine(a[1], name) if t1 is not None else None
            if t1 is None or t2 is None:
                return None
            return (t1[0] - t2[0], t1[1] - t2[1])
        if e.op == "*":
            al, be = 0, 1  # product of affines: at most one sloped factor
            for x in a:
                t = _affine(x, name)
                if t is None:
                    return None
                if t[0] == 0:
                    al *= t[1]
                    be *= t[1]
                elif al == 0 and be != 0:
                    al = be * t[0]
                    be = be * t[1]
                else:
                    return None
            return (al, be)
    return None


def _index_box(b) -> dict[str, tuple[int, int]]:
    """A band's index names (row names, then contracted names) and their
    ranges."""
    box = {r: tuple(b.rows[k]) for k, r in enumerate(b.ridx) if isinstance(r, str)}
    for n, lo, hi in b.contracted:
        box[n] = (lo, hi)
    return box


def _index_bounds(e, box):
    """Bounds ``(lo, hi, exact, names read)`` of an index expression over
    ``box``, by interval arithmetic over the integer ``+``, ``-``, ``*``
    core; ``None`` outside it (a ``const`` gather, a division, …). The bounds
    always enclose every value; ``exact`` when they are also attained at
    corners of the box: an affine expression reading each name at most
    once."""
    if isinstance(e, bool):
        return None
    if isinstance(e, int):
        return (e, e, True, [])
    if isinstance(e, float):
        return (int(e), int(e), True, []) if e.is_integer() else None
    if isinstance(e, str):
        if e not in box:
            return None
        lo, hi = box[e]
        return (lo, hi, True, [e])
    if isinstance(e, ExprNode) and e.op in ("+", "-", "*") and e.args:
        parts = [_index_bounds(a, box) for a in e.args]
        if any(p is None for p in parts):
            return None
        lo, hi, ex, ns = parts[0]
        ns = list(ns)
        if e.op == "-" and len(parts) == 1:
            return (-hi, -lo, ex, ns)
        for plo, phi, pex, pns in parts[1:]:
            if e.op == "+":
                lo, hi = lo + plo, hi + phi
            elif e.op == "-":
                lo, hi = lo - phi, hi - plo
            else:
                # affine only while one factor is a constant
                ex = ex and (not ns or not pns)
                c = (lo * plo, lo * phi, hi * plo, hi * phi)
                lo, hi = min(c), max(c)
            ex = ex and pex
            ns.extend(pns)
        return (lo, hi, ex and len(set(ns)) == len(ns), ns)
    return None


def _sole_name(e: Expr, names) -> str | None:
    found: str | None = None
    ok = True

    def walk(x: Expr) -> None:
        nonlocal found, ok
        if isinstance(x, str) and x in names:
            if found is None:
                found = x
            elif found != x:
                ok = False
        if isinstance(x, ExprNode):
            map_children(x, lambda c: (walk(c), c)[1])

    walk(e)
    return found if ok else None


def _cmp_truth(o: str, al: int, be: int, i: int) -> bool:
    v = al * i + be
    if o == "<":
        return v < 0
    if o == "<=":
        return v <= 0
    if o == ">":
        return v > 0
    return v >= 0


def _floor_div(a: int, b: int) -> int:
    return a // b  # Python // is floor division, like Julia fld


def _breakpoints(bp: dict[str, set[int]], e: Expr, names) -> None:
    if not isinstance(e, ExprNode):
        return
    if e.op in _CMP_OPS and len(e.args) == 2:
        n = _sole_name(e, names)
        if n is not None:
            diff = op("-", e.args[0], e.args[1])
            t = _affine(diff, n)
            if t is not None and t[0] != 0:
                q = _floor_div(-t[1], t[0])
                for c in (q, q + 1):
                    if _cmp_truth(e.op, t[0], t[1], c - 1) != _cmp_truth(e.op, t[0], t[1], c):
                        bp.setdefault(n, set()).add(c)
    map_children(e, lambda c: (_breakpoints(bp, c, names), c)[1])


def _uniform(cond: Expr, env: dict[str, tuple[int, int]]):
    """Truth over the box, three-valued (True / False / None)."""
    if not isinstance(cond, ExprNode):
        return None
    if cond.op in _CMP_OPS and len(cond.args) == 2:
        n = _sole_name(cond, env.keys())
        if n is None or n not in env:
            return None
        t = _affine(op("-", cond.args[0], cond.args[1]), n)
        if t is None:
            return None
        lo, hi = env[n]
        vlo, vhi = t[0] * lo + t[1], t[0] * hi + t[1]
        a, b = min(vlo, vhi), max(vlo, vhi)
        f = {
            "<": lambda x: x < 0,
            "<=": lambda x: x <= 0,
            ">": lambda x: x > 0,
            ">=": lambda x: x >= 0,
        }[cond.op]
        return f(a) if f(a) == f(b) else None
    if cond.op == "and":
        anynone = False
        for x in cond.args:
            u = _uniform(x, env)
            if u is False:
                return False
            if u is None:
                anynone = True
        return None if anynone else True
    if cond.op == "or":
        anynone = False
        for x in cond.args:
            u = _uniform(x, env)
            if u is True:
                return True
            if u is None:
                anynone = True
        return None if anynone else False
    if cond.op == "not" and len(cond.args) == 1:
        u = _uniform(cond.args[0], env)
        return None if u is None else (not u)
    return None


def _decide(e: Expr, env: dict[str, tuple[int, int]]) -> Expr:
    if not isinstance(e, ExprNode):
        return e
    if e.op == "ifelse" and len(e.args) == 3:
        u = _uniform(e.args[0], env)
        if u is True:
            return _decide(e.args[1], env)
        if u is False:
            return _decide(e.args[2], env)
    elif e.op in _CMP_OPS:
        u = _uniform(e, env)
        if u is not None:
            return 1 if u else 0
    return map_children(e, lambda x: _decide(x, env))


def clip_regions(body: Expr, ridx, rows):
    """Partition ``rows`` at the breakpoints of every statically-decidable
    comparison in ``body``; collapse decided guards per cell. Returns a list
    of ``(rows', body')`` in ascending order per dimension."""
    names = [r for r in ridx if isinstance(r, str)]
    if not names:
        return [(list(rows), body)]
    bp: dict[str, set[int]] = {}
    _breakpoints(bp, body, names)
    return _clip_cells(body, ridx, rows, bp)


def _clip_cells(body: Expr, ridx, rows, bp: dict[str, set[int]]):
    """:func:`clip_regions` on the breakpoints ``bp`` of ``body``, already
    collected (clip.jl ``_clip_cells``)."""
    if not bp:
        return [(list(rows), body)]

    dims: list[list[tuple[int, int]]] = []
    dimname: list[str | None] = []
    for k, r in enumerate(ridx):
        lo, hi = rows[k]
        if isinstance(r, str) and r in bp:
            cuts = sorted(c for c in bp[r] if lo < c <= hi)
            ivs = []
            a = lo
            for c in cuts:
                ivs.append((a, c - 1))
                a = c
            ivs.append((a, hi))
            dims.append(ivs)
            dimname.append(r)
        else:
            dims.append([(lo, hi)])
            dimname.append(r if isinstance(r, str) else None)

    out = []
    # Julia's Iterators.product cycles the FIRST dimension fastest; Python's
    # cycles the last. Golden band order pins the Julia order.
    for cell_r in product(*reversed(dims)):
        rows2 = list(reversed(cell_r))
        env = {dimname[k]: rows2[k] for k in range(len(rows2)) if dimname[k] is not None}
        out.append((rows2, _decide(body, env)))
    return out


# ── clipping each summand on its own axes (clip.jl `clip_summands`) ─────────


def _summands(e: Expr) -> list:
    """The summands of ``e``, distributing a scalar factor or divisor over a
    sum: ``(a + b) / m`` ↦ ``[a / m, b / m]``, ``q * (a + b)`` ↦ ``[q * a,
    q * b]``, ``-(a + b)`` ↦ ``[-a, -b]``, ``a - b`` ↦ ``[a, -b]``. A product
    of two sums is not expanded."""
    if not isinstance(e, ExprNode):
        return [e]
    a = e.args
    if e.op == "+":
        return [t for x in a for t in _summands(x)]
    if e.op in ("-", "neg") and len(a) == 1:
        ts = _summands(a[0])
        return [e] if len(ts) == 1 else [op(e.op, t) for t in ts]
    if e.op == "-" and len(a) == 2:
        return _summands(a[0]) + [op("-", t) for t in _summands(a[1])]
    if e.op == "*":
        k = None
        ts: list = []
        for j, x in enumerate(a):
            tx = _summands(x)
            if len(tx) < 2:
                continue
            if k is not None:
                return [e]  # a product of two sums
            k, ts = j, tx
        if k is None:
            return [e]
        return [op("*", *[t if j == k else x for j, x in enumerate(a)]) for t in ts]
    if e.op == "/" and len(a) == 2:
        ts = _summands(a[0])
        return [e] if len(ts) == 1 else [op("/", t, a[1]) for t in ts]
    return [e]


class _SummandPlan:
    """What :func:`clip_summands` needs of a body independently of the box it
    is clipped to, computed once per body (clip.jl ``_SummandPlan``): the
    whole body's breakpoints and, when a split is possible at all (``split``,
    and at least two dimensions with a breakpoint), its summands and their
    breakpoints."""

    __slots__ = ("body", "bp", "tbp", "ts")

    def __init__(self, body: Expr, ridx, split: bool = True):
        names = [r for r in ridx if isinstance(r, str)]
        self.body = body
        self.bp: dict[str, set[int]] = {}
        if names:
            _breakpoints(self.bp, body, names)
        self.ts: list = []
        self.tbp: list[dict[str, set[int]]] = []
        if split and len(self.bp) >= 2:
            ts = _summands(body)
            if len(ts) >= 2:
                self.ts = ts
                for x in ts:
                    d: dict[str, set[int]] = {}
                    _breakpoints(d, x, names)
                    self.tbp.append(d)


def _cut_inside(cs, lohi) -> bool:
    lo, hi = lohi
    return any(lo < c <= hi for c in cs)


def clip_summands(body, ridx, rows):
    """:func:`clip_regions`, but with each group of ``body``'s summands
    clipped on its own axes (clip.jl ``clip_summands``). Two summands cut
    along a common dimension of ``rows`` share a group. With fewer than two
    such groups this is ``clip_regions(body, ridx, rows)`` exactly; otherwise
    the summands cut along no dimension form one more group, and the result
    is the concatenation, group by group in order of their first summand, of
    ``clip_regions`` of each group's sum. The pieces of different groups
    overlap, and their bands add (spec §2.2). ``body`` may be a
    :class:`_SummandPlan` built once for clipping it to many boxes."""
    p = body if isinstance(body, _SummandPlan) else _SummandPlan(body, ridx)
    box = {r: rows[k] for k, r in enumerate(ridx) if isinstance(r, str)}
    if not p.ts or sum(1 for n, cs in p.bp.items() if _cut_inside(cs, box[n])) < 2:
        return _clip_cells(p.body, ridx, rows, p.bp)
    cuts = [sorted(n for n, cs in d.items() if _cut_inside(cs, box[n])) for d in p.tbp]
    parent = {n: n for n in box}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for c in cuts:
        for k in range(1, len(c)):
            parent[root(c[k])] = root(c[0])
    # group keys by first summand; None is the group of uncut summands
    keys = [root(c[0]) if c else None for c in cuts]
    order: list = []
    for r in keys:
        if r not in order:
            order.append(r)
    if sum(1 for r in order if r is not None) < 2:
        return _clip_cells(p.body, ridx, rows, p.bp)
    groups: list[list] = [[] for _ in order]
    for t, r in zip(p.ts, keys, strict=True):
        groups[order.index(r)].append(t)
    out = []
    for g in groups:
        out.extend(clip_regions(g[0] if len(g) == 1 else op("+", *g), ridx, rows))
    return out

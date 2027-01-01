"""The array-level band calculus (bands.jl): differentiate an array-valued
RHS w.r.t. one variable, producing structured bands."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

from earthsci_ast.esm_types import Expr, ExprNode
from earthsci_ast.expr_walk import map_children
from earthsci_ast.expression import free_variables
from earthsci_ast.substitute import substitute

from .clip import _SummandPlan, box_intersection, clip_summands, visible_regions
from .expr_helpers import Site, add, is_zero, mul, op, region_bound, ser_expr, skey, stable_json
from .inline import all_names, binders, scaled_array_arg
from .inline import subst_free as _subst_free
from .reductions import check_window as _check_window
from .reductions import conj, conj_list, conjuncts, index_only, one_hot, reduce_op, split_guard
from .reductions import window_weight as _window_weight
from .scalar_rules import drule_check, dscalar
from .simplify_branches import canon_lits, simp
from .simplify_port import simplify_jl as simplify


@dataclass
class Band:
    """One structured block of ∂(rhs of the equation for u)/∂v — see the
    Julia reference docstring and esm-jacobian-spec.md §4. ``contracted``
    holds free contracted column dimensions ``(name, lo, hi)``; ``guard`` is
    an exact point predicate (the entry's ``where`` field) over the row and
    contracted index names — what a filtered faq node's non-rectangular
    window leaves after its box is split at affine breakpoints — or ``None``
    for every rectangular band. Rebuild with :func:`dataclasses.replace` so
    the guard travels."""

    rows: list[tuple[int, int]]
    ridx: list  # str names or int singletons
    cidx: list  # column index expressions
    coef: Expr | None  # None for a structure-only band (spec §2.1)
    contracted: list[tuple[str, int, int]] = field(default_factory=list)
    guard: Expr | None = None
    # the relational join of the faq node the band was read off (spec §3.5):
    # None, or (clauses as serialized, [(name, range)] in name order)
    join: tuple | None = None


@dataclass
class Ctx:
    index_sets: dict[str, int]
    shapes: dict[str, list[int]]
    params: set[str]
    # the index-set names of each array variable declared over named index
    # sets, by which an elementwise observed read at a cell aligns its
    # operands (esm-spec §4.3.4)
    axes: dict[str, list[str]] = field(default_factory=dict)


class BandError(Exception):
    """Raised when an expression has a form the band calculus cannot differentiate
    (for example a joined ``faq`` node or a boolean semiring)."""


def _set_size(name: str, ctx: Ctx) -> int:
    if name not in ctx.index_sets:
        raise BandError(f"range over undeclared index set `{name}`")
    return ctx.index_sets[name]


def _range_of(r, ctx: Ctx) -> tuple[int, int]:
    if isinstance(r, dict):
        return (1, _set_size(str(r["from"]), ctx))
    if isinstance(r, (list, tuple)):
        return (region_bound(r[0]), region_bound(r[-1]))
    # typed IndexSetRef-like object with a `from`/`from_` attribute
    frm = getattr(r, "from_", None) or getattr(r, "from_set", None)
    if frm is not None:
        return (1, _set_size(str(frm), ctx))
    raise BandError(f"unsupported range spec {r!r}")


def is_array(ctx: Ctx, name) -> bool:
    return isinstance(name, str) and name in ctx.shapes


def sites_of(e: Expr, v: str, acc: dict[str, Site] | None = None) -> dict[str, Site]:
    """All distinct sites of ``v`` in ``e`` (bands.jl ``sites_of``). A faq
    node's ``args`` is its operand list (esm-spec §4.3.1), a serializer's copy
    of the arrays its ``expr`` reads: it reads nothing itself, so it holds no
    site (spec §3.5)."""
    if acc is None:
        acc = {}
    if isinstance(e, str) and e == v:
        s = Site.of(e)
        acc[s.key] = s
    elif isinstance(e, ExprNode) and e.op == "index" and e.args[0] == v:
        s = Site.of(e)
        acc[s.key] = s
    elif isinstance(e, ExprNode) and e.op == "faq" and e.args:
        sites_of(replace(e, args=[]), v, acc)
    elif isinstance(e, ExprNode):
        map_children(e, lambda x: (sites_of(x, v, acc), x)[1])
    return acc


def sorted_sites(e: Expr, v: str) -> list[Site]:
    d = sites_of(e, v)
    return [d[k] for k in sorted(d)]


_AMBIGUOUS = object()
_MIXED = object()


class _Nested:
    """``_nested_sums``' result (bands.jl ``_Nested``): per site key, the
    indices the enclosing sums bind (``ranges``) and the filters of those
    sums (``filters``: the same list at every occurrence under a sum, or
    ``_MIXED``), compared by keys taken once per filter (``fkeys``)."""

    __slots__ = ("filters", "fkeys", "ranges")

    def __init__(self):
        self.ranges: dict = {}
        self.filters: dict = {}
        self.fkeys: dict = {}


def _nested_sums(e: Expr, v: str, outer) -> _Nested:
    """For each site of ``v`` under a nested scalar faq sum, the indices the
    sums ENCLOSING it bind (bands.jl ``_nested_sums``): site key → {name →
    range spec, or ``_AMBIGUOUS`` for a name also bound by ``outer``, bound
    twice on the way down, or over different ranges at different
    occurrences}, plus the filters of those sums. Position-aware: a sum
    elsewhere in the body does not affect a site outside it."""
    acc = _Nested()
    _nested_walk(acc, e, v, set(outer), [], [], [])
    return acc


def _nested_walk(
    acc: _Nested, e: Expr, v: str, outer: set, stack: list, fstack: list, fkeys: list
) -> None:
    if (isinstance(e, str) and e == v) or (
        isinstance(e, ExprNode) and e.op == "index" and e.args[0] == v
    ):
        if not stack:
            return
        key = Site.of(e).key
        f = acc.filters.get(key)
        if f is None:
            acc.filters[key] = list(fstack)
            acc.fkeys[key] = list(fkeys)
        elif f is not _MIXED and acc.fkeys[key] != fkeys:
            acc.filters[key] = _MIXED
        d = acc.ranges.setdefault(key, {})
        seen: set = set()
        for n, r in stack:
            amb = n in outer or n in seen or (n in d and d[n] != r)
            d[n] = _AMBIGUOUS if amb else r
            seen.add(n)
        return
    if not isinstance(e, ExprNode):
        return
    pushed = 0
    filtered = False
    if e.op == "faq" and not (e.output_idx or []) and e.ranges is not None:
        for n, r in e.ranges.items():
            stack.append((str(n), r))
            pushed += 1
        if e.filter is not None:
            fstack.append(e.filter)
            fkeys.append(skey(e.filter))
            filtered = True
    map_children(e, lambda x: (_nested_walk(acc, x, v, outer, stack, fstack, fkeys), x)[1])
    del stack[len(stack) - pushed :]
    if filtered:
        fstack.pop()
        fkeys.pop()


def _lift_nested(
    nested: dict, s: Site, body: Expr, cidx: list, coef: Expr, ctx: Ctx, outer, taken: list
):
    """A site under a nested sum whose column reads the sum's index: that
    index becomes a CONTRACTED column dimension of the band, renamed apart in
    ``cidx`` and in the coefficient's free occurrences (bands.jl
    ``_lift_nested``); the sums' index-only filter conjuncts over a lifted
    name become the band's guard (``_nested_guard``). ``taken`` is a per-body
    lazy cache (``[None]``) of the body's names. Returns ``(cidx, coef,
    extra, guard)``."""
    d = nested.ranges.get(s.key)
    if d is None:
        return cidx, coef, [], None
    read: set[str] = set()
    for c in cidx:
        read |= set(free_variables(c))
    names = sorted(n for n in d if n in read)
    if not names:
        return cidx, coef, [], None
    if taken[0] is None:
        taken[0] = all_names(body, set(outer))
    ren: dict = {}
    extra = []
    for n in names:
        if d[n] is _AMBIGUOUS:
            raise BandError(
                f"a column reads `{n}`, which the sums around it bind "
                "ambiguously (shadowing an enclosing index, or over two "
                "different ranges)"
            )
        f = n + "_j"
        while f in taken[0] or f in ren.values():
            f += "_j"
        ren[n] = f
        extra.append((f, *_range_of(d[n], ctx)))
    guard = _nested_guard(nested.filters.get(s.key, _MIXED), d, names, outer, ren)
    return ([substitute(c, ren) for c in cidx], _subst_free(coef, ren), extra, guard)


def _nested_guard(filters, d: dict, lifted: list, outer, ren: dict):
    """The index-only conjuncts of the filters around a site that read a
    lifted name — and no name a sum around it still binds — renamed like the
    column: the band's guard (bands.jl ``_nested_guard``). A site under
    different filters at different occurrences gets none."""
    if filters is _MIXED:
        return None
    ok = set(outer) | set(lifted)
    gs = []
    for f in filters:
        for c in conjuncts(f):
            fv = set(free_variables(c))
            if not any(n in fv for n in lifted):
                continue
            if not fv <= ok:
                continue
            if any(n in d and n not in lifted for n in fv):
                continue
            gs.append(substitute(c, ren))
    return conj_list(gs)


def is_array_expr(e: Expr, ctx: Ctx) -> bool:
    if isinstance(e, str):
        return is_array(ctx, e)
    if not isinstance(e, ExprNode):
        return False
    if e.op in ("faq", "makearray", "broadcast", "reshape", "transpose", "concat"):
        return True
    if e.op == "index":
        return False
    return any(is_array_expr(x, ctx) for x in e.args)


def occurs_var(e: Expr, v: str) -> bool:
    return v in free_variables(e)


def bands(
    rhs: Expr, v: str, ctx: Ctx, shape_u: list[int] | None = None, coefficients: bool = True
) -> list[Band]:
    """Differentiate an equation RHS (already observed-inlined) w.r.t. ``v``.

    With ``coefficients=False`` the bands are structure-only (spec §2.1):
    regions are clipped and sites found as in the full mode, but no
    derivative is taken, every band's ``coef`` is ``None``, and none is
    dropped for a coefficient that would simplify to zero."""
    out = bands_in(rhs, v, ctx, shape_u, coefficients)
    if coefficients:
        return out
    return [replace(b, coef=None) for b in out]


# In the structure-only mode (``co=False``) the calculus runs on the literal
# placeholder ``_ONE`` instead of each derivative: everything that builds a
# band's structural fields (clipping, sites, nested-sum and one-hot lifting)
# is unchanged, and ``bands`` (or the driver) drops the placeholder.
_ONE = 1


def _site_deriv(co: bool, e: Expr, s) -> tuple:
    """A site's derivative and whether it may be nonzero. The structure-only
    mode takes no derivative, but refuses what the full mode refuses:
    ``drule_check`` raises the ``DerivativeRuleError`` ``dscalar`` would, and
    says whether the derivative is a literal 0 (on which the full mode skips
    its window check)."""
    if not co:
        return _ONE, drule_check(e, s)
    d = dscalar(e, s)
    return d, not is_zero(d)


def bands_in(rhs: Expr, v: str, ctx: Ctx, shape_u, co: bool) -> list[Band]:
    """:func:`bands` with the placeholder coefficient kept when ``co`` is false."""
    shape_u = shape_u or []
    out: list[Band] = []
    if not shape_u:
        nested = _nested_sums(rhs, v, [])
        taken: list = [None]
        for s in sorted_sites(rhs, v):
            cidx, d, extra, g = _lift_nested(
                nested, s, rhs, _site_cidx(s), _site_deriv(co, rhs, s)[0], ctx, [], taken
            )
            coef = simp(d) if co else d
            if is_zero(coef):
                continue
            _push_band(out, [], [], cidx, coef, extra, g, v, ctx)
        return out
    _bands_array(out, rhs, v, ctx, shape_u, [1], co)
    return out


def _site_cidx(s: Site) -> list:
    return [] if isinstance(s.expr, str) else list(s.expr.args[1:])


def _push_band(out, rows, ridx, cidx, coef, contracted, guard, v: str, ctx: Ctx, join=None) -> None:
    """Push one band, its value-reading column dimensions made one-hot first."""
    ridx = list(ridx)
    cidx, coef, contracted = one_hot(cidx, coef, contracted, ridx, v, ctx)
    out.append(Band(list(rows), ridx, cidx, coef, list(contracted), guard, join))


def node_join(e: ExprNode):
    """The join of faq node ``e`` as a band carries it (spec §3.5), ``None``
    without one."""
    if e.join is None:
        return None
    d = ser_expr(e)
    rs = d["ranges"]
    return (list(d["join"]), [(n, rs[n]) for n in sorted(rs)])


def join_names(b: Band) -> list:
    """The index names a band's join reads (none without a join)."""
    return [] if b.join is None else [n for n, _ in b.join[1]]


def merge_joins(a, b):
    """The joins of a band through two joined sums (bands.jl
    ``_merge_joins``): every clause of both, which one product ``faq``
    carries as a conjunction, and the range of each name either binds, in
    name order (a name both bind must have one range)."""
    if a is None:
        return b
    if b is None:
        return a
    ranges: dict = {}
    for k, v in list(a[1]) + list(b[1]):
        if k in ranges and json.dumps(ranges[k], sort_keys=True) != json.dumps(v, sort_keys=True):
            raise BandError(f"two joins bind the index `{k}` over different ranges")
        ranges[k] = v
    return (list(a[0]) + list(b[0]), [(k, ranges[k]) for k in sorted(ranges)])


def rename_join(j, m: dict):
    """A join with its index names renamed by ``m`` (old -> new)."""
    if j is None or not m:
        return j

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(y) for y in x]
        return m.get(x, x) if isinstance(x, str) else x

    return ([walk(c) for c in j[0]], [(m.get(n, n), r) for n, r in j[1]])


def join_ranges_into(ranges: dict, b: Band, ctx) -> None:
    """A joined band's names take their join ranges (``{"from": set}``) in
    place of the band's box, which must be that whole range (spec §3.5)."""
    if b.join is None:
        return
    for n, spec in b.join[1]:
        if n not in ranges:
            raise BandError(f"a join reads `{n}`, no index name of its band")
        lo, hi = ranges[n][0], ranges[n][-1]
        if ctx is not None and (lo, hi) != _range_of(spec, ctx):
            raise BandError(
                f"a joined band narrower than its join's index set on `{n}` is not supported"
            )
        ranges[n] = spec


def join_key(j):
    """A key for grouping: equal joins, equal keys."""
    return None if j is None else stable_json([j[0], dict(j[1])])


def _scalar_bands(out, e: Expr, v: str, ctx: Ctx, rows, ridx, scale, co: bool) -> None:
    outer = [r for r in ridx if isinstance(r, str)]
    for rows2, body in clip_summands(e, ridx, rows):
        nested = _nested_sums(body, v, outer)
        taken: list = [None]
        for s in sorted_sites(body, v):
            cidx, d, extra, g = _lift_nested(
                nested, s, body, _site_cidx(s), _site_deriv(co, body, s)[0], ctx, outer, taken
            )
            coef = simp(mul(d, *scale)) if co else d
            if is_zero(coef):
                continue
            _push_band(out, rows2, ridx, cidx, coef, extra, g, v, ctx)


def _bands_array(out, e: Expr, v: str, ctx: Ctx, shape_u, scale, co: bool) -> None:
    if isinstance(e, str):
        if e != v:
            return
        if not is_array_expr(e, ctx):
            _broadcast_bands(out, e, v, ctx, shape_u, scale, co)
            return
        names = [f"_r{k + 1}" for k in range(len(shape_u))]
        coef = mul(*scale) if co else _ONE
        out.append(Band([(1, n) for n in shape_u], list(names), [n for n in names], coef))
        return
    if not isinstance(e, ExprNode):
        return
    o = e.op
    if o == "+":
        for x in e.args:
            _bands_array(out, x, v, ctx, shape_u, scale, co)
    elif o == "-" and len(e.args) == 1:
        _bands_array(out, e.args[0], v, ctx, shape_u, [*scale, -1], co)
    elif o == "-":
        _bands_array(out, e.args[0], v, ctx, shape_u, scale, co)
        _bands_array(out, e.args[1], v, ctx, shape_u, [*scale, -1], co)
    elif o == "neg":
        _bands_array(out, e.args[0], v, ctx, shape_u, [*scale, -1], co)
    elif o == "*":
        arr = [x for x in e.args if is_array_expr(x, ctx)]
        if not arr:
            _broadcast_bands(out, e, v, ctx, shape_u, scale, co)
            return
        if len(arr) == 1:
            sc = [x for x in e.args if not is_array_expr(x, ctx)]
            if not any(occurs_var(x, v) for x in sc):
                _bands_array(out, arr[0], v, ctx, shape_u, scale + sc, co)
                return
        _bands_array(out, _cells(e, ctx, shape_u, scale), v, ctx, shape_u, scale, co)
    elif o == "/" and not is_array_expr(e.args[1], ctx) and not occurs_var(e.args[1], v):
        _bands_array(out, e.args[0], v, ctx, shape_u, [*scale, op("/", 1, e.args[1])], co)
    elif o == "makearray":
        _bands_makearray(out, e, v, ctx, scale, co)
    elif o == "faq":
        _bands_faq(out, e, v, ctx, shape_u, scale, co)
    elif o == "index":
        names = [f"_r{k + 1}" for k in range(len(shape_u))]
        _scalar_bands(out, e, v, ctx, [(1, n) for n in shape_u], names, scale, co)
    elif (
        o == "ifelse"
        and len(e.args) == 3
        and is_array_expr(e, ctx)
        and not is_array_expr(e.args[0], ctx)
        and not _pushable(e, ctx)
    ):
        _bands_ifelse(out, e, v, ctx, shape_u, scale, co)
    else:
        if is_array_expr(e, ctx):
            # generic elementwise op over whole arrays: read per cell
            _bands_array(out, _cells(e, ctx, shape_u, scale), v, ctx, shape_u, scale, co)
        else:
            names = [f"_r{k + 1}" for k in range(len(shape_u))]
            _scalar_bands(out, e, v, ctx, [(1, n) for n in shape_u], names, scale, co)


def _broadcast_bands(out, e: Expr, v: str, ctx: Ctx, shape_u, scale, co: bool) -> None:
    """A scalar term ``e`` of an array-level expression, the same value in
    every cell (spec §3.5): each of its sites is one band over the whole of
    ``shape_u`` whose column reads no row index, a scalar's ``cidx`` being
    empty."""
    names = _cell_names(e, shape_u, scale)
    _scalar_bands(out, e, v, ctx, [(1, n) for n in shape_u], names, scale, co)


def _cells(e: Expr, ctx: Ctx, shape_u, scale) -> ExprNode:
    """The elementwise array expression ``e`` read per cell (bands.jl
    ``_cells``): the ``faq`` over the row variable's cells (``_r1…``) of
    ``e`` with the index pushed inward."""
    names = _cell_names(e, shape_u, scale)
    return _cell_faq(_push_index(e, names, ctx), names, shape_u)


def _cell_names(e, shape_u, scale=()):
    # These indices bind both the cell expression and its eventual coefficient.
    taken = all_names(e)
    for x in scale:
        all_names(x, taken)
    names = []
    for k in range(len(shape_u)):
        name = f"_r{k + 1}"
        while name in taken:
            name += "_"
        names.append(name)
    return names


def _cell_faq(body, names, shape_u) -> ExprNode:
    return ExprNode(
        op="faq",
        args=[],
        output_idx=list(names),
        expr=body,
        ranges={n: [1, shape_u[k]] for k, n in enumerate(names)},
    )


def _bands_ifelse(out, e: ExprNode, v: str, ctx: Ctx, shape_u, scale, co: bool) -> None:
    """An array-level ``ifelse(c, a, b)`` with a scalar condition that
    cannot be read per cell (bands.jl ``_bands_ifelse!``, spec §3.5: a
    branch holds a ``makearray`` or ``faq``). It selects a whole array, so
    each branch bands as itself: at array level, or per cell (``_cells``)
    where the array-level calculus refuses an elementwise branch, or broadcast
    where the branch is a scalar. Each of its bands is gated by the condition
    as the scalar rule ``ifelse(c, d[a], d[b])`` gates it:
    ``ifelse(c, coef, 0)`` for ``a``'s, ``ifelse(c, 0, coef)``
    for ``b``'s. The condition carries no derivative; its reads are
    structural, the sites of ``ifelse(c, 0, 0)`` broadcast over the rows (a
    band in the structure-only mode, a zero dropped in the full one)."""
    c = e.args[0]
    rows = [(1, n) for n in shape_u]
    names = [f"_r{k + 1}" for k in range(len(shape_u))]
    for k, x in ((1, e.args[1]), (2, e.args[2])):
        sub: list[Band] = []
        if not is_array_expr(x, ctx):
            _scalar_bands(sub, x, v, ctx, rows, names, scale, co)
        elif _pushable(x, ctx):
            try:
                _bands_array(sub, x, v, ctx, shape_u, scale, co)
            except BandError:
                sub = []
                _bands_array(sub, _cells(x, ctx, shape_u, [*scale, c]), v, ctx, shape_u, scale, co)
        else:
            _bands_array(sub, x, v, ctx, shape_u, scale, co)
        for b in sub:
            if co:
                g = op("ifelse", c, b.coef, 0) if k == 1 else op("ifelse", c, 0, b.coef)
                coef = simp(g)
                if is_zero(coef):
                    continue
                b = replace(b, coef=coef)
            out.append(b)
    if occurs_var(c, v):
        _scalar_bands(out, op("ifelse", c, 0, 0), v, ctx, rows, names, scale, co)


def _bands_faq(out, e: ExprNode, v: str, ctx: Ctx, shape_u, scale, co: bool) -> None:
    """A faq node at array level (bands.jl ``_bands_faq!``). Each site of its
    body differentiates as a term of the node's reduction over its window
    (reductions.py): the derivative is weighted per term
    (``window_weight``), and the filter's index-only conjuncts split the
    band box (``split_guard``) while its value-dependent conjuncts gate the
    coefficient. Per box piece, a site whose column reads no contracted name
    yields one band whose coefficient sums the weighted derivative over the
    piece's contraction (filtered by the residual guard's contracted
    conjuncts; its row-only conjuncts guard the band); a gathered column
    yields a band with contracted dimensions and the whole residual guard."""
    eoidx = e.output_idx or []
    if not eoidx and shape_u:
        # a scalar sum, the same value in every cell: its bands on every row
        scalar: list[Band] = []
        _bands_faq_named(scalar, e, [], v, ctx, [], scale, co)
        names = _cell_names(e, shape_u, scale)
        out.extend(replace(b, rows=[(1, n) for n in shape_u], ridx=list(names)) for b in scalar)
        return
    single = singleton_dims(eoidx)
    if not any(single):
        _bands_faq_named(out, e, [str(x) for x in eoidx], v, ctx, shape_u, scale, co)
        return
    # A singleton `1` entry (esm-spec §4.3.1) is a dimension of extent one
    # that no index names: the body is the same at its one position. The
    # bands are those of the named dimensions, each pinned to row 1 on every
    # singleton dimension.
    named = [str(x) for x, s in zip(eoidx, single, strict=True) if not s]
    sub: list[Band] = []
    _bands_faq_named(
        sub, e, named, v, ctx, [n for n, s in zip(shape_u, single, strict=True) if not s], scale, co
    )
    for b in sub:
        rows: list[tuple[int, int]] = []
        ridx: list = []
        k = 0
        for s in single:
            if s:
                rows.append((1, 1))
                ridx.append(1)
            else:
                rows.append(b.rows[k])
                ridx.append(b.ridx[k])
                k += 1
        out.append(replace(b, rows=rows, ridx=ridx))


def singleton_dims(oidx) -> list[bool]:
    """Which ``output_idx`` entries are the singleton literal ``1`` (esm-spec
    §4.3.1: an entry is an index name or that literal). Any other literal is
    not a dimension."""
    out = []
    for x in oidx:
        if isinstance(x, str):
            out.append(False)
        elif isinstance(x, int) and not isinstance(x, bool) and x == 1:
            out.append(True)
        else:
            raise BandError(
                f"faq output_idx literal `{x}`: the only literal entry is the singleton `1` (esm-spec §4.3.1)"
            )
    return out


def _bands_faq_named(
    out, e: ExprNode, oidx: list[str], v: str, ctx: Ctx, shape_u, scale, co: bool
) -> None:
    """:func:`_bands_faq` over the node's named output indices ``oidx`` (every
    entry of its ``output_idx`` but the singletons), ``shape_u`` their
    extents."""
    red = reduce_op(e, BandError)
    jn = node_join(e)
    ranges = e.ranges or {}
    cnames = sorted(str(n) for n in ranges if str(n) not in oidx)
    crange0 = [(n, *_range_of(ranges[n], ctx)) for n in cnames]
    rows0 = []
    for k, n in enumerate(oidx):
        rows0.append(_range_of(ranges[n], ctx) if n in ranges else (1, shape_u[k]))
    outer = oidx + cnames
    gidx: list = []
    gval: list = []
    if e.filter is not None:
        for c in conjuncts(e.filter):
            (gidx if index_only(c, outer) else gval).append(c)
    if not gidx:
        pieces = [(rows0, crange0, None)]
    else:
        no = len(oidx)
        box = list(rows0) + [(lo, hi) for _, lo, hi in crange0]
        pieces = [
            (cell[:no], [(n, *cell[no + k]) for k, n in enumerate(cnames)], g)
            for cell, g in split_guard(conj_list(gidx), outer, box)
        ]
    vfilt = conj_list(gval)
    body = e.expr
    # Each summand group clips on its own axes (`clip_summands`) when the
    # bands are linear in the body: a `+` window, or no contraction. The plan
    # (breakpoints, summands) is the body's, shared by every piece.
    plan = _SummandPlan(body, oidx, split=red == "+" or not cnames)
    for rows_p, crange, guard in pieces:
        for rows2, body2 in clip_summands(plan, oidx, rows_p):
            nested = _nested_sums(body2, v, outer)
            taken: list = [None]
            for s in sorted_sites(body2, v):
                if isinstance(s.expr, str) and is_array(ctx, v):
                    raise BandError(f"whole-array reference to `{v}` inside a faq body")
                d0, nz = _site_deriv(co, body2, s)
                cidx, d, extra, g = _lift_nested(
                    nested, s, body2, _site_cidx(s), d0, ctx, outer, taken
                )
                if co:
                    d = _window_weight(red, e, cnames, d, BandError)
                    if vfilt is not None and not is_zero(d):
                        d = op("ifelse", vfilt, d, 0)
                elif nz:
                    _check_window(red, cnames, BandError)  # what `window_weight` refuses
                if not crange:
                    coef = simp(mul(d, *scale)) if co else d
                    if is_zero(coef):
                        continue
                    _push_band(out, rows2, oidx, cidx, coef, extra, conj(guard, g), v, ctx, jn)
                elif jn is None and not any(
                    any(n in free_variables(c) for c in cidx) for n, _, _ in crange
                ):
                    # The column is independent of every contracted index: a
                    # plain band whose coefficient is the (scalar) `reduce:
                    # "+"` of the site derivative over the contraction. A
                    # guard conjunct reading a contracted name — the piece's
                    # own, or a nested sum's filter tied to it (`Σ_k Σ_{j≤k}`)
                    # — is no condition on the band's point: it filters that
                    # sum.
                    gc: list = []
                    gr: list = []
                    gg = conj(guard, g)
                    if gg is not None:
                        for c in conjuncts(gg):
                            fv = free_variables(c)
                            (gc if any(n in cnames for n in fv) else gr).append(c)
                    coef = _ONE
                    if co:
                        red_sum = ExprNode(
                            op="faq",
                            args=[],
                            output_idx=[],
                            reduce="+",
                            expr=d,
                            ranges={n: [lo, hi] for n, lo, hi in crange},
                            filter=conj_list(gc),
                        )
                        coef = simp(mul(red_sum, *scale))
                    if is_zero(coef):
                        continue
                    _push_band(out, rows2, oidx, cidx, coef, extra, conj_list(gr), v, ctx)
                else:
                    # A gathered column (`u[j]`, `u[i+k]`, `u[conn[i,k]]`): a
                    # band with free contracted column dimensions; entries
                    # landing on one column accumulate at assembly.
                    coef = simp(mul(d, *scale)) if co else d
                    if is_zero(coef):
                        continue
                    _push_band(
                        out,
                        rows2,
                        oidx,
                        cidx,
                        coef,
                        list(crange) + extra,
                        conj(guard, g),
                        v,
                        ctx,
                        jn,
                    )


def _push_visible(out, b: Band, visible, region) -> None:
    if len(visible) == 1 and visible[0] == region:
        out.append(b)
        return
    # Preserve the full join range and guard any narrowed joined dimension.
    joined = set(join_names(b))
    for box in visible:
        rows = box_intersection(b.rows, box)
        if rows is None:
            continue
        conds = []
        for d, r in enumerate(b.ridx):
            if r not in joined:
                continue
            lo, hi = rows[d]
            a, z = b.rows[d]
            if a < lo:
                conds.append(op(">=", r, lo))
            if hi < z:
                conds.append(op("<=", r, hi))
            rows[d] = (a, z)
        out.append(replace(b, rows=rows, guard=conj(b.guard, conj_list(conds))))


def _makearray_value_frame(val, ctx):
    # Scalar scales preserve their sole array operand's layout.
    while (k := scaled_array_arg(val, lambda x: is_array_expr(x, ctx))) is not None:
        val = val.args[k]
    return val


def _bands_makearray(out, e: ExprNode, v: str, ctx: Ctx, scale, co: bool) -> None:
    boxes = [[(region_bound(r[0]), region_bound(r[1])) for r in region] for region in e.regions]
    for rows, val, visible in zip(boxes, e.values, visible_regions(boxes), strict=True):
        if not visible:
            continue
        nonsing = [k for k, (lo, hi) in enumerate(rows) if hi > lo]
        if is_array_expr(val, ctx):
            sub: list[Band] = []
            # A FULL-RANK value spans every region dim, singleton dims
            # included; a reduced-rank one only the non-singleton dims. The
            # rank is a faq node's output arity, a makearray's region arity,
            # or an array variable's declared rank (the inliner's
            # `_value_rank` reads it the same way).
            frame = _makearray_value_frame(val, ctx)
            val_rank = None
            if isinstance(frame, ExprNode) and frame.op == "faq":
                val_rank = len(frame.output_idx or [])
            elif isinstance(frame, ExprNode) and frame.op == "makearray" and frame.regions:
                val_rank = len(frame.regions[0])
            elif isinstance(frame, str) and frame in ctx.shapes:
                val_rank = len(ctx.shapes[frame])
            val_fullrank = val_rank == len(rows)
            if val_fullrank:
                sub_shape = [hi - lo + 1 for lo, hi in rows]
            else:
                sub_shape = [rows[k][1] - rows[k][0] + 1 for k in nonsing]
            _bands_array(sub, val, v, ctx, sub_shape, scale, co)
            if isinstance(frame, ExprNode) and frame.op == "faq" and val_rank:
                vr = frame.ranges or {}
                origins = [
                    _range_of(vr[n], ctx)[0] if isinstance(n, str) and n in vr else 1
                    for n in frame.output_idx or []
                ]
            else:
                origins = [1] * len(sub_shape)
            for b in sub:
                ridx: list = []
                subst: dict[str, Expr] = {}
                rows2: list[tuple[int, int]] = []
                fullrank = len(b.ridx) == len(rows)
                if len(b.ridx) != len(origins) or (not fullrank and len(b.ridx) != len(nonsing)):
                    raise BandError("a makearray region value's bands do not match its rank")
                kk = -1
                for _k, (lo, hi) in enumerate(rows):
                    if fullrank or hi > lo:
                        kk += 1
                        r = b.ridx[kk]
                        rlo, rhi = b.rows[kk]
                        shift = lo - origins[kk]
                        if isinstance(r, str):
                            ridx.append(r)
                            if shift != 0:
                                subst[r] = add(r, -shift)
                            rows2.append((rlo + shift, rhi + shift))
                        else:
                            ridx.append(r + shift)
                            rows2.append((r + shift, r + shift))
                    else:
                        ridx.append(lo)
                        rows2.append((lo, lo))
                coef = b.coef if not subst else substitute(b.coef, subst)
                cidx = b.cidx if not subst else [substitute(c, subst) for c in b.cidx]
                guard = b.guard if not subst or b.guard is None else substitute(b.guard, subst)
                if b.join is not None and set(subst) & set(join_names(b)):
                    raise BandError(
                        "a joined faq value shifted inside a makearray region is not supported"
                    )
                _push_visible(
                    out, Band(rows2, ridx, cidx, coef, b.contracted, guard, b.join), visible, rows
                )
        else:
            sub = []
            names = _cell_names(val, rows, scale)
            ridx = [lo if lo == hi else names[d] for d, (lo, hi) in enumerate(rows)]
            _scalar_bands(sub, val, v, ctx, rows, ridx, scale, co)
            for b in sub:
                _push_visible(out, b, visible, rows)


def _push_index(e: Expr, idx: list, ctx: Ctx, at=lambda _n: None) -> Expr:
    """Index-pushdown for bare elementwise array expressions: A ↦ index(A,
    idx…), or A ↦ index(A, at(A)…) where ``at`` gives the indices of an
    operand aligned by index-set name (``align_whole``; ``None`` reads it at
    ``idx``). A scalar read (``_scalar_read``) under an elementwise op is
    read as written, the same in every cell. A ``faq`` takes the index by
    β-reduction (``_faq_at``); a ``makearray`` or any other ``index`` cannot
    take it."""
    if isinstance(e, str):
        if not is_array(ctx, e):
            return e
        ix = at(e)
        return op("index", e, *(idx if ix is None else ix))
    if isinstance(e, ExprNode):
        if _scalar_read(e, ctx):
            return e
        if e.op == "faq":
            if not e.output_idx:
                return e  # a scalar sum
            ix = at(e)
            return _faq_at(e, idx if ix is None else ix, ctx)
        if e.op in ("makearray", "index"):
            raise BandError(f"cannot push an index into `{e.op}` nested under an elementwise op")
        return map_children(e, lambda x: _push_index(x, idx, ctx, at))
    return e


def _faq_at(e: ExprNode, idx: list, ctx: Ctx) -> Expr:
    """Substitute the operand's cell indices into the body and filter.
    A singleton range always reads at 1. Keep the contracted indices bound
    in a scalar faq when a reduction or filter remains."""

    def refuse(why: str):
        raise BandError(f"cannot push an index into `faq` nested under an elementwise op: {why}")

    oidx = list(e.output_idx or [])
    if len(oidx) != len(idx):
        refuse(f"its rank {len(oidx)} is not the rank {len(idx)} of the cell it is read at")
    if e.join is not None:
        refuse("it carries a join")
    ranges = e.ranges or {}
    m: dict = {}
    for o, x, s in zip(oidx, idx, singleton_dims(oidx), strict=True):
        if s:
            continue
        o = str(o)
        r = ranges.get(o)
        if r is not None and not _from_one(r):
            refuse(f"its output index `{o}` ranges over positions that are not 1, 2, …")
        m[o] = 1 if r is not None and _range_of(r, ctx) == (1, 1) else x
    red = sorted(str(k) for k in ranges if k not in oidx)
    for k in red:
        r = ranges[k]
        if isinstance(r, (list, tuple)) and len(r) == 3 and region_bound(r[1]) != 1:
            refuse(f"its reduced index `{k}` has a strided range")
        if any(p in m for p in _range_parents(r)):
            refuse(f"its reduced index `{k}` ranges over a set dependent on an output index")
    bound = set(red)
    _bound_names(e.expr, bound)
    if e.filter is not None:
        _bound_names(e.filter, bound)
    for x in idx:
        for c in free_variables(x):
            if c in bound:
                refuse(f"the cell index `{c}` would be captured by its binder")
    body = _subst_free(e.expr, m)
    if not red and e.filter is None:
        return body
    return replace(
        e,
        output_idx=[],
        ranges={k: ranges[k] for k in red},
        expr=body,
        filter=None if e.filter is None else _subst_free(e.filter, m),
    )


def _range_parents(r) -> list:
    """The parent indices a dependent range (``{"from": X, "of": [...]}``)
    names."""
    if isinstance(r, dict):
        return [str(x) for x in r.get("of") or []]
    if isinstance(r, (list, tuple)):
        return []
    return [str(x) for x in getattr(r, "of", None) or []]


def _from_one(r) -> bool:
    """Whether range ``r`` binds its index to the positions 1, 2, … of the
    array it spans: an index set (not dependent on another index) or an
    interval from 1."""
    if isinstance(r, (list, tuple)):
        return len(r) == 2 and region_bound(r[0]) == 1
    return not _range_parents(r)


def _bound_names(e: Expr, acc: set) -> set:
    """Every index name a ``faq`` node in ``e`` binds."""
    if isinstance(e, ExprNode):
        if e.op == "faq":
            acc.update(binders(e))
        map_children(e, lambda x: (_bound_names(x, acc), x)[1])
    return acc


def _pushable(e: Expr, ctx: Ctx) -> bool:
    """Whether ``e`` is read per cell as written (bands.jl ``_pushable``): no
    ``faq``, ``makearray`` or partial ``index`` operand. ``_push_index`` also
    β-reduces a ``faq`` operand, but a caller choosing between the
    array-level calculus and a per-cell read keeps a ``faq`` whole where the
    calculus bands it as itself."""
    if not isinstance(e, ExprNode) or _scalar_read(e, ctx):
        return True
    return e.op not in ("faq", "makearray", "index") and all(_pushable(x, ctx) for x in e.args)


def _scalar_read(e: Expr, ctx: Ctx) -> bool:
    """``index(A, i…)`` reading array variable ``A`` at all of its
    dimensions, at indices that are not arrays: a scalar (bands.jl
    ``_scalar_read``)."""
    return (
        isinstance(e, ExprNode)
        and e.op == "index"
        and len(e.args) > 0
        and isinstance(e.args[0], str)
        and is_array(ctx, e.args[0])
        and len(e.args) - 1 == len(ctx.shapes[e.args[0]])
        and not any(is_array_expr(x, ctx) for x in e.args[1:])
    )


def _faq_axes(e: ExprNode) -> list[str] | None:
    """A faq names its axes when every output ranges over an index set."""
    axes = []
    ranges = e.ranges or {}
    for o in e.output_idx or []:
        r = ranges.get(o)
        name = (
            r.get("from")
            if isinstance(r, dict)
            else getattr(r, "from_", None) or getattr(r, "from_set", None)
        )
        if not isinstance(name, str):
            return None
        axes.append(name)
    return axes or None


def align_whole(rhs: Expr, u: str, ctx: Ctx) -> Expr:
    """The right-hand side of row variable ``u`` with the array operands of
    its whole-array (array-level) terms aligned with ``u`` by index-set name
    (esm-spec §4.3.4; bands.jl ``align_whole``): an operand over a subset of
    ``u``'s index sets is read at those of the row's indices and repeats
    along the others, and one over ``u``'s index sets in another order is
    read in its own order. Such an operand, alone or under an elementwise op,
    becomes the ``faq`` over ``u``'s cells (``_r1…``) the calculus would
    build for it; an operand already over ``u``'s index sets in ``u``'s order
    is left as it is. An operand over an index set ``u`` is not shaped over
    is refused, and so is one of another rank when either side's index-set
    names are not known. The walk stops at the bodies of array constructors
    and at indexed reads. A named faq operand takes its aligned cell indices."""
    shape_u = ctx.shapes.get(u)
    if not shape_u:
        return rhs
    axu = ctx.axes.get(u)
    names = _cell_names(rhs, shape_u)

    def at(e: Expr):
        if isinstance(e, ExprNode):
            oax = _faq_axes(e)
            if axu is None or oax is None or oax == axu:
                return None
            return _aligned_row_idx(oax, axu, names, u, "faq")
        n = e
        oax = ctx.axes.get(n)
        if axu is not None and oax is not None:
            if list(oax) == list(axu):
                return None
            return _aligned_row_idx(oax, axu, names, u, n)
        r = len(ctx.shapes[n])
        if r == len(shape_u):
            return None
        who = f"`{u}`" if axu is None else f"`{n}`"
        raise BandError(
            f"`{n}` of rank {r} is read at array level in the equation for `{u}` of rank "
            f"{len(shape_u)}, and the index sets of {who} are not known, so it cannot be "
            "aligned by index set"
        )

    def leafop(e: ExprNode) -> bool:
        return e.op in ("faq", "makearray", "index")

    def needs(e) -> bool:
        if isinstance(e, str):
            return is_array(ctx, e) and at(e) is not None
        if isinstance(e, ExprNode):
            if e.op == "faq":
                return at(e) is not None
            return not leafop(e) and any(needs(a) for a in e.args)
        return False

    if (isinstance(rhs, ExprNode) and leafop(rhs)) or not needs(rhs):
        return rhs

    def walk(e: Expr) -> Expr:
        if isinstance(e, str):
            if not is_array(ctx, e):
                return e
            ix = at(e)
            return e if ix is None else _cell_faq(op("index", e, *ix), names, shape_u)
        if isinstance(e, ExprNode):
            if e.op == "faq":
                ix = at(e)
                return e if ix is None else _cell_faq(_faq_at(e, ix, ctx), names, shape_u)
            if leafop(e):
                return e
            if e.op in ("+", "-", "neg"):
                return map_children(e, walk)
            if not needs(e):
                return e
            # Keep independent constant multipliers on the array fast path.
            # Otherwise align pushable products and quotients as a single cell.
            if (
                e.op == "*"
                and sum(is_array_expr(a, ctx) for a in e.args) == 1
                and all(is_array_expr(a, ctx) or not free_variables(a) for a in e.args)
            ):
                return map_children(e, walk)
            if e.op == "/" and not is_array_expr(e.args[1], ctx) and not free_variables(e.args[1]):
                return map_children(e, walk)
            if e.op in ("*", "/") and not _pushable(e, ctx):
                return map_children(e, walk)
            return _cell_faq(_push_index(e, names, ctx, at), names, shape_u)
        return e

    return walk(rhs)


def _aligned_row_idx(oax: list, axu: list, rvars: list, u: str, n: str) -> list:
    """The row indices (``rvars``, one per dimension of the row variable
    ``u`` over ``axu``) at which an operand ``n`` over ``oax`` is read
    (esm-spec §4.3.4): the k-th dimension of the operand on index set X takes
    the row index of the k-th dimension of ``u`` on X. An index set ``u``
    does not have (or has fewer times) is refused."""
    out = []
    for d, x in enumerate(oax):
        k = list(oax[: d + 1]).count(x)
        hits = [i for i, y in enumerate(axu) if y == x]
        if k > len(hits):
            raise BandError(
                f"the equation for `{u}` over ({', '.join(axu)}) reads `{n}` over "
                f"({', '.join(oax)}) at array level, whose index set `{x}` `{u}` is not "
                "shaped over"
            )
        out.append(rvars[hits[k - 1]])
    return out


def normalize_band(b: Band) -> Band:
    """Pin singleton named row dims (and one-value contractions) to constants,
    substituting them through ``cidx``, ``coef`` and ``guard``."""
    subst: dict[str, Expr] = {}
    ridx: list = []
    jn = join_names(b)  # a name the band's join reads is never pinned
    for k, r in enumerate(b.ridx):
        lo, hi = b.rows[k]
        if isinstance(r, str) and lo == hi and r not in jn:
            subst[r] = lo
            ridx.append(lo)
        else:
            ridx.append(r)
    contracted = []
    for n, lo, hi in b.contracted:
        if lo == hi and n not in jn:
            subst[n] = lo
        else:
            contracted.append((n, lo, hi))
    if not subst:
        return b
    return Band(
        b.rows,
        ridx,
        [canon_lits(simplify(substitute(c, subst))) for c in b.cidx],
        None if b.coef is None else simp(substitute(b.coef, subst)),
        contracted,
        None if b.guard is None else canon_lits(simplify(substitute(b.guard, subst))),
        b.join,
    )


def merge_bands(bs: list[Band]) -> list[Band]:
    """Coalesce bands identical in (ridx, cidx, coef, contracted, guard) whose
    row boxes are adjacent along exactly one dimension. Order-preserving."""
    if len(bs) < 2:
        return bs

    def key(b: Band):
        return (
            tuple(b.ridx),
            tuple(skey(c) for c in b.cidx),
            None if b.coef is None else skey(b.coef),
            tuple(b.contracted),
            None if b.guard is None else skey(b.guard),
            join_key(b.join),
        )

    ks = [key(b) for b in bs]
    out = list(bs)
    alive = [True] * len(out)
    changed = True
    while changed:
        changed = False
        for a in range(len(out)):
            if not alive[a]:
                continue
            for b in range(a + 1, len(out)):
                if not alive[b] or ks[a] != ks[b]:
                    continue
                ra, rb = out[a].rows, out[b].rows
                if len(ra) != len(rb):
                    continue
                d = -1
                ok = True
                for k in range(len(ra)):
                    if ra[k] == rb[k]:
                        continue
                    if d < 0 and (ra[k][1] + 1 == rb[k][0] or rb[k][1] + 1 == ra[k][0]):
                        d = k
                    else:
                        ok = False
                        break
                if not ok or d < 0:
                    continue
                lo = min(ra[d][0], rb[d][0])
                hi = max(ra[d][1], rb[d][1])
                rows = list(ra)
                rows[d] = (lo, hi)
                out[a] = replace(out[a], rows=rows)
                alive[b] = False
                changed = True
    return [b for k, b in enumerate(out) if alive[k]]

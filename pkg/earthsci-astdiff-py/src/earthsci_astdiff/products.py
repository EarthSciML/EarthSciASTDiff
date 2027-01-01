"""Product documents (products.jl, esm-jacobian-spec.md §9): derived ESM
documents whose right-hand side, evaluated once by an unmodified EarthSciAST
evaluator, yields ``J v``, ``Jᵀ λ`` or the §4.4 second-order contraction.

Like the evaluation document (emit.py), they are ASTs only: this module
evaluates nothing at run time. The one numeric step is §9.1's build-time
decision of which points read a column inside its extent, over closed column
indices. Byte-gated by the ``*.{jvp,vjp,hvp,hvp-sym}.evaldoc.json`` goldens.
"""

from __future__ import annotations

import bisect
import copy
from dataclasses import dataclass, replace
from functools import reduce

from earthsci_ast.esm_types import ExprNode
from earthsci_ast.expression import free_variables

from .bands import Band, BandError, join_ranges_into
from .clip import _index_bounds, _index_box
from .emit import (
    _base_document,
    _eval_guard,
    _finish_derived,
    _hoist,
    _zero_source_derivatives,
    _zeros,
    foreach_point,
)
from .expr_helpers import is_zero, op, ser_expr
from .jacobian import _AXES, JacEntry, _FirstOrder, _targets, jacobian_columns
from .second_order import JacEntry2, _bands2, axis_pair
from .sum_terms import sum_view
from .system import (
    SysView,
    ctx_of,
    is_derivative,
    lhs_state,
    observed_defs,
    sysview,
    view_states,
)


def _sop(o: str, *args) -> dict:
    return {"op": o, "args": list(args)}


def _sread(v: str, idx: list):
    """``index(v, idx…)``, or the bare name for a scalar read."""
    return _sop("index", v, *idx) if idx else v


def _sfold(o: str, xs: list):
    """An n-ary ``o`` (``+`` or ``*``) over terms, flat and in the order given:
    esm-spec evaluates it as the left fold over ``args``, so the association is
    fixed (§9.1). One term is itself; there is no fold of no term."""
    if not xs:
        raise ValueError("a fold over no term")
    return xs[0] if len(xs) == 1 else _sop(o, *xs)


def _sand(cs: list):
    return cs[0] if len(cs) == 1 else _sop("and", *cs)


def _fresh(taken: set[str], base: str) -> str:
    """The first of ``base``, ``base_``, ``base__``, … not in ``taken``, then
    taken, with every ``.`` of ``base`` made ``_``: a flattened system's
    column ``SimpleOzone.O3`` gives the input ``_v_SimpleOzone_O3``, an
    unscoped name of the derived model, which a dotted name would not be
    (§8.1, §9.1)."""
    nm = base.replace(".", "_")
    while nm in taken:
        nm += "_"
    taken.add(nm)
    return nm


def _doc_names(doc: dict) -> set[str]:
    """Every name of a derived document (§9.1): the variable and index-set
    names, every ``ranges`` key, and every string its equations hold other
    than an ``op``."""
    taken = set(doc["index_sets"])
    for m in doc["models"].values():
        taken |= set(m["variables"])
        _collect_names(taken, m["equations"])
    return taken


def _collect_names(s: set[str], x) -> None:
    if isinstance(x, str):
        s.add(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _collect_names(s, v)
    elif isinstance(x, dict):
        for k, v in x.items():
            if k == "op":
                continue
            if k == "ranges":
                s |= {str(n) for n in v}
            _collect_names(s, v)


def _column_vars(sv: SysView, wrt: str, forcing) -> list[str]:
    """The column variables of one first-order axis, in canonical order."""
    if wrt == "time":
        return ["t"]
    if wrt == "states":
        return view_states(sv)
    return [n for n, _ in jacobian_columns(sv, wrt=wrt, forcing=forcing)]


def _declare(m: dict, sv: SysView, ctx, name: str, like: str, rhs) -> None:
    """Declare an input or output of the product document: an unknown shaped
    like ``like`` (``"t"``: a scalar) with default 0 and the equation
    ``D(name) = rhs``, ``rhs is None`` meaning zero."""
    d: dict = {"type": "unknown", "default": 0.0}
    shape = ctx.shapes.get(like) or []
    if shape:
        d["shape"] = list(sv.variables[like].shape)
    m["variables"][name] = d
    if rhs is None:
        rhs = _zeros(ctx, like)
    m["equations"].append({"lhs": {"op": "D", "args": [name], "wrt": "t"}, "rhs": rhs})


def _product_base(
    sv: SysView,
    name: str,
    entries: list[JacEntry],
    cse: bool,
    cse_min_nodes: int,
    forcing=None,
    ctx=None,
    intermediates: bool = True,
    support_entries=None,
):
    """Base of every product document (§9.1): the evaluation document's base,
    with the observed kept that the coefficients, column indices and
    ``where`` guards read, and the coefficients optionally hoisted. Returns
    ``(doc, model, ctx, coefficients, definitions)``. The direct bands of a product pass
    (§9.1) read no named step and no companion (``intermediates=False``):
    only the §9.7 sweeps' composed bands do."""
    doc = _base_document(sv, name)
    m = doc["models"][name]
    if ctx is None:
        ctx = ctx_of(sv)
    roots: list = []
    for en in entries:
        roots.append(en.band.coef)
        roots.extend(en.band.cidx)
        if en.band.guard is not None:
            roots.append(en.band.guard)
    from .companions import add_companions
    from .steps import intermediates as _intermediates

    comps = _intermediates(sv, [en.band for en in entries], forcing) if intermediates else []
    roots.extend(c[2] for c in comps)
    _zero_source_derivatives(m, sv, ctx, roots)
    add_companions(m, sv, comps)
    support_conditions = None
    if cse and not intermediates:
        support_conditions = tuple(
            cond
            for en in (entries if support_entries is None else support_entries)
            if en.band.guard is None and en.band.join is None
            for cond in _support_conditions(
                _coefficient_support_expr(en.band.coef, en.band.coef, {})
            )
        )
    return (
        doc,
        m,
        ctx,
        *_hoist(doc, m, sv, entries, cse, cse_min_nodes, support_conditions=support_conditions),
    )


def _walk_band(b: Band, ci: list, guard) -> Band:
    """The point walk of ``b`` reading ``ci``, under ``guard``."""
    return replace(b, cidx=list(ci), guard=guard)


def _index_only(e, box) -> bool:
    """Whether ``e`` reads only the band's index names."""
    return set(free_variables(e)) <= box.keys()


def _in_extent(b: Band, ci: list, shape: list[int]):
    """Whether every point of ``b`` reads ``ci`` inside ``shape``; ``None``
    when that has no build-time answer: an index not closed (a gather through
    a table that is not ``const``), or a ``where`` guard not closed that a
    point outside the extent depends on. Decided from the indices' bounds
    where they settle it (§9.1's affine breakpoints), by walking the band's
    points otherwise. An evaluation failure of that walk propagates, never
    taken for "not closed"."""
    if not ci:
        return True
    if len(ci) > len(shape):
        return None
    box = _index_box(b)
    if any(lo > hi for lo, hi in box.values()):
        return True  # no points
    if not all(_index_only(e, box) for e in ci):
        return None
    bounds = [_index_bounds(e, box) for e in ci]
    if all(x is not None for x in bounds):
        if all(1 <= bounds[d][0] and bounds[d][1] <= shape[d] for d in range(len(ci))):
            return True
        # a corner outside the extent is a point of the band unless a guard
        # may drop it
        if b.guard is None and all(x[2] for x in bounds):
            return False

    def inside(walk):
        return all(
            all(1 <= c[d] <= shape[d] for d in range(len(c))) for _, _, _, c in foreach_point(walk)
        )

    if b.guard is not None and not _index_only(b.guard, box):
        # a guard not closed cannot drop a point: only an all-inside box decides
        return True if inside(_walk_band(b, ci, None)) else None
    return inside(_walk_band(b, ci, b.guard))


def _check_rank(v: str, ci: list, shape: list[int]) -> None:
    """Refuse a read of ``v`` with more indices than its shape has
    dimensions."""
    if len(ci) > len(shape):
        raise BandError(
            f"a band reads `{v}` with {len(ci)} indices, but it has {len(shape)} dimensions"
        )


def _forcing_ghost(v: str, ok) -> BandError:
    """The forcing axis has no ghost read (§9.1): a point outside its buffer
    is refused rather than dropped."""
    why = (
        " or where that is not decidable at build time (an index or `where` guard not closed)"
        if ok is None
        else ""
    )
    return BandError(
        f"a point of a band reads forcing buffer `{v}` outside its extent{why}; "
        "a product document would drop it (esm-jacobian-spec.md §9.1)"
    )


def _needs_ghost(b: Band, v: str, ci: list, shape: list[int], wrt: str) -> bool:
    """§9.1's ghost rule for a read of column variable ``v`` at ``ci`` on axis
    ``wrt``: whether a point may read outside ``v``'s extent, so the read
    must be filtered by the in-extent conjuncts ``1 <= ci_d <= shape_d``. A
    ghost read on the forcing axis is refused."""
    _check_rank(v, ci, shape)
    ok = _in_extent(b, ci, shape)
    if ok is True:
        return False
    if wrt == "forcing":
        raise _forcing_ghost(v, ok)
    return True


def _ghost_conjuncts(b: Band, v: str, ci: list, shape: list[int], wrt: str) -> list:
    """The in-extent conjuncts ``G`` of :func:`_needs_ghost`, as
    ``(conjunct, names)`` pairs; none when every point is in extent (the
    region split then leaves the box whole)."""
    if not _needs_ghost(b, v, ci, shape, wrt):
        return []
    out = []
    for d, e in enumerate(ci):
        ns = set(free_variables(e))
        out.append((_sop("<=", 1, ser_expr(e)), ns))
        out.append((_sop("<=", ser_expr(e), shape[d]), ns))
    return out


def _point_in_extent(b: Band, v: str, ci: list, shape: list[int], wrt: str) -> bool:
    """A band with no index names has one point (none when its closed
    ``where`` fails), and §9.2 has its column indices closed: whether that
    point exists and reads ``v`` inside its extent. A ghost is dropped,
    except on the forcing axis, where it is refused. Decided from the
    literal indices."""
    _check_rank(v, ci, shape)
    if not all(not free_variables(e) for e in ci):
        raise BandError(
            f"a band with no index names reads `{v}` at an index not closed at build "
            "time (esm-jacobian-spec.md §9.2)"
        )
    if not _closed_point(b):
        return False
    ok = _in_extent(_walk_band(b, ci, None), ci, shape) is True
    if not ok and wrt == "forcing":
        raise _forcing_ghost(v, False)
    return ok


def _row_names(b: Band) -> set[str]:
    return {r for r in b.ridx if isinstance(r, str)}


def _has_names(b: Band) -> bool:
    return any(isinstance(r, str) for r in b.ridx) or bool(b.contracted)


def _where_conj(b: Band) -> list:
    return [] if b.guard is None else [(ser_expr(b.guard), set(free_variables(b.guard)))]


def _names_of(es) -> set[str]:
    return {n for e in es for n in free_variables(e)}


def _closed_point(b: Band) -> bool:
    """Whether a band with no index names has its one point: its ``where``
    guard, which §9.2 has closed, holds."""
    if b.guard is None:
        return True
    if free_variables(b.guard):
        raise BandError(
            "a band with no index names has a `where` guard not closed at build "
            "time (esm-jacobian-spec.md §9.2)"
        )
    return _eval_guard(b.guard, {})


def _rho(b: Band) -> list:
    return list(b.ridx)


def _jnames(taken: set[str], b: Band, coef, n: int) -> list[str]:
    """Fresh output-index names ``_j1 … _jn``, clear of the entry's and the
    document's names (§9.1). The document's names are only looked up, never
    copied: a per-entry copy of the document-wide set is quadratic."""
    local = _row_names(b) | {c[0] for c in b.contracted} | _names_of((coef, *b.cidx))
    if b.guard is not None:
        local |= free_variables(b.guard)
    out = []
    for d in range(n):
        nm = f"_j{d + 1}"
        while nm in taken or nm in local:
            nm += "_"
        local.add(nm)
        out.append(nm)
    return out


def _term_faq(
    b: Band, output_idx: list, outranges, conj: list, body, bodynames: set[str], ctx=None
):
    """The ``faq`` of one entry's term: ``ranges`` (the output names first,
    then the row names, then the contracted names), the ``filter``
    conjunction, and ``body`` under §9.1's ``ifelse`` guard when a reduced
    name would not occur in it."""
    ranges = {n: [lo, hi] for n, lo, hi in outranges}
    for k, r in enumerate(b.ridx):
        if isinstance(r, str):
            ranges[r] = [b.rows[k][0], b.rows[k][1]]
    for n, lo, hi in b.contracted:
        ranges[n] = [lo, hi]
    join_ranges_into(ranges, b, ctx)
    outnames = {x for x in output_idx if isinstance(x, str)}
    miss = [n for n in ranges if n not in outnames and n not in bodynames]
    expr = body
    if miss:
        phi = [c for c, ns in conj if any(n in ns for n in miss)]
        if not all(any(n in ns for _, ns in conj) for n in miss):
            raise BandError(
                f"the reduced index name(s) {miss} occur neither in the product's body "
                "nor in its filter (esm-jacobian-spec.md §9.1)"
            )
        expr = _sop("ifelse", _sand(phi), body, 0.0)
    f = {"op": "faq", "args": [], "output_idx": list(output_idx), "ranges": ranges}
    if conj:
        f["filter"] = _sand([c for c, _ in conj])
    if b.join is not None:
        f["join"] = list(b.join[0])
    f["expr"] = expr
    return f


# ── Jv (§9.2) ────────────────────────────────────────────────────────────────


def _jvp_term(
    en: JacEntry,
    coef,
    vin: str,
    ctx,
    wrt: str,
    strong: bool = False,
    *,
    partial: bool = False,
    defs=None,
):
    # `strong` in the coefficient (§9.1, guards), `partial` in the tangent
    # read (§9.1, structural support). Passing `defs` folds guards when
    # forming a node's tangent.
    b = en.band
    shape_v = ctx.shapes.get(en.v) or []

    def read():
        return _sread(vin, [ser_expr(e) for e in b.cidx])

    def leaf(x):
        body = _sop("*", ser_expr(x), read())
        if partial:
            body = _strong_zero(read(), body)
        return _strong_zero(ser_expr(x), body) if strong else body

    body = leaf(coef) if defs is None else _guard_fold(leaf, b.coef, coef, defs)
    shape_u = ctx.shapes.get(en.u) or []
    if _has_names(b):
        conj = _where_conj(b) + _ghost_conjuncts(b, en.v, b.cidx, shape_v, wrt)
        bodynames = _names_of((coef, *b.cidx)) | _row_names(b)
        out = [] if not shape_u else [r if isinstance(r, str) else 1 for r in b.ridx]
        val = _term_faq(b, out, (), conj, body, bodynames, ctx)
    else:
        # no index names: `where` and the column are closed, decided here
        if not _point_in_extent(b, en.v, b.cidx, shape_v, wrt):
            return None
        val = body
    if not shape_u:
        return val
    return {
        "op": "makearray",
        "args": [],
        "regions": [[[1, n] for n in shape_u], [[lo, hi] for lo, hi in b.rows]],
        "values": [0.0, val],
    }


# ── the equality-filter scatter (§9.3, §9.4) ─────────────────────────────────


def _int_lit(e) -> bool:
    return isinstance(e, int) and not isinstance(e, bool)


def _shift_of(e, rownames):
    """The shift ``c`` of a column index ``r + c`` (``r``, ``r + c``,
    ``c + r``, ``r - c``, ``c`` an integer literal) on a row name ``r``, as
    ``(r, c)``, or ``None``."""
    if isinstance(e, str):
        return (e, 0) if e in rownames else None
    if not (isinstance(e, ExprNode) and len(e.args) == 2):
        return None
    a, c = e.args
    if e.op == "+":
        if _int_lit(a):
            a, c = c, a
        if isinstance(a, str) and a in rownames and _int_lit(c):
            return (a, int(c))
    elif e.op == "-":
        if isinstance(a, str) and a in rownames and _int_lit(c):
            return (a, -int(c))
    return None


def _ssubst(x, sub: dict):
    """``x`` (a serialized expression) with each variable ``r`` of ``sub``
    read as ``sub[r]``; ``None`` when a name of ``sub`` is bound inside
    ``x``."""
    if isinstance(x, str):
        return sub.get(x, x)
    if isinstance(x, list):
        ys = [_ssubst(y, sub) for y in x]
        return None if any(y is None for y in ys) else ys
    if not isinstance(x, dict):
        return x
    for k in ("ranges", "output_idx"):
        if k not in x:
            continue
        if any(isinstance(n, str) and n in sub for n in x[k]):
            return None
    if x.get("var") in sub:
        return None
    y = {}
    for k, v in x.items():
        if k == "bindings":
            bs = {p: _ssubst(arg, sub) for p, arg in v.items()}
            if any(arg is None for arg in bs.values()):
                return None
            y[k] = bs
        else:
            y[k] = (
                _ssubst(v, sub)
                if k in ("args", "expr", "filter", "values", "key", "lower", "upper", "regions")
                else v
            )
        if y[k] is None and v is not None:
            return None
    return y


_SCATTER = object()


def _gather_form(b: Band, ci: list, shape_o: list, conj: list, body, bodynames: set):
    """The gather form of a scatter (§9.3): when each column index is a
    distinct row name shifted by an integer literal, or an integer literal,
    the column point ``j`` is the row point ``j - c`` (a literal pins its
    dimension), so the term is gathered at every column point, the band's
    rows renamed onto the columns, without an equality filter. ``_SCATTER``
    when it does not apply, ``None`` when the term has no point inside the
    column's extent."""
    if not shape_o or not _has_names(b) or b.guard is not None or b.join is not None:
        return _SCATTER
    # For a scalar row, the contraction itself is the gather box.
    if not b.rows:
        b = replace(
            b,
            rows=[(lo, hi) for _, lo, hi in b.contracted],
            ridx=[n for n, _, _ in b.contracted],
            contracted=[],
        )
    rown = _row_names(b)
    sh: list = []  # a shifted row name, or ("", k) at a literal k
    for e in ci:
        x = ("", int(e)) if _int_lit(e) else _shift_of(e, rown)
        if x is None or (x[0] != "" and any(r == x[0] for r, _ in sh)):
            return _SCATTER
        sh.append(x)
    box = {}
    for k, r in enumerate(b.ridx):
        if isinstance(r, str):
            box[r] = (b.rows[k][0], b.rows[k][1])
    sub = {r: _sop("-", r, c) for r, c in sh if r != "" and c != 0}
    body2 = _ssubst(body, sub) if sub else body
    conj2 = []
    for c, _ in conj:
        c2 = _ssubst(c, sub) if sub else c
        if c2 is None:
            return _SCATTER
        conj2.append(c2)
    if body2 is None:
        return _SCATTER
    outn = {r for r, _ in sh if r != ""}
    reduced = [r for r in b.ridx if isinstance(r, str) and r not in outn]
    reduced += [n for n, _, _ in b.contracted]
    for n in reduced:
        if not (n in bodynames or any(n in ns for _, ns in conj)):
            return _SCATTER
    ranges: dict = {}
    obox = []
    for d, (r, c) in enumerate(sh):
        if r == "":
            lo, hi = c, c
        else:
            lo, hi = max(1, box[r][0] + c), min(shape_o[d], box[r][1] + c)
        if lo > hi or lo < 1 or hi > shape_o[d]:
            return None
        if r != "":
            ranges[r] = [lo, hi]
        obox.append((lo, hi))
    for r in b.ridx:
        if isinstance(r, str) and r not in outn:
            ranges[r] = list(box[r])
    for n, lo, hi in b.contracted:
        ranges[n] = [lo, hi]
    f = {
        "op": "faq",
        "args": [],
        "output_idx": [1 if r == "" else r for r, _ in sh],
        "ranges": ranges,
    }
    if conj2:
        f["filter"] = _sand(conj2)
    f["expr"] = body2
    if all(obox[d] == (1, shape_o[d]) for d in range(len(shape_o))):
        return f
    return {
        "op": "makearray",
        "args": [],
        "regions": [[[1, n] for n in shape_o], [[lo, hi] for lo, hi in obox]],
        "values": [0.0, f],
    }


def _scatter_term(
    b: Band,
    coef,
    out: str,
    ci: list,
    shape_o: list[int],
    wrt: str,
    conj: list,
    body,
    bodynames: set[str],
    taken: set[str],
    ctx=None,
):
    """One entry's term landing in output variable ``out`` (shape
    ``shape_o``) at column index ``ci``: Σ over the points with ``ci == j``
    of ``body``, under the extra filter conjuncts ``conj``."""
    _check_rank(out, ci, shape_o)
    # the equality drops every ghost, but on the forcing axis a dropped
    # point is a lost gradient
    if wrt == "forcing":
        _ghost_conjuncts(b, out, ci, shape_o, wrt)
    if not _has_names(b) and not shape_o:
        return body if _closed_point(b) else None
    g = _gather_form(b, ci, shape_o, conj, body, bodynames)
    if g is not _SCATTER:
        return g
    j = _jnames(taken, b, coef, len(shape_o))
    eqs = [(_sop("==", ser_expr(e), j[d]), {*free_variables(e), j[d]}) for d, e in enumerate(ci)]
    return _term_faq(
        b,
        j,
        [(j[d], 1, shape_o[d]) for d in range(len(j))],
        _where_conj(b) + conj + eqs,
        body,
        bodynames,
        ctx,
    )


def _vjp_term_read(
    en: JacEntry,
    coef,
    lam,
    ctx,
    wrt: str,
    taken: set[str],
    strong: bool = False,
    *,
    sweep=False,
    defs=None,
):
    # One band's §9.3 term, `coef · λ[row]` scattered onto its column, with
    # the cotangent read at the row point given: an input, a node's
    # cotangent (§9.1), or a reversed adjoint sweep (§9.7). `coef` is the
    # band's hoisted coefficient, `defs` the hoisted observed's definitions.
    # `strong` in the cotangent read: a guard can make it zero, or its node
    # has no full support (§9.1); with `sweep`, the coefficient's guards are
    # folded in.
    b = en.band
    bodynames = _names_of((coef,)) | _row_names(b)

    def leaf(x):
        prod = _sop("*", ser_expr(x), copy.deepcopy(lam))
        return _strong_zero(copy.deepcopy(lam), prod) if strong else prod

    body = _guard_fold(leaf, b.coef, coef, defs) if sweep else leaf(coef)
    return _scatter_term(
        b,
        coef,
        en.v,
        b.cidx,
        ctx.shapes.get(en.v) or [],
        wrt,
        [],
        body,
        bodynames,
        taken,
        ctx=ctx,
    )


# ── the documents ────────────────────────────────────────────────────────────


def _outputs(m: dict, sv: SysView, ctx, outs: dict[str, str], term, owner: list) -> None:
    """Each output's equation: the left fold of its entries' terms (§9.1).
    ``owner`` lists ``(k, the output variable entry k lands in)``."""
    by_owner: dict[str, list[int]] = {}
    for k, o in owner:  # one pass, not one per output; entry order kept
        by_owner.setdefault(o, []).append(k)
    for c, nm in outs.items():
        terms = []
        for k in by_owner.get(c, ()):
            t = term(k)
            if t is not None:
                terms.append(t)
        _declare(m, sv, ctx, nm, c, _sfold("+", terms) if terms else None)


# ── the pass of a product document (§9.1): direct bands and nodes ───────────


@dataclass
class _ProductPass:
    """One axis's pass as a product document reads it (spec §9.1;
    products.jl ``_ProductPass``): the named-steps layout ``st`` (§4.6: the
    axis's targets and its column observed), the DIRECT bands of every state
    equation (``rows``, equation order) and of every node (``node_rows``),
    and the nodes (the column observed the states' direct bands reach) in
    node order (``nodes``, dependencies first) and reverse node order
    (``rev``, readers first). Nothing is composed: the product's tangents and
    cotangents run through the nodes instead."""

    wrt: str
    st: object
    rows: list
    nodes: list
    rev: list
    node_rows: dict

    def is_node(self, v: str) -> bool:
        return v in self.node_rows

    def band_list(self) -> list:
        """The band list (§9.1): the states' direct bands, then each node's,
        nodes in node order."""
        return list(self.rows) + [en for o in self.nodes for en in self.node_rows[o]]


@dataclass
class _RecInfo:
    ctx: object
    obs: dict
    recs: list


def _rec_info(sv: SysView) -> _RecInfo:
    from .recurrence import recurrences

    ctx = ctx_of(sv)
    obs = observed_defs(sv)
    return _RecInfo(ctx, obs, recurrences(sv, obs, ctx))


def _through_recurrence(info: _RecInfo, targets) -> bool:
    """Whether an active recurrence (§4.5) moves with ``targets``: the
    product is then the §9.7 sweeps over the extended system."""
    from .recurrence import active

    if not info.recs:
        return False
    return bool(active(info.recs, info.obs, set(targets)))


_PASS_LETTER = {"states": "u", "parameters": "p", "forcing": "f", "time": "t"}
_CLOSED_AXES = ("parameters", "forcing")


def _product_steps(sv, wrt, forcing, info):
    from .jacobian import _targets, declared_scalars
    from .steps import steps_setup

    ctx, obs, recs = info.ctx, info.obs, info.recs
    targets = _targets(sv, wrt, forcing, obs)
    rn = {r.name for r in recs}
    return steps_setup(
        sv,
        ctx,
        {k: v for k, v in obs.items() if k not in rn},
        targets,
        declared_scalars(sv, obs),
        True,
        _PASS_LETTER[wrt],
    )


def _check_product_columns(wrt, st, bands):
    from .jacobian import _check_closed_columns

    if wrt in _CLOSED_AXES:
        for en in bands:
            if en.v in st.targets:
                _check_closed_columns(en)


def _product_pass(sv: SysView, wrt: str, forcing, info: _RecInfo) -> _ProductPass:
    """Direct bands of the state equations and the observed they reach."""
    from .steps import steps_direct_row

    st = _product_steps(sv, wrt, forcing, info)
    rows: list = []
    for eq in sv.equations:
        u = lhs_state(eq)
        if u is None:
            if is_derivative(eq):
                raise BandError(
                    f"unsupported derivative LHS {eq.lhs!r} (a state's derivative "
                    "is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                )
            continue
        rows.extend(steps_direct_row(st, u, eq.rhs, st.inline, st.ctx.shapes.get(u, [])))
    node_rows = _node_closure(st, rows)
    _check_product_columns(wrt, st, rows + [x for es in node_rows.values() for x in es])
    nodes, rev = _node_orders(node_rows)
    return _ProductPass(wrt, st, rows, nodes, rev, node_rows)


def _node_closure(st, bands, extra=()) -> dict:
    """The nodes ``bands`` reach (their column observed, ``extra`` too) and
    every node those nodes' direct bands reach, each with its direct bands."""
    from .steps import steps_direct

    out: dict = {}
    work = [x for x in extra if x in st.cols]
    work += [en.v for en in bands if en.v in st.cols]
    while work:
        o = work.pop()
        if o in out:
            continue
        es = steps_direct(st, o)
        out[o] = es
        work += [en.v for en in es if en.v in st.cols and en.v not in out]
    return out


def _node_orders(node_rows: dict):
    """The node order and the reverse node order (§9.1): repeatedly the
    code-point least node whose dependencies (the nodes its direct bands
    read) are all placed, resp. whose readers (the nodes with a direct band
    onto it) are. A cycle through observed is refused."""
    deps = {o: {en.v for en in es if en.v in node_rows} for o, es in node_rows.items()}
    readers: dict = {o: set() for o in node_rows}
    for o, ds in deps.items():
        for d in ds:
            readers[d].add(o)
    return _kahn(deps, readers), _kahn(readers, deps)


def _kahn(before: dict, after: dict) -> list:
    left = {o: len(ds) for o, ds in before.items()}
    ready = sorted(o for o, n in left.items() if n == 0)
    out = []
    while ready:
        o = ready.pop(0)
        out.append(o)
        for r in after[o]:
            left[r] -= 1
            if left[r] == 0:
                bisect.insort(ready, r)
    if len(out) < len(left):
        bad = min(o for o, n in left.items() if n > 0)
        raise BandError(f"cyclic observed definition through `{bad}`")
    return out


def _node_reach(pp: _ProductPass, seeds, down: bool) -> set:
    """The nodes ``seeds`` reach through the direct bands of the pass,
    themselves included: along the nodes each one reads (``down``), or along
    its readers."""
    nxt: dict = {}
    for o, es in pp.node_rows.items():
        for en in es:
            if not pp.is_node(en.v):
                continue
            if down:
                nxt.setdefault(o, []).append(en.v)
            else:
                nxt.setdefault(en.v, []).append(o)
    out: set = set()
    work = list(seeds)
    while work:
        o = work.pop()
        if o in out:
            continue
        out.add(o)
        work += nxt.get(o, [])
    return out


def _strong_zero(x, body):
    """A guard's zero is strong (§9.1, guards): ``ifelse(x == 0, 0, body)``,
    so ``body`` (a product with factor ``x``) is zero where ``x`` is,
    whatever its other factor: the guard of a coefficient (§4.5, the
    composition, step 3) also holds over a node's tangent or cotangent that
    is not finite there."""
    return _sop("ifelse", _sop("==", x, 0.0), 0.0, body)


def _strong_gather(pp: _ProductPass, en) -> bool:
    """Whether a band's coefficient holds a guard (§4.5, step 3) and its
    column is a node: its tangent term is strong in the coefficient (§9.1)."""
    from .steps import _holds_guard

    return pp.is_node(en.v) and _holds_guard(en.band.coef)


def _guarded_nodes(lst, rev) -> set:
    """The nodes whose cotangent a guard can make zero (§9.1): those a band
    with a guard lands on, or a band read from such a node, in reverse node
    order. The terms read from their cotangent are strong in it."""
    from .steps import _holds_guard

    bycol: dict = {}
    for en in lst:
        bycol.setdefault(en.v, []).append(en)
    out: set = set()
    for o in rev:
        if any(_holds_guard(en.band.coef) or en.u in out for en in bycol.get(o, [])):
            out.add(o)
    return out


# Structural support (§9.1): a product term whose path has no structural
# connection is exactly zero, whatever its other factors. A cell of a node's
# tangent or cotangent that no path reaches holds an exact zero, so a read of
# a node without full support is tested on the value it reads (strong in the
# read, `_strong_zero`); a coefficient's inactive branch is folded into the
# term (`_guard_fold`).


def _coefficient_support(coef, h=None, defs=None):
    # `h` is `coef` as the document writes it (its hoisted form, §9.1): the
    # same tree with repeated subtrees read from the hoisted observed whose
    # definitions are `defs`. Each condition is taken from it, so a test
    # reads a hoisted condition rather than repeating it.
    mask = _coefficient_support_expr(coef, coef if h is None else h, defs or {})
    return None if mask is None else _serialize_coefficient_support(mask)


def _coefficient_support_expr(coef, h, defs):
    from .steps import _holds_guard

    if isinstance(coef, (int, float)) and coef == 0:
        return 0.0
    if not _holds_guard(coef):
        return None
    h = _hoisted_form(coef, h, defs)

    def sup(c, hc):
        return _coefficient_support_expr(c, hc, defs)

    if coef.op == "ifelse":
        yes, no = map(sup, coef.args[1:], h.args[1:])
        if yes is None and no is None:
            return None
        return op("ifelse", h.args[0], 1.0 if yes is None else yes, 1.0 if no is None else no)
    if coef.op == "*":
        ms = [m for m in map(sup, coef.args, h.args) if m is not None]
        return reduce(lambda a, b: op("*", a, b), ms) if ms else None
    if coef.op in ("+", "-"):
        ms = list(map(sup, coef.args, h.args))
        return None if any(m is None for m in ms) else reduce(lambda a, b: op("+", a, b), ms)
    return sup(coef.args[0], h.args[0])


def _serialize_coefficient_support(mask):
    # Keep the mask's generated 0.0 and 1.0 literals as floats.
    if not isinstance(mask, ExprNode):
        return mask
    if mask.op == "ifelse":
        cond, yes, no = mask.args
        return _sop(
            "ifelse",
            ser_expr(cond),
            _serialize_coefficient_support(yes),
            _serialize_coefficient_support(no),
        )
    return _sop(mask.op, *map(_serialize_coefficient_support, mask.args))


def _support_conditions(mask):
    if isinstance(mask, ExprNode):
        if mask.op == "ifelse":
            yield mask.args[0]
        else:
            for a in mask.args:
                yield from _support_conditions(a)


def _guard_fold(leaf, coef, h, defs=None):
    """A term ``leaf(h)`` (the product of a band's hoisted coefficient ``h``
    and the reads it scales) with the coefficient's guards folded in (§9.1):
    each guard's condition, read from ``h``, selects the term with the guard
    replaced by its branch, and an inactive literal-zero branch is the
    literal zero. Where ``h`` reads the guard from a hoisted observed, the
    conditions are read from its definition (``_hoisted_form``) and each live
    branch is ``leaf(h)``, which has the branch's value there. An ``ifelse``
    with two live branches, and a sum whose every term holds a guard, are
    tested once on the coefficient's support instead (``ifelse(s > 0,
    leaf(h), 0)``, ``_coefficient_support``)."""
    from .steps import _holds_guard

    defs = defs or {}
    if is_zero(coef):
        return 0.0
    if not _holds_guard(coef):
        return leaf(h)
    if not (isinstance(h, ExprNode) and h.op == coef.op and len(h.args) == len(coef.args)):
        return _guard_fold(lambda _: leaf(h), coef, _hoisted_form(coef, h, defs), defs)
    if coef.op in ("+", "-"):
        return _support_gate(leaf, coef, h, defs)
    if coef.op == "ifelse" and not is_zero(coef.args[1]) and not is_zero(coef.args[2]):
        # both branches live: one test of the term rather than a copy in each
        return _support_gate(leaf, coef, h, defs)
    if coef.op == "ifelse":
        return _sop(
            "ifelse",
            ser_expr(h.args[0]),
            _guard_fold(leaf, coef.args[1], h.args[1], defs),
            _guard_fold(leaf, coef.args[2], h.args[2], defs),
        )
    if coef.op == "*":
        if any(is_zero(a) for a in coef.args):
            return 0.0
        return _fold_factors(leaf, coef, list(h.args), defs, 0)
    if coef.op == "/":
        return _guard_fold(
            lambda x: leaf(ExprNode(op="/", args=[x, h.args[1]])), coef.args[0], h.args[0], defs
        )
    return _guard_fold(lambda x: leaf(ExprNode(op=h.op, args=[x])), coef.args[0], h.args[0], defs)


def _support_gate(leaf, coef, h, defs):
    """``leaf(h)`` where the coefficient has structural support, else zero."""
    sup = _coefficient_support(coef, h, defs)
    if sup is None:
        return leaf(h)
    return _sop("ifelse", _sop(">", sup, 0.0), leaf(h), 0.0)


def _fold_factors(leaf, coef, hargs, defs, j):
    """The product of ``hargs`` with the guards of factors ``j`` onward
    folded in."""
    from .steps import _holds_guard

    k = next((i for i in range(j, len(coef.args)) if _holds_guard(coef.args[i])), None)
    if k is None:
        return leaf(ExprNode(op="*", args=list(hargs)))

    def branch(x):
        a = list(hargs)
        a[k] = x
        return _fold_factors(leaf, coef, a, defs, k + 1)

    return _guard_fold(branch, coef.args[k], hargs[k], defs)


def _hoisted_form(coef, h, defs):
    # `h` where it has the shape of `coef`'s node; where `coef`'s node was
    # hoisted whole, the definition `h` reads, in turn; else `coef`.
    while not (isinstance(h, ExprNode) and h.op == coef.op and len(h.args) == len(coef.args)):
        if isinstance(h, str):
            name = h
        elif isinstance(h, ExprNode) and h.op == "index" and h.args and isinstance(h.args[0], str):
            name = h.args[0]
        else:
            return coef
        if name not in defs:
            return coef
        h = defs[name]
    return h


def _unguarded_box(b):
    return (
        b.guard is None
        and b.join is None
        and all(lo <= hi for lo, hi in b.rows)
        and all(lo <= hi for _, lo, hi in b.contracted)
    )


def _column_inside(b, ci, shape):
    if len(ci) != len(shape):
        return False
    box = _index_box(b)
    for e, n in zip(ci, shape, strict=True):
        bound = _index_bounds(e, box)
        if bound is None or bound[0] < 1 or bound[1] > n:
            return False
    return True


def _covers_rows(b, shape):
    return (
        _unguarded_box(b)
        and len(b.rows) == len(shape)
        and all(tuple(box) == (1, n) for box, n in zip(b.rows, shape, strict=True))
    )


def _covers_column(b, ci, shape):
    if not _unguarded_box(b) or len(ci) != len(shape):
        return False
    names, box = _row_names(b), _index_box(b)
    used = set()
    for e, n in zip(ci, shape, strict=True):
        if _int_lit(e) and e == n == 1:
            continue
        shift = _shift_of(e, names)
        if shift is None or shift[0] in used:
            return False
        r, c = shift
        used.add(r)
        lo, hi = box[r]
        if lo + c > 1 or n > hi + c:
            return False
    return True


def _tangent_partial(lst, nodes, byrow, ctx) -> set:
    """The nodes whose tangent can have a cell with no support path, in
    ``nodes`` order. A single fully covering band, unguarded and read from an
    input or a node with full support, proves full support for the node,
    regardless of the other bands."""
    from .steps import _holds_guard

    partial: set = set()
    for o in nodes:

        def full(k, o=o):
            en = lst[k]
            return (
                en.v not in partial
                and not _holds_guard(en.band.coef)
                and _covers_rows(en.band, ctx.shapes.get(o, []))
                and _column_inside(en.band, en.band.cidx, ctx.shapes.get(en.v, []))
            )

        if not any(full(k) for k in byrow.get(o, ())):
            partial.add(o)
    return partial


def _cotangent_partial(lst, nodes, bycol, ctx) -> set:
    """The same for a cotangent, over ``nodes`` in reverse node order."""
    from .steps import _holds_guard

    partial: set = set()
    for o in nodes:
        if not any(
            lst[k].u not in partial
            and not _holds_guard(lst[k].band.coef)
            and _covers_column(lst[k].band, lst[k].band.cidx, ctx.shapes.get(o, []))
            for k in bycol.get(o, ())
        ):
            partial.add(o)
    return partial


def _node(doc: dict, m: dict, sv: SysView, ctx, name: str, o: str, rhs) -> None:
    """Declare a node's tangent or cotangent (§9.1): an observed ``{"type":
    "unknown"}`` with the observed's declared shape when it has one, else,
    when its extents (read off its definition) are not scalar, the
    ``jcax<size>`` axis index sets of those extents (added to the document's
    index sets as the hoisted observed's are), defined by a bare-LHS
    equation."""
    d: dict = {"type": "unknown"}
    var = sv.variables.get(o)
    shp = None if var is None else getattr(var, "shape", None)
    if shp:
        d["shape"] = list(shp)
    else:
        # no declared shape: its extents, when not scalar, as the `jcax<size>`
        # axis index sets (§8.1's naming rule)
        ext = ctx.shapes.get(o) or []
        if ext:
            from .emit import _axis_name

            doc.setdefault("index_sets", {})
            d["shape"] = [_axis_name(doc, n) for n in ext]
    m["variables"][name] = d
    m["equations"].append({"lhs": name, "rhs": rhs})


def _gather_sum(lst, coefs, ks, dir, axis, ctx, like: str, strong, partial, defs):
    """A tangent ``Σ a_k · dir[col_k]`` over a row's bands ``ks`` (indices
    into ``lst``, coefficients ``coefs``), written as §9.2 writes an output:
    ``dir(en)`` the name a column reads (an input or a node's tangent),
    ``axis(en)`` its ghost rule."""
    terms = []
    for k in ks:
        en = lst[k]
        t = _jvp_term(
            en,
            coefs[k],
            dir(en),
            ctx,
            axis(en),
            strong(en),
            partial=en.v in partial,
            defs=defs,
        )
        if t is not None:
            terms.append(t)
    return _sfold("+", terms) if terms else _zeros(ctx, like)


def _scatter_sum(terms: list, ctx, like: str):
    return _sfold("+", terms) if terms else _zeros(ctx, like)


def _jvp_document(
    sv: SysView, pp: _ProductPass, forcing, cse: bool = True, cse_min_nodes: int = 12
):
    """The §9.2 document over a pass without an active recurrence."""
    wrt = pp.wrt
    lst = pp.band_list()
    byrow: dict = {}
    for k, en in enumerate(lst):
        byrow.setdefault(en.u, []).append(k)

    def axis(en):
        return "states" if pp.is_node(en.v) else wrt

    # Folding can reuse the coefficient's condition in the same term (§9.1).
    doc, m, ctx, coefs, defs = _product_base(
        sv,
        "JvpEval",
        lst,
        cse,
        cse_min_nodes,
        ctx=pp.st.ctx,
        intermediates=False,
        support_entries=[],
    )
    taken = _doc_names(doc)
    vin = {c: _fresh(taken, f"_v_{c}") for c in _column_vars(sv, wrt, forcing)}
    vdot = {o: _fresh(taken, f"_vdot_{o}") for o in pp.nodes}
    out = {r: _fresh(taken, f"_jvp_{r}") for r in view_states(sv)}
    for c, nm in vin.items():
        _declare(m, sv, ctx, nm, c, None)

    def dir(en):
        return vdot[en.v] if pp.is_node(en.v) else vin[en.v]

    def strong(en):
        return _strong_gather(pp, en)

    partial = _tangent_partial(lst, pp.nodes, byrow, ctx)
    for o in pp.nodes:
        gs = _gather_sum(lst, coefs, byrow.get(o, []), dir, axis, ctx, o, strong, partial, defs)
        _node(doc, m, sv, ctx, vdot[o], o, gs)

    def term(k):
        en = lst[k]
        return _jvp_term(
            en,
            coefs[k],
            dir(en),
            ctx,
            axis(en),
            strong(en),
            partial=en.v in partial,
        )

    _outputs(
        m,
        sv,
        ctx,
        out,
        term,
        [(k, lst[k].u) for k in range(len(pp.rows))],
    )
    return _finish_derived(doc, sv, "JvpEval"), {"model": "JvpEval", "v": vin, "jvp": out}


def _vjp_document(
    sv: SysView, pp: _ProductPass, forcing, cse: bool = True, cse_min_nodes: int = 12
):
    """The §9.3 document over a pass without an active recurrence: the
    reverse sweep through the observed graph."""
    wrt = pp.wrt
    lst = pp.band_list()
    doc, m, ctx, coefs, defs = _product_base(
        sv, "VjpEval", lst, cse, cse_min_nodes, ctx=pp.st.ctx, intermediates=False
    )
    taken = _doc_names(doc)
    lam = {r: _fresh(taken, f"_lam_{r}") for r in view_states(sv)}
    vbar = {o: _fresh(taken, f"_vbar_{o}") for o in pp.rev}
    out = {c: _fresh(taken, f"_vjp_{c}") for c in _column_vars(sv, wrt, forcing)}
    for r, nm in lam.items():
        _declare(m, sv, ctx, nm, r, None)

    def cot(en):
        return _sread(vbar[en.u] if pp.is_node(en.u) else lam[en.u], _rho(en.band))

    gn = _guarded_nodes(lst, pp.rev)

    bycol: dict = {}
    for k, en in enumerate(lst):
        bycol.setdefault(en.v, []).append(k)
    partial = _cotangent_partial(lst, pp.rev, bycol, ctx)

    def term(k, a):
        en = lst[k]
        return _vjp_term_read(
            en,
            coefs[k],
            cot(en),
            ctx,
            a,
            taken,
            en.u in gn or en.u in partial,
            sweep=True,
            defs=defs,
        )

    for o in pp.rev:
        terms = []
        for k in bycol.get(o, []):
            t = term(k, "states")
            if t is not None:
                terms.append(t)
        _node(doc, m, sv, ctx, vbar[o], o, _scatter_sum(terms, ctx, o))
    _outputs(
        m,
        sv,
        ctx,
        out,
        lambda k: term(k, wrt),
        [(k, en.v) for k, en in enumerate(lst) if not pp.is_node(en.v)],
    )
    return _finish_derived(doc, sv, "VjpEval"), {"model": "VjpEval", "lam": lam, "vjp": out}


# ── second order (§9.4) by forward-over-reverse through the nodes ───────────


def _second_direct(st2, a2, list1: list, ctx) -> list:
    """The second-order bands of a pair (§9.4): for each band of the first
    pass's band list, in order, the bands of its coefficient with respect to
    every column of the second pass it reads (a target or a column observed
    of that pass, in code-point order), nothing composed. The second pass's
    column observed a column index needs are inlined into the coefficient
    first."""
    from .bands import merge_bands, normalize_band
    from .inline import inline_observed
    from .second_order import _check_closed_col2, _coef_bands

    out: list = []
    for en in list1:
        b = en.band
        n = len(b.cidx)
        coef = b.coef
        if st2.inline:
            coef = inline_observed(
                b.coef, st2.inline, [None], ctx.shapes, st2.obs, st2.scalars, ctx.axes
            )
        b0 = b if coef is b.coef else replace(b, coef=coef)
        for x in sorted(v for v in free_variables(coef) if v in st2.targets or v in st2.cols):
            for y in merge_bands(_coef_bands(b0, x, ctx)):
                out.append(JacEntry2(en.u, en.v, x, normalize_band(y), n))
    if a2 in _CLOSED_AXES:
        for en in out:
            if en.w in st2.targets:
                _check_closed_col2(en)
    return out


def _hvp_reverse(
    sv: SysView,
    info: _RecInfo,
    wrt: tuple[str, str],
    forcing,
    stages: int,
    form: str,
    model: str,
    cse: bool,
    cse_min: int,
):
    """The §9.4 contraction without an active recurrence: per stage, the
    tangent of the stage vector and the cotangent of the stage cotangent
    through the first pass's nodes; the second-order bands contracted with
    them, scattered by their second column (the first, symmetric) onto an
    output or the second-order cotangent ``_hbar_<o>`` of a second-pass
    node, which that pass's direct bands carry back to its columns."""
    a1, a2 = wrt
    p1 = _product_pass(sv, a1, forcing, info)
    st2 = p1.st if a2 == a1 else _product_steps(sv, a2, forcing, info)
    ctx = replace(p1.st.ctx, shapes={**p1.st.ctx.shapes, **st2.ctx.shapes})
    list1 = p1.band_list()
    e2 = _second_direct(st2, a2, list1, ctx)
    sym = form == "symmetric"

    # the column each second-order band scatters by, and the one it gathers
    def scat(en):
        return en.v if sym else en.w

    def gath(en):
        return en.w if sym else en.v

    # the second pass's nodes: those a second-order band scatters onto, and
    # every node their direct bands reach in that pass
    seeds = sorted({scat(en) for en in e2 if scat(en) in st2.cols})
    rows2 = _node_closure(st2, [], seeds)
    _check_product_columns(a2, st2, (en for es in rows2.values() for en in es))
    _, rev2 = _node_orders(rows2)
    if sym:
        for en in e2:
            if en.w in p1.st.cols and not p1.is_node(en.w):
                raise BandError(
                    f"second-order band of `{en.u}` reads observed `{en.w}`, which no "
                    "first-order band reaches (esm-jacobian-spec.md §9.4)"
                )
    # Only the tangents and cotangents the contraction reads (§9.4): the
    # first-pass nodes a second-order band gathers, with every node they
    # depend on, and the nodes that are a second-order band's row, with every
    # node that reads them.
    tanset = _node_reach(p1, [gath(en) for en in e2 if p1.is_node(gath(en))], True)
    cotset = _node_reach(p1, [en.u for en in e2 if p1.is_node(en.u)], False)
    tnodes = [o for o in p1.nodes if o in tanset]
    cnodes = [o for o in p1.rev if o in cotset]
    # the first list's bands they read: a tangent's own, and those onto a
    # cotangent's node
    sel = [en for en in list1 if en.u in tanset or en.v in cotset]
    pos = {id(en): k for k, en in enumerate(sel)}
    # the back bands; when the passes are one, a node's bands are the first
    # pass's, and those already listed are read from the first list
    back_src: list = []
    for o in rev2:
        back_src.extend(p1.node_rows[o] if a2 == a1 and p1.is_node(o) else rows2[o])
    list2 = [en for en in back_src if id(en) not in pos]
    n2, ns = len(e2), len(sel)
    doc, m, _, coefs, defs = _product_base(
        sv,
        model,
        [JacEntry(en.u, en.v, en.band) for en in e2] + sel + list2,
        cse,
        cse_min,
        ctx=ctx,
        intermediates=False,
    )
    c2s = coefs[:n2]
    c1s = coefs[n2 : n2 + ns]
    back: list = []
    k2 = n2 + ns
    for en in back_src:
        if id(en) in pos:
            back.append((en, c1s[pos[id(en)]]))
        else:
            back.append((en, coefs[k2]))
            k2 += 1
    taken = _doc_names(doc)
    states = view_states(sv)
    cols1 = ["t"] if a1 == "time" else states
    mu: list[dict[str, str]] = []
    w: list[dict[str, str]] = []
    for i in range(1, stages + 1):
        mu.append({r: _fresh(taken, f"_mu{i}_{r}") for r in states})
        w.append({c: _fresh(taken, f"_w{i}_{c}") for c in cols1})
    vdot: list[dict[str, str]] = []
    vbar: list[dict[str, str]] = []
    for i in range(1, stages + 1):
        vdot.append({o: _fresh(taken, f"_vdot{i}_{o}") for o in tnodes})
        vbar.append({o: _fresh(taken, f"_vbar{i}_{o}") for o in cnodes})
    hbar = {o: _fresh(taken, f"_hbar_{o}") for o in rev2}
    cols2 = states if sym else _column_vars(sv, a2, forcing)
    out = {c: _fresh(taken, f"_hvp_{c}") for c in cols2}
    for i in range(stages):
        for r, nm in mu[i].items():
            _declare(m, sv, ctx, nm, r, None)
        for c, nm in w[i].items():
            _declare(m, sv, ctx, nm, c, None)
    byrow: dict = {}
    bycol: dict = {}
    for k, en in enumerate(sel):
        byrow.setdefault(en.u, []).append(k)
        bycol.setdefault(en.v, []).append(k)
    node1 = p1.is_node

    def strong1(en):
        return _strong_gather(p1, en)

    def axis(en):
        return "states" if node1(en.v) else a1

    g1 = _guarded_nodes(sel, cnodes)
    from .steps import _holds_guard

    def node2(v):
        return v in rows2

    at2: dict[str, list[int]] = {}
    atback: dict[str, list[int]] = {}
    for k, en in enumerate(e2):
        at2.setdefault(scat(en), []).append(k)
    for k, (en, _) in enumerate(back):
        atback.setdefault(en.v, []).append(k)
    # Structural support (§9.1): the nodes that can have a cell no path
    # reaches, whose reads are strong
    tpartial = _tangent_partial(sel, tnodes, byrow, ctx)
    cpartial = _cotangent_partial(sel, cnodes, bycol, ctx)
    hpartial: set = set()
    for o in rev2:
        shape = ctx.shapes.get(o, [])

        def full2(k, shape=shape):
            en = e2[k]
            v = gath(en)
            ci, sci = (en.col2_idx, en.col_idx) if sym else (en.col_idx, en.col2_idx)
            return (
                en.u not in cpartial
                and v not in tpartial
                and not _holds_guard(en.band.coef)
                and _column_inside(en.band, ci, ctx.shapes.get(v, []))
                and _covers_column(en.band, sci, shape)
            )

        def fullback(k, shape=shape):
            en = back[k][0]
            return (
                en.u not in hpartial
                and not _holds_guard(en.band.coef)
                and _covers_column(en.band, en.band.cidx, shape)
            )

        if not any(full2(k) for k in at2.get(o, ())) and not any(
            fullback(k) for k in atback.get(o, ())
        ):
            hpartial.add(o)
    for i in range(stages):

        def dir(en, i=i):
            return vdot[i][en.v] if node1(en.v) else w[i][en.v]

        for o in tnodes:
            gs = _gather_sum(sel, c1s, byrow.get(o, []), dir, axis, ctx, o, strong1, tpartial, defs)
            _node(doc, m, sv, ctx, vdot[i][o], o, gs)
        for o in cnodes:
            terms = []
            for k in bycol.get(o, []):
                en = sel[k]
                cr = _sread(vbar[i][en.u] if node1(en.u) else mu[i][en.u], _rho(en.band))
                t = _vjp_term_read(
                    en,
                    c1s[k],
                    cr,
                    ctx,
                    "states",
                    taken,
                    en.u in g1 or en.u in cpartial,
                    sweep=True,
                    defs=defs,
                )
                if t is not None:
                    terms.append(t)
            _node(doc, m, sv, ctx, vbar[i][o], o, _scatter_sum(terms, ctx, o))

    def cot(i, en):
        return _sread(vbar[i][en.u] if node1(en.u) else mu[i][en.u], _rho(en.band))

    def dirr(i, v, ci):
        return _sread(vdot[i][v] if node1(v) else w[i][v], [ser_expr(e) for e in ci])

    # guards (§9.1): a second-order coefficient with a guard is strong over
    # a node's tangent it multiplies, and a cotangent a guard can make zero
    # is strong over the rest of its product
    def sz(c2, z1, x, body):
        if z1:
            body = _strong_zero(ser_expr(c2), body)
        return body if x is None else _strong_zero(x, body)

    def zc(en, v):
        return _holds_guard(en.band.coef) and node1(v)

    def dz(i, v, ci, p):
        # strong in a read of a node without full support (§9.1)
        return _strong_zero(dirr(i, v, ci), p) if v in tpartial else p

    def stage_p(i, en, ci, cz):
        p = dz(i, en.v, ci, _sop("*", cot(i, en), dirr(i, en.v, ci)))
        return _strong_zero(cot(i, en), p) if cz else p

    def term2(k):
        en = e2[k]
        b = en.band
        coef = c2s[k]
        ci, c2 = en.col_idx, en.col2_idx
        outv, sci = (en.v, ci) if sym else (en.w, c2)
        inv, gci = (en.w, c2) if sym else (en.v, ci)
        ga = "states" if sym or node1(inv) else a1
        sa = "states" if sym or node2(outv) else a2
        shape1 = ctx.shapes.get(inv) or []
        if _has_names(b):
            g = _ghost_conjuncts(b, inv, gci, shape1, ga)
        elif _point_in_extent(b, inv, gci, shape1, ga):
            g = []
        else:
            return None
        bodynames = _names_of((coef, *ci, *c2)) | _row_names(b)
        gz = en.u in g1
        cz = gz or en.u in cpartial

        # the term with second-order coefficient `x`; the coefficient's
        # guards are folded in (§9.1)
        def leaf(x):
            if sym:
                return _sfold(
                    "+",
                    [
                        sz(
                            x,
                            zc(en, en.w),
                            cot(i, en) if cz else None,
                            dz(i, en.w, c2, _sop("*", cot(i, en), ser_expr(x), dirr(i, en.w, c2))),
                        )
                        for i in range(stages)
                    ],
                )
            mm = _sfold("+", [stage_p(i, en, ci, cz) for i in range(stages)])
            mz = cz or en.v in tpartial
            return sz(
                x,
                zc(en, en.v),
                copy.deepcopy(mm) if mz else None,
                _sop("*", ser_expr(x), mm),
            )

        body = _guard_fold(leaf, b.coef, coef, defs)
        return _scatter_term(
            b,
            coef,
            outv,
            sci,
            ctx.shapes.get(outv) or [],
            sa,
            g,
            body,
            bodynames,
            taken,
            ctx=ctx,
        )

    # the second-pass nodes whose second-order cotangent a guard can make
    # zero: a second-order band with a guard or read from a cotangent a guard
    # can make zero lands on it, or a back band with a guard or read from such
    # a node; the back terms read from it are strong in it
    g2: set = set()
    for o in rev2:
        hit = any(_holds_guard(e2[k].band.coef) or e2[k].u in g1 for k in at2.get(o, ())) or any(
            _holds_guard(back[k][0].band.coef) or back[k][0].u in g2 for k in atback.get(o, ())
        )
        if hit:
            g2.add(o)

    def back_term(k, a):
        en, c = back[k]
        idx = _rho(en.band)
        return _vjp_term_read(
            en,
            c,
            _sread(hbar[en.u], idx),
            ctx,
            a,
            taken,
            en.u in g2 or en.u in hpartial,
            sweep=True,
            defs=defs,
        )

    for o in rev2:
        i2, ib = at2.get(o, []), atback.get(o, [])
        terms = []
        for k in i2:
            t = term2(k)
            if t is not None:
                terms.append(t)
        for k in ib:
            t = back_term(k, "states")
            if t is not None:
                terms.append(t)
        _node(doc, m, sv, ctx, hbar[o], o, _scatter_sum(terms, ctx, o))
    owner = [(k, scat(e2[k])) for k in range(n2) if not node2(scat(e2[k]))]
    owner += [(n2 + k, en.v) for k, (en, _) in enumerate(back) if not node2(en.v)]
    a_out = "states" if sym else a2
    _outputs(m, sv, ctx, out, lambda k: term2(k) if k < n2 else back_term(k - n2, a_out), owner)
    return _finish_derived(doc, sv, model), {"model": model, "mu": mu, "w": w, "hvp": out}


def _check_hvp_args(a1: str, a2: str, form: str, stages: int) -> None:
    if form not in ("contract", "symmetric"):
        raise ValueError(f"form must be 'contract' or 'symmetric', got {form!r}")
    if form == "symmetric" and (a1, a2) != ("states", "states"):
        raise ValueError(f"form='symmetric' needs a ('states', 'states') pair, got ({a1}, {a2})")
    if stages < 1:
        raise ValueError(f"a contraction needs at least one stage, got {stages}")


def _hvp_document(
    sv: SysView,
    entries: list[JacEntry2],
    wrt: tuple[str, str],
    forcing,
    stages: int,
    form: str = "contract",
    cse: bool = True,
    cse_min_nodes: int = 12,
    memo=None,
):
    """The §4.4 contraction through an active recurrence (§9.7): the sweeps
    over the extended systems of the pair."""
    a1, a2 = wrt
    _check_hvp_args(a1, a2, form, stages)
    model = "HvpEval" if form == "contract" else "HvpEvalSymmetric"
    pe = _pair_extended(sv, a1, a2, forcing, memo)
    if pe is None:
        raise ValueError("no active recurrence: the contraction is `_hvp_reverse`'s")
    return _hvp_sweeps(sv, entries, pe, (a1, a2), forcing, stages, form, model, cse, cse_min_nodes)


# ── recurrences: tangent and adjoint sweeps (§9.7) ───────────────────────────


def _first_pass(sv: SysView, wrt: str, forcing):
    # The extended system of axis `wrt` (spec §4.5): with an active
    # recurrence the document is the §9.7 sweeps over it, never the
    # materialized bands (the sweeps need no transfer recurrence); without
    # one its `rows` are `jacobian_bands`'s list.
    from .jacobian import _extended_pass
    from .system import observed_defs

    return _extended_pass(sv, ctx_of(sv), observed_defs(sv), wrt, forcing, [], companions=True)


def _pair_extended(sv: SysView, a1: str, a2: str, forcing, memo=None):
    # The two extended systems of a pair with an active recurrence: the first
    # axis's (seeded with the second axis's targets, as `jacobian_bands2`
    # differentiates it — `memo` shares that pass) and the second axis's
    # (its recurrence rows carry the adjoint back to the second axis's
    # columns), both over the recurrences that move with either axis. None
    # without one.
    from .jacobian import _targets
    from .recurrence import recurrences
    from .system import observed_defs

    ctx = ctx_of(sv)
    obs = observed_defs(sv)
    if not recurrences(sv, obs, ctx):
        return None
    memo = memo or _FirstOrder()
    t1 = _targets(sv, a1, forcing, obs)
    t2 = _targets(sv, a2, forcing, obs)
    e1 = memo.ext(sv, a1, a2, forcing, seed=t2)
    if not e1.recurrences:
        return None
    e2 = e1 if a1 == a2 else memo.ext(sv, a2, a1, forcing, seed=t1)
    return e1, e2


def _ghost_exprs(b: Band, v: str, ci: list, ci_sub: list, shape: list[int], wrt: str) -> list:
    # §9.1's ghost rule for a read of `v` at `ci` from band `b`, as expression
    # conjuncts over the substituted indices (the forcing axis refuses).
    from .expr_helpers import op

    if not _needs_ghost(b, v, ci, shape, wrt):
        return []
    out = []
    for e, n in zip(ci_sub, shape, strict=False):
        out.append(op(">=", e, 1))
        out.append(op("<=", e, n))
    return out


def _observe(m: dict, sv: SysView, name: str, like: str, rhs) -> None:
    # Declare an intermediate of the product document (§9.7): an observed
    # unknown shaped like recurrence `like`, defined by `name ~ rhs`.
    m["variables"][name] = {
        "type": "unknown",
        "shape": [str(x) for x in (sv.variables[like].shape or [])],
    }
    m["equations"].append({"lhs": name, "rhs": rhs})


def _tangent(rec, rows: list, coefs: list, target: str, dir: dict, sweeps: dict, ctx, wrt: str):
    # The forward sweep variable of `rec` (`target`): its own bands among
    # `rows` (with their hoisted coefficients), reading a target column
    # through `dir` and another recurrence's sweep through `sweeps`.
    from .recurrence import _index, forward_sweep

    own = []
    cols = []
    for en, c in zip(rows, coefs, strict=True):
        if en.u == rec.name:
            own.append(replace(en.band, coef=c))
            cols.append(en.v)

    def col(b: Band, c: str, ci: list):
        shape = ctx.shapes.get(c) or []
        if c in sweeps:
            nm, w = sweeps[c], "states"
        else:
            nm, w = dir[c], wrt
        return _index(nm, ci), _ghost_exprs(b, c, b.cidx, ci, shape, w)

    return ser_expr(forward_sweep(rec, own, cols, target, col, 0.0))


def _adjoint(rec, rows: list, coefs: list, target: str, src: str):
    # The adjoint sweep variable of `rec` (`target`, reversed axis) fed by
    # the cotangent source `src`: `rec`'s self bands among `rows`.
    from .recurrence import adjoint_sweep, reversed_read

    own = [
        replace(en.band, coef=c)
        for en, c in zip(rows, coefs, strict=True)
        if en.u == rec.name and en.v == rec.name
    ]
    src_read = reversed_read(rec, src, list(rec.frame))
    return ser_expr(adjoint_sweep(rec, own, target, src_read, 0.0))


def _cot_read(b: Band, u: str, plain: dict, rev: dict, ext):
    # A cotangent read at the row point of `b`: a plain input (a state row)
    # or a reversed adjoint sweep (a recurrence row).
    from .recurrence import reversed_read

    rec = ext.recurrence(u)
    if rec is not None and u in rev:
        return ser_expr(reversed_read(rec, rev[u], list(b.ridx)))
    return _sread(plain[u], _rho(b))


def _cot_source(v: str, entries: list, coefs: list, lam: dict, rev: dict, ext, ctx, taken):
    # The cotangent source of recurrence `v`: Σ over the bands reading `v`
    # (other than `v`'s own) of `coef · λ[row]`, scattered onto `v`'s cells
    # (an equality-filter scatter, §9.3); zero when none reads it.
    terms = []
    for en, c in zip(entries, coefs, strict=True):
        if en.v != v or en.u == v:
            continue
        t = _vjp_term_read(en, c, _cot_read(en.band, en.u, lam, rev, ext), ctx, "states", taken)
        if t is not None:
            terms.append(t)
    return _sfold("+", terms) if terms else _zeros(ctx, v)


def _rec_names(taken: set[str], ext, tag: str) -> dict:
    return {r.name: _fresh(taken, f"_{tag}_{r.name}") for r in ext.recurrences}


def _jvp_sweeps(sv: SysView, ext, wrt: str, forcing, cse: bool, cse_min_nodes: int):
    every = ext.rows + ext.rec_rows
    doc, m, ctx, coefs, _ = _product_base(sv, "JvpEval", every, cse, cse_min_nodes, forcing)
    taken = _doc_names(doc)
    vin = {c: _fresh(taken, f"_v_{c}") for c in _column_vars(sv, wrt, forcing)}
    vdot = _rec_names(taken, ext, "vdot")
    out = {r: _fresh(taken, f"_jvp_{r}") for r in view_states(sv)}
    for c, nm in vin.items():
        _declare(m, sv, ctx, nm, c, None)
    nrow = len(ext.rows)
    for rec in ext.recurrences:
        t = _tangent(rec, every[nrow:], coefs[nrow:], vdot[rec.name], vin, vdot, ctx, wrt)
        _observe(m, sv, vdot[rec.name], rec.name, t)

    def term(k):
        en = ext.rows[k]
        if en.v in vdot:
            return _jvp_term(en, coefs[k], vdot[en.v], ctx, "states")
        return _jvp_term(en, coefs[k], vin[en.v], ctx, wrt)

    _outputs(m, sv, ctx, out, term, [(k, en.u) for k, en in enumerate(ext.rows)])
    return _finish_derived(doc, sv, "JvpEval"), {"model": "JvpEval", "v": vin, "jvp": out}


def _vjp_sweeps(sv: SysView, ext, wrt: str, forcing, cse: bool, cse_min_nodes: int):
    every = ext.rows + ext.rec_rows
    doc, m, ctx, coefs, _ = _product_base(sv, "VjpEval", every, cse, cse_min_nodes, forcing)
    taken = _doc_names(doc)
    lam = {r: _fresh(taken, f"_lam_{r}") for r in view_states(sv)}
    vbar = _rec_names(taken, ext, "vbar")
    vrev = _rec_names(taken, ext, "vrev")
    out = {c: _fresh(taken, f"_vjp_{c}") for c in _column_vars(sv, wrt, forcing)}
    for r, nm in lam.items():
        _declare(m, sv, ctx, nm, r, None)
    nrow = len(ext.rows)
    for rec in ext.recurrences:
        v = rec.name
        _observe(m, sv, vbar[v], v, _cot_source(v, every, coefs, lam, vrev, ext, ctx, taken))
        _observe(m, sv, vrev[v], v, _adjoint(rec, every[nrow:], coefs[nrow:], vrev[v], vbar[v]))

    def term(k):
        en = every[k]
        lr = _cot_read(en.band, en.u, lam, vrev, ext)
        return _vjp_term_read(en, coefs[k], lr, ctx, wrt, taken)

    _outputs(m, sv, ctx, out, term, [(k, en.v) for k, en in enumerate(every)])
    return _finish_derived(doc, sv, "VjpEval"), {"model": "VjpEval", "lam": lam, "vjp": out}


def _hvp_sweeps(
    sv: SysView, entries, pe, wrt, forcing, stages: int, form: str, model: str, cse, cse_min
):
    # The §4.4 contraction through recurrences (§9.7): per stage i, the
    # tangent sweep of w_i and the adjoint sweep of μ_i over the first axis's
    # extended system make the contraction's M read a recurrence row's
    # cotangent and a recurrence column's direction; the second-order bands
    # scattered onto a recurrence column feed one more adjoint sweep Ĥ, which
    # the second axis's recurrence rows carry back to its columns.
    e1, e2 = pe
    a1, a2 = wrt
    first = e1.rows + e1.rec_rows
    nrow = len(e1.rows)
    # on a pair of one axis the second pass IS the first: its recurrence
    # rows (and their hoisted coefficients) are shared, not emitted twice
    shared = e2 is e1
    back = first[nrow:] if shared else list(e2.rec_rows)
    n2 = len(entries)
    doc, m, ctx, coefs, _ = _product_base(
        sv,
        model,
        [JacEntry(en.u, en.v, en.band) for en in entries] + first + ([] if shared else back),
        cse,
        cse_min,
        forcing,
    )
    c2s, c1s = coefs[:n2], coefs[n2 : n2 + len(first)]
    cbs = c1s[nrow:] if shared else coefs[n2 + len(first) :]
    taken = _doc_names(doc)
    states = view_states(sv)
    cols1 = ["t"] if a1 == "time" else states
    mu: list[dict[str, str]] = []
    w: list[dict[str, str]] = []
    for i in range(1, stages + 1):
        mu.append({r: _fresh(taken, f"_mu{i}_{r}") for r in states})
        w.append({c: _fresh(taken, f"_w{i}_{c}") for c in cols1})
    vdot, vbar, vrev = [], [], []
    for i in range(1, stages + 1):
        vdot.append(_rec_names(taken, e1, f"vdot{i}"))
        vbar.append(_rec_names(taken, e1, f"vbar{i}"))
        vrev.append(_rec_names(taken, e1, f"vrev{i}"))
    hbar = _rec_names(taken, e1, "hbar")
    hrev = _rec_names(taken, e1, "hrev")
    cols2 = _column_vars(sv, a2, forcing) if form == "contract" else states
    out = {c: _fresh(taken, f"_hvp_{c}") for c in cols2}
    for i in range(stages):
        for r, nm in mu[i].items():
            _declare(m, sv, ctx, nm, r, None)
        for c, nm in w[i].items():
            _declare(m, sv, ctx, nm, c, None)
    for i in range(stages):
        for rec in e1.recurrences:
            v = rec.name
            t = _tangent(rec, first[nrow:], c1s[nrow:], vdot[i][v], w[i], vdot[i], ctx, a1)
            _observe(m, sv, vdot[i][v], v, t)
            src = _cot_source(v, first, c1s, mu[i], vrev[i], e1, ctx, taken)
            _observe(m, sv, vbar[i][v], v, src)
            _observe(
                m,
                sv,
                vrev[i][v],
                v,
                _adjoint(rec, first[nrow:], c1s[nrow:], vrev[i][v], vbar[i][v]),
            )

    def cot(i, b, u):
        return _cot_read(b, u, mu[i], vrev[i], e1)

    def dirr(i, v, ci):
        nm = vdot[i][v] if v in vdot[i] else w[i][v]
        return _sread(nm, [ser_expr(e) for e in ci])

    def axis(v, a):
        return "states" if e1.is_recurrence(v) else a

    def term2(k):
        en = entries[k]
        b = en.band
        coef = c2s[k]
        ci, c2 = en.col_idx, en.col2_idx
        bodynames = _names_of((coef, *ci, *c2)) | _row_names(b)
        if form == "contract":
            mm = _sfold("+", [_sop("*", cot(i, b, en.u), dirr(i, en.v, ci)) for i in range(stages)])
            shape1 = ctx.shapes.get(en.v) or []
            a = axis(en.v, a1)
            if _has_names(b):
                g = _ghost_conjuncts(b, en.v, ci, shape1, a)
            elif _point_in_extent(b, en.v, ci, shape1, a):
                g = []
            else:
                return None
            return _scatter_term(
                b,
                coef,
                en.w,
                c2,
                ctx.shapes.get(en.w) or [],
                axis(en.w, a2),
                g,
                _sop("*", ser_expr(coef), mm),
                bodynames,
                taken,
            )
        body = _sfold(
            "+",
            [_sop("*", cot(i, b, en.u), ser_expr(coef), dirr(i, en.w, c2)) for i in range(stages)],
        )
        shape2 = ctx.shapes.get(en.w) or []
        if _has_names(b):
            g = _ghost_conjuncts(b, en.w, c2, shape2, "states")
        elif _point_in_extent(b, en.w, c2, shape2, "states"):
            g = []
        else:
            return None
        return _scatter_term(
            b, coef, en.v, ci, ctx.shapes.get(en.v) or [], "states", g, body, bodynames, taken
        )

    owner2 = [en.w if form == "contract" else en.v for en in entries]

    def back_term(k):
        en = back[k]
        lr = _cot_read(en.band, en.u, {}, hrev, e2)
        return _vjp_term_read(en, cbs[k], lr, ctx, axis(en.v, a2), taken)

    for rec in e1.recurrences:
        v = rec.name
        terms = []
        for k in range(n2):
            if owner2[k] == v:
                t = term2(k)
                if t is not None:
                    terms.append(t)
        for k, en in enumerate(back):
            if en.v == v and en.u != v:
                t = back_term(k)
                if t is not None:
                    terms.append(t)
        _observe(m, sv, hbar[v], v, _sfold("+", terms) if terms else _zeros(ctx, v))
        _observe(m, sv, hrev[v], v, _adjoint(rec, back, cbs, hrev[v], hbar[v]))
    owner = [(k, o) for k, o in enumerate(owner2)] + [(n2 + k, en.v) for k, en in enumerate(back)]
    _outputs(m, sv, ctx, out, lambda k: term2(k) if k < n2 else back_term(k - n2), owner)
    return _finish_derived(doc, sv, model), {"model": model, "mu": mu, "w": w, "hvp": out}


def _check_axis(wrt: str) -> None:
    if wrt not in _AXES:
        raise ValueError(f"wrt must be states, parameters, forcing or time, got {wrt}")


def jvp_document(
    obj,
    model_name: str | None = None,
    wrt: str = "states",
    forcing=None,
    cse: bool = True,
    cse_min_nodes: int = 12,
    data_sources=None,
    parameters=None,
):
    """The ``J v`` product document of spec §9.2 for one first-order axis.

    A derived ESM document (model ``"JvpEval"``) whose right-hand side,
    evaluated by an unmodified EarthSciAST evaluator at ``(u, inputs, p,
    t)``, leaves ``J v`` in the derivative slots of its outputs. ``obj`` is
    an ``EsmFile``, a flattened system or a :class:`SysView`, as for
    :func:`~earthsci_astdiff.jacobian.jacobian_bands`.

    Returns ``(doc, io)``: ``io["model"]`` is the model name,
    ``io["v"]`` maps each column variable to its direction input and
    ``io["jvp"]`` each state to its output. The consumer writes the inputs
    into the evaluator's state slots beside the source states and reads the
    outputs from ``du`` through the evaluator's variable map."""
    sv = sysview(obj, model_name, data_sources, parameters=parameters)
    _check_axis(wrt)
    info = _rec_info(sv)
    targets = _targets(sv, wrt, forcing, info.obs)
    if _through_recurrence(info, targets):
        return _jvp_sweeps(sv, _first_pass(sv, wrt, forcing), wrt, forcing, cse, cse_min_nodes)
    lifted = sum_view(sv, wrt, targets, info.obs, info.ctx, reverse=False)
    if lifted is not sv:
        sv, info = lifted, _rec_info(lifted)
    pp = _product_pass(sv, wrt, forcing, info)
    return _jvp_document(sv, pp, forcing, cse=cse, cse_min_nodes=cse_min_nodes)


def vjp_document(
    obj,
    model_name: str | None = None,
    wrt: str = "states",
    forcing=None,
    cse: bool = True,
    cse_min_nodes: int = 12,
    data_sources=None,
    parameters=None,
):
    """The ``Jᵀ λ`` product document of spec §9.3 for one first-order axis
    (model ``"VjpEval"``), as :func:`jvp_document`: ``io["lam"]`` maps each
    state to its adjoint input and ``io["vjp"]`` each column variable to its
    output.

    A ``VjpEval`` document is an equality-filtered ``faq`` scatter: correct
    under any evaluator, linear-time only under one that implements §9.3's
    equality-filter scatter."""
    sv = sysview(obj, model_name, data_sources, parameters=parameters)
    _check_axis(wrt)
    info = _rec_info(sv)
    targets = _targets(sv, wrt, forcing, info.obs)
    if _through_recurrence(info, targets):
        return _vjp_sweeps(sv, _first_pass(sv, wrt, forcing), wrt, forcing, cse, cse_min_nodes)
    # the sums that read a column through an array of their terms (§9.3)
    lifted = sum_view(sv, wrt, targets, info.obs, info.ctx, reverse=True)
    if lifted is not sv:
        sv, info = lifted, _rec_info(lifted)
    pp = _product_pass(sv, wrt, forcing, info)
    return _vjp_document(sv, pp, forcing, cse=cse, cse_min_nodes=cse_min_nodes)


def hvp_document(
    obj,
    stages: int,
    model_name: str | None = None,
    wrt=("states", "states"),
    form: str = "contract",
    forcing=None,
    cse: bool = True,
    cse_min_nodes: int = 12,
    data_sources=None,
    parameters=None,
):
    """The second-order product document of spec §9.4 for the axis pair
    ``wrt`` and ``stages`` stage pairs: its right-hand side leaves
    ``g = ∇_{a2} Σᵢ μᵢᵀ J(u) wᵢ`` (``∇_{a2} (Σᵢ wᵢ μᵢ)ᵀ f_t`` on a time pair)
    in the derivative slots of its outputs.

    Returns ``(doc, io)``: ``io["mu"][i]`` / ``io["w"][i]`` map each state
    (each first-axis column variable; ``"t"`` on a time pair) to stage
    ``i``'s inputs and ``io["hvp"]`` each second-axis column variable to its
    output. ``form="symmetric"`` (a ``("states", "states")`` pair only)
    scatters by the first column instead (model ``"HvpEvalSymmetric"``);
    both forms give the same ``g``."""
    a1, a2 = axis_pair(wrt)
    _check_hvp_args(a1, a2, form, stages)
    sv = sysview(obj, model_name, data_sources, parameters=parameters)
    memo = _FirstOrder()  # the first pass, shared with the sweeps' (§9.7)
    info = _rec_info(sv)
    t12 = _targets(sv, a1, forcing, info.obs) + _targets(sv, a2, forcing, info.obs)
    if not _through_recurrence(info, t12):
        model = "HvpEval" if form == "contract" else "HvpEvalSymmetric"
        return _hvp_reverse(sv, info, (a1, a2), forcing, stages, form, model, cse, cse_min_nodes)
    _, entries = _bands2(sv, a1, a2, forcing, memo)
    return _hvp_document(
        sv,
        entries,
        (a1, a2),
        forcing,
        stages,
        form=form,
        cse=cse,
        cse_min_nodes=cse_min_nodes,
        memo=memo,
    )

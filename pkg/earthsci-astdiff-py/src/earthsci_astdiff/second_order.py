"""Second-order bands (second_order.jl, esm-jacobian-spec.md §4.4): the band
calculus applied once more, to the coefficients of the first-order bands. A
Rosenbrock step contains J(uₙ) explicitly, so its discrete adjoint needs
∇(μᵀ J(u) w) once per step; that is a contraction of these entries (the
reference's ``hvp`` product document, spec §9), never a Hessian tensor."""

from __future__ import annotations

from dataclasses import dataclass, replace

from earthsci_ast.expression import free_variables
from earthsci_ast.parse import _parse_expression as parse_expression

from .bands import (
    Band,
    BandError,
    Ctx,
    _lift_nested,
    _nested_sums,
    _site_cidx,
    is_array,
    merge_bands,
    normalize_band,
    sorted_sites,
)
from .clip import clip_regions
from .expr_helpers import is_zero, ser_expr
from .jacobian import JacEntry, _check_closed, _FirstOrder, _json, _targets
from .reductions import conj, one_hot
from .scalar_rules import dscalar
from .simplify_branches import simp
from .structure import _offset_class, _positional
from .system import SysView, ctx_of, observed_defs, sysview


@dataclass
class JacEntry2:
    """One second-order band: ∂²(equation for ``u``)/∂``v`` ∂``w``. ``band``
    is the first-order entry's band with its coefficient replaced by
    ∂coef/∂(site of ``w``): the same ``rows``, ``ridx`` and ``contracted``
    (plus any dimensions the second site adds under a nested sum), and
    ``cidx`` holding ``v``'s column indices FOLLOWED by ``w``'s. The first
    ``ncol`` of them are ``v``'s (:attr:`col_idx` / :attr:`col2_idx` split
    them). Keeping both in one :class:`Band` lets clipping, merging and
    normalization run unchanged."""

    u: str
    v: str
    w: str
    band: Band
    ncol: int

    @property
    def col_idx(self) -> list:
        return self.band.cidx[: self.ncol]

    @property
    def col2_idx(self) -> list:
        return self.band.cidx[self.ncol :]


def axis_pair(wrt) -> tuple[str, str]:
    """A second-order ``wrt`` is a pair: the first derivative's axis, then the
    second's (spec §4.4)."""
    if not (isinstance(wrt, (tuple, list)) and len(wrt) == 2):
        raise ValueError(f"a second-order wrt is a pair (a1, a2), got {wrt!r}")
    a1, a2 = str(wrt[0]), str(wrt[1])
    if a1 not in ("states", "time"):
        raise ValueError(f"the first axis of a pair must be states or time, got {a1}")
    if a2 not in ("states", "parameters", "forcing"):
        raise ValueError(
            f"the second axis of a pair must be states, parameters or forcing, got {a2}"
        )
    return a1, a2


def jacobian_bands2(
    obj, model_name: str | None = None, wrt=("states", "states"), forcing=None, parameters=None
) -> list[JacEntry2]:
    """Second-order bands for the axis pair ``wrt = (a1, a2)``, ``a1`` in
    ``("states", "time")`` and ``a2`` in ``("states", "parameters",
    "forcing")``: every first-order entry of the ``a1`` axis
    (:func:`jacobian_bands`) with its coefficient differentiated by the same
    calculus with respect to every site of every ``a2`` target, broadcast
    over the entry's rows with region clipping and re-merging. No new rules:
    the non-smooth policy (spec §3.2) applies again, and the pattern is the
    global structural union over branches.

    ``(r, c, s)`` and ``(r, s, c)`` come out independently, from distinct
    first-order entries; consumers must not assume either is deduplicated.
    On the ``"parameters"`` and ``"forcing"`` second axes every second column
    index must be closed at build time (spec §4.3), else :class:`BandError`.
    """
    a1, a2 = axis_pair(wrt)
    sv = sysview(obj, model_name, parameters=parameters)
    return _bands2(sv, a1, a2, forcing)[1]


def _bands2(sv: SysView, a1: str, a2: str, forcing, memo: _FirstOrder | None = None):
    # (extended first-order system, second-order entries). The first-order
    # pass inlines the observed that move with EITHER axis: one that reads
    # only parameters (an Arrhenius rate) is opaque on the state axis, and
    # would hide its parameter sites from the second derivative. A
    # recurrence is a second column too (spec §4.5): the rows and columns
    # are the extended system's. `memo` shares that pass with the other
    # blocks of one emission.
    ctx = ctx_of(sv)
    t2 = _targets(sv, a2, forcing, observed_defs(sv))
    memo = memo or _FirstOrder()
    # A time pair takes `t` second, through the companions (companions.py);
    # through an active recurrence it inlines, as below.
    if a1 == "time":
        from .companions import time_pair_bands
        from .recurrence import ExtendedBands

        tp = time_pair_bands(sv, a2, forcing, memo, t2)
        if tp is not None:
            if a2 in ("parameters", "forcing"):
                for en in tp:
                    _check_closed_col2(en)
            return ExtendedBands(), tp
    # A pair with no active recurrence keeps both axes' named steps (§4.4).
    if a1 != "time":
        from .recurrence import ExtendedBands

        pp = _pair_steps_bands(sv, a1, a2, forcing, t2)
        if pp is not None:
            e1, ps = pp
            if a2 in ("parameters", "forcing"):
                for en in ps:
                    _check_closed_col2(en)
            return e1, ps
    e1 = memo.ext(sv, a1, a2, forcing, seed=t2)
    tset = set(t2) | {r.name for r in e1.recurrences}
    out: list[JacEntry2] = []
    for en in e1.rows + e1.rec_rows:
        for w in sorted(free_variables(en.band.coef) & tset):
            for b in merge_bands(_coef_bands(en.band, w, ctx)):
                out.append(JacEntry2(en.u, en.v, w, normalize_band(b), len(en.band.cidx)))
    if a2 in ("parameters", "forcing"):
        for en in out:
            if not e1.is_recurrence(en.w):
                _check_closed_col2(en)
    return e1, out


def _pair_steps_bands(sv: SysView, a1: str, a2: str, forcing, t2) -> list | None:
    """A pair ``[a1, a2]`` (a1 not time) by named steps (second_order.jl
    ``_pair_steps_bands``): the ``a1`` pass keeps its named steps, its named
    intermediates are observed of a named-steps pass over the ``a2``
    targets, and each coefficient's bands w.r.t. a column of that pass are
    composed with the column's composed ``a2`` bands. ``None`` through an
    active recurrence."""
    from .inline import inline_observed
    from .jacobian import _extended_pass, declared_scalars
    from .recurrence import active, recurrences
    from .steps import (
        _steps_combine,
        intermediates,
        narrow_steps,
        steps_setup,
    )

    ctx = ctx_of(sv)
    obs = observed_defs(sv)
    recs = recurrences(sv, obs, ctx)
    if recs and active(recs, obs, set(_targets(sv, a1, forcing, obs)) | set(t2)):
        return None
    ext = _extended_pass(sv, ctx, obs, a1, forcing, [], companions=True)
    e1 = ext.rows
    inter = {n: d for n, _, d, k in intermediates(sv, [en.band for en in e1], forcing) if k == 1}
    rn = {r.name for r in recs}
    obs2 = {**{k: v for k, v in obs.items() if k not in rn}, **inter}
    letter = {"states": "u", "parameters": "p", "forcing": "f"}[a2]
    scalars = declared_scalars(sv, obs)
    # the narrow steps of the second axis's own pass, so that an observed's
    # intermediates are the same ones
    source = {k: v for k, v in obs.items() if k not in rn}
    narrow = narrow_steps(sv, ctx, source, t2, scalars)
    st = steps_setup(sv, ctx, obs2, t2, scalars, True, letter, narrow=narrow)
    sctx = st.ctx
    rank = {**obs, **inter}
    out: list[JacEntry2] = []
    for en in e1:
        b = en.band
        n = len(b.cidx)
        coef = inline_observed(b.coef, st.inline, [None], sctx.shapes, rank, st.scalars, sctx.axes)
        b0 = replace(b, coef=coef)
        bycol: dict = {}
        for x in sorted(v for v in free_variables(coef) if v in st.targets or v in st.cols):
            bs = _coef_bands(b0, x, sctx)
            if x in st.targets or x in st.narrow:
                bycol.setdefault(x, []).extend(bs)
            if x not in st.targets:
                _through(st, bycol, b, x, bs, ended=False)
        # the bands onto a narrow step pass through it to its targets (§4.6)
        for x in sorted(st.narrow):
            if x in bycol:
                bs = merge_bands(_steps_combine(bycol.pop(x), True))
                _through(st, bycol, b, x, bs, ended=True)
        for w in sorted(bycol):
            for y in merge_bands(_steps_combine(bycol[w], True)):
                out.append(JacEntry2(en.u, en.v, w, normalize_band(y), n))
    return ext, out


def _through(st, bycol: dict, b: Band, x: str, bs: list, *, ended: bool) -> None:
    # The bands `bs` onto observed `x` (their first column indices those of
    # the first axis's band `b`) composed with `x`'s own, added to `bycol`:
    # onto the targets a narrow step `x` ends (`ended`), or onto the other
    # columns.
    from .steps import _steps_sum_free, compose, steps_composed

    n = len(b.cidx)
    ends = st.narrow.get(x, ())
    inner = [e for e in steps_composed(st, x) if (e.v in ends) == ended]
    outer = [replace(y, cidx=list(y.cidx[n:])) for y in bs]
    for w in sorted({e.v for e in inner}):
        ib = [e.band for e in inner if e.v == w]
        for z in compose(outer, ib, True):
            z2 = replace(z, cidx=list(b.cidx) + list(z.cidx))
            bycol.setdefault(w, []).append(_steps_sum_free(z2, True))


def _coef_bands(b: Band, w: str, ctx: Ctx) -> list[Band]:
    # One band per site of `w` in a first-order coefficient, broadcast over
    # the entry's rows: `_scalar_bands` with the entry's contracted names
    # bound too.
    out: list[Band] = []
    outer = [r for r in b.ridx if isinstance(r, str)] + [n for n, _, _ in b.contracted]
    for rows2, body in clip_regions(b.coef, b.ridx, b.rows):
        nested = _nested_sums(body, w, outer)
        taken: list = [None]
        for s in sorted_sites(body, w):
            if isinstance(s.expr, str) and is_array(ctx, w):
                raise BandError(f"whole-array reference to `{w}` in a band coefficient")
            c2, d, extra, g = _lift_nested(
                nested, s, body, _site_cidx(s), dscalar(body, s), ctx, outer, taken
            )
            coef = simp(d)
            if is_zero(coef):
                continue
            c2, coef, contracted = one_hot(c2, coef, list(b.contracted) + extra, b.ridx, w, ctx)
            out.append(
                Band(
                    rows2,
                    list(b.ridx),
                    list(b.cidx) + c2,
                    coef,
                    contracted,
                    conj(b.guard, g),
                    b.join,
                )
            )
    return out


def _check_closed_col2(en: JacEntry2) -> None:
    # `_check_closed_columns` for the second column of a pair.
    _check_closed(
        en.band,
        en.col2_idx,
        lambda c: f"second column index {_json(c)} of `{en.w}` in ∂²({en.u})/∂{en.v}∂{en.w}",
    )


def structure2(
    e1: list[JacEntry],
    entries: list[JacEntry2],
    sv: SysView,
    a1: str,
    memo: _FirstOrder | None = None,
):
    """``"block_diagonal"`` when the first-order state block is and every
    second column sits on the row's own cell, so the contraction is
    lane-local; ``None`` (field omitted) otherwise, and always on a time
    pair."""
    if a1 != "states" or (memo or _FirstOrder()).structure(e1, sv) != "block_diagonal":
        return None
    ctx = ctx_of(sv)
    for en in entries:
        if (en.u in ctx.shapes) != (en.w in ctx.shapes):
            return None
        c2 = en.col2_idx
        if not c2:
            continue
        if len(c2) != len(en.band.ridx) or not _positional(ctx, en.u, en.w):
            return None
        if not all(_offset_class(c, r) == "diag" for c, r in zip(c2, en.band.ridx, strict=True)):
            return None
    return "block_diagonal"


# ── emission ─────────────────────────────────────────────────────────────────


def serialize_band2(en: JacEntry2) -> dict:
    """One second-order entry of a pair block, as a JSON-ready dict."""
    b = en.band
    d = {
        "row": en.u,
        "col": en.v,
        "col2": en.w,
        "rows": [[lo, hi] for lo, hi in b.rows],
        "row_idx": list(b.ridx),
        "col_idx": [ser_expr(c) for c in en.col_idx],
        "col2_idx": [ser_expr(c) for c in en.col2_idx],
        "coef": ser_expr(b.coef),
    }
    if b.contracted:
        d["contracted"] = [[n, lo, hi] for n, lo, hi in b.contracted]
    if b.guard is not None:
        d["where"] = ser_expr(b.guard)
    return d


def parse_band2(d: dict) -> JacEntry2:
    """Inverse of :func:`serialize_band` on a second-order entry."""
    from .emit import parse_band

    en = parse_band(d)
    b = en.band
    c2 = [parse_expression(c) for c in d["col2_idx"]]
    return JacEntry2(
        en.u,
        en.v,
        str(d["col2"]),
        replace(b, cidx=list(b.cidx) + c2),
        len(b.cidx),
    )


def jacobian_block2(
    sv: SysView, wrt, forcing, cse: bool, cse_min_nodes: int, memo: _FirstOrder | None = None
) -> dict:
    # The `jacobians` block of one axis pair (spec §4.4): no factorization,
    # `structure` only when the contraction is lane-local, and the second
    # axis's `columns` when it is a parameter or forcing axis.
    from .emit import _block, _columns_field

    a1, a2 = wrt
    memo = memo or _FirstOrder()
    e1, entries = _bands2(sv, a1, a2, forcing, memo)
    block = _block(
        [a1, a2],
        entries,
        serialize_band2,
        _columns_field(sv, a2, forcing) if a2 in ("parameters", "forcing") else None,
        # through a recurrence the contraction is not lane-local (§4.5)
        None if e1.recurrences else structure2(e1.rows, entries, sv, a1, memo),
        cse,
        cse_min_nodes,
    )
    if e1.recurrences:
        block["recurrences"] = recurrences_field(e1.recurrences)
    from .companions import companions_field
    from .steps import intermediates

    comps = intermediates(sv, [en.band for en in entries], forcing)
    if comps:
        block["intermediates"] = companions_field(comps)
    return block


def recurrences_field(recs) -> list:
    """A pair block's ``recurrences`` field (spec §4.5): each active
    recurrence's name and its 1-based recurrence dimension, in recurrence
    order. Entries naming one as ``row``, ``col`` or ``col2`` are terms of
    the chain rule through it, which only the §9.7 contraction completes."""
    return [{"name": r.name, "dim": r.dim + 1} for r in recs]

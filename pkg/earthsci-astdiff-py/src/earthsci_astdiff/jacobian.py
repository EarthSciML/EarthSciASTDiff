"""Model-level driver (jacobian.jl): differentiate every ``D(u) = rhs``
equation w.r.t. every state/parameter/forcing-buffer that structurally occurs
in its RHS — or w.r.t. time itself (``wrt="time"``)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from earthsci_ast.expression import free_variables

from .bands import Band, BandError, align_whole, bands_in, merge_bands, normalize_band
from .expr_helpers import ser_expr
from .inline import inline_observed
from .system import (
    SysView,
    _var_type,
    ctx_of,
    inlinable_observed,
    is_derivative,
    lhs_state,
    observed_defs,
    sysview,
    view_states,
)


@dataclass
class JacEntry:
    """One block of the Jacobian: row variable ``u``, column variable ``v``,
    and the :class:`Band` giving the rows it covers, the column-index
    expressions and the coefficient."""

    u: str
    v: str
    band: Band


_AXES = ("states", "parameters", "forcing", "time")


def _updates(var) -> list:
    u = getattr(var, "update", None)
    if u is None:
        return []
    return list(u) if isinstance(u, (list, tuple)) else [u]


def _is_parameter(var) -> bool:
    return _var_type(var) == "parameter"


def _data_rules(var) -> list:
    """The ``data`` rules of a parameter's ``update``, in their order (none
    for an unknown). The one test of "data-fed": the inferred forcing axis
    (:func:`forcing_names`) and the rules the derived documents carry
    (spec §8.1) agree."""
    if not _is_parameter(var):
        return []
    return [r for r in _updates(var) if getattr(r, "kind", None) == "data"]


def _rule_reads(rule) -> list[str]:
    """The names a kept ``data`` rule reads: its ``expression``, an expression
    ``from.unit_conversion``, and a handler's ``read_vars`` / ``read_params``.
    The derived documents keep the observed these name, so a carried rule
    never references a variable they drop."""
    names: list[str] = []
    expr = getattr(rule, "expression", None)
    if expr is not None:
        names.extend(free_variables(expr))
    src = getattr(rule, "from_source", None)
    conv = getattr(src, "unit_conversion", None) if src is not None else None
    if conv is not None and not isinstance(conv, (int, float)):
        names.extend(free_variables(conv))
    handler = getattr(rule, "handler", None)
    if handler is not None:
        names.extend(getattr(handler, "read_vars", None) or [])
        names.extend(getattr(handler, "read_params", None) or [])
    return names


def forcing_names(sv: SysView, forcing=None) -> list[str]:
    """The forcing set of a system, sorted by name: the parameters whose cells
    are the columns of the ``wrt="forcing"`` axis (esm-jacobian-spec.md §4.3).

    With ``forcing=None`` the set is inferred — every ARRAY-valued parameter
    with an ``update`` of kind ``"data"`` (a live buffer a data provider
    refills). An explicit list must name only parameters of the system: a
    name that resolves to no buffer raises ``ValueError``, never yields an
    empty axis. ``forcing`` may be one name (a ``str``) or a collection.
    """
    if forcing is None:
        return sorted(
            str(n)
            for n, var in sv.variables.items()
            if getattr(var, "shape", None) and _data_rules(var)
        )
    # One buffer name is the natural call; iterating a str would split it
    # into characters.
    names = [forcing] if isinstance(forcing, str) else [str(n) for n in forcing]
    for n in names:
        var = sv.variables.get(n)
        if var is None or not _is_parameter(var):
            raise ValueError(
                f"forcing name `{n}` resolves to no buffer: it is not a parameter of the system"
            )
    return sorted(set(names))


def _targets(sv: SysView, wrt: str, forcing, obs) -> list[str]:
    # The column variables of one axis, in canonical (name-sorted) order.
    if wrt == "time":
        return ["t"]
    if wrt == "states":
        return view_states(sv, obs)
    fset = forcing_names(sv, forcing)
    if wrt == "forcing":
        return fset
    fs = set(fset)
    if sv.parameters is not None:
        # the chosen parameter set (spec §4.3): each a parameter, none forcing
        for n in sv.parameters:
            var = sv.variables.get(n)
            if var is None or not _is_parameter(var):
                raise BandError(f"parameter name `{n}` is not a parameter of the system")
            if n in fs:
                raise BandError(
                    f"parameter name `{n}` is in the forcing set: "
                    "it is a column of the forcing axis"
                )
        return list(sv.parameters)
    return sorted(
        str(n) for n, var in sv.variables.items() if _is_parameter(var) and str(n) not in fs
    )


def jacobian_columns(
    obj, model_name: str | None = None, wrt: str = "parameters", forcing=None, parameters=None
):
    """The column space of a ``"parameters"`` or ``"forcing"`` block: each
    column variable with its integer shape (``[]`` for a scalar), sorted by
    name — the ``columns`` field of the emitted block (spec §4). The canonical
    column ordinal enumerates these variables in order, each one's cells
    column-major (first index fastest)."""
    if wrt not in ("parameters", "forcing"):
        raise ValueError(f"columns are defined for wrt = parameters or forcing, got {wrt}")
    sv = sysview(obj, model_name, parameters=parameters)
    ctx = ctx_of(sv)
    return [(n, list(ctx.shapes.get(n, []))) for n in _targets(sv, wrt, forcing, None)]


def jacobian_bands(
    obj,
    model_name: str | None = None,
    wrt: str = "states",
    forcing=None,
    coefficients: bool = True,
    parameters=None,
    canonical_offsets: bool = False,
) -> list[JacEntry]:
    """Differentiate a model's right-hand side into a list of Jacobian bands.

    **Parameters**

    - ``obj`` — an ``EsmFile``, a flattened system or a :class:`SysView`.
    - ``model_name`` — which model of an ``EsmFile``; may be omitted when the
      file has exactly one.
    - ``wrt`` — ``"states"`` (default), ``"parameters"`` (every parameter
      outside the forcing set, array-valued ones cell by cell), ``"forcing"``
      (the cells of the forcing buffers, record axis included) or ``"time"``.
    - ``forcing`` — the forcing set; ``None`` infers it (every array
      parameter with a ``data`` update, see :func:`forcing_names`).
    - ``parameters`` — the parameter set (spec §4.3), the columns of the
      ``"parameters"`` axis: names of parameters outside the forcing set.
      ``None`` (default) takes every one.
    - ``coefficients`` — ``False`` returns structure-only entries (spec
      §2.1): regions are clipped and sites found as in the full mode, but no
      derivative is taken, no coefficient simplified, and bands merge on
      (``ridx``, ``cidx``, ``contracted``, ``guard``) alone. Every
      ``band.coef`` is ``None``. Their points include the full mode's, and
      equal them unless a full band's coefficient simplifies to zero.
      Through an active recurrence (§4.5) the pass runs in full and the
      coefficients are dropped.
    - ``canonical_offsets`` — with ``coefficients=False`` only: write provably
      exact affine column offsets canonically before merging direct and
      composed bands (spec §2.1). The points are those of the default
      structure-only mode.

    **Returns**

    One :class:`JacEntry` per (row variable, column variable) pair that occurs
    in the model. The derivative is symbolic, so the result does not depend on
    the point where it is later evaluated.

    On the ``"parameters"`` and ``"forcing"`` axes every column index must be
    closed at build time; an unclosed one raises :class:`BandError` (spec
    §4.3). A model that reads the forcing set only where the derivative is
    identically zero (an ``ifelse`` condition, a piecewise-constant op) has an
    empty forcing list.
    """
    if wrt not in _AXES:
        raise ValueError(f"wrt must be states, parameters, forcing or time, got {wrt}")
    from .fold import fold_entries

    if canonical_offsets and coefficients:
        raise ValueError(
            "canonical_offsets is an option of the structure-only mode (coefficients=False)"
        )
    sv = sysview(obj, model_name, parameters=parameters)
    entries = _jacobian_bands(
        sv,
        ctx_of(sv),
        observed_defs(sv),
        wrt,
        forcing,
        co=coefficients,
        canonical_offsets=canonical_offsets,
    )
    # the contracted indices a band's column does not read, summed into its
    # coefficient (fold.py)
    entries = fold_entries(entries, coefficients, ctx_of(sv).shapes)
    if coefficients:
        return entries
    return [JacEntry(en.u, en.v, replace(en.band, coef=None)) for en in entries]


def _jacobian_bands(
    sv: SysView,
    ctx,
    obs: dict,
    wrt: str,
    forcing=None,
    seed=(),
    co: bool = True,
    *,
    canonical_offsets: bool = False,
) -> list[JacEntry]:
    # The body of `jacobian_bands`, for callers that
    # already hold the view's context and observed definitions. `seed` adds
    # names to the inlining seed without making them targets: the
    # second-order driver (second_order.py) differentiates these
    # coefficients again w.r.t. its second axis, so an observed that moves
    # only with that axis must be inlined too, or its sites stay hidden.
    # Through a recurrence the extended system is materialized (spec §4.5).
    from .recurrence import materialize

    ext = _extended_pass(
        sv,
        ctx,
        obs,
        wrt,
        forcing,
        seed,
        co,
        companions=not seed,
        canonical_offsets=canonical_offsets,
    )
    if not ext.recurrences:
        return ext.rows
    if co:
        return materialize(sv, ctx, ext)
    from .coalesce import coalesce_entries

    eqs: list[int] = []
    # the recurrences' own rows with the pieces that differ only in their
    # `where` coalesced (coalesce.py), and each `dV/dx` too, before any is
    # composed with the rows
    ext2 = replace(ext, rec_rows=coalesce_entries(ext.rec_rows))
    entries = materialize(sv, ctx, ext2, eqs, structure=True)
    return _structure_only(entries, eqs)


def _structure_only(entries: list[JacEntry], eqs: list[int]) -> list[JacEntry]:
    from .coalesce import coalesce_guards

    # Full entries (a pass through an active recurrence that runs in full:
    # the time axis, or a pair's first pass) as
    # structure-only ones (spec §2.1): without `coef`, merged again on
    # structure alone (item 2) — two entries the full mode kept apart for
    # their coefficients alone coalesce — and pinned (item 3). A merge group
    # is one column of one row EQUATION (`eqs[k]`, the equation of entry
    # k), as without a recurrence: two equations of one state are never
    # merged, even where one's run of a column meets the next one's.
    out: list[JacEntry] = []
    i = 0
    while i < len(entries):
        j = i
        while j < len(entries) and (eqs[j], entries[j].v) == (eqs[i], entries[i].v):
            j += 1
        bs = merge_bands([replace(en.band, coef=None) for en in entries[i:j]])
        bs = [normalize_band(b) for b in bs]
        # the composites' pieces that differ only in their `where`, coalesced
        # into the boxes they tile (coalesce.py), exactly
        cb = coalesce_guards(bs)
        if cb is not bs:
            bs = [normalize_band(b) for b in merge_bands(cb)]
        out.extend(JacEntry(entries[i].u, entries[i].v, b) for b in bs)
        i = j
    return out


def extended_bands(
    obj,
    model_name: str | None = None,
    wrt: str = "states",
    forcing=None,
    second=None,
    parameters=None,
):
    """The extended first-order system of axis ``wrt`` (spec §4.5,
    :class:`~earthsci_astdiff.recurrence.ExtendedBands`): every state
    equation's bands with respect to the axis's targets and the active
    recurrences, and each active recurrence definition's own bands. With
    ``second`` (an axis) the pass is a pair's first pass: seeded with the
    second axis's targets, so the recurrences that move with either axis are
    active and the observed that move with either are inlined (spec §4.4).
    Without a recurrence ``rows`` is :func:`jacobian_bands`'s list and the
    rest is empty."""
    if wrt not in _AXES:
        raise ValueError(f"wrt must be states, parameters, forcing or time, got {wrt}")
    sv = sysview(obj, model_name, parameters=parameters)
    obs = observed_defs(sv)
    seed = _targets(sv, second, forcing, obs) if second is not None and second != wrt else []
    # a pair's first pass as the pair's driver runs it (`_FirstOrder.ext`),
    # even when ``second == wrt``: through an active recurrence it inlines
    return _extended_pass(sv, ctx_of(sv), obs, wrt, forcing, seed, companions=second is None)


def _extended_pass(
    sv: SysView,
    ctx,
    obs: dict,
    wrt: str,
    forcing=None,
    seed=(),
    co: bool = True,
    companions=False,
    *,
    canonical_offsets: bool = False,
):
    # The extended first-order system of one pass (spec §4.5): the bands of
    # every state equation with respect to the axis's targets AND the active
    # recurrences, and the bands of each active recurrence's own definition
    # (rows V). A recurrence is active when it moves with the targets or
    # `seed` (a pair's second axis); recurrences are never inlined (no
    # fixpoint exists), so an inactive one stays an opaque read, constant
    # with respect to every target.
    from .recurrence import (
        ExtendedBands,
        _check_uncoupled,
        _lag,
        active,
        recurrences,
        transfer_names,
    )

    src_obs = obs
    # declared scalars that are not observed: an elementwise observed read at
    # a cell reads them unchanged (inline.py `_gather_cell`)
    scalars = declared_scalars(sv, src_obs)
    targets = _targets(sv, wrt, forcing, obs)
    tset = set(targets)
    recs = recurrences(sv, obs, ctx)
    act = active(recs, obs, tset | set(seed)) if recs else []
    # Through an active recurrence a single axis composes its bands through
    # the observed graph like any other pass (named steps, below), each active
    # recurrence a column and a row of its own (`rec_rows`); the transfer
    # composition (§4.5, `materialize`) and the sweeps (§9.7) read those rows,
    # their coefficients reading the named intermediates. Inlining instead
    # would unfold every shared observed into every row that reads it, which
    # on a deep observed graph grows exponentially. A pair's first pass
    # (`seed`, or without `companions`) still inlines: its coefficients are
    # differentiated again. Structure-only (spec §2.1) runs without
    # coefficients except on that inlining path, where the caller drops them.
    rec_steps = bool(act) and companions and not seed and wrt != "time"
    co = co or (bool(act) and not rec_steps)
    # A single time axis keeps the chain through the observed that move with
    # `t` as named steps (spec §4.2, companions.py): each is a column of the
    # pass, composed with its companion `_dt_<o>`, rather than inlined into
    # every row. A pair's first pass (`seed`) and a pass through an active
    # recurrence differentiate its coefficients again or compose them with a
    # transfer, so they follow those observed by inlining.
    if companions and wrt == "time" and not act and not seed:
        from .companions import companion_setup, time_row_bands

        names = {r.name for r in recs}
        cs = companion_setup(
            sv,
            ctx,
            {k: v for k, v in src_obs.items() if k not in names},
            scalars,
            co,
            rank_obs=src_obs,
        )
        entries: list[JacEntry] = []
        row_eq: list[int] = []
        for q, eq in enumerate(sv.equations):
            u = lhs_state(eq)
            if u is None:
                if is_derivative(eq):
                    raise BandError(
                        f"unsupported derivative LHS {eq.lhs!r} (a state's derivative "
                        "is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                    )
                continue
            for b in time_row_bands(cs, eq.rhs, u, cs.inline, ctx.shapes.get(u, [])):
                entries.append(JacEntry(u, "t", b))
                row_eq.append(q)
        return ExtendedBands([], entries, [], row_eq)
    # Inline only the observed that can move with THIS wrt's targets; the
    # rest have an identically-zero derivative and stay opaque reads. Time is
    # pruned from {"t"} too: f_t is the partial derivative with every
    # parameter, data-fed ones included, held fixed (spec §4.2).
    # The other axes compose their bands through the observed graph (named
    # steps, spec §4.6, steps.py): each observed that moves with a target is a
    # column, its bands composed once, and (full mode) each of its bands'
    # coefficients a named intermediate. In structure-only mode an active
    # recurrence is composed through the same way (`rec_steps`). A pair's
    # first pass (`seed`) and a full-mode pass through an active recurrence
    # inline, as below.
    if companions and not seed and (not act or rec_steps) and wrt != "time":
        from .steps import narrow_steps, steps_row, steps_setup

        names = {r.name for r in recs}
        letter = {"states": "u", "parameters": "p", "forcing": "f"}[wrt]
        # each active recurrence is a column of the pass like a target (its
        # readers' bands end on it), and a row of its own (`rec_rows`)
        nr = {k: v for k, v in src_obs.items() if k not in names}
        st = steps_setup(
            sv,
            ctx,
            nr,
            list(targets) + [r.name for r in act],
            scalars,
            co,
            letter,
            canonical_offsets=canonical_offsets and not co,
            narrow={} if act else narrow_steps(sv, ctx, nr, targets, scalars),
        )
        entries: list[JacEntry] = []
        row_eq: list[int] = []
        for q, eq in enumerate(sv.equations):
            u = lhs_state(eq)
            if u is None:
                if is_derivative(eq):
                    raise BandError(
                        f"unsupported derivative LHS {eq.lhs!r} (a state's derivative "
                        "is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                    )
                continue
            es = steps_row(st, u, eq.rhs, st.inline, ctx.shapes.get(u, []))
            entries.extend(es)
            row_eq.extend([q] * len(es))
        rec_rows: list[JacEntry] = []
        for r in act:
            # Transfer composition uses these as inner bands without the
            # named-step check for exact integer substitutions.
            rec_rows.extend(
                steps_row(
                    st,
                    r.name,
                    src_obs[r.name],
                    st.inline,
                    ctx.shapes.get(r.name, []),
                    canonical_offsets=False,
                )
            )
        for en in rec_rows:
            if en.u == en.v:
                # every self band is a lag back along the axis, or refused
                _lag(next(r for r in act if r.name == en.u), en.band)
        _check_uncoupled(act, rec_rows)
        if wrt in ("parameters", "forcing"):
            for en in entries + rec_rows:
                if en.v in tset:
                    _check_closed_columns(en)
        if not act:
            return ExtendedBands([], entries, [], row_eq)
        return ExtendedBands(act, entries, rec_rows, row_eq, transfer_names(sv, recs))
    obs = inlinable_observed(obs, sv.equations, tset | set(seed))
    if recs:
        names = {r.name for r in recs}
        obs = {k: v for k, v in obs.items() if k not in names}
    cols = tset | {r.name for r in act}
    entries: list[JacEntry] = []
    row_eq: list[int] = []
    obs_names: list = [None]
    for q, eq in enumerate(sv.equations):
        u = lhs_state(eq)
        if u is None:
            if is_derivative(eq):
                raise BandError(
                    f"unsupported derivative LHS {eq.lhs!r} (a state's derivative "
                    "is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                )
            continue
        _row_bands(
            entries, u, eq.rhs, obs, obs_names, cols, ctx, co, rank_obs=src_obs, scalars=scalars
        )
        row_eq.extend([q] * (len(entries) - len(row_eq)))
    rec_rows: list[JacEntry] = []
    for r in act:
        _row_bands(
            rec_rows,
            r.name,
            src_obs[r.name],
            obs,
            obs_names,
            cols,
            ctx,
            co,
            rank_obs=src_obs,
            scalars=scalars,
        )
    for en in rec_rows:
        if en.u == en.v:
            # every self band is a lag back along the axis, or refused
            _lag(next(r for r in act if r.name == en.u), en.band)
    _check_uncoupled(act, rec_rows)
    if wrt in ("parameters", "forcing"):
        for en in entries + rec_rows:
            if en.v in tset:
                _check_closed_columns(en)
    if not act:
        return ExtendedBands([], entries, [], row_eq)
    return ExtendedBands(act, entries, rec_rows, row_eq, transfer_names(sv, recs))


def declared_scalars(sv, obs: dict) -> set:
    """The variables declared without a shape that have no observed
    definition in ``obs``: an elementwise observed read at a cell reads them
    unchanged (inline.py ``_gather_cell``)."""
    return {
        str(n)
        for n, v in sv.variables.items()
        if not getattr(v, "shape", None) and str(n) not in obs
    }


def inline_row(
    rhs,
    u: str,
    obs: dict,
    ctx,
    obs_names: list | None = None,
    rank_obs: dict | None = None,
    scalars: set | frozenset = frozenset(),
):
    """The right-hand side ``rhs`` of row variable ``u`` ready for the band
    calculus (jacobian.jl ``_inline_row``): observed inlined, an elementwise
    observed read at a cell aligned by index-set name, and the operands of
    its whole-array terms aligned with ``u`` (``align_whole``)."""
    e = inline_observed(
        rhs,
        obs,
        [None] if obs_names is None else obs_names,
        ctx.shapes,
        rank_obs,
        scalars,
        ctx.axes,
    )
    return align_whole(e, u, ctx)


def _row_bands(
    out: list,
    u: str,
    rhs,
    obs: dict,
    obs_names: list,
    cols: set,
    ctx,
    co: bool = True,
    rank_obs: dict | None = None,
    scalars: set | frozenset = frozenset(),
) -> None:
    # The bands of one row variable `u` (a state, or a recurrence over its
    # own definition) with respect to every column in `cols` its inlined
    # right-hand side reads, in sorted column order.
    shape_u = ctx.shapes.get(u, [])
    rhs = inline_row(rhs, u, obs, ctx, obs_names, rank_obs, scalars)
    # Structural occurrence gate, driven from the equation: intersect the
    # RHS's free variables with the column set (sorted = target order).
    hits = sorted(free_variables(rhs) & cols)
    for v in hits:
        bs = bands_in(rhs, v, ctx, shape_u, co)
        if not co:
            # Structure-only bands merge on structure alone (spec §2.1 item
            # 2): the placeholder is gone before the merge, as in the
            # reference's `bands(...; coefficients = false)` — one-hot
            # lifting has rewritten it per band (`ifelse(_oh == κ + d, 1,
            # 0)`), which would otherwise keep such bands apart.
            bs = [replace(b, coef=None) for b in bs]
        for b in merge_bands(bs):
            out.append(JacEntry(u, v, normalize_band(b)))


def _check_closed_columns(en: JacEntry) -> None:
    # A column of the parameters / forcing axes is a cell of a buffer, so it
    # must be placeable at build time: its index expressions may read only
    # the entry's own row and contracted index names. The second column of
    # a pair (second_order.py) is held to the same rule.
    _check_closed(
        en.band,
        en.band.cidx,
        lambda c: f"column index {_json(c)} of `{en.v}` in the equation for `{en.u}`",
    )


def _check_closed(b: Band, cols, what) -> None:
    bound = {r for r in b.ridx if isinstance(r, str)}
    bound.update(n for n, _, _ in b.contracted)
    for c in cols:
        for n in sorted(free_variables(c)):
            if n not in bound:
                raise BandError(
                    f"{what(c)} reads `{n}`, which is not closed at build time (a "
                    "parameter or forcing column may read only literals, folded "
                    "metaparameters, const gathers and its row or contracted index names)"
                )


def _json(c) -> str:
    return json.dumps(ser_expr(c), separators=(",", ":"))


class _FirstOrder:
    # The first-order passes of one emission (`jacobian_block`), and the
    # structure class of each. A pass is keyed by its axis and the pair it is
    # the first pass of (None for a plain block). A pair reaches this memo
    # only through an active recurrence (`_bands2`, the products' pair
    # systems), where its first pass inlines and the plain pass composes
    # through named steps (§4.6): a pair (a1, a1) never shares the plain a1
    # pass, whose coefficients read named intermediates the pair cannot see
    # through. Every pair keeps its own pass, the time axis's included: time
    # is pruned from {t} ∪ seed like the other axes, so the second axis's
    # seed can follow an observed the plain time pass leaves an opaque read.

    def __init__(self):
        self._ext: dict = {}
        self._bands: dict = {}
        self._structure: dict = {}

    @staticmethod
    def _key(sv: SysView, a1, a2):
        return (a1, a2)

    def ext(self, sv: SysView, a1: str, a2, forcing, seed=()):
        """The extended ``a1`` pass seeded with ``seed``."""
        key = self._key(sv, a1, a2)
        if key not in self._ext:
            self._ext[key] = _extended_pass(
                sv, ctx_of(sv), observed_defs(sv), a1, forcing, seed, companions=a2 is None
            )
        return self._ext[key]

    def bands(self, sv: SysView, a1: str, a2, forcing, seed=()) -> list[JacEntry]:
        """The materialized ``a1`` pass (:meth:`ext` composed through its
        recurrences, spec §4.5)."""
        from .recurrence import materialize

        key = self._key(sv, a1, a2)
        if key not in self._bands:
            from .fold import fold_entries

            ext = self.ext(sv, a1, a2, forcing, seed)
            es = ext.rows if not ext.recurrences else materialize(sv, ctx_of(sv), ext)
            # a single axis's entries, as `jacobian_bands` gives them (fold.py)
            self._bands[key] = (
                fold_entries(es, True, ctx_of(sv).shapes) if a2 is None and not seed else es
            )
        return self._bands[key]

    def structure(self, e1: list[JacEntry], sv: SysView) -> str:
        from .structure import detect_structure

        # keyed by identity, the list kept alive beside its class
        hit = self._structure.get(id(e1))
        if hit is None or hit[0] is not e1:
            hit = self._structure[id(e1)] = (e1, detect_structure(e1, sv))
        return hit[1]

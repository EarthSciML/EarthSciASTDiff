"""Contracted indices the column does not read, summed into the coefficient
(spec §4, ``contracted``; the reference's fold.jl). A composite through a
recurrence's transfer or through a named step keeps every contracted index
of its pieces, including those its ``col_idx`` never reads: its band field
then holds one value per such index, although every one of them lands on the
same column. Each such index is summed out instead: the coefficient becomes
the ``reduce: "+"`` faq node over those indices, its ``filter`` the
``where`` conjuncts that read them, and those conjuncts leave ``where`` for
one conjunct that holds where some folded index tuple meets them (their
count is at least 1), so the entry's points are exactly the unfolded
entry's. The band keeps only the contracted indices its column reads."""

from __future__ import annotations

from dataclasses import replace

from earthsci_ast.esm_types import ExprNode
from earthsci_ast.expression import free_variables

from .bands import normalize_band
from .expr_helpers import mul, op, stable_json
from .inline import all_names
from .reductions import conj_list, conjuncts, fresh
from .simplify_branches import simp


def _fold_band(b, co: bool, shape_v=()):
    """Band ``b`` with the contracted indices its column does not read summed
    into its coefficient, and, where a column dimension reads contracted
    indices no other dimension reads with more index tuples than that
    dimension of the column variable has cells (``shape_v``), those indices
    summed too, under the filter that they land on the column cell named by a
    fresh contracted index over the column's extent; ``None`` when there is
    nothing to fold."""
    if not b.contracted or b.join is not None:
        return None
    cn = {n for n, _, _ in b.contracted}
    reads = [set(free_variables(c)) & cn for c in b.cidx]
    read = set().union(*reads) if reads else set()
    unread = {n for n in cn if n not in read}
    # column dimensions whose contracted indices map many tuples to a cell
    remap = []
    for d, rd in enumerate(reads):
        if not rd or d >= len(shape_v):
            continue
        if any(e != d and (re & rd) for e, re in enumerate(reads)):
            continue
        tuples = 1
        for n, lo, hi in b.contracted:
            if n in rd:
                tuples *= hi - lo + 1
        if tuples > shape_v[d]:
            remap.append(d)
    if not unread and not remap:
        return None
    fn = set(unread)
    for d in remap:
        fn |= reads[d]
    folded = [(n, lo, hi) for n, lo, hi in b.contracted if n in fn]
    taken = {r for r in b.ridx if isinstance(r, str)} | cn
    for c in b.cidx:
        all_names(c, taken)
    if b.coef is not None:
        all_names(b.coef, taken)
    if b.guard is not None:
        all_names(b.guard, taken)
    cidx = list(b.cidx)
    added = []
    gc: list = []
    for d in remap:
        c = fresh(taken, f"_c{d + 1}", "_j")
        gc.append(op("==", b.cidx[d], c))
        cidx[d] = c
        added.append((c, 1, shape_v[d]))
    gr: list = []
    if b.guard is not None:
        for c in conjuncts(b.guard):
            (gc if any(n in fn for n in free_variables(c)) else gr).append(c)
    # the point holds where some folded index tuple meets those conjuncts:
    # their count over the folded indices, kept in `where`, so the entry's
    # points are exactly those of the unfolded entry
    if gc:
        count = ExprNode(
            op="faq",
            args=[],
            output_idx=[],
            reduce="+",
            expr=1,
            ranges={n: [lo, hi] for n, lo, hi in folded},
            filter=conj_list(gc),
        )
        gr.append(op(">=", count, 1))
    coef = b.coef
    if co:
        if not gc and not any(n in fn for n in free_variables(coef)):
            count = 1
            for _, lo, hi in folded:
                count *= hi - lo + 1
            coef = simp(mul(count, coef))
        else:
            coef = ExprNode(
                op="faq",
                args=[],
                output_idx=[],
                reduce="+",
                expr=coef,
                ranges={n: [lo, hi] for n, lo, hi in folded},
                filter=conj_list(gc),
            )
    return normalize_band(
        replace(
            b,
            cidx=cidx,
            coef=coef,
            contracted=[c for c in b.contracted if c[0] not in fn] + added,
            guard=conj_list(gr),
            join=None,
        )
    )


def fold_entries(es: list, co: bool, shapes=None) -> list:
    """The entries with each band's unread contracted indices summed into its
    coefficient; the list as it was when no band has one. Structure-only
    (``co`` false), a band that folding made equal to an earlier one of the
    same run of row and column is dropped: it has no point of its own. Each
    band is folded once."""
    from .emit import serialize_band
    from .jacobian import JacEntry

    shapes = shapes or {}

    def sh(v):
        return list(shapes.get(v) or [])

    fs = [_fold_band(en.band, co, sh(en.v)) for en in es]
    if all(b is None for b in fs):
        return es
    out: list = []
    seen: set = set()
    run = None
    for en, b in zip(es, fs, strict=True):
        e2 = JacEntry(en.u, en.v, en.band if b is None else b)
        if not co:
            key = (en.u, en.v)
            if run != key:
                run = key
                seen = set()
            k = stable_json(serialize_band(replace(e2, band=replace(e2.band, coef=None))))
            if k in seen:
                continue
            seen.add(k)
        out.append(e2)
    return out

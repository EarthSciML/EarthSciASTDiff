"""Structure-only entries through a recurrence (spec §2.1): coalescing the
pieces a composition left apart (the reference's coalesce.jl). Composed
through a transfer (§4.5), one band of an inner definition split at its
breakpoints gives one composite per piece; where the composites read the
same column cells, the pieces differ only in their ``where`` guards. Their
points are the union of the guards' points, which is again a box when the
pieces tile an interval: the bands are merged into it, exactly, never
padded. Only interval conjuncts of integer-valued index expressions merge
(adjacent integer intervals have no gap); conjuncts that hold everywhere (a
clamp's own bounds) are dropped from a merged guard. Python expands operator
references at load, so an index expression here never holds one."""

from __future__ import annotations

from dataclasses import replace

from earthsci_ast.esm_types import ExprNode

from .expr_helpers import op, skey
from .reductions import conj_list, conjuncts

INF_LO = -(2**61)
INF_HI = 2**61 - 1


def _isint(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _static_range(e):
    if _isint(e):
        return (e, e)
    if isinstance(e, ExprNode) and e.op in ("min", "max") and e.args:
        rs = [_static_range(a) for a in e.args]
        f = min if e.op == "min" else max
        return (f(r[0] for r in rs), f(r[1] for r in rs))
    return (INF_LO, INF_HI)


def _tautology(c) -> bool:
    if not (isinstance(c, ExprNode) and len(c.args) == 2 and c.op in ("<=", ">=", "<", ">")):
        return False
    a, b = (c.args[0], c.args[1]) if c.op in ("<=", "<") else (c.args[1], c.args[0])
    (_, ha), (lb, _) = _static_range(a), _static_range(b)
    if ha >= INF_HI or lb <= INF_LO:
        return False
    return ha <= lb if c.op in ("<=", ">=") else ha < lb


def _int_valued(e, ints: set) -> bool:
    if _isint(e):
        return True
    if isinstance(e, str):
        return e in ints
    if not isinstance(e, ExprNode):
        return False
    if e.op in ("floor", "ceil"):
        return True
    if e.op in ("+", "-", "*", "neg", "min", "max", "abs"):
        return all(_int_valued(a, ints) for a in e.args)
    return False


_FLIP = {"<=": ">=", ">=": "<=", "<": ">", ">": "<", "==": "=="}


def _interval(c, ints: set):
    if not (isinstance(c, ExprNode) and len(c.args) == 2 and c.op in ("<=", ">=", "<", ">", "==")):
        return None
    a, b = c.args
    if _isint(b) and not _isint(a):
        e, v, o = a, b, c.op
    elif _isint(a) and not _isint(b):
        e, v, o = b, a, _FLIP[c.op]
    else:
        return None
    if not _int_valued(e, ints):
        return None
    if o == ">=":
        return (e, v, INF_HI)
    if o == ">":
        return (e, v + 1, INF_HI)
    if o == "<=":
        return (e, INF_LO, v)
    if o == "<":
        return (e, INF_LO, v - 1)
    return (e, v, v)


def _fkey(b) -> str:
    return repr((b.rows, b.ridx, [skey(c) for c in b.cidx], b.contracted, b.join))


def _coalesce_indexed(bs: list):
    """``coalesce_guards`` with each surviving band's position; ``None``
    when nothing merges."""
    if len(bs) < 2:
        return None
    groups: dict = {}
    for k, b in enumerate(bs):
        if b.guard is not None:
            groups.setdefault(_fkey(b), []).append(k)
    repl: dict = {}
    drop: set = set()
    for ks in groups.values():
        if len(ks) < 2:
            continue
        exprs: dict = {}
        order: dict = {}
        rest: dict = {}
        classes: dict = {}
        for k in ks:
            b = bs[k]
            ints = {r for r in b.ridx if isinstance(r, str)} | {n for n, _, _ in b.contracted}
            iv: dict = {}
            ord_: list = []
            rs: list = []
            for c in conjuncts(b.guard):
                if _tautology(c):
                    continue
                t = _interval(c, ints)
                if t is None:
                    rs.append(c)
                    continue
                e, lo, hi = t
                ke = skey(e)
                exprs[ke] = e
                if ke not in iv:
                    ord_.append(ke)
                l0, h0 = iv.get(ke, (INF_LO, INF_HI))
                iv[ke] = (max(l0, lo), min(h0, hi))
            order[k] = ord_
            rest[k] = rs
            ck = (tuple(sorted(skey(c) for c in rs)), tuple(sorted(iv)))
            classes.setdefault(ck, []).append([iv, [k]])
        for (_, dims), boxes in classes.items():
            changed = True
            while changed and len(boxes) > 1:
                changed = False
                for d in dims:
                    # boxes equal on every other dimension, swept along `d`
                    lines: dict = {}
                    for bx in boxes:
                        key = tuple(bx[0][x] for x in dims if x != d)
                        lines.setdefault(key, []).append(bx)
                    out = []
                    for line in lines.values():
                        line.sort(key=lambda bx: (bx[0][d][0], bx[0][d][1], min(bx[1])))
                        cur = line[0]
                        for bx in line[1:]:
                            (lo, hi), (clo, chi) = bx[0][d], cur[0][d]
                            if lo <= chi + 1:
                                cur[0][d] = (clo, max(chi, hi))
                                cur[1].extend(bx[1])
                                changed = True
                            else:
                                out.append(cur)
                                cur = bx
                        out.append(cur)
                    boxes = out
            for iv, members in boxes:
                if len(members) < 2:
                    continue
                k0 = min(members)
                cs = list(rest[k0])
                for ke in order[k0]:
                    lo, hi = iv[ke]
                    e = exprs[ke]
                    if lo == hi:
                        cs.append(op("==", e, lo))
                    else:
                        if lo > INF_LO:
                            cs.append(op(">=", e, lo))
                        if hi < INF_HI:
                            cs.append(op("<=", e, hi))
                repl[k0] = replace(bs[k0], guard=conj_list(cs))
                drop.update(m for m in members if m != k0)
    if not repl:
        return None
    return [(k, repl.get(k, b)) for k, b in enumerate(bs) if k not in drop]


def coalesce_guards(bs: list) -> list:
    """The bands of one merge group (one row equation, one column), with the
    pieces that differ only in their ``where`` coalesced; the same list when
    nothing merges. Each merged box takes the place of its first piece."""
    got = _coalesce_indexed(bs)
    return bs if got is None else [b for _, b in got]


def coalesce_entries(es: list) -> list:
    """``coalesce_guards`` for an entry list (a recurrence's rows, or the
    bands of ``dV/dx``), each row and column a group of its own: the list as
    it was when nothing merges, else each merged box in the place of its
    first piece."""
    from .jacobian import JacEntry

    groups: dict = {}
    for k, en in enumerate(es):
        groups.setdefault((en.u, en.v), []).append(k)
    keep: dict = {}
    dropped: set = set()
    touched = False
    for ks in groups.values():
        got = _coalesce_indexed([es[k].band for k in ks])
        if got is None:
            continue
        touched = True
        alive = {ks[j] for j, _ in got}
        dropped.update(k for k in ks if k not in alive)
        for j, b in got:
            keep[ks[j]] = b
    if not touched:
        return es
    return [
        JacEntry(en.u, en.v, keep.get(k, en.band)) for k, en in enumerate(es) if k not in dropped
    ]

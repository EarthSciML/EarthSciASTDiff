"""Prefix and suffix products in derived documents (spec §3.5.1) — scans.jl.

The derivative of a product reduction ``Π_c b(o, c)`` weights each term's
derivative by the exclusion product ``E(o, c) = Π_{c' ≠ c} b(o, c')`` (§3.5),
which costs one factor per term of the window for each term. A derived
document (§8.1, §9.1) instead reads ``E(o, X)`` as ``L(o, X) · R(o, X)``, the
exclusive forward and reverse scans of the same factors, each an observed
that an evaluator sweeps once (esm-spec §4.3.1) and every read shares. The
rewrite works on the written model, where the binders and gates around each
exclusion product are explicit. Blocks (§4) keep ``E``.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .expr_helpers import stable_json

_FIELDS = ("args", "expr", "filter", "values")


@dataclass
class _Binder:
    names: list
    ranges: dict
    usable: bool = True


@dataclass
class _Scope:
    binders: list = field(default_factory=list)
    gates: list = field(default_factory=list)  # (predicate, arm), outermost first

    def binder_of(self, name: str) -> _Binder | None:
        for b in reversed(self.binders):
            if name in b.ranges:
                return b
        return None

    def poisoned(self) -> _Scope:
        return _Scope([_Binder(b.names, b.ranges, False) for b in self.binders], list(self.gates))


@dataclass
class _Candidate:
    key: str
    scope: str
    lscan: dict
    rscan: dict
    d: list  # (outer name, offset lo - 1 of its range)
    x: Any
    xoff: int  # the offset of c_p's range: a scan's positions count from 1
    n: int


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def product_scans(model: dict, index_sets: dict | None) -> None:
    """Rewrite the exclusion products of ``model`` (spec §3.5.1): every
    eligible one is read from a pair of scan observeds, declared and defined
    after the model's equations in code-point order of their names."""
    isets = index_sets if isinstance(index_sets, dict) else {}
    eqs = model.get("equations")
    if not isinstance(eqs, list):
        return
    uses: dict = {}
    defs: dict = {}

    def found(c: _Candidate):
        u = uses.setdefault(c.key, {"n": c.n, "lits": set(), "named": False})
        u["n"] = c.n
        if _is_int(c.x):
            u["lits"].add(c.x)
        else:
            u["named"] = True
        defs.setdefault(c.key, (c.scope, c.lscan, c.rscan))
        return None

    for eq in eqs:
        owner = _owner_scope(eq.get("lhs"))
        _walk(copy.deepcopy(eq.get("rhs")), _Scope(), owner, isets, found)
    variables = model.get("variables")
    taken = set(variables) if isinstance(variables, dict) else set()
    taken |= set(isets)
    names: dict = {}
    out: dict = {}
    for key in sorted(uses):
        u = uses[key]
        n = u["n"]
        reads = n if u["named"] else len(u["lits"])
        if 2 * n > reads * (n - 1):
            continue
        scope, lscan, rscan = defs[key]
        ln = _scan_name(scope, "_scanl_", lscan, taken)
        rn = _scan_name(scope, "_scanr_", rscan, taken)
        out[ln] = lscan
        out[rn] = rscan
        names[key] = (ln, rn)
    if not names:
        return

    def rewrite(c: _Candidate):
        nm = names.get(c.key)
        return None if nm is None else _reads(nm[0], nm[1], c.d, c.x, c.xoff)

    for eq in eqs:
        owner = _owner_scope(eq.get("lhs"))
        if "rhs" in eq:
            r = _walk(eq["rhs"], _Scope(), owner, isets, rewrite)
            if r is not None:
                eq["rhs"] = {"op": "*", "args": r}
    if isinstance(variables, dict):
        for n in sorted(out):
            variables[n] = {"type": "unknown"}
    for n in sorted(out):
        eqs.append({"lhs": n, "rhs": out[n]})


def _owner_scope(lhs) -> str:
    """The component prefix (through its last ``.``) of an equation's subject."""
    name = ""
    if isinstance(lhs, str):
        name = lhs
    elif isinstance(lhs, dict):
        a = lhs.get("args")
        if isinstance(a, list) and a and isinstance(a[0], str):
            name = a[0]
    k = name.rfind(".")
    return name[: k + 1] if k >= 0 else ""


def _scan_name(scope: str, pre: str, rhs: dict, taken: set) -> str:
    h = hashlib.sha256(stable_json(rhs).encode("utf-8")).hexdigest()[:16]
    n = f"{scope}{pre}{h}"
    while n in taken:
        n += "_"
    taken.add(n)
    return n


def _position(v, off: int):
    """A position along a range whose lowest value is ``off + 1``."""
    if off == 0:
        return v
    if _is_int(v):
        return v - off
    return {"op": "-", "args": [v, off]}


def _reads(ln: str, rn: str, d: list, x, xoff: int) -> list:
    pos = [_position(nm, off) for nm, off in d]
    return [{"op": "index", "args": [nm, *pos, _position(x, xoff)]} for nm in (ln, rn)]


def _walk(x, sc: _Scope, owner: str, isets: dict, visit: Callable) -> list | None:
    """Walk ``x`` in scope ``sc``. ``visit`` sees every exclusion product that
    qualifies and returns the reads that replace it, if any; ``_walk`` returns
    those reads when ``x`` itself is replaced, for its parent to splice into a
    ``*`` (or wrap in one)."""
    if not isinstance(x, dict) or not isinstance(x.get("op"), str):
        return None
    op = x["op"]
    c = _candidate(x, sc, owner, isets)
    if c is not None:
        r = visit(c)
        if r is not None:
            return r
    if op in ("apply_operator", "apply_expression_template"):
        return None
    if op == "faq":
        b = _binder(x)
        inner = _Scope(list(sc.binders), list(sc.gates))
        if b is not None:
            b.usable = x.get("join") is None
            inner.binders.append(b)
        if "filter" in x:
            _child(x, "filter", inner, owner, isets, visit)
        f = x.get("filter")
        if f is not None:
            inner.gates.append((f, True))
        if "expr" in x:
            _child(x, "expr", inner, owner, isets, visit)
    elif op == "ifelse":
        a = x.get("args")
        if isinstance(a, list) and len(a) == 3:
            p = copy.deepcopy(a[0])
            _child(a, 0, sc, owner, isets, visit)
            _child(a, 1, _Scope(list(sc.binders), [*sc.gates, (p, True)]), owner, isets, visit)
            _child(a, 2, _Scope(list(sc.binders), [*sc.gates, (p, False)]), owner, isets, visit)
    elif op == "makearray":
        vs = x.get("values")
        if isinstance(vs, list):
            lazy = sc.poisoned()
            for k in range(len(vs)):
                _child(vs, k, lazy, owner, isets, visit)
    elif op in ("and", "or"):
        a = x.get("args")
        if isinstance(a, list):
            lazy = sc.poisoned()
            for k in range(len(a)):
                _child(a, k, sc if k == 0 else lazy, owner, isets, visit)
    else:
        a = x.get("args")
        if isinstance(a, list):
            out = []
            for v in a:
                r = _walk(v, sc, owner, isets, visit)
                if r is None:
                    out.append(v)
                elif op == "*":
                    out.extend(r)
                else:
                    out.append({"op": "*", "args": r})
            a[:] = out
    return None


def _child(parent, k, sc, owner, isets, visit) -> None:
    """``_walk`` at a position that is not an operand of a ``*``: a replaced
    node becomes a ``*`` of its reads."""
    r = _walk(parent[k], sc, owner, isets, visit)
    if r is not None:
        parent[k] = {"op": "*", "args": r}


def _binder(m: dict) -> _Binder | None:
    ranges = m.get("ranges")
    if not isinstance(ranges, dict):
        return None
    oidx = m.get("output_idx")
    names = (
        [s for s in oidx if isinstance(s, str) and s in ranges] if isinstance(oidx, list) else []
    )
    names += sorted(k for k in ranges if k not in names)
    return _Binder(names, dict(ranges))


def _interval(r, isets: dict):
    """The integer interval a range spans: ``[lo, hi]``, or ``{"from": S}`` of
    a set ``S`` with an integer size and no ``of`` (not ragged)."""
    if isinstance(r, list) and len(r) == 2:
        if _is_int(r[0]) and _is_int(r[1]):
            return r[0], r[1]
        return None
    if isinstance(r, dict) and len(r) == 1 and isinstance(r.get("from"), str):
        s = isets.get(r["from"])
        if not isinstance(s, dict) or "of" in s or not _is_int(s.get("size")):
            return None
        return 1, s["size"]
    return None


def _names_in(x, acc: set) -> set:
    """Every string an expression reads (variables and index names alike)."""
    if isinstance(x, str):
        acc.add(x)
    elif isinstance(x, list):
        for v in x:
            _names_in(v, acc)
    elif isinstance(x, dict):
        for k in _FIELDS:
            if k in x:
                _names_in(x[k], acc)
    return acc


def _candidate(m: dict, sc: _Scope, owner: str, isets: dict) -> _Candidate | None:
    """The exclusion product at ``m``, if it is one the scans can replace in
    scope ``sc`` (spec §3.5.1, "When")."""
    if m.get("op") != "faq" or m.get("reduce") != "*":
        return None
    if m.get("semiring") is not None or m.get("join") is not None:
        return None
    oidx = m.get("output_idx")
    if oidx is not None and (not isinstance(oidx, list) or oidx):
        return None
    ranges = m.get("ranges")
    if not isinstance(ranges, dict) or len(ranges) != 1:
        return None
    ((cp, crange),) = ranges.items()
    f = m.get("filter")
    if not isinstance(f, dict) or f.get("op") != "!=":
        return None
    fa = f.get("args")
    if not isinstance(fa, list) or len(fa) != 2 or fa[0] != cp:
        return None
    x = fa[1]
    iv = _interval(crange, isets)
    if iv is None:
        return None
    lo, hi = iv
    n = hi - lo + 1
    if n < 1:
        return None
    if _is_int(x):
        if x < lo or x > hi:
            return None
    elif isinstance(x, str):
        b = sc.binder_of(x)
        if b is None or not b.usable:
            return None
        bx = _interval(b.ranges[x], isets)
        if bx is None or bx[0] < lo or bx[1] > hi:
            return None
    else:
        return None
    body = m.get("expr")
    if body is None:
        return None
    read = _names_in(body, set())
    read.discard(cp)
    dset = {s for s in read if sc.binder_of(s) is not None}
    if any(not sc.binder_of(s).usable for s in dset):
        return None
    d: list = []
    for k, b in enumerate(sc.binders):
        for nm in b.names:
            innermost = not any(nm in c.ranges for c in sc.binders[k + 1 :])
            if innermost and nm in dset and nm not in d:
                d.append(nm)
    for p, _ in sc.gates:
        if any(sc.binder_of(s) is not None and s not in d for s in _names_in(p, set())):
            return None
    g = copy.deepcopy(body)
    for p, arm in reversed(sc.gates):
        g = {"op": "ifelse", "args": [p, g, 1] if arm else [p, 1, g]}
    allnames = _names_in(m, set()) | {cp}
    cs = cp + "_s"
    while cs in allnames or cs in d:
        cs += "_s"
    rng = {}
    doff = []
    for nm in d:
        r = sc.binder_of(nm).ranges[nm]
        iv = _interval(r, isets)
        if iv is None:
            return None
        doff.append((nm, iv[0] - 1))
        rng[nm] = r
    rng[cs] = crange
    rng[cp] = crange

    def scan(cmp):
        return {
            "op": "faq",
            "args": [],
            "output_idx": [*d, cs],
            "ranges": copy.deepcopy(rng),
            "filter": {"op": cmp, "args": [cp, cs]},
            "reduce": "*",
            "expr": copy.deepcopy(g),
        }

    lscan, rscan = scan("<"), scan(">")
    return _Candidate(owner + "\0" + stable_json(lscan), owner, lscan, rscan, doff, x, lo - 1, n)

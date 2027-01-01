"""Hash-consed template CSE over emitted band coefficients (cse.jl).

Deterministic and byte-compatible with the Julia reference: the same
extraction rule and naming (esm-jacobian-spec §4.1) — the cross-runtime
block goldens pin it.
"""

from __future__ import annotations

import math
import struct

from earthsci_ast.esm_types import Expr, ExprNode
from earthsci_ast.expr_walk import iter_children, map_children

from .bands import _range_parents
from .expr_helpers import key_json, ser_expr
from .inline import binders


def _leaf_key(e: Expr) -> str:
    """A leaf by value, as the reference keys it: an integer is not a float
    (``1`` is not ``1.0``), ``0.0`` is not ``-0.0``, and every NaN is one
    leaf. (``ser_expr`` writes an integral float as an integer.) Never starts
    with ``{``, so it cannot meet a shell key."""
    if isinstance(e, float):
        return "f:nan" if math.isnan(e) else "f:" + struct.pack(">d", e).hex()
    if isinstance(e, int):
        return f"i:{e}"
    if isinstance(e, str):
        return "v:" + e
    return key_json(ser_expr(e))


_SCALAR_SLOTS = ("lower", "upper", "expr", "filter")


def cse_children(e: ExprNode) -> list[Expr]:
    """The child slots of ``e`` in the order of esm-jacobian-spec §4.1:
    ``args``, ``lower``, ``upper``, ``expr``, ``filter``, ``values``,
    ``key``, ``bindings`` by ascending key. Fixed by the
    spec, not by ``map_children`` (which visits a map in insertion order), so
    every binding numbers subtrees alike. Raises if ``iter_children`` reaches a
    child this list misses (a field a newer EarthSciAST added)."""
    cs: list[Expr] = list(e.args or ())
    for f in _SCALAR_SLOTS:
        c = getattr(e, f, None)
        if c is not None:
            cs.append(c)
    cs.extend(getattr(e, "values", None) or ())
    kx = getattr(e, "key", None)
    if kx is not None:
        cs.append(kx)
    b = getattr(e, "bindings", None)
    if b:
        cs.extend(b[k] for k in sorted(b))
    if sum(1 for _ in iter_children(e)) != len(cs):
        raise ValueError(
            f"cse_templates: `{e.op}` node has an expression child outside the "
            "child slots of esm-jacobian-spec §4.1"
        )
    return cs


class _CSEIndex:
    """Every structurally distinct subtree with an id (1-based), in
    first-encounter post-order over the child slots of :func:`cse_children`,
    so a child's id is smaller than its parent's. A node is keyed by its shell
    (each child a placeholder carrying its id), O(node fields) per node, and
    memoized by identity: a subtree the inputs share in memory is walked
    once. The walk is iterative, so a deep chain costs no stack."""

    def __init__(self):
        self.ids: dict[str, int] = {}
        self.reps: list[Expr] = []
        self.kids: list[list[int]] = []
        self.nnodes: list[int] = []
        self.memo: dict[int, int] = {}  # id(node) -> id; the inputs outlive the index

    def _fresh(self, key: str, e: Expr, kids: list[int]) -> int:
        got = self.ids.get(key)
        if got is None:
            self.reps.append(e)
            self.kids.append(kids)
            self.nnodes.append(1 + sum(self.nnodes[c - 1] for c in kids))
            got = self.ids[key] = len(self.reps)
        return got

    def child_id(self, c: Expr) -> int:
        """The id of an already-interned child."""
        if isinstance(c, ExprNode):
            return self.memo[id(c)]
        return self.ids[_leaf_key(c)]

    def intern(self, e: Expr) -> int:
        if not isinstance(e, ExprNode):
            return self._fresh(_leaf_key(e), e, [])
        got = self.memo.get(id(e))
        if got is not None:
            return got
        # frame: [node, child slots, their ids so far]
        stack: list[tuple[ExprNode, list[Expr], list[int]]] = [(e, cse_children(e), [])]
        while True:
            n, cs, kids = stack[-1]
            if len(kids) < len(cs):
                c = cs[len(kids)]
                if isinstance(c, ExprNode):
                    got = self.memo.get(id(c))
                    if got is None:
                        stack.append((c, cse_children(c), []))
                    else:
                        kids.append(got)
                else:
                    kids.append(self._fresh(_leaf_key(c), c, []))
                continue
            stack.pop()
            # the shell: every child a placeholder carrying its id (matched by
            # identity / value, so map_children's own visiting order is moot)
            key = key_json(ser_expr(map_children(n, lambda c: f"__cse⟦{self.child_id(c)}⟧")))
            got = self._fresh(key, n, kids)
            self.memo[id(n)] = got
            if not stack:
                return got
            stack[-1][2].append(got)


def _conditional_subtrees(t, roots, min_nodes, conditions):
    """Find subtrees read only through a lazy operand of some coefficient."""
    n = len(t.reps)
    eager_slots = [
        1 if isinstance(r, ExprNode) and r.op in ("ifelse", "and", "or") else len(kids)
        for r, kids in zip(t.reps, t.kids, strict=True)
    ]
    # Share reachability over all roots first. Only candidates reached both
    # eagerly and lazily need a coefficient-specific check.
    eager, lazy = [False] * (n + 1), [False] * (n + 1)
    for root in roots:
        eager[root] = True
    for node in range(n, 0, -1):
        kids, split = t.kids[node - 1], eager_slots[node - 1]
        for k in kids[:split]:
            eager[k] |= eager[node]
            lazy[k] |= lazy[node]
        for k in kids[split:]:
            lazy[k] |= eager[node] or lazy[node]
    inline, mixed = [False] * n, [False] * (n + 1)
    for i, r in enumerate(t.reps):
        if (
            lazy[i + 1]
            and t.nnodes[i] + (3 if i in conditions else 0) >= min_nodes
            and isinstance(r, ExprNode)
            and r.op != "apply_expression_template"
        ):
            inline[i] = not eager[i + 1]
            mixed[i + 1] = eager[i + 1]
    if not any(mixed):
        return inline

    # Cache which shared subgraphs can reach a mixed candidate. The eager
    # walk needs only those candidates and the guards that can defer them.
    contains_mixed, eager_work = [False] * (n + 1), [False] * (n + 1)
    scan_root = [0] * (n + 1)
    for i, kids in enumerate(t.kids):
        split = eager_slots[i]
        eager_kids = kids[:split]
        contains_mixed[i + 1] = mixed[i + 1] or any(contains_mixed[k] for k in kids)
        if any(contains_mixed[k] for k in kids[split:]):
            scan_root[i + 1] = i + 1
        else:
            child = next((k for k in eager_kids if scan_root[k]), None)
            if child is not None:
                # A sibling with eager work may make a lazy candidate safe.
                scan_root[i + 1] = (
                    scan_root[child]
                    if all(k == child or not eager_work[k] for k in eager_kids)
                    else i + 1
                )
        eager_work[i + 1] = (
            mixed[i + 1] or scan_root[i + 1] != 0 or any(eager_work[k] for k in eager_kids)
        )
    visited = [0] * (n + 1)
    for root in dict.fromkeys(scan_root[r] for r in roots):
        if root == 0:
            continue
        stack, branches = [root], []
        while stack:
            k = stack.pop()
            if visited[k] == root or not eager_work[k]:
                continue
            visited[k] = root
            kids, split = t.kids[k - 1], eager_slots[k - 1]
            stack.extend(kids[:split])
            branches.extend(kids[split:])
        while branches:
            k = branches.pop()
            if visited[k] == root or not contains_mixed[k]:
                continue
            visited[k] = root
            inline[k - 1] |= mixed[k]
            branches.extend(t.kids[k - 1])
    return inline


def _loop_bound_subtrees(t):
    """The subtrees with an occurrence under a loop of a coefficient's own that
    binds an index they read, such as a term of an inner sum. An observed has
    only the axes of the band, and no value for that index."""
    n = len(t.reps)
    own = [set(binders(r)) if isinstance(r, ExprNode) else set() for r in t.reps]
    names = set().union(*own)
    if not names:
        return [False] * n
    none: frozenset[str] = frozenset()
    reads = [none] * n  # the indices of `names` each reads, less its own
    for i, r in enumerate(t.reps):
        if isinstance(r, str):
            reads[i] = names & {r}
        elif isinstance(r, ExprNode):
            s = none.union(*(reads[k - 1] for k in t.kids[i]))
            for rg in (r.ranges or {}).values():
                s = s.union(names.intersection(_range_parents(rg)))
            reads[i] = s - own[i]
    bound = [False] * n
    around: list[set[str]] = [set() for _ in range(n)]  # the indices bound around some occurrence
    for i in range(n - 1, -1, -1):
        bound[i] = not reads[i].isdisjoint(around[i])
        inner = around[i]
        inner.update(own[i])
        if inner:
            for k in t.kids[i]:
                if reads[k - 1]:
                    around[k - 1] |= inner
    return bound


def cse_templates(
    exprs: list[Expr],
    min_nodes: int = 12,
    prefix: str = "jt",
    *,
    support_conditions: tuple[Expr, ...] | None = None,
    observed: bool | None = None,
):
    """Extract repeated subtrees by the rule of esm-jacobian-spec §4.1 (the
    reference's cse.jl). Every distinct subtree is visited once, largest
    first (ties in first-encounter order); its count is its number of
    occurrences left once every larger extracted subtree is a reference whose
    body is kept once; one of at least ``min_nodes`` nodes that still counts
    at least 2 is extracted and named ``<prefix><k>`` in visiting order.
    Returns (templates: {name: body}, rewritten exprs).

    With ``observed`` (by default, with ``support_conditions``), the extracted
    subtrees are to be variables rather than fragments put back where they
    were, and a subtree that reads an index bound by a loop around it inside
    its input stays where it is."""
    t = _CSEIndex()
    roots = [t.intern(e) for e in exprs]
    n = len(t.reps)
    # largest first; sorted() is stable, so ties keep id order (equal sizes
    # cannot contain one another: the tie order only decides names)
    order = sorted(range(n), key=lambda i: -t.nnodes[i])
    uses = [0] * n
    # Count support reads that survive extraction of an enclosing guard.
    # For repeated support tests, include the three other nodes of the ifelse.
    conditions = set()
    for cond in support_conditions or ():
        i = t.child_id(cond) - 1
        if uses[i]:
            conditions.add(i)
        uses[i] += 1
    # Even an empty support list selects product observed hoisting.
    inline = (
        [False] * n
        if support_conditions is None
        else _conditional_subtrees(t, roots, min_nodes, conditions)
    )
    if support_conditions is not None if observed is None else observed:
        inline = [a or b for a, b in zip(inline, _loop_bound_subtrees(t), strict=True)]
    for r in roots:
        uses[r - 1] += 1
    name: list[str | None] = [None] * n
    names: list[int] = []
    for i in order:
        # nothing from here on is large enough to extract, and a count only
        # decides extraction, so the rest need no counts
        if t.nnodes[i] + (3 if conditions else 0) < min_nodes:
            break
        r = t.reps[i]
        cand = (
            not inline[i]
            and uses[i] >= 2
            and t.nnodes[i] + (3 if i in conditions else 0) >= min_nodes
            and isinstance(r, ExprNode)
            and r.op != "apply_expression_template"
        )
        if cand:
            names.append(i)
            name[i] = f"{prefix}{len(names)}"
        w = 1 if cand else uses[i]
        for k in t.kids[i]:
            uses[k - 1] += w
    if not names:
        return {}, list(exprs)
    # rewrite bottom-up in id order (children first)
    body: list[Expr] = []
    out: list[Expr] = []
    for i in range(n):
        r = t.reps[i]
        b = _rebuild(t, r, out) if isinstance(r, ExprNode) and t.kids[i] else r
        body.append(b)
        nm = name[i]
        out.append(b if nm is None else ExprNode(op="apply_expression_template", args=[], name=nm))
    templates = {name[i]: body[i] for i in names}
    return templates, [out[r - 1] for r in roots]


def _rebuild(t: _CSEIndex, r: ExprNode, out: list[Expr]) -> Expr:
    """``r`` with each operator child replaced by what its id rewrote to; ``r``
    itself (no copy) when no child changed. Leaves are never extracted, so
    they stay."""

    def repl(c: Expr) -> Expr:
        return out[t.memo[id(c)] - 1] if isinstance(c, ExprNode) else c

    if all(repl(c) is c for c in iter_children(r)):
        return r
    return map_children(r, repl)


def expand_templates(e: Expr, registry: dict[str, Expr]) -> Expr:
    if not isinstance(e, ExprNode):
        return e
    if e.op == "apply_expression_template":
        if e.name is None or e.name not in registry:
            raise ValueError(
                f"apply_expression_template reference `{e.name}` not in the "
                "block's expression_templates"
            )
        return expand_templates(registry[e.name], registry)
    return map_children(e, lambda x: expand_templates(x, registry))

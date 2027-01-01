"""Sum terms (sum_terms.jl, esm-jacobian-spec.md §9.3): the part of a sum's
summand that reads the columns, made an array over the indices it uses.

A summand ``w · g``, ``g`` reading a field at several cells (an interpolation's
source values with their edge rules) under weights ``w`` that read none, has
one band per read, each with the whole ``w``: the reverse sweep computes the
weighted sum of the cotangent once per read. Here ``g`` is an observed of its
own, over exactly the indices it uses. Its cotangent is that weighted sum,
computed once, and each read takes its share from there.

(This binding's loader expands operator references, so the sums inside the
definitions of one are here sums of the equation that uses it.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from math import prod

from earthsci_ast.esm_types import Equation, ExprNode, ModelVariable
from earthsci_ast.expression import map_children

from .bands import Ctx, _bound_names, _range_of
from .clip import _uniform
from .emit import _lhs_subject
from .expr_helpers import op, ser_expr, skey
from .inline import binders, subst_free
from .recurrence import free_vars
from .reductions import fresh
from .system import SysView, _iset_size

# The most cells of an array of sum terms per cell of the arrays it reads.
TERM_CELLS = 8


@dataclass
class _Around:
    """The indices bound around an expression, outermost first, and those a
    branch around it selects points by."""

    names: list[str] = field(default_factory=list)
    spec: dict = field(default_factory=dict)
    gated: set[str] = field(default_factory=set)

    def within(self, e: ExprNode) -> _Around:
        names = [n for n in e.output_idx or [] if isinstance(n, str)]
        names += [n for n in binders(e) if n not in names]
        spec = {**self.spec, **{n: (e.ranges or {}).get(n) for n in names}}
        gated = self.gated - set(names)
        return _Around([n for n in self.names if n not in names] + names, spec, gated)

    def range(self, n: str, ctx: Ctx) -> tuple[int, int] | None:
        """The static range of index ``n``."""
        r = self.spec.get(n)
        if isinstance(r, dict):
            static = r.get("from") in ctx.index_sets and not r.get("of")
        else:
            static = (
                isinstance(r, (list, tuple))
                and len(r) == 2
                and all(isinstance(x, (int, float)) and x == int(x) for x in r)
            )
        return _range_of(r, ctx) if static else None


def _shifted(n: str, c: int):
    if c == 0:
        return n
    return op("+", n, c) if c > 0 else op("-", n, -c)


def _size(r: tuple[int, int]) -> int:
    return max(0, r[1] - r[0] + 1)


def _reads(e, act: set[str], out: dict[str, str]) -> dict[str, str]:
    """The distinct reads of the names ``act`` in scalar expression ``e``:
    canonical JSON -> name."""
    if isinstance(e, str):
        if e in act:
            out[e] = e
    elif isinstance(e, ExprNode):
        if e.op == "index" and isinstance(e.args[0], str):
            if e.args[0] in act:
                out[skey(e)] = e.args[0]
            for x in e.args[1:]:
                _reads(x, act, out)
        else:
            map_children(e, lambda c: (_reads(c, act, out), c)[1])
    return out


@dataclass
class _Walk:
    """The walk of one equation. ``act``: the names that depend on a column;
    ``make``: (value, extents) -> the name the array is read by."""

    ctx: Ctx
    act: set[str]
    make: object
    activity: dict[int, bool] = field(default_factory=dict)

    def reads_act(self, e) -> bool:
        if not isinstance(e, ExprNode):
            return isinstance(e, str) and e in self.act
        key = id(e)
        if key not in self.activity:
            if getattr(e, "int_var", None) in self.act or not self.act.isdisjoint(binders(e)):
                active = not self.act.isdisjoint(free_vars(e))
            else:
                active = e.wrt in self.act

                def visit(c):
                    nonlocal active
                    active = active or self.reads_act(c)
                    return c

                map_children(e, visit)
            self.activity[key] = active
        return self.activity[key]

    def plain_sum(self, e: ExprNode) -> bool:
        """Whether ``e`` is a ``faq`` that adds, without a filter or join."""
        return (
            e.op == "faq"
            and e.expr is not None
            and (e.reduce or "+") == "+"
            and (e.semiring or "sum_product") == "sum_product"
            and e.filter is None
            and e.join is None
        )

    def part(self, e, a: _Around):
        """The part of summand ``e`` that reads a column: through products,
        quotients, signs, sums and nested ``+`` reductions, in each of which it
        is linear and the only operand that reads one. ``(part, indices around
        it, how to write e with the part replaced)``."""
        if isinstance(e, ExprNode):
            on = [k for k, c in enumerate(e.args) if self.reads_act(c)]
            if (e.op in ("*", "+", "-") and len(on) == 1) or (e.op == "/" and on == [0]):
                k = on[0]
                part, b, put = self.part(e.args[k], a)
                return part, b, lambda x: op(e.op, *e.args[:k], put(x), *e.args[k + 1 :])
            if self.plain_sum(e) and not e.output_idx:
                part, b, put = self.part(e.expr, a.within(e))
                return part, b, lambda x: replace(e, args=[], expr=put(x))
        return e, a, lambda x: x

    def sum_terms(self, e: ExprNode, a: _Around):
        """The sum ``e`` with the array of its terms read, or ``None`` where
        the present form is kept (§9.3, the conditions)."""
        if not self.plain_sum(e):
            return None
        part, b, put = self.part(e.expr, a.within(e))
        if not isinstance(part, ExprNode):
            return None
        fv = free_vars(part)
        idx = [n for n in b.names if n in fv]
        if not idx or b.gated.intersection(idx) or _bound_names(part, set()).intersection(idx):
            return None
        reads = _reads(part, self.act, {})
        box = {n: b.range(n, self.ctx) for n in b.names}
        if len(reads) < 2 or any(box[n] is None for n in idx):
            return None
        ext = [_size(box[n]) for n in idx]
        cells = prod(ext)
        # the points the sum evaluates its terms at: at least those over the
        # indices nothing selects by
        points = prod(_size(r) for n, r in box.items() if n not in b.gated and r is not None)
        r = len(reads)
        if cells == 0 or r * cells >= (r - 1) * points:
            return None
        held = sum(prod(self.ctx.shapes.get(v) or []) for v in set(reads.values()))
        if cells > TERM_CELLS * held:
            return None
        from_one = {n: _shifted(n, box[n][0] - 1) for n in idx if box[n][0] != 1}
        value = ExprNode(
            op="faq",
            args=[],
            output_idx=list(idx),
            ranges={n: [1, x] for n, x in zip(idx, ext, strict=True)},
            expr=subst_free(part, from_one),
        )
        read = op("index", self.make(value, ext), *(_shifted(n, 1 - box[n][0]) for n in idx))
        return replace(e, args=[], expr=put(read))

    def lift_broadcasts(self, e):
        """Share a broadcast reduction outside index binders and branches."""
        if not isinstance(e, ExprNode):
            return e
        if e.op == "faq" and not e.output_idx and self.reads_act(e):
            return self.make(e, [])
        if e.op not in ("+", "-", "*", "/", "^", "makearray"):
            return e
        return map_children(e, self.lift_broadcasts)

    def lift(self, e, a: _Around):
        """``e`` with the sums inside it written through their terms' arrays."""
        if not isinstance(e, ExprNode) or not self.reads_act(e):
            return e
        if e.op == "faq":
            if e.filter is not None or e.join is not None:
                return e
            x = self.sum_terms(e, a)
            if x is not None or e.expr is None:
                return e if x is None else x
            return replace(e, args=[], expr=self.lift(e.expr, a.within(e)))
        if e.op == "ifelse":
            # The same lower corner must witness every enclosing branch.
            corner = {}
            for n in a.names:
                bounds = a.range(n, self.ctx)
                if bounds is None or not _size(bounds):
                    return e
                corner[n] = (bounds[0], bounds[0])
            truth = _uniform(e.args[0], corner)
            if truth is None:
                return e
            b = _Around(a.names, a.spec, a.gated | free_vars(e.args[0]))
            args = list(e.args)
            k = 1 if truth else 2
            args[k] = self.lift(args[k], b)
            return replace(e, args=args)
        return map_children(e, lambda c: self.lift(c, a))


def _active(targets: set[str], obs: dict) -> set[str]:
    """The names that depend on a target through the observed, the targets
    included."""
    readers: dict[str, list[str]] = {}
    for o, e in obs.items():
        for n in free_vars(e):
            readers.setdefault(n, []).append(o)
    act, work = set(targets), list(targets)
    while work:
        for o in readers.pop(work.pop(), ()):
            if o not in act:
                act.add(o)
                work.append(o)
    return act


def sum_view(sv: SysView, wrt: str, targets, obs: dict, ctx: Ctx, *, reverse: bool) -> SysView:
    """``sv`` with the sums of its equations written through their terms'
    arrays, each one more observed; ``sv`` itself when there is none."""
    from .eval_cse import jcax_name

    targets = set(targets)
    act = _active(targets, obs)
    if wrt == "forcing":
        act -= targets
    variables, index_sets = dict(sv.variables), dict(sv.index_sets)
    taken = {*variables, *index_sets}
    equations, extra = [], []
    made: dict[str, str] = {}
    count: dict[str, int] = {}

    def axis(n: int) -> str:
        nm = jcax_name(lambda a: a in index_sets and _iset_size(index_sets[a]) != n, n)
        index_sets.setdefault(nm, {"kind": "interval", "size": n})
        return nm

    for eq in sv.equations:
        if isinstance(eq.lhs, ExprNode) and eq.lhs.op == "ic":
            equations.append(eq)
            continue
        subject = _lhs_subject(ser_expr(eq.lhs)) or ""
        scope, dot, own = subject.rpartition(".")
        base = scope + dot + re.sub(r"[^A-Za-z0-9_]", "_", own)

        def make(value, ext, base=base):
            key = skey(value)
            if key not in made:
                count[base] = count.get(base, 0) + 1
                nm = made[key] = fresh(taken, f"{base}_terms{count[base]}", "_")
                variables[nm] = ModelVariable(type="unknown", shape=[axis(n) for n in ext])
                extra.append(Equation(lhs=nm, rhs=value))
            return made[key]

        walk = _Walk(ctx, act, make)
        rhs = walk.lift_broadcasts(eq.rhs) if ctx.shapes.get(subject) else eq.rhs
        if reverse:
            rhs = walk.lift(rhs, _Around())
        equations.append(eq if rhs is eq.rhs else replace(eq, rhs=rhs))
    if not extra:
        return sv
    return replace(sv, variables=variables, equations=equations + extra, index_sets=index_sets)

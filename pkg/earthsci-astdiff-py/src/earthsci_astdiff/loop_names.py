"""Loop symbols apart from the names around them (loop_names.jl).

In a model's equation a name that a node binds as a loop symbol denotes that
index everywhere under the node, whatever the component declares (esm-spec §4.3
"Shadowing"). The calculus reads names without asking: it looks for a site by
its name and substitutes index values by name. So the rule is settled where an
equation enters, by renaming the loop symbol: no loop symbol of a
:class:`~earthsci_astdiff.system.SysView` has the name of a variable or of
``t``, and nothing after it needs the rule.

The Julia and Rust bindings keep operator references, and there the opposite
rule holds in a definition's body: the parameter wins (esm-spec §9.6.3
constraint 5). This binding differentiates the expanded document, whose
expansion has applied that rule.

The rewrite is of the wire form, where a node's every field is in sight (a join
names loop symbols as strings), and only of an expression with such a loop
symbol: any other is returned as it is.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable
from typing import Any

from earthsci_ast.esm_types import Expr, ExprNode
from earthsci_ast.expr_walk import iter_children
from earthsci_ast.parse import _parse_expression as parse_expression

from .bands import _faq_axes
from .expr_helpers import ser_expr
from .inline import _GEN

_EXPRS = frozenset({"args", "values", "expr", "filter", "key", "lower", "upper"})
"""The fields of a node that hold expressions."""


def distinct_equations(eqs: list, variables: Iterable[str]) -> list:
    """The equations of a view as the calculus takes them: a right-hand side
    that reads the output symbols of its left-hand ``faq`` is a ``faq`` over
    them (§4.3: they are bound over the whole equation), and no loop symbol has
    the name of one of ``variables`` or of ``t``."""
    names = {str(n) for n in variables} | {"t"}
    return [_distinct_equation(eq, names) for eq in eqs]


def _distinct_equation(eq, names: set[str]):
    # new names clear of both sides, so that `faq{i}(y[i]) ~ faq{i}(…)` keeps
    # one name for its `i`
    lhs = distinct_loops(eq.lhs, names, eq.rhs)
    rhs = distinct_loops(_at_cells(_in_lhs_loops(eq.lhs, eq.rhs)), names, eq.lhs)
    if lhs is eq.lhs and rhs is eq.rhs:
        return eq
    return dataclasses.replace(eq, lhs=lhs, rhs=rhs)


def _in_lhs_loops(lhs: Expr, rhs: Expr) -> Expr:
    # `flatten` writes this form from EarthSciAST 0.23.1 on
    if not isinstance(lhs, ExprNode) or lhs.op != "faq":
        return rhs
    own = [s for s in lhs.output_idx or () if isinstance(s, str)]
    if not own or _names_read(rhs).isdisjoint(own):
        return rhs
    ranges = {n: r for n, r in (lhs.ranges or {}).items() if n in own}
    return ExprNode(op="faq", args=[], output_idx=list(lhs.output_idx), ranges=ranges, expr=rhs)


def _at_cells(rhs: Expr) -> Expr:
    """A right-hand ``faq`` with every ``faq`` operand of its body's elementwise
    operators that spans the same index sets read at the cell: an array operand
    is aligned by the names of its index sets (esm-spec §4.3.4)."""
    axes = _axes_of(rhs)
    if axes is None or len(set(axes)) < len(axes):
        return rhs

    cell = dict(zip(axes, rhs.output_idx, strict=True))

    def at(e: Expr) -> Expr:
        if not isinstance(e, ExprNode):
            return e
        if e.op == "faq":
            a = _axes_of(e)
            if a is None or len(a) != len(axes) or set(a) != cell.keys():
                return e
            return ExprNode(op="index", args=[e, *(cell[n] for n in a)])
        if e.op in ("index", "makearray") or e.expr is not None:
            return e
        args = [at(x) for x in e.args]
        if all(x is y for x, y in zip(args, e.args, strict=True)):
            return e
        return dataclasses.replace(e, args=args)

    body = at(rhs.expr)
    return rhs if body is rhs.expr else dataclasses.replace(rhs, expr=body)


def _axes_of(e: Expr) -> list[str] | None:
    return _faq_axes(e) if isinstance(e, ExprNode) and e.op == "faq" else None


def _names_read(e: Expr, bound: frozenset[str] = frozenset()) -> set[str]:
    """The names ``e`` reads that no loop around the read binds."""
    if isinstance(e, str):
        return set() if e in bound else {e}
    if not isinstance(e, ExprNode):
        return set()
    inner = bound | set(e.ranges or ()) | {s for s in e.output_idx or () if isinstance(s, str)}
    if e.var is not None:
        inner |= {e.var}
    return set().union(*(_names_read(c, inner) for c in iter_children(e)))


def distinct_loops(e: Expr, names: set[str], beside: Expr) -> Expr:
    """``e`` with every loop symbol that is one of ``names`` renamed, with the
    reads it binds. The new names are clear of ``beside`` too."""
    if not _binds_one_of(e, names):
        return e
    wire = ser_expr(e)
    taken = _strings(ser_expr(beside), _strings(wire, set(names)))
    return parse_expression(_renamed_wire(wire, names, taken, {}))


def _binds_one_of(e: Expr, names: set[str]) -> bool:
    """Whether a node of ``e`` binds one of ``names`` as a loop symbol."""
    seen: set[int] = set()
    pending = [e]
    while pending:
        x = pending.pop()
        if not isinstance(x, ExprNode) or id(x) in seen:
            continue
        seen.add(id(x))
        if (
            any(str(n) in names for n in x.ranges or ())
            or any(isinstance(n, str) and n in names for n in x.output_idx or ())
            or x.var in names
        ):
            return True
        pending.extend(iter_children(x))
    return False


def _strings(x: Any, acc: set[str]) -> set[str]:
    """``acc`` with every string and object key of a wire form added."""
    if isinstance(x, str):
        acc.add(x)
    elif isinstance(x, list):
        for y in x:
            _strings(y, acc)
    elif isinstance(x, dict):
        for k, v in x.items():
            acc.add(k)
            _strings(v, acc)
    return acc


def _loops(x: dict) -> list[str]:
    """The loop symbols a node binds, sorted."""
    own = {*(x.get("ranges") or ()), *(n for n in x.get("output_idx") or () if isinstance(n, str))}
    if isinstance(x.get("var"), str):
        own.add(x["var"])
    return sorted(own)


def _new_names(
    own: Iterable[str], names: Collection[str], taken: set[str], outer: Collection[str]
) -> dict[str, str]:
    """A new name for each of ``own`` that ``names`` holds, clear of ``taken``
    and ``outer``, spelled as the inliner's renamed indices are."""
    new: dict[str, str] = {}
    for n in own:
        if n not in names:
            continue
        base, k = _GEN.sub("", n), 1
        while (c := f"_c{k}_{base}") in taken or c in outer or c in new.values():
            k += 1
        new[n] = c
    return new


def _renamed_wire(x: Any, names: set[str], taken: set[str], ren: dict[str, str]) -> Any:
    if isinstance(x, str):
        return ren.get(x, x)
    if isinstance(x, list):
        return [_renamed_wire(y, names, taken, ren) for y in x]
    if not isinstance(x, dict):
        return x
    own = _loops(x)
    ren = {k: v for k, v in ren.items() if k not in own}
    ren |= _new_names(own, names, taken, ren.values())

    def sub(y: Any) -> Any:
        return _renamed_wire(y, names, taken, ren)

    def span(r: Any) -> Any:
        if isinstance(r, dict):
            return {k: _renamed_strings(v, ren) if k == "of" else v for k, v in r.items()}
        return sub(r)

    out = {}
    for k, v in x.items():
        if k in _EXPRS:
            out[k] = sub(v)
        elif k == "bindings" and v is not None:
            out[k] = {p: sub(b) for p, b in v.items()}
        elif k == "ranges" and v is not None:
            out[k] = {ren.get(n, n): span(r) for n, r in v.items()}
        elif k in ("output_idx", "var", "join"):
            out[k] = _renamed_strings(v, ren)
        else:
            out[k] = v
    return out


def _renamed_strings(x: Any, ren: dict[str, str]) -> Any:
    if isinstance(x, str):
        return ren.get(x, x)
    if isinstance(x, list):
        return [_renamed_strings(y, ren) for y in x]
    if isinstance(x, dict):
        # an `overlap` clause names factor variables, never a loop symbol
        return {k: v if k == "overlap" else _renamed_strings(v, ren) for k, v in x.items()}
    return x

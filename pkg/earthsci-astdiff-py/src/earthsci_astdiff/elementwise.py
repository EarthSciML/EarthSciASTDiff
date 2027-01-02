"""Operator applications given whole arrays (esm-spec §9.6.11), in one model
(elementwise.jl).

``twice(u, b)``, with ``twice(f, by) = 2 f - by`` and ``u`` an array, applies a
scalar definition elementwise: its element at a cell is the definition at
``u``'s element there. ``flatten`` writes that meaning into the equation, as a
``faq`` over the result's index sets whose body is the right-hand side read at
the cell, and every analysis here reads that form. A view of a single model is
built without ``flatten``, so the equations that hold such an application are
taken from the flattened model here. The rule and its broadcasting by index-set
name are EarthSciAST's; neither is repeated. This binding expands references at
load, and EarthSciAST marks the root of each expansion.
"""

from __future__ import annotations

import dataclasses

from earthsci_ast import FlattenedEquation, FlattenedSystem, flatten
from earthsci_ast.elementwise_lift import ElementwiseLiftError, lift_elementwise_applications
from earthsci_ast.esm_types import EsmFile, ExprNode
from earthsci_ast.expr_walk import iter_children, map_children
from earthsci_ast.expression import free_variables
from earthsci_ast.parse import _parse_expression as parse_expression
from earthsci_ast.serialize import _serialize_expression
from earthsci_ast.substitute import substitute

from .bands import BandError, _cell_names, _range_of

try:
    # a bare name that an application expanded to
    from earthsci_ast.esm_types import AppliedName
except ImportError:  # before EarthSciAST 0.23.2, a plain name, and never lifted

    class AppliedName(str): ...


# The operators whose operands the lift does not read at the cell (esm-spec
# §9.6.11, "Realization").
_NOT_CELLWISE = frozenset({"faq", "makearray", "const", "reshape", "transpose", "concat", "index"})


def _applied(e) -> bool:
    """Whether ``e`` holds, in elementwise position, the expansion of a
    reference whose definition has no array body."""
    if isinstance(e, AppliedName):
        return True
    if not isinstance(e, ExprNode):
        return False
    if e.template_origin is not None:
        return not (e.op == "makearray" or (e.op == "faq" and e.output_idx))
    return e.op not in _NOT_CELLWISE and any(_applied(a) for a in e.args)


def _whole_target(eq) -> tuple[bool, str] | None:
    """What a whole-array equation gives a value to: (differentiated, name)."""
    lhs = eq.lhs
    if isinstance(lhs, str):
        return False, str(lhs)
    if isinstance(lhs, ExprNode) and lhs.op == "D" and isinstance(lhs.args[0], str):
        return True, str(lhs.args[0])
    return None


def _may_be_elementwise(eq, variables: dict) -> bool:
    """Whether an equation may apply a definition elementwise: it holds an
    application in elementwise position, for a target that is not a scalar."""
    target = _whole_target(eq)
    var = None if target is None else variables.get(target[1])
    if var is None:
        return False
    scalar = target[0] if var.shape is None else not var.shape
    return not scalar and _applied(eq.rhs)


def lift_applications(file: EsmFile, name: str) -> list:
    """The equations of model ``name``, with each elementwise application
    lifted as ``flatten`` lifts it."""
    model = file.models[name]
    equations = list(model.equations)
    todo = [i for i, eq in enumerate(equations) if _may_be_elementwise(eq, model.variables)]
    if not todo or not any(v.shape for v in model.variables.values()):
        return equations
    if any("." in n for n in model.variables):
        # a flattened system written as one model is lifted already, and its
        # scoped names are not ones `flatten` takes in a declaration
        # (esm-spec §4.9.1.3)
        return equations
    others = tuple(f"{k}." for k in (*file.models, *(file.reaction_systems or {})) if k != name)
    if any(v.startswith(others) for eq in equations for v in _names(eq)):
        # the model reads another component of the file by its scoped name
        alone = dataclasses.replace(file, coupling=[])
    else:
        alone = dataclasses.replace(file, models={name: model}, reaction_systems={}, coupling=[])
    flat = refuse_whole_arrays(flatten(alone))
    prefix = f"{name}."
    lifted = {}
    for eq in flat.equations:
        target = _whole_target(eq)
        # a state the pointwise lift put on a grid is an array only there
        if target is None or target[1] in flat.lifted_shapes:
            continue
        if isinstance(eq.rhs, ExprNode) and eq.rhs.op == "faq":
            lifted[target[0], target[1].removeprefix(prefix)] = eq.rhs
    for i in todo:
        rhs = lifted.get(_whole_target(equations[i]))
        if rhs is not None:
            wire = _unscoped(_serialize_expression(rhs), prefix)
            equations[i] = dataclasses.replace(equations[i], rhs=parse_expression(wire))
    return equations


def _names(eq) -> set[str]:
    return free_variables(eq.lhs) | free_variables(eq.rhs)


def _unscoped(x, prefix: str):
    """A JSON value of the flattened model in the model's own names."""
    if isinstance(x, str):
        return x.removeprefix(prefix)
    if isinstance(x, list):
        return [_unscoped(v, prefix) for v in x]
    if isinstance(x, dict):
        return {k.removeprefix(prefix): _unscoped(v, prefix) for k, v in x.items()}
    return x


def refuse_whole_arrays(flat):
    """``flat``, refused when an application still reads a whole array where its
    definition reads a number. ``flatten`` leaves it so when there is no element
    it could give a cell: an argument without index sets, or over one the
    equation's target lacks (``array_shape_mismatch``, esm-spec §9.6.11). Its
    derivative at a cell does not exist either."""
    try:
        return lift_elementwise_applications(flat)
    except ElementwiseLiftError as e:
        raise BandError(str(e)) from e


# Applications the lift does not reach. An application is an elementwise array
# expression wherever it is written (esm-spec §9.6.11), and two places hold one
# that ``flatten`` leaves as it is: the value of a ``makearray`` region, and the
# array an ``index`` reads. Both are written here as the lift writes an
# equation, by lifting the equation of an array that the application defines.


def read_at_cells(equations: list, variables: dict, index_sets: dict, context, target_of) -> list:
    """``equations`` with each such application lifted. ``context()`` is the
    view's context, and ``target_of(eq)`` the name of the variable an equation
    gives a value to, or ``None``."""
    todo = [k for k, eq in enumerate(equations) if _unlifted(eq.rhs, {})]
    if not todo:
        return equations
    ctx = context()
    out = list(equations)
    # Only declarations without shapes need equations for axis inference.
    definitions = {
        eq.lhs: i
        for i, eq in enumerate(out)
        if isinstance(eq.lhs, str) and eq.lhs in variables and variables[eq.lhs].shape is None
    }
    for k in todo:
        eq = out[k]
        target = target_of(eq)
        lift = _Lift(variables, index_sets, out, definitions, ctx, target)
        rhs = lift.cells_of(eq.rhs, ctx.axes.get(target))
        out[k] = dataclasses.replace(eq, rhs=rhs)
    return out


def _unlifted(e, seen: dict[int, bool]) -> bool:
    """Whether ``e`` holds an application in one of the two places. An expansion
    shares its subtrees, so each is visited once."""
    if not isinstance(e, ExprNode):
        return False
    if id(e) not in seen:
        held = e.values if e.op == "makearray" else e.args[:1] if e.op == "index" else ()
        seen[id(e)] = any(map(_applied, held)) or any(_unlifted(c, seen) for c in iter_children(e))
    return seen[id(e)]


class _Lift:
    """The applications of one equation, for ``target``, lifted."""

    def __init__(self, variables, index_sets, equations, definitions, ctx, target) -> None:
        self.ctx = ctx
        self.target = target or "?"
        self.index_sets = index_sets
        self.variables = variables
        self.equations = equations
        self.definitions = definitions
        self.seen: dict[int, bool] = {}
        self.memo: dict = {}

    def lifted(self, value, axes):
        """``value`` as the definition of an array over ``axes`` (the union of
        its operands' index sets when ``None``) is lifted; ``value`` itself when
        nothing in it is."""
        name = "the value of `" + self.target + "`"
        like = next(iter(self.variables.values()))
        variables = {}
        reached = []
        pending = list(free_variables(value))
        while pending:
            v = pending.pop()
            if v in variables or v not in self.variables:
                continue
            variables[v] = self.variables[v]
            if v != self.target and v in self.definitions:
                i = self.definitions[v]
                reached.append(i)
                pending.extend(free_variables(self.equations[i].rhs))
        definitions = [
            FlattenedEquation(eq.lhs, eq.rhs, "")
            for eq in (self.equations[i] for i in sorted(reached))
        ]
        variables[name] = dataclasses.replace(like, shape=None if axes is None else list(axes))
        flat = FlattenedSystem(
            observed_variables=variables,
            equations=[*definitions, FlattenedEquation(name, value, "")],
            index_sets=self.index_sets,
        )
        return refuse_whole_arrays(flat).equations[-1].rhs

    def at_cells(self, value, faq):
        """``value`` lifted, over the index names the band calculus gives a cell."""
        if faq is value:
            raise BandError(
                f"array_shape_mismatch: equation of `{self.target}`: an operator application over "
                "whole arrays is the value of a `makearray` region of one cell (esm-spec §4.3.2)"
            )
        names = _cell_names(value, faq.output_idx)
        new = dict(zip(faq.output_idx, names, strict=True))
        return dataclasses.replace(
            faq,
            output_idx=names,
            ranges={new[o]: r for o, r in faq.ranges.items()},
            expr=substitute(faq.expr, new),
        )

    def cells_of(self, e, axes):
        """``e`` with every such application lifted. ``axes`` are the index sets
        of the array ``e`` is an elementwise part of, ``None`` when it names
        none."""
        if not isinstance(e, ExprNode) or not _unlifted(e, self.seen):
            return e
        key = (id(e), None if axes is None else tuple(axes))
        if key not in self.memo:
            self.memo[key] = self._cells_of(e, axes)
        return self.memo[key]

    def _cells_of(self, e, axes):
        if e.op == "makearray":
            values = [self.region(v, r, axes) for v, r in zip(e.values, e.regions, strict=True)]
            return dataclasses.replace(e, values=values)
        if e.op == "index":
            args = [self.cells_of(a, None) for a in e.args]
            if _applied(args[0]):
                args[0] = self.lifted(args[0], None)
            return dataclasses.replace(e, args=args)
        if e.op == "faq":
            axes = None
        return map_children(e, lambda c: self.cells_of(c, axes))

    def region(self, value, region, axes):
        """The value of a region whose dimensions are over ``axes``. A value
        spans the region's dimensions, or those of more than one cell (esm-spec
        §4.3.2)."""
        bounds = [_range_of(r, self.ctx) for r in region]
        shape = [hi - lo + 1 for lo, hi in bounds]
        if axes is not None and len(axes) != len(shape):
            axes = None

        def extents(names):
            return [self.ctx.index_sets.get(a) for a in names]

        def spanned(full):
            return [a for a, n in zip(axes, shape, strict=True) if full or n > 1]

        def walk(e):
            if not isinstance(e, (ExprNode, AppliedName)):
                return e
            if not _applied(e):
                if axes is None or e.op != "makearray" or not e.regions:
                    return self.cells_of(e, None)
                return self.cells_of(e, spanned(len(e.regions[0]) == len(shape)))
            # an operand no index can be pushed into keeps its own cells
            if _holds_makearray(e):
                return map_children(e, walk)
            e = self.cells_of(e, None)
            try:
                inferred = self.lifted(e, None)
                if inferred is e:
                    return e  # a number, the same in every cell
            except BandError:  # before EarthSciAST 0.23, operands that share no index set
                if axes is None:
                    raise
            if axes is None:
                over = [inferred.ranges[i]["from"] for i in inferred.output_idx]
                full = len(over) == len(shape)
            else:
                full = extents(axes) == shape
                over = spanned(full)
            if extents(over) != [n for n in shape if full or n > 1]:
                raise BandError(
                    f"array_shape_mismatch: equation of `{self.target}`: an operator application "
                    f"over ({', '.join(over)}), of extents {' x '.join(map(str, extents(over)))}, "
                    f"is the value of a `makearray` region of {' x '.join(map(str, shape))} cells "
                    "(esm-spec §4.3.2)"
                )
            return self.at_cells(e, inferred if axes is None else self.lifted(e, over))

        return walk(value)


def _holds_makearray(e) -> bool:
    """Whether elementwise expression ``e`` has a ``makearray`` operand."""
    return isinstance(e, ExprNode) and (
        e.op == "makearray"
        or (e.op not in ("faq", "index") and any(_holds_makearray(a) for a in e.args))
    )

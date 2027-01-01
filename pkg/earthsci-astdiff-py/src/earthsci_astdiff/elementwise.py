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

from earthsci_ast import flatten
from earthsci_ast.elementwise_lift import ElementwiseLiftError, lift_elementwise_applications
from earthsci_ast.esm_types import EsmFile, ExprNode
from earthsci_ast.expression import free_variables
from earthsci_ast.parse import _parse_expression as parse_expression
from earthsci_ast.serialize import _serialize_expression

from .bands import BandError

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

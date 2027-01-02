"""Uniform system view over an ``EsmFile`` model or a ``FlattenedSystem``,
plus the expansion step guaranteeing we differentiate the same tree the
evaluators run (system.jl)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from earthsci_ast import expand_document
from earthsci_ast.esm_types import EsmFile, Expr, ExprNode
from earthsci_ast.expr_walk import map_children
from earthsci_ast.expression import free_variables

from .bands import BandError, Ctx
from .elementwise import lift_applications, read_at_cells, refuse_whole_arrays
from .loop_names import distinct_equations


@dataclass
class SysView:
    """A model or flattened system as the band calculus sees it: its
    variables, equations and index sets, with subsystems already expanded.
    Build one with :func:`sysview`."""

    variables: dict[str, object]
    equations: list
    index_sets: dict[str, object]
    # the document's (or flattened system's) domain, None when it has none:
    # the evaluation document carries its time origin (spec §8.1)
    domain: object = None
    # the document's data_sources (name -> DataSource), None when unknown: a
    # flattened system carries none. The derived documents copy the entries a
    # data-fed parameter names (spec §8.1).
    data_sources: object = None
    # the parameter set (spec §4.3): the columns of the parameters axis,
    # None for every parameter outside the forcing set
    parameters: object = None


def _only_model(file: EsmFile) -> str:
    if len(file.models) != 1:
        raise ValueError(f"document has {len(file.models)} models; pass model_name")
    return next(iter(file.models))


def sysview(obj, model_name: str | None = None, data_sources=None, parameters=None) -> SysView:
    """View a model of an ``EsmFile``, or a ``FlattenedSystem``, for differentiation.

    **Parameters**

    - ``obj`` — an ``EsmFile``, a flattened system, or a :class:`SysView`
      (returned as is, ``model_name`` ignored).
    - ``model_name`` — which model of an ``EsmFile``; may be omitted when the
      file has exactly one.
    - ``data_sources`` — a document's ``data_sources`` (name → ``DataSource``),
      the entries the derived documents copy for each data-fed parameter
      (spec §8.1). ``None`` keeps the input's own: an ``EsmFile``'s, none for
      a flattened system, which does not carry them, so pass the flattened
      document's when its parameters read data.
    - ``parameters`` — the parameter set (spec §4.3): the names whose cells
      are the columns of the ``"parameters"`` axis. ``None`` keeps the
      input's own, for an ``EsmFile`` or flattened system every parameter
      outside the forcing set.
    """
    if not isinstance(obj, SysView):
        obj = _sysview(obj, model_name, data_sources)
    elif data_sources is not None:
        obj = dataclasses.replace(obj, data_sources=data_sources)
    if parameters is None:
        return obj
    if isinstance(parameters, str):
        parameters = [parameters]
    return dataclasses.replace(obj, parameters=sorted({str(p) for p in parameters}))


def _sysview(obj, model_name, data_sources) -> SysView:
    if isinstance(obj, EsmFile):
        expanded = expand_document(obj)
        name = model_name if model_name is not None else _only_model(expanded)
        model = expanded.models[name]
        return _read_at_cells(
            dict(model.variables),
            distinct_equations(lift_applications(expanded, name), model.variables),
            dict(expanded.index_sets),
            getattr(expanded, "domain", None),
            data_sources if data_sources is not None else getattr(obj, "data_sources", None),
        )
    # FlattenedSystem
    vars, index_sets = _flat_declarations(obj)
    sv = _read_at_cells(
        vars,
        distinct_equations(list(obj.equations), vars),
        index_sets,
        getattr(obj, "domain", None),
        data_sources,
    )

    # EarthSciAST also lifts region values during validation. Read them first
    # with the same cell names as a model so coincident bands still merge.
    flat = dataclasses.replace(obj, equations=sv.equations)
    lifted = refuse_whole_arrays(flat)
    if lifted is not flat:
        sv.equations = lifted.equations
        sv.variables, sv.index_sets = _flat_declarations(lifted)
    return sv


def _flat_declarations(obj) -> tuple[dict, dict]:
    vars: dict[str, object] = {}
    for d in (obj.state_variables, obj.parameters, obj.observed_variables):
        vars.update(d)
    index_sets = dict(obj.index_sets)
    _promote_lifted(vars, index_sets, getattr(obj, "lifted_shapes", None) or {})
    return vars, index_sets


def _read_at_cells(*fields) -> SysView:
    """The view of ``fields`` with the operator applications that ``flatten``
    does not lift read per cell (elementwise.py)."""
    sv = SysView(*fields)
    sv.equations = read_at_cells(
        sv.equations,
        sv.variables,
        sv.index_sets,
        lambda: ctx_of(sv),
        lambda eq: lhs_state(eq) or lhs_definition(eq),
    )
    return sv


def _promote_lifted(vars: dict, index_sets: dict, lifted_shapes: dict) -> None:
    """Give each pointwise-lifted state (esm-spec §10.5) its grid shape.

    From EarthSciAST 0.8, every binding's ``flatten`` records the lift's
    index sets as the lifted state's ``shape`` (esm-libraries-spec §4.7.5,
    "Pointwise lift: index sets": an operand's declared shape at the lift's
    loops, else the one index set of that size, else a synthetic
    ``_liftdim<d>_<n>`` it adds to ``index_sets``), and that shape is used
    as it stands, once it is checked against ``lifted_shapes`` (see
    :func:`_check_lifted_shape`). Python's ``flatten`` before 0.8 keeps the
    declared scalar shape and records only the extents, in
    ``lifted_shapes``; for such a state alone this falls back to rules 2 and
    3 of that section, as the Rust binding's ``sysview_flat`` does: each grid
    dimension ``d`` (1-based) of extent ``n`` takes the one index set of
    that size the document declares, else the synthetic dense axis
    ``_liftdim<d>_<n>``, added to ``index_sets``. "Declared" is the
    document's own index sets, so a synthetic set one lifted state adds is
    never matched by size for the next."""
    declared = {str(k): _iset_size(s) for k, s in index_sets.items()}
    for name, extents in lifted_shapes.items():
        var = vars.get(name)
        if var is None:
            continue
        extents = [int(n) for n in extents]
        shape = getattr(var, "shape", None)
        if shape:  # the shape `flatten` recorded (EarthSciAST >= 0.8)
            _check_lifted_shape(name, list(shape), extents, index_sets)
            continue
        axes = [_lift_axis(index_sets, declared, d + 1, n) for d, n in enumerate(extents)]
        vars[name] = dataclasses.replace(var, shape=axes)


def _check_lifted_shape(name: str, shape: list, extents: list[int], index_sets: dict) -> None:
    """Check the shape ``flatten`` recorded on lifted state ``name`` against
    its ``lifted_shapes`` extents (esm-libraries-spec §4.7.5): the same rank,
    every entry an index set of the flattened system, of that dimension's
    extent. The one entry that may be missing is the synthetic
    ``_liftdim<d>_<n>`` of its own dimension, which an older ``flatten``
    names without adding (Julia's, before 0.8); it is added here."""
    if len(shape) != len(extents):
        raise BandError(
            f"lifted state `{name}` has shape {shape} of rank {len(shape)}, "
            f"but its lifted_shapes entry {extents} has rank {len(extents)}"
        )
    for d, (axis, n) in enumerate(zip(shape, extents, strict=True), start=1):
        axis = str(axis)
        if axis not in index_sets:
            if axis != f"_liftdim{d}_{n}":
                raise BandError(
                    f"lifted state `{name}`: dimension {d} names index set "
                    f"`{axis}`, which the flattened system does not declare"
                )
            index_sets[axis] = {"kind": "interval", "size": n}
        size = _iset_size(index_sets[axis])
        if size != n:
            raise BandError(
                f"lifted state `{name}`: dimension {d} names index set `{axis}` "
                f"of size {size}, but its lifted_shapes extent is {n}"
            )


def _lift_axis(index_sets: dict, declared: dict, d: int, n: int) -> str:
    sized = [k for k, size in declared.items() if size == n]
    if len(sized) == 1:
        return sized[0]
    name = f"_liftdim{d}_{n}"
    if name in index_sets:
        size = _iset_size(index_sets[name])
        if size != n:  # esm-libraries-spec §4.7.5 rule 3: refuse
            raise BandError(
                f"dimension promotion: the document declares index set `{name}` "
                f"with size {size}, but the lift's dimension {d} has extent {n}"
            )
    else:
        index_sets[name] = {"kind": "interval", "size": n}
    return name


def _iset_size(s) -> int | None:
    if isinstance(s, dict):
        return s.get("size")
    return getattr(s, "size", None)


def _var_type(var) -> str:
    t = getattr(var, "type", None)
    return t.value if hasattr(t, "value") else str(t)


def _is_liftdim(x) -> bool:
    """A synthetic index set the pointwise lift names (esm-spec §10.5,
    esm-libraries-spec §4.7.5): ``_liftdim<d>_<extent>``."""
    return str(x).startswith("_liftdim")


def _shape_extent(isets: dict[str, int], x) -> int:
    """One dimension's extent: a literal, or a declared index set's size
    (system.jl ``_shape_extent``)."""
    if isinstance(x, int):
        return int(x)
    if str(x) not in isets:
        raise BandError(f"unknown index set `{x}` in shape")
    return isets[str(x)]


def ctx_of(sv: SysView) -> Ctx:
    isets: dict[str, int] = {}
    for n, s in sv.index_sets.items():
        sz = _iset_size(s)
        if sz is not None:
            isets[str(n)] = int(sz)
    shapes: dict[str, list[int]] = {}
    params: set[str] = set()
    axes: dict[str, list[str]] = {}
    for n, var in sv.variables.items():
        shape = getattr(var, "shape", None)
        if shape:
            shapes[str(n)] = [_shape_extent(isets, x) for x in shape]
            # the index-set names, when every dimension names a declared one
            # (§4.3.4 aligns an elementwise operand by them); a synthetic
            # `_liftdim<d>_<extent>` set of the pointwise lift is an anonymous
            # dimension of known extent, so such a variable aligns by position
            if all(not isinstance(x, int) and not _is_liftdim(x) for x in shape):
                axes[str(n)] = [str(x) for x in shape]
        if _var_type(var) == "parameter":
            params.add(str(n))
    _undeclared_axes(shapes, axes, sv, isets)
    return Ctx(isets, shapes, params, axes)


_NOT_ELEMENTWISE = {"faq", "makearray", "const", "reshape", "transpose", "concat", "broadcast"}
_REF_OPS = {"apply_operator", "apply_expression_template"}


def _undeclared_axes(shapes: dict, axes: dict, sv, isets: dict) -> None:
    """esm-spec §4.3.4: an observed declared without a shape and defined by a
    bare elementwise equation spans the UNION of its named operands' index
    sets, in order of first appearance. When every array operand on its
    value path names its index sets (a ``faq`` over ``{"from": X}`` ranges
    names them too), the observed takes them as its axes and extents;
    otherwise it keeps none (system.jl ``_undeclared_axes!``)."""
    defs: dict = {}
    for eq in sv.equations:
        n = lhs_definition(eq)
        if n is None:
            continue
        var = sv.variables.get(n)
        if var is not None and getattr(var, "shape", None) is None:
            defs[n] = eq.rhs
    if not defs:
        return
    memo: dict = {}

    def ax(e, seen):
        if isinstance(e, str):
            if e in axes:
                return axes[e]
            if e in shapes:
                return None
            if e not in defs:
                return []
            if e in memo:
                return memo[e]
            if e in seen:
                return None
            seen.add(e)
            r = ax(defs[e], seen)
            seen.discard(e)
            memo[e] = r
            return r
        if isinstance(e, ExprNode):
            if e.op == "index":
                # A fully indexed expression contributes no axes to the union.
                bx = ax(e.args[0], seen)
                if bx is None:
                    return None
                return [] if len(e.args) - 1 == len(bx) else None
            # A `faq` whose every output index ranges `{"from": X}` names those
            # index sets, in `output_idx` order, and one with no output indices
            # is a scalar (esm-spec §4.3.4 rule 2, esm-libraries-spec §4.7.5):
            # the per-cell `faq` flatten writes for an elementwise application.
            # A ragged range (`{"from": X, "of": [...]}`) is not the dense axis
            # X, and a set named twice (`[x, x]`) would collapse in the union
            # below, so either keeps the `faq` anonymous.
            if e.op == "faq":
                out = []
                for i in getattr(e, "output_idx", None) or []:
                    r = (getattr(e, "ranges", None) or {}).get(str(i))
                    if not (isinstance(r, dict) and "from" in r) or r.get("of"):
                        return None
                    x = str(r["from"])
                    if x in out:
                        return None
                    out.append(x)
                return out
            # A `const` whose value is a number (not a boolean) is a scalar.
            if e.op == "const":
                v = getattr(e, "value", None)
                return [] if isinstance(v, (int, float)) and not isinstance(v, bool) else None
            if e.op in _NOT_ELEMENTWISE or e.op in _REF_OPS:
                return None
            out: list = []
            for a in e.args:
                r = ax(a, seen)
                if r is None:
                    return None
                out += [x for x in r if x not in out]
            return out
        return []

    for n in sorted(defs):
        r = ax(n, set())
        if not r or not all(x in isets for x in r):
            continue
        axes[n] = r
        shapes[n] = [isets[x] for x in r]


def lhs_state(eq) -> str | None:
    """The state an equation integrates: plain ``D(u)`` or the pointwise-
    lifted ``faq{ expr: D(index(u, i…)) }`` form.

    Only the esm 1.1.0 ``faq`` tag is matched: esm 2.0.0 removed the old
    ``aggregate`` spelling, which EarthSciAST's loader rejects. Matching the
    old tag silently classified every array state equation as
    non-differential (zero bands, no error) — the reference's
    faq_tag_test.jl."""
    lhs = eq.lhs
    if not isinstance(lhs, ExprNode):
        return None
    if lhs.op == "faq" and isinstance(lhs.expr, ExprNode) and lhs.expr.op == "D":
        a = lhs.expr.args[0]
        if isinstance(a, ExprNode) and a.op == "index" and isinstance(a.args[0], str):
            return a.args[0]
        return None
    if lhs.op == "D" and isinstance(lhs.args[0], str):
        return lhs.args[0]
    return None


def is_derivative(eq) -> bool:
    """Whether an equation's LHS is a time derivative of any form — including
    ones ``lhs_state`` does not recognize (``D(index(u, 1))``), which no pass
    supports and none may silently skip."""
    lhs = eq.lhs
    return isinstance(lhs, ExprNode) and (
        lhs.op == "D" or (lhs.op == "faq" and isinstance(lhs.expr, ExprNode) and lhs.expr.op == "D")
    )


def lhs_definition(eq) -> str | None:
    """The variable an equation DEFINES by a bare-variable LHS (``y ~ f(…)``)."""
    return eq.lhs if isinstance(eq.lhs, str) else None


def _indexed_definition(eq) -> tuple[str, Expr | None] | None:
    """An arrayed-observed definition ``faq{expr: index(y, i…)} ~ f(i…)``
    (``y[i…] ~ f(i…)`` as documents spell it) rewritten to the whole-array
    form ``y ~ faq{output_idx: [i…], expr: f(i…)}`` the inliner β-reduces.
    Mirrors the indexed half of ``earthsci_ast.observed_definitions``.
    ``None`` when the LHS is not an indexed read of a bare name; ``(y, None)``
    when it is one whose subscripts are not exactly the output indices (a
    partial or pinned definition such as ``y[1] ~ …``, not rewritable)."""
    lhs = eq.lhs
    if not isinstance(lhs, ExprNode):
        return None
    faq = None
    if lhs.op == "faq":
        if not (isinstance(lhs.expr, ExprNode) and lhs.expr.op == "index"):
            return None
        faq, lhs = lhs, lhs.expr
    if lhs.op != "index" or not lhs.args or not isinstance(lhs.args[0], str):
        return None
    name, sub = lhs.args[0], list(lhs.args[1:])
    if faq is None or [str(x) for x in faq.output_idx or []] != sub or len(set(sub)) != len(sub):
        return name, None
    # a right-hand side over the same symbols (`faq{i}(y[i]) ~ faq{i}(…)`, the
    # same equation, esm-spec §6.3.1) is that form already; the left-hand side
    # gives the output ranges (esm-spec §4.3.1.2)
    if isinstance(eq.rhs, ExprNode) and eq.rhs.op == "faq" and eq.rhs.output_idx == sub:
        own = {n: r for n, r in (eq.rhs.ranges or {}).items() if n not in sub}
        given = {n: r for n, r in (faq.ranges or {}).items() if n in sub}
        return name, dataclasses.replace(eq.rhs, ranges=given | own)
    return name, ExprNode(
        op="faq",
        args=[],
        output_idx=sub,
        expr=eq.rhs,
        ranges=dict(faq.ranges) if faq.ranges else None,
    )


_UNKNOWN_TYPES = (
    "unknown",
    # a FlattenedVariable carries its DERIVED role instead
    "state",
    "observed",
    "species",
)


def _is_unknown(var) -> bool:
    return _var_type(var) in _UNKNOWN_TYPES


def observed_defs(sv: SysView) -> dict[str, Expr]:
    """Observed definitions, for inlining. esm 1.0.0 removed the ``observed``
    type and ``variable.expression``: an observed is an unknown some equation
    names on the left — bare, or indexed (an arrayed observed, rewritten by
    :func:`_indexed_definition`) — and that no ``D(·)`` equation also targets
    (mirrors ``earthsci_ast.classification``). First definition wins; an
    arrayed observed defined by more than one equation is rejected. A faq
    definition with ``output_idx`` absent is read as one with ``[]``."""
    states = {lhs_state(eq) for eq in sv.equations} - {None}
    out: dict[str, Expr] = {}
    indexed: set[str] = set()
    for eq in sv.equations:
        bare = lhs_definition(eq)
        nd = (bare, eq.rhs) if bare is not None else _indexed_definition(eq)
        if nd is None:
            continue
        n, d = nd
        var = sv.variables.get(n)
        if n in states or var is None or not _is_unknown(var):
            continue
        if d is None:
            raise ValueError(
                f"arrayed observed `{n}`: defining LHS subscripts must be the "
                "distinct output indices (partial definitions are not supported)"
            )
        if n in out:
            if n in indexed or bare is None:
                raise ValueError(
                    f"arrayed observed `{n}` is defined by more than one "
                    "equation (piecewise definitions are not supported)"
                )
            continue
        out[n] = _oidx_present(d)
        if bare is None:
            indexed.add(n)
    return out


def _oidx_present(d: Expr) -> Expr:
    """A faq definition whose ``output_idx`` is absent (``None``: the schema
    requires the field on the wire, the typed AST does not) read as ``[]``, a
    scalar sum, so a bare read splices the same tree either way."""
    if isinstance(d, ExprNode) and d.op == "faq" and d.output_idx is None:
        return dataclasses.replace(d, output_idx=[])
    return d


def view_states(sv: SysView, obs: dict[str, Expr] | None = None) -> list[str]:
    """The unknowns occupying a solver slot: every unknown MINUS the observed
    ones (the 1.0.0 replacement for the 0.x ``state`` type). Sorted. Pass
    ``obs`` (:func:`observed_defs`) when the caller already has it."""
    if obs is None:
        obs = observed_defs(sv)
    return sorted(
        str(n) for n, var in sv.variables.items() if _is_unknown(var) and str(n) not in obs
    )


def _opaque_deps(e: Expr) -> bool:
    # A surviving template reference hides its body's free names: treat it as
    # target-DEPENDENT so it is kept (and loudly rejected by the inliner).
    if not isinstance(e, ExprNode):
        return False
    if e.op == "apply_expression_template":
        return True
    found = False

    def visit(c):
        nonlocal found
        found = found or _opaque_deps(c)
        return c

    map_children(e, visit)
    return found


def _index_arg_names(acc: set[str], e: Expr) -> None:
    # Names under an index SUBSCRIPT — ``args[1:]`` of an ``index`` node.
    if not isinstance(e, ExprNode):
        return
    if e.op == "index":
        _index_arg_names(acc, e.args[0])
        for x in e.args[1:]:
            acc |= free_variables(x)
        return

    def visit(c):
        _index_arg_names(acc, c)
        return c

    map_children(e, visit)


def inlinable_observed(obs: dict[str, Expr], equations, targets: set[str]) -> dict[str, Expr]:
    """The subset of the observed the band calculus must inline (the
    reference's ``inlinable_observed``, system.jl). Kept: (1) the reflexive-
    transitive READER closure of the observed naming a ``targets`` member
    (all others are constant w.r.t. every target); (2) any observed reached
    through an index subscript, whose value a column index needs at build
    time. Joint fixpoint. The seed MUST be this ``wrt``'s targets."""
    keep = _moving_observed(obs, targets)
    _subscript_observed(keep, obs, equations, set(keep))
    return {n: obs[n] for n in keep}


def _moving_observed(obs: dict[str, Expr], targets: set[str]) -> set[str]:
    """Clause (1) of :func:`inlinable_observed`: the observed that can move
    with a target, the reflexive-transitive READER closure of those that name
    a ``targets`` member directly."""
    readers: dict[str, list[str]] = {}
    work: list[str] = []
    for n, e in obs.items():
        fv = free_variables(e)
        if not fv.isdisjoint(targets) or _opaque_deps(e):
            work.append(n)
        for m in fv:
            if m in obs:
                readers.setdefault(m, []).append(n)
    keep = set(work)
    while work:
        for n in readers.get(work.pop(), ()):
            if n not in keep:
                keep.add(n)
                work.append(n)
    return keep


def _subscript_observed(keep: set[str], obs: dict[str, Expr], equations, scan) -> set[str]:
    """Clause (2) of :func:`inlinable_observed`, added to ``keep``: the
    observed a column index reads, to a fixpoint over the equations plus the
    bodies of ``scan`` and of each observed this clause adds. The equations
    are scanned once; each pass then scans only the bodies it just added."""
    acc: set[str] = set()
    for eq in equations:
        _index_arg_names(acc, eq.rhs)
    added = set(scan)
    while True:
        for n in added:
            _index_arg_names(acc, obs[n])
        added = {n for n in acc if n in obs and n not in keep}
        if not added:
            break
        keep |= added
    return keep

"""The derived documents (spec §8, §9) against the Julia reference's goldens:
the evaluation document (`<fixture>[.<axis>].evaldoc[-nocse].json`) and the
product documents (`<fixture>[.<axis>].{jvp,vjp}.evaldoc.json`,
`<fixture>.<a1>-<a2>.{hvp,hvp-sym}.evaldoc.json`) byte-identical, and each
product document evaluated by EarthSciAST and compared with the product formed
from the value goldens themselves (`*.jvals.json`, `*.hvals.json`), so no
evaluator of this package takes part. Mirrors products_test.jl and
evaldoc_test.jl."""

import json
import math
from dataclasses import replace

import earthsci_ast as ea
import pytest
from conftest import REPO_ROOT, ref_golden
from earthsci_ast.simulation_array import evaluate_rhs
from earthsci_astdiff import (
    BandError,
    column_names,
    ctx_of,
    evaluation_document,
    hvp_document,
    jacobian_bands,
    jacobian_columns,
    jvp_document,
    stable_json,
    sysview,
    vjp_document,
)
from earthsci_astdiff.emit import _evaluation_document
from earthsci_astdiff.expr_helpers import op
from earthsci_astdiff.system import lhs_state
from test_goldens import AXIS_GOLDENS, GOLDEN_NAMES
from test_second_order import SECOND_ORDER

# Every axis with a value golden (spec §9.6).
PRODUCT_AXES = (
    ("bd_chem", "states"),
    ("adv_interior", "states"),
    ("contracted_ops", "states"),
    ("flux_form_adv", "states"),
    ("minmod_adv", "states"),
    ("contracting_observed", "states"),
    ("tgrad_photolysis", "states"),
    ("forcing_bracket", "states"),
    ("filtered_scan", "states"),
    ("semiring_reduce", "states"),
    ("pre_operator", "states"),
    ("array_ifelse", "states"),
    ("array_ifelse_cells", "states"),
    ("tgrad_photolysis", "time"),
    ("tgrad_named_steps", "time"),
    ("tgrad_surface", "time"),
    ("forcing_bracket", "forcing"),
    ("forcing_bracket", "parameters"),
    ("recurrence_sweep", "states"),
    ("recurrence_sweep", "parameters"),
    ("pbl_rank1", "states"),
    ("param_chain", "states"),
    ("param_chain", "parameters"),
    ("gated_column", "states"),
    ("guarded_quotient", "states"),
    ("product_support_hoisted", "states"),
    ("hoist_inner_index", "states"),
    ("zero_term_under_filter", "states"),
    ("product_reduction_scan", "states"),
    ("sum_terms", "states"),
    ("sum_terms", "parameters"),
    ("scalar_broadcast", "states"),
    ("scalar_broadcast", "parameters"),
    ("scalar_broadcast", "time"),
    ("elementwise_operators", "states"),
    ("operator_cells", "states"),
    ("elementwise_operators", "parameters"),
    ("operator_cells", "parameters"),
)


def _axistag(wrt: str) -> str:
    return "" if wrt == "states" else f".{wrt}"


def _pairtag(wrt) -> str:
    return f"{wrt[0]}-{wrt[1]}"


def _sv(valid_dir, name):
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    return file, sysview(file, next(iter(file.models)))


# ── the evaluation document ──────────────────────────────────────────────────


@pytest.mark.parametrize("name,wrt", [(n, "states") for n in GOLDEN_NAMES] + list(AXIS_GOLDENS))
def test_evaldoc_goldens(name, wrt, valid_dir, golden_dir):
    stem = f"{name}{_axistag(wrt)}"
    want = ref_golden(golden_dir / f"{stem}.evaldoc.json")
    _, sv = _sv(valid_dir, name)
    entries = jacobian_bands(sv, wrt=wrt)
    doc, fields = _evaluation_document(sv, entries)
    assert stable_json(doc) == want
    assert fields == [f"J_{k + 1}" for k in range(len(entries))]
    # without hoisting; no `-nocse` golden means nothing to hoist
    doc0, _ = _evaluation_document(sv, entries, cse=False)
    p0 = golden_dir / f"{stem}.evaldoc-nocse.json"
    assert stable_json(doc0) == ref_golden(
        p0 if p0.exists() else golden_dir / f"{stem}.evaldoc.json"
    )


def test_evaldoc_public_entry(valid_dir, golden_dir):
    want = ref_golden(golden_dir / "tgrad_photolysis.time.evaldoc.json")
    file, _ = _sv(valid_dir, "tgrad_photolysis")
    doc, _ = evaluation_document(file, wrt="time")
    assert stable_json(doc) == want


@pytest.mark.parametrize("name", [*GOLDEN_NAMES, "adv_react_2d"])
def test_evaldoc_no_source_rhs_survives(name, valid_dir):
    _, sv = _sv(valid_dir, name)
    states = {u for u in (lhs_state(eq) for eq in sv.equations) if u is not None}
    assert states
    doc, _ = _evaluation_document(sv, jacobian_bands(sv))
    eqs = doc["models"]["JacobianEval"]["equations"]
    for u in states:
        mine = [
            eq
            for eq in eqs
            if isinstance(eq["lhs"], dict) and eq["lhs"]["op"] == "D" and eq["lhs"]["args"] == [u]
        ]
        assert len(mine) == 1  # exactly one, and zero
        rhs = mine[0]["rhs"]
        assert rhs == 0.0 or (rhs["op"] == "makearray" and rhs["values"] == [0.0])
    # no lifted (faq-LHS) source derivative is left behind either
    assert not any(
        isinstance(eq["lhs"], dict)
        and eq["lhs"]["op"] == "faq"
        and isinstance(eq["lhs"].get("expr"), dict)
        and eq["lhs"]["expr"]["op"] == "D"
        for eq in eqs
    )


@pytest.mark.parametrize(
    "name,gone,kept",
    [
        ("flux_form_adv", ["F"], []),
        ("contracting_observed", [], ["s", "c"]),
        ("contracted_ops", ["conn"], []),
        ("minmod_adv", [], ["dx"]),
    ],
)
def test_evaldoc_only_the_observed_the_coefficients_read(name, gone, kept, valid_dir):
    _, sv = _sv(valid_dir, name)
    doc, _ = _evaluation_document(sv, jacobian_bands(sv))
    m = doc["models"]["JacobianEval"]
    defs = {eq["lhs"] for eq in m["equations"] if isinstance(eq["lhs"], str)}
    for n in gone:
        assert n not in m["variables"] and n not in defs
    for n in kept:
        assert n in m["variables"] and n in defs


def test_evaldoc_element_derivative_lhs_refused():
    # `D(index(u, 1)) = …` is no form lhs_state knows: dropping it would lose
    # its rows and keep its RHS in the evaluation document.
    doc = {
        "esm": "1.1.0",
        "metadata": {"name": "Elem"},
        "index_sets": {"x": {"kind": "interval", "size": 3}},
        "models": {
            "Elem": {
                "variables": {"u": {"type": "unknown", "shape": ["x"], "default": 1.0}},
                "equations": [
                    {
                        "lhs": {"op": "D", "wrt": "t", "args": [{"op": "index", "args": ["u", 1]}]},
                        "rhs": {"op": "-", "args": [{"op": "index", "args": ["u", 1]}]},
                    }
                ],
            }
        },
    }
    sv = sysview(ea.load_string(json.dumps(doc)), "Elem")
    with pytest.raises(BandError):
        jacobian_bands(sv)
    with pytest.raises(BandError):
        _evaluation_document(sv, [])


# ── product documents: goldens ───────────────────────────────────────────────


@pytest.mark.parametrize("build", [jvp_document, vjp_document])
@pytest.mark.parametrize("wrt", ["states", "parameters"])
def test_scalar_broadcast_linear_work(build, wrt, valid_dir):
    # Only x grows (y stays at two). No FAQ loop nest may traverse x twice,
    # whether the row and reduction ranges are in one FAQ or nested FAQs.
    _, sv = _sv(valid_dir, "scalar_broadcast")
    _check_linear_work(build(sv, wrt=wrt)[0])


@pytest.mark.parametrize("build", [jvp_document, vjp_document])
@pytest.mark.parametrize("variable", ["p", "z"])
def test_broadcast_coefficient_and_negation(build, variable, valid_dir):
    _, sv = _sv(valid_dir, "scalar_broadcast")
    # Build neg after loading because the loader normalizes it to unary minus.
    total = op("faq", output_idx=[], ranges={"i": {"from": "x"}}, expr=op("index", variable, "i"))
    rhs = op("*", "z", total) if variable == "p" else op("+", "z", op("neg", total))
    equations = [replace(eq, rhs=rhs) if lhs_state(eq) == "z" else eq for eq in sv.equations]
    sv = replace(sv, equations=equations)
    _check_linear_work(build(sv, wrt="states")[0])


def _check_linear_work(doc):
    def check(node, loops=0):
        if isinstance(node, dict):
            if node.get("op") == "faq":
                for bounds in node["ranges"].values():
                    if bounds == {"from": "x"} or (isinstance(bounds, list) and bounds[1] == 3):
                        loops += 1
                assert loops <= 1, node
            for child in node.values():
                check(child, loops)
        elif isinstance(node, list):
            for child in node:
                check(child, loops)

    check(doc["models"])


@pytest.mark.parametrize("name,wrt", PRODUCT_AXES)
@pytest.mark.parametrize("kind", ["jvp", "vjp"])
def test_product_goldens(name, wrt, kind, valid_dir, golden_dir):
    want = ref_golden(golden_dir / f"{name}{_axistag(wrt)}.{kind}.evaldoc.json")
    _, sv = _sv(valid_dir, name)
    build = jvp_document if kind == "jvp" else vjp_document
    doc, _ = build(sv, wrt=wrt)
    assert stable_json(doc) == want


def _forms(wrt):
    return ("contract", "symmetric") if tuple(wrt) == ("states", "states") else ("contract",)


@pytest.mark.parametrize("name,wrt,form", [(n, w, f) for n, w in SECOND_ORDER for f in _forms(w)])
def test_hvp_goldens(name, wrt, form, valid_dir, golden_dir):
    _, sv = _sv(valid_dir, name)
    doc, _ = hvp_document(sv, stages=2, wrt=wrt, form=form)
    kind = "hvp" if form == "contract" else "hvp-sym"
    want = golden_dir / f"{name}.{_pairtag(wrt)}.{kind}.evaldoc.json"
    assert stable_json(doc) == ref_golden(want)


# ── product documents: values ────────────────────────────────────────────────
#
# An equality-filtered `faq` is refused by EarthSciAST's native compiler until
# it implements §9.3's equality-filter scatter; the interpreter evaluates it.


def _doc_cell(io_map: dict, cell: str) -> str:
    """The product document's name for one cell of a source variable:
    ``u[3]`` → ``<io_map["u"]>[3]``."""
    v, sep, rest = cell.partition("[")
    return io_map[v] + sep + rest


def _eval_product(doc, model, u: dict, inputs: dict, t: float, params=None):
    if params is not None:
        variables = doc["models"][model]["variables"]
        for k, v in params.items():
            assert variables[k]["default"] == v  # the goldens pin the defaults
    state = dict(u)
    state.update(inputs)
    du = evaluate_rhs(ea.load_string(stable_json(doc)), state, float(t), compiler="interpreter")
    pfx = f"{model}."
    return lambda n: du[pfx + n]


def _colcells(sv, wrt, rows):
    if wrt == "states":
        return rows
    if wrt == "time":
        return ["t"]
    return column_names(jacobian_columns(sv, wrt=wrt))


def _seed(n: int, a: float) -> list[float]:
    return [math.sin(a * k + 0.4) for k in range(1, n + 1)]


def _close(got: float, want: float) -> bool:
    return math.isclose(got, want, rel_tol=1e-10, abs_tol=1e-13)


# Every value golden of a product axis: each axis has one, and the forcing
# and parameters axes a second point (`.w0`).
_VALUE_CASES = [
    (n, w, sfx)
    for n, w in PRODUCT_AXES
    for sfx in ("", ".w0")
    if (REPO_ROOT / "tests" / "goldens" / f"{n}{_axistag(w)}{sfx}.jvals.json").exists()
]


def test_every_product_axis_has_a_value_golden():
    assert {(n, w) for n, w, sfx in _VALUE_CASES if not sfx} == set(PRODUCT_AXES)


@pytest.mark.parametrize("name,wrt,sfx", _VALUE_CASES)
def test_jvp_vjp_values(name, wrt, sfx, valid_dir, golden_dir):
    g = json.loads((golden_dir / f"{name}{_axistag(wrt)}{sfx}.jvals.json").read_text())
    file, sv = _sv(valid_dir, name)
    rows = sorted(g["u"])
    cols = _colcells(sv, wrt, rows)
    ri = {n: i for i, n in enumerate(rows)}
    ci = {n: i for i, n in enumerate(cols)}
    J = [[0.0] * len(cols) for _ in rows]
    for r, c, v in g["entries"]:
        J[ri[r]][ci[c]] += v
    v = _seed(len(cols), 1.3)
    lam = _seed(len(rows), 0.7)

    doc, io = jvp_document(file, wrt=wrt)
    jv = _eval_product(
        doc,
        io["model"],
        g["u"],
        {_doc_cell(io["v"], c): v[k] for k, c in enumerate(cols)},
        g["t"],
        params=g["params"],
    )
    for i, r in enumerate(rows):
        want = sum(J[i][k] * v[k] for k in range(len(cols)))
        assert _close(jv(_doc_cell(io["jvp"], r)), want), r

    doc, io = vjp_document(file, wrt=wrt)
    vj = _eval_product(
        doc,
        io["model"],
        g["u"],
        {_doc_cell(io["lam"], r): lam[i] for i, r in enumerate(rows)},
        g["t"],
        params=g["params"],
    )
    for k, c in enumerate(cols):
        want = sum(J[i][k] * lam[i] for i in range(len(rows)))
        assert _close(vj(_doc_cell(io["vjp"], c)), want), c


@pytest.mark.parametrize("name,wrt,form", [(n, w, f) for n, w in SECOND_ORDER for f in _forms(w)])
def test_hvp_values(name, wrt, form, valid_dir, golden_dir):
    gd = json.loads((golden_dir / f"{name}.{_pairtag(wrt)}.hvals.json").read_text())
    file, sv = _sv(valid_dir, name)
    doc, io = hvp_document(file, stages=len(gd["pairs"]), wrt=wrt, form=form)
    inputs: dict = {}
    for i, pr in enumerate(gd["pairs"]):
        for r, x in pr["mu"].items():
            inputs[_doc_cell(io["mu"][i], r)] = x
        if isinstance(pr["w"], (int, float)):
            inputs[io["w"][i]["t"]] = pr["w"]
        else:
            for c, x in pr["w"].items():
                inputs[_doc_cell(io["w"][i], c)] = x
    h = _eval_product(doc, io["model"], gd["u"], inputs, gd["t"])
    want = dict(gd["g"])
    a2 = wrt[1]
    if a2 == "states":
        shapes = ctx_of(sv).shapes
        cells = column_names([(n, shapes.get(n, [])) for n in io["hvp"]])
    else:
        cells = column_names(jacobian_columns(sv, wrt=a2))
    assert set(want) <= set(cells)
    for c in cells:
        assert _close(h(_doc_cell(io["hvp"], c)), want.get(c, 0.0)), c


# ── product documents: form ──────────────────────────────────────────────────


def test_form(valid_dir):
    file = ea.load_path(str(valid_dir / "adv_interior.esm"))
    doc, io = vjp_document(file)
    m = doc["models"]["VjpEval"]
    assert io == {"model": "VjpEval", "lam": {"u": "_lam_u"}, "vjp": {"u": "_vjp_u"}}
    # the inputs are states with a zero derivative; the source's D(u) is zeroed
    for n in ("_lam_u", "_vjp_u"):
        assert m["variables"][n] == {"type": "unknown", "default": 0.0, "shape": ["x"]}
    (rhs,) = [
        eq["rhs"]
        for eq in m["equations"]
        if isinstance(eq["lhs"], dict) and eq["lhs"]["args"] == ["_vjp_u"]
    ]
    # two entries, a left fold of their terms; each column index is the row
    # name shifted, so each term is §9.3's gather form: the row box shifted
    # onto the column, no equality filter
    assert rhs["op"] == "+" and len(rhs["args"]) == 2
    for a in rhs["args"]:
        assert a["op"] == "makearray" and a["values"][0] == 0.0
        f = a["values"][1]
        assert f["op"] == "faq" and f["output_idx"] == ["i"] and "filter" not in f
        assert a["regions"][1] == [f["ranges"]["i"]]
        assert f["ranges"]["i"] in ([1, 6], [3, 8])
    # a column index that reads a contracted name keeps the scatter
    co, _ = vjp_document(ea.load_path(str(valid_dir / "contracting_observed.esm")))
    assert '"filter"' in stable_json(co)
    # names already taken get `_` appended
    d2 = json.loads((valid_dir / "adv_interior.esm").read_text())
    d2["models"]["Adv"]["variables"]["_v_u"] = {"type": "parameter", "default": 0.0}
    _, io2 = jvp_document(ea.load_string(json.dumps(d2)))
    assert io2["v"]["u"] == "_v_u_" and io2["jvp"]["u"] == "_jvp_u"


def test_ifelse_guard_makes_every_reduced_name_occur(valid_dir):
    # Reverse the four columns in c's sum so a shifted gather cannot apply.
    # The scatter reads k only in the column index, so its guard must mention k.
    source = json.loads((valid_dir / "contracting_observed.esm").read_text())
    equations = source["models"]["ContractingObserved"]["equations"]
    c = next(eq["rhs"] for eq in equations if eq["lhs"] == "c")
    c["args"][1]["expr"]["args"][2] = {"op": "-", "args": [5, "k"]}
    file = ea.load_string(stable_json(source))
    doc, io = vjp_document(file)
    m = doc["models"][io["model"]]
    (rhs,) = [
        eq["rhs"]
        for eq in m["equations"]
        if isinstance(eq["lhs"], dict) and eq["lhs"]["args"] == [io["vjp"]["u"]]
    ]
    (scatter,) = [term for term in rhs["args"] if term["expr"]["op"] == "ifelse"]
    (reduced,) = set(scatter["ranges"]) - set(scatter["output_idx"])
    assert stable_json(reduced) in stable_json(scatter["expr"]["args"][0])


def test_refusals(valid_dir):
    file = ea.load_path(str(valid_dir / "bd_chem.esm"))
    with pytest.raises(ValueError):
        hvp_document(file, stages=2, wrt=("states", "parameters"), form="symmetric")
    with pytest.raises(ValueError):
        hvp_document(file, stages=0)
    with pytest.raises(ValueError):
        hvp_document(file, stages=2, form="dense")


# ── build-time extent decisions (products_test.jl) ───────────────────────────


def _bx():
    from earthsci_ast.esm_types import ExprNode
    from earthsci_astdiff.bands import Band

    def op(o, *a):
        return ExprNode(op=o, args=list(a))

    def rows(lo, hi):
        return Band([(lo, hi)], ["i"], ["i"], 1.0)

    def lit(*ci):
        return Band([(3, 3)], [3], list(ci), 1.0)

    return op, rows, lit, Band


def test_extent_bounds_decide_what_a_walk_would():
    from dataclasses import replace

    from earthsci_astdiff.emit import foreach_point
    from earthsci_astdiff.products import _in_extent

    op, _, _, Band = _bx()
    b = Band([(2, 7)], ["i"], ["i"], 1.0, [("k", 1, 3)])

    def walk(e, n):
        return all(1 <= c[0] <= n for *_, c in foreach_point(replace(b, cidx=[e])))

    for e in (
        "i",
        op("+", "i", 1),
        op("-", "i", 2),
        op("+", "i", "k"),
        op("-", "i", "k"),
        op("*", 2, "i"),
        op("-", op("*", 2, "i"), "k"),
        op("-", "i", "i"),
        op("+", "i", "i"),
    ):
        for n in (5, 8, 10, 13):
            assert _in_extent(b, [e], [n]) is walk(e, n), (e, n)


def test_extent_guards_gathers_and_failures():
    from dataclasses import replace

    from earthsci_astdiff.products import _in_extent

    op, rows, _, _ = _bx()
    # a guard that drops the out-of-extent corner: decided by the walk
    gb = replace(rows(1, 8), guard=op(">=", "i", 2))
    assert _in_extent(gb, [op("-", "i", 1)], [8]) is True
    assert _in_extent(rows(1, 8), [op("-", "i", 1)], [8]) is False
    # an index through a table that is not `const` has no build-time answer
    assert _in_extent(rows(1, 8), [op("index", "tbl", "i")], [8]) is None
    # a guard that is not closed cannot drop a point: only an all-inside box decides
    ob = replace(rows(1, 8), guard=op(">", "u", 0.0))
    assert _in_extent(ob, ["i"], [8]) is True
    assert _in_extent(ob, [op("+", "i", 1)], [8]) is None
    # a real evaluation failure is not taken for "not closed"
    from earthsci_ast.esm_types import ExprNode

    tbl = ExprNode(op="const", args=[], value=[1, 2, 3])
    with pytest.raises(IndexError):
        _in_extent(rows(1, 8), [op("index", tbl, "i")], [8])
    with pytest.raises(IndexError):  # below 1: never wraps to the table's end
        _in_extent(rows(1, 8), [op("index", tbl, op("-", "i", 1))], [8])


def test_extent_band_with_no_index_names():
    from dataclasses import replace

    from earthsci_astdiff.products import _point_in_extent

    op, _, lit, _ = _bx()
    # an open column index is §9.2's refusal, not an evaluation error
    nb = lit(op("index", "tbl", 2))
    with pytest.raises(BandError, match=r"§9\.2"):
        _point_in_extent(nb, "v", nb.cidx, [8], "states")
    b = lit(9)
    assert _point_in_extent(b, "v", b.cidx, [8], "states") is False
    with pytest.raises(BandError):
        _point_in_extent(b, "v", b.cidx, [8], "forcing")
    shut = replace(lit(9), guard=op("<", 2, 1))
    assert _point_in_extent(shut, "v", shut.cidx, [8], "forcing") is False  # no point
    # an open `where` is §9.2's refusal
    opened = replace(lit(2), guard=op(">", "u", 0))
    with pytest.raises(BandError, match=r"§9\.2"):
        _point_in_extent(opened, "v", opened.cidx, [8], "states")
    # more indices than dimensions
    two = lit(1, 1)
    for wrt in ("states", "parameters", "forcing"):
        with pytest.raises(BandError, match="dimensions"):
            _point_in_extent(two, "c", two.cidx, [4], wrt)


# ── product documents: a reverse sweep, sized by the right-hand side ─────────
#
# The reverse sweep (spec §9.1): `param_chain` has N scalar parameters feeding
# a scalar observed `s`, which feeds an L-level chain of array observed read
# by four state rows. Each node's cotangent is formed once, so a product
# document grows with the size of the right-hand side (each extra parameter
# adds one term to `s`, each extra level one observed), never with the number
# of parameters times the levels they reach. Mirrors products_test.jl.


def test_product_structural_support(valid_dir):
    file = ea.load_path(valid_dir / "product_support.esm")
    doc, io = jvp_document(file, "Support")
    val = _eval_product(doc, io["model"], {}, {io["v"]["u"] + "[1]": 1.0}, 0.0)
    assert val(io["jvp"]["r"]) == 0.0
    assert val(io["jvp"]["s"]) == 0.5

    doc, io = vjp_document(file, "Support")
    val = _eval_product(doc, io["model"], {}, {io["lam"]["s"]: 1.0, io["lam"]["r"]: 1.0}, 0.0)
    assert [val(io["vjp"]["u"] + f"[{i}]") for i in (1, 2)] == [0.5, 0.0]

    for form in ("contract", "symmetric"):
        doc, io = hvp_document(file, 1, "Support", form=form)
        mu, w = io["mu"][0], io["w"][0]
        inputs = {
            mu["s"]: 1.0,
            mu["r"]: 1.0,
            w["u"] + "[1]": 1.0,
            w["u"] + "[2]": 1.0,
            w["v"] + "[2]": 1.0,
        }
        val = _eval_product(doc, io["model"], {}, inputs, 0.0)
        assert [val(io["hvp"]["u"] + f"[{i}]") for i in (1, 2)] == [-0.25, 0.0]
        assert [val(io["hvp"]["v"] + f"[{i}]") for i in (1, 2)] == [0.0, 0.0]


@pytest.mark.parametrize(("build", "model"), [(jvp_document, "Direct"), (vjp_document, "Nested")])
def test_product_support_does_not_force_hoisting(valid_dir, build, model):
    file = ea.load_path(valid_dir / "product_support_guards.esm")
    doc, _ = build(file, model)
    inline, _ = build(file, model, cse=False)
    assert stable_json(doc) == stable_json(inline)


def test_hvp_hoisted_clamp_support(valid_dir):
    file = ea.load_path(valid_dir / "product_support_hoisted.esm")
    for form in ("contract", "symmetric"):
        doc, io = hvp_document(file, stages=1, form=form)
        mu, w = io["mu"][0], io["w"][0]
        inputs = {
            mu["u"] + "[2]": 1.0,
            mu["v"] + "[1]": float("inf"),
            mu["v"] + "[3]": float("inf"),
            **{w["u"] + f"[{i}]": 1.0 for i in (1, 2, 3)},
        }
        val = _eval_product(doc, io["model"], {}, inputs, 0.0)
        # Only cell 2 is inside the clamp. The Hessian column of v * o
        # along u is (2v, 2u + 2v) there.
        assert [val(io["hvp"]["u"] + f"[{i}]") for i in (1, 2, 3)] == [0.0, 1.0, 0.0]
        assert [val(io["hvp"]["v"] + f"[{i}]") for i in (1, 2, 3)] == [0.0, 3.0, 0.0]


def test_product_folded_guard(valid_dir):
    # `g = ifelse(u > 1, u, 0)`: at cell 1 the guard is inactive, and the
    # cotangent of `g[1]` is infinite (`sqrt` at zero). The guard's literal
    # zero holds over it (§9.1): every product is exactly zero there.
    file = ea.load_path(valid_dir / "product_support_folded.esm")
    doc, io = vjp_document(file)
    val = _eval_product(doc, io["model"], {}, {io["lam"]["s"]: 1.0, io["lam"]["r"]: 1.0}, 0.0)
    assert [val(io["vjp"]["u"] + f"[{i}]") for i in (1, 2)] == [0.0, 4.0]

    doc, io = jvp_document(file)
    val = _eval_product(doc, io["model"], {}, {io["v"]["u"] + f"[{i}]": 1.0 for i in (1, 2)}, 0.0)
    assert (val(io["jvp"]["s"]), val(io["jvp"]["r"])) == (0.0, 4.0)

    for form in ("contract", "symmetric"):
        doc, io = hvp_document(file, 1, form=form)
        mu, w = io["mu"][0], io["w"][0]
        inputs = {mu["s"]: 1.0, mu["r"]: 1.0, w["u"] + "[1]": 1.0, w["u"] + "[2]": 1.0}
        val = _eval_product(doc, io["model"], {}, inputs, 0.0)
        assert [val(io["hvp"]["u"] + f"[{i}]") for i in (1, 2)] == [0.0, 2.0]


def test_inactive_coefficient_guards_zero_intermediate_tangents(valid_dir):
    file = ea.load_path(valid_dir / "product_guarded_tangent.esm")
    doc, io = jvp_document(file)
    for u, want in ((0.5, 0.0), (4.0, 0.5)):
        val = _eval_product(doc, io["model"], {"u": u}, {io["v"]["u"]: 1.0}, 0.0)
        assert val(io["jvp"]["r"]) == want
    for form in ("contract", "symmetric"):
        doc, io = hvp_document(file, 1, form=form)
        inputs = {io["mu"][0]["r"]: 1.0, io["w"][0]["u"]: 1.0}
        for u, want in ((0.5, 0.0), (4.0, 0.25)):
            val = _eval_product(doc, io["model"], {"u": u}, inputs, 0.0)
            assert val(io["hvp"]["v"]) == want


def test_vjp_keeps_shared_coefficient_conditions_inside_band_filters(valid_dir):
    file = ea.load_path(valid_dir / "product_filtered_condition.esm")
    doc, io = vjp_document(file)
    inputs = {_doc_cell(io["lam"], f"u[{i}]"): 1.0 for i in (1, 2, 3)}
    val = _eval_product(doc, io["model"], {}, inputs, 0.0)
    assert [val(_doc_cell(io["vjp"], f"u[{i}]")) for i in (1, 2, 3)] == [0.0, 1.0, 0.0]
    assert [val(_doc_cell(io["vjp"], f"v[{i}]")) for i in (1, 2, 3)] == [0.0, 2.0, 0.0]


def test_mixed_product_does_not_differentiate_unrelated_state_rows(valid_dir):
    file = ea.load_path(valid_dir / "product_mixed_gamma.esm")
    doc, io = hvp_document(file, 1, wrt=("states", "parameters"))
    inputs = {io["mu"][0]["u"]: 1.0, io["w"][0]["u"]: 1.0}
    val = _eval_product(doc, io["model"], {}, inputs, 0.0)
    assert val(io["hvp"]["p"]) == 0.0


def test_wide_array_cotangent_is_one_flat_sum_in_order():
    """A cotangent that sums 1,000 terms is one flat `+` in row order, and
    evaluates as the left fold: rows 16-18 hold ``1e16, -1e16, 1``, which give
    ``1`` in that order and ``0`` in any order that adds the ``1`` first."""
    rows = [f"r{i:04}" for i in range(1000)]
    array = {"type": "unknown", "shape": ["x"]}
    state = {**array, "default": 0.0}

    def derivative(name):
        return {"op": "D", "args": [name], "wrt": "t"}

    def read(name):
        return {
            "op": "faq",
            "args": [],
            "output_idx": ["i"],
            "ranges": {"i": {"from": "x"}},
            "expr": {"op": "index", "args": [name, "i"]},
        }

    source = {
        "esm": "1.1.0",
        "metadata": {"name": "Wide array cotangent"},
        "index_sets": {"x": {"kind": "interval", "size": 2}},
        "models": {
            "M": {
                "variables": {"o": array, **dict.fromkeys(["u", *rows], state)},
                "equations": [
                    {"lhs": derivative("u"), "rhs": 0.0},
                    {"lhs": "o", "rhs": read("u")},
                    *({"lhs": derivative(row), "rhs": read("o")} for row in rows),
                ],
            }
        },
    }
    doc, io = vjp_document(ea.load_string(stable_json(source)))
    equations = doc["models"][io["model"]]["equations"]
    fold = next(eq["rhs"] for eq in equations if eq["lhs"] == "_vbar_o")
    assert fold["op"] == "+"
    assert len(fold["args"]) == len(rows)
    assert all(not isinstance(t, dict) or t["op"] != "+" for t in fold["args"])

    inputs = {
        io["lam"][row] + "[1]": value
        for row, value in zip(rows[15:18], [1e16, -1e16, 1.0], strict=True)
    }
    result = _eval_product(doc, io["model"], {}, inputs, 0.0)
    assert result(io["vjp"]["u"] + "[1]") == 1.0


def _param_chain(valid_dir, n_par: int, n_lev: int):
    d = json.loads((valid_dir / "param_chain.esm").read_text())
    m = d["models"]["Chain"]
    V = m["variables"]
    for k in list(V):
        if k.startswith("k") or (k.startswith("o") and k != "o"):
            del V[k]
    for i in range(1, n_par + 1):
        V[f"k{i}"] = {"type": "parameter", "default": round(0.3 + 0.11 * i, 4)}
    for lv in range(1, n_lev + 1):
        V[f"o{lv}"] = {"type": "unknown", "shape": ["x"]}

    def o(op, *args):
        return {"op": op, "args": list(args)}

    def ix(v, *i):
        return o("index", v, *i)

    def faq(e):
        return {
            "op": "faq",
            "args": [],
            "output_idx": ["i"],
            "ranges": {"i": {"from": "x"}},
            "expr": e,
        }

    terms = [
        o("*", round(1 / i, 6), f"k{i}", o("exp", o("*", -0.1, f"k{i}")))
        if i % 2
        else o("*", f"k{i}", f"k{i}")
        for i in range(1, n_par + 1)
    ]
    terms.append(o("*", 0.05, "t"))
    s_rhs = terms[0]
    for t in terms[1:]:
        s_rhs = o("+", s_rhs, t)
    eqs = [{"lhs": "s", "rhs": s_rhs}]
    eqs.append({"lhs": "o1", "rhs": faq(o("+", o("*", "s", ix("A", "i")), "k1"))})
    for lv in range(2, n_lev + 1):
        p = ix(f"o{lv - 1}", "i")
        if lv % 2 == 0:
            rhs = o("+", o("*", p, o("exp", o("*", -0.2, p))), o("*", "s", p))
        else:
            rhs = o("+", p, o("*", o("*", p, p), "k2"))
        eqs.append({"lhs": f"o{lv}", "rhs": faq(rhs)})
    # the state equations, reading the last two levels and `o2`
    for eq in m["equations"]:
        if not isinstance(eq["lhs"], dict):
            continue
        s = json.dumps(eq)
        s = s.replace('"o4"', f'"o{n_lev}"').replace('"o3"', f'"o{n_lev - 1}"')
        eqs.append(json.loads(s))
    m["equations"] = eqs
    return ea.load_string(json.dumps(d))


def test_reverse_sweep_sized_by_the_rhs(valid_dir):
    def sz(doc):
        return len(stable_json(doc))

    builds = (
        lambda f: sz(vjp_document(f, wrt="parameters")[0]),
        lambda f: sz(jvp_document(f, wrt="parameters")[0]),
        lambda f: sz(hvp_document(f, stages=1, wrt=("states", "parameters"))[0]),
        lambda f: sz(hvp_document(f, stages=1, wrt=("time", "parameters"))[0]),
    )
    sizes = {}
    for n in (4, 16, 64):
        for lv in (4, 8):
            f = _param_chain(valid_dir, n, lv)
            sizes[(n, lv)] = [g(f) for g in builds]
    for k in range(len(builds)):
        # bytes per extra parameter: one term of `s` and its cotangent's read,
        # the same at either chain length (a composed form adds a chain of L
        # intermediates per parameter: thousands of bytes, growing with L)
        def slope(lv, k=k):
            return (sizes[(64, lv)][k] - sizes[(16, lv)][k]) / 48

        assert slope(4) < 600
        assert slope(8) <= 1.05 * slope(4) + 10
        assert (sizes[(16, 4)][k] - sizes[(4, 4)][k]) / 12 <= 1.05 * slope(4) + 10
    # each extra level adds a constant amount, whatever the number of parameters
    for n in (4, 64):
        s4, s8, s16 = (builds[0](_param_chain(valid_dir, n, lv)) for lv in (4, 8, 16))
        assert (s16 - s8) <= 1.05 * 2 * (s8 - s4) + 100


@pytest.mark.parametrize("filtered", [False, True])
def test_guarded_sum_terms(filtered):
    source = json.loads((REPO_ROOT / "tests/support/guarded_sum.esm").read_text())
    if filtered:
        rhs = source["models"]["M"]["equations"][0]["rhs"]
        condition, rhs["expr"], _ = rhs["expr"]["args"]
        rhs["expr"]["args"][0]["filter"] = condition
    file = ea.load_string(stable_json(source))
    doc, io = vjp_document(file)
    assert not any("_terms" in v for v in doc["models"][io["model"]]["variables"])
    cells = [f"q[{i}]" for i in range(1, 5)]
    inputs = {_doc_cell(io["lam"], c): 1.0 for c in cells}
    val = _eval_product(doc, io["model"], dict.fromkeys(cells, -1.0), inputs, 0.0)
    assert all(val(_doc_cell(io["vjp"], c)) == 0.0 for c in cells)


def test_sum_terms_under_nested_guards():
    file = ea.load_path(REPO_ROOT / "tests/support/nested_guards.esm")
    doc, io = vjp_document(file)
    # The VJP must need the primal log for this to exercise domain safety.
    assert '"op":"log"' in stable_json(doc)
    # the branch no row reaches keeps its sum, the one row 1 reaches does not
    variables = doc["models"][io["model"]]["variables"]
    assert [v for v in variables if v.startswith("_vbar_") and "_terms" in v] == ["_vbar_q_terms1"]
    cells = [f"q[{i}]" for i in range(1, 5)]
    inputs = {_doc_cell(io["lam"], c): 1.0 for c in cells}
    val = _eval_product(doc, io["model"], dict.fromkeys(cells, -1.0), inputs, 0.0)
    got = [val(_doc_cell(io["vjp"], c)) for c in cells]
    assert got == pytest.approx([-9.0, -18.0, -18.0, -9.0])


def test_sum_terms_linear_walk(monkeypatch):
    from earthsci_astdiff import recurrence, sum_terms
    from earthsci_astdiff.expr_helpers import op

    visits = 0
    original = sum_terms.map_children

    def counted(e, f):
        nonlocal visits
        visits += 1
        return original(e, f)

    monkeypatch.setattr(sum_terms, "map_children", counted)
    monkeypatch.setattr(recurrence, "map_children", counted)
    for n in (16, 64):
        e = 0
        for i in range(n):
            e = op("+", e, op("index", "q", i + 1))
        visits = 0
        sum_terms._Walk(None, {"q"}, None).lift(e, sum_terms._Around())
        assert visits <= 4 * n

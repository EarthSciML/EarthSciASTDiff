"""Operators whose bodies compute one number, given whole arrays (esm-spec
§9.6.11; esm-jacobian-spec.md §3.6). The fixture's values are checked with every
other fixture's; here are the two inputs that must agree, and what is refused."""

import json
import math

import earthsci_ast as ea
import pytest
from docvals import _Doc, doc_jacobian, state_cells
from earthsci_ast.elementwise_lift import ElementwiseLiftError, lift_elementwise_applications
from earthsci_astdiff import (
    BandError,
    jacobian_bands,
    jvp_document,
    serialize_band,
    stable_json,
    sysview,
    vjp_document,
)


def _bands(src) -> str:
    return stable_json([serialize_band(e) for e in jacobian_bands(src)])


def test_a_model_view_reads_what_flatten_writes(valid_dir):
    file = ea.load_path(str(valid_dir / "elementwise_operators.esm"))
    assert _bands(ea.flatten(file)).replace("Box.", "") == _bands(file)


def test_an_application_in_a_differential_equation(valid_dir):
    # each `x_rate` written into its `D(x)`
    path = valid_dir / "elementwise_operators.esm"
    d = json.loads(path.read_text())
    m = d["models"]["Box"]
    rates = {
        eq["lhs"]: eq["rhs"]
        for eq in m["equations"]
        if isinstance(eq["lhs"], str) and eq["lhs"].endswith("_rate")
    }
    m["equations"] = [eq for eq in m["equations"] if str(eq["lhs"]) not in rates]
    for eq in m["equations"]:
        if isinstance(eq["rhs"], str):
            eq["rhs"] = rates[eq["rhs"]]
    for x in rates:
        del m["variables"][x]
    direct = ea.load_string(json.dumps(d))
    flat = ea.flatten(direct)
    lifted = [eq for eq in flat.equations if getattr(eq.rhs, "op", "") == "faq"]
    if len(lifted) < 2:  # `o` alone is not a differential equation
        pytest.skip("this EarthSciAST lifts no application in a differential equation")
    assert _bands(flat).replace("Box.", "") == _bands(direct)


@pytest.mark.parametrize(
    "f",
    [
        "w",  # over y too
        {"op": "const", "args": [], "value": [1.0, 2.0, 3.0]},
        {
            "op": "faq",
            "args": [],
            "output_idx": ["i"],
            "ranges": {"i": [1, 3]},
            "expr": {"op": "index", "args": ["u", "i"]},
        },
    ],
    ids=["index_set_of_another_shape", "literal", "inline_interval"],
)
@pytest.mark.parametrize("flat", [False, True])
def test_an_array_with_no_element_for_a_cell_is_refused(valid_dir, f, flat):
    d = json.loads((valid_dir / "elementwise_operators.esm").read_text())
    d["models"]["Box"]["equations"][1]["rhs"] = {
        "op": "apply_operator",
        "args": [],
        "name": "twice",
        "bindings": {"f": f, "by": "b"},
    }
    file = ea.load_string(json.dumps(d))
    try:
        lift_elementwise_applications(ea.flatten(file))
        pytest.skip("this EarthSciAST gives an inline interval the axes of its position")
    except ElementwiseLiftError:
        pass
    src = ea.flatten(file) if flat else file
    for make in (vjp_document, jvp_document):
        with pytest.raises(BandError, match="array_shape_mismatch"):
            make(src)


def test_an_application_as_the_value_of_a_makearray_region(valid_dir):
    d = json.loads((valid_dir / "elementwise_operators.esm").read_text())
    d["models"]["Box"]["equations"][2]["rhs"] = {
        "op": "makearray",
        "args": [],
        "regions": [[[1, 3]]],
        "values": [
            {
                "op": "apply_operator",
                "args": [],
                "name": "twice",
                "bindings": {"f": {"op": "^", "args": ["u", 2]}, "by": "b"},
            }
        ],
    }
    bands = [serialize_band(e) for e in jacobian_bands(ea.load_string(json.dumps(d)), "Box")]
    (band,) = [b for b in bands if b["row"] == "u"]
    # 2 per unit of `f`, and `f` is `u^2` at the cell
    assert (band["col"], band["col_idx"], band["rows"]) == ("u", ["_r1"], [[1, 3]])
    assert '{"args":["u","_r1"],"op":"index"}' in json.dumps(
        band["coef"], sort_keys=True, separators=(",", ":")
    )


def test_operator_cells_against_differences_of_the_written_out_model(valid_dir):
    """An application in a region, or under an ``index``, means what
    operator_cells_written_out.esm writes at each cell."""
    src, out = (
        ea.load_path(str(valid_dir / f"operator_cells{x}.esm")) for x in ("", "_written_out")
    )
    sv = sysview(out)
    cells = state_cells(sv)
    raw = json.loads((valid_dir / "operator_cells_written_out.esm").read_text())
    model = _Doc(raw, "Box", cells)
    states = {c: 0.3 + 0.6 * abs(math.sin(2.3 * k)) for k, c in enumerate(cells, 1)}
    got = doc_jacobian(src, states=states).J
    h, nonzero = 1e-6, 0
    for col in cells:
        up, dn = (model.call({**states, col: states[col] + d}, None, 0.0, {}) for d in (h, -h))
        for row in cells:
            fd = (up(row) - dn(row)) / (2 * h)
            nonzero += abs(fd) > 1e-6
            assert got.get((row, col), 0.0) == pytest.approx(fd, rel=1e-7, abs=1e-7), (row, col)
    assert nonzero > 40
    got, want = (doc_jacobian(f, wrt="parameters", states=states).J for f in (src, out))
    assert sum(v != 0 for v in want.values()) > 10
    for key in {*got, *want}:
        assert got.get(key, 0.0) == pytest.approx(want.get(key, 0.0), rel=1e-12), key
    assert _bands(ea.flatten(src)).replace("Box.", "") == _bands(src)


@pytest.mark.parametrize("anonymous", [False, True])
def test_a_region_has_its_values_extents(valid_dir, anonymous):
    d = json.loads((valid_dir / "elementwise_operators.esm").read_text())
    app = {
        "op": "apply_operator",
        "args": [],
        "name": "twice",
        "bindings": {"f": "u", "by": "b"},
    }
    eqs = d["models"]["Box"]["equations"]
    eqs[4 if anonymous else 2]["rhs"] = {
        "op": "makearray",
        "args": [],
        "regions": [[[1, 3]], [[1, 2]]],
        "values": [1.5, app],
    }
    if anonymous:
        # Isolate D(z) so other applications do not read the anonymous array.
        eqs[:] = [eqs[4]]
    file = ea.load_string(json.dumps(d))
    if anonymous:
        file.models["Box"].variables["z"].shape[:] = [3]
    with pytest.raises(BandError, match=r"of extents 3, is the value of a .* region of 2 cells"):
        jacobian_bands(file, "Box")


@pytest.mark.parametrize("shared", [False, True])
def test_indexed_lift_work_scales_with_equations(valid_dir, monkeypatch, shared):
    from earthsci_astdiff import elementwise

    lift = elementwise.refuse_whole_arrays
    sizes = []
    free_variables = elementwise.free_variables

    def walk(e):
        nonlocal visits
        visits += e is definition
        return free_variables(e)

    def count(flat):
        sizes.append(len(flat.observed_variables) + len(flat.equations))
        return lift(flat)

    monkeypatch.setattr(elementwise, "refuse_whole_arrays", count)
    monkeypatch.setattr(elementwise, "free_variables", walk)
    for n in (8, 32):
        d = json.loads((valid_dir / "elementwise_operators.esm").read_text())
        box = d["models"]["Box"]
        app = box["equations"][1]["rhs"]
        box["equations"] = []
        if shared:
            # An unshaped scalar observed with one contribution per cell.
            d["index_sets"]["x"]["size"] = n
            for variable in box["variables"].values():
                if variable.get("shape") == ["x"] and isinstance(variable.get("default"), list):
                    variable["default"] = [variable["default"][0]] * n
            box["variables"]["b"] = {"type": "unknown"}
            terms = [{"op": "index", "args": ["u", i]} for i in range(1, n + 1)]
            box["equations"].append({"lhs": "b", "rhs": {"op": "+", "args": terms}})
        for i in range(n):
            name = f"s{i}"
            box["variables"][name] = box["variables"]["s"]
            box["equations"].append(
                {
                    "lhs": {"op": "D", "args": [name], "wrt": "t"},
                    "rhs": {"op": "index", "args": [app, 1]},
                }
            )
        sizes.clear()
        file = ea.load_string(json.dumps(d))
        definition = file.models["Box"].equations[0].rhs if shared else None
        visits = 0
        view = sysview(file)
        assert all(eq.rhs.args[0].op == "faq" for eq in view.equations[-n:])
        assert visits <= 1
        # Each lift needs u, b, the synthetic target and its equation.
        assert sizes == [4] * n


def test_indexed_application_preserves_unshaped_observed_axes(valid_dir):
    d = json.loads((valid_dir / "elementwise_operators.esm").read_text())
    box = d["models"]["Box"]
    app = box["equations"][1]["rhs"]
    downstream = {**app, "bindings": {"f": "o", "by": "b"}}
    box["equations"] = [
        {"lhs": "o", "rhs": {"op": "+", "args": ["u", {"op": "index", "args": [app, 1]}]}},
        {
            "lhs": {"op": "D", "args": ["s"], "wrt": "t"},
            "rhs": {"op": "index", "args": [downstream, 1]},
        },
    ]
    view = sysview(ea.load_string(json.dumps(d)))
    lifted = view.equations[1].rhs.args[0]
    assert lifted.op == "faq"
    assert lifted.ranges == {lifted.output_idx[0]: {"from": "x"}}

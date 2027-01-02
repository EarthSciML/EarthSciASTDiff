"""Operators whose bodies compute one number, given whole arrays (esm-spec
§9.6.11; esm-jacobian-spec.md §3.6). The fixture's values are checked with every
other fixture's; here are the two inputs that must agree, and what is refused."""

import json

import earthsci_ast as ea
import pytest
from earthsci_ast.elementwise_lift import ElementwiseLiftError, lift_elementwise_applications
from earthsci_astdiff import (
    BandError,
    jacobian_bands,
    jvp_document,
    serialize_band,
    stable_json,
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

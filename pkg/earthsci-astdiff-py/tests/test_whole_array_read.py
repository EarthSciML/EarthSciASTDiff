"""A whole-array expression read at a cell, ``index(A, i…)`` with the site in
``A`` (spec §3.2): ``A`` is read at the cell before it is differentiated.
Byte-identical to the Julia reference's goldens; the values, evaluated by
EarthSciAST from this binding's ``JvpEval`` document, are checked against the
closed form."""

import json
from collections import defaultdict

import earthsci_ast as ea
import pytest
from conftest import ref_golden
from docvals import doc_jacobian
from earthsci_astdiff import DerivativeRuleError, jacobian_bands, serialize_band, stable_json

H = 0.7
B = [1.0, 2.5, -3.0]
C = [[0.5, 1.5], [2.0, -1.0], [0.25, 3.0]]
R = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]


@pytest.mark.parametrize("name", ["whole_array_read", "whole_array_read_refs"])
@pytest.mark.parametrize("coefficients", [True, False])
def test_goldens(name, coefficients, valid_dir, golden_dir):
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    text = stable_json(
        [serialize_band(e) for e in jacobian_bands(file, "M", coefficients=coefficients)]
    )
    tag = "" if coefficients else ".structure"
    assert text == ref_golden(golden_dir / f"{name}{tag}.bands.json")


def _check(file, want):
    states = {"h": H} | {f"B[{i + 1}]": b for i, b in enumerate(B)}
    if "C" in file.models["M"].variables:
        states |= {f"C[{i + 1},{k + 1}]": C[i][k] for i in range(3) for k in range(2)}
    got = doc_jacobian(file, "M", states=states).J
    for k in set(got) | set(want):
        assert got.get(k, 0.0) == pytest.approx(want.get(k, 0.0), rel=1e-12, abs=1e-12), k


def test_whole_array_definition(valid_dir):
    file = ea.load_path(str(valid_dir / "whole_array_read.esm"))
    # EarthSciASTDiff#141: `q = double(x = h)`, `D(x) = q[i]`
    (x,) = [serialize_band(e) for e in jacobian_bands(file, "M") if e.u == "x"]
    assert (x["col"], x["col_idx"], x["coef"]) == ("h", [], 2)
    want = {}
    for i in range(3):
        n = i + 1
        want[f"x[{n}]", "h"] = 2.0
        # y[i] = (B·h + h + B²)[i]
        want[f"y[{n}]", "h"] = B[i] + 1.0
        want[f"y[{n}]", f"B[{n}]"] = H + 2.0 * B[i]
        for k in range(2):
            # z[i, k] = ((C + B)·R·h)[i, k], B over [step], R over [lev, step]
            z = f"z[{n},{k + 1}]"
            want[z, "h"] = (C[i][k] + B[i]) * R[k][i]
            want[z, f"B[{n}]"] = R[k][i] * H
            want[z, f"C[{n},{k + 1}]"] = R[k][i] * H
    _check(file, want)


def test_reference_applied_elementwise(valid_dir):
    want = defaultdict(float)
    for i in range(3):
        n = i + 1
        # x[i] = gain(h, B)·B[i] = h²·B[2]·B[i]
        want[f"x[{n}]", "h"] += 2.0 * H * B[1] * B[i]
        want[f"x[{n}]", "B[2]"] += H * H * B[i]
        want[f"x[{n}]", f"B[{n}]"] += H * H * B[1]
        # y[i] = h + gain(B·h, W)[i] = h + (B[i]·h)²·W[2], W[2] = 1.5
        want[f"y[{n}]", "h"] += 1.0 + 2.0 * B[i] ** 2 * H * 1.5
        want[f"y[{n}]", f"B[{n}]"] += 2.0 * B[i] * H * H * 1.5
    _check(ea.load_path(str(valid_dir / "whole_array_read_refs.esm")), want)


def _op(o, *args):
    return {"op": o, "args": list(args)}


RH = _op("*", "R", "h")
# `D(y)[i]` = the read
REFUSED = {
    "site in the array and the subscripts": _op("index", RH, _op("+", _op("floor", "h"), 1), "i"),
    "operand of another rank than the read": _op("index", RH, "i"),
    "shape operator": _op("index", _op("*", "h", _op("transpose", "R")), "i", 1),
}


@pytest.mark.parametrize("case", REFUSED)
@pytest.mark.parametrize("coefficients", [True, False])
def test_refused(case, coefficients, valid_dir):
    d = json.loads((valid_dir / "whole_array_read.esm").read_text())
    d["models"]["M"]["equations"][5]["rhs"]["expr"] = REFUSED[case]
    file = ea.load_string(json.dumps(d))
    with pytest.raises(DerivativeRuleError, match="`index` of a non-variable array expression"):
        jacobian_bands(file, "M", coefficients=coefficients)


def test_local_index_and_narrow_operand_first(valid_dir):
    d = json.loads((valid_dir / "whole_array_read.esm").read_text())
    eq = d["models"]["M"]["equations"]
    eq[5]["rhs"]["expr"] = _op("index", _op("*", "B", "i"), "i")
    eq[6]["rhs"]["expr"] = _op("index", _op("+", "B", "C"), "i", "k")
    bands = [serialize_band(e) for e in jacobian_bands(ea.load_string(json.dumps(d)), "M")]
    assert [(b["row"], b["col_idx"], b["coef"]) for b in bands if b["col"] == "B"] == [
        ("y", ["i"], "i"),
        ("z", ["i"], 1),
    ]

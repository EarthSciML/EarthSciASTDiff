"""A ``faq`` output index may be the singleton literal ``1`` (esm-spec
§4.3.1): a dimension of extent one that no index names. EarthSciDiscretizations'
tracer flux-boundary rule (varcoeff_face_laplacian_lev_tracer_frame), which
vertical mixing lowers to, writes each boundary layer of a [lev, tracer]
makearray as a faq with output_idx [1, s]; a column chemistry model reading
that mixing was refused with "singleton `1` output_idx entries not supported
yet". The bands of such a faq are those of its named dimensions pinned to row
1 on each singleton dimension (port of the Julia reference's
singleton_output_idx_test.jl and the Rust binding's
tests/singleton_output_idx.rs)."""

import json

import earthsci_ast as ea
import numpy as np
import pytest
from conftest import ref_golden
from earthsci_astdiff import BandError, jacobian_bands, serialize_band, stable_json
from earthsci_astdiff.bands import singleton_dims
from oracle import check_against_fd


def test_fixture_goldens(valid_dir, golden_dir):
    # the coefficient bands match the reference's byte for byte through the
    # expanded reference; the structure-only ones are composed at their uses
    # there (their order follows the definition's), so they wait for a loader
    # that keeps references
    flat = ea.flatten(ea.load_path(str(valid_dir / "singleton_output_idx.esm")))
    for co, tag in ((True, ""), (False, ".structure")):
        want = ref_golden(golden_dir / f"singleton_output_idx{tag}.bands.json")
        es = jacobian_bands(flat, coefficients=co)
        assert stable_json([serialize_band(e) for e in es]) == want


def test_fixture_values(valid_dir):
    # against central differences of earthsci_ast's own right-hand side (this
    # binding's loader expands the operator reference; the expanded makearray
    # carries the same singleton faqs)
    from docvals import doc_jacobian
    from earthsci_ast.simulation_array import evaluate_rhs

    file = ea.load_path(str(valid_dir / "singleton_output_idx.esm"))
    flat = ea.flatten(file)
    cells = [f"{s}[{k}]" for s in "ab" for k in range(1, 5)]
    x = {c: 0.4 + 0.37 * n for n, c in enumerate(cells)}
    J = doc_jacobian(file, "M", states=x).J

    def f(y):
        du = evaluate_rhs(flat, {f"M.{c}": v for c, v in y.items()}, 0.0, compiler="interpreter")
        return {c: du[f"M.{c}"] for c in cells}

    h = 1e-6
    nz = 0
    for c in cells:
        fp, fm = f(x | {c: x[c] + h}), f(x | {c: x[c] - h})
        for r in cells:
            want = (fp[r] - fm[r]) / (2 * h)
            if abs(want) > 1e-8:
                nz += 1
                assert (r, c) in J, f"pattern misses {(r, c)} = {want}"
            assert J.get((r, c), 0.0) == pytest.approx(want, abs=1e-6), (r, c)
    assert nz > 0 and set(J) <= {(r, c) for r in cells for c in cells}


def _u(i, j):
    return {"op": "index", "args": ["u", i, j]}


def _single(row):
    """``2·u[row, j]`` as a faq over ``(1, j)``."""
    return {
        "op": "faq",
        "args": [],
        "output_idx": [1, "j"],
        "ranges": {"j": [1, 2]},
        "expr": {"op": "*", "args": [2.0, _u(row, "j")]},
    }


def _one_state(nx, rhs):
    d = {
        "esm": "1.1.0",
        "metadata": {"name": "S"},
        "index_sets": {"x": {"kind": "interval", "size": nx}, "y": {"kind": "interval", "size": 2}},
        "models": {
            "S": {
                "variables": {"u": {"type": "unknown", "shape": ["x", "y"], "default": 0.5}},
                "equations": [{"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": rhs}],
            }
        },
    }
    return ea.load_string(json.dumps(d))


def test_singleton_faq_as_a_makearray_value():
    # D(u) = makearray(0 over [1,3]×[1,2]; 2·u[3, j] over row 2)
    rhs = {
        "op": "makearray",
        "args": [],
        "regions": [[[1, 3], [1, 2]], [[2, 2], [1, 2]]],
        "values": [0.0, _single(3)],
    }
    file = _one_state(3, rhs)
    J = check_against_fd(file, 0.3 + 0.4 * np.arange(6), "S", npat=2)
    # row 2 reads row 3, nothing else does
    assert J[("u[2,1]", "u[3,1]")] == pytest.approx(2.0)
    assert J[("u[2,2]", "u[3,2]")] == pytest.approx(2.0)


def test_singleton_faq_as_a_right_hand_side():
    # D(u) = faq(1, j: 2·u[1, j]) for a one-row u
    J = check_against_fd(_one_state(1, _single(1)), [0.3, 0.7], "S", npat=2)
    assert J[("u[1,1]", "u[1,1]")] == pytest.approx(2.0)


def test_other_literals_are_refused():
    assert singleton_dims(["i", 1]) == [False, True]
    with pytest.raises(BandError):
        singleton_dims([2, "j"])


def test_singleton_region_overwrites_a_varying_background_and_keeps_its_scale():
    value = _single(3)
    value["expr"] = _u(3, "j")
    rhs = {
        "op": "makearray",
        "args": [],
        "regions": [[[1, 3], [1, 2]], [[2, 2], [1, 2]]],
        "values": ["u", {"op": "*", "args": [2, value]}],
    }
    for co in (True, False):
        entries = jacobian_bands(_one_state(3, rhs), "S", coefficients=co)
        got = {e.band.rows[0][0]: serialize_band(e) for e in entries}
        assert len(entries) == 3 and set(got) == {1, 2, 3}
        for row, col, coef in ((1, 1, 1), (2, 3, 2), (3, 3, 1)):
            b = got[row]
            assert b["rows"] == [[row, row], [1, 2]]
            assert b["row_idx"][0] == row
            assert b["col_idx"] == [col, b["row_idx"][1]]
            if co:
                assert b["coef"] == coef


def test_joined_observed_with_a_singleton_output_axis(valid_dir):
    path = valid_dir / "join_regrid.esm"
    file = ea.load_path(str(path))
    doc = json.loads(path.read_text())
    doc["index_sets"]["one"] = {"kind": "interval", "size": 1}
    model = doc["models"]["Regrid"]
    model["variables"]["B"]["shape"].insert(0, "one")
    model["equations"][0]["rhs"]["output_idx"].insert(0, 1)
    model["equations"][1]["rhs"]["expr"]["args"][0]["args"].insert(1, 1)
    singleton = ea.load_string(json.dumps(doc))
    for co in (True, False):
        want = jacobian_bands(file, "Regrid", coefficients=co)
        got = jacobian_bands(singleton, "Regrid", coefficients=co)
        assert stable_json([serialize_band(e) for e in got]) == stable_json(
            [serialize_band(e) for e in want]
        )

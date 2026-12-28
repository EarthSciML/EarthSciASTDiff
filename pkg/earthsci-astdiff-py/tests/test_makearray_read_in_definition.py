"""A ``makearray`` that a scalar definition's body reads at a cell (spec §3.6).
Byte-identical to the Julia reference's goldens where the loader keeps
operator references; the values, evaluated by EarthSciAST from this binding's
``JvpEval`` document, are checked against the closed form."""

import earthsci_ast as ea
import pytest
from conftest import ref_golden
from docvals import doc_jacobian
from earthsci_astdiff import jacobian_bands, serialize_band, stable_json

NAME = "makearray_read_in_definition"
BY_POSITION = "makearray_read_by_position"


@pytest.mark.parametrize("name", [NAME, BY_POSITION])
def test_goldens(valid_dir, golden_dir, name):
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    text = stable_json([serialize_band(e) for e in jacobian_bands(file, "M")])
    assert text == ref_golden(golden_dir / f"{name}.bands.json")


def test_boundary_flux_is_a_column_of_the_first_row(valid_dir):
    bands = [
        serialize_band(e) for e in jacobian_bands(ea.load_path(str(valid_dir / f"{NAME}.esm")), "M")
    ]
    assert [b["rows"] for b in bands if (b["row"], b["col"]) == ("q", "g")] == [[[1, 1]]]


def test_values(valid_dir):
    q, g = [1.0, 2.5, -3.0, 0.75], 0.7
    k, rho = [0.0, 1.5, 2.0, 0.5, 0.0], [1.25, 1.0, 0.8, 0.5]
    # D(q)[i] = (K[i+1] (q[i+1] - q[i]) - K[i] (q[i] - q[i-1])) / rho[i], with
    # the flux g through the first face and none through the last
    want = {("q[1]", "g"): -1.0 / rho[0], ("g", "g"): -1.0}
    for i in range(4):
        row = f"q[{i + 1}]"
        want[row, row] = -(k[i] + k[i + 1]) / rho[i]
        if i > 0:
            want[row, f"q[{i}]"] = k[i] / rho[i]
        if i < 3:
            want[row, f"q[{i + 2}]"] = k[i + 1] / rho[i]
    # D(r)[i] = q[1]^2, and q[3] q[1] from the third cell on
    for i in (1, 2):
        want[f"r[{i}]", "q[1]"] = 2.0 * q[0]
    for i in (3, 4):
        want[f"r[{i}]", "q[1]"], want[f"r[{i}]", "q[3]"] = q[2], q[0]
    states = {"g": g} | {f"q[{i + 1}]": v for i, v in enumerate(q)}
    states |= {f"r[{i}]": 0.0 for i in range(1, 5)}
    got = doc_jacobian(ea.load_path(str(valid_dir / f"{NAME}.esm")), "M", states=states).J
    for cell in set(got) | set(want):
        assert got.get(cell, 0.0) == pytest.approx(want.get(cell, 0.0), rel=1e-12, abs=1e-12), cell


def test_multiplied_read_values(valid_dir):
    q, g = [1.0, 2.5, -3.0, 0.75], 0.7
    # D(r)[i] = g q[1]^2, and g q[3] q[1] from the third cell on
    want = {}
    for i in (1, 2):
        want[f"r[{i}]", "q[1]"], want[f"r[{i}]", "g"] = 2.0 * g * q[0], q[0] ** 2
    for i in (3, 4):
        want[f"r[{i}]", "q[1]"], want[f"r[{i}]", "q[3]"] = g * q[2], g * q[0]
        want[f"r[{i}]", "g"] = q[2] * q[0]
    states = {"g": g} | {f"q[{i + 1}]": v for i, v in enumerate(q)}
    states |= {f"{u}[{i}]": 0.0 for u in "rs" for i in range(1, 5)}
    got = doc_jacobian(ea.load_path(str(valid_dir / f"{BY_POSITION}.esm")), "M", states=states).J
    got = {cell: v for cell, v in got.items() if cell[0].startswith("r[")}
    for cell in set(got) | set(want):
        assert got.get(cell, 0.0) == pytest.approx(want.get(cell, 0.0), rel=1e-12, abs=1e-12), cell


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_beta_faq uses positions as FAQ indices after the loader expands cubes",
)
def test_offset_reference_values(valid_dir):
    # cubes spans k = 2:3, so D(s)[i] = 2 q[i+1]^3 for i = 1, 2.
    states = {"q[1]": 1.0, "q[2]": 2.5, "q[3]": -3.0, "q[4]": 0.75}
    got = doc_jacobian(ea.load_path(str(valid_dir / f"{BY_POSITION}.esm")), "M", states=states).J
    want = {
        ("s[1]", "q[2]"): 6.0 * states["q[2]"] ** 2,
        ("s[2]", "q[3]"): 6.0 * states["q[3]"] ** 2,
    }
    got = {cell: v for cell, v in got.items() if cell[0].startswith("s[") and v != 0}
    assert got == pytest.approx(want)

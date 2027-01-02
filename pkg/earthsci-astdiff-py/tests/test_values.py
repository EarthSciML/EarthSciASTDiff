"""The Jacobian EarthSciAST evaluates from this binding's ``JvpEval`` product
document (tests/docvals.py) against the Julia reference's value goldens
(tests/goldens/*.jvals.json): the stored (row, col) key set — the structural
pattern — must match EXACTLY and every value to 1e-10 relative (bit-equality
across runtimes is unrealistic — evaluation order differs)."""

import json

import earthsci_ast as ea
import pytest
from docvals import doc_jacobian
from earthsci_astdiff import BandError, jacobian_bands

NAMES = (
    "bd_chem",
    "adv_interior",
    "contracted_ops",
    "flux_form_adv",
    "minmod_adv",
    "contracting_observed",
    "tgrad_photolysis",
    "forcing_bracket",
    "filtered_scan",
    "semiring_reduce",
    "faq_operand_list",
    "pre_operator",
    "recurrence_sweep",
    "pbl_rank1",
    "array_ifelse",
    "array_ifelse_cells",
    "elementwise_quotient",
    "faq_elementwise",
    "guarded_partials",
    "narrow_step",
    "narrow_step_bypassed",
    "narrow_step_shared",
    "elementwise_operators",
    "operator_cells",
    "faq_elementwise_alignment",
    "scalar_broadcast",
)


# (fixture, axis, golden suffix) beyond the default states-axis goldens; the
# array parameters / forcing buffers take their document defaults.
AXIS_VALUES = (
    ("tgrad_photolysis", "time", ""),
    ("tgrad_named_steps", "time", ""),
    ("tgrad_surface", "time", ""),
    ("forcing_bracket", "forcing", ""),
    ("forcing_bracket", "forcing", ".w0"),
    ("forcing_bracket", "parameters", ""),
    ("forcing_bracket", "parameters", ".w0"),
    ("recurrence_sweep", "parameters", ""),
    ("scalar_broadcast", "parameters", ""),
    ("scalar_broadcast", "time", ""),
    ("elementwise_operators", "parameters", ""),
    ("operator_cells", "parameters", ""),
)


@pytest.mark.parametrize("name,wrt,sfx", [(n, "states", "") for n in NAMES] + list(AXIS_VALUES))
def test_values_golden(name, wrt, sfx, golden_dir, valid_dir):
    tag = name if wrt == "states" else f"{name}.{wrt}{sfx}"
    g = json.loads((golden_dir / f"{tag}.jvals.json").read_text())
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    got = doc_jacobian(
        file, next(iter(file.models)), wrt=wrt, states=g["u"], params=g["params"], t=g["t"]
    ).J
    want = {(r, c): v for r, c, v in g["entries"]}
    assert set(got) == set(want)
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=1e-10, abs=1e-13), k


@pytest.mark.parametrize("coefficients", [True, False])
def test_faq_operand_rejects_strided_reduction(valid_dir, coefficients):
    doc = json.loads((valid_dir / "faq_elementwise.esm").read_text())
    faq = doc["models"]["M"]["equations"][0]["rhs"]["args"][0]
    faq["ranges"]["j"] = [1, 2, 3]
    faq["expr"] = {"op": "index", "args": ["Q", "i", "j"]}
    file = ea.load_string(json.dumps(doc))
    with pytest.raises(BandError, match="reduced index `j` has a strided range"):
        jacobian_bands(file, "M", coefficients=coefficients)

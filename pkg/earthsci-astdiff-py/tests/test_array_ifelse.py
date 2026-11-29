"""An array-level `ifelse` with a scalar condition around a discretized
operator (issue #89, spec §3.5; bands.jl `_bands_ifelse!`): each branch
bands as itself, a `makearray` branch included, its coefficients gated by
the condition. The goldens are checked with the others (test_goldens,
test_blocks, test_values, test_products); here the values agree with central
differences with either branch taken by each equation, and the condition's
reads are structural only."""

import json

import earthsci_ast as ea
import numpy as np
import pytest
from earthsci_astdiff import BandError, jacobian_bands, sysview
from oracle import check_against_fd, rhs_function


def _variant(valid_dir, defaults=None, edit=None):
    d = json.loads((valid_dir / "array_ifelse.esm").read_text())
    m = d["models"]["Col"]
    for k, v in (defaults or {}).items():
        m["variables"][k]["default"] = v
    if edit:
        edit(m)
    return ea.load_string(json.dumps(d))


def test_array_ifelse_bands(valid_dir):
    file = ea.load_path(str(valid_dir / "array_ifelse.esm"))
    entries = jacobian_bands(sysview(file, "Col"))
    # the condition `temp[1] > thr` carries no derivative: no (s, temp) entry
    assert list(dict.fromkeys((e.u, e.v) for e in entries)) == [("temp", "temp"), ("s", "s")]
    # but its read is structural (spec §2.1)
    so = jacobian_bands(sysview(file, "Col"), coefficients=False)
    assert {(e.u, e.v) for e in so} == {("temp", "temp"), ("s", "s"), ("s", "temp")}


@pytest.mark.parametrize("mask,thr", [(1.0, 2.0), (0.0, 2.0), (1.0, 0.0), (0.0, 0.0)])
def test_array_ifelse_values(valid_dir, mask, thr):
    # each equation's condition true and false
    file = _variant(valid_dir, {"ice_mask": mask, "thr": thr})
    _, names, _ = rhs_function(file, "Col")
    rng = np.random.default_rng(89)
    for _ in range(2):
        check_against_fd(file, 0.3 + rng.random(len(names)), "Col")


def test_array_ifelse_array_condition_refused(valid_dir):
    # an array-valued condition is elementwise: a makearray branch is refused
    def edit(m):
        m["equations"][0]["rhs"]["args"][0]["args"][0] = "s"

    with pytest.raises(BandError):
        jacobian_bands(sysview(_variant(valid_dir, edit=edit), "Col"))

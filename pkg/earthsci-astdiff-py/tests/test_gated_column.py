"""A gated column (spec §4.5, the composition, step 3; EarthSciASTDiff#90):
the tendency reads an observed divergence only through two terms gated on
the ice thickness, ``ifelse(thck > thklim, div, 0) / rhoc −
ifelse(thck > thklim, q·div, 0)``. At ``thck = 0`` the gate is closed and the
divergence and its composed derivative are not finite (``1/dz``, ``dz = 0``):
the derivative through ``div`` is a sum of guarded terms, and its product
with ``_du_div`` must keep each guard outside, never ``0·NaN``. The shared
golden (tests/goldens/gated_column.points.json) holds ``J`` and ``Jᵀλ`` with
the gate closed and open (matching central differences there); the Julia
and Rust bindings check it too."""

import json
import math

import earthsci_ast as ea
import pytest
from docvals import doc_jacobian, doc_vjp


def _close(got, want, what):
    if want == 0:
        assert got == 0, what
    else:
        assert got == pytest.approx(want, rel=1e-12), what


def test_the_shared_points(golden_dir, valid_dir):
    g = json.loads((golden_dir / "gated_column.points.json").read_text())
    file = ea.load_path(str(valid_dir / "gated_column.esm"))
    model = next(iter(file.models))
    for pt in g["points"]:
        got = doc_jacobian(
            file, model, wrt="states", states=pt["u"], params=g["params"], t=g["t"]
        ).J
        assert all(math.isfinite(v) for v in got.values()), got
        for r, c, v in pt["entries"]:
            _close(got.get((r, c), 0.0), v, (r, c))
        vjp = doc_vjp(
            file, g["lambda"], model, wrt="states", states=pt["u"], params=g["params"], t=g["t"]
        )
        assert all(math.isfinite(v) for v in vjp.values()), vjp
        for c, v in pt["vjp"]:
            _close(vjp[c], v, c)

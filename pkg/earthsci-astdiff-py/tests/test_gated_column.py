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
import numpy as np
import pytest
from docvals import doc_jacobian, doc_vjp
from earthsci_ast.numpy_interpreter import evaluate
from earthsci_astdiff.expr_helpers import mul, op, skey
from earthsci_astdiff.simplify_branches import simp
from earthsci_astdiff.steps import guarded_mul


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


def test_guarded_mul_keeps_every_guard_outside():
    """Every guard of the outer coefficient stays outside the product — of a
    sum, a difference, a negation, a quotient's numerator, a product's
    factor and a branch of an ``ifelse`` that is not itself a guard — and
    nothing else is guarded."""
    c = op(">", "h", "h0")

    def gd(a):
        return op("ifelse", c, a, 0)

    y = op("/", 1, "h")  # 1/0 = inf where the guard closes

    def at(e, h):
        return float(evaluate(simp(e), {"h": h, "h0": 1.0, "a": 2.0, "b": 3.0}))

    with_guards = [
        op("+", gd("a"), gd("b")),
        op("-", gd("a"), gd("b")),
        op("-", gd("a")),
        op("/", gd("a"), "b"),
        op("*", "b", op("+", gd("a"), gd(1))),
        op("/", op("+", gd("a"), op("-", gd("b"))), "b"),
        # an ``ifelse`` with no literal-zero branch whose branch holds
        # guards: open (h < 5) at both points, and closed at h = 2
        # (h < 1.5), where its other branch is the plain product
        op("ifelse", op("<", "h", 5), op("+", gd("a"), gd("b")), "b"),
        op("ifelse", op("<", "h", 1.5), op("+", gd("a"), gd("b")), "b"),
        op("*", "b", op("ifelse", op("<", "h", 5), op("-", gd("a")), "b")),
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        for outer in with_guards:
            assert at(guarded_mul(outer, y), 0.0) == 0, skey(outer)
            assert at(guarded_mul(outer, y), 2.0) == pytest.approx(at(outer, 2.0) * 0.5)
    # an outer coefficient without a guard is a plain product
    plain = op("+", "a", "b")
    assert skey(guarded_mul(plain, y)) == skey(mul(plain, y))

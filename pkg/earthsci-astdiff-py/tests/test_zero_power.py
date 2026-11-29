"""The power rule at a zero base (spec §3, ``^``): in a product over ions of
``m^stoich`` with a parameter exponent, an absent ion (``m = 0``) whose
exponent is 0 made ``x·b^(x−1)`` = ``0·0^(−1)`` NaN, where the derivative of
``b^0`` is 0; with a state exponent, ``b^x·log(b)`` = ``0·(−Inf)`` made the
derivative in ``x`` NaN, where it is 0. The shared golden
(tests/goldens/zero_power_product.points.json) holds the exact derivatives
at the singular point and at a point away from it, where they match central
differences; the Julia and Rust bindings check it too."""

import json
import math

import earthsci_ast as ea
import numpy as np
import pytest
from docvals import doc_jacobian
from earthsci_ast.esm_types import ExprNode
from earthsci_ast.numpy_interpreter import EvalContext, eval_expr
from earthsci_astdiff import Site, skey
from earthsci_astdiff.expr_helpers import is_zero
from earthsci_astdiff.scalar_rules import dscalar


def test_the_shared_points(golden_dir, valid_dir):
    g = json.loads((golden_dir / "zero_power_product.points.json").read_text())
    file = ea.load_path(str(valid_dir / "zero_power_product.esm"))
    for pt in g["points"]:
        got = doc_jacobian(
            file,
            next(iter(file.models)),
            wrt="states",
            states=pt["u"],
            params=g["params"],
            t=g["t"],
        ).J
        assert all(math.isfinite(v) for v in got.values()), got
        for r, c, v in pt["entries"]:
            gv = got.get((r, c), 0.0)
            if v == 0:
                assert gv == 0, (r, c)
            else:
                assert gv == pytest.approx(v, rel=1e-12), (r, c)


def _value(e, **env):
    """``e`` at the scalar point ``env``, by EarthSciAST's interpreter."""
    ctx = EvalContext(
        state_layout={}, state_shapes={}, param_values=env, observed_values={}, y=np.zeros(0), t=0.0
    )
    return float(eval_expr(e, ctx))


def test_the_rule():
    """A literal exponent 0 gives 0, another literal the usual form, and an
    exponent that is not a literal the guarded form, which is 0 at b = 0,
    x = 0 and x·b^(x−1) elsewhere."""

    def d(x):
        return dscalar(ExprNode(op="^", args=["b", x]), Site.of("b"))

    assert is_zero(d(0))
    assert "ifelse" not in skey(d(3))
    assert "ifelse" in skey(d("x"))
    assert _value(d("x"), b=0.0, x=0.0) == 0.0
    assert _value(d("x"), b=0.5, x=1.5) == pytest.approx(1.5 * 0.5**0.5, rel=1e-14)


def test_the_exponent_term():
    """A literal base as written; a base that is not a literal guarded in the
    logarithm, which is 0 at b = 0 (where b^x is constant in x) and
    b^x·log(b) elsewhere."""

    def dx(b):
        return dscalar(ExprNode(op="^", args=[b, "x"]), Site.of("x"))

    assert "ifelse" not in skey(dx(2))
    assert "ifelse" in skey(dx("b"))
    for x in (0.0, 1.5):
        assert _value(dx("b"), b=0.0, x=x) == 0.0
    assert _value(dx("b"), b=0.5, x=1.5) == pytest.approx(0.5**1.5 * math.log(0.5), rel=1e-14)

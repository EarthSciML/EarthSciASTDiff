"""The special functions of esm 2.6.0 (spec §3.1). ``erf`` and ``erfc`` have
rules: ``±(2/√π)·exp(−a²)·d[a]``, the constant a literal. ``gamma`` and
``loggamma`` have none an esm document can write — their derivatives need
the digamma function — so the full mode refuses them, naming digamma, and
the structure-only mode (§2.1) reports their pattern. The shared fixtures
(tests/valid/special_functions.esm, gamma_ops.esm) declare esm 2.6.0, which
earthsci_ast loads from 0.17 on (its ``SCHEMA_VERSION`` 2.6.0): on an older
release their tests skip. The Julia and Rust bindings check the same
goldens."""

import json
import math
import re

import earthsci_ast as ea
import pytest
from docvals import doc_jacobian, doc_vjp
from earthsci_ast.esm_types import ExprNode
from earthsci_astdiff import (
    Site,
    jacobian_bands,
    jacobian_block,
    jacobian_pattern,
    jvp_document,
    serialize_band,
    skey,
    stable_json,
    sysview,
    vjp_document,
)
from earthsci_astdiff.emit import _evaluation_document
from earthsci_astdiff.expr_helpers import is_zero, mul, op
from earthsci_astdiff.scalar_rules import (
    _TWO_OVER_SQRT_PI,
    DerivativeRuleError,
    drule_check,
    dscalar,
)


def _schema() -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", getattr(ea, "SCHEMA_VERSION", "0"))[:2])


needs_esm26 = pytest.mark.skipif(
    _schema() < (2, 6),
    reason="esm 2.6.0 (gamma, loggamma, erf, erfc) needs earthsci_ast 0.17",
)


def _bands(entries) -> str:
    return stable_json([serialize_band(e) for e in entries])


def _close(got, want, what):
    if want == 0:
        assert got == 0, what
    else:
        assert got == pytest.approx(want, rel=1e-12), what


def test_the_rules():
    s = Site.of("x")
    sq = op("*", 3, "x")
    assert _TWO_OVER_SQRT_PI == 2 / math.sqrt(math.pi)
    # erf: c·exp(−a²)·d[a]; erfc: its negation
    want = mul(_TWO_OVER_SQRT_PI, op("exp", op("-", op("^", sq, 2))), 3)
    assert skey(dscalar(op("erf", sq), s)) == skey(want)
    assert skey(dscalar(op("erfc", sq), s)) == skey(op("-", want))
    assert is_zero(dscalar(op("erf", "k"), s))
    # gamma, loggamma: refused, naming digamma, unless the site does not occur
    for o in ("gamma", "loggamma"):
        with pytest.raises(DerivativeRuleError, match=f"`{o}`.*digamma"):
            dscalar(op(o, sq), s)
        with pytest.raises(DerivativeRuleError, match="underivable_operator"):
            dscalar(op(o, sq), s)
        assert is_zero(dscalar(op(o, "k"), s))
        with pytest.raises(DerivativeRuleError, match="digamma"):
            dscalar(op("*", "k", op("exp", op(o, "x"))), s)
    # the structure-only check: erf/erfc as dscalar; gamma/loggamma nonzero
    # where their operand's derivative is, and never refused
    for e in (op("erf", sq), op("erfc", op("sign", "x")), op("erf", "k")):
        assert drule_check(e, s) == (not is_zero(dscalar(e, s))), e
    for o in ("gamma", "loggamma"):
        assert drule_check(op(o, sq), s)
        assert drule_check(op("+", "k", op(o, op("exp", "x"))), s)
        assert not drule_check(op(o, op("floor", "x")), s)
        assert not drule_check(op(o, "k"), s)
    assert isinstance(op("erf", "x"), ExprNode)


def test_never_constant_folded():
    """Each binding's evaluator computes the special functions with its own
    library, none correctly rounded, so a folded literal could differ by an
    ulp: the coefficient simplifier keeps the node (its arguments
    simplified), as the Julia reference does."""
    from earthsci_astdiff.simplify_branches import simp

    for o in ("gamma", "loggamma", "erf", "erfc"):
        assert skey(simp(op(o, 2.5))) == skey(op(o, 2.5))
        assert skey(simp(op("*", op(o, op("+", 1, 1.5)), "x"))) == skey(op("*", op(o, 2.5), "x"))
        assert skey(simp(op("*", op(o, 2.5), 1, "x"))) == skey(op("*", op(o, 2.5), "x"))
        assert is_zero(simp(op("*", op(o, 2.5), 0)))
    nested = op("erf", op("gamma", 2.5))
    assert skey(simp(op("+", nested, 0))) == skey(nested)
    # every other op still folds
    assert simp(op("exp", 0)) == 1


@needs_esm26
def test_special_functions_goldens(valid_dir, golden_dir):
    name = "special_functions"
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    model = next(iter(file.models))
    assert _bands(jacobian_bands(file, model)) == (golden_dir / f"{name}.bands.json").read_text()
    block = jacobian_block(file, model)
    assert stable_json(block) == (golden_dir / f"{name}.block.json").read_text()
    sv = sysview(file, model)
    ev, _ = _evaluation_document(sv, jacobian_bands(sv))
    # a derived document holding `erf` or `gamma` declares esm 2.6.0
    assert ev["esm"] == "2.6.0"
    assert stable_json(ev) == (golden_dir / f"{name}.evaldoc.json").read_text()
    for kind, build in (("jvp", jvp_document), ("vjp", vjp_document)):
        doc, _ = build(file, model)
        assert doc["esm"] == "2.6.0"
        assert stable_json(doc) == (golden_dir / f"{name}.{kind}.evaldoc.json").read_text()
    so = jacobian_bands(sv, coefficients=False)
    assert _bands(so) == (golden_dir / f"{name}.structure.bands.json").read_text()


@needs_esm26
def test_special_functions_points(valid_dir, golden_dir):
    g = json.loads((golden_dir / "special_functions.points.json").read_text())
    file = ea.load_path(str(valid_dir / "special_functions.esm"))
    model = next(iter(file.models))
    for pt in g["points"]:
        got = doc_jacobian(
            file, model, wrt="states", states=pt["u"], params=g["params"], t=g["t"]
        ).J
        assert all(math.isfinite(v) for v in got.values()), got
        assert set(got) >= {(r, c) for r, c, _ in pt["entries"]}
        for r, c, v in pt["entries"]:
            _close(got[(r, c)], v, (r, c))
        vjp = doc_vjp(
            file, g["lambda"], model, wrt="states", states=pt["u"], params=g["params"], t=g["t"]
        )
        for c, v in pt["vjp"]:
            _close(vjp[c], v, c)


@needs_esm26
def test_gamma_ops(valid_dir, golden_dir):
    """The full mode refuses gamma and loggamma of a state, naming digamma;
    the structure-only mode gives their pattern."""
    file = ea.load_path(str(valid_dir / "gamma_ops.esm"))
    model = next(iter(file.models))
    with pytest.raises(DerivativeRuleError, match="digamma"):
        jacobian_bands(file, model)
    with pytest.raises(DerivativeRuleError, match="digamma"):
        jvp_document(file, model)
    so = jacobian_bands(sysview(file, model), coefficients=False)
    assert _bands(so) == (golden_dir / "gamma_ops.structure.bands.json").read_text()
    pairs, _ = jacobian_pattern(file, model, coefficients=False)
    assert sorted(pairs) == [
        ("u[1]", "u[1]"),
        ("u[2]", "u[2]"),
        ("u[3]", "u[3]"),
        ("v", "u[3]"),
        ("v", "v"),
    ]

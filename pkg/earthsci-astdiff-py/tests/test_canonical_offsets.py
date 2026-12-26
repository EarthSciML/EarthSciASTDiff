"""The structure-only option "canonical offsets" (spec §2.1): column indices
composed through a chain of observed stencils are written one way, so
composites reading the same cells merge. The points are the default's."""

import json
from pathlib import Path

import earthsci_ast as ea
import pytest
from earthsci_ast.esm_types import ExprNode
from earthsci_astdiff import jacobian_bands, serialize_band, stable_json, sysview
from earthsci_astdiff.clip import canon_index
from earthsci_astdiff.emit import foreach_point


def _chain():
    # u' = b[i+1] + b[i-1], b = a[i+1] + a[i-1], a = u[i+1] + u[i-1]: three
    # levels of a centred stencil, each column offset reached by several
    # chains, spelled differently by each (`(i + 1) - 1`, `(i - 1) + 1`, ...)
    def ix(a, o):
        return {"op": "index", "args": [a, {"op": o, "args": ["i", 1]}]}

    def faq(lo, hi, a):
        interior = {
            "op": "faq",
            "output_idx": ["i"],
            "args": [],
            "ranges": {"i": [lo, hi]},
            "expr": {"op": "+", "args": [ix(a, "+"), ix(a, "-")]},
        }

        return {
            "op": "makearray",
            "args": [],
            "regions": [[[1, 10]], [[lo, hi]]],
            "values": [0, interior],
        }

    d = {
        "esm": "1.1.0",
        "metadata": {"name": "composed_offsets"},
        "index_sets": {"x": {"kind": "interval", "size": 10}},
        "models": {
            "M": {
                "variables": {
                    "u": {"type": "unknown", "shape": ["x"], "default": [0.1] * 10},
                    "a": {"type": "unknown", "shape": ["x"]},
                    "b": {"type": "unknown", "shape": ["x"]},
                },
                "equations": [
                    {"lhs": "a", "rhs": faq(2, 9, "u")},
                    {"lhs": "b", "rhs": faq(3, 8, "a")},
                    {"lhs": {"op": "D", "args": ["u"], "wrt": "t"}, "rhs": faq(4, 7, "b")},
                ],
            }
        },
    }
    return ea.load_string(json.dumps(d))


def _points(entries):
    return {
        (f"{en.u}/{en.v}", tuple(cell), tuple(ci))
        for en in entries
        for cell, _, _, ci in foreach_point(en.band)
    }


def _cidx(entries):
    return {stable_json(serialize_band(en)["col_idx"]) for en in entries}


def test_canonical_offsets_merge_composites_and_keep_points():
    sv = sysview(_chain(), "M")
    plain = jacobian_bands(sv, coefficients=False)
    canon = jacobian_bands(sv, coefficients=False, canonical_offsets=True)
    assert _points(canon) == _points(plain)
    # u reads itself at offsets -3, -1, +1, +3 through the chain
    assert {c[0] - r[0] for _, r, c in _points(canon)} == {-3, -1, 1, 3}
    assert len(canon) < len(plain)
    # one column index per offset, each written `x + k` or `x - k`
    written = _cidx(canon)
    assert len(written) == 4
    for w in written:
        e = json.loads(w)[0]
        assert e["op"] in ("+", "-") and isinstance(e["args"][0], str) and e["args"][1] > 0
    # the default is unchanged after a call with the option
    again = jacobian_bands(sv, coefficients=False)
    assert _cidx(again) == _cidx(plain) and len(again) == len(plain)
    # an option of the structure-only mode only
    with pytest.raises(ValueError):
        jacobian_bands(sv, canonical_offsets=True)


def _o(op, *args):
    return ExprNode(op=op, args=list(args))


def test_canon_index():
    box = {"i": (1, 10)}

    def ci(e):
        return canon_index(e, box)

    assert ci(_o("-", _o("+", _o("+", "i", 1), 1), 1)) == _o("+", "i", 1)
    assert ci(_o("+", _o("-", "i", 1), 1)) == "i"
    assert ci(_o("+", "i", -2)) == _o("-", "i", 2)
    assert ci(_o("-", _o("-", "i", 1), 2)) == _o("-", "i", 3)
    e = _o("+", "i", 2)
    assert ci(e) is e
    for e in ("i", 3, _o("+", "i", "j"), _o("*", 2, "i"), _o("-", 1, "i")):
        assert ci(e) is e


@pytest.mark.parametrize("model", ["mixed", "lossy", "fractional"])
def test_canonical_offsets_use_common_merge_and_keep_point_values(model):
    fixture = Path(__file__).resolve().parents[3] / "tests" / "support" / "canonical_offsets.esm"
    file = ea.load_path(str(fixture))
    sv = sysview(file, model)
    canon = jacobian_bands(sv, coefficients=False, canonical_offsets=True)
    plain = jacobian_bands(sv, coefficients=False)
    fresh = jacobian_bands(sysview(file, model), coefficients=False)
    assert _cidx(plain) == _cidx(fresh)
    assert len(plain) == len(fresh)
    assert _points(canon) == _points(plain)
    if model == "mixed":
        assert len(canon) == len(plain) == 1
        assert _cidx(canon) != _cidx(plain)
    elif model == "lossy":
        assert ("u/u", (3,), (4,)) in _points(plain)
        assert _cidx(canon) == _cidx(plain)
    else:
        assert ("u/u", (1,), (2,)) in _points(plain)


def test_canonical_offsets_keep_recurrence_points(valid_dir):
    file = ea.load_path(str(valid_dir / "recurrence_sweep.esm"))
    sv = sysview(file, "RecurrenceSweep")
    canon = jacobian_bands(sv, coefficients=False, canonical_offsets=True)
    plain = jacobian_bands(sv, coefficients=False)
    assert _points(canon) == _points(plain)

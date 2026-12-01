"""Structure-only pieces through a recurrence coalesce into the boxes they
tile, exactly (the reference's structure_only_test.jl "structure-only pieces
coalesce into the boxes they tile")."""

from __future__ import annotations

from earthsci_astdiff.bands import Band
from earthsci_astdiff.coalesce import coalesce_guards
from earthsci_astdiff.emit import foreach_point
from earthsci_astdiff.expr_helpers import op, skey


def _e():
    return op("+", op("*", op("-", "m", 1), 4), "g")  # flat index 1..12


def _clamp(off):
    return op("min", op("max", op("-", _e(), off), 1), 4)


def _piece(lo, hi, off, col=2):
    return Band(
        [(1, 3)],
        ["i"],
        [col],
        None,
        [("m", 1, 3), ("g", 1, 4)],
        op(
            "and",
            op("<=", "m", "i"),
            op("<=", lo, _e()),
            op("<=", _e(), hi),
            op(">=", _clamp(off), 1),
            op("<=", _clamp(off), 4),
        ),
    )


def _pts(bs):
    return {(tuple(c), tuple(ci)) for b in bs for c, _, _, ci in foreach_point(b)}


def test_pieces_coalesce_into_the_boxes_they_tile():
    bs = [_piece(1, 4, 0), _piece(5, 8, 4), _piece(9, 12, 8)]
    got = coalesce_guards(bs)
    assert len(got) == 1
    assert _pts(got) == _pts(bs)
    assert "min" not in skey(got[0].guard)
    # a gap: no merge across it, the same list back
    gap = [_piece(1, 4, 0), _piece(9, 12, 8)]
    assert coalesce_guards(gap) is gap
    # different column indices never merge
    mixed = [_piece(1, 4, 0), _piece(5, 8, 4, 3), _piece(9, 12, 8)]
    assert coalesce_guards(mixed) is mixed

    # an expression that is not an integer-valued index expression
    def real(lo, hi):
        return Band(
            [(1, 3)],
            ["i"],
            [2],
            None,
            [("m", 1, 3)],
            op("and", op("<=", lo, op("/", "m", 2)), op("<=", op("/", "m", 2), hi)),
        )

    rs = [real(0, 0), real(1, 1)]
    assert coalesce_guards(rs) is rs

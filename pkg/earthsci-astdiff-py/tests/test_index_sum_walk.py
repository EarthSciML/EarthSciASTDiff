"""The point walk's index sums (emit.py ``_IndexSum``; Julia
index_sum_walk_test.jl): a folded band's ``where`` counts, memoized per
binding of the names they read and bucketed through a ``lhs == c``
conjunct, admit exactly the points a direct evaluation of the guard at each
point admits."""

from __future__ import annotations

import json

from earthsci_astdiff.emit import _eval_guard, foreach_point, parse_band

BAND = """
{"row":"y","col":"u","rows":[[1,3]],"row_idx":["i"],"col_idx":["_c1"],
 "contracted":[["_c1",1,4]],"coef":1,
 "where":{"op":"and","args":[
  {"op":">=","args":[{"op":"faq","args":[],"output_idx":[],"reduce":"+","expr":1,
    "ranges":{"g":[1,3],"l":[1,2]},
    "filter":{"op":"and","args":[
      {"op":"==","args":[{"op":"-","args":[{"op":"+","args":["g","i"]},"l"]},"_c1"]},
      {"op":"<=","args":["l","g"]}]}},2]},
  {"op":">=","args":[{"op":"faq","args":[],"output_idx":[],"reduce":"+","expr":1,
    "ranges":{"g":[1,3]},"filter":{"op":"<=","args":["g","i"]}},2]}]}}
"""


def test_memoized_and_bucketed_index_sums():
    b = parse_band(json.loads(BAND)).band
    walked = sorted((cell[0], cidx[0]) for cell, _, _, cidx in foreach_point(b))
    direct = [
        (i, c)
        for i in range(1, 4)
        for c in range(1, 5)
        if _eval_guard(b.guard, {"i": float(i), "_c1": float(c)})
    ]
    assert walked == direct
    assert walked == [(2, 2), (2, 3), (3, 3), (3, 4)]

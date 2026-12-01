# The point walk's index sums (assemble.jl `_IndexSum`): a folded band's
# `where` counts, memoized per binding of the names they read and bucketed
# through a `lhs == c` conjunct, admit exactly the points a direct
# evaluation of the guard at each point admits. The first sum buckets on
# `g + i - l == _c1` (its key keeps `i`), the second memoizes on `i` alone.

const _INDEX_SUM_BAND = """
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

@testset "point walk: memoized and bucketed index sums" begin
    en = EarthSciASTDiff.parse_band(EarthSciASTDiff.JSON3.read(_INDEX_SUM_BAND, Dict{String, Any}))
    b = en.band
    walked = Tuple{Int, Int}[]
    EarthSciASTDiff._foreach_point(b) do cell, _, cidx
        push!(walked, (cell[1], cidx[1]))
    end
    direct = Tuple{Int, Int}[
        (i, c) for i in 1:3 for c in 1:4
            if EarthSciASTDiff._eval_guard(b.guard, Dict("i" => Float64(i), "_c1" => Float64(c)))
    ]
    @test walked == direct
    # (i, c): the count of (g, l), l ≤ g, with g + i - l = c is at least 2,
    # and i ≥ 2
    @test walked == [(2, 2), (2, 3), (3, 3), (3, 4)]
end

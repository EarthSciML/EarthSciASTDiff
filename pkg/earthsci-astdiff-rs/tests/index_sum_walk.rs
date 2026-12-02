//! The point walk's index sums (points.rs `IndexSum`; Julia
//! index_sum_walk_test.jl): a folded band's `where` counts, memoized per
//! binding of the names they read and bucketed through a `lhs == c`
//! conjunct, admit exactly the points a direct evaluation of the guard at
//! each point admits.

use std::collections::HashMap;

use earthsci_astdiff::emit::parse_band;
use earthsci_astdiff::points::{eval_guard, foreach_point};

const BAND: &str = r#"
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
"#;

#[test]
fn memoized_and_bucketed_index_sums() {
    let b = parse_band(&serde_json::from_str(BAND).unwrap())
        .unwrap()
        .band;
    let mut walked = Vec::new();
    foreach_point(&b, &mut |cell, _, _, cidx| {
        walked.push((cell[0], cidx[0]));
        Ok(())
    })
    .unwrap();
    walked.sort();
    let g = b.guard.as_ref().unwrap();
    let mut direct = Vec::new();
    for i in 1..=3_i64 {
        for c in 1..=4_i64 {
            let bind = HashMap::from([("i".to_string(), i as f64), ("_c1".to_string(), c as f64)]);
            if eval_guard(g, &bind).unwrap() {
                direct.push((i, c));
            }
        }
    }
    assert_eq!(walked, direct);
    assert_eq!(walked, vec![(2, 2), (2, 3), (3, 3), (3, 4)]);
}

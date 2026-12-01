//! The structural point walk over a band (the reference's `_foreach_point`):
//! every (row cell, contracted cell) a band's region and `where` guard admit,
//! with its column cell. Index arithmetic only — `const` gathers folded and
//! integer index expressions evaluated — never a coefficient: the band VALUES
//! are EarthSciAST's to compute, from the evaluation document.

use std::collections::{HashMap, HashSet};

use earthsci_ast::evaluate;
use earthsci_ast::{Expr, ExpressionNode};
use serde_json::Value;

use crate::bands::{Band, BandError};
use crate::clip::RIdx;
use crate::helpers::map_expr_children;
use crate::inline::all_names;
use crate::reductions::{conj_list, conjuncts, fresh};

type R<T> = Result<T, BandError>;

/// `foreach_point`'s callback: `(row cell, contracted cell, index binding,
/// column cell)`.
type PointFn<'a> = dyn FnMut(&[i64], &[i64], &HashMap<String, i64>, &[i64]) -> R<()> + 'a;
type PointWhileFn<'a> = dyn FnMut(&[i64], &[i64], &HashMap<String, i64>, &[i64]) -> R<bool> + 'a;

pub fn cellname(v: &str, cell: &[i64]) -> String {
    if cell.is_empty() {
        v.to_string()
    } else {
        format!(
            "{v}[{}]",
            cell.iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

fn fold_const_gathers(e: &Expr, bind: &HashMap<String, f64>) -> R<Expr> {
    let Expr::Operator(n) = e else {
        return Ok(e.clone());
    };
    if n.op == "index" {
        if let Some(Expr::Operator(cn)) = n.args.first() {
            if cn.op == "const" {
                // The literal as the JSON it was written as (EarthSciAST's
                // `ConstValue` serializes to it).
                let lit = serde_json::to_value(
                    cn.value
                        .as_ref()
                        .ok_or_else(|| BandError("const without value".into()))?,
                )
                .map_err(|e| BandError(format!("const value: {e}")))?;
                let mut v = &lit;
                for x in &n.args[1..] {
                    let i = eval_cidx(x, bind)?;
                    v = v
                        .as_array()
                        .and_then(|a| a.get((i - 1) as usize))
                        .ok_or_else(|| BandError("out-of-range const gather".into()))?;
                }
                return Ok(match v {
                    Value::Number(num) if num.is_i64() => Expr::Integer(num.as_i64().unwrap()),
                    _ => Expr::Number(
                        v.as_f64()
                            .ok_or_else(|| BandError("non-numeric const gather".into()))?,
                    ),
                });
            }
        }
    }
    let mut err: Option<BandError> = None;
    let out = map_expr_children(e, &mut |x| match fold_const_gathers(x, bind) {
        Ok(v) => v,
        Err(er) => {
            if err.is_none() {
                err = Some(er);
            }
            x.clone()
        }
    });
    match err {
        Some(er) => Err(er),
        None => Ok(out),
    }
}

pub fn eval_cidx(c: &Expr, bind: &HashMap<String, f64>) -> R<i64> {
    let folded = fold_const_gathers(c, bind)?;
    evaluate(&folded, bind)
        .map(|v| v.round() as i64)
        .map_err(|er| BandError(format!("evaluate cidx: {er:?}")))
}

/// A band guard at one point (assemble.jl `_eval_guard`): `const` gathers
/// folded like column indices, then evaluated; nonzero holds.
pub fn eval_guard(g: &Expr, bind: &HashMap<String, f64>) -> R<bool> {
    let folded = fold_const_gathers(&fold_index_sums(g, bind)?, bind)?;
    evaluate(&folded, bind)
        .map(|v| v != 0.0)
        .map_err(|er| BandError(format!("evaluate guard: {er:?}")))
}

/// An index sum's sorted index names and their literal ranges.
type SumRanges = (Vec<String>, Vec<(i64, i64)>);

/// The sorted index names and literal ranges of a scalar `reduce: "+"` faq
/// node over literal index ranges (the count of a folded contraction's
/// tuples in a `where` guard, spec §4 `contracted`), which
/// [`fold_index_sums`] folds to its value at a point; `None` for any other
/// node (assemble.jl `_is_index_sum`).
fn index_sum_ranges(n: &ExpressionNode) -> Option<SumRanges> {
    if n.op != "faq"
        || !n.output_idx.as_ref().is_none_or(|o| o.is_empty())
        || n.reduce.as_deref().unwrap_or("+") != "+"
    {
        return None;
    }
    let rs = n.ranges.as_ref()?;
    let mut names: Vec<String> = rs.keys().cloned().collect();
    names.sort();
    if names.is_empty() {
        return None;
    }
    let lits = names
        .iter()
        .map(|k| match &rs[k] {
            earthsci_ast::extension::types::RangeSpec::Interval([lo, hi]) => Some((*lo, *hi)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some((names, lits))
}

/// An expression at the binding, `const` gathers and index sums folded.
fn eval_num(e: &Expr, bind: &HashMap<String, f64>) -> R<f64> {
    let x = fold_const_gathers(&fold_index_sums(e, bind)?, bind)?;
    evaluate(&x, bind).map_err(|er| BandError(format!("evaluate guard: {er:?}")))
}

/// One index sum's body at the binding `b2`.
fn index_sum_body(body: Option<&Expr>, b2: &HashMap<String, f64>) -> R<f64> {
    match body {
        None => Ok(0.0),
        Some(Expr::Integer(i)) => Ok(*i as f64),
        Some(b) => eval_num(b, b2),
    }
}

/// Every scalar index sum in `e` folded to its value at the point: its
/// index tuples enumerated, its `filter` decided at each, its body summed
/// (assemble.jl `_fold_index_sums`).
fn fold_index_sums(e: &Expr, bind: &HashMap<String, f64>) -> R<Expr> {
    let Expr::Operator(n) = e else {
        return Ok(e.clone());
    };
    if let Some((names, lits)) = index_sum_ranges(n) {
        let mut b2 = bind.clone();
        let mut total = 0.0;
        for tup in product_first_fastest(&lits) {
            for (k, v) in names.iter().zip(&tup) {
                b2.insert(k.clone(), *v as f64);
            }
            if let Some(f) = &n.filter {
                if !eval_guard(f, &b2)? {
                    continue;
                }
            }
            total += index_sum_body(n.expr.as_deref(), &b2)?;
        }
        return Ok(Expr::Number(total));
    }
    let mut err: Option<BandError> = None;
    let out = map_expr_children(e, &mut |x| match fold_index_sums(x, bind) {
        Ok(v) => v,
        Err(er) => {
            if err.is_none() {
                err = Some(er);
            }
            x.clone()
        }
    });
    match err {
        Some(er) => Err(er),
        None => Ok(out),
    }
}

/// A memoized index sum: its total, or its totals bucketed by `lhs`'s value.
enum SumMemo {
    Total(f64),
    Buckets(HashMap<u64, f64>),
}

/// `x` as a hash key (`-0.0` as `0.0`).
fn fkey(x: f64) -> u64 {
    (x + 0.0).to_bits()
}

/// One index sum of a band guard across a point walk (assemble.jl
/// `_IndexSum`). Its value depends on the point only through `keys` (every
/// name it reads but binds), so it is enumerated once per distinct binding
/// of those, not once per point. Through a `lhs == c` filter conjunct with
/// `c` read nowhere else in the sum (a folded column dimension's
/// `cidx == _c`), `c` leaves the key: one enumeration buckets the tuples by
/// `lhs`'s value, and each `c` reads its bucket.
struct IndexSum {
    slot: String,
    node: Expr,
    names: Vec<String>,
    lits: Vec<(i64, i64)>,
    keys: Vec<String>,
    /// `(c, lhs, the filter's other conjuncts)`
    bucket: Option<(String, Expr, Option<Expr>)>,
    memo: HashMap<Vec<u64>, SumMemo>,
}

impl IndexSum {
    fn new(slot: String, e: &Expr, names: Vec<String>, lits: Vec<(i64, i64)>) -> Self {
        let Expr::Operator(n) = e else {
            unreachable!("an index sum is a faq node")
        };
        let bound: HashSet<&String> = names.iter().collect();
        let mut reads = HashSet::new();
        if let Some(b) = n.expr.as_deref() {
            all_names(b, &mut reads);
        }
        if let Some(f) = n.filter.as_deref() {
            all_names(f, &mut reads);
        }
        let mut keys: Vec<String> = reads.into_iter().filter(|r| !bound.contains(r)).collect();
        keys.sort();
        let cs = n.filter.as_deref().map(conjuncts).unwrap_or_default();
        let mut bucket = None;
        'find: for (k, cj) in cs.iter().enumerate() {
            let Expr::Operator(q) = cj else { continue };
            if q.op != "==" || q.args.len() != 2 {
                continue;
            }
            for (a, lhs) in [(&q.args[1], &q.args[0]), (&q.args[0], &q.args[1])] {
                let Expr::Variable(c) = a else { continue };
                if bound.contains(c) {
                    continue;
                }
                let mut others = HashSet::new();
                if let Some(b) = n.expr.as_deref() {
                    all_names(b, &mut others);
                }
                all_names(lhs, &mut others);
                for (j, x) in cs.iter().enumerate() {
                    if j != k {
                        all_names(x, &mut others);
                    }
                }
                if others.contains(c) {
                    continue;
                }
                let rest = conj_list(
                    cs.iter()
                        .enumerate()
                        .filter(|(j, _)| *j != k)
                        .map(|(_, x)| x.clone())
                        .collect(),
                );
                bucket = Some((c.clone(), lhs.clone(), rest));
                break 'find;
            }
        }
        if let Some((c, _, _)) = &bucket {
            keys.retain(|n| n != c);
        }
        IndexSum {
            slot,
            node: e.clone(),
            names,
            lits,
            keys,
            bucket,
            memo: HashMap::new(),
        }
    }

    fn value(&mut self, bind: &HashMap<String, f64>) -> R<f64> {
        if let Some((c, _, _)) = &self.bucket {
            if !bind.contains_key(c) {
                return eval_num(&self.node, bind);
            }
        }
        let key: Vec<u64> = self
            .keys
            .iter()
            .map(|n| fkey(bind.get(n).copied().unwrap_or(f64::NAN)))
            .collect();
        if !self.memo.contains_key(&key) {
            let m = self.enumerate(bind)?;
            self.memo.insert(key.clone(), m);
        }
        Ok(match (&self.memo[&key], &self.bucket) {
            (SumMemo::Total(t), _) => *t,
            (SumMemo::Buckets(tab), Some((c, _, _))) => {
                tab.get(&fkey(bind[c])).copied().unwrap_or(0.0)
            }
            (SumMemo::Buckets(_), None) => unreachable!("buckets without a bucket conjunct"),
        })
    }

    fn enumerate(&self, bind: &HashMap<String, f64>) -> R<SumMemo> {
        let Expr::Operator(n) = &self.node else {
            unreachable!("an index sum is a faq node")
        };
        let body = n.expr.as_deref();
        let f = match &self.bucket {
            None => n.filter.as_deref(),
            Some((_, _, rest)) => rest.as_ref(),
        };
        let mut b2 = bind.clone();
        let mut total = 0.0;
        let mut buckets: HashMap<u64, f64> = HashMap::new();
        for tup in product_first_fastest(&self.lits) {
            for (k, v) in self.names.iter().zip(&tup) {
                b2.insert(k.clone(), *v as f64);
            }
            if let Some(f) = f {
                if !eval_guard(f, &b2)? {
                    continue;
                }
            }
            match &self.bucket {
                None => total += index_sum_body(body, &b2)?,
                Some((_, lhs, _)) => {
                    // `lhs == c` holds exactly where `c` is `lhs`'s value
                    let v = eval_num(lhs, &b2)?;
                    if v.is_nan() {
                        continue;
                    }
                    *buckets.entry(fkey(v)).or_insert(0.0) += index_sum_body(body, &b2)?;
                }
            }
        }
        Ok(match self.bucket {
            None => SumMemo::Total(total),
            Some(_) => SumMemo::Buckets(buckets),
        })
    }
}

/// A band guard prepared for a point walk (assemble.jl `_guard_plan`): each
/// index sum replaced by a fresh slot name, bound at each point to the sum's
/// memoized value.
struct GuardPlan {
    guard: Expr,
    sums: Vec<IndexSum>,
}

impl GuardPlan {
    fn new(b: &Band, g: &Expr) -> Self {
        let mut taken: HashSet<String> = b
            .ridx
            .iter()
            .filter_map(|r| match r {
                RIdx::Name(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        taken.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
        all_names(g, &mut taken);
        let mut sums = Vec::new();
        let guard = Self::rewrite(g, &mut taken, &mut sums);
        GuardPlan { guard, sums }
    }

    fn rewrite(e: &Expr, taken: &mut HashSet<String>, sums: &mut Vec<IndexSum>) -> Expr {
        let Expr::Operator(n) = e else {
            return e.clone();
        };
        if let Some((names, lits)) = index_sum_ranges(n) {
            let slot = fresh(taken, &format!("_sum{}", sums.len() + 1), "_");
            sums.push(IndexSum::new(slot.clone(), e, names, lits));
            return Expr::Variable(slot);
        }
        // an index sum inside another faq reads that faq's indices: left to
        // `fold_index_sums`, as the faq around it is
        if n.op == "faq" {
            return e.clone();
        }
        map_expr_children(e, &mut |x| Self::rewrite(x, taken, sums))
    }

    fn holds(&mut self, bind: &HashMap<String, f64>) -> R<bool> {
        if self.sums.is_empty() {
            return eval_guard(&self.guard, bind);
        }
        let mut b2 = bind.clone();
        for s in &mut self.sums {
            let v = s.value(bind)?;
            b2.insert(s.slot.clone(), v);
        }
        eval_guard(&self.guard, &b2)
    }
}

pub fn product_first_fastest(ranges: &[(i64, i64)]) -> Vec<Vec<i64>> {
    let mut out = Vec::new();
    let mut cell: Vec<i64> = ranges.iter().map(|(lo, _)| *lo).collect();
    if ranges.is_empty() {
        return vec![vec![]];
    }
    loop {
        out.push(cell.clone());
        let mut k = 0;
        loop {
            if k == cell.len() {
                return out;
            }
            cell[k] += 1;
            if cell[k] <= ranges[k].1 {
                break;
            }
            cell[k] = ranges[k].0;
            k += 1;
        }
    }
}

/// Every point of one band (a point its `where` guard excludes is none):
/// `f(row cell, contracted cell, index binding,
/// column cell)` per (row cell, contracted cell), first index fastest, with
/// the column index evaluated there (ghost reads included). The one point
/// walk shared by the pattern and the scatter plans.
pub fn foreach_point(b: &Band, f: &mut PointFn<'_>) -> R<()> {
    all_points(b, &mut |cell, cc, ibind, cidx| {
        f(cell, cc, ibind, cidx).map(|()| true)
    })?;
    Ok(())
}

/// As [`foreach_point`], stopping at the first point where `f` returns
/// false; whether it never did.
pub fn all_points(b: &Band, f: &mut PointWhileFn<'_>) -> R<bool> {
    let cranges: Vec<(i64, i64)> = b.contracted.iter().map(|(_, lo, hi)| (*lo, *hi)).collect();
    let mut plan = b.guard.as_ref().map(|g| GuardPlan::new(b, g));
    for cell in product_first_fastest(&b.rows) {
        for cc in product_first_fastest(&cranges) {
            let mut ibind: HashMap<String, i64> = HashMap::new();
            for (k, r) in b.ridx.iter().enumerate() {
                if let RIdx::Name(nm) = r {
                    ibind.insert(nm.clone(), cell[k]);
                }
            }
            for (k, (nm, _, _)) in b.contracted.iter().enumerate() {
                ibind.insert(nm.clone(), cc[k]);
            }
            let fbind: HashMap<String, f64> =
                ibind.iter().map(|(k, v)| (k.clone(), *v as f64)).collect();
            if let Some(p) = &mut plan {
                if !p.holds(&fbind)? {
                    continue; // a point the `where` guard excludes
                }
            }
            let cidx: Vec<i64> = b
                .cidx
                .iter()
                .map(|c| eval_cidx(c, &fbind))
                .collect::<Result<_, _>>()?;
            if !f(&cell, &cc, &ibind, &cidx)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// A state column whose variable the layout does not hold at all resolves
/// nowhere — an observed the band calculus took for a state, say — and is
/// refused (assemble.jl `_colslot`); a cell past a state's extent is still a
/// ghost read.
pub fn check_state_column(states: &HashSet<String>, v: &str, u: &str) -> R<()> {
    if states.contains(v) {
        return Ok(());
    }
    Err(BandError(format!(
        "column `{v}` (row `{u}`) names no state of the layout; a band column must \
         resolve to a state slot or read past a state's extent"
    )))
}

/// Whether a column cell lies outside its variable's declared extent.
pub fn outside(shape: Option<&Vec<i64>>, cidx: &[i64]) -> bool {
    shape.is_some_and(|sh| cidx.iter().zip(sh).any(|(c, s)| *c < 1 || c > s))
}

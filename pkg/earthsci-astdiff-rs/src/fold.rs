//! Contracted indices the column does not read, summed into the coefficient
//! (spec §4, `contracted`; the reference's fold.jl). A composite through a
//! recurrence's transfer or through a named step keeps every contracted
//! index of its pieces, including those its `col_idx` never reads (a
//! transfer's `κ`, a spectral g-point, a flattened layer index): its band
//! field then holds one value per such index, although every one of them
//! lands on the same column. Each such index is summed out instead: the
//! coefficient becomes the `reduce: "+"` faq node over those indices, its
//! `filter` the `where` conjuncts that read them, and those conjuncts leave
//! `where` for one conjunct that holds where some folded index tuple meets
//! them (their count over the folded indices is at least 1), so the entry's
//! points are exactly the unfolded entry's. The band keeps only the
//! contracted indices its column reads. A band field is then sized by its
//! rows and the column cells it reaches. Operator references stay as they
//! are: the sum is written around the coefficient, never through it.

use std::collections::{HashMap, HashSet};

use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::{Expr, ExpressionNode};

use crate::bands::{normalize_band, Band};
use crate::branches::simp;
use crate::clip::RIdx;
use crate::emit::serialize_band;
use crate::helpers::{free_vars, mul, op, stable_json};
use crate::inline::all_names;
use crate::jacobian::JacEntry;
use crate::reductions::fresh;
use crate::reductions::{conj_list, conjuncts};

/// Band `b` with the contracted indices its column does not read summed
/// into its coefficient (`co`; structure-only, spec §2.1, drops them
/// alike), and, where a column dimension reads contracted indices no other
/// dimension reads with more index tuples than that dimension of the
/// column variable has cells (`shape_v`; a level found from a flattened
/// layer × g-point index), those indices summed too, under the filter that
/// they land on the column cell named by a fresh contracted index over the
/// column's extent. `None` when there is nothing to fold.
fn fold_band(b: &Band, co: bool, shape_v: &[i64]) -> Option<Band> {
    if b.contracted.is_empty() || b.join.is_some() {
        return None;
    }
    let cn: HashSet<String> = b.contracted.iter().map(|(n, _, _)| n.clone()).collect();
    let reads: Vec<HashSet<String>> = b
        .cidx
        .iter()
        .map(|c| {
            free_vars(c)
                .into_iter()
                .filter(|n| cn.contains(n))
                .collect()
        })
        .collect();
    let read: HashSet<&String> = reads.iter().flatten().collect();
    let unread: HashSet<String> = cn.iter().filter(|n| !read.contains(n)).cloned().collect();
    // column dimensions whose contracted indices map many tuples to a cell
    let mut remap: Vec<usize> = Vec::new();
    for (d, rd) in reads.iter().enumerate() {
        if rd.is_empty() || d >= shape_v.len() {
            continue;
        }
        if reads
            .iter()
            .enumerate()
            .any(|(e, re)| e != d && !re.is_disjoint(rd))
        {
            continue;
        }
        let tuples: i64 = b
            .contracted
            .iter()
            .filter(|(n, _, _)| rd.contains(n))
            .map(|(_, lo, hi)| hi - lo + 1)
            .product();
        if tuples > shape_v[d] {
            remap.push(d);
        }
    }
    if unread.is_empty() && remap.is_empty() {
        return None;
    }
    let mut fn_: HashSet<String> = unread;
    for d in &remap {
        fn_.extend(reads[*d].iter().cloned());
    }
    let folded: Vec<&(String, i64, i64)> = b
        .contracted
        .iter()
        .filter(|(n, _, _)| fn_.contains(n))
        .collect();
    let mut taken: HashSet<String> = b
        .ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(n) => Some(n.clone()),
            RIdx::Fixed(_) => None,
        })
        .collect();
    taken.extend(cn.iter().cloned());
    for c in &b.cidx {
        all_names(c, &mut taken);
    }
    all_names(&b.coef, &mut taken);
    if let Some(g) = &b.guard {
        all_names(g, &mut taken);
    }
    let mut cidx = b.cidx.clone();
    let mut added: Vec<(String, i64, i64)> = Vec::new();
    let mut gc: Vec<Expr> = Vec::new();
    for &d in &remap {
        let c = fresh(&mut taken, &format!("_c{}", d + 1), "_j");
        gc.push(op("==", vec![b.cidx[d].clone(), Expr::Variable(c.clone())]));
        cidx[d] = Expr::Variable(c.clone());
        added.push((c, 1, shape_v[d]));
    }
    let mut gr = Vec::new();
    if let Some(g) = &b.guard {
        for c in conjuncts(g) {
            if free_vars(&c).iter().any(|n| fn_.contains(n)) {
                gc.push(c);
            } else {
                gr.push(c);
            }
        }
    }
    let ranges: HashMap<String, RangeSpec> = folded
        .iter()
        .map(|(n, lo, hi)| (n.clone(), RangeSpec::Interval([*lo, *hi])))
        .collect();
    // the point holds where some folded index tuple meets those conjuncts:
    // their count over the folded indices, kept in `where`, so the entry's
    // points are exactly those of the unfolded entry
    if !gc.is_empty() {
        let count = Expr::operator(ExpressionNode {
            op: "faq".into(),
            output_idx: Some(vec![]),
            reduce: Some("+".into()),
            expr: Some(Box::new(Expr::Integer(1))),
            ranges: Some(ranges.clone()),
            filter: conj_list(gc.clone()).map(Box::new),
            ..Default::default()
        });
        gr.push(op(">=", vec![count, Expr::Integer(1)]));
    }
    let coef = if co {
        let reads_f = free_vars(&b.coef).iter().any(|n| fn_.contains(n));
        if gc.is_empty() && !reads_f {
            let count: i64 = folded.iter().map(|(_, lo, hi)| hi - lo + 1).product();
            simp(&mul(vec![Expr::Integer(count), b.coef.clone()]))
        } else {
            Expr::operator(ExpressionNode {
                op: "faq".into(),
                output_idx: Some(vec![]),
                reduce: Some("+".into()),
                expr: Some(Box::new(b.coef.clone())),
                ranges: Some(ranges),
                filter: conj_list(gc).map(Box::new),
                ..Default::default()
            })
        }
    } else {
        b.coef.clone()
    };
    let mut contracted: Vec<(String, i64, i64)> = b
        .contracted
        .iter()
        .filter(|(n, _, _)| !fn_.contains(n))
        .cloned()
        .collect();
    contracted.extend(added);
    let out = Band {
        rows: b.rows.clone(),
        ridx: b.ridx.clone(),
        cidx,
        coef,
        contracted,
        guard: conj_list(gr),
        join: None,
    };
    Some(normalize_band(&out))
}

/// The entries with each band's unread contracted indices summed into its
/// coefficient ([`fold_band`]); the list as it was when no band has one.
/// Structure-only (`co` false), a band that folding made equal to an
/// earlier one of the same run of row and column is dropped: it has no
/// point of its own. Each band is folded once, and a folded list is
/// interned again (`intern_entries`), since folding builds its faq nodes
/// afresh.
pub(crate) fn fold_entries(
    es: Vec<JacEntry>,
    co: bool,
    shapes: &HashMap<String, Vec<i64>>,
) -> Vec<JacEntry> {
    let sh = |v: &str| shapes.get(v).cloned().unwrap_or_default();
    let fs: Vec<Option<Band>> = es
        .iter()
        .map(|en| fold_band(&en.band, co, &sh(&en.v)))
        .collect();
    if fs.iter().all(Option::is_none) {
        return es;
    }
    let mut out: Vec<JacEntry> = Vec::with_capacity(es.len());
    let mut seen: HashSet<String> = HashSet::new();
    let mut run: Option<(String, String)> = None;
    for (en, f) in es.into_iter().zip(fs) {
        let band = f.unwrap_or(en.band);
        let en = JacEntry {
            u: en.u,
            v: en.v,
            band,
        };
        if !co {
            let key = (en.u.clone(), en.v.clone());
            if run.as_ref() != Some(&key) {
                run = Some(key);
                seen.clear();
            }
            if !seen.insert(stable_json(&serialize_band(&en))) {
                continue;
            }
        }
        out.push(en);
    }
    crate::jacobian::intern_entries(out.iter_mut().map(|en| &mut en.band));
    out
}

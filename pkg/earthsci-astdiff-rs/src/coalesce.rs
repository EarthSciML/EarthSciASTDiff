//! Structure-only entries through a recurrence (spec §2.1): coalescing the
//! pieces a composition left apart (the reference's coalesce.jl). Composed
//! through a transfer (§4.5), one band of an inner definition split at its
//! breakpoints (a spectral interval, a layer range) gives one composite per
//! piece; where the composites read the same column cells, the pieces differ
//! only in their `where` guards. Their points are the union of the guards'
//! points, which is again a box when the pieces tile an interval: the bands
//! are merged into it, exactly, never padded. Only interval conjuncts of
//! integer-valued index expressions merge (adjacent integer intervals have
//! no gap); conjuncts that hold everywhere (a clamp's own bounds) are
//! dropped from a merged guard.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use earthsci_ast::Expr;
use indexmap::IndexMap;

use crate::bands::{Band, BandError};
use crate::clip::RIdx;
use crate::helpers::{op, skey};
use crate::operator_refs::{RefLayer, REF_OPS};
use crate::reductions::{conj_list, conjuncts};

const INF_LO: i64 = i64::MIN / 4;
const INF_HI: i64 = i64::MAX / 4;

type R<T> = Result<T, BandError>;

/// The static range of an index expression: literals, and `min` / `max` of
/// operands with known bounds; `(-∞, ∞)` for anything else.
fn static_range(e: &Expr) -> (i64, i64) {
    match e {
        Expr::Integer(i) => (*i, *i),
        Expr::Operator(n) if (n.op == "min" || n.op == "max") && !n.args.is_empty() => {
            let rs: Vec<(i64, i64)> = n.args.iter().map(static_range).collect();
            let lo = rs.iter().map(|r| r.0);
            let hi = rs.iter().map(|r| r.1);
            if n.op == "min" {
                (lo.min().unwrap(), hi.min().unwrap())
            } else {
                (lo.max().unwrap(), hi.max().unwrap())
            }
        }
        _ => (INF_LO, INF_HI),
    }
}

/// Whether conjunct `c` holds everywhere by the static range of its sides.
fn tautology(c: &Expr) -> bool {
    let Expr::Operator(n) = c else { return false };
    if n.args.len() != 2 || !matches!(n.op.as_str(), "<=" | ">=" | "<" | ">") {
        return false;
    }
    let (a, b) = if n.op == "<=" || n.op == "<" {
        (&n.args[0], &n.args[1])
    } else {
        (&n.args[1], &n.args[0])
    };
    let ((_, ha), (lb, _)) = (static_range(a), static_range(b));
    if ha >= INF_HI || lb <= INF_LO {
        return false;
    }
    if n.op == "<=" || n.op == ">=" {
        ha <= lb
    } else {
        ha < lb
    }
}

/// Whether index expression `e` takes only integer values: integer
/// literals, the band's index names, `+ - *`, `min`, `max`, `abs`, `floor`,
/// `ceil`, and operator references whose bodies are (their parameters bound
/// to such).
fn int_valued(e: &Expr, ints: &HashSet<String>, l: Option<&RefLayer>, seen: &[String]) -> R<bool> {
    let n = match e {
        Expr::Integer(_) => return Ok(true),
        Expr::Variable(v) => return Ok(ints.contains(v)),
        Expr::Operator(n) => n,
        _ => return Ok(false),
    };
    if n.op == "floor" || n.op == "ceil" {
        return Ok(true);
    }
    if matches!(
        n.op.as_str(),
        "+" | "-" | "*" | "neg" | "min" | "max" | "abs"
    ) {
        for a in &n.args {
            if !int_valued(a, ints, l, seen)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if REF_OPS.contains(&n.op.as_str()) {
        let Some(l) = l else { return Ok(false) };
        let name = n.name.clone().unwrap_or_default();
        if seen.contains(&name) {
            return Ok(false);
        }
        let d = l.def(&name)?;
        if d.rank != 0 {
            return Ok(false);
        }
        let empty = HashMap::new();
        let b = n.bindings.as_ref().unwrap_or(&empty);
        let mut ps = HashSet::new();
        for p in &d.params {
            if let Some(x) = b.get(p) {
                if int_valued(x, ints, Some(l), seen)? {
                    ps.insert(p.clone());
                }
            }
        }
        let mut seen2 = seen.to_vec();
        seen2.push(name);
        return int_valued(&d.body, &ps, Some(l), &seen2);
    }
    Ok(false)
}

/// A guard conjunct `e ⋈ c` with `c` an integer literal and `e` an
/// integer-valued index expression, as `(e, lo, hi)`.
fn interval(c: &Expr, ints: &HashSet<String>, l: Option<&RefLayer>) -> R<Option<(Expr, i64, i64)>> {
    let Expr::Operator(n) = c else {
        return Ok(None);
    };
    if n.args.len() != 2 || !matches!(n.op.as_str(), "<=" | ">=" | "<" | ">" | "==") {
        return Ok(None);
    }
    let (e, v, o) = match (&n.args[0], &n.args[1]) {
        (Expr::Integer(_), Expr::Integer(_)) => return Ok(None),
        (a, Expr::Integer(v)) => (a, *v, n.op.as_str()),
        // `v ⋈ e` read as `e ⋈' v`
        (Expr::Integer(v), b) => (
            b,
            *v,
            match n.op.as_str() {
                "<=" => ">=",
                ">=" => "<=",
                "<" => ">",
                ">" => "<",
                _ => "==",
            },
        ),
        _ => return Ok(None),
    };
    if !int_valued(e, ints, l, &[])? {
        return Ok(None);
    }
    Ok(Some(match o {
        ">=" => (e.clone(), v, INF_HI),
        ">" => (e.clone(), v + 1, INF_HI),
        "<=" => (e.clone(), INF_LO, v),
        "<" => (e.clone(), INF_LO, v - 1),
        _ => (e.clone(), v, v),
    }))
}

struct GBox {
    iv: HashMap<String, (i64, i64)>,
    members: Vec<usize>,
}

fn fkey(b: &Band) -> String {
    let cidx: Vec<String> = b.cidx.iter().map(skey).collect();
    format!(
        "{:?}\u{0}{:?}\u{0}{:?}\u{0}{:?}\u{0}{:?}",
        b.rows, b.ridx, cidx, b.contracted, b.join
    )
}

/// The bands of one merge group (one row equation, one column), with the
/// pieces that differ only in their `where` coalesced (above); `None` when
/// nothing merges. Each merged box takes the place of its first piece.
pub(crate) fn coalesce_guards(bs: &[Band], l: Option<Rc<RefLayer>>) -> R<Option<Vec<Band>>> {
    Ok(coalesce_indexed(bs, l.as_deref())?.map(|v| v.into_iter().map(|(_, b)| b).collect()))
}

/// [`coalesce_guards`] for an entry list (a recurrence's rows, or the
/// bands of `dV/dx`), each row and column a group of its own: the list as
/// it was when nothing merges, else each merged box in the place of its
/// first piece.
pub(crate) fn coalesce_entries(
    es: Vec<crate::jacobian::JacEntry>,
    l: Option<&RefLayer>,
) -> R<Vec<crate::jacobian::JacEntry>> {
    let mut groups: IndexMap<(String, String), Vec<usize>> = IndexMap::new();
    for (k, en) in es.iter().enumerate() {
        groups
            .entry((en.u.clone(), en.v.clone()))
            .or_default()
            .push(k);
    }
    let mut keep: HashMap<usize, Band> = HashMap::new();
    let mut touched = false;
    let mut dropped: HashSet<usize> = HashSet::new();
    for ks in groups.values() {
        let bs: Vec<Band> = ks.iter().map(|k| es[*k].band.clone()).collect();
        if let Some(got) = coalesce_indexed(&bs, l)? {
            touched = true;
            let alive: HashSet<usize> = got.iter().map(|(j, _)| ks[*j]).collect();
            dropped.extend(ks.iter().copied().filter(|k| !alive.contains(k)));
            for (j, b) in got {
                keep.insert(ks[j], b);
            }
        }
    }
    if !touched {
        return Ok(es);
    }
    Ok(es
        .into_iter()
        .enumerate()
        .filter(|(k, _)| !dropped.contains(k))
        .map(|(k, mut en)| {
            if let Some(b) = keep.remove(&k) {
                en.band = b;
            }
            en
        })
        .collect())
}

/// [`coalesce_guards`] with each surviving band's position in `bs`.
fn coalesce_indexed(bs: &[Band], l: Option<&RefLayer>) -> R<Option<Vec<(usize, Band)>>> {
    if bs.len() < 2 {
        return Ok(None);
    }
    let mut groups: IndexMap<String, Vec<usize>> = IndexMap::new();
    for (k, b) in bs.iter().enumerate() {
        if b.guard.is_some() {
            groups.entry(fkey(b)).or_default().push(k);
        }
    }
    let mut replace: HashMap<usize, Band> = HashMap::new();
    let mut drop: HashSet<usize> = HashSet::new();
    for ks in groups.values() {
        if ks.len() < 2 {
            continue;
        }
        let mut exprs: HashMap<String, Expr> = HashMap::new();
        let mut order: HashMap<usize, Vec<String>> = HashMap::new();
        let mut rest: HashMap<usize, Vec<Expr>> = HashMap::new();
        let mut classes: IndexMap<(Vec<String>, Vec<String>), Vec<GBox>> = IndexMap::new();
        for &k in ks {
            let b = &bs[k];
            let mut ints: HashSet<String> = b
                .ridx
                .iter()
                .filter_map(|r| match r {
                    RIdx::Name(n) => Some(n.clone()),
                    RIdx::Fixed(_) => None,
                })
                .collect();
            ints.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
            let mut iv: HashMap<String, (i64, i64)> = HashMap::new();
            let mut ord: Vec<String> = Vec::new();
            let mut rs: Vec<Expr> = Vec::new();
            for c in conjuncts(b.guard.as_ref().unwrap()) {
                if tautology(&c) {
                    continue;
                }
                match interval(&c, &ints, l)? {
                    None => rs.push(c),
                    Some((e, lo, hi)) => {
                        let ke = skey(&e);
                        exprs.insert(ke.clone(), e);
                        if !iv.contains_key(&ke) {
                            ord.push(ke.clone());
                        }
                        let (l0, h0) = iv.get(&ke).copied().unwrap_or((INF_LO, INF_HI));
                        iv.insert(ke, (l0.max(lo), h0.min(hi)));
                    }
                }
            }
            let mut rk: Vec<String> = rs.iter().map(skey).collect();
            rk.sort();
            let mut dk: Vec<String> = iv.keys().cloned().collect();
            dk.sort();
            order.insert(k, ord);
            rest.insert(k, rs);
            classes.entry((rk, dk)).or_default().push(GBox {
                iv,
                members: vec![k],
            });
        }
        for ((_, dims), boxes) in classes.iter_mut() {
            let mut boxes: Vec<GBox> = std::mem::take(boxes);
            let mut changed = true;
            while changed && boxes.len() > 1 {
                changed = false;
                for d in dims.iter() {
                    // boxes equal on every other dimension, swept along `d`
                    let mut lines: IndexMap<Vec<(i64, i64)>, Vec<GBox>> = IndexMap::new();
                    for bx in boxes.drain(..) {
                        let key: Vec<(i64, i64)> =
                            dims.iter().filter(|x| *x != d).map(|x| bx.iv[x]).collect();
                        lines.entry(key).or_default().push(bx);
                    }
                    let mut out: Vec<GBox> = Vec::new();
                    for (_, mut line) in lines {
                        line.sort_by_key(|bx| {
                            let (lo, hi) = bx.iv[d];
                            (lo, hi, *bx.members.iter().min().unwrap())
                        });
                        let mut it = line.into_iter();
                        let mut cur = it.next().unwrap();
                        for bx in it {
                            let (lo, hi) = bx.iv[d];
                            let (clo, chi) = cur.iv[d];
                            if lo <= chi + 1 {
                                cur.iv.insert(d.clone(), (clo, chi.max(hi)));
                                cur.members.extend(bx.members);
                                changed = true;
                            } else {
                                out.push(cur);
                                cur = bx;
                            }
                        }
                        out.push(cur);
                    }
                    boxes = out;
                }
            }
            for bx in &boxes {
                if bx.members.len() < 2 {
                    continue;
                }
                let k0 = *bx.members.iter().min().unwrap();
                let mut cs = rest[&k0].clone();
                for ke in &order[&k0] {
                    let (lo, hi) = bx.iv[ke];
                    let e = exprs[ke].clone();
                    if lo == hi {
                        cs.push(op("==", vec![e, Expr::Integer(lo)]));
                    } else {
                        if lo > INF_LO {
                            cs.push(op(">=", vec![e.clone(), Expr::Integer(lo)]));
                        }
                        if hi < INF_HI {
                            cs.push(op("<=", vec![e, Expr::Integer(hi)]));
                        }
                    }
                }
                let mut b0 = bs[k0].clone();
                b0.guard = conj_list(cs);
                replace.insert(k0, b0);
                drop.extend(bx.members.iter().copied().filter(|m| *m != k0));
            }
        }
    }
    if replace.is_empty() {
        return Ok(None);
    }
    Ok(Some(
        bs.iter()
            .enumerate()
            .filter(|(k, _)| !drop.contains(k))
            .map(|(k, b)| (k, replace.remove(&k).unwrap_or_else(|| b.clone())))
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn v(n: &str) -> Expr {
        Expr::Variable(n.into())
    }
    fn i(x: i64) -> Expr {
        Expr::Integer(x)
    }
    fn o(name: &str, a: Vec<Expr>) -> Expr {
        op(name, a)
    }

    /// The pieces a composition through a recurrence leaves apart, differing
    /// only in their `where`, coalesce into the boxes they tile, exactly
    /// (structure_only_test.jl "structure-only pieces coalesce into the boxes
    /// they tile").
    #[test]
    fn pieces_coalesce_into_the_boxes_they_tile() {
        let e = o(
            "+",
            vec![o("*", vec![o("-", vec![v("m"), i(1)]), i(4)]), v("g")],
        );
        let clamp = |off: i64| {
            o(
                "min",
                vec![o("max", vec![o("-", vec![e.clone(), i(off)]), i(1)]), i(4)],
            )
        };
        let piece = |lo: i64, hi: i64, off: i64, col: i64| Band {
            rows: vec![(1, 3)],
            ridx: vec![RIdx::Name("i".into())],
            cidx: vec![i(col)],
            coef: i(1),
            contracted: vec![("m".into(), 1, 3), ("g".into(), 1, 4)],
            guard: Some(o(
                "and",
                vec![
                    o("<=", vec![v("m"), v("i")]),
                    o("<=", vec![i(lo), e.clone()]),
                    o("<=", vec![e.clone(), i(hi)]),
                    o(">=", vec![clamp(off), i(1)]),
                    o("<=", vec![clamp(off), i(4)]),
                ],
            )),
            join: None,
        };
        let pts = |bs: &[Band]| {
            let mut s = BTreeSet::new();
            for b in bs {
                crate::points::foreach_point(b, &mut |cell, _, _, cidx| {
                    s.insert((cell.to_vec(), cidx.to_vec()));
                    Ok(())
                })
                .unwrap();
            }
            s
        };
        let bs = vec![piece(1, 4, 0, 2), piece(5, 8, 4, 2), piece(9, 12, 8, 2)];
        let got = coalesce_guards(&bs, None).unwrap().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(pts(&got), pts(&bs));
        assert!(!skey(got[0].guard.as_ref().unwrap()).contains("min"));
        // a gap: no merge across it
        let gap = vec![piece(1, 4, 0, 2), piece(9, 12, 8, 2)];
        assert!(coalesce_guards(&gap, None).unwrap().is_none());
        // different column indices never merge
        let mixed = vec![piece(1, 4, 0, 2), piece(5, 8, 4, 3), piece(9, 12, 8, 2)];
        assert!(coalesce_guards(&mixed, None).unwrap().is_none());
        // an expression that is not an integer-valued index expression
        let real = |lo: i64, hi: i64| Band {
            rows: vec![(1, 3)],
            ridx: vec![RIdx::Name("i".into())],
            cidx: vec![i(2)],
            coef: i(1),
            contracted: vec![("m".into(), 1, 3)],
            guard: Some(o(
                "and",
                vec![
                    o("<=", vec![i(lo), o("/", vec![v("m"), i(2)])]),
                    o("<=", vec![o("/", vec![v("m"), i(2)]), i(hi)]),
                ],
            )),
            join: None,
        };
        assert!(coalesce_guards(&[real(0, 0), real(1, 1)], None)
            .unwrap()
            .is_none());
    }
}

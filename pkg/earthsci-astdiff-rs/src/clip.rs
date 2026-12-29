//! Static region clipping (the reference's clip.jl): decidable membership
//! guards decided exactly by splitting band row ranges at their affine
//! breakpoints; conservative everywhere else.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use earthsci_ast::Expr;

use crate::bands::Band;
use crate::hashcons::map_children_shared;
use crate::helpers::op;

const CMP_OPS: &[&str] = &["<", "<=", ">", ">="];

type RowBox = Vec<(i64, i64)>;

/// The intersection of two inclusive row boxes.
pub(crate) fn box_intersection(a: &[(i64, i64)], b: &[(i64, i64)]) -> Option<RowBox> {
    let mut box_ = Vec::with_capacity(a.len());
    for (&(lo, hi), &(low, high)) in a.iter().zip(b) {
        let (lo, hi) = (lo.max(low), hi.min(high));
        if lo > hi {
            return None;
        }
        box_.push((lo, hi));
    }
    Some(box_)
}

fn subtract_box(out: &mut Vec<RowBox>, box_: RowBox, cut: &[(i64, i64)]) {
    let Some(overlap) = box_intersection(&box_, cut) else {
        out.push(box_);
        return;
    };
    let mut rest = box_;
    for (k, (lo, hi)) in overlap.into_iter().enumerate() {
        let (a, b) = rest[k];
        if a < lo {
            rest[k] = (a, lo - 1);
            out.push(rest.clone());
        }
        if hi < b {
            rest[k] = (hi + 1, b);
            out.push(rest.clone());
        }
        rest[k] = (lo, hi);
    }
}

/// The portions of each makearray region that survive later assignments.
pub(crate) fn visible_regions(boxes: &[RowBox]) -> Vec<Vec<RowBox>> {
    let mut live: Vec<usize> = (0..boxes.len())
        .filter(|&k| boxes[k].iter().all(|(lo, hi)| lo <= hi))
        .collect();
    let mut visible = vec![Vec::new(); boxes.len()];
    let Some(&first) = live.first() else {
        return visible;
    };
    // Bound the candidates by the projected starts and prefix maxima of the ends.
    let axis = (0..boxes[first].len()).max_by_key(|&d| {
        let starts: HashSet<_> = live.iter().map(|&k| boxes[k][d].0).collect();
        (starts.len(), std::cmp::Reverse(d))
    });
    let interval = |k: usize| axis.map_or((1, 1), |d| boxes[k][d]);
    live.sort_unstable_by_key(|&k| (interval(k).0, k));
    let starts: Vec<_> = live.iter().map(|&k| interval(k).0).collect();
    let ends: Vec<_> = live
        .iter()
        .scan(i64::MIN, |hi, &k| {
            *hi = (*hi).max(interval(k).1);
            Some(*hi)
        })
        .collect();
    for &k in &live {
        let (lo, hi) = interval(k);
        let first_hit = ends.partition_point(|&end| end < lo);
        let last_hit = starts.partition_point(|&start| start <= hi);
        let mut pieces = vec![boxes[k].clone()];
        for &j in live[first_hit..last_hit].iter().rev() {
            if j <= k {
                continue;
            }
            let mut remainder = Vec::new();
            for box_ in pieces {
                subtract_box(&mut remainder, box_, &boxes[j]);
            }
            pieces = remainder;
            if pieces.is_empty() {
                break;
            }
        }
        visible[k] = pieces;
    }
    visible
}

/// `e` as (α, β) over α·name + β, integer arithmetic only.
fn affine(e: &Expr, name: &str) -> Option<(i64, i64)> {
    match e {
        Expr::Variable(v) => {
            if v == name {
                Some((1, 0))
            } else {
                None
            }
        }
        Expr::Integer(i) => Some((0, *i)),
        Expr::Number(x) => {
            if x.fract() == 0.0 {
                Some((0, *x as i64))
            } else {
                None
            }
        }
        Expr::Operator(n) => {
            let a = &n.args;
            match n.op.as_str() {
                "+" => {
                    let (mut al, mut be) = (0i64, 0i64);
                    for x in a {
                        let (ta, tb) = affine(x, name)?;
                        al += ta;
                        be += tb;
                    }
                    Some((al, be))
                }
                "-" if a.len() == 1 => {
                    let (ta, tb) = affine(&a[0], name)?;
                    Some((-ta, -tb))
                }
                "-" if a.len() == 2 => {
                    let (t1a, t1b) = affine(&a[0], name)?;
                    let (t2a, t2b) = affine(&a[1], name)?;
                    Some((t1a - t2a, t1b - t2b))
                }
                "*" => {
                    let (mut al, mut be) = (0i64, 1i64);
                    for x in a {
                        let (ta, tb) = affine(x, name)?;
                        if ta == 0 {
                            al *= tb;
                            be *= tb;
                        } else if al == 0 && be != 0 {
                            al = be * ta;
                            be *= tb;
                        } else {
                            return None;
                        }
                    }
                    Some((al, be))
                }
                _ => None,
            }
        }
    }
}

fn sole_name<'a>(e: &Expr, names: &'a [String]) -> Option<&'a str> {
    fn walk<'a>(x: &Expr, names: &'a [String], found: &mut Option<&'a str>, ok: &mut bool) {
        if let Expr::Variable(v) = x {
            if let Some(nm) = names.iter().find(|n| *n == v) {
                match found {
                    None => *found = Some(nm.as_str()),
                    Some(f) => {
                        if *f != v {
                            *ok = false;
                        }
                    }
                }
            }
        }
        if let Expr::Operator(n) = x {
            n.for_each_child(&mut |c: &Expr| walk(c, names, found, ok));
        }
    }
    let mut found = None;
    let mut ok = true;
    walk(e, names, &mut found, &mut ok);
    if ok {
        found
    } else {
        None
    }
}

/// [`sole_name`] over the names of `env`, with the name's range: the one
/// name of `env` that `e` reads, or `None` when it reads none or several.
/// It borrows `env`'s keys, where [`sole_name`] would need them copied into
/// a slice once per comparison decided.
fn sole_env_name<'a>(
    e: &Expr,
    env: &'a BTreeMap<String, (i64, i64)>,
) -> Option<(&'a str, &'a (i64, i64))> {
    fn walk<'a>(
        x: &Expr,
        env: &'a BTreeMap<String, (i64, i64)>,
        found: &mut Option<(&'a str, &'a (i64, i64))>,
        ok: &mut bool,
    ) {
        if let Expr::Variable(v) = x {
            if let Some((k, r)) = env.get_key_value(v.as_str()) {
                match found {
                    None => *found = Some((k.as_str(), r)),
                    Some((f, _)) => {
                        if *f != v.as_str() {
                            *ok = false;
                        }
                    }
                }
            }
        }
        if let Expr::Operator(n) = x {
            n.for_each_child(&mut |c: &Expr| walk(c, env, found, ok));
        }
    }
    let mut found = None;
    let mut ok = true;
    walk(e, env, &mut found, &mut ok);
    if ok {
        found
    } else {
        None
    }
}

/// [`affine`] of `a - b`, without building the difference.
fn affine_difference(a: &Expr, b: &Expr, name: &str) -> Option<(i64, i64)> {
    let (t1a, t1b) = affine(a, name)?;
    let (t2a, t2b) = affine(b, name)?;
    Some((t1a - t2a, t1b - t2b))
}

const EXACT_INDEX_LIMIT: i128 = 1 << 53;

/// Conservatively bound every intermediate in evaluation order. The name
/// magnitude is at least one, which also bounds the affine coefficients
/// before collecting terms.
pub(crate) fn exact_index_magnitude(
    e: &Expr,
    bounds: &HashMap<String, (i64, i64)>,
) -> Option<i128> {
    match e {
        Expr::Variable(x) => {
            let &(lo, hi) = bounds.get(x)?;
            let mag = 1.max(i128::from(lo).abs()).max(i128::from(hi).abs());
            (mag <= EXACT_INDEX_LIMIT).then_some(mag)
        }
        Expr::Integer(i) => {
            let mag = i128::from(*i).abs();
            (mag <= EXACT_INDEX_LIMIT).then_some(mag)
        }
        Expr::Number(x) if x.fract() == 0.0 && x.abs() <= EXACT_INDEX_LIMIT as f64 => {
            Some(x.abs() as i128)
        }
        Expr::Operator(n) if matches!(n.op.as_str(), "+" | "-" | "*") => {
            let product = n.op == "*";
            let mut mag = if product { 1 } else { 0 };
            for x in &n.args {
                let part = exact_index_magnitude(x, bounds)?;
                mag = if product { mag * part } else { mag + part };
                if mag > EXACT_INDEX_LIMIT {
                    return None;
                }
            }
            Some(mag)
        }
        _ => None,
    }
}

/// Rewrite a closed affine offset only when both spellings evaluate exactly
/// using the point walk's binary64 bindings over this band's index box.
pub(crate) fn canon_index(e: &Expr, bounds: &HashMap<String, (i64, i64)>) -> Expr {
    let Expr::Operator(n) = e else {
        return e.clone();
    };
    if !matches!(n.op.as_str(), "+" | "-" | "*") {
        return e.clone();
    }
    let fv = crate::helpers::free_vars(e);
    if fv.len() != 1 {
        return e.clone();
    }
    let Some(x) = fv.into_iter().next() else {
        return e.clone();
    };
    let Some(&(lo, hi)) = bounds.get(&x) else {
        return e.clone();
    };
    let mag = 1.max(i128::from(lo).abs()).max(i128::from(hi).abs());
    if mag > EXACT_INDEX_LIMIT || exact_index_magnitude(e, bounds).is_none() {
        return e.clone();
    }
    let Some((1, k)) = affine(e, &x) else {
        return e.clone();
    };
    if mag + i128::from(k).abs() > EXACT_INDEX_LIMIT {
        return e.clone();
    }
    let written = |o: &str| {
        n.op == o
            && n.args.len() == 2
            && matches!(&n.args[0], Expr::Variable(v) if *v == x)
            && matches!(&n.args[1], Expr::Integer(m) if *m == k.abs())
    };
    match k {
        0 => Expr::Variable(x),
        k if k > 0 && written("+") => e.clone(),
        k if k < 0 && written("-") => e.clone(),
        k if k > 0 => op("+", vec![Expr::Variable(x), Expr::Integer(k)]),
        k => op("-", vec![Expr::Variable(x), Expr::Integer(-k)]),
    }
}

/// Julia's `fld` (floor division). NOT `div_euclid`, which differs for a
/// negative divisor (fld(7,-2) = -4, div_euclid = -3) — a reversed
/// comparison's slope is negative.
fn fld(a: i64, b: i64) -> i64 {
    let q = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

fn cmp_truth(o: &str, al: i64, be: i64, i: i64) -> bool {
    let v = al * i + be;
    match o {
        "<" => v < 0,
        "<=" => v <= 0,
        ">" => v > 0,
        _ => v >= 0,
    }
}

fn breakpoints(bp: &mut BTreeMap<String, BTreeSet<i64>>, e: &Expr, names: &[String]) {
    let Expr::Operator(n) = e else { return };
    if CMP_OPS.contains(&n.op.as_str()) && n.args.len() == 2 {
        if let Some(nm) = sole_name(e, names) {
            let diff = op("-", vec![n.args[0].clone(), n.args[1].clone()]);
            if let Some((al, be)) = affine(&diff, nm) {
                if al != 0 {
                    let q = fld(-be, al);
                    for c in [q, q + 1] {
                        if cmp_truth(&n.op, al, be, c - 1) != cmp_truth(&n.op, al, be, c) {
                            bp.entry(nm.to_string()).or_default().insert(c);
                        }
                    }
                }
            }
        }
    }
    n.for_each_child(&mut |c: &Expr| breakpoints(bp, c, names));
}

pub(crate) fn uniform(cond: &Expr, env: &BTreeMap<String, (i64, i64)>) -> Option<bool> {
    let Expr::Operator(n) = cond else { return None };
    if CMP_OPS.contains(&n.op.as_str()) && n.args.len() == 2 {
        let (nm, &(lo, hi)) = sole_env_name(cond, env)?;
        let (al, be) = affine_difference(&n.args[0], &n.args[1], nm)?;
        let (vlo, vhi) = (al * lo + be, al * hi + be);
        let (a, b) = (vlo.min(vhi), vlo.max(vhi));
        let f = |x: i64| match n.op.as_str() {
            "<" => x < 0,
            "<=" => x <= 0,
            ">" => x > 0,
            _ => x >= 0,
        };
        return if f(a) == f(b) { Some(f(a)) } else { None };
    }
    match n.op.as_str() {
        "and" => {
            let mut anynone = false;
            for x in &n.args {
                match uniform(x, env) {
                    Some(false) => return Some(false),
                    None => anynone = true,
                    Some(true) => {}
                }
            }
            if anynone {
                None
            } else {
                Some(true)
            }
        }
        "or" => {
            let mut anynone = false;
            for x in &n.args {
                match uniform(x, env) {
                    Some(true) => return Some(true),
                    None => anynone = true,
                    Some(false) => {}
                }
            }
            if anynone {
                None
            } else {
                Some(false)
            }
        }
        "not" if n.args.len() == 1 => uniform(&n.args[0], env).map(|u| !u),
        _ => None,
    }
}

pub(crate) fn decide(e: &Expr, env: &BTreeMap<String, (i64, i64)>) -> Expr {
    let Expr::Operator(n) = e else {
        return e.clone();
    };
    if n.op == "ifelse" && n.args.len() == 3 {
        match uniform(&n.args[0], env) {
            Some(true) => return decide(&n.args[1], env),
            Some(false) => return decide(&n.args[2], env),
            None => {}
        }
    } else if CMP_OPS.contains(&n.op.as_str()) {
        if let Some(u) = uniform(e, env) {
            return Expr::Integer(if u { 1 } else { 0 });
        }
    }
    // Identity-preserving: a subtree with nothing to decide comes back as
    // the same node, so the regions of one body share it and the band
    // calculus's identity memos (`OccIndex`, the derivative memo) serve
    // every region from one walk.
    map_children_shared(e, &mut |x| decide(x, env))
}

/// Row-index entry: a free name or a pinned integer.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RIdx {
    Name(String),
    Fixed(i64),
}

/// Partition `rows` at every decidable comparison's breakpoints; collapse
/// decided guards per cell. First dimension cycles fastest (golden order).
pub fn clip_regions(
    body: &Expr,
    ridx: &[RIdx],
    rows: &[(i64, i64)],
) -> Vec<(Vec<(i64, i64)>, Expr)> {
    let names: Vec<String> = ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    if names.is_empty() {
        return vec![(rows.to_vec(), body.clone())];
    }
    let mut bp = BTreeMap::new();
    breakpoints(&mut bp, body, &names);
    clip_cells(body, ridx, rows, &bp)
}

/// [`clip_regions`] on the breakpoints `bp` of `body`, already collected
/// (clip.jl `_clip_cells`).
fn clip_cells(
    body: &Expr,
    ridx: &[RIdx],
    rows: &[(i64, i64)],
    bp: &BTreeMap<String, BTreeSet<i64>>,
) -> Vec<(Vec<(i64, i64)>, Expr)> {
    if bp.is_empty() {
        return vec![(rows.to_vec(), body.clone())];
    }
    let mut dims: Vec<Vec<(i64, i64)>> = Vec::new();
    let mut dimname: Vec<Option<String>> = Vec::new();
    for (k, r) in ridx.iter().enumerate() {
        let (lo, hi) = rows[k];
        match r {
            RIdx::Name(nm) if bp.contains_key(nm) => {
                let cuts: Vec<i64> = bp[nm]
                    .iter()
                    .cloned()
                    .filter(|c| lo < *c && *c <= hi)
                    .collect();
                let mut ivs = Vec::new();
                let mut a = lo;
                for c in cuts {
                    ivs.push((a, c - 1));
                    a = c;
                }
                ivs.push((a, hi));
                dims.push(ivs);
                dimname.push(Some(nm.clone()));
            }
            RIdx::Name(nm) => {
                dims.push(vec![(lo, hi)]);
                dimname.push(Some(nm.clone()));
            }
            RIdx::Fixed(_) => {
                dims.push(vec![(lo, hi)]);
                dimname.push(None);
            }
        }
    }
    // odometer with the FIRST dimension fastest
    let mut out = Vec::new();
    let mut idx = vec![0usize; dims.len()];
    loop {
        let rows2: Vec<(i64, i64)> = idx.iter().enumerate().map(|(k, &i)| dims[k][i]).collect();
        let mut env = BTreeMap::new();
        for (k, nm) in dimname.iter().enumerate() {
            if let Some(nm) = nm {
                env.insert(nm.clone(), rows2[k]);
            }
        }
        out.push((rows2, decide(body, &env)));
        let mut k = 0;
        loop {
            if k == dims.len() {
                return out;
            }
            idx[k] += 1;
            if idx[k] < dims[k].len() {
                break;
            }
            idx[k] = 0;
            k += 1;
        }
    }
}

// ── clipping each summand on its own axes (clip.jl `clip_summands`) ─────────

/// The summands of `e`, distributing a scalar factor or divisor over a sum
/// (clip.jl `_summands`): `(a + b) / m` ↦ `[a / m, b / m]`, `q * (a + b)` ↦
/// `[q * a, q * b]`, `-(a + b)` ↦ `[-a, -b]`, `a - b` ↦ `[a, -b]`. A product
/// of two sums is not expanded. An `e` with nothing to distribute is its own
/// single summand.
fn summands(e: &Expr) -> Vec<Expr> {
    let Expr::Operator(n) = e else {
        return vec![e.clone()];
    };
    let a = &n.args;
    match n.op.as_str() {
        "+" => a.iter().flat_map(summands).collect(),
        "-" | "neg" if a.len() == 1 => {
            let ts = summands(&a[0]);
            if ts.len() == 1 {
                return vec![e.clone()];
            }
            ts.into_iter().map(|t| op(&n.op, vec![t])).collect()
        }
        "-" if a.len() == 2 => summands(&a[0])
            .into_iter()
            .chain(summands(&a[1]).into_iter().map(|t| op("-", vec![t])))
            .collect(),
        "*" => {
            let mut k = None;
            let mut ts = Vec::new();
            for (j, x) in a.iter().enumerate() {
                let tx = summands(x);
                if tx.len() < 2 {
                    continue;
                }
                if k.is_some() {
                    return vec![e.clone()]; // a product of two sums
                }
                k = Some(j);
                ts = tx;
            }
            let Some(k) = k else {
                return vec![e.clone()];
            };
            ts.into_iter()
                .map(|t| {
                    let args = a
                        .iter()
                        .enumerate()
                        .map(|(j, x)| if j == k { t.clone() } else { x.clone() })
                        .collect();
                    op("*", args)
                })
                .collect()
        }
        "/" if a.len() == 2 => {
            let ts = summands(&a[0]);
            if ts.len() == 1 {
                return vec![e.clone()];
            }
            ts.into_iter()
                .map(|t| op("/", vec![t, a[1].clone()]))
                .collect()
        }
        _ => vec![e.clone()],
    }
}

/// What [`clip_summands`] needs of a body independently of the box it is
/// clipped to, computed once per body (clip.jl `_SummandPlan`): the whole
/// body's breakpoints and, when a split is possible at all (`split`, and at
/// least two dimensions with a breakpoint), its summands and their
/// breakpoints. A faq node clips one body per guard piece; the walks are
/// not repeated per piece.
pub(crate) struct SummandPlan<'a> {
    body: &'a Expr,
    bp: BTreeMap<String, BTreeSet<i64>>,
    ts: Vec<Expr>,
    tbp: Vec<BTreeMap<String, BTreeSet<i64>>>,
}

impl<'a> SummandPlan<'a> {
    pub(crate) fn new(body: &'a Expr, ridx: &[RIdx], split: bool) -> Self {
        let names: Vec<String> = ridx
            .iter()
            .filter_map(|r| match r {
                RIdx::Name(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        let mut bp = BTreeMap::new();
        if !names.is_empty() {
            breakpoints(&mut bp, body, &names);
        }
        let mut ts = Vec::new();
        let mut tbp = Vec::new();
        if split && bp.len() >= 2 {
            let xs = summands(body);
            if xs.len() >= 2 {
                for x in &xs {
                    let mut d = BTreeMap::new();
                    breakpoints(&mut d, x, &names);
                    tbp.push(d);
                }
                ts = xs;
            }
        }
        SummandPlan { body, bp, ts, tbp }
    }
}

fn cut_inside(cs: &BTreeSet<i64>, (lo, hi): (i64, i64)) -> bool {
    cs.iter().any(|c| lo < *c && *c <= hi)
}

/// [`clip_regions`], but with each group of `body`'s summands clipped on
/// its own axes (clip.jl `clip_summands`). Two summands cut along a common
/// dimension of `rows` share a group. With fewer than two such groups this
/// is `clip_regions(body, ridx, rows)` exactly; otherwise the summands cut
/// along no dimension form one more group, and the result is the
/// concatenation, group by group in order of their first summand, of
/// `clip_regions` of each group's sum. The pieces of different groups
/// overlap, and their bands add (spec §2.2).
pub fn clip_summands(
    body: &Expr,
    ridx: &[RIdx],
    rows: &[(i64, i64)],
) -> Vec<(Vec<(i64, i64)>, Expr)> {
    clip_summands_plan(&SummandPlan::new(body, ridx, true), ridx, rows)
}

/// [`clip_summands`] of a body whose [`SummandPlan`] is already built.
pub(crate) fn clip_summands_plan(
    p: &SummandPlan,
    ridx: &[RIdx],
    rows: &[(i64, i64)],
) -> Vec<(Vec<(i64, i64)>, Expr)> {
    let mut bx: HashMap<&str, (i64, i64)> = HashMap::new();
    for (k, r) in ridx.iter().enumerate() {
        if let RIdx::Name(nm) = r {
            bx.insert(nm.as_str(), rows[k]);
        }
    }
    let whole = || clip_cells(p.body, ridx, rows, &p.bp);
    if p.ts.is_empty() {
        return whole();
    }
    // two groups need two dimensions cut inside `rows`
    if p.bp
        .iter()
        .filter(|(nm, cs)| cut_inside(cs, bx[nm.as_str()]))
        .count()
        < 2
    {
        return whole();
    }
    // the dimensions each summand is actually cut along inside `rows`
    let cuts: Vec<Vec<&String>> = p
        .tbp
        .iter()
        .map(|d| {
            d.iter()
                .filter(|(nm, cs)| cut_inside(cs, bx[nm.as_str()]))
                .map(|(nm, _)| nm)
                .collect()
        })
        .collect();
    // union-find over dimensions: a summand cut along two joins them
    let mut parent: HashMap<String, String> =
        bx.keys().map(|n| (n.to_string(), n.to_string())).collect();
    fn root(parent: &mut HashMap<String, String>, n: &str) -> String {
        let q = parent[n].clone();
        if q == n {
            return q;
        }
        let r = root(parent, &q);
        parent.insert(n.to_string(), r.clone());
        r
    }
    for c in &cuts {
        for k in 1..c.len() {
            let a = root(&mut parent, c[k]);
            let b = root(&mut parent, c[0]);
            parent.insert(a, b);
        }
    }
    // group keys by first summand; `None` is the group of uncut summands
    let keys: Vec<Option<String>> = cuts
        .iter()
        .map(|c| c.first().map(|c0| root(&mut parent, c0)))
        .collect();
    let mut order: Vec<&Option<String>> = Vec::new();
    for k in &keys {
        if !order.contains(&k) {
            order.push(k);
        }
    }
    if order.iter().filter(|k| k.is_some()).count() < 2 {
        return whole();
    }
    let mut groups: Vec<Vec<Expr>> = vec![Vec::new(); order.len()];
    for (t, k) in p.ts.iter().zip(&keys) {
        let g = order.iter().position(|o| *o == k).unwrap();
        groups[g].push(t.clone());
    }
    let mut out = Vec::new();
    for mut g in groups {
        let gb = if g.len() == 1 {
            g.pop().unwrap()
        } else {
            op("+", g)
        };
        out.extend(clip_regions(&gb, ridx, rows));
    }
    out
}

// ── interval bounds over a band's box (§9.1, §4.5) ─────────────────────────

/// A band's index names (row names, then contracted names) and their ranges.
pub(crate) fn index_box(b: &Band) -> HashMap<String, (i64, i64)> {
    let mut bx = HashMap::new();
    for (k, r) in b.ridx.iter().enumerate() {
        if let RIdx::Name(n) = r {
            bx.insert(n.clone(), b.rows[k]);
        }
    }
    for (n, lo, hi) in &b.contracted {
        bx.insert(n.clone(), (*lo, *hi));
    }
    bx
}

type IndexBounds = (i64, i64, bool, Vec<String>);

pub(crate) enum IndexBoundsError {
    Unknown,
    Overflow,
    Inexact,
}

/// Bounds when they can be proved and represented as `i64` endpoints.
pub(crate) fn index_bounds(e: &Expr, bx: &HashMap<String, (i64, i64)>) -> Option<IndexBounds> {
    checked_index_bounds(e, bx).ok()
}

/// Bounds `(lo, hi, exact, names read)` of an index expression over `bx`, by
/// interval arithmetic over the integer `+`, `-`, `*` core. The bounds
/// enclose every value and are exact when an affine expression reads each
/// name at most once, so the endpoints are attained at corners of the box.
pub(crate) fn checked_index_bounds(
    e: &Expr,
    bx: &HashMap<String, (i64, i64)>,
) -> Result<IndexBounds, IndexBoundsError> {
    index_bounds_with(e, bx, &mut |_, _| {})
}

/// Also prove that every operand and intermediate result fits in the
/// evaluator's range of consecutive, exactly representable integers.
pub(crate) fn exact_index_bounds(
    e: &Expr,
    bx: &HashMap<String, (i64, i64)>,
    max_exact: i64,
) -> Result<IndexBounds, IndexBoundsError> {
    let mut exact = true;
    let bounds = index_bounds_with(e, bx, &mut |lo, hi| {
        exact &= lo >= -max_exact && hi <= max_exact;
    })?;
    if exact {
        Ok(bounds)
    } else {
        Err(IndexBoundsError::Inexact)
    }
}

fn index_bounds_with(
    e: &Expr,
    bx: &HashMap<String, (i64, i64)>,
    visit: &mut impl FnMut(i64, i64),
) -> Result<IndexBounds, IndexBoundsError> {
    use IndexBoundsError::{Overflow, Unknown};

    let bounds = match e {
        Expr::Integer(n) => Ok((*n, *n, true, Vec::new())),
        Expr::Number(x) if x.fract() == 0.0 => {
            // `i64::MAX as f64` rounds to 2^63, so the upper bound is exclusive.
            if !(i64::MIN as f64..i64::MAX as f64).contains(x) {
                return Err(Overflow);
            }
            Ok((*x as i64, *x as i64, true, Vec::new()))
        }
        Expr::Variable(n) => bx
            .get(n)
            .map(|&(lo, hi)| (lo, hi, true, vec![n.clone()]))
            .ok_or(Unknown),
        Expr::Operator(nd) if matches!(nd.op.as_str(), "+" | "-" | "*") => {
            let (first, rest) = nd.args.split_first().ok_or(Unknown)?;
            let (mut lo, mut hi, mut ex, mut ns) = index_bounds_with(first, bx, visit)?;
            if nd.op == "-" && rest.is_empty() {
                (lo, hi) = (
                    hi.checked_neg().ok_or(Overflow)?,
                    lo.checked_neg().ok_or(Overflow)?,
                );
            }
            for part in rest {
                let (plo, phi, pex, pns) = index_bounds_with(part, bx, visit)?;
                match nd.op.as_str() {
                    "+" => {
                        lo = lo.checked_add(plo).ok_or(Overflow)?;
                        hi = hi.checked_add(phi).ok_or(Overflow)?;
                    }
                    "-" => {
                        lo = lo.checked_sub(phi).ok_or(Overflow)?;
                        hi = hi.checked_sub(plo).ok_or(Overflow)?;
                    }
                    _ => {
                        // affine only while one factor is a constant
                        ex &= ns.is_empty() || pns.is_empty();
                        let c = [
                            lo.checked_mul(plo).ok_or(Overflow)?,
                            lo.checked_mul(phi).ok_or(Overflow)?,
                            hi.checked_mul(plo).ok_or(Overflow)?,
                            hi.checked_mul(phi).ok_or(Overflow)?,
                        ];
                        (lo, hi) = (*c.iter().min().unwrap(), *c.iter().max().unwrap());
                    }
                }
                // An n-ary arithmetic node evaluates as a left fold.
                visit(lo, hi);
                ex &= pex;
                ns.extend(pns);
            }
            let unique = ns.iter().collect::<HashSet<_>>().len() == ns.len();
            Ok((lo, hi, ex && unique, ns))
        }
        _ => Err(Unknown),
    }?;
    visit(bounds.0, bounds.1);
    Ok(bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: &str) -> Expr {
        Expr::Variable(x.to_string())
    }
    fn i(k: i64) -> Expr {
        Expr::Integer(k)
    }

    #[test]
    fn canon_index_writes_single_name_offsets_one_way() {
        let bounds = HashMap::from([("i".to_string(), (1, 10))]);
        let p = |a, b| op("+", vec![a, b]);
        let m = |a, b| op("-", vec![a, b]);
        let cases = [
            (m(p(p(v("i"), i(1)), i(1)), i(1)), p(v("i"), i(1))),
            (p(m(v("i"), i(1)), i(1)), v("i")),
            (p(v("i"), i(-2)), m(v("i"), i(2))),
            (m(m(v("i"), i(1)), i(2)), m(v("i"), i(3))),
        ];
        for (e, want) in cases {
            assert_eq!(canon_index(&e, &bounds), want, "{e:?}");
        }
        // already canonical, or not `x + k` in one name: unchanged
        for e in [
            p(v("i"), i(2)),
            m(v("i"), i(2)),
            v("i"),
            i(3),
            p(v("i"), v("j")),
            op("*", vec![i(2), v("i")]),
            m(i(1), v("i")),
            m(p(v("i"), i(1 << 53)), i(1 << 53)),
            m(
                m(p(p(v("i"), i(1 << 62)), i(1 << 62)), i(1 << 62)),
                i(1 << 62),
            ),
            p(v("i"), i(i64::MIN)),
        ] {
            assert_eq!(canon_index(&e, &bounds), e);
        }
    }
}

//! Operator references (esm-spec §9.6): the ONE module of this crate that
//! knows what an `apply_operator` node is (the reference's operator_refs.jl,
//! which documents the design in full).
//!
//! A reference `{op: apply_operator, name: D, bindings: B}` is never
//! expanded. Each definition is analysed once (per binding shape where the
//! analysis needs shapes) and the result is reused at every use:
//!
//! * a SCALAR definition is differentiated once per parameter into a derived
//!   definition `<D>.d_<p>`; the derivative table's reference row is
//!   `∂D(B)/∂s = Σ_p D.d_p(B) · ∂B[p]/∂s` ([`dref`]);
//! * an ARRAY (stencil) definition is differentiated once per parameter and
//!   binding shape into bands of its own index space ([`def_bands`]), each
//!   coefficient a derived definition `<D>.d_<p>.b<k>@<shape>`; a use reads the array
//!   as an intermediate placeholder whose bands are composed with the
//!   definition's ([`ref_bands`], [`compose`]).
//!
//! Derived documents carry the definitions their references reach
//! ([`operators_blocks`]). Both spellings of the op, `apply_operator` and
//! `apply_expression_template`, are read alike.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use earthsci_ast::extension::types::RangeSpec;
use earthsci_ast::{Expr, ExpressionNode};
use indexmap::{IndexMap, IndexSet};
use serde_json::Value;

use crate::bands::{
    bands_in, merge_bands, normalize_band, placeholder, range_of, region_bounds, subst_free, Band,
    BandError, BandJoin, Ctx,
};
use crate::branches::{canon_lits, simp};
use crate::clip::RIdx;
use crate::helpers::{
    add, free_vars, is_zero, map_expr_children, mul, op, ser_expr, skey, sorted, Site, SiteScan,
};
use crate::inline::{all_names, binders};
use crate::reductions::{conj, conj_list, fresh, split_guard};
use crate::rules::{dscalar_in, DerivativeRuleError};
use crate::simplify_port::simplify_jl;
use crate::sum_terms::{Reads, Summed};

type R<T> = Result<T, BandError>;

pub const REF_OPS: [&str; 2] = ["apply_operator", "apply_expression_template"];

/// The node of an operator reference, or `None`.
pub fn ref_node(e: &Expr) -> Option<&ExpressionNode> {
    match e {
        Expr::Operator(n) if REF_OPS.contains(&n.op.as_str()) => Some(n),
        _ => None,
    }
}

pub fn is_ref(e: &Expr) -> bool {
    ref_node(e).is_some()
}

/// Where an expression stands in a definition's body.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Value,
    Array,
    /// an array position whose occupant is an array: there an application of a
    /// scalar definition is elementwise, so what it reads by value is an array
    Whole,
    /// a subscript of an `index`
    Subscript,
}

/// What `walk_roles` meets of the reads at a cell.
#[derive(Default)]
struct CellReads {
    /// the parameters a subscript reads
    subscripts: HashSet<String>,
    /// whether a `makearray` is read at a cell
    makearray: bool,
}

/// A parsed definition and its parameters' roles (esm-spec §9.6.11).
#[derive(Debug)]
pub(crate) struct DefInfo {
    pub name: String,
    pub params: Vec<String>,
    pub body: Expr,
    pub entry: Value,
    pub value: HashSet<String>,
    pub array: HashSet<String>,
    /// of `array`: those read where an array stands
    pub whole: HashSet<String>,
    pub structural: HashSet<String>,
    pub rank: usize,
    pub scalar_bodies: RefCell<HashMap<Vec<usize>, bool>>,
}

#[derive(Default)]
struct State {
    defs: HashMap<String, Rc<DefInfo>>,
    derived: IndexMap<String, Value>,
    dparam: HashMap<(String, String), Expr>,
    defbands: HashMap<String, Rc<Vec<Band>>>,
    extents: HashMap<String, (Vec<i64>, Vec<i64>)>,
    /// (D, shape key, p, strong) → the adjoint definition's name, or `None`
    adjoint: HashMap<String, Option<String>>,
    /// (D, shape key) → D through its stencil nodes, or `None`
    sweep: HashMap<String, Option<crate::stencil_nodes::Swept>>,
    /// (D, shape key, active parameters) → D through its sums' terms, or `None`
    summed: HashMap<String, Option<Summed>>,
    /// (scalar definition, active parameters) → its reads of them, or `None`
    reads: HashMap<String, Option<Rc<Reads>>>,
}

/// The reference-aware analysis state of one view: the registry its
/// references resolve against, the derived definitions written, and the
/// memo tables that keep each analysis to once per definition (and binding
/// shape).
pub struct RefLayer {
    pub registry: IndexMap<String, Value>,
    pub refop: String,
    pub index_sets: HashMap<String, i64>,
    st: RefCell<State>,
}

impl std::fmt::Debug for RefLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RefLayer({} definitions)", self.registry.len())
    }
}

impl RefLayer {
    pub fn new(registry: &IndexMap<String, Value>, index_sets: HashMap<String, i64>) -> RefLayer {
        // EarthSciAST >= 0.15 reads `apply_expression_template` as
        // `apply_operator` at load (esm-spec §9.6.12), so derived references
        // use the current name.
        RefLayer {
            registry: registry.clone(),
            refop: "apply_operator".to_string(),
            index_sets,
            st: RefCell::new(State::default()),
        }
    }

    /// The memoized adjoint definition of `key` (adjoint_refs.rs).
    pub(crate) fn adjoint_memo(&self, key: &str) -> Option<Option<String>> {
        self.st.borrow().adjoint.get(key).cloned()
    }

    pub(crate) fn set_adjoint_memo(&self, key: String, v: Option<String>) {
        self.st.borrow_mut().adjoint.insert(key, v);
    }

    /// The memoized stencil nodes of `key` (stencil_nodes.rs).
    pub(crate) fn sweep_memo(&self, key: &str) -> Option<Option<crate::stencil_nodes::Swept>> {
        self.st.borrow().sweep.get(key).cloned()
    }

    pub(crate) fn set_sweep_memo(&self, key: String, v: Option<crate::stencil_nodes::Swept>) {
        self.st.borrow_mut().sweep.insert(key, v);
    }

    /// The memoized sums of `key` (sum_terms.rs).
    pub(crate) fn summed_memo(&self, key: &str) -> Option<Option<Summed>> {
        self.st.borrow().summed.get(key).cloned()
    }

    pub(crate) fn set_summed_memo(&self, key: String, v: Option<Summed>) {
        self.st.borrow_mut().summed.insert(key, v);
    }

    /// The memoized reads of `key` (sum_terms.rs).
    pub(crate) fn reads_memo(&self, key: &str) -> Option<Option<Rc<Reads>>> {
        self.st.borrow().reads.get(key).cloned()
    }

    pub(crate) fn set_reads_memo(&self, key: String, v: Option<Rc<Reads>>) {
        self.st.borrow_mut().reads.insert(key, v);
    }

    /// The definition `name` when it has been read or written.
    pub(crate) fn written(&self, name: &str) -> Option<Rc<DefInfo>> {
        self.st.borrow().defs.get(name).cloned()
    }

    /// Whether `name` is a definition of the system, not one written here.
    pub(crate) fn is_source(&self, name: &str) -> bool {
        self.registry.contains_key(name)
    }

    /// The derived definitions written so far, in creation order.
    pub fn derived(&self) -> IndexMap<String, Value> {
        self.st.borrow().derived.clone()
    }
}

// ── the current layer ───────────────────────────────────────────────────────

thread_local! {
    static LAYER: RefCell<Vec<Rc<RefLayer>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn with_layer<T>(l: &Option<Rc<RefLayer>>, f: impl FnOnce() -> T) -> T {
    let Some(l) = l else { return f() };
    LAYER.with(|s| s.borrow_mut().push(l.clone()));
    let out = f();
    LAYER.with(|s| s.borrow_mut().pop());
    out
}

pub(crate) fn current_layer() -> Option<Rc<RefLayer>> {
    LAYER.with(|s| s.borrow().last().cloned())
}

fn layer() -> Result<Rc<RefLayer>, DerivativeRuleError> {
    current_layer().ok_or_else(|| {
        DerivativeRuleError(
            "an operator reference (`apply_operator`) reached the band calculus without \
             the registry of the system it belongs to"
                .into(),
        )
    })
}

// ── definitions ─────────────────────────────────────────────────────────────

/// `<D>.d_<p>` (a scalar definition's derivative) or `<D>.d_<p>.b<k>@<shape>`
/// (band k of an array definition's at one binding shape, [`shape_tag`]):
/// (D, p, (k, shape)). The rightmost `.d_` that parses wins, as operator_refs.jl's
/// `_DERIVED_NAME` regex.
/// (D, p, band (k, shape) or `None` for a scalar definition's derivative).
type DerivedName = (String, String, Option<(usize, String)>);

fn derived_name(name: &str) -> Option<DerivedName> {
    let mut end = name.len();
    while let Some(i) = name[..end].rfind(".d_") {
        end = i;
        if i == 0 {
            break;
        }
        let rest = &name[i + 3..];
        let plen = rest.find(['.', '@']).unwrap_or(rest.len());
        if plen == 0 {
            continue;
        }
        let (p, tail) = rest.split_at(plen);
        if tail.is_empty() {
            return Some((name[..i].to_string(), p.to_string(), None));
        }
        // `.b<k>@` (an array definition's band) or `.s<k>@` (a scalar
        // definition's band w.r.t. an array parameter, its sites)
        let Some(t) = tail.strip_prefix(".b").or_else(|| tail.strip_prefix(".s")) else {
            continue;
        };
        let Some(at) = t.find('@') else { continue };
        let digits = &t[..at];
        if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(k) = digits.parse() else { continue };
        return Some((
            name[..i].to_string(),
            p.to_string(),
            Some((k, t[at + 1..].to_string())),
        ));
    }
    None
}

/// `<D>.vjp_<p>@<shape>` or `<D>.vjp_<p>.strong@<shape>` (the adjoint
/// definition of an array definition's bands, adjoint_refs.rs): (D, parameter tag,
/// strong, shape). The rightmost `.vjp_` that parses wins, as
/// operator_refs.jl's `_ADJOINT_NAME` regex.
fn adjoint_name(name: &str) -> Option<(String, String, bool, String)> {
    let mut end = name.len();
    while let Some(i) = name[..end].rfind(".vjp_") {
        end = i;
        if i == 0 {
            break;
        }
        let rest = &name[i + 5..];
        let plen = rest.find(['.', '@']).unwrap_or(rest.len());
        if plen == 0 {
            continue;
        }
        let (p, tail) = rest.split_at(plen);
        let (strong, tag) = if let Some(t) = tail.strip_prefix(".strong@") {
            (true, t)
        } else if let Some(t) = tail.strip_prefix('@') {
            (false, t)
        } else {
            continue;
        };
        return Some((
            name[..i].to_string(),
            p.to_string(),
            strong,
            tag.to_string(),
        ));
    }
    None
}

/// Keep a scoped parameter clear of the separators in the adjoint name.
pub(crate) fn adjoint_param_tag(p: &str) -> String {
    p.replace('%', "%25")
        .replace('.', "%2E")
        .replace('@', "%40")
}

fn cellwise_param_tag(p: &str) -> String {
    adjoint_param_tag(p).replace(',', "%2C")
}

/// `<D>.cell_<p>` (`<D>.cell_<p>,<q>`): scalar definition D reading parameter
/// `p` at the cell through a parameter of its own
/// ([`RefLayer::cellwise_def`]): (D, the parameters' tags).
fn cellwise_name(name: &str) -> Option<(String, Vec<String>)> {
    let (base, tags) = name.rsplit_once(".cell_")?;
    if base.is_empty() || tags.is_empty() || tags.contains(['.', '@']) {
        return None;
    }
    Some((base.into(), tags.split(',').map(String::from).collect()))
}

/// The shape key a derived band name's `<shape>` tag denotes ([`shape_tag`]
/// read back): one part per array parameter of `d`, in parameter order.
pub(crate) fn parse_shape_tag(d: &DefInfo, tag: &str, name: &str) -> R<ShapeKey> {
    let bad = || {
        BandError(format!(
            "derived definition `{name}`: `{tag}` is not a binding shape of `{}`",
            d.name
        ))
    };
    let keyed: Vec<&String> = d
        .params
        .iter()
        .filter(|p| d.structural.contains(*p) || d.array.contains(*p))
        .collect();
    let parts: Vec<&str> = if tag.is_empty() && keyed.is_empty() {
        vec![]
    } else {
        tag.split(',').collect()
    };
    if parts.len() != keyed.len() {
        return Err(bad());
    }
    let mut key = Vec::new();
    for (p, x) in keyed.into_iter().zip(parts) {
        if d.structural.contains(p) {
            key.push((p.clone(), format!("#{x}")));
            continue;
        }
        let dims: Vec<i64> = if x.is_empty() {
            vec![]
        } else {
            x.split('x')
                .map(|y| y.parse().map_err(|_| bad()))
                .collect::<R<_>>()?
        };
        key.push((p.clone(), format!("{dims:?}")));
    }
    Ok(key)
}

/// The binding shape `sk` as a derived band name carries it: per array or
/// structural parameter, in parameter order, its argument's extents joined
/// by `x` or its literal, comma-separated (operator_refs.jl `_shape_tag`). Band k at one shape and
/// band k at another are different definitions.
pub(crate) fn shape_tag(sk: &ShapeKey) -> String {
    sk.iter()
        .map(|(_, v)| {
            if let Some(lit) = v.strip_prefix('#') {
                return lit.to_string();
            }
            v.trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .collect::<Vec<_>>()
                .join("x")
        })
        .collect::<Vec<_>>()
        .join(",")
}

impl RefLayer {
    /// The definition `name`: a registry entry, or a derived definition (one
    /// this layer wrote, or regenerated from its name alone).
    pub(crate) fn def(&self, name: &str) -> R<Rc<DefInfo>> {
        if let Some(d) = self.st.borrow().defs.get(name) {
            return Ok(d.clone());
        }
        if let Some(entry) = self.registry.get(name) {
            let params: Vec<String> = entry
                .get("params")
                .and_then(|p| p.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let body: Expr = serde_json::from_value(
                entry.get("body").cloned().unwrap_or(Value::Null),
            )
            .map_err(|e| {
                BandError(format!(
                    "operator `{name}`: its body has no typed form ({e})"
                ))
            })?;
            // from here on no loop symbol of the body is spelled like a parameter
            let body = crate::loop_names::distinct_params(body, &params)?;
            let d = self.roles(name, params, body, entry.clone())?;
            self.st
                .borrow_mut()
                .defs
                .insert(name.to_string(), d.clone());
            return Ok(d);
        }
        if let Some((base, param_tag, strong, tag)) = adjoint_name(name) {
            let bd = self.def(&base)?;
            let p = bd.params.iter().find(|p| adjoint_param_tag(p) == param_tag)
                .ok_or_else(|| BandError(format!(
                    "operator reference to `{name}`: `{base}` has no parameter with tag `{param_tag}`"
                )))?;
            let sk = parse_shape_tag(&bd, &tag, name)?;
            crate::adjoint_refs::adjoint_def(self, &bd, &sk, p, strong)?;
            return self.st.borrow().defs.get(name).cloned().ok_or_else(|| {
                BandError(format!(
                    "adjoint definition `{name}` is empty: `{base}` has no band with respect \
                     to `{p}` there"
                ))
            });
        }
        if let Some((base, tags)) = cellwise_name(name) {
            let bd = self.def(&base)?;
            let both: Vec<String> = bd
                .params
                .iter()
                .filter(|p| tags.contains(&cellwise_param_tag(p)))
                .cloned()
                .collect();
            if both.len() != tags.len() {
                return Err(BandError(format!(
                    "operator reference to `{name}`: `{base}` does not have those parameters"
                )));
            }
            return Ok(self.cellwise_def(&bd, &both)?.0);
        }
        let derived = derived_name(name);
        if derived.is_none()
            && (crate::stencil_nodes::stencil_def(self, name)?
                || crate::sum_terms::summed_from_name(self, name)?)
        {
            if let Some(d) = self.written(name) {
                return Ok(d);
            }
        }
        let (base, p, k) = derived.ok_or_else(|| {
            BandError(format!(
                "operator reference to `{name}`, which the system does not define"
            ))
        })?;
        let bd = self.def(&base)?;
        if !bd.params.contains(&p) {
            return Err(BandError(format!(
                "operator reference to `{name}`: `{base}` has no parameter `{p}`"
            )));
        }
        match k {
            None => {
                self.dparam(&bd, &p)?;
            }
            Some((_, tag)) => {
                // the binding shape is the name's own: a derived band
                // definition binds only the parameters its coefficient reads
                let sk = parse_shape_tag(&bd, &tag, name)?;
                self.def_bands(&bd, &sk, &p, true)?;
            }
        }
        self.st.borrow().defs.get(name).cloned().ok_or_else(|| {
            BandError(format!(
                "derived definition `{name}` is not produced by differentiating `{base}` at this use"
            ))
        })
    }

    fn roles(&self, name: &str, params: Vec<String>, body: Expr, entry: Value) -> R<Rc<DefInfo>> {
        let ps: HashSet<String> = params.iter().cloned().collect();
        let mut d = DefInfo {
            name: name.to_string(),
            params,
            body: body.clone(),
            entry,
            value: HashSet::new(),
            array: HashSet::new(),
            whole: HashSet::new(),
            structural: HashSet::new(),
            rank: 0,
            scalar_bodies: RefCell::default(),
        };
        let mut reads = CellReads::default();
        self.walk_roles(&body, Role::Value, &ps, &mut d, &mut reads)?;
        d.rank = self.body_rank(&body)?;
        // A scalar multiplier's partial can retain the read too. Use site bands
        // so it is lowered with the binding shape, unlike a generic D.d_p.
        if reads.makearray && d.rank == 0 {
            d.array.extend(d.value.iter().cloned());
        }
        d.value.extend(reads.subscripts);
        Ok(Rc::new(d))
    }

    fn walk_roles(
        &self,
        e: &Expr,
        role: Role,
        ps: &HashSet<String>,
        d: &mut DefInfo,
        reads: &mut CellReads,
    ) -> R<()> {
        let n = match e {
            Expr::Variable(v) => {
                if ps.contains(v) {
                    if role == Role::Whole {
                        d.whole.insert(v.clone());
                    }
                    match role {
                        Role::Array | Role::Whole => d.array.insert(v.clone()),
                        Role::Subscript => reads.subscripts.insert(v.clone()),
                        Role::Value => d.value.insert(v.clone()),
                    };
                }
                return Ok(());
            }
            Expr::Operator(n) => n,
            _ => return Ok(()),
        };
        for f in [&n.wrt, &n.dim, &n.int_var].into_iter().flatten() {
            if ps.contains(f) {
                d.structural.insert(f.clone());
            }
        }
        for r in n.ranges.iter().flat_map(|r| r.values()) {
            match r {
                RangeSpec::IndexSetRef { from, .. } if ps.contains(from) => {
                    d.structural.insert(from.clone());
                }
                // a parameter as a range bound (`[1, "n"]`)
                RangeSpec::Symbolic(_) => {
                    for x in bound_names(r) {
                        if ps.contains(&x) {
                            d.structural.insert(x);
                        }
                    }
                }
                _ => {}
            }
        }
        if REF_OPS.contains(&n.op.as_str()) {
            let callee = self.def(n.name.as_deref().unwrap_or(""))?;
            let mut bs: Vec<_> = n.bindings.iter().flatten().collect();
            bs.sort_by(|a, b| a.0.cmp(b.0));
            let whole = role == Role::Whole && callee.rank == 0;
            for (q, b) in bs {
                match b {
                    Expr::Variable(v) if ps.contains(v) => {
                        if callee.value.contains(q) {
                            let by = if whole { &mut d.array } else { &mut d.value };
                            by.insert(v.clone());
                        }
                        if callee.array.contains(q) {
                            d.array.insert(v.clone());
                        }
                        if callee.whole.contains(q) || whole && callee.value.contains(q) {
                            d.whole.insert(v.clone());
                        }
                        if callee.structural.contains(q) {
                            d.structural.insert(v.clone());
                        }
                    }
                    _ => {
                        let role = if whole || callee.whole.contains(q) {
                            Role::Whole
                        } else if callee.array.contains(q) {
                            Role::Array
                        } else {
                            Role::Value
                        };
                        self.walk_roles(b, role, ps, d, reads)?
                    }
                }
            }
            return Ok(());
        }
        match n.op.as_str() {
            "index" => {
                if let Some(a) = n.args.first() {
                    self.walk_roles(a, Role::Whole, ps, d, reads)?;
                    // Even scalar reads inside a region faq need the region's bands.
                    if matches!(a, Expr::Operator(x) if x.op == "makearray") {
                        reads.makearray = true;
                        d.array.extend(free_vars(a).intersection(&d.value).cloned());
                    }
                }
                for x in n.args.iter().skip(1) {
                    self.walk_roles(x, Role::Subscript, ps, d, reads)?;
                }
            }
            "faq" => {
                for x in &n.args {
                    self.walk_roles(x, Role::Array, ps, d, reads)?;
                }
                if let Some(b) = &n.expr {
                    self.walk_roles(b, Role::Value, ps, d, reads)?;
                }
                if let Some(f) = &n.filter {
                    self.walk_roles(f, Role::Value, ps, d, reads)?;
                }
            }
            "makearray" => {
                for (x, r) in n.values.iter().flatten().zip(n.regions.iter().flatten()) {
                    let role = if r.iter().all(|[lo, hi]| lo == hi) {
                        Role::Array
                    } else {
                        Role::Whole
                    };
                    self.walk_roles(x, role, ps, d, reads)?;
                }
            }
            _ => {
                let mut err = None;
                n.for_each_child(&mut |c: &Expr| {
                    if err.is_none() {
                        if let Err(e) = self.walk_roles(c, role, ps, d, reads) {
                            err = Some(e);
                        }
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn body_rank(&self, e: &Expr) -> R<usize> {
        let Expr::Operator(n) = e else { return Ok(0) };
        Ok(match n.op.as_str() {
            "faq" => n.output_idx.as_ref().map(|o| o.len()).unwrap_or(0),
            "makearray" => n
                .regions
                .as_ref()
                .and_then(|r| r.first())
                .map(|r| r.len())
                .unwrap_or(0),
            "index" => 0,
            o if REF_OPS.contains(&o) => self.def(n.name.as_deref().unwrap_or(""))?.rank,
            _ => {
                let mut r = 0;
                for c in &n.args {
                    r = r.max(self.body_rank(c)?);
                }
                r
            }
        })
    }

    pub(crate) fn ref_expr(&self, name: &str, params: &[String]) -> Expr {
        let mut e = op(&self.refop, vec![]);
        let n = e.node_mut().expect("an operator node");
        n.name = Some(name.to_string());
        n.bindings = Some(
            params
                .iter()
                .map(|p| (p.clone(), Expr::Variable(p.clone())))
                .collect(),
        );
        e
    }

    pub(crate) fn register_derived(
        &self,
        name: &str,
        params: Vec<String>,
        body: Expr,
        what: &str,
    ) -> R<()> {
        // the calculus reads a name under a loop of that name as the index;
        // a definition's body as its parameter (§9.6.3 constraint 5)
        let body = crate::loop_names::distinct_loops(&body, &params.iter().cloned().collect())?;
        if self.registry.contains_key(name) {
            return Err(BandError(format!(
                "the derived definition name `{name}` ({what}) is already a definition of the system"
            )));
        }
        if let Some(old) = self.st.borrow().defs.get(name) {
            if old.params == params && skey(&old.body) == skey(&body) {
                return Ok(());
            }
            return Err(BandError(format!(
                "the derived definition `{name}` ({what}) was produced twice with \
                 different bodies"
            )));
        }
        let entry = serde_json::json!({
            "params": params,
            "body": ser_expr(&body),
            "description": what,
            "reference_only": true,
        });
        let d = self.roles(name, params, body, entry.clone())?;
        let mut st = self.st.borrow_mut();
        st.defs.insert(name.to_string(), d);
        st.derived.insert(name.to_string(), entry);
        Ok(())
    }

    /// The cellwise variant of scalar definition `d` (esm-spec §9.6.11,
    /// "Cellwise variants"): each parameter `p` of `both`, which its body reads
    /// in a value and in an array position, is read in the value positions
    /// through a parameter of its own, `p_cell`, so a reference can bind the
    /// array to `p` and its element at the cell to `p_cell`. The references of
    /// the body are taken the same way. The variant, and `p` → `p_cell`.
    fn cellwise_def(
        &self,
        d: &DefInfo,
        both: &[String],
    ) -> R<(Rc<DefInfo>, HashMap<String, String>)> {
        let mut names: HashSet<String> = d.params.iter().cloned().collect();
        all_names(&d.body, &mut names);
        let mut cell = HashMap::new();
        for p in both {
            let mut c = format!("{p}_cell");
            while !names.insert(c.clone()) {
                c.push('_');
            }
            cell.insert(p.clone(), c);
        }
        let tags: Vec<String> = both.iter().map(|p| cellwise_param_tag(p)).collect();
        let name = format!("{}.cell_{}", d.name, tags.join(","));
        if let Some(known) = self.written(&name) {
            return Ok((known, cell));
        }
        let body = self.cellwise(&d.body, true, &cell)?;
        let mut params = d.params.clone();
        params.extend(both.iter().map(|p| cell[p].clone()));
        let params = used_params(&body, &params);
        if self.registry.contains_key(&name) {
            // a document this package wrote
            let old = self.def(&name)?;
            let new = crate::loop_names::distinct_loops(&body, &params.iter().cloned().collect())?;
            if old.params == params && skey(&old.body) == skey(&new) {
                return Ok((old, cell));
            }
        }
        let cells: Vec<&str> = both.iter().map(|p| cell[p].as_str()).collect();
        let what = format!(
            "{}, reading {} at the cell through {}",
            d.name,
            both.join(", "),
            cells.join(", ")
        );
        self.register_derived(&name, params, body, &what)?;
        Ok((self.def(&name)?, cell))
    }

    /// `e` with each parameter of `cell` read through its `p_cell` in value
    /// positions; `value` is the position of `e` itself.
    fn cellwise(&self, e: &Expr, value: bool, cell: &HashMap<String, String>) -> R<Expr> {
        let n = match e {
            Expr::Variable(v) if value && cell.contains_key(v) => {
                return Ok(Expr::Variable(cell[v].clone()))
            }
            Expr::Operator(n) => n,
            _ => return Ok(e.clone()),
        };
        let reads = |b: &Expr| {
            crate::helpers::free_vars(b)
                .iter()
                .any(|v| cell.contains_key(v))
        };
        if !reads(e) {
            return Ok(e.clone());
        }
        if is_ref(e) {
            let c = self.def(n.name.as_deref().unwrap_or(""))?;
            if !value && c.rank == 0 {
                return Ok(e.clone());
            }
            let bound = |q: &String| n.bindings.as_ref().and_then(|m| m.get(q));
            let twice: Vec<String> = c
                .params
                .iter()
                .filter(|q| c.value.contains(*q) && c.array.contains(*q))
                .filter(|q| bound(q).is_some_and(reads))
                .cloned()
                .collect();
            return self.at_element(n, &c, &twice, &mut |_, b, value| {
                self.cellwise(b, value, cell)
            });
        }
        let mut k = 0;
        let position = |k: usize| match n.op.as_str() {
            "index" => k > 0,
            "faq" => true,
            "makearray" => false,
            _ => value,
        };
        // a faq's operand list reads nothing
        let listless = (n.op == "faq" && !n.args.is_empty()).then(|| {
            let mut m = (**n).clone();
            m.args.clear();
            Expr::operator(m)
        });
        crate::bands::try_map_children(listless.as_ref().unwrap_or(e), &mut |x| {
            k += 1;
            self.cellwise(x, position(k - 1), cell)
        })
    }

    /// The reference `n` to `d` with each argument `b` written `arg(p, b, true)`
    /// where `d` reads it by value and `arg(p, b, false)` where only as an array.
    /// The parameters `both`, read both ways, are given both, to `d`'s
    /// cellwise variant.
    fn at_element(
        &self,
        n: &ExpressionNode,
        d: &DefInfo,
        both: &[String],
        arg: &mut dyn FnMut(&String, &Expr, bool) -> R<Expr>,
    ) -> R<Expr> {
        let variant = match both {
            [] => None,
            _ => Some(self.cellwise_def(d, both)?),
        };
        let mut out = n.clone();
        let mut args = Vec::new();
        for (p, b) in n.bindings.iter().flatten() {
            let whole = d.structural.contains(p) || (d.array.contains(p) && !d.value.contains(p));
            match &variant {
                Some((v, cell)) if cell.contains_key(p) => {
                    args.push((cell[p].clone(), arg(p, b, true)?));
                    if v.params.contains(p) {
                        args.push((p.clone(), arg(p, b, false)?));
                    }
                }
                Some((v, _)) if !v.params.contains(p) => {}
                _ => args.push((p.clone(), arg(p, b, !whole)?)),
            }
        }
        if let Some((v, _)) = &variant {
            out.name = Some(v.name.clone());
        }
        out.bindings = n.bindings.is_some().then(|| args.into_iter().collect());
        Ok(Expr::operator(out))
    }

    /// `∂D/∂p` of a scalar definition, generic in D's parameter names: `0`, a
    /// leaf, a lone reference, or a reference to `D.d_p` (registered once).
    pub(crate) fn dparam(&self, d: &DefInfo, p: &str) -> R<Expr> {
        let key = (d.name.clone(), p.to_string());
        if let Some(t) = self.st.borrow().dparam.get(&key) {
            return Ok(t.clone());
        }
        if d.rank != 0 {
            return Err(BandError(format!(
                "`{}` is an array definition; its derivative is a band list",
                d.name
            )));
        }
        let ps: HashSet<String> = d.params.iter().cloned().collect();
        // A body must be closed (esm-spec §9.6.4 rule 7, as `flatten` closes
        // the merged registry): differentiated only w.r.t. its parameters, a
        // name it read freely would contribute no derivative, a structurally
        // nonzero entry silently dropped (operator_refs.jl closes the
        // registry in `sysview` instead).
        let mut open: Vec<String> = free_vars(&d.body)
            .into_iter()
            .filter(|x| !ps.contains(x))
            .collect();
        if !open.is_empty() {
            open.sort();
            return Err(BandError(format!(
                "operator `{}` reads {} without binding it as a parameter (the body is \
                 not closed)",
                d.name,
                open.iter()
                    .map(|x| format!("`{x}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let site = Site::of(&Expr::Variable(p.to_string()));
        let body = crate::reductions::with_index_params(None, || {
            dscalar_in(&d.body, &site, &SiteScan::plain())
        })?;
        let body = simp(&body);
        let t = if leafy(&body) {
            body
        } else {
            let name = format!("{}.d_{}", d.name, p);
            let used = used_params(&body, &d.params);
            self.register_derived(&name, used.clone(), body, &format!("∂{}/∂{}", d.name, p))?;
            self.ref_expr(&name, &used)
        };
        self.st.borrow_mut().dparam.insert(key, t.clone());
        Ok(t)
    }
}

fn leafy(e: &Expr) -> bool {
    !matches!(e, Expr::Operator(_)) || is_ref(e)
}

/// The parameters of `params` a derived body reads, in their order.
pub(crate) fn used_params(body: &Expr, params: &[String]) -> Vec<String> {
    fn walk(e: &Expr, used: &mut HashSet<String>) {
        match e {
            Expr::Variable(v) => {
                used.insert(v.clone());
            }
            Expr::Operator(n) => {
                for f in [&n.wrt, &n.dim, &n.int_var].into_iter().flatten() {
                    used.insert(f.clone());
                }
                for r in n.ranges.iter().flat_map(|r| r.values()) {
                    match r {
                        RangeSpec::IndexSetRef { from, .. } => {
                            used.insert(from.clone());
                        }
                        RangeSpec::Symbolic(_) => {
                            used.extend(bound_names(r));
                        }
                        _ => {}
                    }
                }
                n.for_each_child(&mut |c: &Expr| walk(c, used));
            }
            _ => {}
        }
    }
    let mut used = HashSet::new();
    walk(body, &mut used);
    params
        .iter()
        .filter(|p| used.contains(*p))
        .cloned()
        .collect()
}

/// A generic expression over a definition's parameter names at a use
/// binding them to `b`: a name is its argument, a reference has `b`
/// substituted into its bindings; nothing else is substituted.
pub(crate) fn bind(t: &Expr, b: &HashMap<String, Expr>) -> Expr {
    match t {
        Expr::Variable(v) => b.get(v).cloned().unwrap_or_else(|| t.clone()),
        Expr::Operator(n) if REF_OPS.contains(&n.op.as_str()) => {
            let mut n2 = (**n).clone();
            n2.bindings = n.bindings.as_ref().map(|m| {
                m.iter()
                    .map(|(k, v)| (k.clone(), subst_names(v, b)))
                    .collect()
            });
            Expr::operator(n2)
        }
        _ => t.clone(),
    }
}

pub(crate) fn subst_names(e: &Expr, b: &HashMap<String, Expr>) -> Expr {
    if b.is_empty() {
        e.clone()
    } else {
        subst_free(e, b)
    }
}

/// The derivative table's reference row: `Σ_p D.d_p(B) · ∂B[p]/∂s` over the
/// value parameters whose argument holds the site. An array parameter whose
/// argument holds the site is refused (never a silent 0).
pub(crate) fn dref(
    n: &ExpressionNode,
    s: &Site,
    sc: &SiteScan,
) -> Result<Expr, DerivativeRuleError> {
    let l = layer()?;
    let be = |e: BandError| DerivativeRuleError(e.0);
    let d = l.def(n.name.as_deref().unwrap_or("")).map_err(be)?;
    if d.rank != 0 {
        return Err(DerivativeRuleError(format!(
            "an array-valued operator reference (`{}`) in a scalar position",
            d.name
        )));
    }
    let empty = HashMap::new();
    let b = n.bindings.as_ref().unwrap_or(&empty);
    let mut terms = Vec::new();
    for p in &d.params {
        let arg = b.get(p).ok_or_else(|| {
            DerivativeRuleError(format!(
                "operator reference to `{}` does not bind parameter `{p}`",
                d.name
            ))
        })?;
        let da = dscalar_in(arg, s, sc)?;
        if is_zero(&da) {
            continue;
        }
        if d.array.contains(p) {
            return Err(DerivativeRuleError(format!(
                "operator `{}` reads its parameter `{p}` as an array, and the argument bound \
                 to it depends on the differentiation site; differentiating through an array \
                 argument of a scalar definition is not supported",
                d.name
            )));
        }
        let t = l.dparam(&d, p).map_err(be)?;
        if is_zero(&t) {
            continue;
        }
        // `t` is a leaf or a reference to the derived definition `D.d_p`
        // (`dparam`), so no guard of D's body shows here and this is the
        // plain product; `guarded_mul` keeps it the composition's product
        // should `t` ever be written out.
        terms.push(guarded_mul(&bind(&t, b), da));
    }
    Ok(add(terms))
}

/// [`dref`] without the products, for the structure-only mode.
pub(crate) fn dref_check(
    n: &ExpressionNode,
    check: &mut dyn FnMut(&Expr) -> Result<bool, DerivativeRuleError>,
) -> Result<bool, DerivativeRuleError> {
    let l = layer()?;
    let be = |e: BandError| DerivativeRuleError(e.0);
    let d = l.def(n.name.as_deref().unwrap_or("")).map_err(be)?;
    let empty = HashMap::new();
    let b = n.bindings.as_ref().unwrap_or(&empty);
    let mut nz = false;
    for p in &d.params {
        let Some(arg) = b.get(p) else { continue };
        if !check(arg)? {
            continue;
        }
        if d.rank != 0 || d.array.contains(p) {
            return Err(DerivativeRuleError(format!(
                "operator `{}`: differentiating through its parameter `{p}` here is not supported",
                d.name
            )));
        }
        nz |= !is_zero(&l.dparam(&d, p).map_err(be)?);
    }
    Ok(nz)
}

// ── dead bindings ───────────────────────────────────────────────────────────

/// The reference and parameter `(D, p)` a bare read of `v` in `e` is bound
/// to, when every bare read of `v` (the name itself, not an `index` of it)
/// is bound to a parameter its reference's definition never reads (one with
/// no role in the body); `None` otherwise, or outside a layer. Such a
/// binding is dead, but a whole array read by bare name inside a faq body is
/// still ill-formed (esm-spec §4.3.1), so the band calculus refuses it naming
/// both (operator_refs.jl `_dead_bare_binding`).
pub(crate) fn dead_bare_binding(e: &Expr, v: &str) -> R<Option<(String, String)>> {
    let Some(l) = current_layer() else {
        return Ok(None);
    };
    let mut dead = None;
    Ok(if live_bare(&l, e, v, &mut dead)? {
        None
    } else {
        dead
    })
}

fn live_bare(l: &RefLayer, x: &Expr, v: &str, dead: &mut Option<(String, String)>) -> R<bool> {
    let n = match x {
        Expr::Variable(n) => return Ok(n == v),
        Expr::Operator(n) => n,
        _ => return Ok(false),
    };
    if REF_OPS.contains(&n.op.as_str()) {
        let d = l.def(n.name.as_deref().unwrap_or(""))?;
        if let Some(bs) = &n.bindings {
            let mut keys: Vec<&String> = bs.keys().collect();
            keys.sort();
            for q in keys {
                let b = &bs[q];
                // a key that is not one of d's parameters is no parameter
                // d's body never reads: the plain refusal, as for a live one
                if d.value.contains(q)
                    || d.array.contains(q)
                    || d.structural.contains(q)
                    || !d.params.contains(q)
                {
                    if live_bare(l, b, v, dead)? {
                        return Ok(true);
                    }
                } else if dead.is_none() && reads_bare(b, v) {
                    *dead = Some((d.name.clone(), q.clone()));
                }
            }
        }
        for a in &n.args {
            if live_bare(l, a, v, dead)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if n.op == "index" && !n.args.is_empty() {
        if !matches!(n.args[0], Expr::Variable(_)) && live_bare(l, &n.args[0], v, dead)? {
            return Ok(true);
        }
        for a in &n.args[1..] {
            if live_bare(l, a, v, dead)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if n.op == "faq" && !n.args.is_empty() {
        // a faq's operand list reads nothing (`sites_of`)
        let mut m = ExpressionNode::clone(n);
        m.args.clear();
        return live_bare(l, &Expr::operator(m), v, dead);
    }
    let mut out = Ok(false);
    n.for_each_child(&mut |c: &Expr| {
        if matches!(out, Ok(false)) {
            out = live_bare(l, c, v, dead);
        }
    });
    out
}

/// Whether `e` reads `v` bare anywhere (an `index` of it is not a bare read).
fn reads_bare(e: &Expr, v: &str) -> bool {
    match e {
        Expr::Variable(n) => n == v,
        Expr::Operator(n) => {
            if n.op == "index" && matches!(n.args.first(), Some(Expr::Variable(_))) {
                return n.args[1..].iter().any(|a| reads_bare(a, v));
            }
            let mut hit = false;
            n.for_each_child(&mut |c: &Expr| hit = hit || reads_bare(c, v));
            hit
        }
        _ => false,
    }
}

/// The refusal of a whole array `v` bound inside a faq body to parameter `p`
/// of `d`, which `d`'s body never reads ([`dead_bare_binding`]).
pub(crate) fn dead_binding_message(v: &str, d: &str, p: &str) -> String {
    format!(
        "whole-array reference to `{v}` inside a faq body, bound to parameter `{p}` of \
         `{d}`, which its body never reads: a faq body reads an array through `index` \
         (esm-spec §4.3.1; EarthSciAST's evaluator refuses the same read as \
         `faq_bare_array_operand`). Bind `{p}` to the array at the cell, or drop the \
         parameter"
    )
}

// ── array definitions ───────────────────────────────────────────────────────

/// A binding shape: per array parameter its extents (`[6, 4]`), per
/// structural one its literal (`#6`, `#lat`), in parameter order, as text.
pub(crate) type ShapeKey = Vec<(String, String)>;

pub(crate) fn key_text(sk: &ShapeKey) -> String {
    sk.iter()
        .map(|(p, v)| format!("{p}={v}"))
        .collect::<Vec<_>>()
        .join(";")
}

impl RefLayer {
    pub(crate) fn expr_shape(&self, e: &Expr, ctx: &Ctx) -> R<Vec<i64>> {
        match e {
            Expr::Variable(v) => Ok(ctx.shapes.get(v).cloned().unwrap_or_default()),
            Expr::Operator(n) if REF_OPS.contains(&n.op.as_str()) => {
                let d = self.def(n.name.as_deref().unwrap_or(""))?;
                if d.rank == 0 {
                    return Ok(vec![]);
                }
                Ok(self
                    .ref_extents(&d, n.bindings.as_ref().unwrap_or(&HashMap::new()), ctx)?
                    .0)
            }
            Expr::Operator(n) if n.op == "faq" || n.op == "makearray" => {
                Ok(body_extents(n, ctx)?.0)
            }
            Expr::Operator(n) if n.op == "const" => {
                let v = serde_json::to_value(n.value.as_ref()).unwrap_or(Value::Null);
                let mut dims = vec![];
                let mut x = &v;
                while let Value::Array(a) = x {
                    dims.push(a.len() as i64);
                    match a.first() {
                        Some(y) => x = y,
                        None => break,
                    }
                }
                Ok(dims)
            }
            Expr::Operator(n) if n.op == "index" => Ok(vec![]),
            Expr::Operator(n) => {
                for c in &n.args {
                    let s = self.expr_shape(c, ctx)?;
                    if !s.is_empty() {
                        return Ok(s);
                    }
                }
                Ok(vec![])
            }
            _ => Ok(vec![]),
        }
    }

    pub(crate) fn shapekey(
        &self,
        d: &DefInfo,
        b: &HashMap<String, Expr>,
        ctx: &Ctx,
    ) -> R<ShapeKey> {
        let mut key = Vec::new();
        for p in &d.params {
            if d.structural.contains(p) {
                let a = b
                    .get(p)
                    .ok_or_else(|| BandError(format!("`{}` does not bind `{p}`", d.name)))?;
                let lit = structural_literal(a).ok_or_else(|| {
                    BandError(format!(
                        "operator `{}`: parameter `{p}` fills a structural field and must be \
                         bound to an integer or a name, not {}",
                        d.name,
                        skey(a)
                    ))
                })?;
                key.push((p.clone(), format!("#{lit}")));
            } else if d.array.contains(p) {
                let a = b
                    .get(p)
                    .ok_or_else(|| BandError(format!("`{}` does not bind `{p}`", d.name)))?;
                key.push((p.clone(), format!("{:?}", self.expr_shape(a, ctx)?)));
            }
        }
        Ok(key)
    }

    pub(crate) fn def_ctx(&self, sk: &ShapeKey) -> Ctx {
        let mut shapes = HashMap::new();
        for (p, v) in sk.iter().filter(|(_, v)| !v.starts_with('#')) {
            let dims: Vec<i64> = v
                .trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect();
            if !dims.is_empty() {
                shapes.insert(p.clone(), dims);
            }
        }
        // the layer itself (operator_refs.jl `_def_ctx`): a body that is a
        // reference to another array definition (an alias such as
        // `column_cell_center(ze) = nonuniform_cell_center(xe = ze)`) reads
        // that definition's extents and bands through it
        Ctx {
            index_sets: self.index_sets.clone(),
            shapes,
            refs: current_layer().filter(|l| std::ptr::eq(l.as_ref(), self)),
            ..Default::default()
        }
    }

    pub(crate) fn ref_extents(
        &self,
        d: &DefInfo,
        b: &HashMap<String, Expr>,
        ctx: &Ctx,
    ) -> R<(Vec<i64>, Vec<i64>)> {
        let sk = self.shapekey(d, b, ctx)?;
        let key = format!("{}\0{}", d.name, key_text(&sk));
        if let Some(x) = self.st.borrow().extents.get(&key) {
            return Ok(x.clone());
        }
        let body = specialized(d, &sk)?;
        let Expr::Operator(n) = &body else {
            return Err(BandError(format!(
                "`{}`: an array definition's body is a leaf",
                d.name
            )));
        };
        let x = body_extents(n, &self.def_ctx(&sk))?;
        self.st.borrow_mut().extents.insert(key, x.clone());
        Ok(x)
    }

    /// The bands of array definition `d`'s body w.r.t. its parameter `p` at
    /// binding shape `sk`, generic in d's parameter names (memoized).
    pub(crate) fn def_bands(
        &self,
        d: &DefInfo,
        sk: &ShapeKey,
        p: &str,
        co: bool,
    ) -> R<Rc<Vec<Band>>> {
        let key = format!("{}\0{}\0{}\0{}", d.name, key_text(sk), p, co);
        if let Some(x) = self.st.borrow().defbands.get(&key) {
            return Ok(x.clone());
        }
        // a scalar definition has bands only w.r.t. an array parameter (its
        // sites, §3.6); a value parameter's derivative is `D.d_p`
        if d.rank == 0 && !d.array.contains(p) {
            return Err(BandError(format!("`{}` is a scalar definition", d.name)));
        }
        let mut ctx = self.def_ctx(sk);
        let me = current_layer();
        ctx.refs = me.clone();
        let body = specialized(d, sk)?;
        let body = crate::elementwise::cells_of_body(&body, &ctx, &d.name)?;
        let Expr::Operator(n) = &body else {
            return Err(BandError(format!(
                "`{}`: an array definition's body is a leaf",
                d.name
            )));
        };
        let ext = if d.rank == 0 {
            Vec::new()
        } else {
            body_extents(n, &ctx)?.0
        };
        // D's value parameters index like names here: at a use, where they are
        // bound, a column that still reads a value is made one-hot. What is
        // memoized never depends on where it was reached from
        // (operator_refs.jl `_with_index_params`)
        let ip = Some(d.value.clone());
        let raw = crate::reductions::with_index_params(ip, || ref_bands(&body, p, &ctx, &ext, co))?;
        let bs: Vec<Band> = merge_bands(raw).iter().map(normalize_band).collect();
        let mut out = Vec::new();
        for (k, mut b) in bs.into_iter().enumerate() {
            if co {
                b.coef = self.generic_coef(d, sk, p, k + 1, &b)?;
            }
            out.push(b);
        }
        let out = Rc::new(out);
        self.st.borrow_mut().defbands.insert(key, out.clone());
        Ok(out)
    }

    fn generic_coef(&self, d: &DefInfo, sk: &ShapeKey, p: &str, k: usize, b: &Band) -> R<Expr> {
        let c = &b.coef;
        let mut names: HashSet<String> = b
            .ridx
            .iter()
            .filter_map(|r| match r {
                RIdx::Name(n) => Some(n.clone()),
                _ => None,
            })
            .collect();
        names.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
        let fv = sorted(free_vars(c));
        for n in &fv {
            if !names.contains(n) && !d.params.contains(n) {
                return Err(BandError(format!(
                    "a band coefficient of `{}` reads `{n}`, which is neither a parameter nor \
                     an index of the band",
                    d.name
                )));
            }
        }
        if leafy(c) {
            return Ok(c.clone());
        }
        let extra: Vec<String> = fv.into_iter().filter(|n| names.contains(n)).collect();
        let letter = if d.rank == 0 { "s" } else { "b" };
        let name = format!("{}.d_{}.{letter}{}@{}", d.name, p, k, shape_tag(sk));
        let mut params = used_params(c, &d.params);
        params.extend(extra);
        self.register_derived(
            &name,
            params.clone(),
            c.clone(),
            &format!("band {k} of ∂{}/∂{p}", d.name),
        )?;
        Ok(self.ref_expr(&name, &params))
    }
}

/// The names among a symbolic range's bounds (a parameter as a bound,
/// `[1, "n"]`); its integer bounds are not names.
fn bound_names(r: &RangeSpec) -> Vec<String> {
    match serde_json::to_value(r) {
        Ok(Value::Array(bounds)) => bounds
            .into_iter()
            .filter_map(|b| match b {
                Value::String(s) => Some(s),
                _ => None,
            })
            .collect(),
        _ => vec![],
    }
}

/// The literal a structural parameter is bound to: an integer (an integral
/// number) or a name (an index-set name, an axis name).
pub(crate) fn structural_literal(e: &Expr) -> Option<String> {
    match e {
        Expr::Integer(i) => Some(i.to_string()),
        Expr::Number(x) if x.fract() == 0.0 && x.abs() < 9.0e15 => Some((*x as i64).to_string()),
        Expr::Variable(v) => Some(v.clone()),
        _ => None,
    }
}

/// The body of `d` at shape key `sk`: its structural parameters replaced by
/// their literals everywhere they occur (a variable leaf, a scalar field, a
/// range bound or `from`, a region bound), so the analysis reads its ranges
/// and regions as numbers (operator_refs.jl `_specialized`). The definition
/// itself is unchanged. The substitution is made on the wire form, where
/// each of those is a string equal to the parameter's name; a closed body
/// binds no loop symbol of a parameter's name.
pub(crate) fn specialized(d: &DefInfo, sk: &ShapeKey) -> R<Expr> {
    let lits: HashMap<&str, Value> = sk
        .iter()
        .filter_map(|(p, v)| {
            let lit = v.strip_prefix('#')?;
            Some((
                p.as_str(),
                lit.parse::<i64>()
                    .map(Value::from)
                    .unwrap_or_else(|_| Value::from(lit)),
            ))
        })
        .collect();
    if lits.is_empty() {
        return Ok(d.body.clone());
    }
    fn walk(x: &mut Value, lits: &HashMap<&str, Value>) {
        match x {
            Value::String(s) => {
                if let Some(v) = lits.get(s.as_str()) {
                    *x = v.clone();
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|y| walk(y, lits)),
            Value::Object(m) => {
                for (k, y) in m.iter_mut() {
                    // an op, a referenced definition's name, a binding's
                    // parameter (a key) and a loop symbol are never a read
                    if !matches!(k.as_str(), "op" | "name" | "output_idx") {
                        walk(y, lits);
                    }
                }
            }
            _ => {}
        }
    }
    let mut v = serde_json::to_value(&d.body)
        .map_err(|e| BandError(format!("`{}`: its body does not serialize: {e}", d.name)))?;
    walk(&mut v, &lits);
    serde_json::from_value(v).map_err(|e| {
        BandError(format!(
            "`{}`: its body specialized to its structural literals has no typed form: {e}",
            d.name
        ))
    })
}

/// The extents and origins of an array body: a faq's output ranges, a
/// makearray's region positions (origin 1).
fn body_extents(n: &ExpressionNode, ctx: &Ctx) -> R<(Vec<i64>, Vec<i64>)> {
    match n.op.as_str() {
        "faq" => {
            let empty = HashMap::new();
            let ranges = n.ranges.as_ref().unwrap_or(&empty);
            let mut ext = vec![];
            let mut org = vec![];
            let oidx = n.output_idx.clone().unwrap_or_default();
            for (x, single) in oidx.iter().zip(crate::bands::singleton_dims(&oidx)?) {
                if single {
                    // a singleton `1` entry: extent one, origin 1
                    ext.push(1);
                    org.push(1);
                    continue;
                }
                let r = ranges.get(x).ok_or_else(|| {
                    BandError(format!(
                        "an array definition's output index `{x}` has no range"
                    ))
                })?;
                let (lo, hi) = range_of(r, ctx)?;
                ext.push(hi - lo + 1);
                org.push(lo);
            }
            Ok((ext, org))
        }
        "makearray" => {
            let regions = n
                .regions
                .as_ref()
                .ok_or_else(|| BandError("makearray without regions".into()))?;
            let k = regions.first().map(|r| r.len()).unwrap_or(0);
            let mut hi = vec![0; k];
            for reg in regions {
                for (j, r) in reg.iter().enumerate() {
                    hi[j] = hi[j].max(region_bounds(r)?.1);
                }
            }
            Ok((hi, vec![1; k]))
        }
        _ if ref_node(&Expr::operator(n.clone())).is_some() && ctx.refs.is_some() => {
            // a body that is itself a reference to an array definition: that
            // definition's extents at the reference's bindings
            let l = ctx.refs.clone().unwrap();
            let d2 = l.def(n.name.as_deref().unwrap_or(""))?;
            if d2.rank == 0 {
                return Err(BandError(
                    "an array definition's body is a scalar reference".into(),
                ));
            }
            let empty = HashMap::new();
            l.ref_extents(&d2, n.bindings.as_ref().unwrap_or(&empty), ctx)
        }
        o => Err(BandError(format!(
            "an array definition's body is a `{o}`, not a faq or makearray"
        ))),
    }
}

// ── uses of array definitions ──────────────────────────────────────────────

pub(crate) struct Placeholder {
    pub(crate) name: String,
    pub(crate) r: Expr,
    pub(crate) ext: Vec<i64>,
    pub(crate) org: Vec<i64>,
    /// the scope dimensions' index names (operator_refs.jl `_Pseudo`)
    pub(crate) scope: Vec<String>,
}

impl Placeholder {
    /// `ctx` with this placeholder's extents and origins declared.
    /// (a scalar reference with no scope dimension stays undeclared: a scalar)
    pub(crate) fn declare(&self, ctx: &mut Ctx) {
        if self.ext.is_empty() {
            return;
        }
        ctx.shapes.insert(self.name.clone(), self.ext.clone());
        ctx.origins.insert(self.name.clone(), self.org.clone());
    }

    /// What a subscript of the reference itself (not of a scope dimension)
    /// counts more by index value than by position, per dimension: a
    /// reference is read by position (esm-spec §4.3.3), its placeholder by
    /// index value.
    fn own_shift(&self) -> impl Iterator<Item = i64> + '_ {
        self.org[self.scope.len()..].iter().map(|o| o - 1)
    }

    /// A band of the reference's value with the scope dimensions put first:
    /// rows over their ranges, named by the scope indices.
    pub(crate) fn with_scope(&self, mut b: Band) -> Band {
        if self.scope.is_empty() {
            return b;
        }
        let m = self.scope.len();
        let mut rows: Vec<(i64, i64)> = (0..m)
            .map(|d| (self.org[d], self.org[d] + self.ext[d] - 1))
            .collect();
        rows.extend(b.rows);
        let mut ridx: Vec<RIdx> = self.scope.iter().map(|n| RIdx::Name(n.clone())).collect();
        ridx.extend(b.ridx);
        b.rows = rows;
        b.ridx = ridx;
        b
    }
}

/// A band whose column reads a value at the use (a definition's parameter
/// bound to data) made one-hot.
pub(crate) fn one_hot_band(mut b: Band, v: &str, ctx: &Ctx) -> R<Band> {
    let (cidx, coef, contracted) = crate::reductions::one_hot(
        std::mem::take(&mut b.cidx),
        b.coef.clone(),
        std::mem::take(&mut b.contracted),
        &b.ridx,
        v,
        ctx,
    )?;
    b.cidx = cidx;
    b.coef = coef;
    b.contracted = contracted;
    Ok(b)
}

/// `b` with every placeholder read back as its reference: a read
/// `index(placeholder, a…, i…)` is the reference with its scope indices
/// bound to `a…`, read at `i…` (itself without own dimensions).
pub(crate) fn restore_band(mut b: Band, ps: &[Placeholder]) -> R<Band> {
    let m: HashMap<&str, &Placeholder> = ps.iter().map(|p| (p.name.as_str(), p)).collect();
    b.cidx = b
        .cidx
        .iter()
        .map(|c| restore_expr(c, &m))
        .collect::<R<_>>()?;
    b.coef = restore_expr(&b.coef, &m)?;
    b.guard = match &b.guard {
        Some(g) => Some(restore_expr(g, &m)?),
        None => None,
    };
    Ok(b)
}

fn restore_expr(e: &Expr, ps: &HashMap<&str, &Placeholder>) -> R<Expr> {
    match e {
        Expr::Variable(v) => match ps.get(v.as_str()) {
            None => Ok(e.clone()),
            Some(p) if p.scope.is_empty() => Ok(p.r.clone()),
            Some(_) => Err(BandError(
                "a placeholder with scope dimensions read whole".into(),
            )),
        },
        Expr::Operator(n) => {
            if n.op == "index" {
                if let Some(Expr::Variable(v)) = n.args.first() {
                    if let Some(p) = ps.get(v.as_str()) {
                        let a: Vec<Expr> = n.args[1..]
                            .iter()
                            .map(|x| restore_expr(x, ps))
                            .collect::<R<_>>()?;
                        let m = p.scope.len();
                        let sub: HashMap<String, Expr> =
                            (0..m).map(|d| (p.scope[d].clone(), a[d].clone())).collect();
                        let r = if sub.is_empty() {
                            p.r.clone()
                        } else {
                            bind(&p.r, &sub)
                        };
                        let own: Vec<Expr> = a[m..]
                            .iter()
                            .zip(p.own_shift())
                            .map(|(x, d)| add(vec![x.clone(), Expr::Integer(-d)]))
                            .collect();
                        return Ok(if own.is_empty() {
                            r
                        } else {
                            let mut args = vec![r];
                            args.extend(own);
                            op("index", args)
                        });
                    }
                }
            }
            let mut err = None;
            let out = map_expr_children(e, &mut |c: &Expr| match restore_expr(c, ps) {
                Ok(x) => x,
                Err(er) => {
                    err.get_or_insert(er);
                    c.clone()
                }
            });
            match err {
                Some(e) => Err(e),
                None => Ok(out),
            }
        }
        _ => Ok(e.clone()),
    }
}

type Scope = Vec<(String, Option<RangeSpec>)>;
type Found = IndexMap<String, (Expr, String, Scope)>;

/// `e` with every reference read as an intermediate replaced by a
/// placeholder (operator_refs.jl `_abstract_refs`): array-valued ones, and a
/// scalar one that binds an array parameter to an argument reading `v`. So
/// is a `makearray` written in place that is read at a cell
/// ([`makearray_read`]). A placeholder's cells are its scope dimensions (the
/// indices bound around it that its bindings read, in the order they are
/// bound), then its own, read by index value ([`Placeholder::own_shift`]).
pub(crate) fn abstract_refs(
    l: &RefLayer,
    e: &Expr,
    ctx: &Ctx,
    v: Option<&str>,
    scope: &[(String, Option<RangeSpec>)],
) -> R<(Expr, Vec<Placeholder>)> {
    let mut found: Found = IndexMap::new();
    let out = abstract_walk(l, e, &mut found, &scope.to_vec(), v)?;
    let mut ps = Vec::new();
    for (_, (r, name, sc)) in found {
        let Some(n) = ref_node(&r) else {
            let Expr::Operator(m) = &r else {
                unreachable!("a placeholder stands for an operator node")
            };
            let (ext, org) = body_extents(m, ctx)?;
            ps.push(Placeholder {
                name,
                r,
                ext,
                org,
                scope: Vec::new(),
            });
            continue;
        };
        let d = l.def(n.name.as_deref().unwrap_or(""))?;
        let (ext, org) = if d.rank > 0 {
            l.ref_extents(&d, n.bindings.as_ref().unwrap_or(&HashMap::new()), ctx)?
        } else {
            (Vec::new(), Vec::new())
        };
        let (mut sext, mut sorg) = (Vec::new(), Vec::new());
        for (nm, spec) in &sc {
            let (lo, hi) = scope_range(spec.as_ref(), nm, &d.name, ctx)?;
            sext.push(hi - lo + 1);
            sorg.push(lo);
        }
        sext.extend(ext);
        sorg.extend(org);
        let scope = sc.into_iter().map(|(n, _)| n).collect();
        ps.push(Placeholder {
            name,
            r,
            ext: sext,
            org: sorg,
            scope,
        });
    }
    let out = if ps.iter().any(|p| p.own_shift().any(|d| d != 0)) {
        by_value(&out, &ps.iter().map(|p| (p.name.as_str(), p)).collect())
    } else {
        out
    };
    Ok((out, ps))
}

/// `e` with the reads of placeholders by position made reads by index value.
fn by_value(e: &Expr, ps: &HashMap<&str, &Placeholder>) -> Expr {
    let Expr::Operator(n) = e else {
        return e.clone();
    };
    let mut n = n.map_children(&mut |c: &Expr| by_value(c, ps));
    if n.op == "index" {
        if let Some(Expr::Variable(v)) = n.args.first() {
            if let Some(p) = ps.get(v.as_str()) {
                let own = n.args.iter_mut().skip(1 + p.scope.len());
                for (x, d) in own.zip(p.own_shift()) {
                    *x = add(vec![x.clone(), Expr::Integer(d)]);
                }
            }
        }
    }
    Expr::operator(n)
}

/// The static `[lo, hi]` of a scope index's range.
fn scope_range(spec: Option<&RangeSpec>, nm: &str, dname: &str, ctx: &Ctx) -> R<(i64, i64)> {
    match spec {
        Some(r @ (RangeSpec::Interval(_) | RangeSpec::IndexSetRef { .. })) => {
            crate::bands::range_of(r, ctx)
        }
        _ => Err(BandError(format!(
            "operator reference to `{dname}` binds an argument that reads the index `{nm}` \
             bound around it, whose range is not a static interval or index set; not supported"
        ))),
    }
}

fn reads_through_array(d: &DefInfo, b: &HashMap<String, Expr>, v: Option<&str>) -> bool {
    let Some(v) = v else { return false };
    d.params
        .iter()
        .any(|p| d.array.contains(p) && b.get(p).is_some_and(|x| free_vars(x).contains(v)))
}

/// Whether `n`, an `index`, reads a `makearray` at a cell: a definition's body
/// may read one it writes in place (the element of an array expression,
/// esm-spec §9.6.11). One that reads an index bound around it is not read this
/// way. Even a read independent of `v` can survive in a partial.
fn makearray_read(n: &ExpressionNode, scope: &Scope, v: Option<&str>) -> bool {
    let (Some(m @ Expr::Operator(x)), Some(_)) = (n.args.first(), v) else {
        return false;
    };
    x.op == "makearray" && {
        let fv = free_vars(m);
        !scope.iter().any(|(x, _)| fv.contains(x))
    }
}

fn placeholder_of(r: &Expr, found: &mut Found, scope: &Scope) -> (String, Vec<String>) {
    let fv = free_vars(r);
    let sc: Scope = scope
        .iter()
        .filter(|(n, _)| fv.contains(n))
        .cloned()
        .collect();
    let key = format!(
        "{}\0{}",
        skey(r),
        sc.iter()
            .map(|(n, s)| format!(
                "{n}={}",
                s.as_ref().map(|x| format!("{x:?}")).unwrap_or_default()
            ))
            .collect::<Vec<_>>()
            .join(",")
    );
    let len = found.len();
    let ent = found
        .entry(key)
        .or_insert_with(|| (r.clone(), format!("§ref{}", len + 1), sc));
    (
        ent.1.clone(),
        ent.2.iter().map(|(n, _)| n.clone()).collect(),
    )
}

fn abstract_walk(
    l: &RefLayer,
    e: &Expr,
    found: &mut Found,
    scope: &Scope,
    v: Option<&str>,
) -> R<Expr> {
    let Expr::Operator(n) = e else {
        return Ok(e.clone());
    };
    // `index(ref, i…)` of an array-valued reference: its own indices follow
    // its scope dimensions
    if n.op == "index" {
        if let Some(r @ Expr::Operator(rn)) = n.args.first() {
            if makearray_read(n, scope, v)
                || (REF_OPS.contains(&rn.op.as_str())
                    && l.def(rn.name.as_deref().unwrap_or(""))?.rank > 0)
            {
                let own: Vec<Expr> = n.args[1..]
                    .iter()
                    .map(|x| abstract_walk(l, x, found, scope, v))
                    .collect::<R<_>>()?;
                let (name, sc) = placeholder_of(r, found, scope);
                let mut args = vec![Expr::Variable(name)];
                args.extend(sc.into_iter().map(Expr::Variable));
                args.extend(own);
                return Ok(op("index", args));
            }
        }
    }
    if REF_OPS.contains(&n.op.as_str()) {
        let d = l.def(n.name.as_deref().unwrap_or(""))?;
        let empty = HashMap::new();
        if d.rank > 0 || reads_through_array(&d, n.bindings.as_ref().unwrap_or(&empty), v) {
            let (name, sc) = placeholder_of(e, found, scope);
            if sc.is_empty() {
                return Ok(Expr::Variable(name));
            }
            if d.rank > 0 {
                return Err(BandError(format!(
                    "the array-valued operator reference `{}` binds an argument that reads an \
                     index bound around it ({}) and is read whole, not through `index`; not \
                     supported",
                    d.name,
                    sc.join(", ")
                )));
            }
            let mut args = vec![Expr::Variable(name)];
            args.extend(sc.into_iter().map(Expr::Variable));
            return Ok(op("index", args));
        }
    }
    let mut scope2 = scope.clone();
    if let (true, Some(rs)) = (n.op == "faq", n.ranges.as_ref()) {
        for bname in binders(n) {
            scope2.retain(|(x, _)| x != &bname);
            scope2.push((bname.clone(), rs.get(&bname).cloned()));
        }
    }
    let mut err = None;
    let out = map_expr_children(
        e,
        &mut |c: &Expr| match abstract_walk(l, c, found, &scope2, v) {
            Ok(x) => x,
            Err(er) => {
                err.get_or_insert(er);
                c.clone()
            }
        },
    );
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// The bands of an expression that may hold operator references: scalar
/// references through the derivative table's reference row, every array
/// reference read as an intermediate whose own bands are composed with the
/// expression's bands with respect to it. Not merged.
pub(crate) fn ref_bands(rhs: &Expr, v: &str, ctx: &Ctx, shape_u: &[i64], co: bool) -> R<Vec<Band>> {
    ref_bands_skip(rhs, v, ctx, shape_u, co, None)
}

/// [`ref_bands`] leaving out the references whose `skey` is in `skip` (read
/// with no scope dimensions): the use nodes of a product pass
/// (adjoint_refs.rs).
pub(crate) fn ref_bands_skip(
    rhs: &Expr,
    v: &str,
    ctx: &Ctx,
    shape_u: &[i64],
    co: bool,
    skip: Option<&HashSet<String>>,
) -> R<Vec<Band>> {
    let Some(l) = ctx.refs.clone() else {
        return bands_in(rhs, v, ctx, shape_u, co);
    };
    with_layer(&Some(l.clone()), || {
        let (rhs2, ps) = abstract_refs(&l, rhs, ctx, Some(v), &[])?;
        if ps.is_empty() {
            return bands_in(rhs, v, ctx, shape_u, co);
        }
        let mut ctx2 = ctx.clone();
        for p in &ps {
            p.declare(&mut ctx2);
        }
        let fv = earthsci_ast::free_variables(&rhs2);
        let mut out = Vec::new();
        if fv.contains(v) {
            out.extend(bands_in(&rhs2, v, &ctx2, shape_u, co)?);
        }
        for p in &ps {
            if !fv.contains(&p.name) || !earthsci_ast::free_variables(&p.r).contains(v) {
                continue;
            }
            // a use node of a product pass (§9.1) is a column of the row,
            // not composed into the columns its arguments read
            if skip.is_some_and(|sk| p.scope.is_empty() && sk.contains(&skey(&p.r))) {
                continue;
            }
            let inner = ref_value_bands(&l, &p.r, v, ctx, co)?;
            if inner.is_empty() {
                continue;
            }
            let inner: Vec<Band> = inner
                .into_iter()
                .map(|b| one_hot_band(p.with_scope(b), v, ctx))
                .collect::<R<_>>()?;
            let outer = bands_in(&rhs2, &p.name, &ctx2, shape_u, co)?;
            out.extend(compose(&outer, &inner, co)?);
        }
        // A derived scalar definition must be callable with the retained cell read.
        let lower = co
            && ps
                .iter()
                .any(|p| matches!(&p.r, Expr::Operator(x) if x.op == "makearray"));
        out.into_iter()
            .map(|b| {
                let mut b = restore_band(b, &ps)?;
                if lower {
                    b.coef = crate::inline::inline_observed_cached(
                        &b.coef,
                        &HashMap::new(),
                        &mut None,
                        &ctx.shapes,
                    )
                    .map_err(|e| BandError(e.0))?;
                }
                Ok(b)
            })
            .collect()
    })
}

pub(crate) fn ref_value_bands(
    l: &RefLayer,
    r: &Expr,
    v: &str,
    ctx: &Ctx,
    co: bool,
) -> R<Vec<Band>> {
    let Some(n) = ref_node(r) else {
        // a `makearray` read in place: its bands as an array expression
        let shape = l.expr_shape(r, ctx)?;
        return ref_bands(r, v, ctx, &shape, co);
    };
    let d = l.def(n.name.as_deref().unwrap_or(""))?;
    let empty = HashMap::new();
    let b = n.bindings.as_ref().unwrap_or(&empty);
    let sk = l.shapekey(&d, b, ctx)?;
    let mut out = Vec::new();
    for p in &d.params {
        let arg = b
            .get(p)
            .ok_or_else(|| BandError(format!("`{}` does not bind `{p}`", d.name)))?;
        if !earthsci_ast::free_variables(arg).contains(v) {
            continue;
        }
        let db = if d.rank == 0 && !d.array.contains(p) {
            // a value parameter of a scalar definition: `D.d_p`, one band
            let t = if co { l.dparam(&d, p)? } else { placeholder() };
            if co && is_zero(&t) {
                continue;
            }
            Rc::new(vec![Band {
                rows: vec![],
                ridx: vec![],
                cidx: vec![],
                coef: t,
                contracted: vec![],
                guard: None,
                join: None,
            }])
        } else {
            l.def_bands(&d, &sk, p, co)?
        };
        if db.is_empty() {
            continue;
        }
        let shape_p = if d.array.contains(p) {
            l.expr_shape(arg, ctx)?
        } else {
            vec![]
        };
        // outside the body D's value parameters are not in scope
        // (operator_refs.jl `_no_defmode`)
        let inner =
            crate::reductions::with_index_params(None, || ref_bands(arg, v, ctx, &shape_p, co))?;
        if inner.is_empty() {
            continue;
        }
        let bound: Vec<Band> = db
            .iter()
            .map(|x| bind_band(x, b, &d.params, &d.name))
            .collect::<R<_>>()?;
        out.extend(compose(&bound, &inner, co)?);
    }
    Ok(out)
}

fn bind_band(b: &Band, args: &HashMap<String, Expr>, params: &[String], dname: &str) -> R<Band> {
    let mut argnames = HashSet::new();
    for x in args.values() {
        argnames.extend(free_vars(x));
    }
    let mut own: Vec<String> = b
        .ridx
        .iter()
        .filter_map(|r| match r {
            RIdx::Name(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    own.extend(b.contracted.iter().map(|(n, _, _)| n.clone()));
    let mut taken: HashSet<String> = argnames.clone();
    taken.extend(own.iter().cloned());
    taken.extend(params.iter().cloned());
    let mut ren: HashMap<String, Expr> = HashMap::new();
    for n in &own {
        if argnames.contains(n) {
            let f = fresh(&mut taken, &format!("{n}_r"), "_r");
            ren.insert(n.clone(), Expr::Variable(f));
        }
    }
    let rn = |n: &String| match ren.get(n) {
        Some(Expr::Variable(f)) => f.clone(),
        _ => n.clone(),
    };
    let mut b = b.clone();
    if !ren.is_empty() {
        b.ridx = b
            .ridx
            .iter()
            .map(|r| match r {
                RIdx::Name(n) => RIdx::Name(rn(n)),
                f => f.clone(),
            })
            .collect();
        b.cidx = b.cidx.iter().map(|c| subst_names(c, &ren)).collect();
        b.coef = bind(&b.coef, &ren);
        b.contracted = b
            .contracted
            .iter()
            .map(|(n, lo, hi)| (rn(n), *lo, *hi))
            .collect();
        b.guard = b.guard.as_ref().map(|g| subst_names(g, &ren));
        let rm: HashMap<String, String> = ren
            .iter()
            .filter_map(|(k, v)| match v {
                Expr::Variable(f) => Some((k.clone(), f.clone())),
                _ => None,
            })
            .collect();
        b.join = b.join.as_ref().map(|j| j.renamed(&rm));
    }
    b.cidx = b.cidx.iter().map(|c| subst_names(c, args)).collect();
    b.coef = bind(&b.coef, args);
    b.guard = b.guard.as_ref().map(|g| subst_names(g, args));
    // a join clause names the definition's parameters (envelope factors, key
    // columns) as strings: each is the variable its argument binds (§3.5)
    if let Some(j) = &b.join {
        let text = crate::helpers::stable_json(&serde_json::Value::Array(j.clauses.clone()));
        let mut jm = HashMap::new();
        let mut keys: Vec<&String> = args.keys().collect();
        keys.sort_unstable();
        for p in keys {
            match &args[p] {
                Expr::Variable(v) => {
                    jm.insert(p.clone(), v.clone());
                }
                _ if text.contains(&format!("\"{p}\"")) => {
                    return Err(BandError(format!(
                        "a join of `{dname}` names parameter `{p}`, bound to an expression: a join reads variables only"
                    )))
                }
                _ => {}
            }
        }
        b.join = Some(j.renamed(&jm));
    }
    Ok(b)
}

fn int_lit(e: &Expr) -> Option<i64> {
    match e {
        Expr::Integer(i) => Some(*i),
        Expr::Number(f) if f.fract() == 0.0 => Some(*f as i64),
        _ => None,
    }
}

/// The chain rule through an intermediate array `W`: `outer` are bands
/// w.r.t. `W` (columns: cells of `W`), `inner` the bands of `W` (rows: cells
/// of `W`); see operator_refs.jl `_compose`.
/// Whether `e` is an `ifelse` with a literal-zero branch: a guard.
pub(crate) fn is_guard(e: &Expr) -> bool {
    matches!(e, Expr::Operator(n) if n.op == "ifelse" && n.args.len() == 3
        && (is_zero(&n.args[1]) || is_zero(&n.args[2])))
}

/// Whether `e` holds a guard that `guarded_mul` keeps outside a product with
/// it: `e` is a guard, a sum, difference, negation or product with such a
/// term or factor, a quotient with such a numerator, or an `ifelse` with
/// such a branch.
pub(crate) fn holds_guard(e: &Expr) -> bool {
    if is_guard(e) {
        return true;
    }
    let Expr::Operator(n) = e else { return false };
    match n.op.as_str() {
        "+" | "-" | "*" => n.args.iter().any(holds_guard),
        "neg" => holds_guard(&n.args[0]),
        "/" => n.args.len() == 2 && holds_guard(&n.args[0]),
        "ifelse" => n.args.len() == 3 && (holds_guard(&n.args[1]) || holds_guard(&n.args[2])),
        _ => false,
    }
}

/// `outer · inner`, with every guard of `outer` (an `ifelse` with a
/// literal-zero branch) kept outside the product: `ifelse(c, a, 0) · y` is
/// `ifelse(c, a · y, 0)`. A guard that is `outer` itself, an `ifelse` a
/// branch of which holds a guard, or the first guard factor of a product
/// takes the whole product into its branches; otherwise the product is taken
/// into each term of a sum or difference, into a negation, into a quotient's
/// numerator and into the first factor of a product that holds a guard, each
/// guarded the same way in turn. The guard of a definition (`ifelse(s > 0,
/// …/s, …)`, `ifelse(h > h₀, a/h, 0) + ifelse(h > h₀, b/h, 0)`) then also
/// guards its composed derivative where the inner derivative `y` is not
/// finite (spec §4.5, the composition, step 3).
///
/// `inner` is cloned once per guarded term, so the coefficient grows by one
/// copy of `inner` per guard of `outer` (never with the nesting depth: a sum
/// of sums puts one product at each leaf). In the named steps (`steps.rs`,
/// `second_order.rs`) `inner` is a read of the inner band's named
/// intermediate (`index(_du_div_1, i)`), a few nodes; an emitted coefficient
/// that repeats a larger `inner` (an operator reference's argument band) is
/// shared again by the emitted block's CSE templates and the evaluation
/// model's hoisted observed.
pub(crate) fn guarded_mul(outer: &Expr, inner: Expr) -> Expr {
    let Expr::Operator(n) = outer else {
        return mul(vec![outer.clone(), inner]);
    };
    if is_guard(outer) || (n.op == "ifelse" && holds_guard(outer)) {
        return op(
            "ifelse",
            vec![
                n.args[0].clone(),
                guarded_mul(&n.args[1], inner.clone()),
                guarded_mul(&n.args[2], inner),
            ],
        );
    }
    if !holds_guard(outer) {
        return mul(vec![outer.clone(), inner]);
    }
    match n.op.as_str() {
        "*" => {
            if let Some(k) = n.args.iter().position(is_guard) {
                let Expr::Operator(g) = &n.args[k] else {
                    unreachable!("a guard is an operator")
                };
                let branch = |x: &Expr| {
                    let mut f: Vec<Expr> = n.args[..k].to_vec();
                    f.push(x.clone());
                    f.extend(n.args[k + 1..].iter().cloned());
                    guarded_mul(&mul(f), inner.clone())
                };
                return op(
                    "ifelse",
                    vec![g.args[0].clone(), branch(&g.args[1]), branch(&g.args[2])],
                );
            }
            let k = n
                .args
                .iter()
                .position(holds_guard)
                .expect("a factor holds the guard");
            let mut f: Vec<Expr> = n.args[..k].to_vec();
            f.push(guarded_mul(&n.args[k], inner));
            f.extend(n.args[k + 1..].iter().cloned());
            mul(f)
        }
        "/" => op("/", vec![guarded_mul(&n.args[0], inner), n.args[1].clone()]),
        // `+`, `-` (either arity), `neg`
        _ => op(
            &n.op,
            n.args
                .iter()
                .map(|a| guarded_mul(a, inner.clone()))
                .collect(),
        ),
    }
}

pub(crate) fn compose(outer: &[Band], inner: &[Band], co: bool) -> R<Vec<Band>> {
    let mut out = Vec::new();
    for o in outer {
        for b in inner {
            if o.cidx.len() != b.ridx.len() {
                return Err(BandError(format!(
                    "composing through an intermediate array: a read of rank {} of an array of rank {}",
                    o.cidx.len(),
                    b.ridx.len()
                )));
            }
            let mut taken: HashSet<String> = HashSet::new();
            for r in &o.ridx {
                if let RIdx::Name(n) = r {
                    taken.insert(n.clone());
                }
            }
            taken.extend(o.contracted.iter().map(|(n, _, _)| n.clone()));
            for c in &o.cidx {
                taken.extend(free_vars(c));
            }
            all_names(&o.coef, &mut taken);
            let mut sigma: HashMap<String, Expr> = HashMap::new();
            let mut bcon = Vec::new();
            for (n, lo, hi) in &b.contracted {
                let f = if taken.contains(n) {
                    fresh(&mut taken, &format!("{n}_c"), "_c")
                } else {
                    taken.insert(n.clone());
                    n.clone()
                };
                if f != *n {
                    sigma.insert(n.clone(), Expr::Variable(f.clone()));
                }
                bcon.push((f, *lo, *hi));
            }
            let mut conds = Vec::new();
            let mut dead = false;
            let jnames = crate::bands::join_names(b);
            let mut tie = Vec::new();
            // the bare names joined row names have landed on: a second joined
            // row name read at the same bare name (`w[i, i]`) is tied to it,
            // so every name the join binds stays distinct
            let mut landed: HashSet<String> = HashSet::new();
            for (d, r) in b.ridx.iter().enumerate() {
                let (lo, hi) = b.rows[d];
                if let RIdx::Name(n) = r {
                    let bare = match &o.cidx[d] {
                        Expr::Variable(x) => Some(x.clone()),
                        _ => None,
                    };
                    if jnames.contains(n) && bare.as_ref().is_none_or(|x| landed.contains(x)) {
                        // a joined row name read at a non-bare index (or at a
                        // bare name another joined row name already reads)
                        // stays a name of the composite (the join reads it):
                        // contracted over its row range, tied to the index by
                        // an equality (§3.5)
                        let f = if taken.contains(n) {
                            fresh(&mut taken, &format!("{n}_c"), "_c")
                        } else {
                            taken.insert(n.clone());
                            n.clone()
                        };
                        sigma.insert(n.clone(), Expr::Variable(f.clone()));
                        bcon.push((f.clone(), lo, hi));
                        tie.push(op("==", vec![Expr::Variable(f), o.cidx[d].clone()]));
                    } else {
                        sigma.insert(n.clone(), o.cidx[d].clone());
                        if let (true, Some(x)) = (jnames.contains(n), bare) {
                            landed.insert(x);
                        }
                    }
                }
                for (cmp, bound) in [(">=", lo), ("<=", hi)] {
                    if let Some(x) = int_lit(&o.cidx[d]) {
                        let ok = if cmp == ">=" { x >= bound } else { x <= bound };
                        if !ok {
                            dead = true;
                        }
                        continue;
                    }
                    conds.push(op(cmp, vec![o.cidx[d].clone(), Expr::Integer(bound)]));
                }
                if dead {
                    break;
                }
            }
            if dead {
                continue;
            }
            let sub = |x: &Expr| subst_names(x, &sigma);
            // a join travels with the band it gates (§3.5): the inner's names
            // renamed as the composite reads them; a composite through two
            // joined sums carries both joins' clauses (`BandJoin::merged`)
            let mut jn = o.join.clone();
            if let Some(bj) = &b.join {
                let mut jm = HashMap::new();
                for n in bj.names() {
                    match sigma.get(&n) {
                        None => {}
                        Some(Expr::Variable(x)) => {
                            jm.insert(n.clone(), x.clone());
                        }
                        Some(x) => {
                            return Err(BandError(format!(
                                "a joined band composed at a non-bare index ({}) is not supported",
                                serde_json::to_string(&ser_expr(x)).unwrap_or_default()
                            )))
                        }
                    }
                }
                let names: Vec<String> = bj
                    .names()
                    .into_iter()
                    .map(|n| jm.get(&n).cloned().unwrap_or(n))
                    .collect();
                if names.iter().collect::<HashSet<_>>().len() != names.len() {
                    return Err(BandError(
                        "a joined band composed with two of its join's names on one name".into(),
                    ));
                }
                jn = BandJoin::merged(o.join.as_ref(), Some(&bj.renamed(&jm)))?;
            }
            let mut g = conj(o.guard.clone(), b.guard.as_ref().map(sub));
            if !conds.is_empty() {
                g = conj(g, conj_list(conds));
            }
            if !tie.is_empty() {
                g = conj(g, conj_list(tie));
            }
            let cidx: Vec<Expr> = b
                .cidx
                .iter()
                .map(|c| canon_lits(&simplify_jl(&sub(c))))
                .collect();
            let coef = if co {
                // The inner coefficient is any expression (an argument's
                // band, or a composed band `ref * argcoef`), not only a
                // generic leaf: substitute everywhere, bindings included.
                simp(&guarded_mul(&o.coef, sub(&b.coef)))
            } else {
                placeholder()
            };
            if co && is_zero(&coef) {
                continue;
            }
            let mut contracted = o.contracted.clone();
            contracted.extend(bcon);
            let mut names: Vec<String> = o
                .ridx
                .iter()
                .filter_map(|r| match r {
                    RIdx::Name(n) => Some(n.clone()),
                    _ => None,
                })
                .collect();
            let nr = names.len();
            names.extend(contracted.iter().map(|(n, _, _)| n.clone()));
            let mut bx: Vec<(i64, i64)> = o
                .ridx
                .iter()
                .zip(&o.rows)
                .filter(|(r, _)| matches!(r, RIdx::Name(_)))
                .map(|(_, x)| *x)
                .collect();
            bx.extend(contracted.iter().map(|(_, lo, hi)| (*lo, *hi)));
            let pieces = match &g {
                None => vec![(bx.clone(), None)],
                Some(g) => split_guard(g, &names, &bx),
            };
            for (cell, g2) in pieces {
                let mut rows = o.rows.clone();
                let mut j = 0;
                for (k, r) in o.ridx.iter().enumerate() {
                    if matches!(r, RIdx::Name(_)) {
                        rows[k] = cell[j];
                        j += 1;
                    }
                }
                let con: Vec<(String, i64, i64)> = contracted
                    .iter()
                    .enumerate()
                    .map(|(i, (n, _, _))| (n.clone(), cell[nr + i].0, cell[nr + i].1))
                    .collect();
                out.push(normalize_band(&Band {
                    rows,
                    ridx: o.ridx.clone(),
                    cidx: cidx.clone(),
                    coef: coef.clone(),
                    contracted: con,
                    guard: g2,
                    join: jn.clone(),
                }));
            }
        }
    }
    Ok(out)
}

/// Whether `e` is an array-valued reference (for `is_array_expr`): one to an
/// array definition, or an application of a scalar one that reads an array by
/// value, which is elementwise (esm-spec §9.6.11).
pub(crate) fn is_array_ref(e: &Expr, array: &dyn Fn(&Expr) -> bool) -> bool {
    let (Some(n), Some(l)) = (ref_node(e), current_layer()) else {
        return false;
    };
    l.def(n.name.as_deref().unwrap_or(""))
        .map(|d| d.rank > 0 || crate::inline::value_args(n, &d).into_iter().any(array))
        .unwrap_or(false)
}

/// The application `n` of a scalar definition read at a cell: each argument
/// read by value through `read`, each read only as an array kept whole. An
/// array read both ways is given both ways, to the definition's cellwise
/// variant ([`RefLayer::cellwise_def`]; esm-spec §9.6.11). `None` for an array
/// definition.
pub(crate) fn ref_at_cell(
    n: &ExpressionNode,
    ctx: &Ctx,
    read: &mut dyn FnMut(&Expr) -> R<Expr>,
) -> R<Option<Expr>> {
    let l = layer().map_err(|e| BandError(e.0))?;
    let d = l.def(n.name.as_deref().unwrap_or(""))?;
    if d.rank > 0 {
        return Ok(None);
    }
    let both: Vec<String> = d
        .params
        .iter()
        .filter(|p| d.value.contains(*p) && d.array.contains(*p) && !d.structural.contains(*p))
        .filter(|p| {
            let b = n.bindings.as_ref().and_then(|m| m.get(*p));
            b.is_some_and(|b| crate::bands::is_array_expr(b, ctx))
        })
        .cloned()
        .collect();
    l.at_element(n, &d, &both, &mut |p, b, value| {
        if value {
            read(b)
        } else if both.contains(p) {
            crate::elementwise::argument_cells(b, ctx, &d.name)
        } else {
            Ok(b.clone())
        }
    })
    .map(Some)
}

// ── closing a registry ──────────────────────────────────────────────────────
//
// A model's own `operators` bodies may read names of the model freely: the
// reference's site supplies them (esm-spec §9.6.4 rules 1–2). `flatten`
// closes them (rule 7): every body's free names (its own, and those of the
// definitions it references) become trailing parameters, sorted, and every
// reference binds each to its own name. The view of a single model is closed
// the same way (operator_refs.jl `_close_registry`), so every analysis meets
// closed bodies whatever the input. A flattened registry is closed already
// (a no-op).
//
// A callee's free name that a loop around the reference binds is that loop's
// index, not free in the caller. A free name that another loop of the body
// binds would be the new parameter under that loop too (§9.6.3 constraint 5),
// so the loop symbol is renamed first, as `flatten` does.

/// A definition name → the free names its references must bind.
pub(crate) type Closing = HashMap<String, Vec<String>>;

/// (closed registry, [`Closing`]; empty when nothing reads a name freely).
pub(crate) fn close_registry(
    raw: &IndexMap<String, Value>,
) -> R<(IndexMap<String, Value>, Closing)> {
    use earthsci_ast::operator_refs::Definition;
    let defs: IndexMap<&String, Definition> = raw
        .iter()
        .map(|(n, e)| (n, Definition::from_json(n, e)))
        .filter(|(_, d)| d.body.is_some() && !d.is_rule)
        .collect();
    fn fr(
        n: &str,
        defs: &IndexMap<&String, earthsci_ast::operator_refs::Definition>,
        stack: &mut Vec<String>,
        free: &mut HashMap<String, Vec<String>>,
    ) -> R<Vec<String>> {
        if let Some(hit) = free.get(n) {
            return Ok(hit.clone());
        }
        if stack.iter().any(|s| s == n) {
            return Err(BandError(format!("operator `{n}` references itself")));
        }
        let Some(d) = defs.get(&n.to_string()) else {
            return Ok(Vec::new());
        };
        let ps: HashSet<&str> = d.params.iter().map(String::as_str).collect();
        let mut acc: std::collections::BTreeSet<String> = d.free_names().iter().cloned().collect();
        stack.push(n.to_string());
        for c in d.callees() {
            fr(c, defs, stack, free)?;
        }
        stack.pop();
        if let Some(body) = &d.body {
            acc.extend(crate::loop_names::names_read(body, free));
            acc.retain(|x| !ps.contains(x.as_str()));
        }
        let out: Vec<String> = acc.into_iter().collect();
        free.insert(n.to_string(), out.clone());
        Ok(out)
    }
    let mut free = HashMap::new();
    let mut closing = HashMap::new();
    for n in defs.keys() {
        let c = fr(n, &defs, &mut Vec::new(), &mut free)?;
        if !c.is_empty() {
            closing.insert((*n).clone(), c);
        }
    }
    if closing.is_empty() {
        return Ok((raw.clone(), closing));
    }
    let mut out = IndexMap::new();
    for (n, e) in raw {
        let Some(d) = defs.get(n) else {
            out.insert(n.clone(), e.clone());
            continue;
        };
        let mut e = e.clone();
        let mut params: Vec<Value> = d.params.iter().map(|p| Value::from(p.as_str())).collect();
        let added = closing.get(n).map_or(&[][..], Vec::as_slice);
        params.extend(added.iter().map(|x| Value::from(x.as_str())));
        let body = d.body.as_ref().expect("a definition with a body");
        let closed = crate::loop_names::distinct_loops(
            &close_refs(body, &closing),
            &added.iter().cloned().collect(),
        )?;
        if let Value::Object(m) = &mut e {
            m.insert("params".into(), Value::Array(params));
            if closed != *body {
                m.insert(
                    "body".into(),
                    serde_json::to_value(&closed).expect("a body serializes"),
                );
            }
        }
        out.insert(n.clone(), e);
    }
    Ok((out, closing))
}

/// `e` with every reference binding its definition's closing names to
/// themselves (a binding already given is kept).
pub(crate) fn close_refs(e: &Expr, closing: &HashMap<String, Vec<String>>) -> Expr {
    let Expr::Operator(n) = e else {
        return e.clone();
    };
    let mut n2 = n.map_children(&mut |c| close_refs(c, closing));
    if REF_OPS.contains(&n2.op.as_str()) {
        if let Some(names) = n2.name.as_ref().and_then(|d| closing.get(d)) {
            let b = n2.bindings.get_or_insert_with(HashMap::new);
            for x in names {
                b.entry(x.clone())
                    .or_insert_with(|| Expr::Variable(x.clone()));
            }
        }
    }
    Expr::Operator(std::sync::Arc::new(n2))
}

// ── carrying definitions into derived documents ─────────────────────────────

pub(crate) fn raw_refs(x: &Value, acc: &mut Vec<(String, Option<Value>)>) {
    match x {
        Value::Object(m) => {
            if let (Some(Value::String(o)), Some(Value::String(name))) =
                (m.get("op"), m.get("name"))
            {
                if REF_OPS.contains(&o.as_str()) {
                    acc.push((name.clone(), m.get("bindings").cloned()));
                }
            }
            for v in m.values() {
                raw_refs(v, acc);
            }
        }
        Value::Array(a) => a.iter().for_each(|v| raw_refs(v, acc)),
        _ => {}
    }
}

impl RefLayer {
    fn reached(self: &Rc<Self>, refs: Vec<(String, Option<Value>)>) -> R<IndexSet<String>> {
        let mut seen = IndexSet::new();
        let mut work: std::collections::VecDeque<_> = refs.into();
        while let Some((name, _)) = work.pop_front() {
            if seen.contains(&name) {
                continue;
            }
            let d = with_layer(&Some(self.clone()), || self.def(&name))?;
            seen.insert(name);
            let mut inner = Vec::new();
            if let Some(body) = d.entry.get("body") {
                raw_refs(body, &mut inner);
            }
            work.extend(inner.into_iter().filter(|(n, _)| !seen.contains(n)));
        }
        Ok(seen)
    }

    fn block(&self, names: &IndexSet<String>) -> serde_json::Map<String, Value> {
        let mut out = serde_json::Map::new();
        for (n, e) in &self.registry {
            if names.contains(n) {
                out.insert(n.clone(), e.clone());
            }
        }
        let mut derived: Vec<&String> = names
            .iter()
            .filter(|n| !self.registry.contains_key(*n))
            .collect();
        derived.sort();
        let st = self.st.borrow();
        for n in derived {
            if let Some(d) = st.defs.get(n) {
                out.insert(n.clone(), d.entry.clone());
            }
        }
        out
    }
}

/// Give each top-level model of a derived document that holds an operator
/// reference the `operators` block of the definitions its references reach,
/// their loops clear of the arguments (`captures::separate_loops`).
pub(crate) fn operators_blocks(doc: &mut Value, l: &Option<Rc<RefLayer>>) -> R<()> {
    let Some(l) = l else { return Ok(()) };
    let key = if l.refop == "apply_operator" {
        "operators"
    } else {
        "expression_templates"
    };
    let Some(Value::Object(models)) = doc.get_mut("models") else {
        return Ok(());
    };
    for (_, m) in models.iter_mut() {
        let mut refs = Vec::new();
        raw_refs(m, &mut refs);
        if refs.is_empty() {
            continue;
        }
        let names = l.reached(refs)?;
        if let Value::Object(mm) = m {
            mm.insert(key.to_string(), Value::Object(l.block(&names)));
        }
    }
    crate::captures::separate_loops(doc, key);
    Ok(())
}

#[cfg(test)]
mod name_tests {
    use super::*;

    /// An inner band joined over its rows (a, b), read by an outer band at
    /// `w[i, i]`: the second joined row name is tied to `i`, so the join
    /// binds two distinct names.
    #[test]
    fn compose_ties_a_repeated_joined_name() {
        let v = |n: &str| Expr::Variable(n.into());
        let rng = serde_json::json!({"from": "x"});
        let inner = Band {
            rows: vec![(1, 3), (1, 3)],
            ridx: vec![RIdx::Name("a".into()), RIdx::Name("b".into())],
            cidx: vec![v("a")],
            coef: Expr::Integer(2),
            contracted: vec![],
            guard: None,
            join: Some(crate::bands::BandJoin {
                clauses: vec![serde_json::json!({"op": "==", "args": ["a", "b"]})],
                ranges: vec![("a".into(), rng.clone()), ("b".into(), rng)],
            }),
        };
        let outer = Band {
            rows: vec![(1, 3)],
            ridx: vec![RIdx::Name("i".into())],
            cidx: vec![v("i"), v("i")],
            coef: Expr::Integer(3),
            contracted: vec![],
            guard: None,
            join: None,
        };
        let out = compose(&[outer], &[inner], true).unwrap();
        assert_eq!(out.len(), 1);
        let names = out[0].join.as_ref().unwrap().names();
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), 2, "{names:?}");
        assert!(names.contains(&"i".to_string()));
        let g = serde_json::to_string(&ser_expr(out[0].guard.as_ref().unwrap())).unwrap();
        assert!(g.contains("=="), "{g}");
    }

    #[test]
    fn derived_names_parse() {
        assert_eq!(
            derived_name("M.rate.d_x"),
            Some(("M.rate".into(), "x".into(), None))
        );
        assert_eq!(
            derived_name("M.adv.d_f.b2@6x4,3"),
            Some(("M.adv".into(), "f".into(), Some((2, "6x4,3".into()))))
        );
        // the scalar derivative of a band definition
        assert_eq!(
            derived_name("M.adv.d_f.b2@6x4.d_u"),
            Some(("M.adv.d_f.b2@6x4".into(), "u".into(), None))
        );
        assert_eq!(derived_name("M.adv.d_f.b2"), None);
        assert_eq!(derived_name("rate"), None);
    }

    #[test]
    fn shape_tags_round_trip() {
        let sk: ShapeKey = vec![
            ("f".into(), format!("{:?}", vec![6i64, 4])),
            ("g".into(), format!("{:?}", vec![2i64])),
        ];
        assert_eq!(shape_tag(&sk), "6x4,2");
        let d = DefInfo {
            name: "D".into(),
            params: vec!["f".into(), "k".into(), "g".into()],
            body: Expr::Variable("f".into()),
            entry: Value::Null,
            value: HashSet::from(["k".to_string()]),
            array: HashSet::from(["f".to_string(), "g".to_string()]),
            whole: HashSet::new(),
            structural: HashSet::new(),
            rank: 1,
            scalar_bodies: RefCell::default(),
        };
        assert_eq!(parse_shape_tag(&d, "6x4,2", "D.d_f.b1@6x4,2").unwrap(), sk);
        assert!(parse_shape_tag(&d, "6x4", "D.d_f.b1@6x4").is_err());
    }

    #[test]
    fn adjoint_definitions_regenerate_for_scoped_captures() {
        let raw = IndexMap::from([(
            "Copy".to_string(),
            serde_json::json!({
                "params": [], "body": {
                    "op": "faq", "args": [], "output_idx": ["i"], "ranges": {"i": [1, 3]},
                    "expr": {"op": "index", "args": ["M.strong", "i"]}
                }
            }),
        )]);
        let (reg, closing) = close_registry(&raw).unwrap();
        assert_eq!(closing["Copy"], ["M.strong"]);
        let l = RefLayer::new(&reg, HashMap::new());
        let d = l.def("Copy").unwrap();
        let sk = vec![("M.strong".into(), "[3]".into())];
        for (strong, expected) in [
            (false, "Copy.vjp_M%2Estrong@3"),
            (true, "Copy.vjp_M%2Estrong.strong@3"),
        ] {
            let name = crate::adjoint_refs::adjoint_def(&l, &d, &sk, "M.strong", strong)
                .unwrap()
                .unwrap();
            assert_eq!(name, expected);
            let fresh = RefLayer::new(&reg, HashMap::new());
            assert_eq!(fresh.def(&name).unwrap().entry, l.derived()[&name]);
        }
    }

    #[test]
    fn sparse_adjoint_definitions_enumerate_occupied_regions() {
        use serde_json::json;
        let n = 256;
        let reg = IndexMap::from([(
            "Diagonal".to_string(),
            json!({
                "params": ["x"], "body": {
                    "op": "makearray", "args": [],
                    "regions": (1..=n).rev().map(|k| [[k, k]]).collect::<Vec<_>>(),
                    "values": (1..=n).rev().map(|k| json!({"op": "index", "args": ["x", k, k, k]})).collect::<Vec<_>>()
                }
            }),
        )]);
        let l = RefLayer::new(&reg, HashMap::new());
        let adjoint = l.def(&format!("Diagonal.vjp_x@{n}x{n}x{n}")).unwrap();
        let regions = adjoint.entry["body"]["regions"].as_array().unwrap();
        assert_eq!(regions[0], json!([[1, n], [1, n], [1, n]]));
        let diagonal: Vec<_> = (1..=n).map(|k| json!([[k, k], [k, k], [k, k]])).collect();
        assert_eq!(regions[1..], diagonal);
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    /// Every guard of the outer coefficient stays outside the product — of a
    /// sum, a difference, a negation, a quotient's numerator, a product's
    /// factor and a branch of an `ifelse` that is not itself a guard — and
    /// nothing else is guarded (operator_refs.jl `guarded_mul`; the Julia
    /// gated_column_test.jl cases). Values are EarthSciAST's evaluator's.
    #[test]
    fn guarded_mul_keeps_every_guard_outside() {
        let v = |n: &str| Expr::Variable(n.into());
        let num = Expr::Number;
        let c = op(">", vec![v("h"), v("h0")]);
        let gd = |a: Expr| op("ifelse", vec![c.clone(), a, Expr::Integer(0)]);
        // 1/0 = inf where the guard closes
        let y = op("/", vec![Expr::Integer(1), v("h")]);
        let at = |e: &Expr, h: f64| {
            let b: HashMap<String, f64> = [("h", h), ("h0", 1.0), ("a", 2.0), ("b", 3.0)]
                .into_iter()
                .map(|(k, x)| (k.to_string(), x))
                .collect();
            earthsci_ast::evaluate(&simp(e), &b).unwrap()
        };
        let lt = |x: f64| op("<", vec![v("h"), num(x)]);
        let sum_ab = || op("+", vec![gd(v("a")), gd(v("b"))]);
        let outers = [
            sum_ab(),
            op("-", vec![gd(v("a")), gd(v("b"))]),
            op("-", vec![gd(v("a"))]),
            op("/", vec![gd(v("a")), v("b")]),
            op(
                "*",
                vec![v("b"), op("+", vec![gd(v("a")), gd(Expr::Integer(1))])],
            ),
            op(
                "/",
                vec![op("+", vec![gd(v("a")), op("-", vec![gd(v("b"))])]), v("b")],
            ),
            // an `ifelse` with no literal-zero branch whose branch holds
            // guards: open (h < 5) at both points, and closed at h = 2
            // (h < 1.5), where its other branch is the plain product
            op("ifelse", vec![lt(5.0), sum_ab(), v("b")]),
            op("ifelse", vec![lt(1.5), sum_ab(), v("b")]),
            op(
                "*",
                vec![
                    v("b"),
                    op("ifelse", vec![lt(5.0), op("-", vec![gd(v("a"))]), v("b")]),
                ],
            ),
        ];
        for outer in &outers {
            let g = guarded_mul(outer, y.clone());
            assert_eq!(at(&g, 0.0), 0.0, "{}", skey(outer));
            let (got, want) = (at(&g, 2.0), at(outer, 2.0) * 0.5);
            assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} vs {want}");
        }
        // an outer coefficient without a guard is a plain product
        let plain = op("+", vec![v("a"), v("b")]);
        assert_eq!(
            skey(&guarded_mul(&plain, y.clone())),
            skey(&mul(vec![plain, y]))
        );
    }
}

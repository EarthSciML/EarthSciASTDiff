# ESM Analytical Jacobians — Draft Specification

**Status: DRAFT.** This document specifies the `"jacobians"` top-level block
and the derivative semantics of every evaluable-core operator. It is
developed in this repository and is intended to be merged into
[`esm-spec.md`](https://github.com/EarthSciML/EarthSciAST) (the block as a new
top-level section, the derivative table as an appendix) once stable. Until
then, bindings MUST ignore an unrecognized `"jacobians"` block.

## 1. Overview and scope

A **Jacobian document** is an ordinary ESM document plus a `"jacobians"`
top-level block that carries, per model, the analytical derivative of the
model's ODE right-hand side with respect to its state variables
(`wrt: "states"`), its parameters (`wrt: "parameters"`, array-valued ones
cell by cell), the cells of its live forcing buffers (`wrt: "forcing"`,
§4.3) or time itself (`wrt: "time"`, §4.2), as a list of **bands** (§4),
and optionally the second derivatives a Rosenbrock adjoint contracts
(`wrt: [a1, a2]`, §4.4). Coefficients are ordinary ESM expressions over the
model's own variables, so any binding that evaluates ESM expressions
evaluates the Jacobian — no binding needs a differentiator to *consume* the
block. A right-hand side that reads a causal recurrence (esm-spec
§4.3.1.1) differentiates through it (§4.5): the block then also carries the
`auxiliary` recurrences its coefficients read, which a consumer evaluates
with the same recurrence semantics as the document's own.

Producing the block requires the derivative semantics of §3, defined on the
**lowered** expression tree: rewrite-target operators (spatial `D`, `grad`,
…) already rewritten away. Operator references are kept and differentiated
as references (§3.6): their meaning is their expansion (esm-spec §9.6.4
rule 2), but no producer expands them. Differentiating an unlowered tree
is a conformance violation, mirroring the `unlowered_operator` evaluation
gate.

Consistent with esm-spec §4.3.6, the block describes symbolic *structure*
(regions, index expressions); the choice of a runtime matrix type
(block-diagonal, banded, CSC, …) remains a runtime concern. §6 defines an
optional, structure-agnostic `"factorization"` field carrying symbolic
factorization information.

## 2. Sparsity semantics: structural, global

The nonzero pattern implied by a band list is **structural**: an entry exists
wherever the column variable *occurs* in the row equation's RHS, regardless
of whether the derivative value happens to be zero at some point.
Consequences (normative):

- `ifelse`, `min`, `max`: the pattern is the **union of all branches**. The
  pattern is therefore valid at every state point ("global"), and a consumer
  may cache factorization symbolics across the whole integration.
- An entry whose coefficient simplifies to a constant zero MAY be dropped by
  the producer; a consumer MUST NOT rely on such dropping.
- The pattern is a superset of any local (single-point) pattern. Producers
  MUST NOT emit a pattern derived from numeric probing at a point.

**Region exactness.** Reads of region-structured arrays
(`index(makearray…)`, directly or through an observed field) lower to
region-membership conditionals whose conditions are affine in the entry's
row indices with literal bounds. Such conditions are statically decidable:
producers SHOULD split entries at the conditions' breakpoints and decide
them exactly, so region structure appears as entry `rows` boundaries — never
as `ifelse` guards inside `coef`, and never as branch-union padding in the
pattern. Only genuinely value-dependent branches (limiters) remain unioned.

### 2.1 Structure-only entries

A producer MAY offer a **structure-only** mode, for a consumer that needs
only the pattern (a planner's locality and stiffness classes, a sparsity
prototype) and not the values. A structure-only entry has every field of a
§4 entry except `coef`, which it does not carry. It is computed as the full
entries are, with these differences, and no others:

1. **No derivative.** Region clipping (§2, region exactness) and site
   finding (§3: every distinct site of `col` that occurs structurally in a
   clipped region body) run as in the full mode. Each (region, site) pair
   gives one entry, with the `rows`, `row_idx`, `col_idx`, `contracted` and
   `where` the full mode gives that pair before merging. No derivative is
   taken, so no entry is dropped for a coefficient that simplifies to zero.
   A right-hand side the full mode refuses is still refused, with the same
   error: an op with no §3 rule on the path to a site, or a `max`/`min`
   reduction over more than one contracted index (§3.5), where the full
   mode's derivative there is not the literal 0. The one exception is
   `gamma` and `loggamma` (§3.1), whose derivative has no expression in the
   format but a known pattern: this mode takes it to be nonzero exactly
   where its operand's is, and does not refuse. Where this mode is computed
   from the full entries (below, through a recurrence) or from a
   definition's derived definitions (§3.6), a producer MAY refuse them as
   the full mode does.
2. **Merging on structure.** Entries are coalesced as in the full mode
   (adjacent `rows` boxes along one dimension, iterated to a fixed point),
   but two entries need only agree on `row_idx`, `col_idx`, `contracted` and
   `where`. Through a recurrence (below) entries that agree on everything
   but `where` are coalesced too, where their guards' points tile a box.
3. **Pinning.** A free row index over a one-cell range, or a one-value
   contraction, is pinned to its value in `row_idx`, `col_idx` and `where`
   exactly as in the full mode.

A name the producer chooses fresh (a one-hot column dimension, §3.5; a
lifted nested-sum index) avoids the names of the entry's own fields, so it
can differ from the full mode's choice; it is local to the entry either way.

**Relation to the full mode (normative).** Write `P(E)` for the set of
(row cell, column cell) points of an entry list `E` (each entry's `rows` box
and `contracted` values, where `where` holds, through `col_idx`), for one
system and one axis. Then

    P(full) ⊆ P(structure-only),

with equality whenever no (region, site) pair of the full mode has a
coefficient that simplifies to the literal 0. Both lists are structural
(§2), so the inclusion holds at every point. The structure-only list can
also hold a (`row`, `col`) pair the full list lacks: one whose every
coefficient simplified to zero. The two lists need not have the same
number of entries, nor entries in one-to-one correspondence: merging on
structure alone can coalesce entries that the full mode keeps apart, and
the full mode can drop an entry the structure-only list keeps.

**Through a recurrence.** On an axis with an active recurrence (§4.5) a
producer composes the structure-only entries through the observed graph
(named steps, §4.6), each active recurrence a column, and through the
transfer as the full mode does, every band without `coef`: a composite has
a `coef` only where both bands it composes have one. A producer MAY instead
compute them from the full entries, without `coef`. Either way the
entries are merged again on structure (item 2) and pinned (item 3), and the
relation to the full mode is the one above: no entry is dropped for a
coefficient that would simplify to zero.

Composition splits one band of an inner definition at its breakpoints into
pieces whose composites read the same column cells and differ only in their
`where`. The producer coalesces them: in each recurrence's own rows and each
`dV/dx` before they are composed with the rows, and again in each merge
group of the result. Each piece's `where` is read as a box: one interval
per integer-valued index expression `e`, from its conjuncts `e ⋈ c` (`⋈`
one of `<= >= < > ==`, `c` an integer literal; `e` built from integer
literals, the band's row and contracted index names, `+ - * neg min max abs
floor ceil`, and operator references whose bodies are such), and the
remaining conjuncts. Pieces with a `where`, equal on every field but
`where`, with the same remaining conjuncts and intervals on the same
expressions, merge two boxes at a time when they are equal on every
expression but one and their intervals on that one overlap or are adjacent
(integer intervals have no gap), iterated to a fixed point. The merged
entry's points are then exactly the union of the pieces' (never padded). A
conjunct that holds over the static range of its sides (a clamp's own
bounds) is dropped from a merged guard.
As in the full mode, only entries of one row equation and one column merge:
two equations of one state stay apart even where one's entries of a column
meet the next one's.

**Canonical offsets (optional).** A producer MAY offer, as an option of
this mode that is off by default, to write a column index of the form
`x + k` in a single name `x` canonically before merging entries of a row:
`x` for `k = 0`, `x + k` for `k > 0`, and `x - |k|` for `k < 0`.
Direct sites and composites through observed definitions use the same
spelling so bands that read the same cells can merge (item 2). In a
stencil composed through a chain of observed definitions, this avoids
keeping an entry for each spelling of an offset.

A rewrite MUST preserve the result of evaluating the index over the band's
row and contracted ranges. A producer MAY conservatively skip a rewrite
when it cannot prove exact evaluation, including intermediate operations
beyond the exact integer range of its numeric representation. When using
a rewritten band for further composition, the same guarantee MUST hold
for the values substituted into its indices; otherwise, the producer can
compose the original spelling. The points (above) are those of the
default. The entries and their `col_idx` spelling can change, so a consumer
that uses the entries themselves (a structure class, a scatter plan)
MUST NOT assume they match the default's.

On the `parameters` and `forcing` axes the closed-column rule of §4.3
applies to the structure-only entries too. Since none is dropped, a document
whose only unclosed column has a coefficient that simplifies to zero is
refused in this mode and accepted in the full one.

A consumer MAY use structure-only entries wherever it would use only the
full entries' pattern; it MUST NOT emit them as a `"jacobians"` block (§4),
which requires `coef`.

### 2.2 Region splitting of a sum

Region exactness (§2) splits an entry's rows at every breakpoint of its
body. When the body is a SUM whose terms are split along different
dimensions, the split is the product of theirs. An example is the flux
divergence of a dimension-split advection scheme: an x, a y and a z flux
difference, each a region read along its own axis. ReSEACT's PPM transport
has 7 regions per axis, so its body is split into 7 × 7 × 7 = 343 pieces,
and every piece carries all three terms. Differentiation is linear in the
summands, so producers SHOULD instead split each group of summands on its
own dimensions. That gives 7 + 7 + 7 pieces. The entries of different
groups then overlap, and their values add where they meet (§4: entries are
additive).

The reference's rule, which the band goldens pin:

1. **Summands.** The body's summands are found by distributing over a sum:
   `(a + b) / m` gives `a / m` and `b / m`; `q * (a + b)` gives `q * a` and
   `q * b`; `-(a + b)` gives `-a` and `-b`; and `a - b` gives `a` and `-b`.
   This recurses, and `a - b` splits even when `a` and `b` are single
   terms (`dFx - dFy` gives `dFx` and `-dFy`). A product of two sums is not
   expanded, and any other node is a single summand.
2. **Groups.** A summand is *cut along* a row dimension when one of its
   breakpoints lies strictly inside that dimension's range. Two summands cut
   along a common dimension belong to the same group (transitively). The
   summands cut along no dimension form one more group of their own (a
   pointwise source or chemistry term). Groups are ordered by their first
   summand.
3. **Splitting.** With fewer than two groups of cut summands, the body is
   split as one (§2), exactly as before. Otherwise each group's sum is
   split on its own breakpoints (the group of uncut summands is one piece),
   and the band calculus runs on each piece. The pieces are taken group by
   group.

This applies where the band calculus is linear in the body: an array-level
`faq` node whose reduction is `"+"` or which has no contracted index, and
a scalar broadcast over the rows. It does not apply to a `max`, `min` or `*`
reduction over a contracted index, whose derivative weights the whole
body (§3.5).

The pattern is unchanged. A group's conditions read only that group's
dimensions, so they are decided the same way on a group's piece as on every
smaller product piece inside it. The sites, and hence the structure-only
entries' points (§2.1), are therefore the same. The full entries' points
are the same too, except in one case. If the coefficients of two groups at
a pair simplify to a literal zero only once they are added, the one-piece
split dropped that pair and the group split keeps it, which can only add
points. A (row cell, column cell) pair can now be covered by several
entries whose values add, where before one entry carried their sum.
A consumer that needs one coefficient per pair adds the entries' values at
that pair. Every consumer that assembles entries already does this (§4,
§8).

## 3. Derivative semantics (per-operator, normative)

`d[e, s]` below is the derivative of expression `e` with respect to a
**site** `s`. A site is a bare variable reference or an `index(v, i…)` node;
two nodes denote the same site iff their canonical forms (RFC §5.4) are
equal. `d[s, s] = 1`; `d[e, s] = 0` whenever `s` does not occur in `e`
(structural short-circuit). An `index` node whose subscripts hold an array
operator the canonical form refuses (a level search used as a subscript,
§3.5) is keyed by `~` followed by its §5 deterministic JSON instead; sites
are visited in ascending key order, which fixes entry order.

### 3.1 Smooth core

Textbook rules, with these bindings-relevant details:

| op | rule |
|---|---|
| `+` (n-ary) | `Σ d[aᵢ]` |
| `-` (unary/binary), `neg` | `−d[a₁]` / `d[a₁] − d[a₂]` |
| `*` (n-ary) | `Σᵢ d[aᵢ]·Πⱼ≠ᵢ aⱼ` |
| `/` | `d[n]/m − n·d[m]/m²` |
| `^`, `pow` | `x·b^(x−1)·d[b] + b^x·log(b)·d[x]`; a term with structurally-zero inner derivative MUST be omitted (so a constant exponent never evaluates `log(b)`). The first term's factor `x·b^(x−1)` is `0·0^(−1)`, NaN, at `b = 0`, `x = 0`, where the derivative of `b^0` is 0: with a literal exponent 0 the first term is omitted, with any other literal it is as written, and with an exponent that is not a literal the exponent is guarded, `x·b^(ifelse(x == 0, 1, x − 1))`, which is 0 at `x = 0` and never forms `0^(−1)`, even in an evaluator that computes both branches of an `ifelse`. Likewise the second term's `b^x·log(b)` is `0·(−∞)`, NaN, at `b = 0`, where `b^x` is constant in `x` (0 for `x > 0`, 1 at `x = 0`): with a literal base it is as written, and with a base that is not a literal the logarithm is guarded, `b^x·log(ifelse(b == 0, 1, b))·d[x]`, which is 0 there and never forms `log(0)` |
| `exp log log10 sqrt sin cos tan asin acos atan`(1–2)`/atan2 sinh cosh tanh asinh acosh atanh` | standard chain rule |
| `erf` (esm 2.6.0) | `(2/√π)·exp(−a²)·d[a]`. The constant is the literal `1.1283791670955126`: the double nearest the quotient `2 / sqrt(π)` of the doubles, as every binding computes it, so coefficients are byte-identical across bindings |
| `erfc` (esm 2.6.0) | `−((2/√π)·exp(−a²)·d[a])`, the negation of `erf`'s, with the same literal |
| `gamma`, `loggamma` (esm 2.6.0) | **no rule in the full mode.** `d[gamma(a)] = gamma(a)·ψ(a)·d[a]` and `d[loggamma(a)] = ψ(a)·d[a]`, where ψ is the digamma function, which is not an op of the format (esm-spec §4.2), and no finite expression of the format's ops is exact for it. A producer MUST fail (diagnostic `underivable_operator`, naming the digamma function), never emit 0, wherever the site occurs under one (a `gamma` of an expression the site does not occur in has derivative 0 by the structural short-circuit, and the coefficients carry it as a value). The structure-only mode (§2.1) does not refuse them: their derivative is nonzero exactly where `d[a]` is (Γ(a)·ψ(a) and ψ(a) vanish only at isolated points, so the entry is structural, §2), so their pattern is known though their value is not |

A derived document (§8, §9) whose content holds a `gamma`, `loggamma`,
`erf` or `erfc` node — a coefficient keeps the `erf` of the expression it
differentiates through, and a `gamma` of a parameter — declares esm `"2.6.0"`
(`special_function_version_too_old` otherwise, esm-spec §4.2), which every
producer computes from the document's content like the lower floors (§5).

A producer never constant-folds a `gamma`, `loggamma`, `erf` or `erfc`
node, even of literal arguments (`gamma(2.5)` stays a node, its arguments
simplified): no binding's evaluator computes them correctly rounded, and a
folded literal could differ in its last bit between bindings, where the
coefficients must be byte-identical.

### 3.2 Non-smooth operators (policy)

| op | rule | note |
|---|---|---|
| `ifelse(c, a, b)` | `ifelse(c, d[a], d[b])` | the condition's Dirac term is dropped |
| `max`/`min` (n-ary) | left fold; `d[max(p,q)] = ifelse(p >= q, d[p], d[q])` (`<=` for `min`) | a.e. derivative; **ties resolve to the earlier argument** |
| `abs` | `ifelse(a < 0, −1, 1) · d[a]` | subgradient −1/+1 at 0 per the tie rule |
| comparisons, `and`/`or`/`not` | `0` | comparisons return 1.0/0.0 *values*; still 0 even in multiplicative position |
| `sign`, `floor`, `ceil` | `0` | a.e. |
| `const`, `enum`, niladic constants | `0` | |
| `index(A, i…)` that is not the site, the site occurring only in its subscripts: `A` a literal array, a variable, or an array expression the site does not occur in | `0` | the subscripts are integer-valued (esm-spec index semantics; the rule assumes this and does not check it), so the read is piecewise-constant in them; the rule the esm:std templates differentiate through (§3.4). The read's own value is accounted for elsewhere: a variable's `index` node is a site of its own (at a site-dependent subscript, the one-hot union over the axis, §3.5), and an observed or recurrence (§4.5) array that moves is a column of the pass, composed through. An array expression `A` the site occurs in is read at the cell before differentiation (below), and has no rule where that read is not decidable (`underivable_operator`) |
| `Pre(a)` | `d[a]` | the identity, and lowered away before differentiation (below); never `0` |

**A cell read of a whole-array expression.** `d[index(A, i…)]` with the
subscripts independent of the site is `d[A]` read at the cell. It is derived
by reading `A` at the cell first, before differentiation: `index(A, i…)` of
an elementwise `A` is `A` with each array operand read at `i…` and each
scalar unchanged (esm-spec §4.3.4), so the scalar rules above give a scalar
coefficient whatever the ranks of `A`'s operands (`index(h·B + h, i)` is
`h·B[i] + h`, whose derivative in `h` is `B[i] + 1`; never an `index` of a
scalar). The cases are:

- an observed defined by an elementwise expression, by the rules of §4.2;
- an observed defined by a reference to a scalar definition, which applies
  that definition elementwise (esm-spec §9.6.11): the reference with each
  argument its definition reads by value read at the cell, and each argument
  it reads only as an array passed whole (`q = double(x = h)` read at `i` is
  `double(x = h)`);
- an elementwise expression written in place under the `index`, whose index
  sets are those of its first array operand that names them.

In the last two cases the read is left as written, and refused if it is
differentiated, when the rules of §4.2 refuse an operand. So is a reference
whose definition's body is not a scalar at the cell or reads one array
argument both whole and by value, and an expression written in place that is
not array-valued or that reads a variable its subscripts read too (the site
in both has no rule). A `faq` or `makearray` is read at a cell by §3.5, and
a `makearray` that a definition's body reads at a cell by §3.6; a shape
operator has no rule.

**`Pre` in a right-hand side.** esm-spec §5.1 defines `Pre(a)` only inside an
event affect, as the value of `a` immediately before the event fires, and
says nothing of `Pre` in a continuous right-hand side. This specification
fixes that reading for the Jacobian: a right-hand side is evaluated at one
instant with no event, so the value "before the event" is the current value
and `Pre(a)` there **is** `a`. It is the reading EarthSciAST's interpreters
implement (the Julia tree-walk and the Rust `simulate_array` pass the operand
through), and the one under which `jacobian_bands` agrees with forward-mode
differentiation of the evaluated right-hand side. The derivative of an affect
with respect to the pre-event state is the same identity. A producer MUST
lower every `Pre(a)` in a right-hand side (and in every observed definition it
inlines, §3.5) to `a` before differentiating, so that no band coefficient,
derived evaluation document (§8) or product document (§9) carries a `Pre`,
and `Pre(x)` and `x` are one structure to interning, simplification and CSE. The `d[Pre(a)] = d[a]` row is the rule for an
expression that reaches the scalar calculus unlowered.

A backend that reads `Pre` in a right-hand side differently computes a
different right-hand side, and these bands are not its Jacobian: EarthSciAST's
ModelingToolkit lowering maps `Pre` to `ModelingToolkit.Pre`, MTK's
pre-event operator, which MTK need not resolve to the current state. A document
that must mean the same on every backend writes the plain variable; `Pre`
belongs in affects. Should esm-spec settle `Pre` in a right-hand side
otherwise, this row follows it.

### 3.3 Rewrite-target operators

Spatial `D`, `grad`, `div`, `laplacian`, `integral`, and any
op outside the evaluable core: **no derivative rule exists**. A producer
encountering one MUST fail (diagnostic `underivable_operator`), never emit 0.

### 3.4 Standard-library templates (esm 2.0.0)

esm 2.0.0 removed the closed functions (`fn` with `datetime.*` and
`interp.*`), `table_lookup` and the `aggregate` spelling of `faq`
(esm-spec §4.2 "Removed ops"); the loader refuses a document that uses one
(`removed_op`), so none reaches the derivative calculus and none has a rule
here. Their replacements are expression templates of the standard library
(`esm:std/calendar.esm`, `esm:std/interp.esm`), differentiated through their
references (§3.6): each definition's body by the rules above, once; no
template has a rule of its own. Informatively, what those rules give:

| template | derivative |
|---|---|
| `year`, `month`, `day`, `hour`, `minute`, `second`, `day_of_year`, `is_leap_year` | `0`: integer-valued through `floor` |
| `julian_day(t)` | `d[t] / 86400`: the term `t − floor(t)` carries the fractional time of day |
| `searchsorted` | `0`: a `faq` sum of comparisons |
| `linear(table, axis, x, n)` | the active segment's slope `· d[x]`, 0 outside the axis (extrapolate-flat): the cell index is a read of the literal `axis` through `index` (§3.2), so only the blend's explicit `x` differentiates |
| `bilinear(table, axis_x, axis_y, x, y, nx, ny)` | `∂B/∂x · d[x] + ∂B/∂y · d[y]`, each partial 0 where its query is clamped, the other partial persisting at the edge row or column |

The calendar templates return `0/0` for `|t| ≥ 2⁵²` s, so a coefficient can
hold a non-finite literal once simplified; it is written as a quotient
(§4, `coef`).

### 3.5 Array operators

Derivatives of `faq` / `makearray` / elementwise-over-array expressions
are not expressed as rewritten array expressions; they are expressed as
**bands** (§4). `makearray` overlap follows §4.3.2: later regions overwrite
earlier ones, so a band from an overwritten sub-region MUST NOT be emitted
(equivalently: emission may lower a per-cell read of a `makearray` to nested
region-membership `ifelse`, folded first-region-outward). An array-valued
region value fills its region by position: the value's element at its own
index `origin + p` (a `faq` value's range start; 1 for a `makearray`, an
array variable or an operator reference) is the region's element at `lo + p`, along every dim the
value spans. A value spans either every region dim, singleton dims
included, or only the non-singleton dims; both lowerings (bands and the
per-cell `ifelse`) MUST read it this way. A value that is an `index` read has its base's rank
less its subscripts: a cell read (every dimension subscripted) is a scalar,
broadcast over the region and read as itself. A producer MUST refuse, never
guess, such a value whose base's rank it cannot read (neither declared, an
observed, a literal table nor an operator reference), one with more
subscripts than its base has dimensions, and a partial read of an array
whose ranges do not all start at 1.

**A `faq` node's operand list reads nothing.** A `faq` node's `args` is its
operand list (esm-spec §4.3.1): a serializer's copy of the arrays its `expr`
reads, which carries no read of its own. Its sites are those of its `expr`
and `filter` only, wherever the node sits (an equation's right-hand side, an
observed definition inlined into a body, a nested scalar sum), so a whole
array named in `args` is not a whole-array reference and does not change the
bands: a document's bands MUST equal those of the same document with every
`faq` operand list emptied. A whole-array reference in a scalar position of
`expr` itself (a bare array name, not under `index`) remains an error.

**A whole-array right-hand side aligns its operands by index-set name.** A
state's right-hand side written over whole arrays (`D(s) = -(s + q + r)`,
not a `faq` over its cells) reads each array operand as esm-spec §4.3.4
aligns an array-level expression with its result, the state: the operand's
k-th dimension on index set X is read at the state's k-th row index on X,
so an operand over a subset of the state's index sets repeats along the
others and one over them in another order is read in its own order (with
`s` over `[x, y]`, `q` over `[y]` and `r` over `[y, x]`, the bands of row `s`
read `q` at column `[_r2]` and `r` at `[_r2, _r1]`). This holds for an
operand standing alone in a sum and for one under an elementwise op
(`exp(q)`), and after observed inlining, with each inlined operand's own
index sets. An operand over the state's index sets in the state's order is
read at the row's indices, as before. A producer refuses an operand over an
index set the state is not shaped over, and an operand whose rank differs
from the state's when either one's index sets are not known (a dimension
given by an integer extent, or a synthetic lift index set, §4.2): those
align by position, which needs equal rank. A `faq`, `makearray`, `index` or
operator reference indexes its operands itself and is read as written.

**A scalar term of a whole-array expression is broadcast.** A term with no
array result (`a`, `b*c`, `s/k`, `t`, a scalar observed or a scalar sum, a `faq`
with an empty `output_idx`, in `D(u) = a - b*c + p*u`, or a whole right-hand
side `q - r` of scalars) has the same value in every cell. A site in it is a
band over every row, with the scalar rule's coefficient (§3.2), and its column
has the indices the site is written with: none for a scalar, so `col_idx` is
`[]` and every row reads that one column, and the contracted ones for a read
under a scalar sum. Fixture: `scalar_broadcast.esm`.

**Elementwise products and quotients can be read per cell.** Each array
operand is indexed at the row's cell, aligned as above, and the scalar product
or quotient rule (§3.2) applies. For example, `-(ray*u)/h` over one index set
reads `-(ray[i]*u[i])/h[i]` in row `i`. A scalar factor or divisor can be
carried as a coefficient multiplier when it is independent of the
differentiation target. Otherwise it is differentiated with the rest of the
expression, including when a multiplication is nested. Generated row indices
are fresh with respect to the operands and coefficient multipliers.

**A `faq` operand of an elementwise op is read at the cell by substitution.**
Each named output index is replaced in the body and filter by the cell index
for that axis. A `faq` whose output ranges all reference index sets aligns
by their names, including when their order differs from the row's or they
span a subset of its axes. An anonymous `faq` of the row's rank aligns
positionally. A literal singleton `1` takes no index. A named output with a
one-element range starting at 1 is read at 1 in every cell.
A reduced index stays bound in a scalar `faq` (`output_idx: []`), keeping
the reduced ranges and the `reduce`, `semiring` and `filter` fields. When
there is nothing to reduce and no filter, the read is the substituted body.
So `faq[i,k](m[i]·a[i,k]) · Q` reads `m[i]·a[i,k]·Q[i,k]` in row
`(i, k)`, and `faq[i,k](Σ_j W[k,j]·S[i,j]) · S` reads
`faq[](Σ_j W[k,j]·S[i,j]) · S[i,k]`.
A producer refuses an anonymous operand whose rank differs from the cell's,
an output range that does not start at 1 or is strided, a strided reduced
range, a reduced range that depends (`of`) on an output index, a `join`,
and a cell index that a binder inside the node would capture. A `makearray`
or a partial `index` under an elementwise op is refused.
Fixtures: `faq_elementwise.esm`, `faq_elementwise_alignment.esm`.

**An array-level `ifelse` with a scalar condition selects a whole array.**
An `ifelse` in an array-level position is read in one of three ways. A
scalar-valued one (`D(c) = -k·c + ifelse(t > t0, e·r, 0)`, every operand
scalar) is a scalar broadcast over the state's cells, like any scalar term.
An array-valued one whose operands all take a per-cell index (array
variables, scalars, and scalar reads `index(A, i…)` of an array at every one
of its dimensions, which are read as written in every cell) is elementwise:
read per cell like any elementwise op (`ifelse(m == 1, u·w, 0)` reads
`ifelse(m == 1, u[i]·w[i], 0)`), so its coefficients are the scalar rule's
(§3.2) at each cell. An array-valued `ifelse(c, a, b)` whose condition `c`
is a scalar and one of whose branches holds a `makearray` or `faq`, which
the calculus bands as itself (`D(T) = ifelse(mask == 1, <a makearray/faq
column operator>, 0)`), is differentiated branch by branch:
each branch as itself — at array level, per cell where it is elementwise,
or as a broadcast where it is a scalar — and each band of
`a` takes the coefficient `ifelse(c, coef, 0)`, each band of `b` the
coefficient `ifelse(c, 0, coef)`: the scalar rule `ifelse(c, d[a], d[b])`
band by band. The pattern is the union of both branches' bands (§2); a
branch that reads nothing (a literal) contributes none. The condition
carries no derivative: its reads are structural, the sites of `ifelse(c, 0,
0)` broadcast over the state's cells, so a structure-only entry (§2.1) holds
them and a full entry's zero coefficient MAY drop them. An array-valued
condition makes the `ifelse` elementwise, read per cell: a `faq` under it
is read at the cell by substitution, as above, and a branch holding a
`makearray` under it is refused. Fixtures:
`array_ifelse.esm`, `array_ifelse_cells.esm`.

Contracted (reduced) `faq` indices with `reduce: "+"` (explicit or
the default) differentiate per site of the faq body: a site whose
column indices are independent of every contracted name yields an ordinary
band whose `coef` is the scalar `reduce: "+"` of the site derivative over
the contraction; a site whose column indices reference a contracted name (a
gathered column) yields a band with `contracted` dimensions (§4), whose
points accumulate. Value-invention nodes (`distinct`, `key`) and the
`bool_and_or` semiring are NOT differentiated — producers MUST fail.

A **relational join** (`join`: `on` key equalities, an `overlap` envelope
gate) is a build-time gate on the node's tuples: its truth reads only
build-time data (esm-spec §4.3.1), never a target, so it differentiates
like a filter whose Dirac term is dropped — the derivative of a joined `+`
reduction (`reduce: "+"` or `semiring: "sum_product"`) is the body's,
restricted to the joined tuples; a joined node under any other reduction is
refused. A producer cannot decide the join, so it is carried: every band
read off a joined node keeps the node's contracted names as `contracted`
dimensions (a joined sum is never folded into a coefficient, the join reads
those names) and carries the entry fields `join` — the node's clauses,
verbatim — and `join_ranges` — the node's range of each of its index names,
an `{"from": <set>}` range kept as such, through which the join resolves its
sides (esm-spec CONFORMANCE §5.5.6, §5.5.8). The band's box on a joined name
is that whole range; a name a join reads is never pinned (§4). Composition
(§3.6, §4.5, §4.6) carries the join with the band it gates, its names
renamed as the composite reads them; a joined row name the composite reads
at an index that is not a bare name stays a contracted name of the
composite, tied to that index by an `==` conjunct of its `where`. A join
clause naming a definition's parameter takes the name of the variable its
reference binds there (a parameter bound to anything but a variable is
refused). A band composed through two joined sums (a joined sum that reads
another joined sum's result, so that the derivative passes through both)
carries both joins: the concatenation of the two clause lists, each renamed
as the composite reads it, and the union of their ranges (a name both bind
must have one range). Its `join` is that combined list, which one product
`faq` carries as a conjunction of gates, and its `join_ranges` the combined
ranges; the same holds through any number of joined sums. A band through a
recurrence, or read by a time companion, is refused.

When a column reads an index bound by a nested scalar `faq` with a join,
the producer MUST refuse to lift the index if it cannot carry the join to
the band.

Patterns, structure classes and scatter plans (§2, §6, §8) treat a joined
band as its whole box: a structural superset of its joined points. That is
what the parameters and forcing axes need; a states-axis regrid may later
want the exact join pattern, which only an evaluator of the join can give.
Fixture: `join_regrid.esm` (§5), six points binned into four cells by an
`overlap` join that is the sum's only gate. Fixture: `join_two_levels.esm`, those four cells binned
into two coarse cells by a second `overlap` join, so the coarse field's
bands with respect to the points' state and parameter carry both joins. A faq node's reduction ⊕ is its `semiring`'s when it has one
(`sum_product` → `+`, `max_product` and `max_sum` → `max`, `min_sum` →
`min`; its ⊗ is already written out in the body), otherwise its `reduce`
(absent → `+`).

**Filters and non-`+` reductions.** A `filter` is a gate whose Dirac term is
dropped, exactly like an `ifelse` condition (§3.2): the derivative of a
reduction over the window `W(o) = {c : φ(o, c)}` is a `+` over the same
window of each term's derivative `d(o, c) = d[b(o, c), s]`, weighted by what
⊕ does with that term:

| ⊕ | weighted term |
|---|---|
| `+` | `d` |
| `max` | `ifelse(and(b >= M, b > M<), d, 0)` |
| `min` | `ifelse(and(b <= M, b < M<), d, 0)` |
| `*` | `d · E` |

where `M = ⊕_{c' ∈ W(o)} b(o, c')` is the node's own reduction,
`M< = ⊕_{c' ∈ W(o), c' < c} b(o, c')` the reduction over the earlier terms
(the semiring identity, `∓∞`, on an empty window), and
`E = Π_{c' ∈ W(o), c' ≠ c} b(o, c')` the exclusion product — never a division,
so no division by a zero factor can occur (a derived document reads `E` from
prefix and suffix scans, §3.5.1). `M`, `M<` and `E` are scalar faq
nodes with the node's `ranges` and `filter` over the contracted names renamed apart: each
name `c` becomes `c_p` (`_p` appended again until clear of every name in the
node), and `M<` conjoins `c_p < c`, `E` conjoins `c_p != c` (`or` of one
`!=` per name for several). `M` and `M<` select the FIRST extremal term in
ascending contraction order — the §3.2 left-fold tie rule, which the
normative ascending accumulation order of esm-spec §4.3.1 makes the fold's
own; a reverse scan's tie still resolves to the lowest index (an a.e.
choice). A `max` or `min` over more than one contracted name has no single
ascending order and MUST be refused. A one-point window (no contracted name)
weighs `d` alone. The weighted terms then differentiate as a `+` contraction:

- the filter's **index-only** conjuncts — those reading only the node's
  output and contracted names, literals, folded metaparameters and `const`
  gathers — are decided exactly: the band box (rows and contracted ranges)
  is split at their affine breakpoints with every one-value name pinned
  first (the §2 region clipping), cells where they are false are dropped,
  and what no box can express (a triangular window `gk < gke`) becomes the
  entry's `where` guard (§4). A gathered site's entry takes the whole
  residual guard; a site whose column reads no contracted name keeps the
  residual's contracted conjuncts as the `filter` of its coefficient sum and
  takes the rest as its `where`;
- the filter's **value-dependent** conjuncts stay in the coefficient as
  `ifelse(φ, d, 0)`, and the pattern is the whole window (§2's branch union).

The same holds for a scalar faq node NESTED in a differentiated expression
(Σ_k g inside f(…)) — the form a read of a contracting observed takes. A
read `F[e…]` of an observed defined by a faq node whose ranges bind indices
beyond its `output_idx` MUST inline to a scalar faq node over those
contracted indices, carrying `reduce`, `semiring` and `filter`. Inlining the
bare body instead drops the sum, and a faq around the reading site that
binds the same name captures the leftover index. All inlining substitution
MUST be capture-avoiding, and no nested faq node may bind a name a faq
enclosing it already binds: producers rename such a binder apart (the
reference uses `_c<n>_<name>`, the smallest `n` clear of every name in the
document, which keeps repeated reads of one observed structurally equal). A
name a faq around the reading site binds is that index, never a read of an
observed with the same name. The derivative of the nested node is the `+`
of its weighted terms above, with its own filter kept: for a site whose
column does not read a bound index, the coefficient keeps the sum (a
`reduce: "+"` node, `semiring` dropped); for a site whose column does read
one (`u[i,k]` under Σ_k), that index is left free — the sum over the other
indices keeps the filter, and once every index is free the filter becomes
`ifelse(φ, ·, 0)` — and becomes a `contracted` dimension of the band (§4),
renamed apart from the sum's own bound name (`<name>_j`, `_j` appended until
clear), since the coefficient may still contain the sum (the chain rule
through f(Σ_k …)). The index-only conjuncts of the filters around the site
that read such a lifted index — and no index a sum around it still binds —
are also the entry's `where` guard, renamed alike, unless the site occurs
under different filters at different occurrences. A guard conjunct that
also reads an index the enclosing node contracts but the entry does not
carry as a `contracted` dimension (`Σ_k Σ_{j≤k}` with a column `u[j]`)
filters the entry's sum over that index instead, never the `where` guard,
which may read only the entry's own row and contracted names. Producers
MUST fail when a column reads a name the sums around its site bind
ambiguously (twice on the way down, over two different ranges at different
occurrences of the site, or shadowing the band's own row or contraction
index). Fixtures:
`contracting_observed.esm`, `filtered_scan.esm`, `semiring_reduce.esm`.

**Value-indexed reads.** A column index that reads anything but the entry's
own row and contracted index names (a level search `κ = min{k : …}` used as
`x[κ + d]`, a parameter offset) is integer-valued, hence piecewise constant
— the `floor` rule of §3.2 — so its own derivative is 0, and the read is the
one-hot sum `Σ_k [k == κ + d]·x[k]`. Each such column dimension `k` (1-based)
becomes a `contracted` dimension named `_oh<k>` (`_j` appended until clear of
every name in the entry) over the static extent of that axis of the column
variable, its index expression moves into the coefficient as
`ifelse(_oh<k> == e, coef, 0)`, and the pattern is the structural union: every
cell of the axis. A level search's own derivative needs no rule: its body is
an index name, and its filter's Dirac term is dropped.

**Singleton output indices.** An `output_idx` entry that is the literal `1`
(esm-spec §4.3.1) is a dimension of extent one that no index names, so the
body does not vary along it. The node's bands are those of the node over its
named output indices alone, each with the integer `1` inserted in `row_idx`
(and `[1, 1]` in `rows`) at every singleton position; a `makearray` region
holding the node shifts that row to the region's like any other full-rank
value. An array definition whose body is such a node has extent 1 and
origin 1 on each singleton dimension. Any other literal entry is not a
dimension, and producers MUST fail on it. Fixture: `singleton_output_idx.esm`.

#### 3.5.1 Prefix and suffix products in derived documents

For a window of `w` admitted terms, the `w` exclusion products of §3.5 cost
`w(w − 1)` factor evaluations, and each pinned piece and each document entry
that reads them evaluates its own. A derived document (§8.1, §9.1) can read them
instead from two scans of the same factors: split at `X`,
`Π_{c' ≠ X} b(o, c') = L(o, X) · R(o, X)`, where

- `L(o, X) = Π_{c' < X} b(o, c')`, the exclusive forward scan, and
- `R(o, X) = Π_{c' > X} b(o, c')`, the exclusive reverse scan,

each `1` (the identity of `*`) on an empty window. Each is an esm-spec
§4.3.1 scan over its own output index: an evaluator runs it as one sweep
with a running accumulator, `O(n)` per outer tuple for a range of extent
`n`, and every read shares its values. Blocks (§4) keep `E`; the rewrite
below is part of writing a derived document's model, after its equations
are written and before its component tree is laid out (§8.1).

**What is rewritten.** The producer walks the right-hand side of each
equation of the model, in equation order, depth first, operands in order.
It skips equations with a lifted `faq` left-hand side, which can bind
indices and restrict the tuples visited on the right-hand side.
Walking it keeps the *binders* around the current node (every enclosing
`faq`, binding its `output_idx` names followed by the remaining `ranges`
keys in code-point order). It enters only unfiltered, unjoined `faq`
bodies whose bound names all have known, nonempty interval ranges.
It walks the predicate of an `ifelse` and the first operand of `and` or
`or`. Their conditional operands stay inline. For a `makearray` that is
the entire right-hand side, it enters values whose regions have explicit
nonempty integer bounds and are disjoint from every later nonempty region.
Unknown later bounds prevent this proof. For an embedded `makearray`
outside any `faq` binder it visits only the last value, when that region
has explicit nonempty integer bounds. The walk does not enter `apply_operator` or
`apply_expression_template` nodes. A node is an *exclusion product* when it
is a `faq` with `reduce: "*"`, no `semiring` and no `join`, an empty or
absent `output_idx`, exactly one range `c_p` and a `filter` that is exactly
`{"op": "!=", "args": [c_p, X]}`, where

1. `c_p`'s range is an integer interval `[lo, hi]` or `{"from": S}` of an
   index set `S` with an integer `size` and no `of` (`lo = 1`, `hi` the
   size), `n = hi − lo + 1 ≥ 1`;
2. `X` is an integer literal in `[lo, hi]`, or a name other than `c_p`
   whose innermost binder gives it an interval range within `[lo, hi]`;
3. every name the body reads (every string in its `args`, `expr`, `filter`
   and `values`, recursively) other than `c_p` that a binder binds has a
   known range at its innermost binder as in 1;
   these are the node's *outer names* `D`, ordered by binder (outermost
   first) and within one in its name order, each at its innermost binder.

The definitions are then the two observed

```
L ~ faq{ output_idx: [d_1, …, d_m, c_s],
         ranges: {d_i: <d_i's range at its binder>, c_s: <c_p's range>, c_p: <c_p's range>},
         filter: {"op": "<", "args": [c_p, c_s]},
         reduce: "*", args: [],
         expr: g }
R ~ the same with "op": ">"
```

where `c_s` is `c_p` with `_s` appended (again until clear of every name of
the node and of `D`) and `g` is the exclusion product's body. Each scan
filter compares `c_p` with its own output index `c_s`, so §4.3.1 classes it
as a scan and fixes the association: `L` folds ascending from the lowest `c'`,
`R` descending from the highest.

**When it pays.** Definitions are shared within a component (the prefix of
the equation's subject through its last `.`; none for an unscoped subject):
two exclusion products with the same component and the same `L` share one
pair. A pair costs `2n` buffer cells for each tuple in the full outer box
`D`. Each exclusion product costs `n − 1` factor evaluations. The walk
above restricts discovery to positions where every tuple in that box is
visited, so the common outer-box extent cancels from the comparison.
For `n ≥ 3`, the pair pays for itself when at least three distinct split
positions are guaranteed for every outer tuple. This holds with at least
three distinct literal splits, or with a named split whose range contains
at least three positions and whose name is outside `D`. A named split in
`D` fixes one split per outer tuple. Otherwise the products stay inline,
including every product with `n ≤ 2`. A sliding window (`k ≤ c ≤ k + 1`) is never
rewritten: its exclusion products carry the window in their filter.

**The rewrite.** Each exclusion product of a written pair becomes the two
reads `index(L, p_1, …, p_m, p_X)` and `index(R, p_1, …, p_m, p_X)`, in that
order, spliced into its parent `*` in place of the node, or as the `*` of the
two where the parent is not a `*`. A scan's output positions count from 1
along each of its ranges, so a read names the position of each value: for
`d_i` over `[lo_i, hi_i]`, `p_i` is `d_i` itself when `lo_i = 1` and
`{"op": "-", "args": [d_i, lo_i − 1]}` otherwise; `p_X` is `X` the same way
against `c_p`'s `lo`, and an integer literal `X` is read at the literal
`X − lo + 1`. The weighted term `d · E` of §3.5 thus
becomes one `*` of `d`, `L` and `R`.

**Names and declarations.** `L` is named `<P>_scanl_<h>` and `R`
`<P>_scanr_<h>`, `<P>` the component prefix and `<h>` the first 16
lowercase hexadecimal digits of the SHA-256 of the definition written as
§5's stable JSON. Pairs are named in code-point order of their component
followed by a NUL character and the stable JSON of `L`, `L` before `R`; `_`
is appended to a name until it is clear of every variable of the model,
every index set of the document and every name given before it. Each is
declared `{"type": "unknown"}` (an observed with no `shape`: its definition
gives its extents) and defined by a bare-left-hand-side equation, all after
the model's own equations in code-point order of their names; the component
tree then moves a scoped one into its component like any other.

**Bits.** `L · R` multiplies the same factors as `E` in another
association, so the low bits of a coefficient can differ from `E`'s, and in a
window whose partial products overflow or underflow the result can differ as
floating-point products in different orders do. An included zero factor
gives zero when the partial products stay finite. Neither scan uses the
factor at `X` for its value at `X`.

**Binding support.** Julia and Python write identical scans. Rust keeps
exclusion products inline while its supported EarthSciAST releases refuse
reverse windows when lowering cell programs. The cell axes are chosen after
the document is emitted. Fixture `product_reduction_scan.esm` covers a gated
product that stays inline, a product with a zero factor
read by two states of one component, a shifted product whose guard the band
box resolves, so that its scans range over `k ∈ [2, 3]` and are read at
`k − 1`, and a sliding window that stays inline.

Reserved (producers MUST fail rather than guess): value-invention
`faq` nodes, a join under a reduction other than `+`, the `bool_and_or` semiring, `argmin`/`argmax`, a `max` or `min`
over more than one contracted index,
`reshape`/`transpose`/`concat` operands. A causal self-reference recurrence
(esm-spec §4.3.1.1) is never inlined (it has no fixpoint); it is
differentiated as an intermediate, §4.5.

### 3.6 Operator references (`apply_operator`)

A reference `{op: "apply_operator", name: D, bindings: B}` (esm-spec §9.6.2;
`apply_expression_template` is the same node under its earlier name) denotes
its expansion (esm-spec §9.6.4 rule 2), and a producer differentiates it
WITHOUT expanding it, analysing each definition once (per binding shape where
the analysis needs shapes) and combining the result with each use's bindings.
The definitions are the flattened system's merged registry (bodies closed,
esm-spec §9.6.4 rule 7), or a model's own `operators` block closed the same
way (each body's free names, through the definitions it references, become
trailing parameters, sorted; each reference binds them to their own names).

**Names of indices.** A loop symbol may be spelled like another name in scope,
and esm-spec says which one an occurrence is: in an equation of a model the
loop symbol (§4.3 "Shadowing"; a left-hand `faq` binds its output symbols over
the whole equation), in the body of a definition the parameter (§9.6.3
constraint 5: every occurrence but a `ranges` key is the argument, so
`faq{}(v·y, v ∈ 1:2)` with a parameter `v` is `2·v·y`). A producer renames such
loop symbols before it differentiates: in an equation those named like a
variable or parameter of the view or like `t`, with the reads they bind; in a
body the `ranges` keys named like a parameter, without them. The new name of
`n` is the first `_c<k>_n` (k = 1, 2, …; an `n` that starts with `_c<j>_` loses
that prefix first) that the expression does not hold, which is a name in the
derived entries and documents. An equation whose right-hand side reads the
output symbols of its left-hand `faq` is taken as that right-hand side in a
`faq` over them, the form `flatten` writes. In the body of a right-hand `faq`,
an array operand of an elementwise operator (a `faq`, or a reference to a
definition whose body is one) that spans the same index sets is read at the
cell, `index(A, i)` (esm-spec §4.3.4).

**Arguments that name an index.** Substitution is syntactic, so a name that an
argument reads and a loop around the parameter in the body binds, or a loop of
a definition the body passes the parameter on to, is that loop's index there;
and a parameter that fills an entry of an `output_idx` is the name of the index.
`pairs(area = cell(i, j))`, with the loops over `i` and `j` in `pairs`, is such
a reference. An argument is otherwise a value at the site, and the rules below
take it as one. So a producer first takes such a reference to `D` as one to the
definition `D.captured<k>` (k = 1, 2, … over the distinct ones of `D`): D's
body with those arguments in the place of their parameters, over D's other
parameters and then, sorted, the names the arguments read besides. The
references in that body are taken the same way. A name in a definition's body
that is a parameter of that definition is no index: its own argument takes its
place first.

Every argument a producer writes in a derived document is a value at the site.
Where it would name an index of the definition it is passed to, that loop
symbol is renamed in the document's copy of the definition, to a `_c<k>_n` that
the document does not hold.

**Whole arrays as arguments.** A reference to a definition with a scalar body
that is given an array in a value position is applied once per element
(esm-spec §9.6.11): `twice(u, b)`, with `twice(f, by) = 2·f − by` and `u` over
`[x]`, is `twice(u[i], b)` at `i`. `flatten` writes that lift into the
equation, as a `faq` over the result's index sets whose references have their
arguments read at the cell, and adds the cellwise variants it needs
(`D.cellwise<k>`) to the registry. A producer differentiates the lifted
equation, in a flattened system and in a view of a single model alike: there
it takes the equation, and the variants it reaches, as `flatten` of that model
alone writes them, in the model's own names. An application in elementwise
position that `flatten` leaves, because an array it reads by value has no index
sets or has one that the equation's target lacks, has no element at a cell. It
is refused with `array_shape_mismatch`, as every evaluator refuses it.

`flatten` leaves three more places as they are, and there a producer reads the
application per cell itself, before differentiating:

- the value of a `makearray` region becomes the `faq` over the region's cells of
  the value read at each. Its operands are aligned by index-set name (esm-spec
  §4.3.4) with the index sets of the region's dimensions: those of the
  equation's target when its shape names them, else the union of the operands'
  own. The value spans every dimension of the region when the region covers
  every index set whole, else the dimensions of more than one cell (esm-spec
  §4.3.2); a region whose extents are not those of the index sets is refused
  with `array_shape_mismatch`;
- the array that an `index` reads, `index(twice(u, b), i)`, becomes the
  application read at the subscripts, `twice(index(u, i), b)`. The subscripts
  are over the union of the operands' index sets in order of first appearance;
- an argument that a definition reads only as an array, `total(twice(u, b))`,
  becomes the `faq` of the application over that union.

An application there that reads a parameter both at the element and as a whole
refers to the definition's cellwise variant, as the lift's does: a parameter `p`
read both ways is read in the value positions through a parameter of its own,
`p_cell`, which the reference binds to the element, and `p` to the array. A
producer that keeps references names the variants it writes `D.cell_<p>`
(`D.cell_<p>,<q>` for more than one parameter).

- **Scalar definition** (its body is a scalar). For each parameter `p` read in
  a value position, `∂D/∂p` is the derivative of the body with respect to the
  bare parameter, by the rules of this section, written as the derived
  definition `D.d_p` over the parameters of D it reads. A reference
  differentiates as

      d[D(B)] = Σ_p  D.d_p(B) · d[B[p]]

  over the parameters whose argument holds the site: a reference to the
  derived definition with the same arguments, times the derivative of the
  argument. A derivative that simplifies to a single literal or name is
  written as that leaf, and a lone reference as itself; a derived body that
  differentiates through another definition holds a reference to that one's
  derived definition. Inside a body, two parameters are independent: an
  array parameter read at a subscript that depends on the site parameter is
  piecewise constant in it (the `index` rule of §3.2). An ARRAY parameter
  (one the body reads through `index`, as a `faq` operand or a `makearray`
  value) whose argument holds the site is read through its **sites**: the
  bands of the body with respect to the parameter, as for an array
  definition below but with no rows (each band's column index is a site's
  subscript in D's parameter names; a sum around the site inside the body
  is a contracted dimension, its filter the band's `where`; a site of a
  definition the body passes the parameter to whole counts as the body's).
  Band k's coefficient, when not a leaf or a lone reference, is the derived
  definition `D.d_p.s<k>@<shape>` over the parameters of D it reads and the
  contracted index names it reads, sorted (`<shape>` as below). The bands
  are numbered in the order of their sites, the code-point order of each
  site's canonical JSON (`index(p, …)` in D's names), identical bands
  merged. While those bands are read, D's value parameters are index names
  (a site `p[k]` with `k` a parameter is a column `k`, not a value); at the
  use, a column that reads a value once bound is lifted one-hot (§3.2).
  The use reads the reference as an intermediate, as an array reference
  below: its derivative is that band list bound to the use and composed
  with the arguments' bands, an argument that is an array expression by
  the chain rule.
- **Array definition** (its body is a `faq` or `makearray` array: a stencil).
  Its bands with respect to each parameter are computed once per binding
  shape (array arguments' extents, structural literals) in the body's own
  index space (§4: rows over its cells, which are a `faq` body's range values
  or a `makearray`'s positions); each coefficient that is not a leaf or a
  lone reference is the derived definition `D.d_p.b<k>@<shape>` over the
  parameters of D it reads and the band's row and contracted index names it
  reads, sorted. `<shape>` is the binding shape: per array or structural
  parameter of D, in parameter order, its argument's extents joined by `x`
  (`6x4`) or its literal, comma-separated (`D.d_f.b2@6x4,3`). Band k at one
  shape and band k at another are different definitions (a band empty at one
  extent shifts the numbering, and a structural literal may reach a
  coefficient), so a definition used at several binding shapes is supported:
  it has derived definitions for each, and no two of them share a name. As for a
  scalar definition, D's value parameters are index names while its bands are
  read: a field read at an index the use binds to a number, `f[k, n]` at
  `n = 3`, is the column `(k, 3)` there, with no loop over that axis, and a
  column that reads a value once bound is lifted one-hot (§3.2). A use reads the array as an intermediate: the bands of the
  enclosing expression with respect to that array (whose columns are its
  cells) are composed with its own bands bound to the use's arguments and
  composed with the arguments' bands — inner row names read the outer
  column indices, coefficients multiply, contractions concatenate, and the
  inner row box joins the guard, decided over the outer box (§2.2). A read
  `index(ref, e…)` names positions (esm-spec §4.3.3) and D's bands the
  body's own index values: along a dim whose range starts at `lo`, the column
  is `e + lo - 1`, and a derivative that keeps the read keeps `e`. The
  definition's body is never written out in its place.
- **Adjoint definition** (the transpose of an array definition's bands,
  written by a `Jᵀλ` document, §9.3). For an array definition D, a
  parameter `p` and a binding shape, `D.vjp_p@<shape>` (`<shape>` as above)
  is a definition over the parameters of D its body reads, in D's order,
  followed by one cotangent parameter.
  In its name, `p` escapes `%`, `.` and `@` as `%25`, `%2E` and `%40`,
  respectively, so scoped parameters can be recovered from the name.
  Its cotangent parameter is `cot`, with `_` appended until clear of D's
  parameter names and of the names read by its nonzero bands for `p`
  (row and contracted names and names in their coefficients, column indices
  and `where`). Use output-index names `_j1 … _jn` (one per dimension of
  `p`), each with `_` appended until clear of the same names and of `cot`.
  Bands with a literal-zero coefficient after normalization are omitted
  from both the definition and its structural support. Each remaining
  band `k` of D with respect to `p` at that shape (in order, coefficients
  written generically, `D.d_p.b<k>@<shape>` with its own parameter and
  index names) contributes `a_k · index(cot, ρ_k)` (`ifelse(index(cot,
  ρ_k) == 0, 0, a_k · index(cot, ρ_k))` in `D.vjp_p.strong@<shape>`, §9.1
  guards), under the gate of its coefficient's inactive branches (§9.1,
  structural support), to the cells of `p` its column indices read:
  - `p` an array parameter of extents `n` (in the binding shape): each
    column index must be a distinct row name `r_d` shifted by an integer
    literal `c_d` (`r_d`, `r_d + c_d`, `r_d - c_d`) or an integer literal,
    so cell `J` reads row point `r_d = J_d - c_d` (§9.3's gather form). The
    band's cells are its box shifted by `c` and clipped to `n`; a band
    with an empty range or no cell in extent contributes nothing. A
    contribution reading other row names or contracted names is reduced
    by a scalar `faq` over them (`output_idx: []`, ranges the band's,
    row names before contracted names), and a contracted name the
    coefficient does not read leaves the definition undefined. The body
    is a `makearray` of `0.0` over `n` with one further region per cell of
    the grid the band boxes' bounds cut `n` into that some box holds, in
    lexicographic order of their lower corners: a `faq` with output
    indices `_j1 … _jn` over the cell whose `expr` is the sum of the
    contributions of the bands holding it, in band order.
  - `p` a value parameter: the sum of the band contributions in band
    order, each reduced over its names by a scalar `faq` when it has any.

  Both sums use one flat n-ary `+` for multiple terms, as in §9.1.

  Its description is `the transpose of ∂D/∂p`. It is defined only when
  some band contributes, and no band has a `where`, a join or a column
  index of another form; otherwise a use of D is composed (§9.1, use
  nodes). Like every derived definition, a document that names one can be
  read again: the definition is regenerated from its name.
- **Stencil nodes.** A stencil written with scalar definitions evaluates
  some of them at several of its cells: a flux-form operator evaluates each
  face's flux in the two cells it separates. A `Jᵀλ` document (§9.3) reads
  an array definition D at binding shape `<shape>` through its **stencil
  nodes**: the scalar definitions D's cells share, each held as an array.

  *Regions.* D's body, its structural parameters replaced by their literals,
  is one region (over its whole extent) or a `makearray`'s. Each region's
  value is a literal, a `faq` whose output indices are names, each with a
  range, an array definition's reference with bare-name or literal bindings
  whose body is (in turn) such a `faq`, or any other expression but a
  `makearray` or a `const` (one value for the region's cells). A `faq`'s
  region is its output indices' ranges. With a region of another form, or one
  whose `faq` reads a parameter bound to a name of D that is also an index of
  the `faq` or of one inside it (it cannot be written over D's names), D has
  no stencil nodes. Row dimension `d` of a cell is written `§d` below.

  *References met.* From each region's expression, each reference to a scalar
  definition S is met with its arguments, over D's parameters and the row
  dimensions: a reference inside S's body is met with S's parameters
  replaced by S's arguments. Arguments only are composed, never a body. The
  regions are read in order, a `faq`'s expression before its `filter`, an
  expression depth first in argument order, and a reference's arguments
  (parameters in code-point order) before the reference. In
  the arguments, `§d + c` (`c` the sum of integer literals `+` and `-` add)
  is an offset `c` along `d`. A constant index of axis `a` of an array
  parameter `p` is, in a region one cell thick along `d` (at `r`), the offset
  `c - r` along `d`, when every index of axis `a` of `p` of the form
  `row name + literal` in D's region expressions reads row dimension `d`;
  otherwise it is a literal.

  A reference is **unplaceable** when it is under the second or third
  argument of an `ifelse`, in a `filter`, in the expression of a `faq` with
  a contracted name or with a `filter` that reads one of its index names (the
  cells it leaves out may be ones the expression cannot be evaluated at),
  inside a `faq`, a `makearray`, a whole array read at an
  index or an array reference's binding, when S has a structural parameter,
  or when an argument holds a `faq`, a `makearray`, a `const` or an `index`
  of anything but an array parameter of D; so is every reference met inside
  an unplaceable one.

  *Classes.* References to S whose arguments are equal once each dimension's
  offsets are shifted by their least are one class. A reference evaluated at
  the cells `B` with least offsets `b` evaluates its class at the
  coordinates `B + b`; along a dimension its arguments do not read, at the
  class's one coordinate: the least row index at which it is met.

  *Selection.* The definitions met are decided in order, each after every
  definition whose body references it (code-point least first). S is a
  stencil node when none of its references is unplaceable, some class reads a
  row dimension, and a coordinate of a class is evaluated by two different
  references: from different readers, from different regions of D or parts
  (below) of a reader's classes, or with different `b`; but not when its array
  would read itself: S is reached from the definitions its references'
  arguments or its body hold, going from each definition to those its body
  references and, from a stencil node, to those its references' arguments
  hold too (a limiter applied to its own value). A reference to an array
  definition is evaluated as written, and stencil nodes are never read inside
  it. The reader of a reference is D, or the nearest stencil
  node it is met inside. The references inside a stencil node's body are met
  once per class part (below), at the part's coordinates; those inside any
  other definition once per reference to it, with its reader. A definition
  evaluated once per cell is not a stencil node, except a repeated value:

  *Repeated values.* A stencil node S whose body computes a value more than
  once reads it by a definition of its own, so that it, too, is an array with
  one cotangent and the partials of S with respect to its several parameters
  do not each compute it. The body's operator nodes are taken innermost first
  (arguments in order, depth first, each distinct expression, by canonical
  JSON, once). One is a repeated value when it occurs at two places or more
  (an occurrence inside a repeated occurrence of a larger expression counted
  once), reads a parameter of S, is not the whole body, no occurrence is
  under the second or third argument of an `ifelse` or inside a `faq`, a
  `makearray`, a `const`, an `index` or a reference, it is none of these
  itself, and it holds at least 10 operations: its operator nodes, but
  for those of an `index`, of a reference and of the repeated values already
  named inside it. The `k`-th is `S.part<k>`: its body the expression with
  the repeated values inside it, and S's body with every one outside it,
  written as their references (parameters bound to the same names of S). In
  this section S's body is that form when S is a stencil node, and
  `S.part<k>` is met inside it as any definition is; it is a stencil node
  whenever none of its references is unplaceable and some class reads a row
  dimension. A definition of the source is never rewritten, and two
  definitions never share a value: this names what one authored body writes
  twice, not equal parts of a composed expression.

  *Placement.* A class's coordinates are cut into **parts**: disjoint boxes
  (the cells of the grid the boxes' bounds cut, neighbours merged along the
  last dimension, then along each earlier one), two in one part when a chain
  of boxes joins them, each touching the next at a face, an edge or a corner.
  Parts are listed by class in the order met, then by first box. The part
  with the most cells (the first such) is placed at its coordinates. Each
  other part in turn is shifted, along each dimension, by the difference of
  offsets (its own less the largest's) most of its indices show, over the
  parameters of S whose two arguments are an `index` of one array parameter,
  index by index where both read the dimension (ties: the least absolute
  difference, then the least), and by 0 where none does. When a cell of it is
  then taken, or the bounds of the parts placed so far and of it would hold
  more than twice their cells (a definition evaluated only at both ends of a
  row), it is shifted instead, along the dimension along which its
  bounds, times the array's present bounds along the others, hold the fewest
  cells (the first such), to end just before the array when the least row
  index its class is met at is less than the largest part's class's, else to
  start just after it. The array's dimensions are the row dimensions some
  class reads, its extents the bounds of the parts, and its cells start at 1.

  *Definitions.* With the stencil nodes in code-point order, the `k`-th is
  read through the parameter `_n<k>` (`_` appended until clear of D's
  parameters, as every name here is, and of every index name of D's regions):

  - `D.node_<S>@<shape>`: the array of S. Its body is a `makearray`: one
    region per box, in lexicographic order, equal values' boxes merged as
    above; first `0.0` over the whole extents when a cell holds no part. A
    value is a `faq` with output indices `_i<d>` whose expression is S's
    reference, its arguments read at `_i<d>` less the part's shift. A single
    region over the whole extents is the `faq` alone.
  - `D.swept@<shape>`: D's body with the stencil nodes read. A region that is
    a reference becomes `D.swept<k>@<shape>` (`k` the region's position), the
    region's `faq` over D's parameters; a region reading none is unchanged.
  - `S.part<k>`: a repeated value of S, above; its array is
    `D.node_<S>.part<k>@<shape>`.
  - `X.on@<S…>`: a scalar definition X that reaches stencil nodes, which are
    named in code-point order separated by `,`. Its parameters are X's, then
    `_n<k>` (clear also of every index name in X's body), the value of the
    `k`-th reference to a stencil node X reaches without passing another, in
    the code-point order of the references' canonical JSON over X's
    parameters. A reference inside X to a definition that reaches stencil
    nodes is to that definition's own `.on@` form.

  Parameters a body does not read are dropped (as for every derived
  definition), and a reference to a stencil node is `index(_n<k>, …)` at its
  cell. Each such definition is differentiated as D is, so the
  adjoint definitions above are those of the parts. An array definition
  whose cells share no scalar definition has none of these.
- **A reference whose bindings read an index bound around it** (an enclosing
  `faq`'s output or contracted name, as `D(k = k)` inside a row's `faq`
  over `k`) is an intermediate array over those indices, followed by its
  own dimensions if it is array-valued: its cells are the indices' range
  values, in the order they are bound (an outer `faq` first; within one,
  its range names in code-point order, then its output names not among
  them), and the enclosing expression reads it at `(s…, i…)`. Its bands
  are the reference's with the scope indices as leading row names (the
  bound arguments read them by those names); the composition is as above,
  and the reference is never expanded. A scope index whose range is not a
  static interval or index set, and an array reference with scope
  dimensions read whole rather than through `index`, are refused.

- **A `makearray` that a definition's body reads at a cell**, `index(m, i…)`
  with `m` written in place and holding the parameter differentiated: the
  body an element of an array expression has (esm-spec §9.6.11). `m` is an
  intermediate array, as an array reference above: its bands are those of an
  array expression (§3.5, a region's rows clipped where a later region
  covers it), read at the cell `i…` and composed with the body's bands with
  respect to `m`. A parameter that `m` reads by value has such bands too,
  with no column index, and so has a parameter that a scalar body reads by
  value beside `m`: its derivative may keep the read of `m`. So a column that only some regions read is in the
  structure at those cells only, and the definition is not expanded. An `m`
  that reads an index bound around it is refused.

Points, structure and values equal those of the expansion. Every derived
document carries the definitions its references reach (§8.1).

## 4. The `"jacobians"` top-level block

```json
"jacobians": {
  "<ModelName>": {
    "wrt": "states",
    "entries": [
      {
        "row": "c",
        "col": "c",
        "rows": [[2, 4], [1, 3]],
        "row_idx": ["i", "j"],
        "col_idx": [ {"op": "+", "args": ["i", 1]}, "j" ],
        "coef": {"op": "/", "args": [1, {"op": "*", "args": [2, "dx"]}]}
      }
    ],
    "structure": "banded",
    "factorization": { "...": "see §6" }
  }
}
```

Each **entry** (band) is one structured block of `∂(RHS of the equation for
row)/∂(col)`:

- `row` — a state variable name (the equation's integrated variable).
- `col` — a state (`wrt: "states"`), parameter (`wrt: "parameters"`) or
  forcing-buffer (`wrt: "forcing"`, §4.3) name, or `"t"` (`wrt: "time"`,
  §4.2).
- `rows` — a rectangular region of `row`'s index space, one inclusive
  `[lo, hi]` integer pair per dimension; `[]` for a scalar `row`.
- `row_idx` — per dimension: a free index NAME (string) ranging over the
  corresponding `rows` pair, or an integer for a singleton dimension. Names
  are local to the entry.
- `col_idx` — `col`'s index expressions, one per dimension of `col`, over the
  `row_idx` names; `[]` for a scalar `col`. Full rank: a forcing buffer's
  record axis is an ordinary dimension (§4.3).
- `coef` — a scalar Expression over the `row_idx` names, the model's
  variables and parameters, and `t`. Literals MUST be in the wire-canonical
  form of the ESM conformance rules (CONFORMANCE_SPEC §5.5.3.1: an integral,
  Int64-representable float literal is an integer literal) — producers whose
  in-memory simplification folds mixed int/float constants must normalize
  before emission, or parse round-trips and cross-binding goldens diverge.
  A non-finite literal, which JSON cannot write, is written as the quotient
  ESM spells it with: NaN as `{"op": "/", "args": [0, 0]}`, ±∞ as
  `{"op": "/", "args": [±1, 0]}`.
- `contracted` (optional) — free CONTRACTED column dimensions, each a
  `[name, lo, hi]` triple (string name, inclusive integer bounds). The names
  are local to the entry (disjoint from its `row_idx` names) and may appear
  in `col_idx` and `coef`. Produced by differentiating through a
  `reduce: "+"` faq node whose gathered column depends on a contracted
  index (`u[j]`, `u[i+k]`, a `conn[]`-table gather): the sum over the
  contraction materializes as accumulation over the contracted points.
  Absent or `[]` for ordinary entries. When a contracted site's column does
  NOT depend on any contracted index, producers SHOULD instead emit an
  ordinary entry whose `coef` is a scalar `reduce: "+"` faq node over the
  contraction — keeping the entry count independent of the contraction
  extent.
  The same holds for each contracted index alone: a first-order entry's
  `contracted` MUST list only names its `col_idx` (or its `join`, §3.5)
  reads. A contracted index the column
  does not read (one a composition carried along: a transfer's `κ` through a
  recurrence, §4.5, or a contraction of a named step's composed band,
  §4.6) is summed into the coefficient instead — `coef` becomes the
  `reduce: "+"` faq node over those indices (their ranges as in
  `contracted`), whose `filter` is the conjunction of the `where` conjuncts
  that read any of them. Those conjuncts leave `where`, which keeps the
  rest and one more conjunct, `faq{output_idx: [], ranges: <the same>,
  reduce: "+", filter: <the same>, expr: 1} >= 1`: the point holds where
  some folded index tuple meets them, so the entry's points are exactly
  those of the entry before folding. Where no conjunct reads them and the
  coefficient does not either, the sum is the coefficient times the number
  of index tuples. A structure-only entry (§2.1) drops the same indices and
  takes the same `where`. Its band field is then sized by its rows and the
  remaining contracted names alone. Operator references in `coef` are kept
  (§3.6): the sum is written around the coefficient.
- `where` (optional) — an exact point predicate: a boolean Expression over
  the entry's `row_idx` and `contracted` names, literals, folded
  metaparameters, `const` gathers and `faq` reductions of these over index
  names of their own (the count of folded contracted indices, under
  `contracted`), never a state, parameter or forcing
  value. A point contributes iff it holds. Produced by a filtered faq
  node's window that no box can express (§3.5: the triangular `gk < gke` of
  a level scan, or a `const` mask `mask[j] == 1`), and by the composition
  through a recurrence (§4.5); producers SHOULD split boxes at affine
  breakpoints first, so a rectangular window never needs one. A conjunct
  that gathers through a `const` table is index-only, hence exact, but has
  no affine breakpoint: it always stays in `where`, and a consumer folds the
  gather at each point as it does in `col_idx`. Absent for every other
  entry.
- `join`, `join_ranges` (optional, together) — the relational join of the
  faq node the entry was read off (§3.5): `join` its clauses verbatim,
  `join_ranges` an object from each of the entry's row or contracted names
  the join reads to its range in that node (`{"from": <set>}` kept). A
  point contributes iff it holds AND the join admits the tuple of its
  names. The box on a joined name is that range's whole extent.

**Meaning.** For every index point `r` in `rows` AND every point `c` of the
`contracted` box (the empty product when absent) at which `where(r, c)`
holds (every point when it is absent),

```
J[ row[r], col[col_idx(r, c)] ] += coef(r, c)
```

Entries are additive: multiple entries — and multiple contracted points of
ONE entry — may target the same (row, col) pair.
On the `states` and `parameters` axes, a `col_idx(r)` that falls outside
`col`'s declared extent contributes nothing (it denotes a boundary/ghost read,
such as a face coefficient `K[i+1]` read beside `c[i+1]`, that is not a
column). On the `forcing` axis a column is a cell of a live buffer and there
is no ghost read: a column that does not resolve to a cell of `col` is an
error, and a consumer MUST refuse the block rather than skip the point.

`structure` (optional, derived): `"block_diagonal"` | `"banded"` |
`"general"` | `"column_block"` | `"cell_block"` — a *classification* of the
exact pattern for consumers choosing a matrix type; the pattern itself is
always recoverable from the entries. `"block_diagonal"` and `"banded"` are
POSITIONAL: they read each entry's column index against its row index
dimension by dimension at the same position, since their consumers (the
lane-block scatter plan of §8, the block-diagonal plan of §6) pair a row
cell with the column cell at the same storage position. An entry is
compared only when its column variable lies over its row variable's index
sets in the same order (always when either variable's index-set names are
not known), so that pairing by position is pairing by index-set name as
esm-spec §4.3.4 aligns operands. So an entry whose column and row have
different ranks (a variable over `cell` reading one over `cell × salt`),
whose column is over an index set its row is not (a variable over
`cell × salt` reading one over `cell × el` at the same index expressions),
or whose column is over the row's index sets in another order (a variable
over `x × y` reading one over `y × x` at `[j, i]`, whose column cell is not
its row cell by storage position) is neither: the Jacobian is `"general"`
unless cell axes make it `"cell_block"`, the one class whose plan pairs
dimensions by index-set name. `"column_block"` is reported only when the producer is
told a column axis (an index-set name, e.g. by an integrator's locality
pass: a name carries no vertical meaning by itself), in place of `"banded"`
or `"general"`, when every coupling stays within one LINE along it: every
entry couples two array states of one common shape that holds the axis
once, and at every point the column equals the row in every other
dimension (a point past the axis's extent is a ghost read). Its §6 plan
names the per-line pattern.
`"cell_block"` is reported only when the producer is told cell axes
(index-set names, e.g. by an integrator's locality pass), in place of
`"banded"` or `"general"` and before `"column_block"`, when every coupling
stays inside one CELL of those axes: every row and column variable is an
array whose shape holds each cell axis exactly once, and at every point the
column's index on each cell axis equals the row's, the axes paired by
index-set name (so variables of different ranks and dimension orders pair;
a point past its column variable's extent is a ghost read). The matrix is
then one identically patterned block per cell, holding every element of
every variable along its other axes (a species or salt axis summed inside
the cell). Its §6 plan names the block. A producer emitting a block is told
the cell axes as it is told a column axis, and the emitted `structure` and
`factorization` are then the class and plan the classification and the
planner give with the same cell axes.
Omitted, with `factorization`, on the `parameters` and `forcing` axes: the
classes describe square matrices.

`columns` (required when `wrt` is `"parameters"` or `"forcing"`, absent
otherwise): the axis's column variables, `[{"name": …, "shape": [n₁, …]}]`
with integer extents (`[]` for a scalar), sorted by name — every variable of
the axis, whether or not an entry reads it. It fixes the **canonical column
ordinal**: the variables in this order, each one's cells column-major (first
index fastest), so a consumer can size and order the column space without
the source document. Each binding maps the ordinal onto its own memory.

`auxiliary` (present only on a single-axis block whose coefficients read a
recurrence's transfer variable, §4.5): `[{"name": …, "shape": [...],
"rhs": <Expression>}]`, one per such recurrence in equation order — each a
recurrence definition `name ~ rhs` of the declared `shape` (index-set
names). A consumer evaluates them, with the source document's own observed
and esm-spec §4.3.1.1's recurrence semantics, before any coefficient.
`recurrences` (a pair block through a recurrence, §4.5): `[{"name": …,
"dim": d}]`.
`intermediates` (present only on a block whose coefficients read a named
intermediate: a time companion, §4.2, or a named step of another axis,
§4.6): `[{"name": …, "of": …, "rhs": <Expression>}]`, one per intermediate
some coefficient or `where` reads, directly or through another
intermediate's `rhs`, in the code-point order of `of`, then of `name` — each
the definition `name ~ rhs` of an intermediate of observed `of`: a time
companion has `of`'s shape; a named step of another axis has the
dimensions its definition gives (§4.6). A consumer evaluates them, with the
source document's own observed, before any coefficient.

**Several axes per model.** `jacobians.<ModelName>` MAY be an ARRAY of
blocks with pairwise-distinct `wrt` instead of one block, so a producer
writing several axes of one operator need not write several documents. A
single object stays legal, and a consumer MUST accept both forms. A block
whose `wrt` is an axis pair holds second-order entries (§4.4); it is distinct
from every single-axis block and from the pair's reverse.

**Round-trip.** The block is derived data: producers MUST be able to
regenerate it from the document, and `Expand(document)` conformance (§9.6.4)
is unaffected by its presence.

### 4.1 Shared coefficient fragments: `expression_templates`

Limiter-heavy schemes (minmod, superbee, PPM) produce coefficient
expressions whose subtrees repeat heavily across entries. A block MAY carry
an `expression_templates` field factoring them out:

```json
"jacobians": {
  "<ModelName>": {
    "wrt": "states",
    "expression_templates": {
      "jt1": { "params": [], "body": { "op": "...", "args": ["..."] } }
    },
    "entries": [ { "coef": {"op": "apply_expression_template",
                            "args": [], "name": "jt1"}, "...": "..." } ]
  }
}
```

Each entry is a **zero-parameter, match-less** template in the sense of
esm-spec §9.6 (`params` MUST be `[]`; no `match` field): a fixed named
fragment whose expansion is pure syntactic substitution of `body` for the
`apply_expression_template` reference. Free index names in a `body` (entry
`row_idx` names) re-bind at the reference site — extraction is exact subtree
factoring, not hygienic abstraction.

- References may appear in entry `coef` (and, in principle, `col_idx`)
  expressions and inside other template bodies. The reference graph MUST be
  acyclic (it is, by construction, when templates are extracted by strict
  subtree containment).
- Consumers MUST expand all references before evaluating a coefficient; a
  reference to a name absent from the block's `expression_templates` is an
  error.
- The field is an emission-size optimization only: a block with templates
  and its fully-expanded form denote the same Jacobian. The producers of this
  repository no longer write it (nor hoist the evaluation document, §8.1):
  coefficients keep the source's operator references (§3.6) instead, and
  nothing is deduplicated after the fact. Consumers still read it. The rule
  below describes what earlier producers wrote.

**Extraction rule.** The same rule picks a block's templates and the
hoisted observed of an evaluation or product document (§8.1, §9.1). Its
inputs are the coefficients, in entry order, and a threshold `min_nodes`
(the producer option `cse_min_nodes`, default 12).

1. *Distinct subtrees.* Two subtrees are the same when they serialize to
   the same stable JSON (§5 item 2), except that an integer leaf is never
   the same as a float leaf (`1` and `1.0` differ), `0.0` and `-0.0`
   differ, and every NaN is the same. A node's *child slots* are, in this
   order: the elements of `args`; `lower`; `upper`; `expr`; `filter`; the
   elements of `values`; `key`; the
   entries of `bindings` by ascending key (absent fields contribute none).
   Expressions in any other field (for example inside `ranges`) are part of
   the node itself, not child slots. The size `|s|` of a distinct subtree
   `s` is its number of AST nodes, leaves included, counted through child
   slots.
2. *Visiting order.* Number the distinct subtrees in first-encounter
   post-order over the coefficients in entry order: a node's child slots in
   the order of item 1, every node after its children. This order is fixed
   by the format, not by any binding's traversal, so the numbering is the
   same in every binding. Visit the distinct subtrees once each, by
   decreasing size, equal sizes by that number.
3. *Remaining count.* The count of `s` is the number of coefficients that
   are `s`, plus, for every distinct subtree `p` with `s` in a child slot,
   once per such slot: `1` when `p` was extracted, else the count of `p`.
   Every such `p` is larger than `s`, so it was visited, and its count and
   decision are final. This is the number of occurrences of `s` left once
   every larger extracted subtree has been replaced by a reference and its
   body kept once.
4. *Extraction.* `s` is extracted when it is an operator node other than
   `apply_expression_template` (including an operator node with no child
   slots), `|s| ≥ min_nodes`, and its count is at least 2. The `k`-th extracted subtree in visiting order is named
   `<prefix><k>`: `jt<k>` in a block, `Jcse<k>` in a derived document (with
   `x` appended to `Jcse` until no variable of the source has a name that
   starts with the prefix).
5. *Rewriting.* Every occurrence of an extracted subtree in a child slot
   of a coefficient or of the body of a larger extracted subtree (or that is
   a whole coefficient) becomes a reference to it;
   its own body is the subtree with its children rewritten. A body
   therefore references only subtrees named after it, and the reference
   graph is acyclic. Templates are listed in name order.

Equal sizes cannot contain one another, so the order among them decides
only the names, not what is extracted. The rule is the fixed point of
greedily extracting the largest repeated subtree round by round, computed
in one pass over the distinct subtrees.

### 4.2 Time-derivative bands (`wrt: "time"`)

A block with `"wrt": "time"` carries `f_t = ∂f/∂t`, the derivative of the
right-hand side with respect to the independent variable — the term a
Rosenbrock stage adds when `f` depends on `t` explicitly. Its single column
is the scalar site `t`, so every entry has `"col": "t"`, `"col_idx": []` and
no `contracted` dimensions; `rows`, `row_idx` and `coef` are as for state
bands. The meaning is §4's with `J` an `N × 1` matrix: for every point `r`
of `rows`, `f_t[row[r]] += coef(r)`. Entry order is the state bands' order —
equation order, and the single column within each equation.

**Coverage (normative).**

- Every explicit occurrence of `t` in a right-hand side is differentiated,
  including occurrences inside the observed it reads: a producer MUST follow
  every observed variable that **moves with `t`** — one whose definition
  reads `t`, or reads such an observed, transitively. It follows each one
  through its **time companion** (below), not by inlining it. Like the state
  and parameter axes, the time axis prunes the rest, from the seed `{t}`:
  an observed that reads `t` neither directly nor through another observed
  is constant here, because `f_t` holds every parameter fixed (below),
  data-fed parameters and forcing buffers included. Its read stays an
  opaque read and its definition is never differentiated, however it is
  built (a regrid, a geometry table, a mixed-rank broadcast). Operator
  references are not expanded: an observed defined by a reference is
  followed when a binding moves with `t`, and differentiated through the
  reference by the chain rule (§3.4, §3.6).
- An observed read at a cell, `index(x, i…)`, whose definition is an
  elementwise expression of arrays (declared with or without a shape,
  esm-spec §4.3.4) is followed as that definition read at the cell: each
  array operand indexed at the cell, scalars unchanged. An array operand is
  aligned with the observed **by index-set name** when both declare their
  index sets, as esm-spec §4.3.4 aligns an array-level expression: the
  operand's k-th dimension on index set X takes the index of the observed's
  k-th dimension on X, so an operand over a subset of the observed's index
  sets is read at those indices and repeats along the others, and one over
  the observed's index sets in another order is read in its own order
  (`w[i, j] = c[i, j]·q[j] + k[i] + r[j, i]`). An operand whose index sets
  are not known (a `faq`, a `makearray`, an operator reference, an observed
  declared without a shape whose index sets are not given by the rule
  below, a variable with a dimension given by an integer extent) MUST have
  the read's rank and is aligned by position, and an
  `index` inside the definition MUST select a scalar (its arity is its
  operand's rank). A synthetic index set of the pointwise lift
  (`_liftdim<d>_<extent>`, esm-spec §10.5) names an anonymous dimension of
  known extent, not one shared by name with the rest of the document: a
  variable over one is treated as having unknown index sets and aligns by
  position. An observed declared without a shape and defined by a bare
  elementwise equation whose array operands all name their index sets (the
  operators above, an `index` selecting a scalar, scalars) spans the union
  of those index sets in order of first appearance (esm-spec §4.3.4:
  `src = Ea + Eb` with `Ea: [x]`, `Eb: [x, y]` spans `[x, y]`), and has
  those index sets and their extents wherever it is read. A producer
  refuses what it cannot read at a cell rather than
  guess: a read whose arity is not the rank of the observed's declared
  shape, an operand over an index set the observed is not shaped over, an
  operand of lower rank whose index sets, or the observed's, are not known,
  an observed declared without a shape whose operands differ in rank
  anywhere in its definition and whose index sets the rule above does not
  give (its shape is not given by ranks), a partial `index`, an array
  literal,
  a shape operator, a name whose
  rank it does not know (neither declared, an observed, nor `t`), or a name
  of the definition that an index bound around the read would capture.
- **Why data may be held fixed.** A consumer that integrates with `f_t`
  (a Rosenbrock method) evaluates it within one step, and its runtime keeps
  one forcing buffer set per data epoch, resident and unchanged for the
  epoch, and ends a step at every data refresh. Within a step every data
  value is therefore constant, and the time dependence it carries — a
  provider refilling a buffer, a record bracket advancing — happens only at
  step boundaries, where no `f_t` is formed. A blend between two records
  that the model computes from `t` is an explicit occurrence of `t` and is
  followed.
- The esm:std templates of `t` differentiate through their references
  (§3.4, §3.6): the integer calendar fields to 0, `julian_day` to `1/86400`, and
  `linear` / `bilinear` of `t` to the active segment's slope.
- `f_t` is the **partial** derivative with every parameter held fixed. Time
  dependence that enters only through data — two-record forcing blend weights
  a provider sets at each refresh, parameters a `data` source updates — is
  NOT in the band list, and a consumer that needs it MUST account for it
  itself (for example by not stepping across a data refresh). Bands with
  respect to forcing values are the forcing axis (§4.3). A blend weight
  that the model computes from `t` (a `frac` expression) is an explicit
  occurrence and IS covered.

**Time companions (normative).** The chain through the observed that move
with `t` is kept as named steps: each such observed's time derivative is
written once, as its own derived observed, and every band reads it there.
An observed is never inlined into the rows that read it and then
differentiated again in each of them.

- *Which observed.* The observed that move with `t` (above; recurrences,
  §4.5, are never among them) minus those a column index needs at build
  time (the subscript clause of §4.3's inlining rule: an observed read
  through an `index` subscript, or read by such an observed's body, to a
  fixpoint over the equations and the bodies of the moving observed). Those
  few are inlined, as on every other axis. Each remaining observed `o` is a
  **column** of the time pass beside `t`, and has a companion. Columns
  that read each other (an observed cycle that is not a recognized
  recurrence) have no companion and are refused.
- *Name.* `o`'s companion is `_dt_<o>`; for a scoped `o` = `P.v` it is
  `P._dt_<v>`, a variable of `o`'s own component. `_` is appended until the
  name is clear of every variable name, component path (`A` and `A.B` of a
  variable `A.B.v`) and index-set name of the source and of the companion
  names assigned before it. Names are assigned over every
  observed that moves with `t`, in code-point order, so a name never
  depends on which companions a block reads.
- *Shape.* `o`'s shape: its declared `shape`, or, for an observed declared
  without one, the extents its definition gives — a `faq`'s output ranges
  (each starting at 1), a `makearray`'s regions (the largest upper bound per
  dimension), an array-valued operator reference's body extents at its
  bindings (each starting at 1), else the extents its array operands share
  (an `index` at a cell is a scalar). A producer MUST refuse an observed
  whose extents it cannot read so: array operands of different extents
  (their union needs index-set names), an `index` with fewer indices than
  its operand's rank. A band whose column index does not read every
  dimension of `o` is refused too.
- *The bands of a row.* A row's right-hand side (only the observed a column
  index needs inlined) is differentiated with respect to `t` and to every
  companion-bearing observed it reads, columns in code-point order, by the
  ordinary calculus (§3, §3.5). Each band whose column is an observed `o`
  is composed with `o`'s companion into a band with column `t`: same rows,
  row names and `where`, coefficient the simplified `coef · _dt_o[φ…]` (the
  bare `_dt_o` for a scalar `o`), `φ` the band's column index. A column
  index not provably inside `o`'s extent over the band's box (interval
  bounds over `+`, `-`, `*`, §9.1) gates the term:
  `ifelse(and(φ_d >= 1, φ_d <= n_d, …), term, 0)` over each such dimension
  `d` in order. A band with `contracted` dimensions becomes a scalar sum:
  coefficient `faq{output_idx: [], reduce: "+", ranges: <its contracted
  ranges>, filter: <its where>, expr: term}`, and no `where` or
  `contracted` of its own, so every time band keeps its row's shape. A band
  whose companion is identically zero (one with no bands) contributes
  nothing. The bands of one row are then taken in order — the direct bands
  in `t` and the composites, by column — and bands with the same rows, row
  names and `where` are summed into the first of them (an n-ary `+` of their
  coefficients, in order); the list is re-merged and normalized as any
  band list (§2, §4).
- *The definition of a companion.* The bands of `o`'s own row are computed
  by the same rule: the right-hand side is `o` itself (a scalar `o`), or
  `faq{output_idx: [i…], ranges: [1, n]…, expr: index(o, i…)}` over its
  shape, with `o` (and the observed a column index needs) inlined; the row
  names `i…` are the output indices of `o`'s definition when it is a `faq`
  with one distinct name per dimension, else `_r<d>` clear of every name of
  the definition. So `_dt_o` is `o`'s direct derivative in `t` plus, for
  each companion-bearing `o′` it reads, `∂def_o/∂o′ · _dt_o′`. Each band's
  term is its coefficient (row names substituted), as
  `ifelse(and(<its where's conjuncts>), coef, 0)` when it has a `where`.
  A sum of one term is the term; otherwise an n-ary `+` in band order. The
  `rhs` is, for a scalar `o`, the sum of its bands' terms. For an array
  `o` whose every band covers the whole shape (no pinned dimension), it is
  one `faq{output_idx: [r…], ranges: {r_d: [1, n_d]}, expr: <sum>}`. The
  row names `r…` are the bands' own when every band has the same, all
  named; else `_r<d>`, `_` appended until clear of every name the bands
  hold. Otherwise some band's region (its box, a pinned dimension `c` as
  `[c, c]`) is narrower than the shape, and the region is written as a
  region, never as a whole-shape `ifelse` gate on the row names (a reader
  built per cell, such as a lane program, cannot follow a gate that reads
  another cell along its lane axis): the boxes are cut at every box's
  bounds (`lo` and `hi + 1` on each dimension, with `1` and `n_d + 1`) into
  disjoint cells, and each cell some band covers is a region whose value is
  `faq{output_idx: [r…], ranges: <the cell>, expr: <sum of the covering
  bands' terms>}`, in lexicographic order of the cells, the first dimension
  slowest. Where the cells do not cover the shape, a first region over the
  whole shape holds `0`. The `rhs` is that `makearray` read at each cell of
  the shape: `faq{output_idx: [m…], ranges: {m_d: [1, n_d]}, expr:
  index(makearray(…), m…)}`, the names `_m<d>` with `_` appended until
  clear of every name of the regions' values, so the definition is still
  one array aggregate.
- *Where they appear.* Entries' coefficients read companions by name; the
  block carries every companion read, directly or through another
  companion's definition, in its `intermediates` field (§4), and the
  evaluation document (§8.1) and every product document of the time axis
  (§9.1) declare them as observed. The band list itself (an entries list,
  §5) carries no definitions: a producer regenerates them from the source.
- *Scope.* Companions are used on a single `"time"` axis whose pass has no
  active recurrence, and on a pair `["time", a2]` (§4.4) through no active
  recurrence, which takes `t` second, by this same rule. A pass through an
  active recurrence composes its coefficients with a transfer (§4.5), and so
  does a time pair through one: both follow the observed that move with `t`
  by inlining.

Example (`tgrad_named_steps`, abridged): `w = (t − t0)/dt − floor(…)`,
`Tb[i,k] = (1 − w)·T[1,i,k] + w·T[2,i,k]`, `kr[i,k] = A·(P[i,k]/p0)·exp(−Ea/Tb[i,k])`
and `D(c)[i,k] = −kr[i,k]·c[i,k] + …` give the single band of `c`

```json
{"row": "c", "col": "t", "rows": [[1, 3], [1, 3]], "row_idx": ["i", "k"], "col_idx": [],
 "coef": {"op": "*", "args": [{"op": "*", "args": [-1, {"op": "index", "args": ["c", "i", "k"]}]},
                              {"op": "index", "args": ["_dt_kr", "i", "k"]}]}}
```

and the companions `_dt_w = 1/dt`, `_dt_Tb[i,k] = (T[2,i,k] − T[1,i,k])·_dt_w` and
`_dt_kr[i,k] = ∂kr/∂Tb[i,k] · _dt_Tb[i,k]`, each written once.

**Autonomous systems.** An empty `"time"` entry list means `f_t ≡ 0`: no
row's right-hand side reads `t`. A consumer MAY skip evaluating `f_t` for
such a model and use the zero vector.

A `"jacobians"` block holds one `wrt`, so a model's time bands are a block
of their own: in a derived document per axis, or beside the state block in
the model's block array (§4).

### 4.3 Forcing and parameter columns (`wrt: "forcing"`, `wrt: "parameters"`)

A block with `"wrt": "forcing"` carries `∂f/∂B`, the derivative of the
right-hand side with respect to the cells of the **forcing buffers** `B` a
runtime binds and a data provider refills. A block with `"wrt": "parameters"`
carries `∂f/∂p` for every parameter outside the forcing set, scalar and
array-valued alike: an array parameter's cells (a gridded emission field,
say) are real columns, never dropped.

**The forcing set** is an input to the producer, a list of parameter names.
When none is given it is inferred: every array-valued parameter with an
`update` of kind `"data"`. A planner that builds the providers itself passes
the list explicitly (a document need not declare the update). A name that is
not a parameter of the system resolves to no buffer, and the producer MUST
fail. The two axes partition the parameters: a forcing-set member is a column
of the forcing axis only.

**The parameter set** is likewise an input: a list of parameter names, the
columns of the parameters axis. When none is given it is every parameter
outside the forcing set. A consumer that needs the gradient with respect to
a few parameters (an adjoint's `wrt` list) names them, so the producer never
differentiates with respect to the rest (a regrid's map projection, say). A
name that is not a parameter of the system, or that is in the forcing set,
MUST fail.

**Columns.** A column is `(buffer name, multi-index over the declared
shape)`, every dimension included. The canonical ordinal is §4's `columns`
order: buffers sorted by name, each column-major. Column-index expressions
MUST be closed at build time: literals, folded metaparameters, `const`
gathers, and the entry's row and contracted index names. A producer that
cannot close one (an offset read from a parameter, say) MUST fail rather than
emit an entry it cannot place. Inlining follows the state axis: only the
observed that can move with a target are inlined, seeded from the forcing set
(for `"parameters"`, from that axis's parameters), plus those a column index
reads.

**The record axis.** A provider that brackets the current time hands the
model its two bracketing records as an ordinary leading length-2 dimension of
the buffer (`F[1, …]` the floor record, `F[2, …]` its successor), and the
model writes the time blend itself. No construct is special: `index(F, 1, …)`
and `index(F, 2, …)` are distinct sites (§3), and the blend is model AST. For a
row reading `F̃ = (1 − w)·F[1, m] + w·F[2, m]` with `φ = ∂f/∂F̃` by the ordinary
rules,

```
∂f/∂F[1, m] = (1 − w)·φ        ∂f/∂F[2, m] = w·φ
```

from the `*` and `+` rules alone; the weight's own `floor` differentiates to
0 (§3.2). A non-blend read of the records, such as `(F[2, m] − F[1, m])/Δ`,
adds `±φ'/Δ` to the same two columns (entries are additive). A regrid between
the buffer and the blend is a `reduce: "+"` contraction with `const` weights,
which yields `contracted` bands over the native grid (§3.5). Producers MUST
NOT pattern-match the blend. At a record time the frac weight is exactly 0,
so the second record keeps its columns with a zero blend coefficient
(structural sparsity, §2). The weight's dependence on `t` stays on the time
axis (§4.2).

**Empty blocks.** A model that reads none of the forcing set has an empty
forcing block. So does one that reads it only where the derivative is
identically zero, such as an `ifelse` condition or the argument of a
piecewise-constant op (§3.2): structural occurrence alone is not a band.

**Meaning and use.** The block describes `∂f/∂B` at one evaluation point
`(u, B, t)`, with §4's meaning. A consumer applies its transpose by a
scatter-add over the band points, without forming a matrix: for a stage
cotangent `λ`,

```
ḡ_B[col(r, c)] += coef(u, B, t; r, c) · λ[row(r)]
```

into one accumulator per buffer, of the buffer's shape. Which dataset record
a buffer slot held at that stage, and the per-record accumulation across
provider refreshes, are runtime state that the consumer (an integrator's
tape) owns. They are not part of the block. A degenerate final bracket that
repeats one record in both slots maps both slots' gradients to that record,
where they sum. §9.3 gives the same scatter-add as a document an EarthSciAST
evaluator runs.

### 4.4 Second-order entries (`wrt: [a1, a2]`)

A Rosenbrock step contains `J = ∂f/∂u` at the step's start state, so its
discrete adjoint differentiates `J` itself, once per step:

```
H = ∇_{a2} Σᵢ μᵢᵀ J(u) wᵢ                (a1 = "states")
H = ∇_{a2} νᵀ f_t,   ν = Σᵢ wᵢ μᵢ         (a1 = "time"; each wᵢ a scalar)
```

with stage cotangents `μᵢ` and stage vectors `wᵢ`. A block whose `wrt` is a
pair `[a1, a2]`, `a1 ∈ {"states", "time"}` the first derivative's axis and
`a2 ∈ {"states", "parameters", "forcing"}` the second's, carries the
entries of that contraction. `["states", "states"]` serves the state
cotangent, `["states", "parameters"]` and `["states", "forcing"]` the mixed
terms of the parameter and forcing cotangents (§4.3), and `["time", ·]` the
derivative of `f_t` when the method passes it.

```json
"jacobians": { "Chem": [
  { "wrt": "states", "entries": [ … ] },
  { "wrt": ["states", "states"],
    "entries": [
      { "row": "O3", "col": "NO", "col2": "O3",
        "rows": [[1, 3]], "row_idx": ["i"],
        "col_idx": ["i"], "col2_idx": ["i"],
        "coef": {"op": "*", "args": [{"op": "index", "args": ["k1", "i"]}, -1]} } ],
    "structure": "block_diagonal" } ] }
```

**Production.** No new derivative rules. For each first-order entry `e` of
the `a1` axis, the producer differentiates `e.coef` with respect to every
site of every `a2` target, treating it as a scalar body broadcast over
`e.rows`: region clipping, re-merging of equal-coefficient entries and
singleton pinning as for any scalar body. With no recurrence active on
either axis, the first-order pass keeps its named steps (§4.6), and its
named intermediates are observed of a named-steps pass over the `a2`
targets (definitions as in the block's `intermediates`, declared without a
shape, extents their definitions'). An `a2` target `e.coef` reads is
differentiated at its sites; an observed or intermediate that moves with
`a2` (an observed rate that reads only parameters is one: opaque on the
state axis, it would otherwise hide its parameter sites) is a column whose
bands are composed with its composed `a2` bands, never inlined. Those
bands' coefficients are named steps of the `a2` pass, named after the
intermediate they step through (`_dp__du_o_1_1`, a parameters step of
`_du_o_1`); a consumer resolves the intermediates level by level, those
over source observed first. The first-order column indices lead every
band's column indices; bands of one entry and second column are combined,
merged and normalized as on a first-order row. Through an active
recurrence the first-order pass inlines the observed that move with
either axis (§4.3's seeding, over the union of the two target sets).
The non-smooth policy (§3.2) applies again — `ifelse`
differentiates branch-wise with the condition's Dirac term dropped, ties of
`max`/`min` keep the earlier argument — and the pattern is the structural,
global union over branches (§2). A piecewise-linear limiter therefore has an
empty second-order block.

**Time pairs take `t` second.** With every branch frozen (§3.2) each branch
of `f` is a smooth function, so on it the mixed partials commute:
`∂²f/∂t∂x = ∂/∂t (∂f/∂x)`. The policy freezes the same branches whichever
derivative is taken first (an `ifelse` keeps its condition, a `max`/`min` its
tie rule), so both orders give the same tensor. A pair `["time", a2]` with
no recurrence active on either axis is therefore produced with the time
derivative second: for each first-order entry `e'` of the `a2` axis (its
named steps, §4.6), in entry order, the producer
takes the time bands of `e'.coef`, broadcast over `e'.rows` with its
contracted names bound, by §4.2's rule: `t` and every observed that moves
with `t` and is not inlined are columns, in code-point order, each observed
band composed with its time companion (coefficient `coef · _dt_o[φ…]`,
gated where `φ` is not provably in `o`'s extent), the observed a column
index needs inlined into `e'.coef` first. The `a2` axis's named
intermediates `e'.coef` reads are observed of this pass (definitions as in
the block's `intermediates`, declared without a shape, their extents their
definitions'): one that moves with `t` is a column composed with its own
companion `_dt_<name>`, which the pair block's `intermediates` then
declares with it. An observed that moves only with `t` (a photolysis rate,
a blend weight) stays an opaque read in `e'.coef` and is reached through its
companion, so the chain through either is written once, not in every row.
Contracted dimensions a site under a nested sum adds (§3.5) stay
`contracted`, not summed into the coefficient: `col2_idx` may read them.
The bands of one `e'` with the same rows, row names, `col2_idx`,
`contracted` and `where` are summed into the first of them (an n-ary `+`
in order), and the list is re-merged and normalized. Each band is an entry
with `col` `"t"`, `col_idx` `[]`, `col2` `e'.col` and `col2_idx`
`e'.col_idx`. A time pair through an active recurrence is produced by the
general rule (the first pass inlining every observed that moves with either
axis), since the composition with the transfer (§4.5) reads the
coefficients.

**Entries** carry §4's fields with the same meaning, plus:

- `col2` — the second axis's variable: a state, a parameter outside the
  forcing set, or a forcing buffer.
- `col2_idx` — its index expressions over the `row_idx` and `contracted`
  names, one per dimension of `col2`; `[]` for a scalar.

`col` and `col_idx` are inherited from `e` (`"t"` and `[]` on a time pair),
and so is `contracted`; on a time pair taken `t` second, `col2_idx` and
`contracted` are `e'`'s (above). A second site inside a scalar `reduce: "+"`
coefficient whose index the column reads adds contracted dimensions by the
rule of §3.5.

**Meaning.** For every row point `r` and contracted point `c`,

```
T[ row[r], col[col_idx(r, c)], col2[col2_idx(r, c)] ] += coef(r, c)     ( = ∂²f_row / ∂col ∂col2 )
```

Entries are additive. `(r, c, s)` and `(r, s, c)` come out independently,
from distinct first-order entries; consumers MUST NOT assume either is
deduplicated, and either orientation alone is not the tensor.
An out-of-extent `col_idx` or `col2_idx` follows its axis's rule (§4): a
ghost read on `states` and `parameters`, an error on `forcing`. On the
`parameters` and `forcing` second axes `col2_idx` MUST be closed at build
time (§4.3).

**Block fields.** `columns` is the second axis's column space when `a2` is
`"parameters"` or `"forcing"` (§4's form and canonical ordinal), absent
otherwise. `structure` is `"block_diagonal"` when `a1` is `"states"`, the
first-order state block is block-diagonal and every `col2_idx` equals the
row index position by position (`col2` an array over the row's index sets
in the same order, as for the first-order class, or both scalar): the
contraction is then lane-local. Otherwise it is omitted. There is no
`factorization`. `expression_templates` (§4.1) apply unchanged.

**Contraction.** The tensor is never formed. A consumer evaluates the
coefficients at `(u, p, t)` and contracts:

```
M(r, c)          = Σᵢ μᵢ[row(r)] · wᵢ[col(r, c)]
g[col2(r, c)]   += coef(r, c) · M(r, c)
```

On a `["states", "states"]` pair the symmetry of `∇²(μᵀf)` gives an
equivalent form with no `M`, one pass per stage:
`g[col(r, c)] += μᵢ[row(r)] · coef(r, c) · wᵢ[col2(r, c)]`. Implementations
choose by cost; conformance checks both against the oracle. §9.4 gives both
forms as documents an EarthSciAST evaluator runs.

### 4.5 Recurrences (causal self-reference)

An observed `V` whose defining `faq` reads `V` itself (esm-spec §4.3.1.1)
has no inlining fixpoint. It is differentiated as an **intermediate**: the
band calculus runs on its definition as on an equation whose rows are `V`,
and on every reader with `V` as one more column. The chain rule through the
sweep is then materialized in the block (below), or left matrix-free in the
product documents (§9.7).

**Recognition.** A recurrence is an observed (§3.5's inlining sense) whose
definition — `V ~ faq{…}` or the indexed `faq{expr: V[k…]} ~ …` form — reads
`V` through `index`, or bare, at a position no `faq` around it binds `V` as an
index name. Its **frame** is the `faq`'s `output_idx` (one name per
dimension of `V`), with the `faq`'s ranges (`[1, n]` where none is given),
and its **axis** `d` is the one frame dimension at which some self-read's
index argument is not the frame name itself. A bare self-reference, a
self-read that is the identity on every dimension or that indexes fewer
dimensions, and self-reads moving along two dimensions MUST be refused.
Recurrences are listed in equation order.

**Activity.** A recurrence is **active** on a pass when its definition reads,
directly or through other observed definitions (free names, every `faq`'s
own bound names excluded), a target of the axis — of either axis on a pair's
first pass (§4.4). Every recurrence, active or not, is left out of the
inlining map: an inactive one stays an opaque read, constant with respect to
every target.

**The extended system.** On a pass with an active recurrence the producer
differentiates, in this order:

1. every state equation (equation order), with respect to the axis's
   targets AND the active recurrences — columns sorted by name, as in §4;
2. every active recurrence (recognition order): its definition, with
   respect to the same columns, as an equation whose rows are `V` over its
   frame.

A single axis composes both lists through the observed graph (named steps,
§4.6), each active recurrence a column like a target, so a coefficient reads
the named intermediates of the observed it passes through. A pair's first
pass (§4.4) instead inlines the pass's inlining map (no recurrence in it)
into both, since the second axis differentiates its coefficients again: a
producer MUST NOT reuse a single axis's pass for the first pass of a pair
`[a, a]`.

A band of `V`'s definition whose column is `V` is a **self band**. Its column
index is the row index on every dimension but the axis, where it is `k − ℓ`
with `k` the row index (or its pinned literal) and `ℓ` the **lag**: the
second argument of a binary `-` whose first is `k`, or minus the other terms
of a `+` that holds `k` once (simplified); for a pinned row `c`, `c − e`
(simplified). A self band of any other form MUST be refused, and so MUST one
whose lag simplifies to an integer literal below 1 (a read of the current or
a later cell: its term would be gated off by `ℓ >= 1`, a silent zero).

Active recurrences whose definitions read one another — a cycle among the
bands of step 2 whose row and column are two different recurrences — form
one coupled system along the axis, which no transfer per recurrence
expresses: such a pass MUST be refused, unless they are the members of one
recurrence group (below), which is one node of that check.

**Recurrence groups (esm-spec §4.3.1.2).** A group is recognised as
esm-spec §4.3.1.2 states it: a strongly connected component of two or more
observed (self-edges dropped) whose members are all array-shaped, each
internal edge carried by an `index` read and at least one read with an index
argument that is not a bare name. A component that fails this is no group
and is left to the cycle checks. Each member is a recurrence (`group` lists
the members in **within-cell order**: a member another reads at the cell
being written first, ties in equation order). All members MUST share the
frame (`output_idx` and ranges) and one axis — every read between members
moves along that dimension only — no member may be read bare, and the
same-cell reads between members MUST be acyclic; otherwise the group is
refused, naming it and §4.3.1.2. Every peer read MUST use exactly the bare
frame symbols for a same-cell read or have a lag of at least 1 throughout
its scoped index ranges. Before normalizing an offset peer read, the Rust
binding must prove that the subscript and extracted lag use exact integer
arithmetic in the evaluator's working precision. A band of a member's
definition whose column is another member is a **peer band**. Its sweep term
reads the peer's sweep variable at `k − ℓ`, or at the frame itself (no
condition) for a same-cell read. The Rust binding requires a declared shape
for recurrence members and rejects joined bands carried by the recurrence.

The transfer of a group is a block matrix: one variable `T_PQ` per ordered
member pair, `∂P[o, k] / ∂(source of Q at [o, j])`, named `_tr_<P>_<Q>`
(assigned with the single transfers, in recognition order, row member
outer), of `P`'s shape followed by the axis:

```
T_PQ[o…, k, j] = [P == Q] ifelse(k == j, 1, 0) + Σ_R Σ_{bands of P on R} term(T_RQ)
```

For each source member `Q` the `T_·Q` are themselves an esm-spec §4.3.1.2
group (they read one another strictly earlier, or at the cell being written
in the members' within-cell order), which EarthSciAST evaluates; `j` is shared
by the group (`_tj`, clear of every member's bands). The bands come from each
member's definition with every observed that moves with any member inlined,
as for `T_V`. `auxiliary` carries every `T_PQ` of each `Q` some coefficient
reads. In materialization `dP/dx` is, per member `Q` in within-cell order and
per band `b` of `Q`'s definition whose column is not a member (in order): the
transfer band of `(P, Q)` — `V`'s, with `_tr_<P>_<Q>` for its coefficient —
composed with `b` (through `dW/dx` first when its column is another
recurrence `W`). The tangent sweep of a member (§9.7) reads its peers' sweep
variables through the peer bands; the adjoint sweep of member `R` adds, for
each peer band of a member `P` on `R`, that band's term on `P`'s reversed
adjoint sweep, and its cotangent source leaves out every band whose row is a
member of `R`'s group.

The Rust binding implements groups; the Julia reference and the Python
binding still refuse a group as a coupled pair of recurrences (or, through
the inliner, as a cyclic observed).

**Transfer recurrence.** On each line of `V` along its axis, `dV/dx = (I −
G)⁻¹ B`, `G` the self bands and `B` the other bands of the definition. The
inverse is the **transfer** recurrence `T_V`, named `_tr_<V>` (`_` appended
until clear of every name of the source document and of the transfer names
before it), of `V`'s shape followed by its axis's once more:

```
T_V[o…, k, j] = ifelse(k == j, 1, 0) + Σ_{self bands} term
```

an esm-spec §4.3.1.1 recurrence (it reads itself at `k − ℓ`, `j` the
identity). Transfer names are assigned over every recurrence of the view, in
recognition order, active or not, so a recurrence's name is the same in every
block and in the `auxiliary` field. `j` is `_tj` (`_j` appended until clear of the frame names and of
every name in the self bands' coefficients and contracted names). Its self
bands come from `V`'s definition with every OTHER observed that moves with
`V` inlined, and every observed a column index reads (so a lag through a
constant observed is a literal), never the pass's map, so `T_V` does not
depend on the axis. The observed left as reads have a zero derivative with
respect to `V`; the self bands' coefficients read them by name. A band's **term** in any
sweep body (here and in §9.7), at frame point `F`:

- every row name of the band is replaced by `F`'s frame expression for its
  dimension; a row dimension whose frame expression is the frame name itself
  and whose box is the frame's whole range needs no condition, any other
  adds `F_m >= lo` and `F_m <= hi` (each side only where it narrows the
  frame range, for a frame name), and a pinned dimension `F_m == c`;
- a read of the sweep variable itself (a self band) is at
  `[F_o…, k − ℓ, extra…]` with the conditions `ℓ >= 1` (unless `ℓ` is an
  integer literal `≥ 1`) and `k − ℓ >= lo` (unless `ℓ` is an integer literal
  and the band's lowest row on the axis minus `ℓ` is at least `lo`);
- the band's `where` (substituted) is one more condition;
- the term is `coef · read` (a binary `*`), as `ifelse(and(conditions),
  coef · read, zero)` when there is any condition (the conditions in the
  order above), summed over the band's contracted names by a scalar `faq`
  (`output_idx: []`, the contracted ranges) when it has any.

The body is one n-ary `+` over its terms in band order (§9.1; the
`ifelse(k == j, …)` first); `T_V`'s zero is the integer `0`, and its whole
definition takes wire-canonical literals (§4). Each `ifelse` selects its
branch before evaluating it (esm-spec §4.3.1.1), so no guarded self-read is
ever evaluated off the axis.

**Materialization (single-axis blocks).** The block's entries are the state
bands whose column is a target, plus each state band reading `V` composed
with `dV/dx`, where `dV/dx` is, per band `b` of `V`'s definition in order (no
self band): the transfer band of `V` composed with `b` when `b`'s column is a
target, and with `b` composed with `dW/dx` (each in order) when it is another
recurrence `W`. The **transfer band** of `V` has rows `V` over its frame
(row names the frame names), one contracted name `κ` = `<k>_t` (`_t`
appended until clear of the frame) over the axis range, column `V` at the
frame with `κ` on the axis, coefficient `_tr_<V>[frame…, κ]` (`κ` last), and
`where` `κ <= k`.

The **composition** of `outer` (rows `R`, column `V` at `φ`) with `inner`
(rows `V`, column `x`):

1. an outer row or contracted name that `inner` reads free (a name of its
   coefficient, column indices or `where` that is none of its row or
   contracted names, e.g. a parameter spelled like the transfer band's `κ`)
   is renamed `<name>_c` throughout `outer` (`_c` appended until clear of
   both bands and of the names chosen before it); then an inner contracted
   name that occurs in `outer` is renamed the same way; the composite's
   contracted names are the outer's, then the inner's;
2. each inner row name becomes the outer column index `φ_m` of its
   dimension; for each dimension, with `[lo, hi]` the inner row range (or its
   pinned literal) intersected with `[1, shape_m]` (a ghost read of `V`
   contributes nothing), unless `φ_m`'s span over the outer box (a literal, a
   bare name, a name `±` a literal, or a literal `−` a name) lies inside
   `[lo, hi]`: a bare outer row or contracted name has its range intersected,
   any other `φ_m` adds `φ_m == lo` (when `lo == hi`) or `lo <= φ_m`,
   `φ_m <= hi` to the composite's `where`;
3. the column index is inner's, substituted; the coefficient is the
   simplified guarded product of `outer.coef` and `inner.coef`
   (substituted), `G(outer.coef, y)` with `y = inner.coef`. A **guard** is
   an `ifelse` with a literal-zero branch; an expression **holds** one when
   it is one, or is a sum, difference, negation or product one of whose
   terms or factors holds one, a quotient whose numerator holds one, or an
   `ifelse` one of whose branches holds one. `G(e, y)` is, in the first
   case that applies:
   - `e` a guard, or an `ifelse` a branch of which holds a guard: the
     product taken inside each of its branches, `ifelse(c, a, b) · y` →
     `ifelse(c, G(a, y), G(b, y))` (`ifelse(c, a, 0) · y` → `ifelse(c, G(a,
     y), 0)`; `ifelse(c₂, g₁ + g₂, d) · y` → `ifelse(c₂, G(g₁, y) + G(g₂,
     y), d · y)`);
   - `e` a product one of whose factors is a guard (the first such): the
     whole product taken inside that guard's branches, `x · ifelse(c, a, 0)
     · z · y` → `ifelse(c, G(x · a · z, y), 0)`;
   - `e` a product one of whose factors holds a guard (the first such):
     `G` of that factor in its place, `x · (g₁ + g₂) · y` → `x · G(g₁ +
     g₂, y)`;
   - `e` a quotient whose numerator holds a guard: `G(n, y) / d`;
   - `e` a sum, difference or negation that holds a guard: `G` of each
     term, `(g₁ − g₂) · y` → `G(g₁, y) − G(g₂, y)` (a term that holds no
     guard is the plain product `t · y`);
   - otherwise `e · y`.

   A definition's guard (`ifelse(s > 0, …/s, …)`, or a gated tendency
   `ifelse(h > h₀, div, 0)/ρ − ifelse(h > h₀, q·div, 0)` whose observed
   `div` holds `1/h`) then also guards its composed derivative where
   `inner.coef` is not finite, as differentiating the inlined right-hand
   side would (the `ifelse` rule of §3), never `0 · NaN`; `where` is outer's,
   then the conjuncts of step 2, then inner's (substituted). A `faq` inside
   inner that binds a name the substitution reads MUST be refused (capture);
4. the `where` is then decided where the box decides it, to a fixpoint:
   each conjunct (literals canonical) that is a literal is dropped if
   nonzero, and empties the band if zero; an order comparison `<=` `<` `>=`
   `>` both of whose sides have spans is dropped when it holds at every
   point, empties the band when it holds at none, and otherwise — when one
   side is a bare row or contracted name and the other a literal — tightens
   that name's range instead; an `==` of two single values is dropped or
   empties the band, and one of a bare name and a literal pins the name; a
   conjunct seen before is dropped; an empty range empties the band. The
   band is then normalized (§4's singleton pinning).

Per row equation (two equations of the same state are kept apart, in
equation order) the entries are stably sorted by column name and, within a
column, direct bands before composites; each of those keeps the order it was
produced in. On the `parameters` and `forcing` axes every composite is held
to the closed-column rule of §4.3, like the direct entries (an outer read of
`V` substitutes its index into the composite's columns). The
composites' coefficients read
`_tr_<V>`, and the block's `auxiliary` field (§4) carries the definition of
every transfer variable some coefficient reads; the evaluation document
(§8) declares them as observed (`{"type": "unknown", "shape": …}`) after the
source's equations, before any hoisted observed.

The pattern of a composite is `κ ≤ k` along the line: the lower triangle,
the closure of the lag graph when some lag is 1 and a structural superset
otherwise (§2 allows a superset; it is never probed). A forward sweep
composed with a reversed one (a Thomas solve's back substitution on the
reversed axis) is dense on the line; an axis that is not a state axis (an
iteration counter) leaves the pattern pointwise. The structure class and the
`column_block` plan (§6) read these points like any other.

**Second order.** A pair through an active recurrence (§4.4) differentiates
the extended system of its first pass — rows the states then the active
recurrences, columns the first axis's targets and the recurrences — with
respect to the second axis's targets AND the active recurrences. Its entries
may therefore name a recurrence as `row`, `col` or `col2`: they are terms of
the chain rule through it, which only §9.7's contraction completes. Such a
block carries `recurrences` (§4: each active recurrence's `name` and its
1-based `dim`) and no `structure`.

**Fixtures.** `recurrence_sweep.esm` (§5).

### 4.6 Named steps (composition through the observed graph)

A chain of observed is never inlined into each row that reads it and then
differentiated there: that copies every observed once per path to it, and a
chain whose levels read the level below more than once grows as the number
of paths, not as its size. Each observed is differentiated once, as its own
named step, and a row reaches it by the chain rule. The time companions
(§4.2) are the time axis's case of this mechanism.

**Columns.** On an axis with targets `T` (the states, the parameter or
forcing columns, or `t`), the columns of the pass are `T` and every observed
that moves with `T` (the reader closure of §4.3's inlining rule), except the
observed a column index needs at build time (the subscript clause of §4.3,
which stay inlined, as on every axis) and the recurrences (§4.5).

**Direct bands.** A row's right-hand side, and each column observed `o`'s
own definition (the row `o` over its shape, written as a companion row is,
§4.2), are differentiated with respect to every column they read, by the
ordinary calculus (§3, §3.5), with only the observed a column index needs
inlined. Each observed's are computed once.

**Composition.** The bands of `o` onto `T` are its direct bands onto `T`
and, for each direct band onto another column observed `o′`, that band
composed with the bands of `o′` onto `T` (in column-name order). The bands
of a row are composed the same way from its direct bands. Each observed's
composed bands are computed once and reused by every reader. The
composition of an outer band (column `o′` at index `φ`) with an inner band
(rows `o′`) is §3.6's: the inner row names read `φ`, contractions
concatenate (the inner's renamed apart), the inner row box joins the
`where`, decided over the outer box (§2.2), and a read outside the inner box
contributes nothing. A composite's contracted names that its column indices
do not read are then summed into its coefficient — a scalar `faq{output_idx:
[], reduce: "+", ranges: <their ranges>, filter: <the where conjuncts that
read them, in order>, expr: coef}` — and the other conjuncts stay its
`where`, so a composite keeps only the contracted dimensions its column
reads, the form a band read off an inlined right-hand side has (§3.5).

**Narrow steps.** An array that every path from a target passes, and that
holds fewer values than the target, is a cheaper place to end the bands of
what lies behind it: fifteen salts that act on a liquid only through its
seven species need seven columns behind that point, not fifteen. On an axis
with no active recurrence, a target variable `s` of more than one entry has
at most one narrow step, the first observed `w` of those below, in the order
of its number of entries, then of the number of observed it is formed from,
then of its name (code points), for which all of these hold:

1. `w` is a column observed with a shape, holds fewer entries than `s`, and
   moves with `s`;
2. `w` sums over `s`: it has composed bands onto `s`, and each has a contracted
   dimension its column reads, no join and no `where`;
3. some column observed that moves with `s`, other than `w` and those `w` is
   formed from, has a composed band onto `w`, and none of them has a band
   onto `s`, by a path that does not pass `w`, with a contracted dimension:
   beside `w`, each of its rows reads one entry of `s` or a fixed set of
   them.

These are read from the observed graph, the shapes and the structure-only
bands (§2.1), never from a coefficient or a value, and from the source's own
observed, so every pass over an axis (a pair's second included, §4.4) takes
the same ones. The choice is one of a pair, `s` and `w`. For `s`, `w` is then
a column like a target: the bands of every observed behind `w` end on `w`
where they would pass through it to `s`. Another target that moves `w` keeps
its bands: they pass through `w` as through any observed. In a state's row,
the bands onto `w` are composed with `w`'s bands onto `s` by the composition
above and combined with the row's others, so the entries are onto the targets
alone, as without it. Where no array meets the three conditions every band is
what it is without this rule. The fixtures `narrow_step.esm` and
`narrow_step_bypassed.esm` hold one case of each, and `narrow_step_shared.esm`
an array that two targets move.

**Combination.** Within one row (a state's, or an observed's) and one
target column, bands of the same structure — the same `rows`, `row_idx`,
`col_idx`, `contracted` and `where` — reached by different paths are one
band (their coefficients summed, an n-ary `+` in the order reached); the
list is then re-merged and normalized as any band list. This keeps the work
linear in the number of observed, whatever the number of paths.

**Conditions of one sum.** In full mode the coefficient of each band so
combined has the conditions of its sums merged before the list is re-merged,
bottom up, in every `+` node with two or more arguments. The terms of a sum
are its arguments, an argument that is itself a `+` replaced by its own.
When two or more terms are an `ifelse` on structurally equal conditions,
they become one `ifelse` on that condition at the place of the first: each
branch is the sum of those terms' branches in the order of the terms,
literal zeros dropped, and is merged by the same rule. Every other term
keeps its place. A sum in which no two terms share a condition is kept as it
is written, nested sums included. Each term is evaluated under the
conditions it had, so no term is evaluated that was not; but the terms of a
sum may be added in another order, which can change the last bits of the
result. The value is exactly the same when at each point at most one term
of the sum is not zero.

**Coefficients: named intermediates.** In full mode each observed's
composed bands are written once, as named intermediate observed, and every
reader reads them. The bands of `o` (after combination) are put in their
canonical order: the code-point order of each band's structure-only entry
(§2.1: the entry without `coef`, row `o`) written as §5's stable JSON. The
band at 1-based position `k` whose coefficient is not a numeric literal is
the intermediate `_d<a>_<o>_<k>`, `a` the axis letter (`u` states, `p`
parameters, `f` forcing); for a scoped `o` = `P.v` it is `P._d<a>_<v>_<k>`,
in `o`'s component; `_` is appended until the name is clear of every
variable and index-set name of the source. Its dimensions are the band's
row names (in row order) and then contracted names that its coefficient or
`where` reads — only those, so a read of it depends on exactly what the
coefficient depends on (a rank-one term still splits, §6) and it holds no
more values than it varies over. Its value at a point is the band's
coefficient there, gated by the band's `where`: a `faq` with those names as
output indices when the band's box is the whole extent on each of them
(`[1, n_d]` for a row dimension of `o`'s shape, `[1, hi]` for a contracted
one), else the box as a region over a first region of `0` across the whole
extent, read at each cell (§4.2's form); with no dimension, the gated
coefficient itself. In the composed bands, the band's coefficient is
replaced by the read of its intermediate at those names, the bare name when
there are none; a literal coefficient is kept as it is. A
reader's composite then reads the intermediate at the composed indices, and
an intermediate's own definition reads those of the observed below it.

**Direct partials.** In full mode the direct bands of an observed `o`'s
own row onto a column observed `o′` are written over named direct partials
before they are composed, so that a partial is computed once over its own
names and not inline in every composite that multiplies it (one per band of
`o′`, each over the band's row and contracted names, which may be more than
the partial reads). In each such direct band's coefficient, each maximal
sub-term that holds no guard (§4.5's guarded product: an `ifelse` with a
literal-zero branch, or a sum, difference, negation, product, quotient
numerator or `ifelse` branch that holds one) is replaced by the read of a
named direct partial. The traversal visits each term of a sum or
difference, a negation's operand, each factor of a product, a quotient's
numerator, and each branch of an `ifelse` that holds a guard, whose
condition stays inline. It considers a quotient's denominator as a whole.
A product one of whose factors is a guard (the first such) is first written
as §4.5 composes it, with the other factors inside that guard's branches.
The coefficient keeps every `ifelse` the traversal passed. A sub-term found
under conditions is defined with them: from the innermost condition `c`
outward, the partial's definition `x` becomes `ifelse(c, x, 0)` when the
sub-term is in the true branch and `ifelse(c, 0, x)` when it is in the false
one, so a partial evaluates nothing that the coefficient would not have
evaluated. For each row or contracted name `i`, group the path's
`i == k` and `i != k` conditions with integer literals `k`. Leave the group
to the reader only when neither the sub-term nor any other condition reads
`i` and some value in the band's interval satisfies every selected branch.
For example, after testing `i == 1` and `i == 2`, the fallback keeps both
conditions on an axis of length two. A band that carries a join (§3.5) or a `where` keeps
its coefficient. Literals, names and reads `index(v, …)` of a variable at
names and integer literals stay inline. A sub-term that reads a contracted
name also stays inline if any dimension it reads would require padding.
This avoids materializing a padded row or contraction box before
composition can sum over the contracted names.
The partials of `o` are numbered `k` = 1, 2, … in the order they are named
by column `o′` in column-name order, then by direct band in band order,
then by position in the coefficient (depth first, left to right).
Partial `k` is the intermediate `_dd<a>_<o>_<k>` (`P._dd<a>_<v>_<k>` for
`o` = `P.v`), with `_` appended until it is clear of every variable and
index-set name of the source: a partial is keyed by its position, never by
comparing trees. Its dimensions and definition are those of an intermediate
of the band with the sub-term as its coefficient and no `where` (the band's
row names and then the contracted names the sub-term reads), except that
where the partial runs over the whole of every dimension, a dimension runs
over an index set by name (`{"from": X}`) when one names it: a row
dimension over the set `o`'s axis names at that position (its declared
index sets, or §4.3.4's), a contracted dimension over the set `o′`'s axis
names at the column position whose index is that name, each only when the
set's size is the dimension's extent. A partial may read its names only
through operator references, so its ranges name the sets a consumer would
otherwise find from a subscripted read. A state's row is not written over
direct partials: its composites are the band fields themselves.

There is ONE intermediate per band, never one per column and column index:
two bands of one column and column index may overlap with different `where`
conditions, and a definition summing both, read by the composite of each,
would count the overlap twice. (The time axis has one intermediate per
observed, `_dt_<o>`, because its single scalar column lets every reader
multiply by the whole derivative, §4.2.)

An intermediate, a direct partial included, is declared as an observed
with no `shape`: its definition gives its extents. The block's `intermediates` field (§4) carries every
intermediate some coefficient or `where` reads, directly or through
another's definition, in the code-point order of `of`, then of the name; the
evaluation document (§8.1) and every product document (§9.1) declare them as
observed after the source's equations.

**Scope.** The `"states"`, `"parameters"` and `"forcing"` axes compose as
above in both modes; structure-only points equal those of the inlined
right-hand side, and values agree with them. A pass through an active
recurrence composes the same way, each active recurrence a column (§4.5);
the first pass of a pair through an active recurrence inlines the observed
that move with either axis, as before; a time pair (§4.4) takes the inlined
first-order pass of its second axis. A product document (§9.1) reads the
direct bands of a pass, not its composed bands: the composition and the
named intermediates are the `jacobians` block's, which a consumer scatters
entry by entry, while a product contracts the direct bands with a vector in
one sweep through the observed graph.

**Fixtures.** `diamond_chain.esm` (§5): twelve levels of two observed,
each reading both of the level below, so the inlined right-hand side has
2¹² paths while the composed bands stay at a handful.

## 5. Conformance

Fixture corpus in `tests/` of this repository:

1. **Scalar rule goldens** — (expression, site) → canonical derivative JSON,
   one per operator row of §3, including the tie/branch policies.
2. **Band goldens** — per fixture model: the `entries` list in
   deterministic JSON (sorted object keys; an integer node as an integer
   literal; a float node in shortest round-trip digits — when the exact
   value lies halfway between two shortest candidates, the one with the even
   last digit (`705129328097.90625` → `7.051293280979062e11`), as the Julia
   reference's writer (`JSON3.write`, Ryu), Python's `repr` and ECMAScript's Number::toString choose; pinned by
   `tests/goldens/canonical_floats.json` — positional iff the
   first significant digit's decimal exponent is in `-4..5`, else
   `d.f…e<exp>`, always with at least one fraction digit — `0.0`, `1.0`,
   `100.0`, `1.0e6`, `2.4405875e6`, `7.27220521664304e-5`. This is the float
   layout of EarthSciAST CONFORMANCE_SPEC §5.5.3.1 rule 2, but an integral
   float stays a float: `1.0` is never written `1` — except inside a `const`
   node's `value`, written in canonical-number form at any depth (rule 1:
   `[0.5, 1.0, 2.0]` is written `[0.5,1,2]`), as EarthSciAST ≥ 0.10 writes
   it, so the bytes do not depend on the EarthSciAST release), byte-compared
   across bindings. Each fixture
   `<name>` carries `<name>.bands.json`, `<name>.block.json` (§4 block),
   `<name>.evaldoc.json` (§8.1 evaluation document; `-nocse` when it differs
   without hoisting; like every derived document of §8 and §9 it declares
   the lowest `esm` version that admits what it holds: `"2.6.0"` when any
   node is a `gamma`, `loggamma`, `erf` or `erfc` (§3.1), else `"1.2.0"`
   when any expression node carries `units`, a unit-bearing `const` copied
   from the source, and `"1.1.0"` otherwise, for its `faq` nodes) and `<name>.jvals.json` (values, item 3). The
   flattened fixture `coupled_chem_advection.esm` (a reaction system and an
   advection model joined by `operator_compose` with a pointwise lift)
   carries `<name>.evaldoc.json` and `<name>.evaldoc-nocse.json`, its
   evaluation document laid out as the component tree (§8.1), and
   `<name>.jvals.json`, the values that document's right-hand side gives at
   a pinned state, each band point adding its field cell into its (row,
   column) cell. Every binding byte-compares the documents, and loads,
   flattens and builds each with its EarthSciAST (with the native compiler
   and the interpreter) to check the placed values against the golden; the
   Julia reference also checks the golden against ForwardDiff through
   EarthSciAST's evaluator of the flattened source. The flattened fixture
   `lift_same_size_index_sets.esm` (EarthSciAST's pointwise-lift
   conformance case of that name: a scalar state lifted onto a grid whose
   two index sets, `y` then `x`, both have size 3, named `[x, y]` by an
   operand declared on `[x, y]`, here with a different value in every cell)
   carries the evaluation document and value goldens (it has nothing to
   hoist, so no `.evaldoc-nocse.json`), which pin
   the lifted state's recorded shape through the view, the bands and the
   document; a binding whose `flatten` records no lifted shape (before
   EarthSciAST 0.8) skips them. A fixture
   whose right-hand side reads `t` also carries the same four for
   `wrt: "time"` as `<name>.time.*.json` (`tgrad_photolysis.esm`: a
   photolysis rate `max(0, cos(ω t + φᵢ))` through an array observed,
   the esm:std `linear` template of `t` through a scalar observed, an `hour`
   factor, a `julian_day` source, and one autonomous row; an esm 2.0.0
   document; `tgrad_named_steps.esm`: the time companions of §4.2 — a
   scalar time-interpolation weight, an array blend of two temperature
   records by it, a rate of the blend, a state reading the rate at its cell
   and one reading it through a contraction over the vertical index, and
   data-fed parameters held fixed). A fixture
   with forcing carries the same four for `wrt: "forcing"` and
   `wrt: "parameters"` as `<name>.forcing.*.json` and
   `<name>.parameters.*.json`, its forcing set inferred, plus a second value
   golden per axis, `<name>.<axis>.w0.jvals.json`, at a record time
   (`forcing_bracket.esm`: an array and a scalar state reading a two-record
   buffer through a frac-blend weight, a record difference and a gather at a
   constant offset; a regrid-like `reduce: "+"` contraction with `const`
   weights over one record of a second buffer; and a const array parameter
   standing in for an emission field. Its value goldens are at `w = 0.37` and
   at `w = 0` exactly, with the buffers at the document defaults). Each fixture with a state band golden also carries
   `<name>.structure.bands.json`, its structure-only entries (§2.1) in the
   same deterministic JSON, each entry without `coef`; the Julia reference
   checks that their points include the full entries' points (§2.1).
   `onehot_clipped.esm` carries that golden alone: a level search used as a
   subscript under a row-index `ifelse`, so clipping splits one one-hot
   column into two adjacent regions whose selections differ (two full
   entries, one structure-only entry, §2.1 item 2), and a state defined by
   two equations whose same-structure entries meet at a row boundary (never
   merged, in either mode).
   The §2.2 fixtures `split_sum_2d.esm` (an x-split and a y-split term over a
   state divisor) and `split_diff_2d.esm` (their difference over a state
   divisor, minus an uncut decay term) carry `<name>.bands.json` only,
   whose overlapping entries the Julia reference checks against
   ForwardDiff. A
   second-order pair carries `<name>.<a1>-<a2>.bands.json` and `.block.json`
   (§4.4) and a value golden `<name>.<a1>-<a2>.hvals.json`: the contracted
   `g` at a pinned point and two pinned stage pairs `(μᵢ, wᵢ)`, all carried
   in the golden by name, with `g` keyed by every second column a band point
   reaches. The pairs: `["states", "states"]` on `bd_chem.esm`
   (block-diagonal bimolecular chemistry), `arrhenius_chem.esm` (per-cell
   NOx–O₃ chemistry whose rates are Arrhenius observed of a temperature
   parameter `T[z]`, opaque on the state pair) and `minmod_adv.esm` (a
   limiter kink: empty); `["states", "parameters"]` on `arrhenius_chem.esm`;
   `["states", "forcing"]`, `["time", "states"]`, `["time", "parameters"]`
   and `["time", "forcing"]` on `forcing_bracket.esm`; `["time", "states"]`,
   `["time", "parameters"]` and `["time", "forcing"]` on
   `tgrad_named_steps.esm` (time pairs read the companions, §4.4) and
   `["time", "states"]` on `tgrad_photolysis.esm` (operator references
   under a time pair); `["states", "states"]` on `filtered_scan.esm` and
   `semiring_reduce.esm` (below). The §3.5 window fixtures: `filtered_scan.esm`
   (inclusive forward and exclusive reverse scans, a filtered contracting
   observed read through a nested sum, a window with an index conjunct and
   a value conjunct, reseact's `Mz` level scan `gk < gke` over `(gi, gke)`
   rows — `where` guards — and a window clipped by a constant, which splits
   the box instead) and `semiring_reduce.esm` (a running `max`, a nested
   `min` observed, a suffix product, a `max_product` semiring, and a level
   search used as a subscript — one-hot).
   The §4.5 recurrence fixture `recurrence_sweep.esm` (two `(col, lev)`
   states: a Thomas solve per column whose diagonal reads the state — a
   forward elimination reading itself through a division, a forward
   substitution reading it, and a back substitution on the REVERSED `lev`
   axis, so each line is dense; a lag-2 recurrence with a two-cell base
   guard; a linear implicit-trapezoid sweep on a non-uniform axis with a
   parameter, the entraining-plume shape; a Newton iteration on a non-state
   axis read at its last iterate, which stays pointwise; and a filtered
   window whose filter gathers a `const` mask, a `where` no box split
   expresses) carries the states and `parameters` goldens above, the CSR
   plan (§8), the pairs `["states", "states"]` and `["states",
   "parameters"]`, and `recurrence_sweep.column-lev.block.json`: the state
   block emitted with column axis `lev` (`column_block`, dense lines). Its
   `*.hvals.json` key set adds every second-axis column a point of the
   second axis's recurrence rows (§9.7) reaches. `pbl_rank1.esm` (boundary-
   layer mixing toward a column mean plus per-cell titration: a
   `diag_plus_rank1` line block, §6) carries the states goldens, the CSR
   plan and `pbl_rank1.column-lev.block.json`. The Julia reference writes
   these two fixtures' goldens like every other, and every binding
   byte-compares them; their values, which need an evaluator that executes
   recurrences (EarthSciAST.jl ≥ 0.11, EarthSciAST#546), are checked against
   central differences of the SOURCE right-hand side, evaluated by
   EarthSciAST, and the three derivations of `J` (the evaluation document
   through the transfer recurrence, the tangent and the adjoint sweeps)
   against each other.
3. **Value oracle** — per fixture model and sample point: the assembled
   Jacobian must match a machine-precision reference (AD through the
   binding's evaluator, or the shipped reference values) to `rtol 1e-12`,
   and the structural pattern must be a superset of the local pattern.
   Shipped value goldens (`*.jvals.json`) are compared with exactly the same
   (row, column) key set and `rtol 1e-10` (evaluation order differs between
   runtimes); `*.hvals.json` with the same tolerance and exactly the same
   second-column key set, in both contraction forms where both apply. The
   Julia reference checks the contraction against ForwardDiff over ForwardDiff
   through its evaluator. A column key is the variable name, with `[i,j,…]` (1-based) for
   a cell of an array variable.

## 6. Factorization information (optional)

The `"factorization"` field carries **symbolic factorization info** so a
consumer can factorize without runtime symbolic analysis. The field is a
tagged object; the `type` tag names the layout, and new types may be added
per structure class (banded, general CSC, …) without changing existing ones.
The first defined type:

```json
"factorization": {
  "type": "block_diagonal_lu",
  "block_vars": ["NO", "O3", "NO2"],
  "ordering":   [2, 1, 3],
  "pattern":    [[1,1], [1,2], [2,1], [2,2], [3,2], [3,3]],
  "lu_pattern": [[1,1], [1,2], [2,1], [2,2], [3,2], [3,3]]
}
```

- `block_vars` — the per-cell block's variables in permuted block order
  (after applying `ordering` to the producer's canonical variable sort).
- `ordering` — the elimination ordering (a permutation), chosen by the
  producer (e.g. Markowitz) to reduce fill-in; consumers MUST apply it.
- `pattern` — the block's structural pattern as `[row, col]` pairs
  (1-based, permuted order), diagonal included.
- `lu_pattern` — the no-pivoting LU pattern **including fill-in** under
  `ordering`; superset of `pattern`. This is the allocation a straight-line
  LU (KPP-style) needs.

The field is advisory: a consumer MAY ignore it and factorize however it
likes. A producer MUST NOT emit a `factorization` whose `lu_pattern` is not
a fill-correct superset of `pattern`.

A `"column_block"` structure (§4) carries a line-by-line plan:

```json
"factorization": {
  "type": "column_block", "axis": "lev", "line_length": 72,
  "block_vars": ["NO", "O3"], "pattern": "lower", "bandwidth": [71, 0]
}
```

- `axis` / `line_length` — the column axis and its extent: the matrix is one
  `(length(block_vars) · line_length)`-square block per line.
- `block_vars` — the state variables of the line block, sorted.
- `bandwidth` — `[kl, ku]`, the largest distance below / above the diagonal
  any entry point reaches along the axis (a variable-to-variable coupling
  at one level is distance 0).
- `pattern` — the name of that coupling: `"diag_plus_rank1"` (below),
  else `"dense"` (`kl = ku = line_length − 1`), `"lower"` (`ku = 0`,
  `kl = line_length − 1`), `"upper"` (the mirror), else `"banded"` — so a
  solver can pick a column solver (a banded LU, a triangular sweep, a dense
  LU, a Sherman–Morrison solve) without reading the entries.
- `rank1` (with `"diag_plus_rank1"` only) — the line block is `D + Σ uₜ vₜᵀ`:
  `D` the couplings at distance 0 (a per-level block of `block_vars`) and one
  rank-one term per listed entry, `[{"entry": e, "u": …, "v": …}]` in entry
  order. Entry `e` (1-based, in block order) has exactly one contracted name
  `κ`, which is its column's position on the line, no `where`, and a
  coefficient that factors as `u · v`: `u` (an Expression over the entry's
  row index names and model values) times `v` (over `κ` and model values).
  The pattern is reported when every entry is at distance 0 or such a term
  and at least one is. The factorization is read off the coefficient: its
  `*` and `/` factors (a unary minus a factor `-1`), split by whether they
  read `κ` — a factor reading both `κ` and a row name means no rank-one
  term — with `u` the product of the others' numerator factors over the
  product of their denominator factors (`/` only when there is one), `v`
  likewise, literals canonical. The reseact PBL-mean shape
  `pbl_f[k] · (mean − x[k]) / τ` is one (`pbl_rank1.esm`).
  Structure-only entries (§2.1) carry no coefficient to factor: when every
  entry off distance 0 has the shape of such a term (one contracted name,
  the line position, no `where`), the pattern depends on the coefficients,
  and a producer MUST NOT plan the line block from them.

A `"cell_block"` structure (§4) carries a per-cell block LU:

```json
"factorization": {
  "type": "cell_block_lu", "cell_axes": ["lev", "bin"],
  "block_vars": ["s", "w"],
  "elements": [["s", [1]], ["s", [2]], ["s", [3]], ["w", []]],
  "ordering": [1, 2, 3, 4],
  "pattern":    [[1,1], [1,4], [2,2], [2,4], [3,3], [3,4], [4,1], [4,2], [4,3], [4,4]],
  "lu_pattern": [[1,1], [1,4], [2,2], [2,4], [3,3], [3,4], [4,1], [4,2], [4,3], [4,4]]
}
```

- `cell_axes` — the index sets whose cells are the blocks, as the producer
  was told them.
- `block_vars` — the block's variables, sorted.
- `elements` — the block's rows (and columns) in permuted block order: the
  variable and its 1-based indices along its axes other than the cell axes,
  in its shape's order (`[]` for a variable over the cell axes alone). The
  natural block order, which `ordering` permutes, is the variables sorted,
  each one's elements column-major (first index fastest).
- `ordering`, `pattern`, `lu_pattern` — as for `"block_diagonal_lu"`, over
  the block's elements: the Markowitz ordering of the natural order, the
  union over cells of the block pattern in permuted order (diagonal
  included), and its no-pivoting LU pattern including fill-in.

## 7. Out of scope (this draft)

Third and higher derivatives, a Hessian assembly API, and the second-order
terms of a lagged-`J` W-method (which move to the step where `J` was
formed). (Time-derivative bands, contracted-index bands,
`expression_templates` coefficient sharing, forcing-buffer and
array-parameter columns, and second-order entries, once listed here, are
specified in §4.2, §3.5/§4, §4.1, §4.3 and §4.4.)

## 8. Scatter plans (conformance artifact)

A **scatter plan** maps the band fields of the derived evaluation document
(one field `J_k` per entry, emitted with the block's band list) to a
consumer's own Jacobian storage. It is not part of the `"jacobians"` block —
a plan is derived from the band list, so any producer can compute it — but
its serialization is a conformance artifact (`tests/goldens/<fixture>.<layout>.plan.json`),
byte-identical across bindings, so that the storage map can be checked
rather than re-derived by each consumer.

**Conventions.** Every index in a plan is 0-based.

- *Band field `k`, cell `f`*: field `J_{k+1}`, whose shape is the row
  variable's shape followed by each contracted dimension's extent (`1..hi`);
  `f` is the column-major flat index of a cell of that shape. A field is
  zero outside its band's region.
- *Canonical state order*: state names sorted, species-major, each state's
  cells column-major. A scalar state is one slot.
- *Ghost reads* — points whose column index falls outside the column
  variable — have no storage position and appear in no plan.

**Time bands.** The evaluation document for `wrt: "time"` is built the same
way from the time band list: one field `J_k` per entry, of the row variable's
shape (the scalar site `t` contributes no contracted dimension, and a
composite through a time companion sums its contraction in its coefficient,
§4.2). It also declares every time companion the coefficients read (§8.1),
so each observed's time derivative is evaluated once per call, not once per
band that reads it. No plan
layout is defined for it, since `f_t` is one dense vector: field `k`'s cell
`f` (column-major, as for the state Jacobian fields above) adds into the
canonical-state-order position of state `row_k`'s cell `f` (the state's
offset plus `f`, both column-major, so no permutation is involved), and every
cell outside the band's region reads zero.

**Common fields.** `layout` (the tag below), `wrt` (`"states"`; plans cover
the state Jacobian only), `states` (`[{name, shape}]` in canonical order),
`bands` (`[{u, v, shape}]`: row variable, column variable and field shape
per entry, in entry order), and `items` (layout-specific tuples, in
accumulation order). A consumer MUST refuse a plan whose `states` or `bands`
differ from those of the evaluator it binds to (field shapes compared
dimension by dimension, not by cell count). Equal `states` and `bands` do
not make a plan correct — two stencils with the same variables have the same
field shapes — so binding MUST also decode every contribution against the
evaluator's own bands: each contribution that reads a band point MUST land on
the (row, column) cell that point differentiates, no point may be read
twice or given a position if it is a ghost read, and every non-ghost point
MUST be read. Contributions that read a field cell outside its band's region
read zero and are allowed.

Accumulation is `+=` in `items` order into an output zeroed first: several
bands may land on one element (§4 additivity). Items are sorted by output
position, then band, then field cell, so each element's contributions sum
in band order.

**Layouts.** `L` is the lane capacity, chosen by the consumer at bind time
(`L ≥` the number of lanes); lane `ℓ` of a lane layout is the cell with flat
index `ℓ` of the lane domain, and padding lanes stay zero.

| `layout` | Extra fields | `items` | Position of a contribution |
|---|---|---|---|
| `lane_blocks` | `cells`, `block_vars` | `[k, o]`, `o = r + n·c` | `o·L + ℓ`, reading field `k` cell `ℓ` |
| `lane_sparse_blocks` | `cells`, `block_vars`, `lu_pattern` | `[k, q]` | `q·L + ℓ`, reading field `k` cell `ℓ` |
| `column_banded` | `cells`, `axis`, `axis_dim`, `vars`, `kl`, `ku` | `[k, lev, o]` | `o·L + ℓ`, reading field `k` at row level `lev` of column `ℓ` |
| `csr` | `rowptr`, `colind` | `[k, f, p]` | `p` (the nonzero index), reading field `k` cell `f` |

- `lane_blocks` / `lane_sparse_blocks` require a `block_diagonal` structure
  with every state on one cell shape, and no band with contracted dimensions
  (a lane reads one field cell, so a contracted band's other points would
  be dropped). `block_vars` is the §6 plan's
  `block_vars` (Markowitz order) followed by any state no band touches,
  sorted; `n = len(block_vars)`. `lu_pattern` is the §6 `lu_pattern` made
  0-based, plus a diagonal `[i, i]` for each appended state, sorted; fill
  positions receive no items and are therefore zero.
- `column_banded` requires every state to be an array of one shape that
  contains index set `axis` (dimension `axis_dim`), and every band to couple
  cells only along `axis`, at a literal offset `d = col − lev`
  (`structure.jl` `:diag` / `:affine`). Columns (lanes) enumerate the other
  dimensions column-major. `vars` is the canonical state order, `N` the
  axis size, `kl`/`ku` the largest sub-/super-diagonal offsets, and
  `o = (((c·nvar + r)·(kl+ku+1) + (d+kl))·N + lev)`.
- `csr` applies to every structure. Rows and columns are the canonical state
  order; `rowptr` has one more entry than there are rows, `colind` is sorted
  within each row, and duplicate (row, column) pairs are merged.

A producer MUST refuse (not emit) a plan for an empty band list on a model
with array states, for a band column that is not a state, and for a layout
whose preconditions above do not hold.

**Bound plans (binding API, non-normative).** A binding's `bind_plan`
returns the plan's contributions as a flat gather list, and its indices
follow the host language's indexing, not the plan file's: Julia's
`BoundScatter.pairs` holds 1-based `(k, f, pos)` triples, Rust's 0-based
`(k, f, pos)` triples, and Python's `(field, pos)` pairs with a band-field
cell name (`"J_k[…]"`) and a 0-based position. Only the serialized plan is a
conformance artifact, and it is 0-based everywhere. A consumer porting a
scatter loop between bindings must shift indices to match.

### 8.1 The evaluation document

The **evaluation document** of a band list is a derived ESM document whose
right-hand side, evaluated once by an unmodified EarthSciAST evaluator at
`(u, p, t)`, leaves every band field `J_k` in its derivative slots.

When the source (a document, or a flattened system) has a `domain`, the
evaluation document carries it as a top-level `domain`, reduced to the
fields that bear on evaluation: `temporal` with those of `start`, `end` and
`reference_time` the source gives, then `element_type` and `array_type`
when given, each value as EarthSciAST serializes it. `independent_variable`
is not written, since the derived equations are written with respect to `t`;
nor is a `domain` with none of these fields. The document so has its
source's time origin (`reference_time`, else `start`), from which a runtime
converts timestamps into the model time `t` it evaluates at. (The esm:std
calendar templates themselves read their argument as UTC seconds, so the
right-hand side at a given `t` does not depend on the origin.) A `domain`
needs no newer `esm` version, so the version rule of §5 item 2 is unchanged.

The derived model is named `JacobianEval` and holds:

- every variable of the source, `unknown` or `parameter`, with its `shape`
  and `default`, and for a **data-fed parameter** (one whose `update` has a
  rule of kind `data`) its `update` reduced to those rules (below). A
  pointwise-lifted state of a flattened system has the
  `shape` its `flatten` records: the lift's index sets, which EarthSciAST
  0.8 and later names in every binding by the rules of esm-libraries-spec
  §4.7.5, "Pointwise lift: index sets" (an operand declaring a shape and
  read at the lift's loops, else the one index set of that size, else a
  synthetic `_liftdim<d>_<n>` that `flatten` adds to `index_sets`). The
  producer takes that shape as it stands and derives none, so the document,
  the bands and any scatter plan name a lifted state's dimensions exactly as
  EarthSciAST does. It MUST refuse a recorded shape whose rank differs from
  the state's `lifted_shapes` entry, or whose dimension `d` names an index
  set absent from `index_sets` or of a size other than that entry's `n`;
  the one exception is an absent `_liftdim<d>_<n>` naming its own dimension
  (Julia's `flatten` before EarthSciAST 0.8 names it without adding it),
  which the producer adds as `{"kind": "interval", "size": n}`. Only where
  `flatten` records no shape (the Rust and Python `flatten` before
  EarthSciAST 0.8) does the producer fall back to the second and third of
  those rules, which cannot tell same-size index sets apart: each grid
  dimension `d` (1-based) of extent `n` takes the one index set of that
  size the document itself declares, else `_liftdim<d>_<n>`, added to
  `index_sets` (a document declaring that name with another size is
  refused, as esm-libraries-spec §4.7.5 rule 3 requires);
- the source's equations, with every `D(u)` equation replaced by `D(u) = 0`
  (for an array state, a `makearray` of `0.0` over its whole shape), and the
  observed definitions the coefficients do not read, directly or through
  other observed, dropped with their declarations. An observed a kept
  `data` rule reads (below: its `expression`, an expression
  `from.unit_conversion`, or a handler's `read_vars` / `read_params`, a name
  local to the parameter's component read under its scope) is read and
  kept. The source's other equations, such as a model's `ic` equations, are
  kept;
- in each top-level model whose subtree holds an operator reference (§3.6),
  an `operators` block, its references written `apply_operator` (a source
  loaded under the earlier names `expression_templates` /
  `apply_expression_template` is read under the current ones): the transitive
  closure of the definitions its references reach, the source's entries as
  its registry holds them in registry order, then the derived definitions in
  name order, each `{"params", "body", "description", "reference_only":
  true}`, named as §3.6 names them (`D.d_p`; `D.d_p.b<k>@<shape>`, so a
  definition used at several binding shapes carries the derived definitions
  of each). The coefficients write references, never expanded bodies, and the
  evaluation document is not hoisted (the producer option `cse` no longer
  has an effect; the hoisting below describes earlier documents);
- with coefficient hoisting, the hoisted observed (`Jcse<n>`, over `jcax<n>`
  index sets) and their definitions, and the recurrence auxiliaries (§4.5).
  Hoisting extracts the coefficients' repeated subtrees by §4.1's rule
  (prefix `Jcse`), except one that reads an index bound by a loop around it
  inside its coefficient (§9.1), and declares each, in name order, as an
  observed. Its
  axes are the free index names of its body (through the bodies it
  references) that some entry binds as a row index or a `contracted`
  dimension, sorted by code point. With none it is a scalar observed,
  `{"type": "unknown"}`, defined by its body. Otherwise it is declared
  `{"type": "unknown", "shape": [...]}` and defined by a `makearray`: first
  the region `[1, eₐ]` per axis `a` with value `0.0`, then one region per
  distinct use box with value a `faq` (`output_idx` the axes, `ranges` the
  box, `expr` the body). The use boxes are the boxes of the entries that
  read it, directly or through another body, in ascending entry order with
  repeats dropped; `eₐ` is the largest upper bound on axis `a` over them.
  Each reference becomes `index(Jcse<n>, <axes>…)`, or the bare name for a
  scalar. The index set of an axis of extent `m` is `jcax<m>`, with `x`
  appended while the source has an index set of that name and another size;
  an existing one of that name and size is reused, and a new one is added
  in order of first need, in name order. If an entry reading a hoisted
  observed does not bind all of its axes, the document is emitted without
  hoisting;
- the time companions the coefficients read (§4.2), directly or through
  another companion's definition, in the code-point order of their
  observed, after the source's equations and the recurrence auxiliaries:
  each declared as its observed is, `{"type": "unknown"}` with the
  observed's declared `shape` when it has one, and defined by the bare-LHS
  equation `name ~ rhs` of the block's `intermediates` field. A scoped
  companion (`P._dt_v`) is laid out in its component like any scoped
  variable (below). The observed the companions' definitions read are kept
  like those the coefficients read;
- one band field per entry, in entry order: `J_k`, an `unknown` with default
  `0.0` (and, for an array row or an entry with `contracted` dimensions, the
  field `shape` above: the row variable's index sets, then one `jcax<n>`
  index set per contracted dimension), whose `D` equation is the entry's
  coefficient over its region and `0.0` elsewhere. For a joined entry
  (§3.5) the region's value is a `faq` over the entry's names that carries
  the entry's `join`, each joined name ranging over its `join_ranges`
  range: the coefficient on the joined tuples, `0.0` on every other;
- the prefix and suffix scans its exclusion products are read from
  (§3.5.1), after everything above, in code-point order of their names.
  Every product document (§9.1) ends with its own the same way.

**Data-fed parameters.** A parameter whose `update` has a `data` rule is an
input that a provider fills from a data source (esm-spec §8.5), not a
constant: EarthSciAST builds it as a forcing slot of `rhs_program` (its
API_SPEC §5.8, "Forcing sets"), the same as in the source. So the document
keeps each such parameter's `data` rules, each as EarthSciAST serializes
it (`kind`, `source`, `from`), in their order: one rule as the object form,
two or more as the array form. Its other rules (`schedule`, `condition`,
`crossing`, `remesh`, `wiener`) are not written: they fire between
right-hand-side calls, never within one, and their expressions may read
observed the document drops. A parameter with no `data` rule is written
with no `update`. The document then has a top-level `data_sources` holding
every entry those rules name, keys sorted, each as EarthSciAST serializes
it, and no other; it has no `data_sources` when no rule names one. Because
the parameter is a forcing slot, its value at each evaluation is the
forcing the consumer passes (a document evaluated for the source's
`J(u, p, t; F)` is evaluated with the source's forcing `F`); its `default`,
when it has one, is only the slot's default. A data-fed parameter is not a
state, so it is a constant of the state Jacobian (its derivatives are
columns of the forcing axis, §4.3): the state bands are the same as without
the rules.

A flattened system does not carry `data_sources` (EarthSciAST's
`FlattenedSystem` holds the data-fed parameters' rules but not the sources
they name), so the producer takes them from the caller: the flattened
document's own. The same holds for any document a producer builds from a
flattened system's model, such as a `jacobians` document (§4) over it. A producer MUST refuse a data-fed parameter whose source it
does not have, rather than write the parameter without its rule (a constant
of the build) or a document that does not validate
(`data_source_undefined`).

**Flattened systems: the component tree.** A flattened system (a coupled
document after `flatten`) names its variables by their scoped names, such as
`SimpleOzone.O3`. EarthSciAST reads a dotted name as a reference into a
component, so declaring `SimpleOzone.O3` inside `JacobianEval` gives a
document no binding loads. When the source has any scoped variable name, the
producer lays the source's part of the document out as its **component
tree**:

- each variable with scoped name `P.v` is declared as `v` in the model at
  component path `P`: the first segment of `P` is a key of `models`, and each
  further segment a key of its parent's `subsystems`. Every model and
  subsystem so created has `"variables"` and `"equations"` (possibly empty),
  and `"subsystems"` only when it has children;
- each equation whose subject has a scoped name moves, keeping its order, to
  the model of the subject's component. An equation's subject is the
  variable its left-hand side names: the argument of `D` or `ic`, a bare
  name, or the variable an `index` writes (also inside a `faq`, as in a
  lifted or an arrayed definition);
- every reference keeps its scoped name, on both sides of every equation and
  in every model. EarthSciAST resolves a fully scoped name from any model,
  so loading and flattening the document gives back the source's names, and
  the band fields' flattened names are `JacobianEval.J_k`;
- the band fields, the hoisted observed and the recurrence auxiliaries stay
  in `JacobianEval`, with their equations.

Example (`coupled_chem_advection`, abridged):

```json
"models": {
  "Advection":   {"variables": {"dx": {"type": "parameter", "default": 27750.0}, …},
                  "equations": []},
  "SimpleOzone": {"variables": {"O3": {"type": "unknown", "shape": ["lon", "lat"],
                                       "default": 4.0e-8}, …},
                  "equations": [{"lhs": {"op": "D", "args": ["SimpleOzone.O3"], "wrt": "t"},
                                 "rhs": {"op": "makearray", "args": [],
                                         "regions": [[[1, 6], [1, 4]]], "values": [0.0]}}, …]},
  "JacobianEval": {"variables": {"J_1": {"type": "unknown", "shape": ["lon", "lat"],
                                         "default": 0.0}, …},
                   "equations": [{"lhs": {"op": "D", "args": ["J_2"], "wrt": "t"},
                                  "rhs": {"op": "makearray", "args": [], "regions": […],
                                          "values": [0.0, {"op": "faq", …,
                                                           "expr": "SimpleOzone.jNO2"}]}}, …]}
}
```

A source with no scoped variable name (one model of a document) has no
component tree, so its document is the same as without this rule. A producer
MUST refuse:

- a source that mixes scoped and unscoped variable names: an equation moved
  to a component would read an unscoped name against that component, and a
  flattened system's names are all scoped;
- a source with a component named `JacobianEval`, which would merge with the
  derived model;
- a source with a scoped name that is both a variable and a component (`A.B`
  beside `A.B.c`), which would give model `A` a variable and a subsystem of
  one name;
- a source whose derived model would declare a band field's name (`J_k`)
  twice. A one-model source's model name is not written (its variables go
  into `JacobianEval` as they are), so only such a variable collides.

A flattened system's initial conditions (`field_ics`) are not written: the
consumer writes `u` into the state slots at every call, so no band value
depends on them, and the bindings' `flatten` do not yet record them alike
for a lifted system.

## 9. Product documents (PROPOSED)

**Status: PROPOSED. Produced by the Julia reference (`jvp_document`,
`vjp_document`, `hvp_document`) and, byte-identically, by the Python
binding and Rust's `jvp_document_view`, `vjp_document_view`, and
`hvp_document_view`, with goldens (§9.6), through a recurrence (§9.7)
included.** Any change to the text below lands with its goldens. Rust also
exposes product builders that take explicit bands. Their contraction uses the
supplied bands and the equality-filter scatter, with the existing §9.7 rules
for active recurrences.

A consumer needs more than the coefficients: an implicit integrator applies
`J` and `Jᵀ` to vectors, and an adjoint contracts the second-order bands
(§4.4). Evaluation of every one of these is EarthSciAST's job, not the
producer's. For each product the producer emits a **product document**: a
derived ESM document whose right-hand side, evaluated once by an unmodified
EarthSciAST evaluator, yields the product. No binding of this repository
evaluates band points itself, and no product needs a kernel beyond what the
esm-spec's `faq` already expresses.

### 9.1 Common form

A product document is built like the §8.1 evaluation document: the source
model's variables, the observed definitions the coefficients read
(transitively), every source `D(u)` equation replaced by `D(u) = 0`, and the
coefficients' `expression_templates` expanded (or hoisted as observed, as the
evaluation document does), and, through a recurrence (§9.7), the named
intermediates and time companions the coefficients read (§4.2, §4.6),
declared as the evaluation document declares them (§8.1). The coefficients
are those of the product's band list (below), in its order, or §9.7's
through a recurrence. Like the evaluation document it carries the
source's `domain` and its data-fed parameters' `data` rules with the
`data_sources` they name (§8.1), and a flattened source is laid out as its component tree
(§8.1), refused on the same grounds, with the product's model (`JvpEval`,
…) in place of `JacobianEval`. On top of that base:

- **Inputs.** Every vector the product contracts with is declared as an
  `unknown` with `D(x) = 0` and default `0.0`, of the shape of the space it
  lives in: a row variable's shape for a cotangent, a column variable's for
  a direction. The consumer writes it into the evaluator's state slots at
  each call, beside the source states. (A state, not a parameter, for the
  reason the evaluation document zeroes derivatives rather than freezing
  states: an evaluator may cache observed that read only parameters.)
- **Outputs.** Every result is an `unknown` with default `0.0` whose `D`
  equation is the product expression. One right-hand-side call at
  `(u, inputs, p, t)` leaves the product in the derivative slots of the
  outputs; the consumer reads them through the evaluator's variable map.
  No equation may read an output, and an output's own state value is never
  read.
- **Names.** Inputs and outputs take the names below, with every `.` of
  the variable's name made `_` (a flattened system's column `SimpleOzone.O3`
  gives `_v_SimpleOzone_O3`, an unscoped name of the product's model, §8.1),
  then `_` appended until clear of every name in the document and of every name generated
  before it. The names of a document are its variable and index-set names,
  every `ranges` key, and every string its equations hold other than an
  `op` value. Names are generated in one fixed order, so every binding
  reaches the same names: the table's input column, then its output column;
  within a column by stage number `i` ascending, then (within one stage)
  every `_mu<i>` before every `_w<i>`, then by variable in canonical order
  (states in the canonical state order of §8, the columns of a `parameters`
  or `forcing` axis in `columns` order, then `t`). `R` is a row variable, `C`
  a column variable, `C2` a second-axis column variable, and `i` a 1-based
  stage number.
- **Layout.** The `D` equations of the inputs, then of the outputs, follow
  the base's equations (and any hoisted observed), in name-generation order.
  A zero right-hand side is `0.0`, or for an array a `makearray` of `0.0`
  over the whole shape, as for the zeroed source derivatives. A `faq` below
  omits `reduce` (its default is `"+"`); its `ranges` list the output names,
  then the row names, then the contracted names. For a joined entry (§3.5)
  the `faq` carries the entry's `join`, and each joined name ranges over its
  `join_ranges` range in place of its box, so an evaluator runs the term
  over the joined tuples only. A `filter` with one
  conjunct is that conjunct, with several an `and` of them in the order
  written; with none the field is omitted. A `+` over terms (a `*` over
  factors likewise) is ONE flat n-ary node with the terms in the order
  given, never a nest of two-operand nodes; a single term is itself.
  esm-spec §4.2 evaluates an n-ary `+` or `*` as the left fold of its
  operands in the order written, so the flat node fixes the association
  exactly as the left-nested binary chain did, with the same bits, at a
  nesting depth of one rather than one per term.

| Product | Model | Inputs | Outputs |
|---|---|---|---|
| `Jv` | `JvpEval` | `_v_<C>` per column variable | `_jvp_<R>` per state |
| `Jᵀλ` | `VjpEval` | `_lam_<R>` per state | `_vjp_<C>` per column variable |
| §4.4 contraction | `HvpEval` | `_mu<i>_<R>`, `_w<i>_<C>` per stage | `_hvp_<C2>` per second-axis column variable |

The column variables of an axis are every state (`wrt: "states"`), every
entry of the block's `columns` (`"parameters"`, `"forcing"`), or the single
scalar `t` (`"time"`, §4.2: input `_v_t`, output `_vjp_t`), whether or not
an entry reaches them: an output nothing reaches is `0`. The number of stages
`S` of an `HvpEval` document is an input to the producer.

**Notation.** For entry `k`: `R_k` its `row` with row box `rows_k`;
`ρ_k` its `row_idx` read as an index tuple (names, and the literal of each
singleton dimension), `ρ̂_k` the same tuple as a `faq` `output_idx` (each
literal replaced by the reshape singleton `1`, esm-spec §4.3.1), and
"`rows_k` over `ρ_k`" one `ranges` entry per NAME of `ρ_k` (a literal
dimension has none); `γ_k` its `contracted` names with their ranges, `C_k`
its `col` with index expressions `e_k(ρ, γ)`, `a_k(ρ, γ)` its `coef` and
`ω_k(ρ, γ)` its `where` (`true` when absent, and then no conjunct).
`n_{C,d}` is the extent of dimension `d` of `C`. Fresh output-index names `j = (j_1, …, j_n)` are
`_j1`, …, `_jn`, each with `_` appended until clear of every name in the
entry and the document. Each product below is a `+` over entries in entry
order (a left fold), so the association is fixed.

**Every reduced name occurs in `expr`.** esm-spec §4.3.1 reduces a `faq`
over the index names that occur in `expr` and not in `output_idx`; a name
that occurs only in `ranges` or `filter` is not iterated. Where a body below
does not read a non-output range name `ν` (a contracted name that appears
only in an `e_k` the filter carries, as in §9.3), the producer MUST write
`expr` as `ifelse(Φ, body, 0.0)`, `Φ` the conjunction of the filter's
conjuncts that read such names, in filter order. `Φ` holds at every point
the filter admits, so the value is unchanged; the guard exists only to
make `ν` occur. A producer that cannot make every name occur this way MUST
fail.

**Ghost reads.** On the `states` and `parameters` axes a point whose column
falls outside `C`'s extent contributes nothing (§4). Where a product reads
`C` at `e_k`, the producer adds the in-extent conjunct
`G_k = and(1 <= e_{k,d}, e_{k,d} <= n_{C,d} for every d)` to the filter
(its conjuncts in that order, after `ω_k`); it SHOULD instead split the box
at `G_k`'s affine breakpoints (the §2 region clipping) so that no filter
remains for an affine `e_k`. Where every point of the entry evaluates in
extent at build time the split leaves the box whole, and no `G_k` is
written; the goldens' producer does not split otherwise. On the
`forcing` axis there is no ghost read: the producer MUST check at build time
that every point of every entry resolves to a cell of its buffer, and MUST
fail rather than emit a document that would drop one.

**The pass: direct bands and nodes.** Without an active recurrence (§4.5)
on its axis (for §9.4, on either axis of the pair), a product document is
built from the DIRECT bands of its axis's pass, never from composed bands,
their named intermediates (§4.6) or time companions (§4.2); through an
active recurrence it is §9.7's. The pass of an axis with targets `T` (the
states; the `columns` of a `parameters` or `forcing` axis; `t` on
`"time"`) has §4.6's columns: `T` and the **column observed**, every
observed that moves with `T` except those a column index needs (which stay
inlined) and the recurrences. Its direct bands are §4.6's: each state
equation's right-hand side, and each column observed's definition written
as its row over its shape (§4.6), differentiated once with respect to every
column it reads by the ordinary calculus (§3, §3.5); a column's bands are
merged and normalized, columns in code-point order, and on the
`parameters` and `forcing` axes a target's column indices are closed (§4.3).

The **nodes** of the pass are the column observed its state equations
reach: each column observed that is the column of a state's direct band,
and each that is the column of a node's direct band. A node's
*dependencies* are the nodes its direct bands read, its *readers* the nodes
with a direct band onto it. **Node order** places, repeatedly, the
code-point least node whose dependencies are all placed; **reverse node
order** the code-point least node whose readers are all placed. A cycle
through observed has neither and is refused. The **band list** is every
state equation's direct bands in equation order, then each node's own,
nodes in node order: the entries `k` of §9.2 and §9.3, and the base's
coefficients in that order.

**Use nodes (`Jᵀλ` only).** In the pass of a `Jᵀλ` document (§9.3; not
§9.2, §9.4 or §9.7), an array operator reference (§3.6) whose arguments
read the pass's columns only by bare name is itself a node, a **use node**,
in place of composing its bands into each band that reads it:

- *Candidates.* The candidates of a row (a state equation's right-hand
  side or a column observed's definition, as its direct bands read it,
  with the column index observed inlined) are its array references read
  outside the bindings of every reference and whose bindings read no index
  bound around them (§3.6); a reference that also occurs inside a binding,
  or under an index its bindings read, is not one in that row. Each
  distinct reference once, in the code-point order of its canonical JSON.
- *Eligibility.* A candidate with definition D is a use node when its
  cells start at 1 in every dimension, every argument that reads a column
  of the pass (a target or a column observed) is that column's bare name,
  with the column's extents those of D's parameter (an array parameter's
  argument extents; a scalar for a value parameter), and not a target of
  the `forcing` axis, and D's adjoint definition (§3.6) with respect to
  that parameter is defined. If a generic band coefficient is a bare
  parameter and simplifying its argument gives a literal zero or introduces
  a coefficient guard (§4.5), the reference stays composed so the sweep
  uses the bound coefficient's support. At least one argument reads a column.
  One reference is one use node wherever it is read (the same array).
  An observed that holds a stencil node or an array read through them (§9.3)
  is itself the use node of its definition, named as the observed, when that
  is eligible and the pass has not met the same reference before: it has no
  bands, and its adjoint terms read its own cotangent. Otherwise it reads that
  use node, as any other row does.
  The use nodes a band of the pass reaches are named `D_use<n>` (D the
  definition; for `D.swept@<shape>` (§3.6), D), `n` counting D's use nodes in the code-point order of their
  references' canonical JSON, each with `_` appended until clear of the
  system's variable and index-set names and of every use-node name made
  before it (definitions in code-point order).
- *Its bands.* A row's direct bands then do not compose through its use
  nodes: each use node is a column of the row, after its other columns, in
  candidate order, with the bands of the right-hand side with respect to
  the reference read as an intermediate array (§3.6), merged and
  normalized. A use node has no direct bands of its own; its
  *dependencies* are its argument columns that are nodes, and those column
  observed are nodes of the pass. The band list, node order and reverse
  node order take use nodes as any other node.
- *Kept composed.* A use node that no single band covers (it would need a
  support mask), and one landing on a node that needs a support mask
  through a band of D whose cells are not a box (structural support,
  below), is not one: the pass is built again with that reference
  composed, until none is.

**Tangents and cotangents.** A node `o` is not an input, and in the terms
below a column that is a node reads its **tangent** `_vdot_<o>` where a
target reads the direction input, and a row that is a node reads its
**cotangent** `_vbar_<o>` at `ρ_k` where a state row reads `_lam_<R>`; a
node column takes the `states` ghost rule (§9.1) on every axis. The tangent
`_vdot_<o>` is the right-hand side §9.2 writes for `D(_jvp_R)`, with `o` for
`R` (over `o`'s own bands, its extents for `R`'s shape); the cotangent
`_vbar_<o>` is the right-hand side §9.3 writes for `D(_vjp_C)`, with `o` for
`C` (over every band of the list whose column is `o`, `o`'s extents for
`C`'s). The extents of `o` are its declared shape, or those §4.6 reads off
its definition. Each is an observed of the product's model, `{"type":
"unknown"}` with `o`'s declared `shape` when it has one, else, when `o`'s
extents are not scalar, a `shape` of the `jcax<size>` axis index sets of
those extents (§8.1's rule for hoisted observed, each set added to the
document's `index_sets` when absent), defined by a bare-LHS equation (zero, §9.1, when it has no term). Their names follow
§9.1's rule (`o`'s `.` made `_`); they are generated after the inputs and
before the outputs in the order their equations are written, which is also
the equations' place: after the inputs' `D` equations, before the outputs'.

**Guards.** A guard (an `ifelse` with a literal-zero branch) keeps a
composed derivative finite where the derivative inside it is not (§4.5, the
composition, step 3); through the nodes that inside derivative is a
tangent or a band coefficient read times a cotangent, so a guard's zero is
made **strong** there: a term `x · y` strong in `x` is written
`ifelse(x == 0, 0, x · y)` (`==` and `ifelse` binary/ternary, the
literals `0.0`), zero where `x` is whatever `y` is. A band whose
coefficient holds a guard (`ifelse` with a literal-zero branch, or a sum,
difference, negation or product with such a term or factor, a quotient
with such a numerator, an `ifelse` with such a branch — §4.5 step 3's
rule, read on the band list's coefficient before §9.1 hoists it) and whose
column is a node has its tangent term (§9.2's `a · v`) strong in the
coefficient `a`. A node a guard can make zero — one onto which a band whose
coefficient holds a guard lands, or a band whose row is such a node,
decided in reverse node order — has every term read from its cotangent
(§9.3's `a · λ`, with the cotangent read for `λ`) strong in that read. A
use node landing on a node (§9.3) is read as such a band: a node onto
which a use node a guard can make zero lands is one too, and the use
node's adjoint terms are then its strong adjoint definition's.

**Structural support.** A product term whose path has no structural
connection (a node cell no band reaches, a coefficient's inactive
literal-zero branch) contributes exactly zero, even where another factor
of the term is infinite or NaN. No support observed is written; two rules
keep the guarantee.

*Folded guards.* A term forming a node's tangent (§9.2's `a · v`) or a term
read from a cotangent (§9.3's `a · λ` for a node's cotangent and an output,
each term of an adjoint definition, §9.4's second-order and back terms)
whose band coefficient holds a guard (the rule of "Guards" above) is
written with the guard folded in: the term with the guard's own branches,
`ifelse(c, a, 0) · λ` written `ifelse(c, a · λ, 0)`. A guard that is a
factor of a product, the operand of a negation or a quotient's numerator
takes the whole term into its branches, guards of later factors folded in
turn inside them; an inactive literal-zero branch is the literal `0.0`,
whatever the term's other factors. Each live branch computes the
operations the unfolded term does with the guard's value, so the term has
the same value bits wherever the coefficient is live. Two cases are tested
once instead of copying the term: an `ifelse` both of whose branches are
live, and a sum or difference whose every term holds a guard, are written
`ifelse(s > 0, term, 0)`, `s` the coefficient's support (`ifelse(c, s₁,
s₀)` for an `ifelse`, `1.0` for a branch with no guard and `0.0` for a
literal zero; the product of the factors' supports, the sum of the terms';
an operand's for a negation or quotient). The conditions are written as
the hoisted coefficient writes them (§8.1): where the coefficient reads a
hoisted observed for the condition, or for a subtree holding the guard, the
test reads that observed, or follows its definition to the condition, and
each live branch is the term as written. In a live branch, a tangent term
that reads a node keeps its strong zero in the coefficient ("Guards").

*Nodes without full support.* A node has **full support** when one of the
bands onto it covers every cell of its extents with no guard, no `where`,
no join and no clipped box, and reads a column that is an input or a node
with full support (for a tangent: the band's rows are the node's extents
and its column indices stay inside the column's; for a cotangent: its
column indices, row names shifted by integer literals or literals, reach
every cell). Decided once per node, in node order for tangents, in reverse
node order for cotangents and second-order cotangents (where a
second-order band also needs its first-pass cotangent and tangent reads to
have full support). Every cell of such a node is reached; nothing is
tested. A use node landing on a node (§9.3) gives it full support when
the union of the boxes its definition's bands reach covers the node, each
box the cells a band without `where` or join reads (each column index a
distinct row name shifted by an integer literal, or a literal, over the
band's box clipped to the node's extents), and the use node has full
support (a use node without it stays composed, as does one landing
through a band whose cells are no box on a node without full support). A
cell no path reaches holds an exact zero (every term onto it is
absent, folded to zero, or strong in a factor that is zero there), so
every term that reads a node without full
support is strong in that read: `ifelse(x == 0, 0, term)` with `x` the
tangent or cotangent read. The test is per read, after folding; a
second-order term reads a cotangent and a tangent, each tested when its
node lacks full support, and the contraction `a · Σᵢ λᵢ · vᵢ` is also strong
in its stage sum.

Which factor can be nonfinite decides nothing here: almost every
coefficient divides by a state-dependent value or takes a root or a
logarithm, so a coefficient finite everywhere is rare and is not singled
out. The strong zero is a value test: on a live cell whose tangent or
cotangent is exactly zero the term is zero where the unfolded product would
be NaN, as for a guard's strong zero.

A direct band's `where` filter can protect coefficient reads, so its
coefficient stays inline inside the filtered product term. For unfiltered
bands of a §9.3 or §9.4 document, product CSE counts the unconditional
condition reads of the coefficient's support (the conditions of `s` above)
as additional uses, even when the enclosing guard has been extracted. JVP
applies no additional condition-use counts. A subtree reached only through
a lazy operand of an `ifelse`, `and` or `or` in any coefficient that uses it
stays inline. For a condition read by multiple support tests, the size
threshold counts the condition's AST nodes plus the `ifelse` and its two
branch slots. A subtree that reads an index bound by a loop around one of its
occurrences, inside the coefficient (a term of an inner sum), stays inline at
every occurrence: a hoisted observed has no value for that index.

**Broadcast reductions.** Before forming the direct bands for a first-order
product, lift a scalar `faq` broadcast on a whole-array right-hand
side into a shared scalar observed. Even a sum with zero tangent can be
a coefficient, as in `z * sum(p[i])` for state derivatives. Walk arithmetic
operands (including unary negation) and
`makearray` values, stopping at index binders and conditional branches.
For `z + sum(p[i] * z[i])`, the forward sweep computes the sum's tangent
once. The reverse sweep sums the row cotangents once before applying the
sum's partials.

This is reverse accumulation (forward accumulation for `Jv`): each node's
cotangent is formed once, from its readers' bands and cotangents, so the
document is about the size of the direct bands, a constant multiple of the
right-hand side, however many targets reach each observed. The composed
bands (§4.6) repeat each observed's chain for every target column below it,
and contracting them row by row costs the number of targets times the
number of observed they pass through.

### 9.2 `Jv` (`JvpEval`)

For each state `R`, over the bands `k` of the band list whose row is `R`,

```
D(_jvp_R) = Σ_{k : R_k = R} makearray( 0 over shape(R),
               rows_k ← faq{ output_idx: ρ̂_k,
                             ranges:     rows_k over ρ_k, the ranges of γ_k,
                             filter:     and(ω_k, G_k),
                             expr:       a_k · index(_v_C_k, e_k) } )
```

with `reduce: "+"`. The contracted names are reduced; the row names are
the output. A scalar `R` with no `contracted` drops the `makearray` and the
`faq`: the term is `a_k · index(_v_C_k, e_k)` (a scalar `_v_C_k` read bare).
Such an entry has no index names, so `e_k`, `G_k` and `ω_k` read only
literals, folded metaparameters and `const` gathers, and the producer
decides them at build time: it drops the term outright when `ω_k` is false
or the column is a ghost (§9.1), and otherwise emits it unguarded. An array
`R` whose `row_idx` is all literals and that has no `contracted` likewise
keeps the `makearray` but writes the bare term as its region's value, with
no `faq`. This is
a gather: every output cell reads its own row point, and no optimization
beyond what a `faq` already gets is needed. `_v_C_k` is `_vdot_<o>` when
`C_k` is a node `o` (§9.1); the intermediates are each node's `_vdot_<o>`,
in node order, so each reads only tangents already defined.

### 9.3 `Jᵀλ` (`VjpEval`)

For each column variable `C` of the axis, over the bands `k` of the band
list whose column is `C`, with fresh output-index names
`j = (j_1, …, j_n)` (`n` the rank of `C`, §9.1),

```
D(_vjp_C) = Σ_{k : C_k = C} faq{ output_idx: j,
                                 ranges:     j_d ∈ [1, n_{C,d}], rows_k over ρ_k,
                                             the ranges of γ_k,
                                 filter:     and(ω_k, e_{k,1} == j_1, …, e_{k,n} == j_n),
                                 expr:       a_k · index(_lam_R_k, ρ_k) }
```

with `reduce: "+"`. This is §4's meaning transposed: output cell `j`
receives `a_k · λ[row]` from every point whose column is `j`. The output
range is exactly `C`'s extent, so ghost points never satisfy the equality
and need no `G_k`. A contracted name that `e_k` reads but `a_k` does not
occurs in this body only through the filter, so `expr` takes §9.1's
`ifelse` guard. A scalar `C` has no output index and no equality: the
term is the filtered sum over the entry's points (on `wrt: "time"`,
`_vjp_t = Σ_k Σ_rows a_k · λ[row]`). On `wrt: "forcing"` this is §4.3's
`ḡ_B` scatter-add; on `wrt: "parameters"` it is the parameter cotangent.
`_lam_R_k` is `_vbar_<o>` when `R_k` is a node `o` (§9.1); the intermediates
are each node's `_vbar_<o>`, in reverse node order, so each reads only
cotangents already defined: the reverse sweep through the observed graph.

**Stencil nodes.** The document is that of the system with every shared
scalar definition of its array references stored. Before the pass, each
candidate (§9.1, use nodes) of a source equation other than an `ic` one
that has stencil nodes (§3.6), whose arguments that depend on a column of the
axis are bare names (none a target of the `forcing` axis), at least one of
them, and whose cells start at 1, is written through them: for each stencil
node S, in code-point order, an observed `<P>.<D>_node<n>_<S>` with the
`jcax<size>` index sets (§8.1) of S's array as its shape, defined by
`D.node_<S>@<shape>` at the reference's arguments and the other nodes'
observed; and the reference itself, wherever the equations read it outside
the bindings of a reference, by `D.swept@<shape>` at the same. A reference
that some source equation reads at an index (`index(D(…), …)`, not whole) is
stored too: an observed `<P>.<D>_value<n>` of the reference's extents, defined
by the `D.swept@<shape>` reference and read in its place wherever it is read at
an index; where an equation reads it whole, it stays the reference. An equation that
reads several such references at its cells then reads arrays, where it would
otherwise evaluate every one of them at each combination of their boundary
regions. `n` counts D's
references so written in the code-point order of their canonical JSON; `<P>.`
is the component (§8.1) of the first equation reading the reference, absent
in an unscoped source; a `.` in the rest of the name is written `_`; and `_`
is appended until the name is clear of the system's. The new equations follow
the source's, references in that order, each one's stencil nodes before its
value. Everything else in this section and
§9.1 is then of that system: the new observed are nodes, each evaluated once,
and a coefficient or an equation that needs a forward value reads the array
that holds it. A guard, a zero cotangent and a NaN are treated exactly as
between any two nodes. A system with no such reference is unchanged, and so
is its document. The documents of §9.2, §9.4 and §9.7 do not use stencil
nodes.

**Sum terms.** A sum `Σ w·g` whose weights `w` read no column and whose part
`g` reads one at several points has one band per read, each with the whole of
`w`: its cotangent would be summed over the weights once per read. The
document is that of the system with `g` stored, so that this weighted sum is
`g`'s cotangent, computed once, and each read takes its share from it. After
the stencil nodes are stored, each source equation other than an `ic` one is
walked from the root, through ordinary operands and unfiltered, unjoined
`faq` bodies, skipping reference bindings. At an `ifelse`, walk only the
branch selected at the lower bounds of all enclosing index ranges, and only
when those ranges are static and nonempty and the guard can be decided
there by the clipping rules. This gives nested guards a common point at
which the source evaluates the branch.
At a `faq` whose ⊕ is `+` and whose `⊗` is `*` (`reduce` `"+"`, `semiring`
`sum_product`, or neither):

- *The part.* From the summand, go to the one operand that reads a column
  while the node is `*`, `+` or `-` with exactly one such operand, or `/` with
  it in the numerator; and to the body while the node is itself a sum of this
  kind with no output index. The part `g` is where this stops. "Reads a
  column" is: depends on a target of the pass through the observed (on the
  `forcing` axis, a target itself not included).
- *Its indices.* `i = (i_1, …, i_n)`, the names of the enclosing `faq` nodes
  that occur free in `g`, in the order they are bound: an outer `faq` first;
  within one its output names, then its other range names in code-point
  order.
- *Its reads.* The distinct reads of a column in `g` (a name, or `index(C, …)`
  by its canonical JSON), those inside a scalar definition it references taken
  at the reference's arguments. There are `r` of them.

The sum is written through the array of its terms when all of these hold:

1. `n ≥ 1`, `r ≥ 2`, and every index of `g` has a static range (an interval of
   integers or an index set). `g` reads no column array as a whole.
2. No index of `g` occurs in an enclosing branch condition or is bound
   again inside `g`. Stop the descent to `g` before any filtered or joined
   sum, keeping its selection inside the term. Thus the branch witness
   applies to every cell of the terms array.
3. *Work.* With `c` the cells of the array (the product of `g`'s extents) and
   `p` the product of the extents of the enclosing names with a static range
   that do not occur in enclosing branch conditions: `r·c < (r - 1)·p`. The left side is what the
   reads of the array's cotangent cost, the right side the repeated sums it
   saves.
4. *Memory.* `c` is at most 8 times the cells of the column arrays `g` reads,
   counted once each (a scalar is one cell). The arrays this rule adds
   therefore hold at most 8 times the arrays each one reads.

Otherwise the walk goes on into the body, and the sum is differentiated as it
is written. The array is an observed with the `jcax<size>` index sets (§8.1) of
its extents as its shape, defined by
`faq{ output_idx: i, ranges: i_d ∈ [1, hi_d - lo_d + 1], expr: g }` with
`i_d ↦ i_d + (lo_d - 1)` where `lo_d ≠ 1`, and the sum reads
`index(<observed>, i_1 - (lo_1 - 1), …)` in `g`'s place (`i + c`, `i - c`, or
`i` alone, as the sign of the shift is).

*In a definition.* A reference to an array definition D that reads no
enclosing index, whose arguments that depend on a column are bare names, none
at a structural parameter, is walked through D's body at its binding shape,
with those parameters (`<p…>`, their tags as in `vjp_p` (§3.6), in D's order,
joined by `,`) as the columns. When that writes a sum of D through its terms,
two kinds of definitions are derived, each once: `D.terms<k>.<p…>@<shape>`,
the `k`-th array of terms over the parameters of D it reads, and
`D.summed.<p…>@<shape>`, D's body with the arrays read, each one more
parameter `_s1`, `_s2`, … (after D's own, in the order met; `_` appended until
clear of D's parameters and index names). A reference inside D's body is
treated the same way, its arrays becoming parameters of D's. The equation
reads `D.summed.<p…>@<shape>` at its own bindings and the arrays' observed,
each defined by a reference to `D.terms<k>.<p…>@<shape>`. D itself is never
expanded.

The observed is named `<P>.<X>_terms<n>`: `<P>.` is the component of the
equation (absent in an unscoped source), `X` the definition whose reference
the equation reads, or the equation's own variable, with every character other
than a letter, a digit or `_` written `_`; `n` counts them per name; `_` is
appended until clear of the system's names. One value (by canonical JSON) is one
observed, wherever it is read. The new equations follow the source's in the
order they are met. Everything else is then of that system, as for stencil
nodes, and a system with no such sum is unchanged. The documents of §9.2,
§9.4 and §9.7 do not use sum terms. The order of additions in a cotangent
changes, so a value agrees with that of the document without them to rounding.

**Adjoint terms.** A use node (§9.1) `x`, a reference to D with bindings
`B`, lands on each column its arguments name: after the terms of the bands
whose column is `C` (an output's or a node's), each use node landing on
`C` (in node order, then D's parameters in order) adds the term

```
apply_operator{ name: D.vjp_p@<shape>, bindings: { q: B[q] for each parameter q
                of D the adjoint definition reads, cot: _vbar_<x> } }
```

for each parameter `p` whose argument is `C` (§3.6; `D.vjp_p.strong@<shape>`
when a guard can make `x`'s cotangent zero, §9.1). It is the sum of the
terms the bands composed through `x` would write, reassociated: each band
of D is contracted with `x`'s cotangent once, whatever number of bands
read `x`, so a definition applied to many fields writes its transposed
stencil once and each field reads it by reference. The observed those
bindings read are kept in the document's base as a coefficient's are
(§9.1).

None of the conjuncts compares a contracted name with the node's own output
index by `<`, `<=`, `>` or `>=`, so the node is not a scan (esm-spec
§4.3.1): it folds ascending over its contracted names, and its value is
fully determined by the esm-spec.

**Evaluation cost (required of EarthSciAST).** Evaluated as written, the node
costs `|output box| × |row box × contracted box|`: quadratic in the grid for a
state vjp. An evaluator used for production MUST recognize the
**equality-filter scatter**: a `faq` whose `filter` is a conjunction that
contains, for an output index `j_d`, a conjunct `j_d == e` or `e == j_d` with
`e` reading none of the node's output indices (the first such conjunct per
`j_d`, in filter order; any later one is an ordinary conjunct). Output
indices with no equality conjunct iterate outside the pass as ordinary
output indices. The evaluator evaluates such a node in ONE pass over the
box of the non-output names, in the same ascending order the naive
evaluation visits them. At each point it computes every bound `e` (none
reads an output index), skips the point if one is not an integer in its
`j_d`'s range, binds each `j_d := e`, and only then evaluates the remaining
conjuncts and, where they hold, the body, folding it into output cell `j`.
The remaining conjuncts and the body may read the output indices: with
`j_d` bound to `e` they see exactly the values the naive evaluation gives
them at that point of cell `j`, where every other `j_d` fails its equality.
Each output cell then receives exactly the terms it receives naively, in
the same order, so the result is bit-identical (the license has the form of
esm-spec §4.3.1's running-accumulation license); the cost is
`|row box × contracted box|`. When every bound `e` is closed at build time
(it reads only index names, literals, folded metaparameters and `const`
gathers: always for `col_idx` on the `parameters` and `forcing` axes, §4.3,
and for `col2_idx` on those second axes, §4.4), an evaluator MAY compute
the scatter map once at build time. A states-axis `col_idx` that gathers
through a table that is not `const` is not closed, and the map is then
recomputed at each call.

This optimization is an EarthSciAST change in each language, tracked
there; until it lands, `VjpEval` documents are correct but quadratic. (At
the time of writing EarthSciAST.jl's native compiler refuses such a node
outright, `compiler_refused_rule`, and its interpreter evaluates it.)

**Gather form.** For a scalar row, use the contracted names and their
ranges as the row box for the gather rule below, leaving the scalar
cotangent unindexed. Thus a sum reading `p[i]` contributes directly at
output index `i` without an equality filter over a second index.

Most bands need no scatter at all: when every column
index `e_{k,d}` is either a distinct row name `r_d` of the band, alone or
shifted by an integer literal (`r_d`, `r_d + c`, `c + r_d`, `r_d - c`), or
an integer literal `c_d`, the band has an index name, no `where` (`ω_k`)
and no join, and every reduced name (a row name no column index reads,
a contracted name) occurs in the body or in an extra conjunct (§9.4's
`G_k`), the column point `j` is the row point with `r_d = j_d - c_d`, and
the term is written as a gather instead of the filter above:

```
makearray{ regions: [[1, n_{C,1}], …], [[lo_1, hi_1], …];
           values:  [0.0, faq{ output_idx: (r_d, or 1 at a literal dimension),
                               ranges:     r_d ∈ [lo_d, hi_d], the other row
                                           names over their box, then γ_k,
                               filter:     and(the extra conjuncts),
                               expr:       a_k · λ[ρ_k] with r_d ↦ r_d - c_d }] }
```

with `[lo_d, hi_d]` the band's box of `r_d` shifted by `c_d` and clipped to
`[1, n_{C,d}]` (`[c_d, c_d]` at a literal dimension, the term dropped when
`c_d` is outside it, or when a clipped box is empty), the substitution
simultaneous (`r_d - c_d` the binary `-`; none when `c_d = 0`) and
includes the arguments in nested operator bindings. The
`filter` present only when there are extra conjuncts (`and` only for more
than one), and the `makearray` omitted (the `faq` alone) when every
`[lo_d, hi_d]` is `C`'s whole extent. A body in which a substituted name is
bound (a nested `faq`'s `ranges` or `output_idx`) keeps the scatter. It is
the same sum, cell by cell in the same order, with no equality filter, so
it costs the row box on any evaluator. Every scatter of §9.3, §9.4 and
§9.7 takes this form where it applies.

### 9.4 Second-order contraction (`HvpEval`)

For a pair `[a1, a2]` with `S` stages and no active recurrence on either
axis, the **first pass** is `a1`'s and the **second pass** `a2`'s (§9.1;
one pass when `a1 = a2`). The contraction `g = ∇_{a2} Σᵢ μᵢᵀ J wᵢ` is
formed forward-over-reverse through the nodes, never from the pair's
composed entries (§4.4). With distinct axes, the second pass supplies its
column layout and the nodes reached by the second-order bands. State rows
are differentiated on the first axis:

- **Second-order bands.** For each band `k` of the first pass's band list,
  in order, the bands of its coefficient with respect to every column of
  the second pass that the coefficient reads (an `a2` target or a
  second-pass column observed, in code-point order), by §4.4's production
  rule: differentiated at its sites and broadcast over `k`'s rows (the
  second pass's column observed that a column index needs inlined into the
  coefficient first), merged and normalized, and nothing composed. Each is
  an entry with `k`'s `row`, `col` and `col_idx`, `col2` the second column.
  An entry's **scatter column** is its `col2` (the `contract` form) or its
  `col` (the `symmetric` form, a `["states", "states"]` pair only), its
  **gather column** the other.
- **Stage sweeps.** Per stage `i`, the first pass's tangent `_vdot<i>_<o>`
  with directions `_w<i>_<C>` (on a time pair the scalar `_w<i>_t`, read
  bare) and cotangent `_vbar<i>_<o>` with cotangents `_mu<i>_<R>`, written
  as §9.1 writes `_vdot_<o>` and `_vbar_<o>`, for the nodes the contraction
  reads only: a tangent for each first-pass node that is a second-order
  band's gather column and each node those depend on (transitively), a
  cotangent for each first-pass node that is a second-order band's row and
  each node that reads those (transitively). A first-order band is read
  when its row has a tangent or its column a cotangent.
- **Second-pass nodes.** The second-pass column observed that is the
  scatter column of a second-order band, and every column observed their
  second-pass direct bands reach. Their **back bands** are their own
  second-pass direct bands, nodes in reverse node order (among themselves,
  §9.1), each node's in column order.

The base's coefficients (§9.1) are, in this order, the second-order bands',
the first band list's bands that are read (in list order), and the back
bands' — except, when the passes are one, a back band already among the
first list's read bands, which is read from there.

With `cotᵢ(k)` the read at `ρ_k` of `_mu<i>_<R_k>`, or of `_vbar<i>_<o>`
when the row is a node `o`, and `dirᵢ(X, e)` the read at `e` of `_w<i>_<X>`,
or of `_vdot<i>_<o>` when `X` is a node `o`, entry `k`'s term is §9.3's
equality-filter scatter onto its scatter column:

```
contract:   filter and(ω_k, G_k, col2_idx_k == j)   expr a_k · M_k,
            M_k = Σ_{i=1..S} cotᵢ(k) · dirᵢ(C_k, e_k)
symmetric:  filter and(ω_k, G2_k, e_k == j)        expr Σ_{i=1..S} cotᵢ(k) · a_k · dirᵢ(col2_k, col2_idx_k)
```

(each stage's product a binary, resp. three-argument, `*` in that order,
the stages a `+` fold) with `G_k` the gather column's in-extent conjuncts
(§9.1: `a1`'s rule for a target, `states`'s for a node) and `G2_k` likewise
for `col2` (`states`'s). A first-pass column observed that is a gather
column must be a first-pass node; the producer fails otherwise. An entry
with no index names whose gathered column is a ghost is dropped at build
time, as in §9.2. A back band `b` of node `o` contributes §9.3's scatter of
`a_b · _hbar_<o>[ρ_b]` onto its column.

Guards (§9.1) hold the same way. The stage sweeps write §9.1's strong
terms, over the first pass's read bands. In a second-order term whose row
is a first-pass node a guard can make zero (over those read bands), each
stage's product `cotᵢ(k) · dirᵢ` (contract) is strong in `cotᵢ(k)`, and
`a_k · M_k` is strong in `M_k`; when `a_k` holds a guard and the gathered
column is a node, `a_k · M_k` is first made strong in `a_k` (that strong
term is then the `y` of the strong in `M_k`). In the symmetric form each
stage's three-factor product is made strong in `a_k` (when it holds a guard
and `col2` is a node), then in `cotᵢ(k)` (when the row is such a node). A
second-pass node a guard can make zero is one onto which a second-order
band scatters whose coefficient holds a guard or whose row is a first-pass
node a guard can make zero, or a back band lands whose coefficient holds
a guard or whose row is such a second-pass node (reverse node order of the
second pass); a back band read from it is strong in `_hbar_<o>[ρ_b]`.

**Second-order cotangents.** Each second-pass node `o` has `_hbar_<o>`, a
§9.1 intermediate over `o`'s extents: the fold of the second-order terms
whose scatter column is `o` (in entry order), then of the back-band terms
whose column is `o` (in back-band order), a node column taking the `states`
ghost rule. Each output `_hvp_<C2>` (a column variable of `a2`, or a state
in the symmetric form) is the fold of the second-order terms scattering
onto it, then of the back-band terms with column `C2` (`a2`'s rule, the
`states` rule in the symmetric form).

**Names and layout.** After the inputs: per stage `i`, every `_vdot<i>_<o>`
(node order), then every `_vbar<i>_<o>` (reverse node order), each of the
nodes above; then every `_hbar_<o>` (reverse node order of the second-pass
nodes); then the outputs.

This is the contraction of §4.4 in both forms: with `y_r` the columns row
`r` reads directly, `g = Σ_r Σᵢ cotᵢ(r) · (dy_r/dx₂)ᵀ (∂²r/∂y_r²) (dy_r/dx₁) wᵢ`,
`cotᵢ(r)` the full adjoint of `r` (the stage sweeps' cotangent), `(dy_r/dx₁) wᵢ`
the stage sweeps' tangent, `∂²r/∂y_r²` the second-order bands, and `(dy_r/dx₂)ᵀ`
the back bands' reverse sweep. `∂²r/∂y_r²` is symmetric (§4.4: both
orientations of a pair of first-pass columns are entries), so either column
may be scattered on a `["states", "states"]` pair. The document records
which form it holds in its model name (`HvpEval` or `HvpEvalSymmetric`).
Through an active recurrence the contraction is §9.7's.

### 9.5 Matrix storage and scatter plans

Assembling `J` into a consumer's storage stays §8's split: the evaluation
document gives the band fields, and the scatter plan, a conformance
artifact, says where each field cell goes. Executing a plan is the
consumer's (an integrator's) work, not this repository's.

### 9.6 Conformance

File names follow §5's per-axis naming: the states axis has no infix, every
other axis is named, `<name>.<axis>.*`. Each axis whose value golden exists
(`<name>.jvals.json`, `<name>.<axis>.jvals.json`) carries
`<name>[.<axis>].jvp.evaldoc.json` and `<name>[.<axis>].vjp.evaldoc.json`
(`tgrad_photolysis.time.jvp.evaldoc.json`, `forcing_bracket.forcing.vjp.evaldoc.json`).
A `.w0` value golden is a second point of the same axis and adds no
document. Each second-order pair carries
`<name>.<a1>-<a2>.hvp.evaldoc.json` (`HvpEval`) and, on a
`["states", "states"]` pair, also `<name>.states-states.hvp-sym.evaldoc.json`
(`HvpEvalSymmetric`), so both contraction forms are checked (§5 item 3).
Their stage count `S` is the number of stage pairs in the pair's
`*.hvals.json` (two). All are byte-compared across bindings. Their
values are checked by evaluating the document with EarthSciAST at each
pinned point of the axis's value goldens and comparing with the product
computed from the golden itself (`J v`, `Jᵀ λ` from the `*.jvals.json` at
seeded `v`, `λ`; the `*.hvals.json` `g` at its pinned stage pairs), under
§5 item 3's tolerances. No binding needs an evaluator of its own for this
check.

### 9.7 Through recurrences: tangent and adjoint sweeps

When the axis's pass (a pair's first pass) has an active recurrence (§4.5),
the product documents are built from the EXTENDED system, not from the
materialized entries: no transfer recurrence is formed, and each product
runs one sweep per recurrence instead — `O(N)` per line where the
materialized `T` costs `O(N²)`. The sweeps are esm-spec §4.3.1.1
recurrences, which EarthSciAST executes.

**Common form.** The base (§9.1) reads the coefficients, column indices and
guards of, in this order (which is also the hoisting order): for `JvpEval`
and `VjpEval`, the extended state bands then the recurrence bands; for
`HvpEval`, the second-order entries, then the first pass's state and
recurrence bands, then the recurrence bands of the second axis's extended
pass (seeded with the first axis's targets, over the same recurrences).
When the axes are equal the second pass is the first: its recurrence bands
are not read again, and the second pass's terms use the first pass's
(hoisted) coefficients. Each intermediate is an
observed: `{"type": "unknown", "shape": <V's declared shape>}` defined by a
bare-LHS equation, generated after the inputs and before the outputs in the
order below, its equation placed after the inputs' and before the outputs'.
Every sweep is one `faq` over `V`'s frame (the frame names, the frame
ranges) whose body is one n-ary `+` of terms (§9.1; §4.5's term, zero
`0.0`), and a recurrence column is read with the `states` ghost rule (§9.1)
on every axis. `R` is a state, `C` a column variable of the axis, `V`, `W`
recurrences, `i` a stage.

**Tangent sweep** `_vdot_<V>` (directions `dir`): per band of `V`'s
definition, in order, a self band reads `_vdot_<V>` itself (§4.5); a band
whose column is a target `C` reads `dir_C` at its (substituted) column
index, and one whose column is another recurrence `W` reads `_vdot_<W>`,
each with §9.1's in-extent conjuncts as conditions (`e_d >= 1`, `e_d <= n_d`
per dimension, none when every point is in extent; a forcing ghost is
refused).

**Adjoint sweep** `_vrev_<V>` (cotangent source `src`): the accumulated
cotangent of `V`, written ascending on the REVERSED axis (`k̃ = lo + hi − k`):
the body is `src[F_o…, lo + hi − F_d]` followed by one term per self band,
in order — its axis row at `(lo + hi − F_d) + ℓ` (`ℓ` with the other row
names substituted), its other rows at the frame names; conditions: the row
box (both sides on the axis), `ℓ >= 1` (unless an integer literal `≥ 1`),
`F_d − ℓ >= lo`, then the band's `where`; read `_vrev_<V>[F_o…, F_d − ℓ]`.
The cotangent of a recurrence row `W` at row point `ρ` is
`_vrev_<W>[ρ_o…, lo + hi − ρ_d]`.

**Cotangent source** `_vbar_<V>` (cotangents `λ`): the left fold, over the
extended bands (state bands then recurrence bands) whose column is `V` and
whose row is not `V`, of §9.3's scatter term onto `V`'s cells with body
`coef · λ[row]` — `λ_R` for a state row, the reversed read for a recurrence
row; zero (§9.1) when none reads `V`.

| Document | Intermediates (per recurrence, in recurrence order) | Outputs |
|---|---|---|
| `JvpEval` | `_vdot_<V>` (directions `_v_<C>`) | §9.2 over the state bands; a column `V` reads `_vdot_<V>` |
| `VjpEval` | all `_vbar_<V>` (cotangents `_lam_<R>`), then all `_vrev_<V>`; each `_vbar` equation directly before its `_vrev` | §9.3 over every extended band (state, then recurrence) whose column is `C`, cotangent as above |
| `HvpEval` | per stage `i`: all `_vdot<i>_<V>` (directions `_w<i>_<C>`), all `_vbar<i>_<V>` (cotangents `_mu<i>_<R>`), all `_vrev<i>_<V>`, the three equations of one recurrence together; then all `_hbar_<V>`, all `_hrev_<V>`, each pair together | below |

**Contraction.** `M_k = Σᵢ cotᵢ[row] · dirᵢ[col]`, with `cotᵢ` the input
`_mu<i>_<R>` or the reversed `_vrev<i>_<W>`, and `dirᵢ` the input `_w<i>_<C>`
or `_vdot<i>_<W>`; the symmetric form's body is `Σᵢ cotᵢ[row] · a_k ·
dirᵢ[col2]`. A second-order entry whose scatter column (`col2` in the
contract form, `col` in the symmetric one) is a recurrence `V` lands in
`_hbar_<V>`, followed by, for each second-pass recurrence band of a row
`W ≠ V` whose column is `V`, the scatter of `coef · Ĥ_W` (`Ĥ_W` the reversed
read of `_hrev_<W>`); `_hrev_<V>` is the adjoint sweep of `_hbar_<V>` over
the second pass's self bands. An output `C2` is the fold of the entries
scattering onto it (§9.4), then of the second pass's recurrence bands whose
column is `C2`, each `coef · Ĥ_row` scattered by §9.3 (the second axis's
ghost rule for a target).

This is the Lagrangian of `φ = Σᵢ μᵢᵀ J wᵢ` with `J = F_x + F_V dV/dx`:
`V̇ᵢ = G V̇ᵢ + B wᵢ` is the tangent sweep, the multiplier `Âᵢ = F_Vᵀ μᵢ +
Gᵀ Âᵢ` of its residual the adjoint one, the second-order bands of the
extended system contracted with `(μᵢ, Âᵢ) × (wᵢ, V̇ᵢ)` give the explicit
gradient and the cotangent `V̄` of `V`, and `Ĥ = V̄ + Gᵀ Ĥ` carries `V̄`
back through `V`'s own dependence on the second axis.

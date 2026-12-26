# Project Instructions for AI Agents

Do not put "Co-Authored-By: Claude ..." in any commit messages. Claude is an LLM and LLMs cannot take responsibility for outputs, therefore they cannot be authors.

## Build & Test

```bash
# Julia (reference implementation)
julia --project=pkg/EarthSciASTDiff.jl -e 'using Pkg; Pkg.test()'

# Cross-language conformance (Julia, Python, Rust) against whatever
# EarthSciAST each environment resolves
./scripts/test-conformance.sh

# The EarthSciAST releases CI tests each binding against (lowest and latest
# inside each manifest's range; Python 3.11+)
python3 scripts/earthsci-ast-versions.py

# Regenerate band goldens after an INTENDED rule/format change
julia --project=pkg/EarthSciASTDiff.jl scripts/regenerate-goldens.jl

# Scaling ladder for the symbolic step. `--synthetic` needs no document and
# prints a fitted d log t / d log n per primitive; anything above ~1.2 there
# is a pass that will not finish on a document flattened over a real grid.
julia --project=pkg/EarthSciASTDiff.jl scripts/bench-jacobian-bands.jl --synthetic

# Per-stage timings (load, flatten, sysview, jacobian_bands) of whole
# documents, e.g. a planner's probe documents over growing term counts
julia --project=<env> scripts/bench-jacobian-bands.jl --stages doc1.esm doc2.esm ...
```

NOTE for agents on the shared UIUC cluster: `Pkg.test()` resolving a fresh env
can contend on the shared depot. Prefer a persistent scratch env that
`Pkg.develop`s both this package and a local EarthSciAST checkout, then
`include("pkg/EarthSciASTDiff.jl/test/runtests.jl")`. Never commit a
Manifest.toml or a `[deps]` path override.

## Architecture

EarthSciASTDiff differentiates `.esm` expression ASTs symbolically and emits
the Jacobian as structured bands (see `esm-jacobian-spec.md`, the draft spec
that will merge into EarthSciAST's `esm-spec.md`). Layout mirrors EarthSciAST:
`pkg/` holds language implementations (Julia is the reference), `tests/`
holds shared fixtures + goldens that all future bindings must match.

Python binding (`pkg/earthsci-astdiff-py/src/earthsci_astdiff/`): a module-
for-module mirror of the Julia source map below, plus `simplify_port.py` — a
faithful port of the Julia reference's `EarthSciAST.simplify` (the bindings'
own simplifiers differ in commutative-argument handling, and the goldens pin
the Julia behavior; never switch the band calculus back to
`earthsci_ast.expression.simplify`). Tests import `earthsci_ast` from a
sibling EarthSciAST checkout when it is not installed (see tests/conftest.py).
Python has no operator-reference layer (operator_refs.jl / .rs): every
Python EarthSciAST release so far expands `apply_operator` references at
load (its `ExprNode` has no `bindings`), so it differentiates the expanded
tree. The goldens that depend on kept references skip while the installed
loader expands them (`ref_golden` in tests/conftest.py, a check of the
loader's behavior, not of a version); port the layer once a release keeps
them.

Rust binding (`pkg/earthsci-astdiff-rs/src/`): same module map; the
`earthsci-ast` dependency is a crates.io version range in Cargo.toml, patched
to a sibling checkout only for testing against EarthSciAST `main`.

Dependency on EarthSciAST: each manifest (Julia `[compat]`, Cargo, PEP 508)
declares a version RANGE of published releases. conformance.yml — the release
gate — tests every binding at the lowest and the latest release in its range
(`scripts/earthsci-ast-versions.py`); upstream-main.yml tests against
EarthSciAST `main` as an early warning and gates nothing. Both call
bindings.yml, the one definition of the three suites: change it there. So never raise a
floor to an unreleased EarthSciAST version: a change that needs an unreleased
upstream feature waits for that EarthSciAST release (or skips the dependent
tests with a version check until it lands).
Two Rust-specific parity traps are already handled — Julia `fld` is floor
division (NOT `div_euclid`, which differs for negative divisors), and
`simplify_port.rs` carries the same Julia-simplify port as Python.
No binding evaluates anything: the values are EarthSciAST's, from the
emitted documents. Rust's `points.rs` is the structural point walk (band
point → row/column cell) the patterns and scatter plans share. The bindings'
value tests get every number by running the emitted documents through
EarthSciAST's interpreter (`pkg/earthsci-astdiff-rs/tests/common/docvals.rs`,
`pkg/earthsci-astdiff-py/tests/docvals.py`, mirroring Julia's
`test/docvals.jl`); never add a value evaluator back to a package, nor a
test oracle that evaluates band coefficients itself.

Causal recurrences (spec §4.5, §9.7) are in every binding
(`recurrence.jl` / `recurrence.rs` / `recurrence.py`), and the Julia
reference writes the goldens of `recurrence_sweep` and `pbl_rank1` like any
other. Each binding checks their values against central differences of
the source right-hand side.

esm 2.0.0 (EarthSciAST 0.11) removed `fn` (`datetime.*`,
`interp.*`), `table_lookup` and the `aggregate` spelling: there are no
rules for them. Their esm:std template replacements expand at load into
core ops and differentiate through the `index`-of-a-literal-array rule
(spec §3.2, §3.4). A simplified coefficient can then hold a non-finite
literal (the calendar templates' `0/0` branch); `canon_lits` writes it back
as `0/0` / `±1/0` in every binding.

Julia source map (`pkg/EarthSciASTDiff.jl/src/`):
- `hashcons.jl`     — structural interning (`StructIndex`/`sid`): subtree
  equality at O(1) per compare. Use it, NOT `skey`, wherever a pass compares
  structures once per node — `skey` re-serializes the whole subtree, which
  makes such a pass Θ(n·depth) on a flattened document
- `scalar_rules.jl` — per-op derivative table; MUST match spec §3 row-for-row
- `simplify_branches.jl` — `ifelse`-aware simplification (equal-branch
  collapse, same-condition path pruning); `_simp` = the coefficient simplifier
- `cse.jl`          — hash-consed repeated-subtree extraction into zero-param
  `expression_templates` (`cse_templates` / `expand_templates`, spec §4.1)
- `bands.jl`        — array-level band calculus (faq/makearray)
- `operator_refs.jl` — operator references (`apply_operator`), never
  expanded: derived definitions `<D>.d_<p>` and the chain rule for scalar
  definitions, bands `<D>.d_<p>.b<k>` composed at each use for array
  (stencil) definitions, the `operators` blocks of derived documents. The
  ONE reference-aware layer (Rust `operator_refs.rs` mirrors it)
- `clip.jl`         — static region clipping (affine breakpoint splits, exact
  guard decision, equal-coefficient band re-merge)
- `inline.jl`       — observed inlining + index-of-makearray lowering
- `companions.jl`   — time companions (spec §4.2): the time pass keeps each
  observed that moves with `t` as a column and composes its bands with that
  observed's companion `_dt_<o>`, whose definition is built once from the
  observed's own; a pair `["time", a2]` takes `t` second, as the time bands
  of each `a2` entry's coefficient by the same rule (spec §4.4) (Rust
  `companions.rs`, Python `companions.py`)
- `steps.jl`        — named steps (spec §4.6): the bands of a row composed
  through the observed graph on the states, parameters and forcing axes,
  each observed differentiated once and its composed bands memoized; in
  full mode each band's coefficient is a named intermediate
  `_d<u|p|f>_<o>_<k>` over the names it reads (`_intermediates` finds
  those a band list reads, time companions included), and each guard-free
  sub-term of an observed's direct band onto a column observed is a named
  direct partial `_dd<u|p|f>_<o>_<k>`, defined with the conditions it
  stands under and keyed by its position, never by comparing trees. The
  terms of a coefficient's sum on one condition are one `ifelse`
  (`_merge_conditions`). `_steps_direct_row`
  / `_steps_direct!` give the DIRECT bands (nothing composed) that the
  product documents read. Never inline the
  observed of these axes into rows again (Rust `steps.rs`, Python
  `steps.py`)
- `recurrence.jl`   — causal recurrences (spec §4.5): recognition, the
  transfer recurrence `T = (I − G)⁻¹`, `materialize` (the chain rule
  through `T`) and the tangent/adjoint sweeps products.jl's §9.7 documents
  run; the extended system itself (`ExtendedBands`) is jacobian.jl's
- `eval_cse.jl`     — evaluation-model CSE (`hoist_observed`): repeated
  coefficient subtrees become observed-array buffers of the derived eval
  model (compile-time / per-call duplicate-work control)
- `emit.jl`         — "jacobians" block, goldens writer, derived eval model
- `assemble.jl`     — the structural pattern over the source's state layout
- `structure.jl`    — structure classification from column-index expressions
- `factorization.jl`— FactorizationPlan interface + block-diagonal LU plan
- `products.jl`    — product documents (spec §9): `Jv`, `Jᵀλ` and the
  second-order contraction as derived ESM documents EarthSciAST evaluates
  (`jvp_document` / `vjp_document` / `hvp_document`). Built from the DIRECT
  bands of a pass (`_steps_direct_row`, never the composed named steps):
  each column observed is a node with a tangent `_vdot_`, a cotangent
  `_vbar_` (reverse sweep) and, second order, `_hbar_` (forward over
  reverse), so a product stays the size of the right-hand side. Through an
  active recurrence the §9.7 sweeps over the extended system instead
- `scatter.jl`     — scatter plans (spec §8): band fields → lane blocks,
  sparse lane blocks, column bands, CSR; `bind_plan` checks one against a
  source (executing it is the consumer's)

## Conventions

- Conventional commits: `type(scope): description` (e.g. `feat(julia): …`,
  `spec: …`).
- Sparsity is STRUCTURAL (occurrence; branches unioned). Never derive a
  pattern from numeric evaluation, and never silently return 0 for an op
  without a rule — throw.
- Any change to derivative rules or the block format is a spec change:
  update `esm-jacobian-spec.md` and the goldens in the same commit.

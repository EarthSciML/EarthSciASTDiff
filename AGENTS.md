# Project Instructions for AI Agents

## Build & Test

```bash
# Julia (reference implementation)
julia --project=pkg/EarthSciASTDiff.jl -e 'using Pkg; Pkg.test()'

# Cross-language conformance (currently Julia-only)
./scripts/test-conformance.sh

# Regenerate band goldens after an INTENDED rule/format change
julia --project=pkg/EarthSciASTDiff.jl scripts/regenerate-goldens.jl

# Scaling ladder for the symbolic step. `--synthetic` needs no document and
# prints a fitted d log t / d log n per primitive; anything above ~1.2 there
# is a pass that will not finish on a document flattened over a real grid.
julia --project=pkg/EarthSciASTDiff.jl scripts/bench-jacobian-bands.jl --synthetic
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

Rust binding (`pkg/earthsci-astdiff-rs/src/`): same module map; the
`earthsci-ast` dependency is a sibling-checkout path dep in Cargo.toml.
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
  each observed differentiated once and its composed bands memoized; an
  array every path passes that is smaller than the target is a column of the
  pass (`_narrow_steps`, from shapes and structure-only bands); in
  full mode each band's coefficient is a named intermediate
  `_d<u|p|f>_<o>_<k>` over the names it reads (`_intermediates` finds
  those a band list reads, time companions included), and each guard-free
  sub-term of an observed's direct band onto a column observed is a named
  direct partial `_dd<u|p|f>_<o>_<k>`, keyed by its position, never by
  comparing trees. Never inline the
  observed of these axes into rows again (Rust `steps.rs`, Python
  `steps.py`)
- `eval_cse.jl`     — evaluation-model CSE (`hoist_observed`): repeated
  coefficient subtrees become observed-array buffers of the derived eval
  model (compile-time / per-call duplicate-work control)
- `emit.jl`         — "jacobians" block, goldens writer, derived eval model
- `assemble.jl`     — the structural pattern over the source's state layout
- `structure.jl`    — structure classification from column-index expressions
- `factorization.jl`— FactorizationPlan interface + block-diagonal LU plan
- `stencil_nodes.jl` — stencil nodes (spec §3.6, §9.3): before a `Jᵀλ`
  document is written, a scalar definition that an array definition's cells
  share becomes an array of its own (`D.node_<S>@<shape>`, read by
  `D.swept@<shape>`), so the reverse sweep has one cotangent per value
  instead of one composed band per path. A value such a definition's own
  body computes at several places is one more (`S.part<k>`), so its partials
  share it. Selection is by the references and the authored body's structure
  alone; never add a case for a named operator (Rust `stencil_nodes.rs`;
  Python's loader expands references, so it has none)
- `sum_terms.jl`    — sum terms (spec §9.3), after the stencil nodes: the part
  of a sum's summand that reads a column at several points becomes an array
  over the indices it uses (`D.terms<k>.<p…>@<shape>`, read by
  `D.summed.<p…>@<shape>`), so the reverse sweep forms the weighted sum of the
  cotangent once, not once per read. Selection is by the sum's structure and
  the sizes the document gives (Rust `sum_terms.rs`, Python `sum_terms.py`)
- `products.jl`    — product documents (spec §9): `Jv`, `Jᵀλ` and the
  second-order contraction as derived ESM documents EarthSciAST evaluates,
  built from the direct bands of a pass with a tangent / cotangent per
  observed (a reverse sweep, never the composed named steps)

## Conventions

- Conventional commits: `type(scope): description` (e.g. `feat(julia): …`,
  `spec: …`).
- Sparsity is STRUCTURAL (occurrence; branches unioned). Never derive a
  pattern from numeric evaluation, and never silently return 0 for an op
  without a rule — throw.
- Any change to derivative rules or the block format is a spec change:
  update `esm-jacobian-spec.md` and the goldens in the same commit.

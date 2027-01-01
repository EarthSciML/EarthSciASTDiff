# Shared conformance fixtures

Cross-language test surface for EarthSciASTDiff (mirrors EarthSciAST's
`tests/`). Every language binding must produce byte-identical goldens.

- `valid/` — fixture `.esm` models exercising the differentiation surface:
  - `bd_chem.esm` — pure per-cell chemistry → block-diagonal structure +
    a `block_diagonal_lu` factorization plan
  - `adv_interior.esm` — interior stencil, constant faces → banded structure
  - `adv_react_2d.esm` — stencil + chemistry + scalar↔array coupling,
    zero-gradient faces, `max` limiter kink → general structure
  - `coupled_chem_advection.esm` — reaction system ⊕ advection through
    `operator_compose` + pointwise lift (differentiates the *flattened*
    system)
  - `data_fed_flat.esm` — data-fed parameters through a flattened system
    (spec §8.1): two components read three data-fed array parameters
    (`Chem.T`, `Chem.E`, `Box.P`, each with a scalar default) from two of
    the document's three data sources. Its evaluation document
    (`data_fed_flat.evaldoc.json`) keeps each parameter's `data` rule and
    carries the two sources they name, not the unread third; every binding
    checks that EarthSciAST builds the three as inputs (forcing slots of
    `rhs_program` in Julia and Rust, `loader_fields` in Python) and that the
    state bands (`data_fed_flat.bands.json`) are those of the same document
    without the rules
  - `lift_same_size_index_sets.esm` — EarthSciAST's pointwise-lift
    conformance case of that name: a scalar state lifted onto a 3 × 3 grid
    whose index sets `y` and `x` have the same size, named `[x, y]` by the
    operand `Wind.u` (esm-libraries-spec §4.7.5), here with a different `u`
    in every cell so the values pin the cell layout. Pins the shape
    `flatten` records on a lifted state through the view and the evaluation
    document (`lift_same_size_index_sets.evaldoc.json`, `.jvals.json`);
    skipped by a binding whose `flatten` records no lifted shape (before
    EarthSciAST 0.8)
  - `minmod_adv.esm` — minmod-TVD periodic advection (N = 16), a
    self-contained serialization of the EarthSciDiscretizations
    `advection_1d_periodic_minmod_tvd` problem — the limiter-family
    regression target for coefficient-size control (spec §4.1 templates)
  - `flux_form_adv.esm` — flux-form upwind advection with an inflow face:
    an observed edge-flux field defined by a makearray, read per cell
    (`F[i]`, `F[i+1]`) — the `index(makearray…)` lowering path; the static
    region clipping regression target (exact pattern, guard-free
    coefficients, no ghost entry on the inflow row)
  - `contracted_ops.esm` — contracted-index (`reduce: "+"`) faq nodes: a
    dense gathered matvec column (`u[j]`), a contraction-independent column
    (symbolic-sum coefficient), a row+contracted affine stencil (`u[i+k]`)
    under a makearray region, and a `conn[]`-table gather (`u[conn[i,k]]`)
    with a duplicated neighbor so contracted points accumulate — the
    `contracted` entry-field (§4) regression target
  - `contracting_observed.esm` — reads of contracting observed (§3.5): an
    array observed `s[i] = Σ_k u[i,k]²` read under a faq over `(i, k)` that
    binds the same `k` (the capture case), squared (chain rule through the
    nested sum), and a scalar observed whose sum is not its root — nested
    sums renamed apart, column-reading sites as `contracted` dimensions
  - `filtered_scan.esm` — filtered faq nodes (§3.5): an inclusive forward
    and an exclusive reverse scan, a filtered contracting observed read
    through a nested sum, a window with an index conjunct and a value
    conjunct, reseact's `Mz` level scan (`gk < gke` over `(gi, gke)` rows)
    and a constant-clipped window — the `where` entry-field (§4) target
  - `semiring_reduce.esm` — non-`+` reductions (§3.5): a running `max`
    (first argmax), a nested `min` observed, a suffix product (exclusion
    products), a `max_product` semiring, and a level search used as a
    subscript (one-hot over the axis)
  - `faq_operand_list.esm` — faq nodes carrying their operand list `args`
    (esm-spec §4.3.1), as reseact's boundary-layer mixing observed are
    written: a column sum `colsum[i] = Σ_k dp[k]·q[i,k]` with `args: ["q"]`,
    its broadcast mean, a bare-read scalar observed `c = Σ_k q[1,k]` with
    `args: ["q"]`, and a tendency `(mean − q)/tau + 0.01·c`. The operand list
    names whole arrays but reads nothing (spec §3.5): the bands are those of
    the same document with every `args` emptied (a column band contracted
    over `lev`, the diagonal, and the row read by `c`)
  - `pre_operator.esm` — `Pre` in a right-hand side, which is the identity
    there, so its derivative is its operand's (spec §3.2), and which is
    lowered to its operand before differentiation, so no emitted coefficient
    or product document carries a `Pre`: `Pre` of an indexed array state in
    a faq body, of a scalar state read by every cell, of one cell read by a
    scalar equation, a state read both through `Pre` and directly, nonlinear
    reads (`Pre(b)·a[i]`, `exp(Pre(b))·Pre(a[2])`), a read that equals a
    plain one only once `Pre` is lowered (`Pre(b)·b − b·b`), and whole-array
    `Pre` at array level (`D(c) = −k·Pre(c) + 0.3·Pre(a)`). Its bands equal
    those of the same document with every `Pre` removed
  - `onehot_clipped.esm` — structure-only merging (spec §2.1), its only
    golden `onehot_clipped.structure.bands.json`: a level-search subscript
    under a row-index `ifelse` (`c[kap]` on rows 1..2, `c[6 - kap]` on rows
    3..5), so clipping splits one one-hot column into two adjacent regions
    whose selections differ — two full bands, ONE structure-only band — and
    a state `e` defined by two equations whose same-structure bands on `c`
    meet at a row boundary and stay apart in both modes
  - `tgrad_photolysis.esm` — the time-derivative (`wrt: "time"`, spec §4.2)
    target: a photolysis rate `max(0, cos(ω t + φᵢ))` through an array
    observed, the esm:std `linear` template of `t` through a scalar
    observed, an `hour` factor (piecewise-constant: no time band), a
    `julian_day` source (continuous: `d[t]/86400`), and one autonomous row
    (an esm 2.0.0 document)
  - `tgrad_data_fixed.esm` — time bands with data held fixed (spec §4.2): a
    loss rate `jr = J0·max(0, cos(ω t))` declared without a shape and read at
    a cell (`index(jr, i, j)`), and a source `src = Ea + Eb` of parameters
    only, with operands of different rank, which the time axis must not
    follow. Its time golden, `tgrad_data_fixed.time.bands.json`, is checked
    byte for byte by every binding. On the (states, parameters) and (time,
    parameters) pairs `src` spans the union of its operands' index sets
    (esm-spec §4.3.4), [x, y]: bands, blocks and hvp documents byte for
    byte, and values (`*.hvals.json`) minted on EarthSciAST main plus
    EarthSciAST#819 (the Julia tests need both until #819 is released)
  - `tgrad_named_steps.esm` — time companions (spec §4.2): a scalar
    time-interpolation weight `w`, an array blend `Tb` of two temperature
    records by `w`, a rate `kr` of `Tb`, a state `c` reading `kr` at its
    cell and a state `s` reading it through a sum over the vertical index,
    and data-fed parameters held fixed. Its time bands read `_dt_kr`, whose
    definition reads `_dt_Tb`, whose definition reads `_dt_w`; its
    `.time.{bands,block,evaldoc,jvp.evaldoc,vjp.evaldoc,jvals}.json` goldens
    are checked byte for byte (values to 1e-10) by every binding, and each
    checks `f_t` against a central difference in `t` of the source
    right-hand side
  - `tgrad_surface.esm` — a time-dependent source that exists only at the
    surface (a `makearray` region one cell thick along `lev`) divided by an
    observed pressure thickness read at level 1: its time companion is one
    `faq` over the shape reading a `makearray` of that region, never a
    whole-shape gate. Its `.time.{bands,block,evaldoc,jvp.evaldoc,
    vjp.evaldoc,jvals}.json` goldens are checked byte for byte by every
    binding, and the Julia reference checks `f_t` against a central
    difference in `t`
  - `ref_array_param.esm` — a scalar operator definition read through its
    array parameters (spec §3.6): at sites directly, under a sum over `i` in
    its body, and through a nested definition it passes one to whole, used
    inside each row's own `faq` with bindings that read the row index, once
    with an array-expression argument. Its `.bands.json` and `.evaldoc.json`
    goldens (derived definitions `pair.d_w.s<k>@<shape>`) are checked byte
    for byte by Julia and Rust (Python expands references at load); the
    Julia reference checks points and values against the expanded system
  - `scalar_broadcast.esm` — scalar terms of whole-array right-hand sides
    (spec §3.5): a scalar parameter, state, observed and `t` alone in a sum,
    products and quotients of scalars, scalar sums over an array, scalars as the
    values of a makearray's regions, and a right-hand side with no array in it.
    Each band covers every row, and the column of a scalar variable has no
    index. Goldens on the states, `parameters` and `time` axes
  - `elementwise_operators.esm` — operators whose bodies compute one number,
    given whole arrays (esm-spec §9.6.11, spec §3.6): an application alone, in a
    sum, a product and a function, with an argument that is an expression or
    another application, in an observed declared without a shape, with an
    argument that repeats along an axis, with a body that sums over an array it
    reads whole, and with one array both read at the element and summed (a
    `cellwise` variant). Goldens on the states and `parameters` axes and the
    (states, states) and (states, parameters) pairs, byte for byte by Julia and
    Rust and by value by every binding
  - `operator_cells.esm` — the same operators where `flatten` does not lift
    them (spec §3.6): as the value of a `makearray` region (over the whole
    array, over a row, over an index set of one cell, in a branch of a
    condition, in an operator's body), as the array an `index` reads inside a
    sum, and as the argument of an operator that reads an array; some of an
    array read both at the element and whole.
    `operator_cells_written_out.esm` is the same model with each application
    written at its cell, which every evaluator reads: its central differences
    check the derivatives. Goldens as for `elementwise_operators.esm`
  - `sum_terms.esm` — sums of a weight times a part that reads a state at
    several points (spec §9.3, sum terms): with a branch inside the part, a
    range that starts at 2, a sum inside the summand, a filter on another
    index, and the forms that keep the sum as written (a filter on the
    part's index or on a state, `max`, one read, a part over every index).
    Its `.{jvp,vjp}.evaldoc.json` and `.parameters.*` goldens are checked
    byte for byte, and its values against `.jvals.json`, by every binding
  - `sum_terms_ref.esm` — the same through references: one definition for
    two readers, with one and with two field arguments, one inside another,
    and one that reads its field at an index it is given as a number. Its
    `.vjp.evaldoc.json` and `.parameters.vjp.evaldoc.json` goldens are
    checked byte for byte by Julia and Rust
  - `join_regrid.esm` — a regrid through a spatial overlap join (spec
    §3.5): six points binned into four cells, the join of the points'
    (X, Y) and the cells' envelopes the sum's only gate, reading a state
    and an array parameter. Its `.{bands,block,evaldoc,jvp.evaldoc,
    vjp.evaldoc}.json` and `.parameters.*` goldens are checked byte for byte
    by every binding; the Julia reference checks the values against central
    differences of the source and Jᵀλ against them
  - `join_two_levels.esm` — a derivative through two joined sums (spec
    §3.5): `join_regrid`'s six points binned into four cells, then the four
    cells binned into two coarse cells by a second overlap join of the cell
    centres and the coarse envelopes. Its `.bands.json` and
    `.parameters.bands.json` goldens (bands through both joins carry both
    joins' clauses) are checked byte for byte by every binding; the Julia
    reference checks the state and parameter columns against central
    differences of the source
  - `diamond_chain.esm` — named steps (spec §4.6): twelve levels of two
    observed, each reading both of the level below (2^12 paths when
    inlined). Its structure-only golden, `diamond_chain.structure.bands.json`,
    is checked byte for byte by every binding, and the Julia reference
    checks its points against the inlined right-hand side's
  - `elementwise_aligned.esm` — an elementwise observed read at a cell whose
    array operands are aligned by index-set name (esm-spec §4.3.4): `w` over
    `[x, y]` is `c·q + k + r`, with `q` over `[y]` (the second axis, so
    aligning by leading position would be wrong), `k` over `[x]` (repeated
    along `y`) and `r` over `[y, x]` (the axes in the other order); and a
    state `s` over `[x, y]` with the whole-array right-hand side
    `-(s + q + r + 0.1·exp(q))`, whose operands align with `s` the same way
    (`q` at column `[_r2]`, `r` at `[_r2, _r1]`). Its only golden,
    `elementwise_aligned.bands.json` (the state bands), is checked byte for
    byte by every binding. Each binding also checks, on variants of it, that
    what cannot be aligned is refused (an operand over an index set the
    observed, or the whole-array row, is not shaped over; an observed
    declared without a shape that mixes ranks, at its top node or below it;
    a cell read whose arity is not the observed's rank), and that a variable
    over a synthetic lift index set `_liftdim1_3` is aligned by position
- `invalid/` — documents the loader accepts but the band calculus must
  REFUSE, each with the reason its refusal names (no goldens):
  - `dead_array_binding.esm` — a whole array bound inside a faq body to a
    parameter its definition never reads (EarthSciAST's elementwise lift of
    an unread parameter): ill-formed under esm-spec §4.3.1, refused naming
    the parameter and the definition
- `goldens/` — `<fixture>.block.json`: the emitted `jacobians` block
  (template-CSE'd entries + structure + `expression_templates`, plus the
  `factorization` plan where one exists); bindings compare byte-exactly.
- `goldens/` — `<fixture>.evaldoc.json`: the derived evaluation document
  (`evaluation_document`, model `JacobianEval`) — the source's observed
  definitions that the coefficients read, every state derivative zeroed (`D(u) = 0`), the
  `hoist_observed` buffers, and one band-field state `J_k` per entry; a
  data-fed parameter keeps its `data` rules, with the `data_sources` they
  name (`forcing_bracket`, `data_fed_flat`).
  `<fixture>.evaldoc-nocse.json` is the same with `eval_cse = false`, present
  only where it differs (a fixture with something to hoist). Julia, Rust and
  Python compare byte-exactly. `coupled_chem_advection.evaldoc[-nocse].json`
  is the evaluation document of a FLATTENED system: its scoped names
  (`SimpleOzone.O3`) declared in the component tree (models `SimpleOzone`
  and `Advection`, band fields in `JacobianEval`; spec §8.1), with
  `coupled_chem_advection.jvals.json` the values its right-hand side gives,
  checked in every binding by loading and building the document with
  EarthSciAST, and the flattened system's `JvpEval` / `VjpEval` documents
  (component tree too, spec §9.1) checked against it by value. Its bands,
  `coupled_chem_advection[.parameters].bands.json`, are the flattened
  system's (`sysview(flat)`) on the states and parameters axes, compared
  byte-exactly by every binding.
- `goldens/` — `<fixture>[.<axis>].{jvp,vjp}.evaldoc.json` and
  `<fixture>.<a1>-<a2>.{hvp,hvp-sym}.evaldoc.json`: the product documents
  (spec §9), models `JvpEval`, `VjpEval`, `HvpEval` (two stages) and, on a
  `states-states` pair, `HvpEvalSymmetric`. One per axis with a `*.jvals.json`
  and per second-order pair. Julia, Rust and Python compare byte-exactly, and
  each binding checks them by value by evaluating each with its EarthSciAST
  against the product formed from the `*.jvals.json` / `*.hvals.json` golden.
- `goldens/` — `<fixture>.<layout>.plan.json`: scatter plans (spec §8) —
  band field → storage position for `lane_blocks`, `lane_sparse_blocks`,
  `column_banded` and `csr`, one per layout the fixture's structure admits
  (the list lives in `scripts/regenerate-goldens.jl`). Julia, Rust and
  Python compare byte-exactly.
- `goldens/` — `<fixture>.jvals.json`: assembled Jacobian VALUES at a pinned
  state (Julia-produced via `scripts/regenerate-value-goldens.jl`); bindings'
  value tests must reproduce the exact (row, col) key set and every
  value to 1e-10 relative — bit-equality across runtimes is not required.
  - `guarded_quotient.esm` — a guarded quotient, as MOSAIC's MTEM
    sulfate-poor log gamma is (spec §3.6): `lg = x[1]/s` with `s = 0`, read
    only through `g = ifelse(s > 0, 10^lg, 1)`. The composed derivative of
    `g` through `lg` must keep the guard outside the product with `_du_lg`,
    which is NaN there. Its golden, `guarded_quotient.points.json`, holds
    the exact derivatives with the guard holding (`c = 0`) and open
    (`c = 1`, matching central differences); every binding checks them
  - `zero_power_product.esm` — a product over ions of `m^stoich` with a
    parameter exponent (spec §3, `^`) at a state where one ion is absent
    (`m[1] = 0`) and some exponents are 0, where `x·b^(x−1)` would be
    `0·0^(−1)`, and an ion raised to a state exponent (`c' = m[1]^q`), where
    `b^x·log(b)` would be `0·(−Inf)`. Its golden,
    `zero_power_product.points.json` (written by
    `scripts/regenerate-value-goldens.jl`), holds the exact derivatives at
    that point and at one away from it (both checked against central
    differences when written); every binding checks them, and that every
    entry is finite
  - `singleton_output_idx.esm` — a `faq` whose `output_idx` holds the
    singleton literal `1` (esm-spec §4.3.1) as a makearray region value, as
    EarthSciDiscretizations' tracer flux-boundary rule writes the two
    boundary layers of vertical mixing over `[lev, tracer]`: an operator
    definition `frame` applied to a `[lev, spc]` observed packed from two
    `[lev]` states, its lower boundary flux reading the state, each state's
    tendency reading its own column. Bands and structure-only goldens; every
    binding checks values against central differences of EarthSciAST's own
    right-hand side
  - `gated_column.esm` — a column tendency gated on the ice thickness, as
    CISM's ice-temperature column is (EarthSciASTDiff#90): observed layer
    thicknesses `dz = thck (1 + thck) dsig` (CISM's `thck·dsig`, made
    nonlinear in `thck` so that `∂dz/∂thck` reads a state: EarthSciAST 0.15
    cannot build a derived document whose whole-array intermediate reads
    only parameters), face fluxes `kappa (T[f+1] − T[f])/dz[f]`
    and their divergence `div`, read only through two gated terms,
    `ifelse(thck > thklim, div, 0)/rhoc − ifelse(thck > thklim, q·div, 0)`.
    At `thck = 0` the gate is closed while `div` and its composed derivative
    are not finite: the derivative through `div` is a difference of
    quotient and plain guards, each of which must stay outside its product
    with `_du_div` (spec §4.5, the composition, step 3). Its golden,
    `gated_column.points.json` (written by
    `scripts/regenerate-value-goldens.jl`), holds `J` and `Jᵀλ` with the
    gate closed (`thck = 0`) and open (`thck = 3`, matching central
    differences); every binding checks them, and that every value is finite.
  - `special_functions.esm` and `gamma_ops.esm` (esm 2.6.0) — the special functions
    of spec §3.1. `special_functions` differentiates `erf` and `erfc` of
    states in an array equation, a coupled scalar one and a cell read, with
    `gamma` and `loggamma` of a parameter only (no site under them, so their
    derivative is never taken and the coefficients carry them). It carries
    `.bands.json`, `.block.json`, `.evaldoc.json`, `.jvp.evaldoc.json`,
    `.vjp.evaldoc.json` (every derived document declaring esm 2.6.0) and
    `.structure.bands.json`, and `special_functions.points.json` (written by
    `scripts/regenerate-value-goldens.jl`): `J` and `Jᵀλ` at the defaults
    and at a second point, matching central differences. `gamma_ops` takes
    `gamma` and `loggamma` of states: the full mode refuses it, naming the
    digamma function, and its only golden is `.structure.bands.json`, the
    pattern the structure-only mode reports (the Julia reference checks it
    against ForwardDiff's).
  - `makearray_of_reads.esm` — an observed `m[k, i]` read from a
    `makearray` at `i` whose region values are cell reads of states (`u[k]`
    on region 1, `v[k]` broadcast over regions 2–3). Each value is a scalar
    and is read as itself, never wrapped in an `index` with no subscripts.
    Its only golden, `makearray_of_reads.bands.json` (the state bands), is
    checked byte for byte by every binding. The Julia reference checks the
    values against ForwardDiff, and Rust and Python check their own JvpEval
    documents against the Jacobian by hand. Each binding also checks a value
    whose base is an observed declared without a shape (ranked, a scalar),
    and refuses one with more subscripts than its base has dimensions and a
    partial read of an array whose ranges do not all start at 1
  - `array_ifelse.esm` — an array-level `ifelse` with a scalar condition
    around discretized operators (spec §3.5, issue #89): a column diffusion
    gated on a mask parameter (`ifelse(ice_mask == 1, <makearray>, 0)`) and
    a negated upwind transport whose gate reads a state (`temp[1] > thr`)
    with an array-level else-branch (`k·s`). Each branch bands as itself,
    its coefficients gated by the condition; the condition's read is in the
    structure-only entries only. Goldens: bands, block, evaluation, product
    and structure documents and `.jvals.json`; every binding also checks
    the values with each condition true and false (Julia against
    ForwardDiff, Python against central differences, Rust by hand) and that
    an array-valued condition over a `makearray` branch is refused
  - `array_ifelse_cells.esm` — where an `ifelse` at array level is read
    per cell, broadcast or branch by branch (spec §3.5): scalar-valued
    `ifelse`s in an array equation broadcast (`c`, one reading the scalar
    state `x`, whose band reads `x` and not an identity column); an
    array-valued one whose branches take a pushed index is read per cell
    (`u`: `ifelse(m == 1, u·w, 0)`); one with a `makearray` branch bands
    branch by branch, with an elementwise branch the array-level calculus
    refuses read per cell (`w`: `u / w`), a scalar read of a state read as
    written under it (`s`: `temp[1]·s`, the condition `temp[1] > thr`
    structural) and a scalar branch broadcast (`temp`: `k·x`). Goldens as
    for `array_ifelse`; every binding checks the values with each condition
    true and false against central differences of the source (Julia
    against ForwardDiff)
  - `faq_elementwise.esm` — a `faq` operand of an elementwise op over two
    array-valued operands, read at the cell by substituting it into the
    `faq`'s output indices (spec §3.5, EarthSciASTDiff#114): a product
    (`Q`: `faq[i,k](m[i]·a[i,k]) · Q`, the EqWeFiC coupling
    `(c1h·mut + c2h) · dqv_dt`), a quotient whose `faq` divisor reads the
    state (`P`), a contracting `faq` whose reduced index stays bound (`S`:
    a scalar `faq` per cell, the column-reading site a contracted
    dimension) and a `faq` under `exp` (`E`). Goldens as for
    `elementwise_quotient`; Julia checks the values against ForwardDiff
  - `guarded_partials.esm` — named direct partials and conditions (spec
    §4.6): an observed `o` whose sum multiplies a guard by a weight and adds
    a second term under the same condition, and an observed `p` that selects
    rows by name (`a == 1`) and values by a second condition. Pins the
    partials named with their conditions, the row condition left out of a
    partial that does not read `a`, and the merged terms of one sum. An
    observed `q` nests conditions on `a`: a chain of them is left out, and
    one below a condition on `w[a,1]`, which reads `a`, stays. Goldens
    as for `elementwise_quotient`; Julia checks the values against
    ForwardDiff with each condition true and false
  - `narrow_step.esm`, `narrow_step_bypassed.esm`,
    `narrow_step_shared.esm` — a narrow step (spec
    §4.6): five salts reach the activities `act` only through two ion
    amounts `ion`, beside a term `pull` that reads one salt per row, so the
    bands of `act` and `rate` end on `ion` and the row passes through it. The
    second adds a sum over every salt, `mass`, that does not pass through
    `ion`: nothing is cut. In `narrow_step_shared.esm` a second unknown
    `free` adds to `ion` one value per row: its bands pass through `ion` as
    without the rule. Goldens as for `guarded_partials`, and the pair
    (states, states) of the first and the third; the values are checked against a Jacobian
    written by hand (Rust) and ForwardDiff (Julia)
  - `index_named_as_name.esm`, `index_over_equation.esm` — loop symbols
    spelled like another name (spec §3.6 "Names of indices"). In the first,
    three definitions bind an index named like one of their parameters, where
    the parameter wins (esm-spec §9.6.3 constraint 5): the body of `twice` is
    `2·v·y`, not a sum over `v`; and an equation of the model sums over an
    index named like its parameter `v`, where the index wins (esm-spec §4.3).
    In the second, a left-hand `faq` binds `i` over its whole equation, in a
    model with a parameter `i`. In `argument_names_index.esm` the arguments of
    references name indices of the definition (spec §3.6): the loop index of
    an enclosing sum that the body binds again, the two indices of a nested
    definition, plain and under an overlap join (the form of EarthSciAST's
    overlap library), two calls of one definition in a `makearray` with
    different arguments (the form of a halo operator), and a parameter that
    fills an `output_idx`. In `index_named_as_generated.esm` a definition
    sums over an index `_i1`, the name the reverse sweep gives an index of its
    own. Goldens: bands, structure-only bands, the `Jv`
    and the `Jᵀλ` document. Every binding checks the values against the closed
    form
  - `whole_array_read.esm`, `whole_array_read_refs.esm` — a whole-array
    expression read at a cell, `index(A, i…)` with the site in `A` (spec
    §3.2, EarthSciASTDiff#141): an observed defined by a reference to a
    scalar definition of a scalar state (`q = double(x = h)`, `D(x) = q[i]`,
    coefficient `2`), and elementwise expressions written in place whose
    operands are scalars and arrays of different ranks and axis orders; and
    references that read an array argument whole, or an array argument by
    value, whose coefficients are named intermediates. Goldens: bands and
    structure-only bands. Python and Rust check the values against the closed
    form, Julia against ForwardDiff
  - `makearray_read_in_definition.esm` — scalar definitions whose body reads
    a `makearray` written in place at a cell (spec §3.6): a diffusion stencil
    whose interior region is a reference to an array definition and whose
    first region reads a boundary flux by value, reached through a second
    definition; and a region that covers part of an earlier one. Goldens:
    bands, structure-only bands, the `Jv`, the `Jᵀλ` and the second-order
    document. Python and Rust check the values against the closed form, Julia
    against ForwardDiff on the same system with its definitions written out
  - `makearray_read_by_position.esm` — references to an array definition whose
    range starts at 2 (spec §3.6): a region value of a `makearray` that a
    squared flux reads at a cell, bound to an argument named like the
    definition's own index, and a read of the reference itself through
    `index`; and a `makearray` read at a cell under a scalar multiplier.
    Goldens and checks of the values as for `makearray_read_in_definition.esm`;
    Python, whose loader writes references out, checks the last form only
  - `recurrence_sweep.esm` — causal recurrences (spec §4.5, §9.7): a Thomas
    solve per column (forward elimination, forward substitution, back
    substitution on the REVERSED axis: dense lines), a lag-2 recurrence with
    a base guard, a non-uniform implicit-trapezoid sweep with a parameter, a
    Newton iteration on a non-state axis (pointwise), and a window filtered
    by a `const` mask (a `where` gather)
  - `pbl_rank1.esm` — mixing toward a column mean plus per-cell titration:
    the `column_block` plan's `diag_plus_rank1` pattern (spec §6)
- `valid/cell_block_mixed_rank.esm` — per-cell blocks over caller-named cell
  axes (spec §4, §6): `w` over `[bin, lev]` reads every salt of its own cell
  of `s` over `[lev, bin, salt]` through a sum, and `s` reads `w` of its own
  cell. Without cell axes the state Jacobian is `general` (a column of
  another rank than its row is never diagonal; the old classification called
  it `block_diagonal`).
- `valid/named_dims.esm` — the positional structure classes (spec §4):
  `block_diagonal` and `banded` read a band only when its column variable
  lies over its row's index sets in the same order. Model `Mismatch` (a
  variable over `[cell, salt]` reading itself and one over `[cell, el]` at
  the same indices: `general`; its second-order block has a second column
  on the `[cell, el]` variable) and model `Transposed` (a variable over
  `[x, y]` reading one over `[y, x]` at `[j, i]`, `x` and `y` of one size:
  `general`, and `cell_block` over the cell axes `[x, y]`). Golden
  `goldens/named_dims.structure.json` (each model's class and plan).
- `goldens/cell_block_mixed_rank.cell-lev-bin.block.json` — the state block
  emitted with cell axes `[lev, bin]` (`cell_block` and its plan).
- `goldens/` — `<fixture>.cell_blocks.json`: the structure class and plan of
  the state Jacobian with no cell axes and with each listed choice of cell
  axes (`[lev, bin]`, `[lev]`, `[salt]`), for `cell_block_mixed_rank`;
  byte-compared by `test/cell_block_test.jl`, `tests/cell_blocks.rs` and
  `tests/test_cell_blocks.py`.
- `goldens/` — `<fixture>.column-<axis>.block.json`: the state block emitted
  with a column axis (`column_block` and its plan), for `recurrence_sweep`
  and `pbl_rank1`.
- `goldens/` — **who writes them.** Every golden is written by the Julia
  reference (`scripts/regenerate-goldens.jl`,
  `scripts/regenerate-value-goldens.jl`). Every binding checks the values
  of `recurrence_sweep` and `pbl_rank1` against central differences of the
  source right-hand side.
- `goldens/` — `<fixture>.bands.json` (every fixture): the `entries` list of the `"jacobians"`
  block in deterministic JSON (sorted object keys; entries in equation order,
  then sorted target variable, then sorted canonical site key). Regenerate
  with `scripts/regenerate-goldens.jl` after an INTENDED rule or format
  change; the diff is the review surface.
- `goldens/` — `<fixture>.time.{bands,block,evaldoc,evaldoc-nocse,jvals}.json`:
  the same goldens for `wrt: "time"` (spec §4.2), present only for a fixture
  whose right-hand side reads `t` (`tgrad_photolysis`, `tgrad_named_steps`). A fixture
  without them is autonomous: its time band list MUST be empty.
- `goldens/canonical_floats.json`: `[bits, text]` pairs — a double's IEEE
  bit pattern in hex and the text every binding's `stable_json` writes for it,
  from the Julia reference's writer (`scripts/regenerate-goldens.jl` rewrites
  the texts from the bits; add a case by adding its bits). They pin the digits as well as the
  layout: decimal ties (an exact value halfway between two shortest
  candidates, e.g. `705129328097.90625`), written with the even last digit;
  one tie per decimal exponent and sign from `1e-8` to `1e15`; powers of two
  where the even (or nearest) candidate does not read back, so the other one
  is written (`2^-24` → `5.960464477539063e-8`); the RFC 8785
  Appendix B vectors; subnormals; powers of ten and their neighbours at the
  layout switches. Every binding's test suite checks each pair.
- Floats in every golden use the reference layout of spec §5 item 2 (an
  integral float keeps its `.0`, except inside a `const` node's `value`, where
  it is written as an integer; scientific notation for magnitudes outside
  `[1e-4, 1e6)`).

Value-level conformance (Jacobian entries at sample points) is asserted in
each binding's own test suite, every value obtained by running the emitted
documents through that binding's EarthSciAST — never by evaluating band
coefficients in the test itself.

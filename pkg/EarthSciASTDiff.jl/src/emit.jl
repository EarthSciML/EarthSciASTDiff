# Serialization: the draft `"jacobians"` document block (esm-jacobian-spec.md
# §4), a deterministic JSON writer for goldens/conformance, and the internal
# derived model that lets the ordinary tree-walk evaluate band fields.

"""
    stable_json(x) -> String

Deterministic JSON: object keys emitted in sorted order at every level,
scalars formatted by JSON3. Used for conformance goldens and for structural
expression keys ([`skey`](@ref)) — equal trees always produce equal text.

A `const` node's `value` is written in canonical-number form (EarthSciAST
CONFORMANCE_SPEC §5.5.3.1 rule 1: an integral, `Int64`-representable number
as an integer literal, at any depth), as EarthSciAST ≥ 0.10 serializes it, so
the text does not depend on the EarthSciAST release or on whether a table was
authored `[1.0, 2.0]` or built in code.
"""
function stable_json(x)::String
    io = IOBuffer()
    _sj(io, x)
    return String(take!(io))
end

function _sj(io::IO, x::AbstractDict)
    isconst = get(x, "op", nothing) == "const"
    print(io, '{')
    for (i, k) in enumerate(sort!(collect(String.(keys(x)))))
        i > 1 && print(io, ',')
        _sj(io, k); print(io, ':')
        v = x[k]
        _sj(io, isconst && k == "value" ? _canon_numbers(v) : v)
    end
    return print(io, '}')
end

# §5.5.3.1 rule 1 over a `const` value: nested arrays and objects walked
_canon_numbers(x::AbstractFloat) =
    isfinite(x) && isinteger(x) && -2.0^63 <= x < 2.0^63 ? Int64(x) : x
_canon_numbers(x::Union{AbstractVector, Tuple}) = Any[_canon_numbers(v) for v in x]
_canon_numbers(x::AbstractDict) =
    OrderedDict{String, Any}(String(k) => _canon_numbers(v) for (k, v) in x)
_canon_numbers(x) = x
function _sj(io::IO, x::Union{AbstractVector, Tuple})
    print(io, '[')
    for (i, v) in enumerate(x)
        i > 1 && print(io, ',')
        _sj(io, v)
    end
    return print(io, ']')
end
_sj(io::IO, x) = print(io, JSON3.write(x))

# ── the "jacobians" block ────────────────────────────────────────────────────

_ser_expr(e::ASTExpr) = EarthSciAST.serialize_expression(e)

function serialize_band(en::JacEntry)
    b = en.band
    d = OrderedDict{String, Any}(
        "row" => en.u,
        "col" => en.v,
        "rows" => Any[Any[lo, hi] for (lo, hi) in b.rows],
        "row_idx" => Any[b.ridx...],
        "col_idx" => Any[_ser_expr(c) for c in b.cidx],
    )
    # a structure-only band (esm-jacobian-spec.md §2.1) carries no `coef`
    b.coef === nothing || (d["coef"] = _ser_expr(b.coef))
    isempty(b.contracted) ||
        (d["contracted"] = Any[Any[n, lo, hi] for (n, lo, hi) in b.contracted])
    b.guard === nothing || (d["where"] = _ser_expr(b.guard))
    if b.join !== nothing
        d["join"] = b.join[1]
        d["join_ranges"] = OrderedDict{String, Any}(b.join[2]...)
    end
    return d
end

function parse_band(d::AbstractDict)::JacEntry
    band = Band(
        Tuple{Int, Int}[(Int(r[1]), Int(r[2])) for r in d["rows"]],
        Union{String, Int}[
            x isa AbstractString ? String(x) : Int(x)
                for x in d["row_idx"]
        ],
        ASTExpr[expression_from_json(c) for c in d["col_idx"]],
        # absent on a structure-only entry (esm-jacobian-spec.md §2.1)
        haskey(d, "coef") ? expression_from_json(d["coef"]) : nothing,
        haskey(d, "contracted") ?
            Tuple{String, Int, Int}[
                (String(c[1]), Int(c[2]), Int(c[3]))
                for c in d["contracted"]
            ] :
            Tuple{String, Int, Int}[],
        haskey(d, "where") ? expression_from_json(d["where"]) : nothing,
        haskey(d, "join") ? (
                Any[_plain(c) for c in d["join"]],
                Pair{String, Any}[String(k) => _plain(v) for (k, v) in sort!(collect(pairs(d["join_ranges"])); by = x -> String(first(x)))],
            ) : nothing,
    )
    return JacEntry(String(d["row"]), String(d["col"]), band)
end

"""
    jacobian_document(file::EsmFile, model_name; wrt = :states, forcing = nothing,
                      cse = false, cse_min_nodes = 12, column_axis = nothing,
                      cell_axes = nothing) -> Dict
    jacobian_document(flat::FlattenedSystem; wrt = :states, forcing = nothing,
                      name = "Flattened", cse = false, cse_min_nodes = 12,
                      column_axis = nothing, cell_axes = nothing,
                      data_sources = nothing) -> Dict

The serialized input document plus the draft `"jacobians"` top-level block
(esm-jacobian-spec.md §4): per model, the differentiation axis, the band
entries, and — on the state and time axes — the detected structure class and,
when a factorization plan exists for that structure, the serialized plan. A
`:parameters` or `:forcing` block carries its column space instead
(`columns`, [`jacobian_columns`](@ref)).

`wrt` may also be a vector of distinct axes (`[:states, :forcing]`): the
model's entry is then an ARRAY of blocks, one per axis in the given order
(esm-jacobian-spec.md §4); a single `wrt` keeps the single-object form. A
`Pair` `a1 => a2` is an axis PAIR, a block of second-order entries
([`jacobian_bands2`](@ref), §4.4), alone or in such a list, where a Tuple
`(a1, a2)` (or a two-name vector) is a pair too
(`[:states, (:states, :states)]`). A bare Tuple `wrt` is refused: it would
read either as a pair or as a list of axes, so neither is assumed.

The coefficients are written as the band calculus produced them, with
operator references where the source has them (esm-jacobian-spec.md §3.6);
no repeated subtree is extracted after the fact. `cse` and `cse_min_nodes`
are accepted for compatibility and have no effect (a deprecation warning
when `cse = true`). [`parse_jacobian_block`](@ref) still expands the
block-local `expression_templates` of a block an earlier version wrote.

`column_axis` (an index-set name) lets the state block report the
`"column_block"` structure class with its line-by-line factorization plan
when every coupling stays within one line along that axis
([`detect_structure`](@ref), [`column_lines`](@ref)). `cell_axes` (index-set
names) lets it report the `"cell_block"` class with its per-cell block plan
when every coupling stays inside one cell of those axes ([`cell_blocks`](@ref)),
the class and plan [`detect_structure`](@ref) and
[`plan_factorization`](@ref) give with the same `cell_axes`.

The flattened form lays out scoped variables and their equations in the
source's component tree (esm-jacobian-spec.md §8.1). The aggregate Jacobian
is under `name`, which must differ from the source's top-level component
names. The document keeps each data-fed parameter's `data` rules and declares
the `data_sources` entries they name. Pass the source document's `data_sources`
when its parameters read data. A missing named source raises a `BandError`.
"""
function jacobian_document(
        file::EarthSciAST.EsmFile, model_name; wrt = :states, forcing = nothing,
        cse::Bool = false, cse_min_nodes::Int = 12, column_axis = nothing, cell_axes = nothing,
        parameters = nothing
    )
    sv = _with_parameters(sysview(file, model_name), parameters)
    doc = EarthSciAST.serialize_esm_file(file)
    _attach_jacobians!(
        doc, sv, String(model_name); wrt = wrt, forcing = forcing,
        cse = cse, cse_min_nodes = cse_min_nodes, column_axis = column_axis, cell_axes = cell_axes
    )
    return doc
end

function jacobian_document(
        flat::EarthSciAST.FlattenedSystem;
        wrt = :states, forcing = nothing, name::AbstractString = "Flattened",
        cse::Bool = false, cse_min_nodes::Int = 12, column_axis = nothing, cell_axes = nothing,
        data_sources = nothing, parameters = nothing
    )
    sv = _with_parameters(sysview(flat; data_sources = data_sources), parameters)
    doc = _base_document(sv, String(name))
    _component_tree!(doc, sv, String(name))
    _attach_jacobians!(
        doc, sv, String(name); wrt = wrt, forcing = forcing,
        cse = cse, cse_min_nodes = cse_min_nodes, column_axis = column_axis, cell_axes = cell_axes
    )
    # `_base_document` keeps the data-fed parameters' rules, so the document
    # declares the sources they name (a `FlattenedSystem` carries none: pass
    # the flattened document's `data_sources`)
    _data_sources!(doc, sv)
    # built from scratch, so the version is the content's, not the 1.1.0
    # floor `_attach_jacobians!` raises a source's to
    return _derived_version!(doc)
end

function _attach_jacobians!(
        doc, sv::SysView, model_name::String; wrt, forcing = nothing,
        cse::Bool = false, cse_min_nodes::Int = 12, column_axis = nothing, cell_axes = nothing
    )
    # One axis may be spelled as a Symbol or a String; iterating a String
    # would split it into one-character "axes". A Pair is one axis PAIR
    # (second order, §4.4); inside a list, a Tuple or a two-name vector is
    # one too. A bare Tuple is both a pair and a list of axes, so it is
    # refused rather than silently read as either.
    wrt isa Tuple && throw(
        ArgumentError(
            "a Tuple wrt $wrt is ambiguous: write a list of axes as a vector " *
                "([:states, :forcing]) and one second-order pair as a Pair " *
                "(:states => :forcing)"
        )
    )
    single = wrt isa Union{Symbol, AbstractString, Pair}
    axes = single ? Any[_axis_key(wrt)] : Any[_axis_key(w) for w in wrt]
    (isempty(axes) || !allunique(axes)) &&
        throw(ArgumentError("wrt must name one or more distinct axes, got $wrt"))
    memo = _FirstOrder()
    blocks = Any[
        _jacobian_block(
            sv, w, memo; forcing = forcing, cse = cse, cse_min_nodes = cse_min_nodes,
            column_axis = column_axis, cell_axes = cell_axes
        )
            for w in axes
    ]
    jb = get!(doc, "jacobians", OrderedDict{String, Any}())
    jb[model_name] = single ? only(blocks) : blocks
    _raise_faq_floor!(doc)
    return doc
end

_axis_key(w::Union{Symbol, AbstractString}) = Symbol(w)
_axis_key(w::Union{Tuple, AbstractVector, Pair}) = _axis_pair(w)

# One `"jacobians"` block (esm-jacobian-spec.md §4) for one axis. `memo`
# shares the first-order pass with the pairs of the same emission.
function _jacobian_block(
        sv::SysView, wrt::Symbol, memo::_FirstOrder = _FirstOrder(); forcing = nothing,
        cse::Bool = false, cse_min_nodes::Int = 12, column_axis = nothing, cell_axes = nothing
    )
    _check_axis(wrt)
    entries = _first_order!(memo, sv, wrt, nothing, forcing)
    # A parameter or forcing block describes a rectangular matrix, which the
    # structure classes and the factorization plan do not: it carries its
    # column space instead, so a consumer can size and order the columns
    # without the source document.
    rect = wrt in (:parameters, :forcing)
    structure = rect ? nothing : _structure!(memo, entries, sv)
    # Line-by-line structure is a property of the square state matrix.
    # The one point walk both the class and its plan read.
    # So is per-cell structure, tried before it (as `detect_structure` does).
    cells = wrt == :states ? _cell_axes_list(cell_axes) : nothing
    cb = cells === nothing || structure in (:empty, :block_diagonal) ? nothing :
        cell_blocks(entries, sv, cells)
    cb === nothing || (structure = :cell_block)
    cax = wrt == :states ? column_axis : nothing
    cl = cb !== nothing || cax === nothing || structure in (:empty, :block_diagonal) ? nothing :
        column_lines(entries, sv, String(cax))
    cl === nothing || (structure = :column_block)
    block = _block(
        String(wrt), entries, rect ? _columns_field(sv, wrt, forcing) : nothing,
        structure, cse, cse_min_nodes
    )
    info = _rec_info!(memo, sv)
    aux = _auxiliary(info, entries)
    isempty(aux) || (block["auxiliary"] = _auxiliary_field(aux))
    comps = _intermediates(sv, entries; forcing = forcing, info = info)
    isempty(comps) || (block["intermediates"] = _companions_field(comps))
    if !rect
        plan = cb !== nothing ? _cell_block_plan(cb) :
            cl === nothing ? plan_factorization(entries, sv; structure = structure) :
            _column_block_plan(cl)
        plan === nothing || (block["factorization"] = serialize_plan(plan))
    end
    return block
end

# The fields every block shares, in their emitted order: `wrt`, the entries,
# the `columns` of a parameter or forcing axis and the `structure` class
# (each when given). The coefficients are written as the band calculus
# produced them, with operator references where the source has them:
# nothing is extracted after the fact (`cse` has no effect).
function _block(wrt, entries, columns, structure, cse::Bool, cse_min_nodes::Int)
    cse && Base.depwarn(
        "`cse = true` is deprecated and has no effect: a jacobians block is no longer deduplicated " *
            "after the fact (coefficients keep their operator references instead)",
        :jacobian_document
    )
    block = OrderedDict{String, Any}(
        "wrt" => wrt,
        "entries" => Any[serialize_band(en) for en in entries],
    )
    columns === nothing || (block["columns"] = columns)
    structure === nothing || (block["structure"] = String(structure))
    return block
end

_columns_field(sv::SysView, wrt::Symbol, forcing) = Any[
    OrderedDict{String, Any}("name" => n, "shape" => Any[shape...])
        for (n, shape) in jacobian_columns(sv; wrt = wrt, forcing = forcing)
]

"""
    _raise_faq_floor!(doc) -> doc

Raise a document's declared `esm` version to the 1.1.0 floor when it is older.
The band coefficients emitted above may contain `faq` nodes, which arrive at
esm 1.1.0; a source model that legally declared 1.0.0 would otherwise end up
spelling a 1.1.0 construct under a version that forbids it, and the loader
would reject the result. This is EarthSciAST's own emit-side rule
(`docs/content/rfcs/faq-node-rename.md` §5.5).
"""
function _raise_faq_floor!(doc)
    v = get(doc, "esm", nothing)
    v isa AbstractString || return doc
    parts = split(v, '.')
    length(parts) >= 2 || return doc
    maj = tryparse(Int, parts[1]); min = tryparse(Int, parts[2])
    (maj === nothing || min === nothing) && return doc
    (maj, min) < (1, 1) && (doc["esm"] = "1.1.0")
    return doc
end

"""
    parse_jacobian_block(block) -> (wrt::Symbol, entries::Vector{JacEntry})
    parse_jacobian_block(block) -> (wrt::Tuple{Symbol,Symbol}, entries::Vector{JacEntry2})

Inverse of the block emission (round-trip surface for conformance tests).
A block whose `wrt` is a pair holds second-order entries (§4.4).
When the block carries `expression_templates` (CSE'd emission), every
`apply_expression_template` reference in the parsed coefficients is expanded
back to its body, so the returned entries are always closed expressions.
"""
function parse_jacobian_block(block::AbstractDict)
    pair = block["wrt"] isa AbstractVector
    wrt = pair ? _axis_pair(block["wrt"]) : Symbol(block["wrt"])
    entries = pair ? JacEntry2[parse_band2(d) for d in block["entries"]] :
        JacEntry[parse_band(d) for d in block["entries"]]
    if haskey(block, "expression_templates")
        reg = Dict{String, ASTExpr}(
            String(name) => expression_from_json(t["body"])
                for (name, t) in block["expression_templates"]
        )
        entries = map(en -> _with_band(en, _expand_band(en.band, reg)), entries)
    end
    return wrt, entries
end

_expand_band(b::Band, reg) = _rebuild(
    b; cidx = ASTExpr[expand_templates(c, reg) for c in b.cidx],
    coef = expand_templates(b.coef, reg)
)
_with_band(en::JacEntry, b::Band) = JacEntry(en.u, en.v, b)

"""
    parse_jacobian_blocks(x) -> Vector{Any}

[`parse_jacobian_block`](@ref) over a model's `"jacobians"` entry, which is
either one block or an array of blocks with distinct `wrt`
(esm-jacobian-spec.md §4); returns one `(wrt, entries)` per block, in order:
`(wrt::Symbol, Vector{JacEntry})` for a first-order block and
`(wrt::Tuple{Symbol,Symbol}, Vector{JacEntry2})` for a second-order pair, so
the element type is `Any` once a model mixes the two. Dispatch on `wrt`
(or on the entry type) rather than assuming the first form.
"""
function parse_jacobian_blocks(x)
    blocks = x isa AbstractDict ? [x] : collect(x)
    out = Any[parse_jacobian_block(b) for b in blocks]
    allunique(first.(out)) || throw(ArgumentError("a model's jacobian blocks must have distinct `wrt`"))
    return out
end

# ── the evaluation model ─────────────────────────────────────────────────────
#
# Evaluation is EarthSciAST's: emit a derived single-model document in which
# each band's coefficient field is a STATE `J_k` whose RHS is the band field —
#
#   D(J_k) = makearray( zero default, band region ← faq(coef) )
#
# so one RHS call of an unmodified EarthSciAST evaluator leaves every band
# value in `du`. The product documents (products.jl) share its base.

function _base_document(sv::SysView, name::String)
    m = OrderedDict{String, Any}(
        "variables" => OrderedDict{String, Any}(),
        "equations" => Any[]
    )
    for n in sort!(collect(keys(sv.variables)))
        var = sv.variables[n]
        # esm 1.0.0 has TWO declared types. `state` / `observed` are gone, and
        # the distinction they carried is now made by the equations: see
        # `view_states` / `_observed_defs` (system.jl). Nothing is lost here
        # because an observed's definition is ALREADY an equation of `sv` and the
        # loop below copies every equation verbatim -- in 0.x it lived in the
        # variable and had to be serialized twice.
        d = OrderedDict{String, Any}(
            "type" =>
                var.type == EarthSciAST.ParameterVariable ? "parameter" : "unknown"
        )
        var.shape === nothing || isempty(var.shape) || (d["shape"] = var.shape)
        var.default === nothing || (d["default"] = _inline_value(var.default))
        rules = _data_rules(var)
        isempty(rules) || (d["update"] = _ser_rules(rules))
        m["variables"][n] = d
    end
    for eq in sv.equations
        push!(
            m["equations"], OrderedDict{String, Any}(
                "lhs" => _ser_expr(eq.lhs), "rhs" => _ser_expr(eq.rhs)
            )
        )
    end
    isets = OrderedDict{String, Any}(
        String(n) => OrderedDict{String, Any}("kind" => "interval", "size" => s.size)
            for (n, s) in sv.index_sets if s.size !== nothing
    )
    return OrderedDict{String, Any}(
        # Provisional: `_derived_version!` settles it once the document is
        # complete.
        "esm" => "1.1.0",
        "metadata" => OrderedDict{String, Any}("name" => name),
        "index_sets" => isets,
        "models" => OrderedDict{String, Any}(name => m)
    )
end

# ── data-fed parameters (esm-jacobian-spec.md §8.1) ─────────────────────────
#
# A parameter whose `update` has a `data` rule is an input a provider fills:
# EarthSciAST makes it a forcing slot of `rhs_program`, not a constant of the
# build. So the derived documents keep those rules, as EarthSciAST serializes
# them, and the `data_sources` entries they name. The other kinds are left
# out: they fire between right-hand-side calls, never within one, and their
# expressions may read observed the derived model drops.

# One rule is the object form, two or more the array form (esm-spec §5.4).
_ser_rules(rules) = length(rules) == 1 ?
    EarthSciAST.serialize_parameter_update(rules[1]) :
    Any[EarthSciAST.serialize_parameter_update(r) for r in rules]

# The `data_sources` entries the data-fed parameters of `sv` name, as
# EarthSciAST serializes them, keys sorted; absent when none is named. A named
# source the view does not hold is refused: a `FlattenedSystem` carries no
# `data_sources`, so its caller passes the flattened document's.
function _data_sources!(doc, sv::SysView)
    named = OrderedDict{String, String}()     # source → first parameter naming it
    for n in sort!(collect(keys(sv.variables))), r in _data_rules(sv.variables[n])
        haskey(named, r.source) || (named[r.source] = n)
    end
    isempty(named) && return doc
    out = OrderedDict{String, Any}()
    for k in sort!(collect(keys(named)))
        src = sv.data_sources === nothing ? nothing : get(sv.data_sources, k, nothing)
        src === nothing && throw(
            BandError(
                "parameter `$(named[k])` reads data source `$k`, which the source " *
                    "does not declare (a flattened system carries no `data_sources`: " *
                    "pass the flattened document's)"
            )
        )
        out[k] = EarthSciAST.serialize_data_source(src)
    end
    doc["data_sources"] = out
    return doc
end

# The `esm` version a finished derived document declares: the lowest that
# admits what it holds. 1.1.0, not 1.0.0, because its coefficients may carry
# `faq` nodes (`[E_FAQ_VERSION_TOO_OLD]` otherwise); 1.2.0 when any expression
# node carries `units` (a unit-bearing `const` copied from a 1.2.0 source,
# `const_units_version_too_old` otherwise). Read off the content rather than
# the source's declared version, which a `FlattenedSystem` does not carry.
# The `jacobians` blocks count: their coefficients copy the source's nodes too.
# 2.6.0 when any node anywhere in the document (a coefficient, a copied
# right-hand side, an `operators` definition) is a `gamma`, `loggamma`, `erf`
# or `erfc` (`special_function_version_too_old` otherwise): the derivative of
# `erf` is written with `exp`, but a coefficient keeps the source's `erf` of
# whatever it differentiates through, and a `gamma` of a parameter.
function _derived_version!(doc)
    held = (doc["models"], get(doc, "jacobians", nothing))
    doc["esm"] = _has_special_fn(doc) ? "2.6.0" : any(_has_units, held) ? "1.2.0" : "1.1.0"
    return doc
end
const _SPECIAL_FN_OPS = ("gamma", "loggamma", "erf", "erfc")
_has_special_fn(x::AbstractDict) =
    get(x, "op", nothing) in _SPECIAL_FN_OPS || any(_has_special_fn, values(x))
_has_special_fn(x::Union{AbstractVector, Tuple}) = any(_has_special_fn, x)
_has_special_fn(x) = false
_has_units(x::AbstractDict) = haskey(x, "units") && haskey(x, "op") || any(_has_units, values(x))
_has_units(x::Union{AbstractVector, Tuple}) = any(_has_units, x)
_has_units(x) = false

# A variable's value in the document's inline form: an array value is
# row-major nested JSON (esm-spec §6.3), outermost list over the FIRST
# dimension. The loader hands an inline default back as a column-major Julia
# `Array`, which JSON3 would write flat, a different (and rank-less) value.
_inline_value(x) = x
_inline_value(a::AbstractVector) = Any[_inline_value(v) for v in a]
_inline_value(a::AbstractArray) =
    Any[_inline_value(collect(selectdim(a, 1, i))) for i in axes(a, 1)]

# A literal-size axis index set of the derived document (shared with the
# hoisted-observed axes: same `jcax<size>` convention, reused when present).
function _axis_name!(doc, sz::Int)
    isets = doc["index_sets"]
    nm = _jcax_name(n -> haskey(isets, n) && get(isets[n], "size", nothing) != sz, sz)
    haskey(isets, nm) ||
        (isets[nm] = OrderedDict{String, Any}("kind" => "interval", "size" => sz))
    return nm
end

# Trim the source's ODE right-hand side out of the evaluation model: every
# `D(u)` equation of the source becomes `D(u) = 0` (a zero `makearray` over
# the state's shape for an array state), in place of the first one and with
# any further ones dropped. The states keep their solver slots — the
# consumer copies `u` into them — so the observed definitions and
# band fields read them unchanged, but each call no longer recomputes `f`.
# Observed the coefficients do not read (directly or through other observed)
# are dropped with their declarations: they fed only `f`. `roots` are the
# expressions the derived model evaluates (the coefficients, and for a
# product document also the column indices and `where` guards, §9).
#
# Why zero derivatives rather than turning the states into parameters: an
# array parameter is a build-time `param_arrays` buffer, and EarthSciAST
# treats observed that read ONLY parameters as constant and caches them, so
# writing a new `u` into the buffer in place leaves those values stale
# (minmod_adv's limiters, off by up to 16.0 at a second point) unless an
# internal epoch hook is called on every write.
_zero_source_derivatives!(m, sv::SysView, ctx, entries::Vector{JacEntry}) =
    _zero_source_derivatives!(m, sv, ctx, ASTExpr[en.band.coef for en in entries])

function _zero_source_derivatives!(m, sv::SysView, ctx, roots::Vector{ASTExpr})
    states = Set{String}(
        u for u in (lhs_state(eq) for eq in sv.equations)
            if u !== nothing
    )
    defined = [
        lhs_state(eq) === nothing ? _defined_name(eq) : nothing
            for eq in sv.equations
    ]
    reads = Dict{String, Vector{ASTExpr}}()     # observed → its definitions' RHS
    for (eq, n) in zip(sv.equations, defined)
        (n === nothing || n in states) || push!(get!(reads, n, ASTExpr[]), eq.rhs)
    end
    live = Set{String}()
    stack = String[v for r in roots for v in free_variables(r)]
    # the carried `data` rules (`_base_document`) are evaluated too. A
    # flattened system keeps a rule's names local to its component, so each is
    # also read under the parameter's scope (`Chem.E` reading `f`: `Chem.f`);
    # a name that is no observed is skipped below.
    for (p, var) in sv.variables, r in _data_rules(var), v in _rule_reads(r)
        push!(stack, v)
        i = findlast('.', p)
        i === nothing || push!(stack, string(p[1:prevind(p, i)], '.', v))
    end
    while !isempty(stack)
        n = pop!(stack)
        (haskey(reads, n) && !(n in live)) || continue
        push!(live, n)
        for r in reads[n]
            append!(stack, free_variables(r))
        end
    end
    done = Set{String}()
    eqs = Any[]
    for (eq, ser, n) in zip(sv.equations, m["equations"], defined)
        u = lhs_state(eq)
        if u === nothing
            _is_derivative(eq) && throw(
                BandError(
                    "unsupported derivative LHS $(JSON3.write(_ser_expr(eq.lhs))) (a state's " *
                        "derivative is `D(u)` or the lifted `faq{D(index(u, i…))}`)"
                )
            )
            if n !== nothing && haskey(reads, n) && !(n in live)
                delete!(m["variables"], n)
                continue
            end
            push!(eqs, ser)
        elseif !(u in done)
            push!(done, u)
            shape = get(ctx.shapes, u, Int[])
            rhs = isempty(shape) ? 0.0 : OrderedDict{String, Any}(
                    "op" => "makearray", "args" => Any[],
                    "regions" => Any[Any[Any[1, n] for n in shape]],
                    "values" => Any[0.0]
                )
            push!(
                eqs, OrderedDict{String, Any}(
                    "lhs" => OrderedDict{String, Any}("op" => "D", "args" => Any[u], "wrt" => "t"),
                    "rhs" => rhs
                )
            )
        end
    end
    m["equations"] = eqs
    return m
end

"""
    evaluation_document(input; wrt = :states, model_name = nothing, forcing = nothing,
                        cse = false, data_sources = nothing) -> (doc, fields)

The derived evaluation document of the first-order bands on axis `wrt`
(esm-jacobian-spec.md §8, model `"JacobianEval"`): the source's observed the
coefficients read, every source derivative zeroed, and one band-field state
`J_k` per entry whose `D` equation is that band's coefficient field. One
right-hand-side call of an unmodified EarthSciAST evaluator at `(u, p, t)`
leaves every band value in `du`; `fields[k]` names entry `k`'s field.
Placing the values in a matrix is a scatter plan's ([`bind_plan`](@ref)).
The coefficients are written as the band calculus produced them — with
operator references where the source has them (esm-spec §9.6.4), never
expanded — and nothing is deduplicated after the fact: `cse` is accepted for
compatibility and has no effect (a deprecation warning when `true`).

A data-fed parameter (one whose `update` has a `data` rule) keeps those
rules, and the document carries the `data_sources` entries they name, so
EarthSciAST builds it as a forcing slot of `rhs_program` rather than a
constant. They come from `data_sources` when given, else from `input`: an
`EsmFile`'s own. A `FlattenedSystem` carries none, so pass the flattened
document's `data_sources` when its parameters read data; a named source
that is not found is a `BandError`.
"""
function evaluation_document(
        input; wrt::Symbol = :states, model_name = nothing, forcing = nothing,
        cse::Bool = false, cse_min_nodes::Int = 12, data_sources = nothing, parameters = nothing
    )
    sv, _ = _sv_src(input, model_name; data_sources = data_sources, parameters = parameters)
    entries = jacobian_bands(sv; wrt = wrt, forcing = forcing)
    return _evaluation_document(sv, entries; cse = cse, cse_min_nodes = cse_min_nodes, forcing = forcing)
end

"""
    evaluation_document(input, entries::AbstractVector{JacEntry}; model_name = nothing,
                        cse = false, cse_min_nodes = 12, data_sources = nothing) -> (doc, fields)

The same document from bands the caller already has: `entries` must be
[`jacobian_bands`](@ref) of the same system (any axis), in its order, and
are used as given instead of being computed again — the Rust binding's
`evaluation_document(sv, entries, cse, cse_min_nodes)`. `input` is an
`EsmFile`, a `FlattenedSystem` (`model_name` and `data_sources` as in the
form above) or the `SysView` the bands were computed from, which already
names its model and carries its `data_sources`, so neither keyword may be
passed with one. `fields[k]` names `entries[k]`'s field.
"""
function evaluation_document(
        input, entries::AbstractVector{JacEntry}; model_name = nothing,
        cse::Bool = false, cse_min_nodes::Int = 12, data_sources = nothing, forcing = nothing,
        parameters = nothing
    )
    any(en -> en.band.coef === nothing, entries) && throw(
        ArgumentError(
            "evaluation_document needs coefficients; these are structure-only " *
                "bands (`jacobian_bands(...; coefficients = false)`)"
        )
    )
    sv = _with_parameters(_bands_sysview(input, model_name, data_sources), parameters)
    return _evaluation_document(
        sv, collect(JacEntry, entries); cse = cse, cse_min_nodes = cse_min_nodes, forcing = forcing
    )
end

# The `SysView` precomputed bands belong to. Only this form takes a `SysView`
# itself (every other entry point builds its own, and some also need the
# source document); it already names its model and carries its data sources.
function _bands_sysview(sv::SysView, model_name, data_sources)
    model_name === nothing && data_sources === nothing && return sv
    throw(
        ArgumentError(
            "a SysView already names its model and carries its data_sources; " *
                "pass `model_name` and `data_sources` to `sysview` instead"
        )
    )
end
_bands_sysview(input, model_name, data_sources) =
    first(_sv_src(input, model_name; data_sources = data_sources))

# With `cse`, repeated coefficient subtrees are hoisted into observed
# variables of the derived model `m` ([`hoist_observed`](@ref)) so the
# tree-walk's factored array-observed buffers evaluate them once per cell per
# RHS call — the compile-time and duplicate-work control for limiter-heavy
# (PPM-scale) coefficients. Returns the coefficients the model reads and the
# hoisted observed's definitions (`hoist_observed`'s `defs`).
function _hoist!(
        doc, m, sv::SysView, entries::Vector{JacEntry}, cse::Bool, cse_min_nodes::Int;
        support_conditions = nothing
    )
    h = cse ? hoist_observed(entries, sv; min_nodes = cse_min_nodes, support_conditions) : nothing
    h === nothing && return ASTExpr[en.band.coef for en in entries], Dict{String, ASTExpr}()
    for (nm, sz) in h.axes
        doc["index_sets"][nm] =
            OrderedDict{String, Any}("kind" => "interval", "size" => sz)
    end
    for (nm, vd) in h.obs
        m["variables"][nm] = vd
    end
    # 1.0.0: a hoisted observed is an unknown plus a bare-LHS equation. The
    # equations go in BEFORE the derived model's own derivative equations,
    # matching the declaration order the corpus migration produced --
    # ordering is not semantically load-bearing, but a stable one keeps diffs
    # readable.
    for (nm, rhs) in h.obs_eqs
        push!(
            m["equations"],
            OrderedDict{String, Any}("lhs" => nm, "rhs" => rhs)
        )
    end
    return h.coefs, h.defs
end

# The `auxiliary` definitions (esm-jacobian-spec.md §4.5) as observed of a
# derived model: each a declared unknown of its shape defined by a bare-LHS
# equation, after the source's own equations.
function _add_auxiliary!(m, aux)
    for (n, shape, _) in aux
        m["variables"][n] = OrderedDict{String, Any}("type" => "unknown", "shape" => Any[shape...])
    end
    for (n, _, d) in aux
        push!(m["equations"], OrderedDict{String, Any}("lhs" => n, "rhs" => _ser_expr(d)))
    end
    return
end

# The block's `auxiliary` field (esm-jacobian-spec.md §4.5): `[{name, shape,
# rhs}]` in recurrence order.
_auxiliary_field(aux) = Any[
    OrderedDict{String, Any}("name" => n, "shape" => Any[shape...], "rhs" => _ser_expr(d))
        for (n, shape, d) in aux
]

# Derived model: the source's observed definitions that the coefficients
# read, with its state derivatives zeroed, plus one state per band whose RHS
# is the band's coefficient field. Returns (document, band-state names).
function _evaluation_document(
        sv::SysView, entries::Vector{JacEntry};
        cse::Bool = false, cse_min_nodes::Int = 12, forcing = nothing
    )
    doc = _base_document(sv, "JacobianEval")
    m = doc["models"]["JacobianEval"]
    ctx = _ctx(sv)
    info = _rec_info(sv, _observed_defs(sv), ctx)
    aux = _auxiliary(info, entries)
    comps = _intermediates(sv, entries; forcing = forcing, info = info)
    roots = ASTExpr[en.band.coef for en in entries]
    append!(roots, last.(aux))
    append!(roots, ASTExpr[c[3] for c in comps])
    _zero_source_derivatives!(m, sv, ctx, roots)
    _add_auxiliary!(m, aux)
    _add_companions!(m, sv, comps)
    cse && Base.depwarn(
        "`evaluation_document(...; cse = true)` is deprecated and has no effect: the evaluation " *
            "document is no longer deduplicated after the fact (coefficients keep " *
            "their operator references instead)", :evaluation_document
    )
    coefs = ASTExpr[en.band.coef for en in entries]
    names = String[]
    for (k, en) in enumerate(entries)
        b = en.band; nm = "J_$k"; push!(names, nm)
        # a source variable the derived model already holds under this name
        # would be overwritten by the band field (§8.1)
        haskey(m["variables"], nm) && throw(
            BandError(
                "the source declares `$nm`, the name of band field $k of the " *
                    "evaluation document"
            )
        )
        shape_u = get(ctx.shapes, en.u, Int[])
        cr = b.contracted
        if isempty(shape_u) && isempty(cr)
            # an unknown that a D(.) equation targets IS an ODE state in 1.0.0;
            # the equation is pushed a few lines below.
            m["variables"][nm] = OrderedDict{String, Any}("type" => "unknown", "default" => 0.0)
            rhs = _ser_expr(coefs[k])
        else
            # The band field spans the row dims PLUS any free contracted
            # column dims — the scatter reads one slot per (row, contracted)
            # cell and ACCUMULATES into the column each cell gathers.
            ushape = isempty(shape_u) ? Any[] : Any[x for x in sv.variables[en.u].shape]
            m["variables"][nm] = OrderedDict{String, Any}(
                "type" => "unknown", "default" => 0.0,
                "shape" => vcat(ushape, Any[_axis_name!(doc, hi) for (_, _, hi) in cr])
            )
            free = [(k2, r) for (k2, r) in enumerate(b.ridx) if r isa String]
            aggnames = Any[Any[r for (_, r) in free]..., Any[n for (n, _, _) in cr]...]
            val = if isempty(aggnames)
                _ser_expr(coefs[k])
            else
                rngs = OrderedDict{String, Any}(
                    r => Any[b.rows[k2][1], b.rows[k2][2]] for (k2, r) in free
                )
                for (n, lo, hi) in cr
                    rngs[n] = Any[lo, hi]
                end
                # a joined band's field is its coefficient on the joined
                # tuples and 0 elsewhere: the faq carries the join (§3.5)
                _join_ranges!(rngs, b, ctx)
                fq = OrderedDict{String, Any}(
                    "op" => "faq", "args" => Any[],
                    "output_idx" => aggnames,
                    "ranges" => rngs,
                )
                b.join === nothing || (fq["join"] = b.join[1])
                fq["expr"] = _ser_expr(coefs[k])
                fq
            end
            rhs = OrderedDict{String, Any}(
                "op" => "makearray", "args" => Any[],
                "regions" => Any[
                    vcat(
                        Any[Any[1, n] for n in shape_u],
                        Any[Any[1, hi] for (_, _, hi) in cr]
                    ),
                    vcat(
                        Any[Any[lo, hi] for (lo, hi) in b.rows],
                        Any[Any[lo, hi] for (_, lo, hi) in cr]
                    ),
                ],
                "values" => Any[0.0, val]
            )
        end
        push!(
            m["equations"], OrderedDict{String, Any}(
                "lhs" => OrderedDict{String, Any}("op" => "D", "args" => [nm], "wrt" => "t"),
                "rhs" => rhs
            )
        )
    end
    return _finish_derived!(doc, sv, "JacobianEval"), names
end

# Finish a derived document whose model is `derived` (the evaluation
# document, esm-jacobian-spec.md §8.1, and every product document, §9.1):
# lay a flattened source out as its component tree, carry the source's
# `domain` and the `data_sources` its data-fed parameters name, and settle the
# `esm` version. Every derived document ends here, so the documents of one
# source agree on its layout, its time origin and its data inputs. The
# exclusion products are read from scans first (§3.5.1, scans.jl).
function _finish_derived!(doc, sv::SysView, derived::String)
    _product_scans!(doc["models"][derived], get(doc, "index_sets", nothing))
    _component_tree!(doc, sv, derived)
    _operators_blocks!(doc, sv)
    _domain!(doc, sv.domain)
    _data_sources!(doc, sv)
    return _derived_version!(doc)
end

# The source's `domain`, as far as it bears on evaluation (esm-jacobian-spec.md
# §8.1): its `temporal` (`start`, `end`, `reference_time`), which sets the time
# origin a runtime converts timestamps into `t` with, and its `element_type`
# and `array_type`. Not `independent_variable`: the derived equations are
# written with respect to `t`. Built key by key from EarthSciAST's
# serialization, so every binding writes the same object; absent when nothing
# is left.
function _domain!(doc, domain)
    domain === nothing && return doc
    src = EarthSciAST.serialize_domain(domain)
    out = OrderedDict{String, Any}()
    tmp = get(src, "temporal", nothing)
    if tmp isa AbstractDict
        t = OrderedDict{String, Any}(
            k => tmp[k] for k in ("start", "end", "reference_time")
                if get(tmp, k, nothing) !== nothing
        )
        isempty(t) || (out["temporal"] = t)
    end
    for k in ("element_type", "array_type")
        get(src, k, nothing) === nothing || (out[k] = src[k])
    end
    isempty(out) || (doc["domain"] = out)
    return doc
end

# ── the component tree (esm-jacobian-spec.md §8.1) ──────────────────────────
#
# A flattened system's variables carry scoped names (`SimpleOzone.O3`).
# Declared in the one derived model, EarthSciAST reads such a name as a
# reference into a component `SimpleOzone` that does not exist, and refuses
# the document. So each scoped name `P.v` is declared as `v` in the model at
# component path `P` (the first segment a top-level model, each further one
# a `subsystems` entry), and each equation goes to the model of its subject.
# Every reference stays as written, fully scoped, which EarthSciAST resolves
# from any model, so loading and flattening the document gives back the
# source's flattened names. The band fields, hoisted observed and recurrence
# auxiliaries keep their unscoped names in the derived model, so a source
# with no scoped name (one model of a document) gives the document it always
# did.

_is_scoped(n) = n isa AbstractString && occursin('.', n)

# The variable an equation is about, from its serialized left-hand side: the
# `D` or `ic` argument, a bare name, or the variable an `index` (inside a
# lifted `faq`) writes; `nothing` for anything else.
function _lhs_subject(l)
    l isa AbstractString && return String(l)
    l isa AbstractDict || return nothing
    op = get(l, "op", nothing)
    op == "faq" && return _lhs_subject(get(l, "expr", nothing))
    if op in ("D", "ic", "index")
        a = get(l, "args", Any[])
        return isempty(a) ? nothing : _lhs_subject(a[1])
    end
    return nothing
end

# A scoped name split at its last dot: (component path, local name).
function _split_scoped(n::AbstractString)
    i = findlast('.', n)
    return String(n[1:prevind(n, i)]), String(n[nextind(n, i):end])
end

# The model at component `path`, created (with its parents) when missing.
function _component_node!(models, path::AbstractString, derived::String)
    segs = split(path, '.')
    segs[1] == derived && throw(
        BandError(
            "the source has a component named `$derived`, which is the derived " *
                "model's name"
        )
    )
    new() = OrderedDict{String, Any}(
        "variables" => OrderedDict{String, Any}(), "equations" => Any[]
    )
    node = get!(new, models, String(segs[1]))
    for s in segs[2:end]
        node = get!(new, get!(OrderedDict{String, Any}, node, "subsystems"), String(s))
    end
    return node
end

# Move the scoped declarations and the equations whose subject is scoped
# out of the derived model `derived` into the component tree (in their order).
# Refused (§8.1): a source mixing scoped and unscoped names, whose moved
# equations would read an unscoped name against the wrong model; a component
# named `derived`; and a scoped name that is both a variable and a component
# (`A.B` and `A.B.c`), which would give model `A` a variable and a subsystem
# of one name.
function _component_tree!(doc, sv::SysView, derived::String)
    src = collect(keys(sv.variables))
    any(_is_scoped, src) || return doc
    bare = sort!(filter(!_is_scoped, src))
    isempty(bare) || throw(
        BandError(
            "the source mixes scoped and unscoped variable names (`$(first(bare))`); " *
                "a flattened system's names are all scoped"
        )
    )
    models = doc["models"]
    m = models[derived]
    for n in sort!([k for k in keys(m["variables"]) if _is_scoped(k)])
        path, v = _split_scoped(n)
        _component_node!(models, path, derived)["variables"][v] = pop!(m["variables"], n)
    end
    kept = Any[]
    for eq in m["equations"]
        s = _lhs_subject(eq["lhs"])
        if _is_scoped(s)
            path, _ = _split_scoped(s)
            push!(_component_node!(models, path, derived)["equations"], eq)
        else
            push!(kept, eq)
        end
    end
    m["equations"] = kept
    for (name, node) in models
        name == derived || _check_component(node, name)
    end
    return doc
end

# A component whose variable and subsystem share a name, at any depth.
function _check_component(node, path::String)
    subs = get(node, "subsystems", nothing)
    subs === nothing && return
    for (s, child) in subs
        haskey(node["variables"], s) && throw(
            BandError(
                "`$path.$s` is both a variable and a component of the source"
            )
        )
        _check_component(child, "$path.$s")
    end
    return
end

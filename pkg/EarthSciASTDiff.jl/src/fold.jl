# Contracted indices the column does not read, summed into the coefficient
# (esm-jacobian-spec.md §4, `contracted`). A composite through a recurrence's
# transfer or through a named step keeps every contracted index of its
# pieces, including those its `col_idx` never reads (a transfer's `κ`, a
# spectral g-point, a flattened layer index): its band field then holds one
# value per such index, although every one of them lands on the same column.
# Each such index is summed out instead: the coefficient becomes the
# `reduce: "+"` faq node over those indices, its `filter` the `where`
# conjuncts that read them, and those conjuncts leave `where` for one
# conjunct that holds where some folded index tuple meets them (their count
# over the folded indices is at least 1), so the entry's points are exactly
# the unfolded entry's. The band keeps only the contracted indices its
# column reads. A band field is then sized by its rows and the column cells it
# reaches. Operator references stay as they are: the sum is written around
# the coefficient, never through it.

# Band `b` with the contracted indices its column does not read summed into
# its coefficient (`co`; structure-only, §2.1, drops them alike), and, where
# a column dimension reads contracted indices no other dimension reads with
# more index tuples than that dimension of the column variable has cells
# (`shape_v`; a level found from a flattened layer × g-point index), those
# indices summed too, under the filter that they land on the column cell
# named by a fresh contracted index over the column's extent. `nothing` when
# there is nothing to fold.
function _fold_band(b::Band, co::Bool, shape_v::Vector{Int} = Int[])
    (isempty(b.contracted) || b.join !== nothing) && return nothing
    cn = Set{String}(first.(b.contracted))
    reads = [intersect(free_variables(c), cn) for c in b.cidx]
    read = isempty(reads) ? Set{String}() : union(reads...)
    unread = Set{String}(n for n in cn if !(n in read))
    # column dimensions whose contracted indices map many tuples to a cell
    remap = Int[]
    for (d, rd) in enumerate(reads)
        (isempty(rd) || d > length(shape_v)) && continue
        any(e -> e != d && !isempty(intersect(reads[e], rd)), eachindex(reads)) && continue
        prod(hi - lo + 1 for (n, lo, hi) in b.contracted if n in rd) > shape_v[d] || continue
        push!(remap, d)
    end
    isempty(unread) && isempty(remap) && return nothing
    fn = union(unread, (reads[d] for d in remap)...)
    folded = [(n, lo, hi) for (n, lo, hi) in b.contracted if n in fn]
    taken = Set{String}(r for r in b.ridx if r isa String)
    union!(taken, cn)
    foreach(c -> _all_names!(taken, c), b.cidx)
    b.coef === nothing || _all_names!(taken, b.coef)
    b.guard === nothing || _all_names!(taken, b.guard)
    cidx = copy(b.cidx)
    added = Tuple{String, Int, Int}[]
    gc = ASTExpr[]
    for d in remap
        c = _fresh!(taken, "_c$d", "_j")
        push!(gc, op("==", b.cidx[d], VarExpr(c)))
        cidx[d] = VarExpr(c)
        push!(added, (c, 1, shape_v[d]))
    end
    gr = ASTExpr[]
    b.guard === nothing || for c in _conjuncts(b.guard)
        push!(any(n -> n in fn, free_variables(c)) ? gc : gr, c)
    end
    ranges() = Dict{String, Any}(n => Any[lo, hi] for (n, lo, hi) in folded)
    # the point holds where some folded index tuple meets those conjuncts:
    # their count over the folded indices, kept in `where`, so the entry's
    # points are exactly those of the unfolded entry
    isempty(gc) || push!(
        gr, op(
            ">=", OpExpr(
                "faq", ASTExpr[];
                output_idx = Any[], reduce = "+", expr_body = lit(1),
                ranges = ranges(), filter = _conj(gc)
            ), lit(1)
        )
    )
    coef = b.coef
    if co
        if isempty(gc) && !any(n -> n in fn, free_variables(coef))
            count = prod(hi - lo + 1 for (_, lo, hi) in folded)
            coef = _simp(mul(lit(count), coef))
        else
            coef = OpExpr(
                "faq", ASTExpr[];
                output_idx = Any[], reduce = "+", expr_body = coef,
                ranges = ranges(), filter = _conj(gc)
            )
        end
    end
    return normalize_band(
        Band(
            b.rows, b.ridx, cidx, coef,
            vcat(Tuple{String, Int, Int}[c for c in b.contracted if !(c[1] in fn)], added),
            _conj(gr), nothing
        )
    )
end

# The entries with each band's unread contracted indices summed into its
# coefficient (`_fold_band`); the list as it was when no band has one.
# Structure-only (`co` false), a band that folding made equal to an earlier
# one of the same run of row and column is dropped: it has no point of its
# own. Each band is folded once, and a folded list is interned again
# (`_intern_entries`), since folding builds its faq nodes afresh.
function _fold_entries(es::Vector{JacEntry}, co::Bool, shapes = Dict{String, Vector{Int}}())
    fs = [_fold_band(en.band, co, get(shapes, en.v, Int[])) for en in es]
    all(isnothing, fs) && return es
    out = JacEntry[]
    seen = Set{String}()
    run = nothing
    for (en, f) in zip(es, fs)
        e2 = JacEntry(en.u, en.v, something(f, en.band))
        if !co
            key = (en.u, en.v)
            if run != key
                run = key
                empty!(seen)
            end
            k = stable_json(serialize_band(e2))
            k in seen && continue
            push!(seen, k)
        end
        push!(out, e2)
    end
    return _intern_entries(out)
end

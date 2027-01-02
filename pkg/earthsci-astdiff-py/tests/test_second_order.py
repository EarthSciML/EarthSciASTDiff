"""Second-order bands (spec §4.4) against the Julia reference's goldens:
`<fixture>.<a1>-<a2>.{bands,block}.json` byte-identical, and the hvp
contraction EarthSciAST evaluates from the `HvpEval` product document
(tests/docvals.py) against `<fixture>.<a1>-<a2>.hvals.json` (exact
structural key set, values to 1e-10 relative)."""

import json

import earthsci_ast as ea
import pytest
from conftest import ref_golden
from docvals import doc_hvp, reached2
from earthsci_ast.expression import free_variables
from earthsci_astdiff import (
    JacEntry2,
    hvp_document,
    jacobian_bands2,
    jacobian_block,
    parse_jacobian_block,
    parse_jacobian_blocks,
    serialize_band,
    stable_json,
    sysview,
)
from earthsci_astdiff.expr_helpers import ser_expr

SECOND_ORDER = (
    ("bd_chem", ("states", "states")),
    ("arrhenius_chem", ("states", "states")),
    ("arrhenius_chem", ("states", "parameters")),
    ("forcing_bracket", ("states", "forcing")),
    ("forcing_bracket", ("time", "states")),
    ("forcing_bracket", ("time", "parameters")),
    ("forcing_bracket", ("time", "forcing")),
    ("tgrad_named_steps", ("time", "states")),
    ("tgrad_named_steps", ("time", "parameters")),
    ("tgrad_named_steps", ("time", "forcing")),
    ("tgrad_photolysis", ("time", "states")),
    ("minmod_adv", ("states", "states")),
    ("filtered_scan", ("states", "states")),
    ("semiring_reduce", ("states", "states")),
    ("pre_operator", ("states", "states")),
    ("recurrence_sweep", ("states", "states")),
    ("recurrence_sweep", ("states", "parameters")),
    ("tgrad_data_fixed", ("states", "parameters")),
    ("tgrad_data_fixed", ("time", "parameters")),
    ("param_chain", ("states", "states")),
    ("param_chain", ("states", "parameters")),
    ("param_chain", ("time", "states")),
    ("param_chain", ("time", "parameters")),
    ("narrow_step", ("states", "states")),
    ("narrow_step_shared", ("states", "states")),
    ("elementwise_operators", ("states", "states")),
    ("operator_cells", ("states", "states")),
    ("elementwise_operators", ("states", "parameters")),
    ("operator_cells", ("states", "parameters")),
)


def _load(valid_dir, name):
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    return file, next(iter(file.models))


@pytest.mark.parametrize("name,wrt", SECOND_ORDER)
def test_second_order_goldens(name, wrt, valid_dir, golden_dir):
    file, model = _load(valid_dir, name)
    tag = f"{wrt[0]}-{wrt[1]}"
    entries = jacobian_bands2(file, model, wrt=wrt)
    bands = stable_json([serialize_band(en) for en in entries])
    assert bands == ref_golden(golden_dir / f"{name}.{tag}.bands.json")
    (block,) = jacobian_block(file, model, wrt=[wrt])
    assert block["wrt"] == list(wrt)
    assert "factorization" not in block
    assert ("columns" in block) == (wrt[1] in ("parameters", "forcing"))
    assert stable_json(block) == ref_golden(golden_dir / f"{name}.{tag}.block.json")
    w, back = parse_jacobian_block(block)
    assert w == wrt
    assert stable_json([serialize_band(en) for en in back]) == bands


def _triples(entries):
    return {(en.u, en.v, en.w) for en in entries}


def test_what_the_entries_are(valid_dir):
    # bd_chem's bimolecular terms: k3·B·C gives both orientations of (B, C)
    # in A's row, and B² a single (B, B) entry; the linear k1 term none
    file, model = _load(valid_dir, "bd_chem")
    assert _triples(jacobian_bands2(file, model)) == {
        ("A", "B", "C"),
        ("A", "C", "B"),
        ("B", "B", "B"),
        ("C", "B", "B"),
    }
    # every orientation comes out on its own: (r, c, s) ⇒ (r, s, c)
    for name in ("bd_chem", "arrhenius_chem"):
        t = _triples(jacobian_bands2(*_load(valid_dir, name)))
        assert all((r, s, c) in t for r, c, s in t)
    # the Arrhenius rate is an observed of parameters only: opaque on the
    # state pair, inlined on the parameter pair so T's sites are seen
    file, model = _load(valid_dir, "arrhenius_chem")
    ss = jacobian_bands2(file, model)
    assert any("k1" in free_variables(en.band.coef) for en in ss)
    sp = jacobian_bands2(file, model, wrt=("states", "parameters"))
    assert any(en.w == "T" and [ser_expr(c) for c in en.col2_idx] == ["i"] for en in sp)
    assert all("k1" not in free_variables(en.band.coef) for en in sp)
    # minmod's limiter is piecewise linear: the second-order pattern is
    # empty (§3.2)
    assert jacobian_bands2(*_load(valid_dir, "minmod_adv")) == []
    # the bracket's records stay distinct second columns
    file, model = _load(valid_dir, "forcing_bracket")
    fb = jacobian_bands2(file, model, wrt=("states", "forcing"))
    assert any(en.w == "G" and en.band.contracted for en in fb)
    assert {stable_json(ser_expr(en.col2_idx[0])) for en in fb if en.u == "c" and en.w == "F"} == {
        "1",
        "2",
    }


def test_structure(valid_dir):
    def blk(name, wrt):
        return jacobian_block(*_load(valid_dir, name), wrt=[wrt])[0]

    assert blk("bd_chem", ("states", "states"))["structure"] == "block_diagonal"
    assert blk("arrhenius_chem", ("states", "states"))["structure"] == "block_diagonal"
    # a scalar parameter column is shared by every lane: not lane-local
    assert "structure" not in blk("arrhenius_chem", ("states", "parameters"))
    assert "structure" not in blk("forcing_bracket", ("time", "states"))


def _golden_point(golden_dir, name, wrt):
    gd = json.loads((golden_dir / f"{name}.{wrt[0]}-{wrt[1]}.hvals.json").read_text())
    assert gd["wrt"] == list(wrt)
    return gd, [(pr["mu"], pr["w"]) for pr in gd["pairs"]]


@pytest.mark.parametrize("name,wrt", SECOND_ORDER)
def test_hvp_value_goldens(name, wrt, valid_dir, golden_dir):
    gd, pairs = _golden_point(golden_dir, name, wrt)
    file, model = _load(valid_dir, name)
    want = dict(gd["g"])
    # every reached second column, exactly: structural, off the bands
    assert reached2(file, model, wrt=wrt) == set(want)
    g = doc_hvp(file, pairs, model, wrt=wrt, states=gd["u"], t=gd["t"])
    assert set(want) <= set(g)
    for k, v in g.items():
        assert v == pytest.approx(want.get(k, 0.0), rel=1e-10, abs=1e-13), k
    # one stage pair at a time sums to the same
    g1 = dict.fromkeys(g, 0.0)
    for pr in pairs:
        for k, v in doc_hvp(file, [pr], model, wrt=wrt, states=gd["u"], t=gd["t"]).items():
            g1[k] += v
    for k, v in g.items():
        assert g1[k] == pytest.approx(v, rel=1e-12, abs=1e-14), k
    if wrt == ("states", "states"):
        # ∇²(μᵀf) is symmetric: scattering by the first column gives the
        # same gradient on every column
        gs = doc_hvp(file, pairs, model, wrt=wrt, form="symmetric", states=gd["u"], t=gd["t"])
        assert set(gs) == set(g)
        for k, v in gs.items():
            assert v == pytest.approx(want.get(k, 0.0), rel=1e-10, abs=1e-13), k


def test_document_forms(valid_dir, golden_dir):
    file, model = _load(valid_dir, "forcing_bracket")
    jb = jacobian_block(file, model, wrt=["states", ("states", "forcing"), ["time", "states"]])
    assert [b["wrt"] for b in jb] == ["states", ["states", "forcing"], ["time", "states"]]
    assert (
        stable_json(jb[1]) == (golden_dir / "forcing_bracket.states-forcing.block.json").read_text()
    )
    parsed = parse_jacobian_blocks(jb)
    assert [w for w, _ in parsed] == ["states", ("states", "forcing"), ("time", "states")]
    assert all(isinstance(en, JacEntry2) for en in parsed[1][1])
    with pytest.raises(ValueError):
        jacobian_block(file, model, wrt=[("states", "states"), ["states", "states"]])
    # a bare tuple reads both as a pair and as a list of axes: refused
    with pytest.raises(ValueError, match="ambiguous"):
        jacobian_block(file, model, wrt=("states", "forcing"))


@pytest.mark.parametrize("name", ["arrhenius_chem", "bd_chem"])
def test_one_emission_shares_its_first_order_passes(name, valid_dir):
    # the blocks of one call equal those emitted alone
    file, model = _load(valid_dir, name)
    wrts = ["states", ("states", "states"), ("states", "parameters"), "time"]
    both = jacobian_block(file, model, wrt=wrts)
    assert both == [jacobian_block(file, model, wrt=[w])[0] for w in wrts]


def test_refusals(valid_dir):
    sv = sysview(*_load(valid_dir, "forcing_bracket"))
    for bad in (("forcing", "states"), ("states", "time"), ("states",)):
        with pytest.raises(ValueError):
            jacobian_bands2(sv, wrt=bad)
        with pytest.raises(ValueError):
            hvp_document(sv, stages=1, wrt=bad)
    with pytest.raises(ValueError):
        hvp_document(sv, stages=1, form="nope")
    # the symmetric form needs a (states, states) pair
    with pytest.raises(ValueError):
        hvp_document(sv, stages=1, wrt=("time", "states"), form="symmetric")


def test_value_offset_second_column_is_one_hot():
    # a second column read through a parameter offset is one-hot over the
    # buffer's extent (spec §3.5), every point a placeable column
    def ix(v, *i):
        return {"op": "index", "args": [v, *i]}

    body = {
        "op": "*",
        "args": [ix("c", "i"), ix("c", "i"), ix("F", 1, {"op": "+", "args": ["i", "s"]})],
    }
    doc = ea.load_string(
        json.dumps(
            {
                "esm": "1.1.0",
                "metadata": {"name": "B"},
                "index_sets": {
                    "x": {"kind": "interval", "size": 4},
                    "xf": {"kind": "interval", "size": 5},
                    "rec": {"kind": "interval", "size": 2},
                },
                "models": {
                    "B": {
                        "variables": {
                            "c": {"type": "unknown", "shape": ["x"], "default": 0.5},
                            "F": {"type": "parameter", "shape": ["rec", "xf"], "default": 1.0},
                            "s": {"type": "parameter", "default": 1},
                        },
                        "equations": [
                            {
                                "lhs": {"op": "D", "args": ["c"], "wrt": "t"},
                                "rhs": {
                                    "op": "faq",
                                    "args": [],
                                    "output_idx": ["i"],
                                    "ranges": {"i": {"from": "x"}},
                                    "expr": body,
                                },
                            }
                        ],
                    }
                },
            }
        )
    )
    e2 = jacobian_bands2(sysview(doc, "B"), wrt=("states", "forcing"), forcing=["F"])
    assert e2 and all(any(c[0].startswith("_oh") for c in en.band.contracted) for en in e2)


@pytest.mark.parametrize("wrt", [("states", "parameters"), ("time", "parameters")])
def test_undeclared_observed_over_the_union_of_index_sets(wrt, valid_dir, golden_dir):
    # esm-spec §4.3.4: `src = Ea + Eb` (Ea over [x], Eb over [x, y]) spans
    # [x, y]; it is a column of the parameters pairs
    file, model = _load(valid_dir, "tgrad_data_fixed")
    tag = f"{wrt[0]}-{wrt[1]}"
    entries = jacobian_bands2(file, model, wrt=wrt)
    bands = stable_json([serialize_band(en) for en in entries])
    assert bands == (golden_dir / f"tgrad_data_fixed.{tag}.bands.json").read_text()
    (block,) = jacobian_block(file, model, wrt=[wrt])
    assert stable_json(block) == (golden_dir / f"tgrad_data_fixed.{tag}.block.json").read_text()

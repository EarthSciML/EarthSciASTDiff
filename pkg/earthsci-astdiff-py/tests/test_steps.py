"""Named steps (spec §4.6): bands composed through the observed graph.
Structure-only passes compose; a chain with many paths stays linear, and the
time companions align elementwise operands by index set."""

import json

import earthsci_ast as ea
import pytest
from earthsci_astdiff import (
    jacobian_bands,
    jacobian_block,
    serialize_band,
    stable_json,
    sysview,
)


def test_diamond_chain_structure(valid_dir, golden_dir):
    file = ea.load_path(str(valid_dir / "diamond_chain.esm"))
    entries = jacobian_bands(sysview(file, "Chain"), coefficients=False)
    text = stable_json([serialize_band(e) for e in entries])
    assert text == (golden_dir / "diamond_chain.structure.bands.json").read_text()


def test_time_companions_align_by_index_set(valid_dir):
    # w = c·q + k·t + r over [x, y]: its companion `_dt_w` reads k at the x
    # index, aligned by name (elementwise_aligned's operands)
    d = json.loads((valid_dir / "elementwise_aligned.esm").read_text())
    for e in d["models"]["Box"]["equations"]:
        if e["lhs"] == "w":
            e["rhs"]["args"][1] = {"op": "*", "args": ["k", "t"]}
    file = ea.load_string(json.dumps(d))
    comps = jacobian_block(file, "Box", wrt="time")["intermediates"]
    assert [c["name"] for c in comps] == ["_dt_w"]
    assert '"k"' in stable_json(comps[0]["rhs"])


# A source observed spelled like a named intermediate (`_du_x_1`, as a derived
# document's intermediate is once that document is differentiated again) is
# an ordinary observed: this pass names its own intermediates clear of it.
_INTER_NAMED_DOC = {
    "esm": "1.1.0",
    "metadata": {"name": "inter_named"},
    "index_sets": {"x": {"kind": "interval", "size": 3}},
    "models": {
        "M": {
            "variables": {
                "u": {"type": "unknown", "shape": ["x"], "default": [0.3, 0.5, 0.7]},
                "_du_x_1": {"type": "unknown", "shape": ["x"]},
                "k": {"type": "parameter", "default": 0.4},
            },
            "equations": [
                {
                    "lhs": "_du_x_1",
                    "rhs": {
                        "op": "faq",
                        "output_idx": ["i"],
                        "args": [],
                        "ranges": {"i": {"from": "x"}},
                        "expr": {
                            "op": "*",
                            "args": [
                                2,
                                {"op": "index", "args": ["u", "i"]},
                                {"op": "index", "args": ["u", "i"]},
                            ],
                        },
                    },
                },
                {
                    "lhs": {"op": "D", "args": ["u"], "wrt": "t"},
                    "rhs": {
                        "op": "faq",
                        "output_idx": ["i"],
                        "args": [],
                        "ranges": {"i": {"from": "x"}},
                        "expr": {
                            "op": "*",
                            "args": [
                                -1,
                                "k",
                                {"op": "index", "args": ["_du_x_1", "i"]},
                                {"op": "index", "args": ["u", "i"]},
                            ],
                        },
                    },
                },
            ],
        }
    },
}


def test_source_observed_spelled_like_an_intermediate():
    from docvals import doc_jacobian
    from earthsci_astdiff.steps import intermediates

    file = ea.load_string(json.dumps(_INTER_NAMED_DOC))
    sv = sysview(file, "M")
    inters = intermediates(sv, [e.band for e in jacobian_bands(sv)])
    assert all(x[0] != "_du_x_1" for x in inters)
    assert any(x[1] == "_du_x_1" for x in inters)
    assert jacobian_block(file, "M")["intermediates"]
    # d/du_i of -k (2 u_i²) u_i = -6 k u_i²
    u = [0.3, 0.5, 0.7]
    J = doc_jacobian(file, "M", states={f"u[{i + 1}]": v for i, v in enumerate(u)}).J
    for i, v in enumerate(u):
        assert J[(f"u[{i + 1}]", f"u[{i + 1}]")] == pytest.approx(-6 * 0.4 * v * v, rel=1e-12)


def test_compose_ties_a_repeated_joined_name():
    # an inner band joined over its rows (a, b), read by an outer band at
    # w[i, i]: the second joined row name is tied to `i`, so the join binds
    # two distinct names
    from earthsci_astdiff import skey
    from earthsci_astdiff.bands import Band
    from earthsci_astdiff.steps import compose

    rng = {"from": "x"}
    inner = Band(
        [(1, 3), (1, 3)], ["a", "b"], ["a"], 2, [], None,
        ([{"op": "==", "args": ["a", "b"]}], [("a", rng), ("b", rng)]),
    )  # fmt: skip
    outer = Band([(1, 3)], ["i"], ["i", "i"], 3, [], None, None)
    (b,) = compose([outer], [inner], True)
    names = [n for n, _ in b.join[1]]
    assert len(set(names)) == 2 and "i" in names
    assert b.guard is not None and "==" in skey(b.guard)

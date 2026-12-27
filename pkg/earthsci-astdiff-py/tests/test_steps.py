"""Named steps (spec §4.6): bands composed through the observed graph.
Structure-only passes compose; a chain with many paths stays linear, and the
time companions align elementwise operands by index set."""

import json
from itertools import pairwise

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


@pytest.mark.parametrize(
    ("name", "cut"),
    [("narrow_step", True), ("narrow_step_bypassed", False), ("narrow_step_shared", True)],
)
def test_an_array_every_path_passes_is_a_narrow_step(valid_dir, name, cut):
    # `act` is read over the two ion amounts, not the five salts, unless
    # another sum over the salts reaches the tendency beside it; the values
    # are the goldens' (test_values.py)
    from earthsci_astdiff.steps import intermediates

    sv = sysview(ea.load_path(str(valid_dir / f"{name}.esm")), "M")
    inters = intermediates(sv, [e.band for e in jacobian_bands(sv)])
    ext = [
        r[1]
        for _, o, d, _ in inters
        if o == "act" and getattr(d, "ranges", None)
        for r in d.ranges.values()
        if isinstance(r, list | tuple)
    ]
    assert ext and (max(ext) < 5) == cut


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


def test_partial_keeps_inner_guard_under_diagonal_mask():
    from earthsci_astdiff.steps import _under, op

    # With active true only on the diagonal and z negative, log must stay unreachable.
    active = op("index", "active", "i", "j")
    off_diag = op("!=", "i", "j")
    leaf = op("log", "z")
    gated = _under([(off_diag, True), (active, True)], leaf, {"i": (1, 2), "j": (1, 2)})
    assert gated == op("ifelse", active, op("ifelse", off_diag, leaf, 0), 0)


def test_partial_leaves_out_a_chain_of_row_conditions():
    from earthsci_astdiff.steps import _under, op

    leaf = op("log", "z")
    chain = [(op("==", "i", 2), True), (op("==", "i", 1), False)]
    assert _under(chain, leaf, {"i": (1, 2)}) == leaf
    # one kept condition that reads the name keeps the whole chain
    active = op("index", "active", "i")
    gated = op("ifelse", op("==", "i", 2), op("ifelse", active, leaf, 0), 0)
    gated = op("ifelse", op("==", "i", 1), 0, gated)
    assert _under([(active, True), *chain], leaf, {"i": (1, 2)}) == gated


def test_partial_scans_only_leaf_and_conditions(monkeypatch):
    from earthsci_astdiff import steps

    original = steps.free_variables
    scanned = []

    def record(expr):
        scanned.append(expr)
        return original(expr)

    monkeypatch.setattr(steps, "free_variables", record)
    leaf = steps.op("log", steps.op("index", "z", "i"))
    guards = [steps.op("!=", "i", k) for k in range(4)]
    steps._under([(c, True) for c in guards], leaf, {"i": (1, 2)})
    assert not any(getattr(e, "op", None) == "ifelse" for e in scanned)


def test_partial_keeps_unreachable_fallback():
    from earthsci_astdiff.steps import _under, op

    leaf = op("log", "z")
    first, second = op("==", "i", 1), op("==", "i", 2)
    fallback = [(second, False), (first, False)]
    assert _under(fallback, leaf, {"i": (1, 2)}) == op(
        "ifelse", first, 0, op("ifelse", second, 0, leaf)
    )
    assert _under(fallback, leaf, {"i": (1, 3)}) == leaf


def test_partial_visits_dependency_chain_once(monkeypatch):
    from earthsci_astdiff import steps

    original = steps.free_variables
    visits = []

    class CountedNames(set):
        def __iter__(self):
            for name in super().__iter__():
                visits.append(name)
                yield name

    monkeypatch.setattr(steps, "free_variables", lambda e: CountedNames(original(e)))
    names = [f"i{k}" for k in range(20)]
    guards = [steps.op("==", a, b) for a, b in pairwise(names)]
    guards.append(steps.op("index", "active", names[-1]))
    leaf = steps.op("log", "z")
    gated = steps._under([(c, True) for c in guards], leaf, dict.fromkeys(names, (1, 2)))
    for c in guards:
        leaf = steps.op("ifelse", c, leaf, 0)
    assert gated == leaf
    assert len(visits) <= 2 * len(guards) + 1


@pytest.mark.parametrize("chain", [True, False])
def test_narrow_graph_work_scales_linearly(monkeypatch, chain):
    from types import SimpleNamespace

    from earthsci_astdiff import steps

    # Count name lookups instead of timing the planner. Isolate graph work
    # from shape inference and band composition.
    class Name(str):
        lookups = 0

        def __hash__(self):
            Name.lookups += 1
            return super().__hash__()

    def plan(n):
        targets = [Name(f"s{i}") for i in range(1 if chain else n)]
        names = [Name(f"o{i}") for i in range(n)]
        obs = dict(zip(names, targets + names[:-1] if chain else targets, strict=True))
        shapes = {t: [5] for t in targets}
        shapes.update({o: [2 if chain else 5] for o in names})
        ctx = steps.Ctx({}, shapes, set())
        base = SimpleNamespace(ctx=ctx, cols=set(names))
        monkeypatch.setattr(steps, "steps_setup", lambda *args: base)
        monkeypatch.setattr(steps, "steps_composed", lambda *args: [])
        Name.lookups = 0
        assert steps.narrow_steps(None, ctx, obs, targets, set()) == {}
        return Name.lookups

    small = plan(256)
    assert plan(1024) < 6 * small

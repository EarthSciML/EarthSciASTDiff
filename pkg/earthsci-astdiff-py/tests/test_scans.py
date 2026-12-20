import copy

from earthsci_astdiff.scans import _walk, product_scans


def product(split):
    return faq(
        [],
        {"i": [1, 16]},
        {"op": "index", "args": ["m", "k", "i"]},
        reduce="*",
        filter={"op": "!=", "args": ["i", split]},
    )


def faq(output, ranges, expr, **fields):
    return {"op": "faq", "args": [], "output_idx": output, "ranges": ranges, "expr": expr, **fields}


def rewrite(rhs, lhs="obs"):
    model = {"equations": [{"lhs": lhs, "rhs": rhs}], "variables": {}}
    product_scans(model, {})
    return model


def test_scan_cost_requires_three_guaranteed_splits_per_outer_tuple():
    products = {"op": "+", "args": [product(1), product(2), product(3)]}
    gate = {"op": "==", "args": ["k", 1]}
    guarded = {"op": "ifelse", "args": [gate, products, 0]}
    assert not rewrite(faq(["k"], {"k": [1, 16]}, guarded))["variables"]
    assert not rewrite(faq(["k"], {"k": [1, 16], "j": [1, 2]}, product("j")))["variables"]
    assert not rewrite(faq(["k"], {"k": [1, 16]}, product("k")))["variables"]
    assert len(rewrite(faq(["k"], {"k": [1, 16]}, products))["variables"]) == 2


def test_scan_keeps_inferred_output_index_bound():
    body = {"op": "+", "args": [{"op": "index", "args": ["q", "k"]}, product("j")]}
    assert not rewrite(faq(["k"], {"j": [1, 16]}, body))["variables"]
    lhs = faq(["k"], {"k": [1, 16]}, {"op": "index", "args": ["obs", "k"]})
    assert not rewrite(faq([], {"j": [1, 16]}, body), lhs)["variables"]


def test_scan_visits_makearray_interior_before_disjoint_boundary():
    body = product("j")
    body["expr"] = {"op": "index", "args": ["m", "i"]}
    interior = faq(["j"], {"j": [1, 15]}, body)

    def assemble(*bounds):
        return {
            "op": "makearray",
            "args": [],
            "regions": [[[1, 15]], *([b] for b in bounds)],
            "values": [copy.deepcopy(interior), *([0] * len(bounds))],
        }

    assert len(rewrite(assemble([16, 16]))["variables"]) == 2
    assert not rewrite(assemble([15, 15], [16, 16]))["variables"]
    assert len(rewrite(assemble([16, 16], [8, 7]))["variables"]) == 2
    assert not rewrite(assemble(["lo", "hi"]))["variables"]
    assert not rewrite({"op": "index", "args": [assemble([16, 16]), 16]})["variables"]


def test_scan_leaves_binders_inside_short_circuit_operands_inline():
    later = {"op": ">", "args": [faq([], {"j": [1, 16]}, product("j"), reduce="+"), 0]}
    predicate = {"op": ">", "args": ["k", 0]}
    assert not rewrite({"op": "and", "args": [predicate, later]})["variables"]


def test_discovery_does_not_copy_nested_predicates():
    class Predicate(dict):
        def __deepcopy__(self, memo):
            raise AssertionError("the scan walk copied a predicate")

    rhs = Predicate(op=">", args=["p", 0])
    for _ in range(80):
        rhs = Predicate(op="ifelse", args=[rhs, True, False])
    assert _walk(rhs, [], "", {}, lambda _: None) is None

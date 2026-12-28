"""Loop symbols spelled like another name (spec §3.6 "Names of indices"). The
expected derivatives are written by hand from what esm-spec §4.3 and §9.6.3 say
the equations mean."""

import earthsci_ast as ea
import pytest
from conftest import ref_golden
from docvals import doc_jacobian, doc_vjp
from earthsci_astdiff import (
    jacobian_bands,
    jvp_document,
    serialize_band,
    stable_json,
    vjp_document,
)


@pytest.mark.parametrize(
    "name",
    [
        "index_named_as_name",
        "index_over_equation",
        "argument_names_index",
        "index_named_as_generated",
    ],
)
def test_goldens(name, valid_dir, golden_dir):
    file = ea.load_path(str(valid_dir / f"{name}.esm"))
    text = stable_json([serialize_band(e) for e in jacobian_bands(file, "M")])
    assert text == ref_golden(golden_dir / f"{name}.bands.json")
    jvp, vjp = jvp_document(file, "M")[0], vjp_document(file, "M")[0]
    assert stable_json(jvp) == ref_golden(golden_dir / f"{name}.jvp.evaldoc.json")
    assert stable_json(vjp) == ref_golden(golden_dir / f"{name}.vjp.evaldoc.json")


def _check(file, states, want, wrt="states"):
    got = doc_jacobian(file, "M", wrt=wrt, states=states).J
    for cell in set(got) | set(want):
        assert got.get(cell, 0.0) == pytest.approx(want.get(cell, 0.0), rel=1e-12, abs=1e-12), cell
    lam = {c: 0.3 + 0.7 * k for k, c in enumerate(states)}
    for col, g in doc_vjp(file, lam, "M", wrt=wrt, states=states).items():
        w = sum(lam[r] * x for (r, c), x in want.items() if c == col)
        assert g == pytest.approx(w, rel=1e-12, abs=1e-12), col


def test_an_index_named_like_a_parameter_or_a_variable(valid_dir):
    file = ea.load_path(str(valid_dir / "index_named_as_name.esm"))
    # D(u)[i] = 3 u[2] q u[i];  D(w)[k] = 3 q² w[k]²;  D(s) = 2 q s² + 3 s + v s
    q, v, s = 0.8, 0.6, 1.2
    u, w = [1.4, 2.0, -2.8], [0.5, -1.5, 2.5]
    states = {("s", "s"): 4 * q * s + 3 + v}
    params = {("s", "q"): 2 * s * s, ("s", "v"): s}
    for k in range(3):
        ru, rw = f"u[{k + 1}]", f"w[{k + 1}]"
        states[ru, ru] = states.get((ru, ru), 0.0) + 3 * q * u[1]
        states[ru, "u[2]"] = states.get((ru, "u[2]"), 0.0) + 3 * q * u[k]
        states[rw, rw] = 6 * q * q * w[k]
        params[ru, "q"] = 3 * u[1] * u[k]
        params[rw, "q"] = 6 * q * w[k] ** 2
    at = {f"u[{k + 1}]": x for k, x in enumerate(u)}
    at |= {f"w[{k + 1}]": x for k, x in enumerate(w)} | {"s": s}
    _check(file, at, states)
    _check(file, at, params, wrt="parameters")


def test_an_index_bound_over_its_whole_equation(valid_dir):
    file = ea.load_path(str(valid_dir / "index_over_equation.esm"))
    # D(r)[i] = i² r[i]², and the model's parameter `i` is read nowhere
    r = {f"r[{k}]": x for k, x in enumerate([1.4, 2.0, -2.8], start=1)}
    _check(file, r, {(c, c): 2.0 * k * k * x for k, (c, x) in enumerate(r.items(), start=1)})
    assert not jacobian_bands(file, "M", wrt="parameters")


def test_an_argument_that_names_an_index_of_the_definition(valid_dir):
    file = ea.load_path(str(valid_dir / "argument_names_index.esm"))
    # D(s) = Σ_{k=1:3} (k q s + Σ_{m=1:2} m (m q s)²) = 6 q s + 27 q² s²
    # w[i,j] = q j u[i] u[j]²;  D(u)[k] = q u[k] S, S = Σ_m m u[m]²
    # D(v)[i] = i v[i]²
    # r[i,j] = q i b[j]² for the point j in cell i: 1 in 1, and 2 and 3 in 2
    # D(b)[k] = Σ_m r[k,m];  D(h)[i] = q i h[i] for i = 1, 2;  D(h)[3] = h[3]²
    q, s = 0.8, 1.2
    u, v = [1.4, 2.0, -2.8], [0.5, -1.5, 2.5]
    total = sum(m * x * x for m, x in enumerate(u, start=1))
    states = {("s", "s"): 6 * q + 54 * q * q * s}
    params = {("s", "q"): 6 * s + 54 * q * s * s}
    for k in range(3):
        ru, rv = f"u[{k + 1}]", f"v[{k + 1}]"
        for m in range(3):
            states[ru, f"u[{m + 1}]"] = 2 * q * u[k] * (m + 1) * u[m] + (k == m) * q * total
        states[rv, rv] = 2.0 * (k + 1) * v[k]
        params[ru, "q"] = u[k] * total
    b, h = [0.9, -1.1, 1.6], [2.1, 0.7, -1.3]
    for i, j in ((1, 1), (2, 2), (2, 3)):
        states[f"b[{i}]", f"b[{j}]"] = 2 * q * i * b[j - 1]
        params[f"b[{i}]", "q"] = params.get((f"b[{i}]", "q"), 0.0) + i * b[j - 1] ** 2
    for i in (1, 2):
        states[f"h[{i}]", f"h[{i}]"] = q * i
        params[f"h[{i}]", "q"] = i * h[i - 1]
    states["h[3]", "h[3]"] = 2 * h[2]
    at = {"s": s}
    for name, x in (("u", u), ("v", v), ("b", b), ("h", h)):
        at |= {f"{name}[{k}]": x[k - 1] for k in (1, 2, 3)}
    _check(file, at, states)
    _check(file, at, params, wrt="parameters")


def test_an_index_with_the_name_the_reverse_sweep_gives_its_own(valid_dir):
    file = ea.load_path(str(valid_dir / "index_named_as_generated.esm"))
    # total(v) = 3 v: D(y)[i] = 9 (y[i+1] + q) (y[i] + q) for i = 1, 2;
    # D(y)[3] = 3 y[3]
    q, y = 0.8, [1.4, 2.0, -2.8]
    states, params = {("y[3]", "y[3]"): 3.0}, {}
    for i in (1, 2):
        states[f"y[{i}]", f"y[{i}]"] = 9 * (y[i] + q)
        states[f"y[{i}]", f"y[{i + 1}]"] = 9 * (y[i - 1] + q)
        params[f"y[{i}]", "q"] = 9 * (y[i - 1] + y[i] + 2 * q)
    at = {f"y[{k}]": y[k - 1] for k in (1, 2, 3)}
    _check(file, at, states)
    _check(file, at, params, wrt="parameters")


def test_permuted_cells(valid_dir):
    file = ea.load_path(str(valid_dir.parent / "support" / "permuted_cells.esm"))
    diag = {f"u[{i},{j}]": 10 * i + j for i in range(1, 3) for j in range(1, 4)}
    _check(file, dict.fromkeys(diag, 1.0), {(c, c): v for c, v in diag.items()})

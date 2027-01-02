---
title: "sys_view"
description: "Stable type · Differentiate a model"
type: "api"
api_tabs: true
---


**Tier:** stable · **Kind:** type · **Topic:** [Differentiate a model](/generated/api/topics/differentiate)

| Julia | Python | Rust |
|---|---|---|
| `SysView` | `SysView` | `SysView` |


<div class="api-tabs">

<div class="api-tab" data-lang="julia" data-label="Julia">
<p class="api-tab-label">Julia</p>

```julia
struct SysView
SysView(variables::Dict{String, Any}, equations::Vector, index_sets::Dict{String, Any}, domain, data_sources, refs, parameters::Union{Nothing, Vector{String}})
SysView(variables, equations, index_sets, domain, data_sources, refs, parameters)
SysView(variables, equations, index_sets)
SysView(variables, equations, index_sets, domain)
SysView(variables, equations, index_sets, domain, data_sources)
SysView(variables, equations, index_sets, domain, data_sources, refs)
```

```julia
SysView
```

Uniform system view: `variables` (name → `ModelVariable`), `equations`, the
document's `index_sets`, its `domain` (`nothing` when it has none; the
evaluation document carries its time origin, esm-jacobian-spec.md §8.1) and
its `data_sources` (`nothing` when unknown: a `FlattenedSystem` does not
carry them; the derived documents copy the entries a data-fed parameter
names, §8.1). Construct with [`sysview`](/generated/api/ref/sysview).

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/3f965de91c724ff18b444120b720b276b0c4e754/pkg/EarthSciASTDiff.jl/src/system.jl#L6)

</div>

<div class="api-tab" data-lang="python" data-label="Python">
<p class="api-tab-label">Python</p>

```python
class SysView
SysView(variables: dict[str, object], equations: list, index_sets: dict[str, object], domain: object = None, data_sources: object = None, parameters: object = None)
```

A model or flattened system as the band calculus sees it: its
variables, equations and index sets, with subsystems already expanded.
Build one with [`sysview`](/generated/api/ref/sysview).

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/3f965de91c724ff18b444120b720b276b0c4e754/pkg/earthsci-astdiff-py/src/earthsci_astdiff/system.py#L18)

</div>

<div class="api-tab" data-lang="rust" data-label="Rust">
<p class="api-tab-label">Rust</p>

```rust
pub struct SysView<'a> {
    pub variables: IndexMap<String, Cow<'a, ModelVariable>>,
    pub equations: Cow<'a, Vec<Equation>>,
    pub index_sets: IndexMap<String, IndexSet>,
    pub domain: Option<&'a Domain>,
    pub data_sources: Option<&'a IndexMap<String, DataSource>>,
    pub refs: Option<Rc<RefLayer>>,
    pub parameters: Option<Vec<String>>,
}

impl<'a> SysView<'a> { pub fn with_parameters(self, parameters: Option<&[String]>) -> Self }

impl<'a> SysView<'a> { pub fn with_data_sources(self, data_sources: Option<&'a IndexMap<String, DataSource>>) -> Self }
```

A model as the band calculus sees it: its variables, equations and index
sets. Build one with [`sysview`](/generated/api/ref/sysview) (one model of a document) or
`sysview_flat` (a flattened system).

Each variable is borrowed from its model or flattened system, except a
pointwise-lifted state of a flattened system, which the view owns with
its grid shape (see `sysview_flat`).

[Source](https://github.com/EarthSciML/EarthSciASTDiff/blob/3f965de91c724ff18b444120b720b276b0c4e754/pkg/earthsci-astdiff-rs/src/system.rs#L25) · [Rust docs](https://docs.rs/earthsci-astdiff/latest/earthsci_astdiff/system/struct.SysView.html)

</div>

</div>

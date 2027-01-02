//! Analytical sparse Jacobians for EarthSciAST (`.esm`) models — the Rust
//! binding of EarthSciASTDiff. Normative semantics: `esm-jacobian-spec.md`
//! (§3 derivative rules, §4 band entries). Gated byte-for-byte by the same
//! goldens as the Julia reference and the Python binding.

pub(crate) mod adjoint_refs;
pub mod bands;
pub mod branches;
mod captures;
pub mod clip;
pub(crate) mod coalesce;
pub(crate) mod companions;
mod elementwise;
pub mod emit;
pub mod eval_cse;
pub(crate) mod fold;
pub(crate) mod hashcons;
pub mod helpers;
pub mod inline;
pub mod jacobian;
mod loop_names;
pub mod operator_refs;
pub mod points;
pub mod products;
pub mod recurrence;
pub mod reductions;
pub mod rules;
pub mod scatter;
pub mod second_order;
pub mod simplify_port;
mod stencil_nodes;
pub(crate) mod steps;
mod sum_terms;
pub mod system;

pub use bands::{bands, merge_bands, normalize_band, Band, BandError, Ctx};
pub use branches::{canon_lits, simp, simplify_branches};
pub use clip::{clip_regions, clip_summands, RIdx};
/// The EarthSciAST crate used by this crate's public APIs.
pub use earthsci_ast;
pub use emit::{
    block_diagonal_lu, block_diagonal_plan, cell_block_lu, cell_blocks, column_block_plan,
    column_lines, cse_templates, detect_structure, detect_structure_along, detect_structure_with,
    evaluation_document, evaluation_document_with_forcing, jacobian_block, jacobian_block_with,
    jacobian_block_with_forcing, jacobian_blocks, jacobian_blocks_with, lu_fill,
    markowitz_ordering, parse_band, parse_jacobian_block, parse_jacobian_block2,
    parse_jacobian_blocks, plan_factorization, plan_factorization_along, plan_factorization_with,
    serialize_band, serialize_plan, serialize_structure_band, BlockLu, BlockOptions, BlockWrt,
    CellBlockLu, CellBlocks, ColumnLines, FactorizationPlan, ParsedBlock, Rank1, STRUCTURE_CLASSES,
};
pub use eval_cse::{hoist_observed, Hoisted};
pub use helpers::{ckey, skey, stable_json, Site};
pub use inline::{inline_observed, InlineError};
pub use jacobian::{
    column_names, extended_bands, forcing_names, jacobian_bands, jacobian_bands_view,
    jacobian_bands_with_forcing, jacobian_columns, jacobian_structure, jacobian_structure_view,
    jacobian_structure_view_with, JacEntry, StructureBand, StructureEntry, StructureOptions, Wrt,
};
pub use products::{
    hvp_document, hvp_document_view, jvp_document, jvp_document_view, vjp_document,
    vjp_document_view, HvpForm, HvpIo, IoMap, JvpIo, ProductOptions, VjpIo,
};
pub use recurrence::{auxiliary, recurrences, transfer_definition, ExtendedBands, Recurrence};
pub use rules::{dscalar, DerivativeRuleError};
pub use scatter::{BoundScatter, Layout, PlanKind, ScatterPlan};
pub use second_order::{
    axis_pair, jacobian_bands2, jacobian_bands2_view, jacobian_bands2_with_forcing,
    jacobian_block2, parse_band2, serialize_band2, JacEntry2,
};
pub use system::{ctx_of, sysview, sysview_flat, SysView};

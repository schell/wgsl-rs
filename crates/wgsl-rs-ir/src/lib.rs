//! Intermediate representation (IR) for WGSL shader modules.
//!
//! `wgsl-rs-ir` is a standalone crate that defines an owned, serializable
//! representation of a WGSL shader module. It is shared between the
//! `wgsl-rs-macros` proc-macro crate and the `wgsl-rs` runtime library so
//! that:
//!
//! * The proc-macro can convert its `syn`-based parse tree to IR and emit
//!   constructor functions that build IR at runtime.
//! * The runtime library can render IR to WGSL source, perform type
//!   substitution for generic instantiation, and serve as the canonical
//!   representation for cross-module generic templates.
//!
//! All identifiers are stored as `String`, all collections as `Vec<T>`, and
//! all literals as plain Rust types. The IR has no dependency on `syn`,
//! `proc-macro2`, or `quote`.
//!
//! The IR is intentionally semantic and rich. It mirrors the parse tree of
//! `wgsl-rs-macros` and preserves things like field names in struct
//! expressions, un-mangled method names in impl blocks, and Rust-style
//! builtin function names. All WGSL-specific lowering (struct positional
//! args, impl method name mangling, builtin name translation, enum
//! discriminant auto-increment) lives in the [`render`] module.

pub mod deshadow;
pub mod mangle;
pub mod render;
pub mod static_ir;
mod substitute;
pub mod suffix;
mod types;

pub use deshadow::{deshadow_items, deshadow_module};
pub use mangle::{mangle, unmangle};
pub use render::{
    items_need_tier1_extension, render_block, render_expr, render_item, render_items,
    render_module, render_stmt, render_type,
};
pub use substitute::{
    Rewrite, UnresolvedTemplateRef, const_value_to_ident, find_unresolved_template_refs,
    rename_items, resolve_free_fn_calls, rewrite_method_calls, substitute_consts,
    substitute_consts_in_items, substitute_items, substitute_type_deep, substitute_types,
    type_has_unbound_slot, type_to_ident, validate_binding_addresses,
};
pub use suffix::{
    FnSig, TypeImports, fn_signatures, fn_signatures_in_items, suffix_items,
    suffix_items_with_imports, suffix_items_with_type_imports, suffix_module,
    suffix_module_with_imports, suffix_module_with_type_imports, type_imports,
    type_imports_in_items,
};
pub use types::*;

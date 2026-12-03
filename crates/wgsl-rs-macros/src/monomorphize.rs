//! Generic function monomorphization pass.
//!
//! Transforms generic free functions and their call sites into concrete,
//! monomorphized WGSL functions. Since WGSL has no user-defined generics,
//! this pass resolves all type parameters at macro-expansion time by:
//!
//! 1. Collecting generic function templates
//! 2. Discovering concrete instantiation sites (via turbofish syntax)
//! 3. Generating monomorphized copies with mangled names
//! 4. Rewriting call sites to use the mangled names
//!
//! For same-module generics, all type params are resolved at macro time.
//! For cross-module generics (turbofish calls to functions from imported
//! modules), the defining module exports `macro_rules!` macros that produce
//! monomorphized WGSL via `concat!`, and the consuming module invokes them.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use proc_macro2::Span;
use syn::Ident;
use wgsl_rs_ir::{ConstArg, ConstValue, mangle};

use crate::{
    parse::{
        Block, Expr, FnPath, GenericArg, Item, ItemFn, ItemImpl, ItemMod, ItemStruct, Lit,
        ReturnType, ScalarType, Stmt, Type, UnOp,
    },
    parse_visitor::{self, ParseVisitorMut},
};

/// A cross-module template instantiation that needs to be included in the
/// consuming module's `WGSL_SOURCE`.
#[derive(Clone)]
pub struct CrossModuleInstantiation {
    /// Candidate imported modules that may contain the template.
    pub import_paths: Vec<syn::Path>,
    /// The generic function name.
    pub fn_name: String,
    /// Identifier-safe mangled type argument names, used for function name
    /// mangling and deduplication keys (e.g. `"array_f32_4"`,
    /// `"ptr_function_f32"`).
    pub mangled_type_args: Vec<String>,
    /// The original parse-side type arguments. These are converted to IR
    /// at emission time and shipped as a `fn() -> Vec<ir::Type>`
    /// constructor on the [`crate::Source`] so runtime substitution can
    /// produce a concrete shader source.
    pub type_args: Vec<Type>,
    /// Identifier-safe mangled const argument names (e.g. `["4"]`,
    /// `["true"]`).
    pub mangled_const_args: Vec<String>,
    /// The original parse-side const arguments. These are shipped as a
    /// `fn() -> Vec<ConstValue>` constructor on the [`crate::Source`] for
    /// runtime const substitution.
    pub const_args: Vec<ConstValue>,
}

/// Result of the monomorphization pass.
pub struct MonoResult {
    /// Cross-module template instantiations that need macro invocations in
    /// the consuming source's `WGSL_SOURCE`.
    pub cross_module_instantiations: Vec<CrossModuleInstantiation>,
    /// Template macros to generate for generic functions defined in this
    /// module.
    pub template_macros: Vec<TemplateMacro>,
    /// Names this module's macro-time monomorphizer emitted, each with
    /// the template that produced it. Emitted into
    /// `Source::compiled_instances` so runtime assembly can tell the
    /// legitimate "already compiled here" instantiation dedup from a
    /// coincidental name collision with an unrelated item (wgsl-rs#5).
    pub compiled_instances: Vec<(String, String)>,
}

/// Information needed to emit a generic template's IR constructor.
///
/// The `items` carry parse-side AST with [`Type::TypeParam`] still
/// present — substitution happens at runtime via
/// `wgsl_rs_ir::substitute_items` after parse → IR conversion.
pub struct TemplateMacro {
    /// The generic function or struct name.
    pub fn_name: String,
    /// Type parameter names (e.g., `["M", "L", "N"]`).
    pub type_param_names: Vec<String>,
    /// `const` parameter names (e.g., `["N"]` for `const N: u32`).
    pub const_param_names: Vec<String>,
    /// The template's items, with `Type::TypeParam` nodes still in place.
    /// Converted to IR at emission time. For function templates this is
    /// a single `Item::Fn`; for struct templates it's a `Item::Struct`
    /// followed by all the rewritten impl methods/consts.
    pub items: Vec<Item>,
    /// Transitive calls to other generic functions within this template.
    pub dependencies: Vec<TemplateDep>,
    /// Calls to generic method templates inside this shipped template's
    /// body whose method-level args map onto this template's params
    /// (wgslrs-17.6). The runtime instantiator ships the method templates
    /// these reference and instantiates them alongside this template.
    pub method_dependencies: Vec<MethodTemplateDep>,
}

/// A dependency from one template to another generic function.
pub struct TemplateDep {
    /// Name of the callee generic function.
    pub callee: String,
    /// Maps each of the callee's type params to one of the caller's type
    /// params, by index.
    pub type_param_mapping: Vec<usize>,
}

// ===== Template-shipping normalization =====
//
// Inside a shipped struct-template impl block, a call like
// `Id::<T>::method(...)` (turbofish naming the template's own struct
// with its own type params, the identity application) renders broken at
// instantiation time: the runtime rename rewrites the path base
// (`Id` → `Id_f32`) but the surviving turbofish `type_args` render as a
// suffix (`_1Id_f32_new_f32`). Clearing the identity application turns
// the call into the same form a `Self::method(...)` call resolves to —
// the rename produces the correct mangled name with no suffix.
// Non-identity applications (concrete args, reordered/partial params,
// const args) are left untouched; resolving those from inside template
// bodies is a known limitation.

struct NormalizeOwnStructCallsVisitor<'a> {
    base: &'a str,
    params: &'a [Ident],
}

impl ParseVisitorMut for NormalizeOwnStructCallsVisitor<'_> {
    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        if let Expr::FnCall {
            path:
                FnPath::TypeMethod {
                    ty,
                    qself_ty,
                    struct_args,
                    ..
                },
            ..
        } = expr
            && qself_ty.is_none()
            && ty == self.base
            // The identity application: the struct segment's arguments
            // are the template's own type params, in declaration order.
            // A const slot never matches (its kind differs from a
            // `TypeParam`), so const args fall through untouched.
            && struct_args.len() == self.params.len()
            && struct_args.iter().zip(self.params.iter()).all(|(arg, p)| {
                matches!(arg,
                    GenericArg::Type(Type::TypeParam { ident }) if ident == p)
            })
        {
            struct_args.clear();
        }
        parse_visitor::walk_expr(self, expr)
    }
}

/// Clear identity turbofish on calls to `base`'s own methods throughout
/// an item (see [`NormalizeOwnStructCallsVisitor`]). The `params` are
/// the struct template's type parameters, in declaration order.
fn normalize_own_struct_calls(item: &mut Item, base: &str, params: &[Ident]) {
    let mut v = NormalizeOwnStructCallsVisitor { base, params };
    let _ = v.visit_item(item);
}

/// Run the monomorphization pass on a parsed module.
///
/// Returns information about cross-module instantiations and template macros
/// that need to be generated.
pub fn run(module: &mut ItemMod) -> Result<MonoResult, crate::parse::Error> {
    let mut ctx = MonoCtx::new(module)?;

    // Generate template macros for generic functions defined in this module
    let template_macros = ctx.generate_template_macros(module)?;

    // Run same-module monomorphization if there are any generic templates.
    // This must also count the impl templates: a module whose only generics
    // are impl blocks (`impl<T> Trait for [T; 4]` with concrete callers)
    // needs the pipeline just as much — without it, the generic impl is
    // rendered raw with `__TP{N}__` placeholders and the instantiations
    // its call sites reference are never generated.
    let has_templates = !ctx.templates.is_empty()
        || !ctx.struct_templates.is_empty()
        || !ctx.array_impl_templates.is_empty()
        || !ctx.impl_templates.is_empty()
        || !ctx.method_templates.is_empty();
    if has_templates {
        ctx.discover_instantiations(module)?;
        ctx.process_queue()?;
        ctx.apply(module)?;
    }

    // Resolve cross-module turbofish calls (rewrites call sites and collects
    // instantiation info). This must run before the missing-turbofish check
    // because it clears type_args on cross-module calls.
    let cross_module_instantiations = collect_cross_module_instantiations(
        module,
        &ctx.templates,
        &ctx.struct_templates,
        &ctx.method_templates,
        &ctx.impl_templates,
        &ctx.reserved_names,
    )?;

    // Check for any remaining unresolved turbofish calls (missing turbofish
    // on calls to local generic functions). The visitor takes `&mut` for
    // uniformity but doesn't actually mutate anything.
    for item in &mut module.content {
        check_unresolved_generic_calls(
            item,
            &ctx.templates,
            &ctx.struct_templates,
            &ctx.method_templates,
        )?;
    }

    // Template bodies were removed from `module.content` by `apply`, so
    // they escaped the check above — but a bare call inside a template
    // body still renders un-mangled at instantiation time, so it must be
    // just as loud (wgsl-rs#237). The originals are checked, where a
    // `Self::method()` call inside a generic impl keeps its `Self` base
    // and is exempt (it resolves through the struct template's own
    // rename).
    for template in ctx.templates.values() {
        check_unresolved_generic_calls(
            &mut Item::Fn(Box::new(template.clone())),
            &ctx.templates,
            &ctx.struct_templates,
            &ctx.method_templates,
        )?;
    }
    for impl_blocks in ctx.impl_templates.values() {
        for impl_block in impl_blocks {
            check_unresolved_generic_calls(
                &mut Item::Impl(impl_block.clone()),
                &ctx.templates,
                &ctx.struct_templates,
                &ctx.method_templates,
            )?;
        }
    }
    // Method template bodies get the same treatment: they were stripped
    // from the module by `apply`, and a bare call inside them renders
    // un-mangled in every eventual instantiation.
    for method_template in ctx.method_templates.values() {
        check_unresolved_generic_calls(
            &mut Item::Fn(Box::new(method_template.clone())),
            &ctx.templates,
            &ctx.struct_templates,
            &ctx.method_templates,
        )?;
    }

    Ok(MonoResult {
        cross_module_instantiations,
        template_macros,
        compiled_instances: ctx.compiled_instances,
    })
}

/// Maximum number of monomorphized instances to prevent runaway expansion.
const MAX_INSTANTIATIONS: usize = 1024;

/// Identity key for deduplicating instantiations.
/// `Span` is deliberately excluded since it has no `Eq`/`Ord`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct InstKey {
    fn_name: String,
    type_args: Vec<TypeKey>,
    /// Concrete const generic arguments (e.g. `[4]` for `foo::<4>`,
    /// `[ConstValue::Bool(true)]` for `flag::<true>`). Included in the
    /// key so `foo::<4>` and `foo::<8>` dedup separately.
    const_args: Vec<ConstValue>,
}

/// A hashable/orderable representation of a concrete type, for use in dedup
/// keys.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum TypeKey {
    Scalar(String),
    Vector(u8, Box<TypeKey>),
    Matrix(u8, u8),
    Array(Box<TypeKey>, String),
    RuntimeArray(Box<TypeKey>),
    Atomic(Box<TypeKey>),
    Struct(String),
    Sampler,
    SamplerComparison,
    Texture(String),
    TextureDepth(String),
    TextureStorage(String, String, String),
    Ptr(String, Box<TypeKey>),
    /// Should not appear in a fully resolved key.
    TypeParam(String),
}

/// A request to instantiate a generic function with specific types.
struct InstRequest {
    key: InstKey,
    /// Span of the call site, for error diagnostics.
    span: Span,
    /// The actual `Type` values to substitute (parallel to key.type_args).
    concrete_types: Vec<Type>,
    /// The actual const values to substitute (parallel to
    /// key.const_args).
    concrete_consts: Vec<ConstValue>,
}

struct MonoCtx {
    /// Generic function templates, keyed by original function name.
    templates: BTreeMap<String, ItemFn>,
    /// Generic struct templates, keyed by struct name.
    struct_templates: BTreeMap<String, ItemStruct>,
    /// Generic impl blocks for generic structs, keyed by struct name.
    /// A single struct can have multiple impl blocks (inherent + trait impls).
    impl_templates: BTreeMap<String, Vec<ItemImpl>>,
    /// Generic impl blocks for array types, keyed by the array length string
    /// (e.g. `"4"` for `impl<T> Zeroable for [T; 4]`). The type param(s) in
    /// the impl block are substituted with the concrete element type when a
    /// concrete array of the matching length is encountered.
    array_impl_templates: BTreeMap<String, Vec<ItemImpl>>,
    /// Set of (mangled array self type, impl template identity) pairs that
    /// have already been instantiated, to avoid duplicate generation and
    /// detect collisions. Keyed by the mangled concrete array self type.
    array_impl_seen: BTreeSet<String>,
    /// Method-level generic templates inside concrete impl blocks, keyed by
    /// `(mangled self type, method name)`. Collected during partitioning;
    /// `apply` strips them from the module output and method monomorphization
    /// instantiates them at turbofish call sites.
    method_templates: BTreeMap<(String, String), ItemFn>,
    /// Queue of function instantiations to process.
    queue: VecDeque<InstRequest>,
    /// Queue of struct instantiations to process.
    struct_queue: VecDeque<StructInstRequest>,
    /// Set of already-processed or enqueued function keys.
    seen: BTreeSet<InstKey>,
    /// Set of already-processed or enqueued struct keys.
    struct_seen: BTreeSet<InstKey>,
    /// Queue of generic-method instantiations to process.
    method_queue: VecDeque<MethodInstRequest>,
    /// Set of already-processed or enqueued generic-method keys.
    method_seen: BTreeSet<InstKey>,
    /// Generated concrete items (functions and structs) to insert into the
    /// module.
    generated: Vec<Item>,
    /// Reserved function names (from non-generic items) for collision
    /// detection.
    reserved_names: BTreeSet<String>,
    /// Names emitted by this pass, each `(emitted_name, template_name)`,
    /// recorded as `MonoResult::compiled_instances` (wgsl-rs#5).
    compiled_instances: Vec<(String, String)>,
}

/// A request to instantiate a generic struct with specific types.
struct StructInstRequest {
    key: InstKey,
    /// Span of the usage site, for error diagnostics.
    span: Span,
    /// The actual `Type` values to substitute (parallel to key.type_args).
    concrete_types: Vec<Type>,
    /// The actual const values to substitute (parallel to
    /// key.const_args).
    concrete_consts: Vec<ConstValue>,
}

/// Where a generic-method instantiation's template comes from.
enum MethodSource {
    /// A method template collected from a concrete impl block (or spawned
    /// from a generic impl at struct-instantiation time), keyed by
    /// `(mangled self type, method name)` in [`MonoCtx::method_templates`].
    Concrete {
        /// The mangled self type the template is keyed under.
        key_self: String,
    },
    /// A method with its own generics inside a generic impl template, keyed
    /// by the struct it belongs to. The struct-level substitution (impl
    /// params, `Self`, impl consts) is applied together with the method's
    /// own arguments at instantiation time.
    ViaStruct {
        struct_name: String,
        struct_type_args: Vec<Type>,
        struct_const_args: Vec<ConstValue>,
    },
}

/// A request to instantiate a generic method with concrete types.
struct MethodInstRequest {
    span: Span,
    source: MethodSource,
    method: String,
    /// The method's own type arguments (the method-segment turbofish).
    method_type_args: Vec<Type>,
    /// The method's own const arguments.
    method_const_args: Vec<ConstValue>,
}

impl MonoCtx {
    /// Partition module items into templates and concrete items, collecting
    /// reserved names.
    fn new(module: &ItemMod) -> Result<Self, crate::parse::Error> {
        let mut templates = BTreeMap::new();
        let mut struct_templates = BTreeMap::new();
        let mut impl_templates: BTreeMap<String, Vec<ItemImpl>> = BTreeMap::new();
        let mut array_impl_templates: BTreeMap<String, Vec<ItemImpl>> = BTreeMap::new();
        let array_impl_seen: BTreeSet<String> = BTreeSet::new();
        let mut method_templates: BTreeMap<(String, String), ItemFn> = BTreeMap::new();
        let mut reserved_names = BTreeSet::new();

        for item in &module.content {
            match item {
                Item::Fn(f) => {
                    // Generic entry points (`#[vertex]`, `#[fragment]`,
                    // `#[compute]`) are not template-instantiated within the
                    // module. They remain in the WGSL source with
                    // `__TP{name}__` placeholders, and the module-level
                    // template machinery substitutes them at instantiation
                    // time via `Module::instantiate`.
                    let is_generic_entry_point = (!f.type_params.is_empty()
                        || !f.const_params.is_empty())
                        && !matches!(f.fn_attrs, crate::parse::FnAttrs::None);
                    let is_template = (!f.type_params.is_empty() || !f.const_params.is_empty())
                        && !is_generic_entry_point;
                    if is_template {
                        templates.insert(f.ident.to_string(), f.as_ref().clone());
                    } else {
                        reserved_names.insert(f.ident.to_string());
                    }
                }
                Item::Struct(s) => {
                    if s.type_params.is_empty() && s.const_params.is_empty() {
                        reserved_names.insert(s.ident.to_string());
                    } else {
                        struct_templates.insert(s.ident.to_string(), s.clone());
                    }
                }
                Item::Impl(impl_item) => {
                    if !impl_item.type_params.is_empty() || !impl_item.const_params.is_empty() {
                        // Generic impl block. Route to the appropriate template
                        // store based on the self type:
                        // - `impl<T> Pair<T>` → `impl_templates["Pair"]`
                        // - `impl<T> Zeroable for [T; 4]` → `array_impl_templates["4"]`
                        match &impl_item.self_ty {
                            Type::Array { elem, len, .. } => {
                                // Only accept the simple `impl<T> ... for [T; N]`
                                // pattern where the element is exactly a
                                // `TypeParam` matching the first type param of
                                // the impl. This prevents incorrect instantiation
                                // of impls like `impl<T> ... for [[T; 2]; 4]` or
                                // `impl<T> ... for [Wrapper<T>; 4]`.
                                let first_param =
                                    impl_item.type_params.first().map(|tp| tp.to_string());
                                let is_simple_array_impl = match &first_param {
                                    Some(param_name) => {
                                        #[allow(clippy::cmp_owned)]
                                        let matches = matches!(
                                            elem.as_ref(),
                                            Type::TypeParam { ident }
                                                if *param_name == ident.to_string()
                                        );
                                        matches
                                    }
                                    None => false,
                                };
                                if !is_simple_array_impl {
                                    return Err(crate::parse::Error::unsupported(
                                        proc_macro2::Span::call_site(),
                                        "generic impl blocks on arrays require the array element \
                                         to be exactly the first type parameter (e.g. impl<T> ... \
                                         for [T; N])",
                                    ));
                                }
                                let len_str = len_to_string(len);
                                array_impl_templates
                                    .entry(len_str)
                                    .or_default()
                                    .push(impl_item.clone());
                            }
                            _ => {
                                let key = self_ty_base_ident_string(&impl_item.self_ty)
                                    .ok_or_else(|| {
                                        crate::parse::Error::unsupported(
                                            proc_macro2::Span::call_site(),
                                            "generic impl blocks require a struct or array self \
                                             type",
                                        )
                                    })?;
                                impl_templates
                                    .entry(key)
                                    .or_default()
                                    .push(impl_item.clone());
                            }
                        }
                    } else {
                        // Concrete impl block — register reserved names
                        // using the mangled self type (e.g. `Light`,
                        // `array_u32_4` for `[u32; 4]`).
                        let self_ty_mangled = mangle_type(&impl_item.self_ty)?;
                        // Method-level generics inside a concrete impl block
                        // are method templates: collect them under
                        // (self type, method). They neither reserve their
                        // bare mangled name nor render into the module
                        // output (apply strips them).
                        for ii in &impl_item.items {
                            if let crate::parse::ImplItem::Fn(f) = ii
                                && (!f.type_params.is_empty() || !f.const_params.is_empty())
                            {
                                let key = (self_ty_mangled.clone(), f.ident.to_string());
                                if method_templates.insert(key, f.as_ref().clone()).is_some() {
                                    return Err(crate::parse::Error::unsupported(
                                        f.ident.span(),
                                        format!(
                                            "duplicate generic method '{}': another impl block \
                                             already defines a generic method with this name",
                                            f.ident
                                        ),
                                    ));
                                }
                            }
                        }
                        for ii in &impl_item.items {
                            match ii {
                                crate::parse::ImplItem::Fn(f) => {
                                    if !f.type_params.is_empty() || !f.const_params.is_empty() {
                                        // Method template — collected above,
                                        // no reserved name under the bare
                                        // mangled form.
                                        continue;
                                    }
                                    let mangled = mangle(&[&self_ty_mangled, &f.ident.to_string()]);
                                    if !reserved_names.insert(mangled.clone()) {
                                        return Err(crate::parse::Error::unsupported(
                                            f.ident.span(),
                                            format!(
                                                "duplicate impl method '{mangled}': another impl \
                                                 block already defines a method with this name"
                                            ),
                                        ));
                                    }
                                }
                                crate::parse::ImplItem::Const(c) => {
                                    let mangled = mangle(&[&self_ty_mangled, &c.ident.to_string()]);
                                    if !reserved_names.insert(mangled.clone()) {
                                        return Err(crate::parse::Error::unsupported(
                                            c.ident.span(),
                                            format!(
                                                "duplicate impl constant '{mangled}': another \
                                                 impl block already defines a constant with this \
                                                 name"
                                            ),
                                        ));
                                    }
                                }
                                crate::parse::ImplItem::Type(_) => {
                                    // Associated type aliases don't need name
                                    // reservation here — they're emitted as
                                    // WGSL
                                    // aliases during rendering.
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(MonoCtx {
            templates,
            struct_templates,
            impl_templates,
            array_impl_templates,
            array_impl_seen,
            queue: VecDeque::new(),
            struct_queue: VecDeque::new(),
            seen: BTreeSet::new(),
            struct_seen: BTreeSet::new(),
            method_queue: VecDeque::new(),
            method_seen: BTreeSet::new(),
            generated: Vec::new(),
            reserved_names,
            method_templates,
            compiled_instances: Vec::new(),
        })
    }

    /// Generate template macros for generic functions and structs defined in
    /// this module.
    ///
    /// For each generic function or struct, produces a `TemplateMacro`
    /// holding the parse-side AST items with `Type::TypeParam` nodes still
    /// in place. At cross-module instantiation time these items are
    /// converted to IR and the type params are replaced with concrete types
    /// via `wgsl_rs_ir::substitute_items`.
    fn generate_template_macros(
        &mut self,
        _module: &ItemMod,
    ) -> Result<Vec<TemplateMacro>, crate::parse::Error> {
        let mut macros = Vec::new();

        // --- Generic struct templates ---
        let struct_templates: Vec<ItemStruct> = self.struct_templates.values().cloned().collect();
        for template in &struct_templates {
            // Clone the struct template; clear `type_params` so it parses
            // as a concrete struct definition. The `Type::TypeParam`
            // nodes inside field types remain in place — runtime
            // substitution will replace them.
            let mut struct_clone = template.clone();
            struct_clone.type_params.clear();
            struct_clone.const_params.clear();

            let mut items: Vec<Item> = vec![Item::Struct(struct_clone)];

            // Add all impl-block items, with un-mangled method names.
            // Runtime renaming will produce e.g. `Pair_f32_sum` from
            // `Pair_sum`.
            let original_name = template.ident.to_string();
            let template_const_names: Vec<String> = template
                .const_params
                .iter()
                .map(|id| id.to_string())
                .collect();
            let mut impl_method_deps: Vec<MethodTemplateDep> = Vec::new();
            let mut impl_method_deps_seen: BTreeSet<(String, Vec<MethodArgSlot>)> = BTreeSet::new();
            if let Some(impl_blocks) = self.impl_templates.get(&original_name).cloned() {
                for impl_block in impl_blocks {
                    let mut impl_clone = impl_block.clone();
                    impl_clone.type_params.clear();
                    impl_clone.const_params.clear();
                    // Methods with their own generics instantiate at macro
                    // time in their defining module (`instantiate_method`);
                    // the runtime template instantiator cannot produce
                    // them, so they are excluded from shipped template
                    // items. A cross-module consumer needing such a method
                    // fails loudly at WGSL assembly with an unresolved
                    // identifier.
                    impl_clone.items.retain(|ii| match ii {
                        crate::parse::ImplItem::Fn(f) => {
                            f.type_params.is_empty() && f.const_params.is_empty()
                        }
                        _ => true,
                    });
                    // Resolve `Self` to the template's base ident so the
                    // runtime rename pass (which mangles `Id` → `Id_f32`
                    // in lockstep with the struct definition) also
                    // resolves every `Self` position in the impl items
                    // (wgsl-rs#236). Without this, `Self` renders
                    // literally in instantiated method signatures, const
                    // types, and `Self::method()` call sites.
                    impl_clone.resolve_self_for_template(&template.ident);
                    let mut impl_item = Item::Impl(impl_clone);
                    // Clear identity turbofish (`Id::<T>::method(...)`)
                    // on calls to the template's own struct: the runtime
                    // rename resolves the base ident, and the leftover
                    // turbofish args would otherwise render as a bogus
                    // `_f32` suffix on the mangled name.
                    normalize_own_struct_calls(
                        &mut impl_item,
                        &original_name,
                        &template.type_params,
                    );
                    // Resolve concrete method-turbofish call sites in the
                    // shipped body and fence symbolic ones.
                    let enclosing_params: Vec<String> = template
                        .type_params
                        .iter()
                        .map(|id| id.to_string())
                        .collect();
                    self.prepare_shipped_template_item(
                        &mut impl_item,
                        &enclosing_params,
                        &template_const_names,
                        &mut impl_method_deps,
                        &mut impl_method_deps_seen,
                    )?;
                    items.push(impl_item);
                }
            }

            let type_param_names: Vec<String> = template
                .type_params
                .iter()
                .map(|id| id.to_string())
                .collect();
            let const_param_names: Vec<String> = template
                .const_params
                .iter()
                .map(|id| id.to_string())
                .collect();

            // TODO: compute dependencies for struct templates (nested
            // generic struct or function references). For now, empty.
            let dependencies = vec![];

            macros.push(TemplateMacro {
                fn_name: original_name,
                type_param_names,
                const_param_names,
                items,
                dependencies,
                method_dependencies: impl_method_deps,
            });
        }

        // --- Generic function templates ---
        let fn_templates: Vec<ItemFn> = self.templates.values().cloned().collect();
        for template in &fn_templates {
            // Clone and clear `type_params` and `const_params` so the IR
            // conversion sees a concrete-looking function. `Type::TypeParam`
            // and `Expr::Ident` (const-param references) stay in place;
            // runtime substitution + renaming handle the rest.
            let mut fn_clone = template.clone();
            fn_clone.type_params.clear();
            fn_clone.const_params.clear();

            let type_param_names: Vec<String> = template
                .type_params
                .iter()
                .map(|id| id.to_string())
                .collect();
            let const_param_names: Vec<String> = template
                .const_params
                .iter()
                .map(|id| id.to_string())
                .collect();

            // Compute transitive dependencies by scanning the original
            // (pre-substitution) template body for turbofish calls to
            // other generic functions.
            let dependencies = {
                let templates_ref = &self.templates;
                collect_template_dependencies(&template.block, templates_ref, &type_param_names)?
            };

            // Resolve concrete method-turbofish call sites in the shipped
            // body (instantiating that method eagerly at macro time),
            // record runtime-mappable symbolic ones, and fence the rest.
            let mut method_deps: Vec<MethodTemplateDep> = Vec::new();
            let mut method_deps_seen: BTreeSet<(String, Vec<MethodArgSlot>)> = BTreeSet::new();
            let mut fn_item = Item::Fn(Box::new(fn_clone));
            self.prepare_shipped_template_item(
                &mut fn_item,
                &type_param_names,
                &const_param_names,
                &mut method_deps,
                &mut method_deps_seen,
            )?;

            macros.push(TemplateMacro {
                fn_name: template.ident.to_string(),
                type_param_names,
                const_param_names,
                items: vec![fn_item],
                dependencies,
                method_dependencies: method_deps,
            });
        }

        // --- Generic method templates (shipped for the runtime) ---
        //
        // Method-level generic templates collected from concrete impl
        // blocks ship as top-level resolvable templates keyed
        // `mangle([self_base, method])` so the runtime instantiator can
        // resolve them from method dependencies (wgslrs-17.6). Their
        // `fn_name` is the shipped key, never rendered as a WGSL fn.
        //
        // A shipped method template carrying const parameters is
        // macro-time-only payload: the dep-recording fences reject const
        // arguments on dep calls and const-generic dep targets (see the
        // `ScanDepsVisitor` fences), so a const-param'd template can
        // never be the runtime target of a `MethodDependency` — it is
        // instantiated solely through its module's macro-time
        // monomorphization. Shipping keeps the const params so the
        // macro-time path stays byte-identical with every other
        // template.
        let method_templates: Vec<((String, String), ItemFn)> =
            self.method_templates.clone().into_iter().collect();
        for ((self_key, method), method_template) in method_templates {
            let shipped_name = mangle(&[&self_key, &method]);
            let mut fn_clone = method_template;
            let type_param_names: Vec<String> = fn_clone
                .type_params
                .iter()
                .map(|id| id.to_string())
                .collect();
            let const_param_names: Vec<String> = fn_clone
                .const_params
                .iter()
                .map(|id| id.to_string())
                .collect();
            fn_clone.type_params.clear();
            fn_clone.const_params.clear();

            // Calls to generic fn templates inside the method body.
            let dependencies = {
                let templates_ref = &self.templates;
                collect_template_dependencies(&fn_clone.block, templates_ref, &type_param_names)?
            };

            // Concrete method calls instantiate eagerly; mappable symbolic
            // ones (relative to the method's own params) record deps.
            let mut method_deps: Vec<MethodTemplateDep> = Vec::new();
            let mut method_deps_seen: BTreeSet<(String, Vec<MethodArgSlot>)> = BTreeSet::new();
            let mut method_item = Item::Fn(Box::new(fn_clone));
            self.prepare_shipped_template_item(
                &mut method_item,
                &type_param_names,
                &const_param_names,
                &mut method_deps,
                &mut method_deps_seen,
            )?;

            macros.push(TemplateMacro {
                fn_name: shipped_name,
                type_param_names,
                const_param_names,
                items: vec![method_item],
                dependencies,
                method_dependencies: method_deps,
            });
        }

        Ok(macros)
    }

    /// Resolve concrete method-turbofish calls inside a shipped template
    /// item; record runtime-mappable ones (method args mapping
    /// positionally onto `enclosing_params`) as method dependencies; and
    /// fence every other symbolic shape.
    ///
    /// Shipping (the cross-module template machinery) happens at parse time
    /// with the template body as written, and MAPPABLE symbolic method
    /// calls are preserved for the runtime template instantiator
    /// (wgslrs-17.6): a call like `Counter::add::<T>(..)` inside a
    /// template body with `T` an enclosing parameter is recorded in
    /// `method_deps` (by [`ShipMethodRewrite`]) and left in the body. A
    /// concrete call like `Counter::add::<u32>(..)` is instantiated right
    /// now (the instantiation enters `generated`, so the assembled module
    /// contains it) and the call site is rewritten to the mangled
    /// instance name. Unmappable symbolic shapes stay fenced.
    fn prepare_shipped_template_item(
        &mut self,
        item: &mut Item,
        enclosing_params: &[String],
        enclosing_const_params: &[String],
        method_deps: &mut Vec<MethodTemplateDep>,
        method_deps_seen: &mut BTreeSet<(String, Vec<MethodArgSlot>)>,
    ) -> Result<(), crate::parse::Error> {
        // Enqueue concrete method-turbofish calls; routes through the same
        // discovery arm used for ordinary call sites.
        self.visit_item(item)?;
        // Rewrite the surviving (concrete) call sites to mangled instance
        // names, record mappable symbolic ones, and fence the rest.
        let mut ship = ShipMethodRewrite {
            struct_templates: &self.struct_templates,
            enclosing_params,
            enclosing_const_params,
            method_deps,
            method_deps_seen,
        };
        ship.visit_item(item)?;
        Ok(())
    }

    /// Walk all concrete items to find turbofish call sites and generic
    /// struct usages. The implementation drives [`ParseVisitorMut`] over
    /// the items that aren't themselves generic templates.
    ///
    /// `MonoCtx` itself implements `ParseVisitorMut` — `visit_expr` and
    /// `visit_type` enqueue any concrete generic instantiations they
    /// encounter; the structural recursion is handled by the default
    /// `walk_*` methods.
    fn discover_instantiations(&mut self, module: &mut ItemMod) -> Result<(), crate::parse::Error> {
        for item in &mut module.content {
            // Skip items that are themselves generic templates — those
            // get walked transitively when each instantiation is
            // monomorphized in `process_queue()`.
            let is_template = match item {
                Item::Fn(f) => !f.type_params.is_empty(),
                Item::Impl(i) => !i.type_params.is_empty(),
                Item::Struct(s) => !s.type_params.is_empty(),
                _ => false,
            };
            if is_template {
                continue;
            }
            self.visit_item(item)?;
        }
        Ok(())
    }

    /// Process both function and struct instantiation queues until empty.
    ///
    /// Struct instantiations may produce new function instantiations (from impl
    /// methods) and vice versa (a monomorphized function body may reference new
    /// generic struct types), so we drain both queues in a loop.
    fn process_queue(&mut self) -> Result<(), crate::parse::Error> {
        loop {
            let mut made_progress = false;

            // Process struct queue first (struct defs must come before
            // functions that use them).
            while let Some(request) = self.struct_queue.pop_front() {
                if self.generated.len()
                    + self.struct_queue.len()
                    + self.queue.len()
                    + self.method_queue.len()
                    > MAX_INSTANTIATIONS
                {
                    return Err(crate::parse::Error::unsupported(
                        request.span,
                        format!("exceeded maximum of {MAX_INSTANTIATIONS} generic instantiations"),
                    ));
                }
                self.instantiate_struct(request)?;
                made_progress = true;
            }

            // Process function queue
            while let Some(request) = self.queue.pop_front() {
                if self.generated.len()
                    + self.queue.len()
                    + self.struct_queue.len()
                    + self.method_queue.len()
                    > MAX_INSTANTIATIONS
                {
                    return Err(crate::parse::Error::unsupported(
                        request.span,
                        format!("exceeded maximum of {MAX_INSTANTIATIONS} generic instantiations"),
                    ));
                }
                self.instantiate(request)?;
                made_progress = true;
            }

            // Process method queue last per iteration: struct instantiations
            // spawn the method templates generic-impl methods need
            // (`MethodSource::Concrete` lookups), so those must exist before
            // method requests are processed.
            while let Some(request) = self.method_queue.pop_front() {
                if self.generated.len()
                    + self.queue.len()
                    + self.method_queue.len()
                    + self.struct_queue.len()
                    > MAX_INSTANTIATIONS
                {
                    return Err(crate::parse::Error::unsupported(
                        request.span,
                        format!("exceeded maximum of {MAX_INSTANTIATIONS} generic instantiations"),
                    ));
                }
                self.instantiate_method(request)?;
                made_progress = true;
            }

            if !made_progress {
                break;
            }
        }
        Ok(())
    }

    /// Instantiate a single generic function with concrete types.
    fn instantiate(&mut self, request: InstRequest) -> Result<(), crate::parse::Error> {
        let template = self.templates[&request.key.fn_name].clone();
        let mangled_name = mangle_name(
            &request.key.fn_name,
            &merge_generic_args(&request.concrete_types, &request.concrete_consts),
        )?;

        // Check for name collisions
        if self.reserved_names.contains(&mangled_name) {
            return Err(crate::parse::Error::unsupported(
                request.span,
                format!(
                    "generated monomorphized name '{mangled_name}' collides with an existing \
                     function"
                ),
            ));
        }
        self.reserved_names.insert(mangled_name.clone());

        // Build substitution maps: type_param_name -> concrete Type,
        // const_param_name -> concrete i64.
        let subst: BTreeMap<String, Type> = template
            .type_params
            .iter()
            .zip(request.concrete_types.iter())
            .map(|(param, ty)| (param.to_string(), ty.clone()))
            .collect();
        let consts: BTreeMap<String, ConstValue> = template
            .const_params
            .iter()
            .zip(request.concrete_consts.iter())
            .map(|(param, n)| (param.to_string(), *n))
            .collect();

        // Clone and substitute
        let mut mono_fn = template.clone();
        mono_fn.type_params.clear();
        mono_fn.const_params.clear();
        mono_fn.ident = Ident::new(&mangled_name, template.ident.span());

        // Substitute types in inputs
        for pair in mono_fn.inputs.iter_mut() {
            substitute_type(&mut pair.ty, &subst, &consts);
        }

        // Substitute in return type
        if let ReturnType::Type { ty, .. } = &mut mono_fn.return_type {
            substitute_type(ty, &subst, &consts);
        }

        // Substitute in block (types and call sites)
        substitute_block(&mut mono_fn.block, &subst, &consts);

        // Discover any new instantiations from the monomorphized body.
        self.visit_fn(&mut mono_fn)?;

        self.generated.push(Item::Fn(Box::new(mono_fn)));
        // Provenance for the runtime dedup (wgsl-rs#5): this item is the
        // compiled instantiation of the fn template with the request's
        // args.
        self.compiled_instances
            .push((mangled_name, request.key.fn_name));
        Ok(())
    }

    /// Instantiate a generic method template with concrete types.
    ///
    /// Two sources feed this queue: method templates collected from concrete
    /// impl blocks (or spawned from generic impls at struct-instantiation
    /// time), keyed by `(mangled self type, method name)` in
    /// [`MonoCtx::method_templates`] ([`MethodSource::Concrete`]), and
    /// methods with their own generics still inside generic impl templates,
    /// keyed by their struct ([`MethodSource::ViaStruct`]). The emitted WGSL
    /// function is named `mangle([self_type, method, arg_mangles...])`,
    /// matching the name [`RewriteNamesVisitor`] writes at rewritten call
    /// sites.
    fn instantiate_method(
        &mut self,
        request: MethodInstRequest,
    ) -> Result<(), crate::parse::Error> {
        let (template, mangled_self, struct_subst, struct_consts) = match &request.source {
            MethodSource::Concrete { key_self } => {
                let template = self
                    .method_templates
                    .get(&(key_self.clone(), request.method.clone()))
                    .cloned()
                    .ok_or_else(|| {
                        crate::parse::Error::unsupported(
                            request.span,
                            format!(
                                "no generic method '{}::{}' is registered in this module",
                                key_self, request.method
                            ),
                        )
                    })?;
                // Concrete-impl method templates carry no impl-level
                // substitution (and their `Self` was resolved at parse
                // time); instantiated-impl spawns had the struct-level part
                // applied when they were spawned.
                (template, key_self.clone(), BTreeMap::new(), BTreeMap::new())
            }
            MethodSource::ViaStruct {
                struct_name,
                struct_type_args,
                struct_const_args,
            } => {
                let mangled_self = mangle_name(
                    struct_name,
                    &merge_generic_args(struct_type_args, struct_const_args),
                )?;
                let (template, impl_type_params, impl_const_params) = {
                    let impl_blocks = self.impl_templates.get(struct_name).ok_or_else(|| {
                        crate::parse::Error::unsupported(
                            request.span,
                            format!("no impl templates are registered for '{struct_name}'"),
                        )
                    })?;
                    let mut candidates: Vec<(&ItemFn, Vec<Ident>, Vec<Ident>)> = Vec::new();
                    for block in impl_blocks {
                        for ii in &block.items {
                            if let crate::parse::ImplItem::Fn(f) = ii
                                && f.ident == request.method
                                && (!f.type_params.is_empty() || !f.const_params.is_empty())
                            {
                                candidates.push((
                                    f,
                                    block.type_params.clone(),
                                    block.const_params.clone(),
                                ));
                            }
                        }
                    }
                    match candidates.len() {
                        0 => {
                            return Err(crate::parse::Error::unsupported(
                                request.span,
                                format!(
                                    "no generic method '{}::{}' was found in the impl blocks of \
                                     '{}'",
                                    struct_name, request.method, struct_name
                                ),
                            ));
                        }
                        1 => {
                            let (f, tps, cps) =
                                candidates.pop().expect("candidates.len() == 1 was checked");
                            (f.clone(), tps, cps)
                        }
                        _ => {
                            return Err(crate::parse::Error::unsupported(
                                request.span,
                                format!(
                                    "multiple generic methods named '{}' across the impl blocks \
                                     of '{}': the instance '{}::{}' would be ambiguous",
                                    request.method, struct_name, mangled_self, request.method
                                ),
                            ));
                        }
                    }
                };
                let mut struct_subst: BTreeMap<String, Type> = impl_type_params
                    .iter()
                    .zip(struct_type_args.iter())
                    .map(|(param, ty)| (param.to_string(), ty.clone()))
                    .collect();
                // `Self` resolves to the struct instance, exactly as the
                // non-generic impl-method instantiation does.
                struct_subst.insert(
                    "Self".to_string(),
                    Type::Struct {
                        ident: Ident::new(&mangled_self, request.span),
                        generic_args: vec![],
                    },
                );
                let struct_consts: BTreeMap<String, ConstValue> = impl_const_params
                    .iter()
                    .zip(struct_const_args.iter())
                    .map(|(param, v)| (param.to_string(), *v))
                    .collect();
                (template, mangled_self, struct_subst, struct_consts)
            }
        };

        let full_name = mangle_method_name(
            &mangled_self,
            &request.method,
            &merge_generic_args(&request.method_type_args, &request.method_const_args),
        )?;

        // Check for name collisions
        if self.reserved_names.contains(&full_name) {
            return Err(crate::parse::Error::unsupported(
                request.span,
                format!(
                    "generated monomorphized method name '{full_name}' collides with an existing \
                     function"
                ),
            ));
        }
        self.reserved_names.insert(full_name.clone());

        // Substitution maps: struct level first, then the method's own
        // arguments. Method params and impl params are disjoint by parse.
        let mut subst = struct_subst;
        for (param, ty) in template
            .type_params
            .iter()
            .zip(request.method_type_args.iter())
        {
            subst.insert(param.to_string(), ty.clone());
        }
        let mut consts = struct_consts;
        for (param, value) in template
            .const_params
            .iter()
            .zip(request.method_const_args.iter())
        {
            consts.insert(param.to_string(), *value);
        }

        let mut mono_fn = template.clone();
        mono_fn.type_params.clear();
        mono_fn.const_params.clear();
        mono_fn.ident = Ident::new(&full_name, template.ident.span());

        for pair in mono_fn.inputs.iter_mut() {
            substitute_type(&mut pair.ty, &subst, &consts);
        }
        if let ReturnType::Type { ty, .. } = &mut mono_fn.return_type {
            substitute_type(ty, &subst, &consts);
        }
        substitute_block(&mut mono_fn.block, &subst, &consts);

        // Discover any new instantiations from the monomorphized body.
        self.visit_fn(&mut mono_fn)?;

        self.generated.push(Item::Fn(Box::new(mono_fn)));
        // Provenance (wgsl-rs#5): method instances record their mangled
        // self type — the struct instance whose template family the
        // method belongs to.
        self.compiled_instances.push((full_name, mangled_self));
        Ok(())
    }

    /// Instantiate a generic struct with concrete types, and also instantiate
    /// all associated impl block methods.
    fn instantiate_struct(
        &mut self,
        request: StructInstRequest,
    ) -> Result<(), crate::parse::Error> {
        let template = self.struct_templates[&request.key.fn_name].clone();
        let mangled_name = mangle_name(
            &request.key.fn_name,
            &merge_generic_args(&request.concrete_types, &request.concrete_consts),
        )?;

        // Check for name collisions
        if self.reserved_names.contains(&mangled_name) {
            return Err(crate::parse::Error::unsupported(
                request.span,
                format!(
                    "generated monomorphized struct name '{mangled_name}' collides with an \
                     existing item"
                ),
            ));
        }
        self.reserved_names.insert(mangled_name.clone());

        // Build substitution maps: type_param_name -> concrete Type,
        // const_param_name -> concrete i64.
        let subst: BTreeMap<String, Type> = template
            .type_params
            .iter()
            .zip(request.concrete_types.iter())
            .map(|(param, ty)| (param.to_string(), ty.clone()))
            .collect();
        let consts: BTreeMap<String, ConstValue> = template
            .const_params
            .iter()
            .zip(request.concrete_consts.iter())
            .map(|(param, n)| (param.to_string(), *n))
            .collect();

        // Clone and substitute fields
        let mut mono_struct = template.clone();
        mono_struct.type_params.clear();
        mono_struct.const_params.clear();
        mono_struct.ident = Ident::new(&mangled_name, template.ident.span());

        for pair in mono_struct.fields.named.iter_mut() {
            substitute_type(&mut pair.ty, &subst, &consts);
        }

        // Discover any new struct instantiations from monomorphized fields.
        for pair in mono_struct.fields.named.iter_mut() {
            self.visit_type(&mut pair.ty)?;
        }

        self.generated.push(Item::Struct(mono_struct));

        // Also instantiate all associated generic impl blocks
        let original_name = request.key.fn_name.clone();
        // Provenance (wgsl-rs#5): this struct instance (and every impl
        // member emitted below) is a compiled instantiation of this
        // struct template.
        self.compiled_instances
            .push((mangled_name.clone(), original_name.clone()));
        if let Some(impl_blocks) = self.impl_templates.get(&original_name).cloned() {
            for impl_template in &impl_blocks {
                // Build substitution maps for the impl block's params
                let mut impl_subst: BTreeMap<String, Type> = impl_template
                    .type_params
                    .iter()
                    .zip(request.concrete_types.iter())
                    .map(|(param, ty)| (param.to_string(), ty.clone()))
                    .collect();
                // Add `Self` → mangled struct name so `Self` in method
                // signatures and bodies is replaced during substitution.
                impl_subst.insert(
                    "Self".to_string(),
                    Type::Struct {
                        ident: Ident::new(&mangled_name, proc_macro2::Span::call_site()),
                        generic_args: vec![],
                    },
                );
                let impl_consts: BTreeMap<String, ConstValue> = impl_template
                    .const_params
                    .iter()
                    .zip(request.concrete_consts.iter())
                    .map(|(param, n)| (param.to_string(), *n))
                    .collect();

                // Pass 1: spawn method templates for methods with their own
                // generics, keyed by the *instance* self type. They are
                // instantiated lazily by method-turbofish call sites
                // (`instantiate_method`) and are not emitted here, so a
                // method that is never instantiated contributes no WGSL.
                // Spawning happens for every impl block BEFORE pass 2 so
                // sibling-method calls (`Self::other::<T>(..)`) discovered
                // during pass 2's `visit_fn` resolve against existing
                // templates.
                for ii in &impl_template.items {
                    if let crate::parse::ImplItem::Fn(f) = ii
                        && (!f.type_params.is_empty() || !f.const_params.is_empty())
                    {
                        let mut template = (**f).clone();
                        for pair in template.inputs.iter_mut() {
                            substitute_type(&mut pair.ty, &impl_subst, &impl_consts);
                        }
                        if let ReturnType::Type { ty, .. } = &mut template.return_type {
                            substitute_type(ty, &impl_subst, &impl_consts);
                        }
                        let self_rename = Some((original_name.clone(), mangled_name.clone()));
                        substitute_block_with_self(
                            &mut template.block,
                            &impl_subst,
                            &impl_consts,
                            self_rename.clone(),
                        );
                        let key = (mangled_name.clone(), f.ident.to_string());
                        if self.method_templates.insert(key, template).is_some() {
                            return Err(crate::parse::Error::unsupported(
                                f.ident.span(),
                                format!(
                                    "duplicate generic method '{}': the instantiations of '{}' \
                                     would collide",
                                    f.ident, mangled_name
                                ),
                            ));
                        }
                        // No visit_fn here: nested instantiations are
                        // discovered when the method template is itself
                        // instantiated, so uncalled methods generate nothing.
                    }
                }

                // Monomorphize each method and constant
                for ii in &impl_template.items {
                    match ii {
                        crate::parse::ImplItem::Fn(f) => {
                            // Methods with their own generics became method
                            // templates in pass 1 above: they instantiate on
                            // method-turbofish call sites and are never
                            // emitted as plain concrete methods here.
                            if !f.type_params.is_empty() || !f.const_params.is_empty() {
                                continue;
                            }
                            let method_mangled_name =
                                mangle(&[&mangled_name, &f.ident.to_string()]);

                            if self.reserved_names.contains(&method_mangled_name) {
                                return Err(crate::parse::Error::unsupported(
                                    f.ident.span(),
                                    format!(
                                        "generated monomorphized method name \
                                         '{method_mangled_name}' collides with an existing item"
                                    ),
                                ));
                            }
                            self.reserved_names.insert(method_mangled_name.clone());

                            let mut mono_fn = (**f).clone();
                            mono_fn.ident = Ident::new(&method_mangled_name, f.ident.span());

                            // Substitute types in inputs
                            for pair in mono_fn.inputs.iter_mut() {
                                substitute_type(&mut pair.ty, &impl_subst, &impl_consts);
                            }
                            // Substitute in return type
                            if let ReturnType::Type { ty, .. } = &mut mono_fn.return_type {
                                substitute_type(ty, &impl_subst, &impl_consts);
                            }
                            // Substitute in block
                            substitute_block_with_self(
                                &mut mono_fn.block,
                                &impl_subst,
                                &impl_consts,
                                Some((original_name.clone(), mangled_name.clone())),
                            );

                            // Discover any new instantiations from monomorphized body.
                            self.visit_fn(&mut mono_fn)?;

                            self.generated.push(Item::Fn(Box::new(mono_fn)));
                            self.compiled_instances
                                .push((method_mangled_name, original_name.clone()));
                        }
                        crate::parse::ImplItem::Const(c) => {
                            let const_mangled_name = mangle(&[&mangled_name, &c.ident.to_string()]);

                            let mut mono_const = (**c).clone();
                            mono_const.ident = Ident::new(&const_mangled_name, c.ident.span());
                            substitute_type(&mut mono_const.ty, &impl_subst, &impl_consts);
                            substitute_expr(&mut mono_const.expr, &impl_subst, &impl_consts);

                            self.generated.push(Item::Const(Box::new(mono_const)));
                        }
                        crate::parse::ImplItem::Type(t) => {
                            // Substitute type params in the associated type
                            // alias's type, then emit as a synthetic impl
                            // block containing a single `ImplItem::Type` so
                            // the IR renderer emits a module-scope WGSL
                            // `alias <MangledSelf>_<member> = <ty>;`.
                            let mut mono_ty = (*t.ty).clone();
                            substitute_type(&mut mono_ty, &impl_subst, &impl_consts);

                            let alias_item = crate::parse::ImplItem::Type(Box::new(
                                crate::parse::ItemTypeAlias {
                                    ident: t.ident.clone(),
                                    ty: Box::new(mono_ty),
                                },
                            ));
                            let alias_impl = crate::parse::ItemImpl {
                                type_params: Vec::new(),
                                const_params: Vec::new(),
                                _impl_token: <syn::Token![impl]>::default(),
                                self_ty: crate::parse::Type::Struct {
                                    ident: Ident::new(&mangled_name, t.ident.span()),
                                    generic_args: Vec::new(),
                                },
                                _brace_token: syn::token::Brace::default(),
                                items: vec![alias_item],
                                attrs: Vec::new(),
                            };
                            self.generated.push(Item::Impl(alias_impl));
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Instantiate a generic array impl block with a concrete element type.
    ///
    /// For `impl<T: Zeroable> Zeroable for [T; 4]` with `T = u32`, this
    /// monomorphizes each method by substituting `T` with `u32` and mangling
    /// the method name as `array_u32_4_{method}` (using the existing
    /// `mangle_type` for the concrete array self type).
    fn instantiate_array_impl(
        &mut self,
        impl_template: &ItemImpl,
        concrete_elem: Type,
    ) -> Result<(), crate::parse::Error> {
        // Build the concrete array type for name mangling.
        let concrete_array_ty = match &impl_template.self_ty {
            Type::Array {
                bracket_token,
                semi_token,
                len,
                ..
            } => Type::Array {
                bracket_token: *bracket_token,
                elem: Box::new(concrete_elem.clone()),
                semi_token: *semi_token,
                len: len.clone(),
            },
            _ => unreachable!("instantiate_array_impl called with non-array self type"),
        };
        let mangled_self = mangle_type(&concrete_array_ty)?;

        // Check if this concrete array self type has already been
        // instantiated for this impl block, to avoid duplicate generation
        // when the same concrete array type is encountered multiple times.
        // The key must identify the *impl block*, not just the self type:
        // several impls can target the same array type (e.g.
        // `impl<T> Zeroable for [T; 4]` and `impl<T> Valued for [T; 4]`),
        // and keying on `array_u32_4` alone silently dropped all but the
        // first. The impl's member names (methods, consts, assoc types)
        // serve as the per-impl identity — the trait path is discarded by
        // design (`ItemImpl`), and impls whose members all share a name
        // would collide in reserved-names mangling regardless.
        let mut members: Vec<String> = Vec::new();
        for ii in &impl_template.items {
            let ident = match ii {
                crate::parse::ImplItem::Fn(f) => f.ident.to_string(),
                crate::parse::ImplItem::Const(c) => c.ident.to_string(),
                crate::parse::ImplItem::Type(t) => t.ident.to_string(),
            };
            members.push(ident);
        }
        let members_str = members.join("+");
        let seen_key = mangle(&[&members_str, &mangled_self]);
        if !self.array_impl_seen.insert(seen_key) {
            return Ok(());
        }

        // Build substitution: type_param_name -> concrete element Type.
        // Generic array impls typically have a single type param `T` that
        // corresponds to the array element type. If the impl has multiple
        // type params, the first one is substituted with the element type.
        // (This covers the common `impl<T> ... for [T; N]` pattern. More
        // complex multi-param array impls would need additional matching
        // logic.)
        let mut subst: BTreeMap<String, Type> = impl_template
            .type_params
            .first()
            .map(|tp| (tp.to_string(), concrete_elem.clone()))
            .into_iter()
            .collect();
        // Add `Self` → concrete array type so `Self` in method bodies
        // is replaced during substitution.
        subst.insert("Self".to_string(), concrete_array_ty.clone());
        // Array impl templates with const params (e.g. `impl<T, const N:
        // usize> ... for [T; N]`) are not yet fully supported — the
        // concrete const value would need to flow from the usage site.
        // For now the consts map is empty; the
        // `generic_impl_const_generic_array` trybuild test covers this
        // gap (still compile_fail, see #133).
        let consts: BTreeMap<String, ConstValue> = BTreeMap::new();

        // Monomorphize each method and constant.
        for ii in &impl_template.items {
            match ii {
                crate::parse::ImplItem::Fn(f) => {
                    let method_mangled_name = mangle(&[&mangled_self, &f.ident.to_string()]);

                    // Error on true name collisions, consistent with
                    // `instantiate_struct`.
                    if self.reserved_names.contains(&method_mangled_name) {
                        return Err(crate::parse::Error::unsupported(
                            f.ident.span(),
                            format!(
                                "generated monomorphized method name '{method_mangled_name}' \
                                 collides with an existing item"
                            ),
                        ));
                    }
                    self.reserved_names.insert(method_mangled_name.clone());

                    let mut mono_fn = (**f).clone();
                    mono_fn.ident = Ident::new(&method_mangled_name, f.ident.span());

                    // Substitute types in inputs
                    for pair in mono_fn.inputs.iter_mut() {
                        substitute_type(&mut pair.ty, &subst, &consts);
                    }
                    // Substitute in return type
                    if let ReturnType::Type { ty, .. } = &mut mono_fn.return_type {
                        substitute_type(ty, &subst, &consts);
                    }
                    // Substitute in block
                    substitute_block(&mut mono_fn.block, &subst, &consts);

                    // Discover any new instantiations from monomorphized body.
                    self.visit_fn(&mut mono_fn)?;

                    self.generated.push(Item::Fn(Box::new(mono_fn)));
                    self.compiled_instances
                        .push((method_mangled_name.clone(), mangled_self.clone()));
                }
                crate::parse::ImplItem::Const(c) => {
                    let const_mangled_name = mangle(&[&mangled_self, &c.ident.to_string()]);

                    if self.reserved_names.contains(&const_mangled_name) {
                        return Err(crate::parse::Error::unsupported(
                            c.ident.span(),
                            format!(
                                "generated monomorphized const name '{const_mangled_name}' \
                                 collides with an existing item"
                            ),
                        ));
                    }
                    self.reserved_names.insert(const_mangled_name.clone());

                    let mut mono_const = (**c).clone();
                    mono_const.ident = Ident::new(&const_mangled_name, c.ident.span());
                    substitute_type(&mut mono_const.ty, &subst, &consts);
                    substitute_expr(&mut mono_const.expr, &subst, &consts);

                    self.generated.push(Item::Const(Box::new(mono_const)));
                }
                crate::parse::ImplItem::Type(t) => {
                    // Substitute type params in the associated type alias's
                    // type, then emit as a synthetic impl block containing
                    // a single `ImplItem::Type` so the IR renderer emits a
                    // module-scope WGSL
                    // `alias <MangledSelf>_<member> = <ty>;` (e.g.
                    // `alias _2array_u32_4_Array = array<u32, 4>;`),
                    // mirroring the struct-impl path in
                    // `instantiate_struct`. The self type is the concrete
                    // `Type::Array` (not a `Type::Struct` carrying the
                    // mangled name): `ir_convert::item_impl` already
                    // mangles concrete array self types, and the IR
                    // renderer mangles `Type::AssocType` references with
                    // the same components, so reference and alias agree.
                    let mut mono_ty = (*t.ty).clone();
                    substitute_type(&mut mono_ty, &subst, &consts);

                    let alias_item =
                        crate::parse::ImplItem::Type(Box::new(crate::parse::ItemTypeAlias {
                            ident: t.ident.clone(),
                            ty: Box::new(mono_ty),
                        }));
                    let alias_impl = crate::parse::ItemImpl {
                        type_params: Vec::new(),
                        const_params: Vec::new(),
                        _impl_token: <syn::Token![impl]>::default(),
                        self_ty: concrete_array_ty.clone(),
                        _brace_token: syn::token::Brace::default(),
                        items: vec![alias_item],
                        attrs: Vec::new(),
                    };
                    self.generated.push(Item::Impl(alias_impl));
                }
            }
        }

        Ok(())
    }

    /// Apply the results: remove generic templates, add monomorphized items,
    /// rewrite all types and call sites.
    fn apply(&self, module: &mut ItemMod) -> Result<(), crate::parse::Error> {
        // Remove generic template functions, structs, and impl blocks.
        // Generic entry points are kept (they aren't templates — they remain
        // in the module's IR with `Type::TypeParam` nodes for module-level
        // instantiation).
        module.content.retain(|item| match item {
            Item::Fn(f) => {
                // Mirror the template classification from `MonoCtx::new`:
                // a fn is a template when it has *type or const* params.
                // (This previously checked type params only, so const-only
                // template fns leaked into the output raw — with their
                // const params unresolved, e.g. `fn sum_n(arr:
                // array<u32, N>)`.)
                let is_generic_entry_point = (!f.type_params.is_empty()
                    || !f.const_params.is_empty())
                    && !matches!(f.fn_attrs, crate::parse::FnAttrs::None);
                let is_template = !f.type_params.is_empty() || !f.const_params.is_empty();
                !is_template || is_generic_entry_point
            }
            Item::Struct(s) => s.type_params.is_empty() && s.const_params.is_empty(),
            Item::Impl(i) => i.type_params.is_empty() && i.const_params.is_empty(),
            _ => true,
        });

        // Strip method-level generic templates from the concrete impl blocks
        // that remain. The impl block itself is concrete (its self type has
        // no parameters) — only the templated methods are removed, pending
        // instantiation at turbofish call sites.
        for item in &mut module.content {
            if let Item::Impl(impl_item) = item {
                impl_item.items.retain(|ii| match ii {
                    crate::parse::ImplItem::Fn(f) => {
                        f.type_params.is_empty() && f.const_params.is_empty()
                    }
                    _ => true,
                });
            }
        }

        // Add generated monomorphized items
        module.content.extend(self.generated.clone());

        // Rewrite all call sites and struct types in all items
        for item in &mut module.content {
            rewrite_names_in_item(
                item,
                &self.templates,
                &self.struct_templates,
                &self.reserved_names,
            );
        }

        Ok(())
    }
}

/// A dependency from one shipped template to a generic method template
/// (wgslrs-17.6): the call `Counter::add::<T>(x, y)` inside a shipped
/// template body records that instantiating the enclosing template also
/// needs an instantiation of the shipped `Counter_add` method template,
/// with the method's own type args mapped positionally onto the
/// enclosing template's params.
#[derive(Debug, Clone, PartialEq)]
pub struct MethodTemplateDep {
    /// The shipped method template's name: `mangle([self_base, method])`.
    pub template_name: String,
    /// The call site's self-type spelling as shipped (e.g. `Counter`).
    pub self_name: String,
    /// The method ident (e.g. `add`).
    pub method: String,
    /// For each call argument (in call order), which enclosing-template
    /// parameter it binds: a type slot binds the method template's own
    /// type param from the caller's concrete type, a const slot its own
    /// const param from the caller's const value. The runtime mirror
    /// ([`crate::MethodArgSlot`]) derives the chunk substitution and the
    /// instance name from these.
    pub arg_slots: Vec<MethodArgSlot>,
}

/// One method-dependency argument slot, the macro-side record of which
/// enclosing-template parameter a shipped method-turbofish call argument
/// references (mirror of the runtime's [`crate::MethodArgSlot`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MethodArgSlot {
    /// The argument references the enclosing template's type parameter
    /// at this index.
    CallerTypeParam(usize),
    /// The argument references the enclosing template's const parameter
    /// at this index (its consts-map key, e.g. `main_c0`).
    CallerConstParam(usize),
}

/// Rewrite concrete method-turbofish call sites inside shipped template
/// clones to their mangled instance names ([`mangle_method_name`], the
/// same computation the definition side uses). Calls whose method-level
/// arguments all map onto the enclosing template's parameters (a type
/// parameter or a const parameter per slot) are LEFT in the shipped body
/// and recorded as [`MethodTemplateDep`]s — the runtime instantiator
/// substitutes them and emits method chunks (wgslrs-17.6). Every other
/// symbolic shape (struct-turbofish chains, unmapped parameter
/// references) keeps the fence.
struct ShipMethodRewrite<'a> {
    struct_templates: &'a BTreeMap<String, ItemStruct>,
    /// The enclosing template's type parameter names, for the mappable
    /// call record.
    enclosing_params: &'a [String],
    /// The enclosing template's const parameter names (source names;
    /// entry-point bodies carry the encoded `{fn}_c{i}` spellings, which
    /// resolve by their trailing slot index).
    enclosing_const_params: &'a [String],
    /// Where recorded mappable method dependencies land.
    method_deps: &'a mut Vec<MethodTemplateDep>,
    /// Deduplication key set for recorded dependencies.
    method_deps_seen: &'a mut BTreeSet<(String, Vec<MethodArgSlot>)>,
}

impl ShipMethodRewrite<'_> {
    /// Resolve one method-turbofish argument onto an enclosing-template
    /// parameter slot, or `None` when the argument is not a bare
    /// parameter reference: a type param matching `enclosing_params`, or
    /// a const slot matching `enclosing_const_params` either by source
    /// name (struct templates keep source names in their bodies) or by
    /// the encoded trailing-slot-index shape (`{fn}_c{i}`).
    fn arg_slot(&self, arg: &GenericArg) -> Option<MethodArgSlot> {
        match arg {
            GenericArg::Type(Type::TypeParam { ident }) => self
                .enclosing_params
                .iter()
                .position(|p| p == &ident.to_string())
                .map(MethodArgSlot::CallerTypeParam),
            GenericArg::Const {
                arg: ConstArg::Param(name),
                ..
            } => self
                .enclosing_const_params
                .iter()
                .position(|p| *p == *name)
                .map(MethodArgSlot::CallerConstParam)
                .or_else(|| {
                    let trimmed = name.trim_end_matches(|c: char| c.is_ascii_digit());
                    if !(name.len() > trimmed.len() && trimmed.ends_with("_c")) {
                        return None;
                    }
                    let index = name.get(trimmed.len()..)?.parse::<usize>().ok()?;
                    let slot = MethodArgSlot::CallerConstParam(index);
                    (index < self.enclosing_const_params.len()).then_some(slot)
                }),
            _ => None,
        }
    }
}

impl ParseVisitorMut for ShipMethodRewrite<'_> {
    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        if let Expr::FnCall { path, .. } = expr
            && let FnPath::TypeMethod {
                ty,
                method,
                struct_args,
                method_args,
                ..
            } = path
            // and it has some turbofish method arguments like `T::my_func::<u32>()`
            && !method_args.is_empty()
        {
            let ty_name = ty.to_string();
            let method_name = method.to_string();
            // The mappable shape: a call on a concrete self type with an
            // empty struct segment, whose method-level arguments are all
            // bare references to enclosing template parameters (a type
            // param or a const param per slot). Record the positional
            // dependency and leave the symbolic call in the shipped
            // body; the runtime instantiator binds the caller's
            // concrete types/consts into `spec_args`, stamps the method
            // instance, and rewrites the call there.
            if struct_args.is_empty()
                && !self.struct_templates.contains_key(&ty.to_string())
                && let Some(method_slots) = method_args
                    .iter()
                    .map(|arg| self.arg_slot(arg))
                    .collect::<Option<Vec<MethodArgSlot>>>()
            {
                let template_name = mangle(&[&ty_name, &method_name]);
                let key = (template_name.clone(), method_slots.clone());
                if self.method_deps_seen.insert(key) {
                    self.method_deps.push(MethodTemplateDep {
                        template_name,
                        self_name: ty.to_string(),
                        method: method.to_string(),
                        arg_slots: method_slots,
                    });
                }
            } else {
                let symbolic = method_args.iter().any(GenericArg::is_symbolic)
                    || (self.struct_templates.contains_key(&ty_name)
                        && struct_args.iter().any(GenericArg::is_symbolic));
                if symbolic {
                    return Err(crate::parse::Error::unsupported(
                        ty.span(),
                        format!(
                            "calling generic method '{}::{}' inside a template body requires \
                             every method-level generic argument to be a bare reference to one of \
                             the enclosing template's own parameters (a type parameter or a const \
                             parameter), mapped slot by slot, on a concrete self type with no \
                             struct turbofish. Supported shapes are fully concrete calls and \
                             all-parameters calls; mixing mapped slots with concrete arguments is \
                             not yet expressible: the runtime dependency record maps each \
                             positional argument wholesale and has no nested slots for compound \
                             arguments. Concretize the call entirely, map every argument onto the \
                             enclosing template's parameters, or move the call out of the \
                             template body",
                            ty_name, method
                        ),
                    ));
                }
                // Concrete call. Discovery ran over this same body just
                // before this pass (see `prepare_shipped_template_item`),
                // so the instantiation backing this call was enqueued and
                // the name the definition side generates is exactly the
                // name this call rewrites to: both compose
                // `[self, method, arg components…]` via `mangle_method_name`.
                let base = if self.struct_templates.contains_key(&ty_name) {
                    mangle_name(&ty_name, struct_args)
                        .expect("mangle_name should not fail for concrete types")
                } else {
                    crate::parse::builtin_wgsl_type_name(&ty_name).unwrap_or(ty_name)
                };
                let full = mangle_method_name(&base, &method.to_string(), method_args)
                    .expect("mangle_type should not fail for concrete types");
                // Clear the borrowed fields before the path itself is
                // replaced: `method_type_args`/`method_const_args` borrow
                // the path.
                let span = ty.span();
                struct_args.clear();
                method_args.clear();
                *path = FnPath::Ident {
                    ident: Ident::new(&full, span),
                    generic_args: vec![],
                };
            }
        }
        parse_visitor::walk_expr(self, expr)
    }
}

// ===== Instantiation discovery (MonoCtx as visitor) =====
//
// `MonoCtx` implements [`ParseVisitorMut`] so the structural recursion
// is handled by the default `walk_*` methods. The two overrides below
// pick out concrete generic instantiations (turbofish calls, generic
// struct usages, struct method calls, struct constructors) and enqueue
// them onto `self.queue` / `self.struct_queue`.

impl ParseVisitorMut for MonoCtx {
    fn visit_type(&mut self, ty: &mut Type) -> Result<(), crate::parse::Error> {
        if let Type::Struct {
            ident,
            generic_args,
            ..
        } = ty
            && !generic_args.is_empty()
        {
            let struct_name = ident.to_string();
            // We use the ident's span as the diagnostic site — the
            // original implementation passed the surrounding `pair.ident`
            // / `f.ident` / `local.ident` span instead. The struct
            // ident's span is sharper for the user, since it points at
            // the actual `Pair<f32>` text.
            let span = ident.span();
            if let Some(template) = self.struct_templates.get(&struct_name) {
                let total_params = template.type_params.len() + template.const_params.len();
                if total_params != generic_args.len() {
                    return Err(crate::parse::Error::unsupported(
                        span,
                        format!(
                            "'{}' expects {} generic argument(s) ({} type + {} const), but {} \
                             were provided",
                            struct_name,
                            total_params,
                            template.type_params.len(),
                            template.const_params.len(),
                            generic_args.len()
                        ),
                    ));
                }
                // Symbolic slots (type params, const params) resolve
                // transitively when the enclosing template is stamped;
                // a const-param slot is resolver-owned (bound at runtime
                // from the entry point's consts map).
                if generic_args_concrete(generic_args) {
                    let (types, consts) = split_generic_args(generic_args);
                    let key = InstKey {
                        fn_name: struct_name.clone(),
                        type_args: types
                            .iter()
                            .map(type_to_key)
                            .collect::<Result<Vec<_>, _>>()?,
                        const_args: consts.clone(),
                    };
                    if !self.struct_seen.contains(&key) {
                        self.struct_seen.insert(key.clone());
                        self.struct_queue.push_back(StructInstRequest {
                            key,
                            span,
                            concrete_types: types,
                            concrete_consts: consts,
                        });
                    }
                }
            }
        }

        // Trigger generic array impl instantiation when a concrete array
        // (no type params in the element) of a matching length is used.
        // E.g. `[u32; 4]` triggers instantiation of `impl<T> Zeroable for
        // [T; 4]` with `T = u32`.
        if let Type::Array { elem, len, .. } = ty
            && !contains_type_param(elem)
        {
            let len_str = len_to_string(len);
            if let Some(impl_blocks) = self.array_impl_templates.get(&len_str).cloned() {
                for impl_template in &impl_blocks {
                    self.instantiate_array_impl(impl_template, elem.as_ref().clone())?;
                }
            }
        }

        parse_visitor::walk_type(self, ty)
    }

    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        // QSelf calls (`<[u32; 4]>::zero()`, `<Pair<u32>>::method()`) retain
        // the parsed qself type on the path, which `walk_expr` never
        // reaches. Route it through `visit_type` so the concrete type
        // triggers array-impl / struct instantiation from the *call
        // itself* — otherwise a caller like
        // `fn caller() -> u32 { <[u32; 4]>::value() }`, where the array
        // type appears in no type position, would have the generic impl
        // removed by `apply` while never emitting the instantiation its
        // call site references. Types still containing type parameters
        // are skipped by `visit_type`'s own concreteness gates and are
        // resolved transitively when the enclosing template is
        // instantiated (the substituted mono fn walks this same code).
        match expr {
            Expr::FnCall {
                path:
                    FnPath::TypeMethod {
                        qself_ty: Some(qty),
                        ..
                    },
                ..
            }
            | Expr::TypePath {
                qself_ty: Some(qty),
                ..
            } => self.visit_type(qty)?,
            _ => {}
        }
        if let Expr::FnCall { path, params, .. } = expr {
            let has_args = match &*path {
                FnPath::Ident { generic_args, .. } => !generic_args.is_empty(),
                FnPath::TypeMethod {
                    struct_args,
                    method_args,
                    ..
                } => !struct_args.is_empty() || !method_args.is_empty(),
            };
            if !has_args {
                // Bare call: unresolved-turbofish checks live in
                // `CheckUnresolvedVisitor` (post-`apply`).
                parse_visitor::walk_expr(self, expr)?;
                return Ok(());
            }
            let span = match &*path {
                FnPath::Ident { ident, .. } => ident.span(),
                FnPath::TypeMethod { ty, .. } => ty.span(),
            };

            // `Pair::<f32>::first(p)` — enqueue the struct instantiation
            // (the impl-method instantiation falls out of struct
            // monomorphization). With method-level turbofish as well
            // (`Wrapper::<f32>::unwrap_or::<u32>(...)`), the generic method
            // is resolved against the struct's impl templates and a
            // [`MethodInstRequest`] is enqueued; a missing method turbofish
            // on a generic method is a loud error (wgsl-rs#237 pattern).
            if let FnPath::TypeMethod {
                ty,
                method,
                struct_args,
                method_args,
                ..
            } = path
            {
                let ty_name = ty.to_string();
                if let Some(struct_tmpl) = self.struct_templates.get(&ty_name) {
                    let total_params =
                        struct_tmpl.type_params.len() + struct_tmpl.const_params.len();
                    if total_params != struct_args.len() {
                        return Err(crate::parse::Error::unsupported(
                            span,
                            format!(
                                "'{}' expects {} generic argument(s) ({} type + {} const), but {} \
                                 were provided",
                                ty_name,
                                total_params,
                                struct_tmpl.type_params.len(),
                                struct_tmpl.const_params.len(),
                                struct_args.len()
                            ),
                        ));
                    }
                    if generic_args_concrete(struct_args) {
                        let (types, consts) = split_generic_args(struct_args);
                        let key = InstKey {
                            fn_name: ty_name.clone(),
                            type_args: types
                                .iter()
                                .map(type_to_key)
                                .collect::<Result<Vec<_>, _>>()?,
                            const_args: consts.clone(),
                        };
                        if !self.struct_seen.contains(&key) {
                            self.struct_seen.insert(key.clone());
                            self.struct_queue.push_back(StructInstRequest {
                                key,
                                span,
                                concrete_types: types,
                                concrete_consts: consts,
                            });
                        }
                    }

                    let impl_has_generic_method =
                        self.impl_templates.get(&ty_name).is_some_and(|blocks| {
                            blocks.iter().any(|block| {
                                block.items.iter().any(|ii| {
                                    matches!(
                                        ii,
                                        crate::parse::ImplItem::Fn(f)
                                            if f.ident == *method
                                                && (!f.type_params.is_empty()
                                                    || !f.const_params.is_empty())
                                    )
                                })
                            })
                        });
                    if !method_args.is_empty() {
                        if !impl_has_generic_method {
                            return Err(crate::parse::Error::unsupported(
                                span,
                                format!(
                                    "'{ty_name}::{}' is not a method with generic parameters, but \
                                     was called with generic arguments",
                                    method
                                ),
                            ));
                        }
                        let all_concrete = generic_args_concrete(struct_args)
                            && generic_args_concrete(method_args);
                        if all_concrete {
                            let (struct_types, struct_consts) = split_generic_args(struct_args);
                            let (method_types, method_consts) = split_generic_args(method_args);
                            let mut key_type_args: Vec<TypeKey> = struct_types
                                .iter()
                                .map(type_to_key)
                                .collect::<Result<Vec<_>, _>>()?;
                            key_type_args.extend(
                                method_types
                                    .iter()
                                    .map(type_to_key)
                                    .collect::<Result<Vec<_>, _>>()?,
                            );
                            let mut key_consts = struct_consts.clone();
                            key_consts.extend(method_consts.iter().copied());
                            let key = InstKey {
                                fn_name: format!("{ty_name}::{}", method),
                                type_args: key_type_args,
                                const_args: key_consts,
                            };
                            if !self.method_seen.contains(&key) {
                                self.method_seen.insert(key.clone());
                                self.method_queue.push_back(MethodInstRequest {
                                    span,
                                    source: MethodSource::ViaStruct {
                                        struct_name: ty_name.clone(),
                                        struct_type_args: struct_types.clone(),
                                        struct_const_args: struct_consts.clone(),
                                    },
                                    method: method.to_string(),
                                    method_type_args: method_types.clone(),
                                    method_const_args: method_consts.clone(),
                                });
                            }
                        }
                        // Symbolic arguments resolve transitively when the
                        // enclosing template is instantiated; the shipped-
                        // template fence reports the cross-module cases.
                    } else if impl_has_generic_method {
                        let mut param_names: Vec<String> = struct_tmpl
                            .type_params
                            .iter()
                            .map(|p| p.to_string())
                            .collect();
                        param_names.extend(struct_tmpl.const_params.iter().map(|p| p.to_string()));
                        return Err(crate::parse::Error::unsupported(
                            span,
                            format!(
                                "calling generic method '{ty_name}::{}' requires generic \
                                 arguments, e.g., {ty_name}::<{}>::{}::<...>(...)",
                                method,
                                param_names.join(", "),
                                method
                            ),
                        ));
                    }
                } else if !method_args.is_empty() {
                    // The head is not a struct template: resolve against
                    // method templates keyed by the mangled head (concrete
                    // impl methods, including std-vector impls via the
                    // builtin type-name table); unknown heads defer to the
                    // cross-module pass.
                    let head = ty.to_string();
                    let head_mangled =
                        crate::parse::builtin_wgsl_type_name(&head).unwrap_or_else(|| head.clone());
                    if let Some(template) = self
                        .method_templates
                        .get(&(head_mangled.clone(), method.to_string()))
                    {
                        let total_params = template.type_params.len() + template.const_params.len();
                        if total_params != method_args.len() {
                            return Err(crate::parse::Error::unsupported(
                                span,
                                format!(
                                    "'{ty_name}::{}' expects {} generic argument(s) ({} type + {} \
                                     const), but {} were provided",
                                    method,
                                    total_params,
                                    template.type_params.len(),
                                    template.const_params.len(),
                                    method_args.len()
                                ),
                            ));
                        }
                        if generic_args_concrete(method_args) {
                            let (method_types, method_consts) = split_generic_args(method_args);
                            let key = InstKey {
                                fn_name: format!("{head_mangled}::{}", method),
                                type_args: method_types
                                    .iter()
                                    .map(type_to_key)
                                    .collect::<Result<Vec<_>, _>>()?,
                                const_args: method_consts.clone(),
                            };
                            if !self.method_seen.contains(&key) {
                                self.method_seen.insert(key.clone());
                                self.method_queue.push_back(MethodInstRequest {
                                    span,
                                    source: MethodSource::Concrete {
                                        key_self: head_mangled.clone(),
                                    },
                                    method: method.to_string(),
                                    method_type_args: method_types,
                                    method_const_args: method_consts,
                                });
                            }
                        }
                    } else {
                        let bare = mangle(&[&head_mangled, &method.to_string()]);
                        if self.reserved_names.contains(&bare) {
                            return Err(crate::parse::Error::unsupported(
                                span,
                                format!(
                                    "'{ty_name}::{}' is not a method with generic parameters, but \
                                     was called with generic arguments",
                                    method
                                ),
                            ));
                        }
                        // Unknown heads (imported modules) are reported by
                        // the cross-module pass below.
                    }
                    // Method resolution handled everything for this call;
                    // recurse into the arguments.
                    for param in params.iter_mut() {
                        self.visit_expr(param)?;
                    }
                    return Ok(());
                }
            }

            let fn_name = match &*path {
                FnPath::Ident { ident, .. } => ident.to_string(),
                FnPath::TypeMethod { ty, method, .. } => {
                    mangle(&[&ty.to_string(), &method.to_string()])
                }
            };
            // The argument list the template's parameters pair with: the
            // fn turbofish on an `Ident` path, the struct segment on a
            // `TypeMethod` path (the template name above is the mangled
            // `Type::method` head).
            let args = match &*path {
                FnPath::Ident { generic_args, .. } => generic_args.as_slice(),
                FnPath::TypeMethod { struct_args, .. } => struct_args.as_slice(),
            };

            if let Some(template) = self.templates.get(&fn_name) {
                let total_params = template.type_params.len() + template.const_params.len();
                if total_params != args.len() {
                    return Err(crate::parse::Error::unsupported(
                        span,
                        format!(
                            "'{fn_name}' expects {} generic argument(s) ({} type + {} const), but \
                             {} were provided",
                            total_params,
                            template.type_params.len(),
                            template.const_params.len(),
                            args.len()
                        ),
                    ));
                }
                if generic_args_concrete(args) {
                    let (types, consts) = split_generic_args(args);
                    let key = InstKey {
                        fn_name: fn_name.clone(),
                        type_args: types
                            .iter()
                            .map(type_to_key)
                            .collect::<Result<Vec<_>, _>>()?,
                        const_args: consts.clone(),
                    };
                    if !self.seen.contains(&key) {
                        self.seen.insert(key.clone());
                        self.queue.push_back(InstRequest {
                            key,
                            span,
                            concrete_types: types,
                            concrete_consts: consts,
                        });
                    }
                }
                // If type_args contain a TypeParam, this call is inside a
                // generic function body. It will be resolved transitively
                // when that template itself is instantiated.
            } else if self.reserved_names.contains(&fn_name) {
                return Err(crate::parse::Error::unsupported(
                    span,
                    format!(
                        "'{fn_name}' is not a generic function, but was called with type arguments"
                    ),
                ));
            }
            // Otherwise, this may be a cross-module generic call — defer
            // validation/rewriting to the cross-module pass.

            // Recurse into params (the default walk would do this too,
            // but we've consumed the early-return path above).
            for param in params.iter_mut() {
                self.visit_expr(param)?;
            }
            return Ok(());
        }

        if let Expr::Struct {
            ident,
            generic_args,
            fields,
            ..
        } = expr
            && !generic_args.is_empty()
        {
            let struct_name = ident.to_string();
            let span = ident.span();
            if let Some(template) = self.struct_templates.get(&struct_name) {
                let total_params = template.type_params.len() + template.const_params.len();
                if total_params != generic_args.len() {
                    return Err(crate::parse::Error::unsupported(
                        span,
                        format!(
                            "'{}' expects {} generic argument(s) ({} type + {} const), but {} \
                             were provided",
                            struct_name,
                            total_params,
                            template.type_params.len(),
                            template.const_params.len(),
                            generic_args.len()
                        ),
                    ));
                }
                if generic_args_concrete(generic_args) {
                    let (types, consts) = split_generic_args(generic_args);
                    let key = InstKey {
                        fn_name: struct_name.clone(),
                        type_args: types
                            .iter()
                            .map(type_to_key)
                            .collect::<Result<Vec<_>, _>>()?,
                        const_args: consts.clone(),
                    };
                    if !self.struct_seen.contains(&key) {
                        self.struct_seen.insert(key.clone());
                        self.struct_queue.push_back(StructInstRequest {
                            key,
                            span,
                            concrete_types: types,
                            concrete_consts: consts,
                        });
                    }
                }
            }
            for field in fields.iter_mut() {
                self.visit_expr(&mut field.expr)?;
            }
            return Ok(());
        }

        parse_visitor::walk_expr(self, expr)
    }
}

// ===== Substitution helpers =====
//
// Replaces every `Type::TypeParam` (and the equivalent ident references in
// `FnPath::TypeMethod` and `Expr::Struct`) with its concrete type from a
// caller-supplied substitution map, AND replaces every `Expr::Ident(name)`
// referencing a const generic parameter with a concrete literal (integer
// or bool). Implemented as a [`ParseVisitorMut`].

/// Bind every const-param slot in a merged generic-argument list to its
/// concrete value from a stamped template's consts map: the macro-side
/// mirror of the runtime's `sub_const_in_generic_arg`. `Type` elements
/// are untouched here — the structural walker substitutes type params.
/// A param with no consts-map entry stays symbolic; stamped bodies have
/// every param bound (the leftover is an upstream bug), while shipped
/// bodies never run this pass at all.
fn sub_const_in_generic_args(args: &mut [GenericArg], consts: &BTreeMap<String, ConstValue>) {
    for arg in args.iter_mut() {
        if let GenericArg::Const { arg, .. } = arg
            && let ConstArg::Param(name) = &*arg
            && let Some(&value) = consts.get(name)
        {
            *arg = ConstArg::Value(value);
        }
    }
}

struct SubstituteVisitor<'a> {
    subst: &'a BTreeMap<String, Type>,
    consts: &'a BTreeMap<String, ConstValue>,
    /// Bare-struct-constructor rename for stamped struct instances:
    /// the ctor ident (`Id { .. }`) spelling the template's base name
    /// becomes the mangled self type (`Id_f32 { .. }`), the same rename
    /// runtime `rename_items` applies to instance chunks. Applied in the
    /// `Expr::Struct` arm ONLY — a path head followed by retained
    /// struct-argument lists must not pre-mangle, or const paths like
    /// `Id::<f32>::NONE` would resolve to template `Id_f32`.
    self_rename: Option<(String, String)>,
}

impl ParseVisitorMut for SubstituteVisitor<'_> {
    fn visit_type(&mut self, ty: &mut Type) -> Result<(), crate::parse::Error> {
        if let Type::TypeParam { ident } = ty
            && let Some(concrete) = self.subst.get(&ident.to_string())
        {
            *ty = concrete.clone();
            return Ok(());
        }
        // Replace `Self` with the concrete self type when "Self" is in
        // the substitution map (used during generic impl block
        // monomorphization).
        if let Type::Struct {
            ident,
            generic_args,
        } = ty
            && ident == "Self"
            && generic_args.is_empty()
            && let Some(concrete) = self.subst.get("Self")
        {
            *ty = concrete.clone();
            return Ok(());
        }
        // Bind const-param slots inside struct turbofish (`Grid::<D>`
        // with `D` a const param of the template being stamped): the
        // structural walker below only reaches `Type` elements, and a
        // const slot is not a `Type`. Binding here means the subsequent
        // mangling (qself re-derivation, discovery's concreteness gate)
        // sees concrete values, mirroring the runtime's
        // `sub_const_in_generic_arg`.
        if let Type::Struct {
            generic_args: args, ..
        } = ty
        {
            sub_const_in_generic_args(args, self.consts);
        }
        parse_visitor::walk_type(self, ty)
    }

    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        // Const-param substitution: rewrite bare ident references to
        // const params (e.g. `N` in an array length `[u32; N]` or a
        // for-loop bound `0..N`) to integer literals. This must happen
        // before any other matching, since `Expr::Ident` is the leaf
        // form for const-param references.
        if let Expr::Ident(ident) = expr
            && let Some(&value) = self.consts.get(&ident.to_string())
        {
            *expr = parse_const_value_expr(value, ident.span());
            return Ok(());
        }
        // Extra rewrites the default walker doesn't perform:
        //
        // * `T::method(...)` becomes `f32::method(...)` when `T` is in the substitution
        //   map, and qself paths substitute structurally (see below). The path HEADS
        //   are invisible to the walker; the argument lists' `Type` elements are not
        //   (`walk_expr` reaches both segments), so type-param substitution inside them
        //   rides the walker.
        //
        // * Const-param slots inside the argument lists are NOT `Type`s, so the walker
        //   cannot bind them. `sub_const_in_generic_args` does it here, the macro-side
        //   mirror of the runtime's `sub_const_in_generic_arg`: a `ConstArg::Param`
        //   names a consts-map key and becomes its concrete value.
        //
        // * `T { fields }` becomes `f32 { fields }` for the same reason (the struct
        //   ident is just an `Ident`, not a `Type`).
        //
        // QSelf paths (`<T>::method(...)`, `<[T; 4]>::CONSTANT`) carry the
        // parsed qself type in `qself_ty`; when it contains parameters, the
        // *structure* is substituted and the mangled ident re-derived from
        // it. Structure is never inferred from the mangled string —
        // ordinary Rust identifiers can contain underscores, so a string
        // component could be a real ident rather than a nested mangling.
        match expr {
            Expr::FnCall { path, .. } => {
                match &mut *path {
                    FnPath::Ident { generic_args, .. } => {
                        sub_const_in_generic_args(generic_args, self.consts);
                    }
                    FnPath::TypeMethod {
                        ty,
                        qself_ty,
                        struct_args,
                        method_args,
                        ..
                    } => {
                        if let Some(qty) = qself_ty {
                            // QSelf path: substitute the retained structure
                            // and re-derive the mangled ident. This runs
                            // unconditionally — substituting and
                            // re-mangling a concrete type is an identity,
                            // and *detecting* whether a rewrite is needed
                            // is exactly what missed const-generic array
                            // lengths (`<[u32; N]>::zero()`: the length is
                            // an `Expr`, not a `TypeParam`). Substitution
                            // covers both: type params via `visit_type`,
                            // const params via `visit_expr` on array
                            // lengths and const slots.
                            substitute_type(qty, self.subst, self.consts);
                            if let Ok(mangled) = mangle_type(qty) {
                                *ty = Ident::new(&mangled, ty.span());
                            }
                        } else if let Some(concrete) = self.subst.get(&ty.to_string()) {
                            // Plain `T::method(...)`: flat lookup on the
                            // param name.
                            *ty = type_to_ident(concrete, ty.span());
                        }
                        sub_const_in_generic_args(struct_args, self.consts);
                        sub_const_in_generic_args(method_args, self.consts);
                    }
                }
            }
            Expr::Struct {
                ident,
                generic_args,
                ..
            } => {
                if let Some(concrete) = self.subst.get(&ident.to_string()) {
                    *ident = type_to_ident(concrete, ident.span());
                } else if let Some((base, mangled)) = &self.self_rename
                    && *ident == base.as_str()
                {
                    // A bare struct ctor inside a stamped struct instance:
                    // spell the mangled self type, the same rename
                    // `rename_items` applies to runtime instance chunks.
                    *ident = Ident::new(mangled, ident.span());
                }
                sub_const_in_generic_args(generic_args, self.consts);
            }
            // `T::SLAB_SIZE` → `f32::SLAB_SIZE` (or `Self::SLAB_SIZE` →
            // `Wrapper_f32::SLAB_SIZE`) when the base type is in the
            // substitution map. QSelf const paths substitute structurally,
            // like QSelf method calls above.
            Expr::TypePath { ty, qself_ty, .. } => {
                if let Some(qty) = qself_ty {
                    // QSelf const path: substitute the retained structure
                    // and re-derive the mangled ident, exactly like QSelf
                    // method calls above (unconditionally — see the
                    // `Expr::FnCall` arm).
                    substitute_type(qty, self.subst, self.consts);
                    if let Ok(mangled) = mangle_type(qty) {
                        *ty = Ident::new(&mangled, ty.span());
                    }
                } else if let Some(concrete) = self.subst.get(&ty.to_string()) {
                    *ty = type_to_ident(concrete, ty.span());
                }
            }
            _ => {}
        }
        parse_visitor::walk_expr(self, expr)
    }

    fn visit_stmt(&mut self, stmt: &mut Stmt) -> Result<(), crate::parse::Error> {
        // Statement macros carry opaque argument strings (e.g.
        // `slab_read!(T, slab, id.index, output)`); substitution must reach
        // inside them or extensions lowering the macro receive unresolved
        // parameter names in every instantiated template. A macro statement
        // is a leaf: nothing inside it is walked further.
        if let Stmt::Macro { args, .. } = stmt {
            substitute_macro_args(args, self.subst, self.consts)?;
            return Ok(());
        }
        parse_visitor::walk_stmt(self, stmt)
    }
}

/// Substitute type/const parameters inside a statement macro's argument
/// string. The arguments are re-tokenized; every identifier matching a
/// parameter name is replaced with the concrete type's identifier spelling
/// (the same [`type_to_ident`] form the WGSL emitter uses for paths, e.g.
/// `vec4f` or the instance struct name) or the const value's token form
/// (`4`, `-4`, `true`). Macro args are opaque to the IR, so the extension
/// lowering the macro (e.g. crabslab's `slab_read!`) re-parses these
/// tokens.
fn substitute_macro_args(
    args: &mut String,
    subst: &BTreeMap<String, Type>,
    consts: &BTreeMap<String, ConstValue>,
) -> Result<(), crate::parse::Error> {
    if subst.is_empty() && consts.is_empty() {
        return Ok(());
    }
    let stream: proc_macro2::TokenStream = args.parse().map_err(|e| {
        crate::parse::Error::unsupported(
            proc_macro2::Span::call_site(),
            format!("failed to re-tokenize statement macro arguments '{args}': {e}"),
        )
    })?;
    let mut replaced = false;
    let substituted = substitute_macro_tokens(stream, subst, consts, &mut replaced);
    if replaced {
        *args = substituted.to_string();
    }
    Ok(())
}

/// Rewrite one token stream, recursing through delimiter groups.
fn substitute_macro_tokens(
    stream: proc_macro2::TokenStream,
    subst: &BTreeMap<String, Type>,
    consts: &BTreeMap<String, ConstValue>,
    replaced: &mut bool,
) -> proc_macro2::TokenStream {
    let mut out: proc_macro2::TokenStream = proc_macro2::TokenStream::new();
    for tt in stream {
        match tt {
            proc_macro2::TokenTree::Group(group) => {
                let inner = substitute_macro_tokens(group.stream(), subst, consts, replaced);
                let mut new_group = proc_macro2::Group::new(group.delimiter(), inner);
                new_group.set_span(group.span());
                out.extend([proc_macro2::TokenTree::Group(new_group)]);
            }
            proc_macro2::TokenTree::Ident(ident) => {
                let name = ident.to_string();
                let span = ident.span();
                if let Some(concrete) = subst.get(&name) {
                    *replaced = true;
                    let spelling = type_to_ident(concrete, span).to_string();
                    out.extend([proc_macro2::TokenTree::Ident(proc_macro2::Ident::new(
                        &spelling, span,
                    ))]);
                } else if let Some(&value) = consts.get(&name) {
                    *replaced = true;
                    match value {
                        ConstValue::Bool(b) => {
                            let spelling = if b { "true" } else { "false" };
                            out.extend([proc_macro2::TokenTree::Ident(proc_macro2::Ident::new(
                                spelling, span,
                            ))]);
                        }
                        ConstValue::Int(n) if n >= 0 => {
                            out.extend([proc_macro2::TokenTree::Literal(
                                proc_macro2::Literal::u64_unsuffixed(n.unsigned_abs()),
                            )])
                        }
                        ConstValue::Int(n) => {
                            out.extend([
                                proc_macro2::TokenTree::Punct(proc_macro2::Punct::new(
                                    '-',
                                    proc_macro2::Spacing::Alone,
                                )),
                                proc_macro2::TokenTree::Literal(
                                    proc_macro2::Literal::u64_unsuffixed(n.unsigned_abs()),
                                ),
                            ]);
                        }
                    }
                } else {
                    out.extend([proc_macro2::TokenTree::Ident(ident)]);
                }
            }
            other => out.extend([other]),
        }
    }
    out
}

/// Build the parse-side expression for a concrete const-generic value.
///
/// `Int`: non-negative values render as a bare integer literal. Negative
/// values become a parenthesized unary minus (`(-4)`), which stays
/// unambiguous in every expression context once rendered, and matches
/// the IR-side rendering in `wgsl_rs_ir::substitute`.
///
/// `Bool`: renders as a bool literal (`true` / `false`), matching the
/// IR-side rendering.
fn parse_const_value_expr(value: ConstValue, span: Span) -> Expr {
    match value {
        ConstValue::Int(n) => {
            let lit = Expr::Lit(Lit::Int(syn::LitInt::new(
                &n.unsigned_abs().to_string(),
                span,
            )));
            if n < 0 {
                Expr::Paren {
                    // syn 2's delimiter tokens carry a `DelimSpan`, which has no
                    // public constructor from a single `Span` (its fields are
                    // private and there is no `from_single` / `From<Span>`), so
                    // the synthesized paren gets the call-site span. The literal
                    // and the `-` token carry the caller's span; those are the
                    // ones that matter for diagnostics.
                    paren_token: syn::token::Paren::default(),
                    inner: Box::new(Expr::Unary {
                        op: UnOp::Neg(syn::Token![-](span)),
                        expr: Box::new(lit),
                    }),
                }
            } else {
                lit
            }
        }
        ConstValue::Bool(b) => Expr::Lit(Lit::Bool(syn::LitBool::new(b, span))),
    }
}

fn substitute_type(
    ty: &mut Type,
    subst: &BTreeMap<String, Type>,
    consts: &BTreeMap<String, ConstValue>,
) {
    let mut v = SubstituteVisitor {
        subst,
        consts,
        self_rename: None,
    };
    let _ = v.visit_type(ty);
}

fn substitute_block(
    block: &mut Block,
    subst: &BTreeMap<String, Type>,
    consts: &BTreeMap<String, ConstValue>,
) {
    let mut v = SubstituteVisitor {
        subst,
        consts,
        self_rename: None,
    };
    let _ = v.visit_block(block);
}

/// Substitute type/const parameters in a block, additionally renaming
/// bare struct ctors whose ident spells a registered template base
/// name to the mangled self type. Used by struct instance stamping.
fn substitute_block_with_self(
    block: &mut Block,
    subst: &BTreeMap<String, Type>,
    consts: &BTreeMap<String, ConstValue>,
    self_rename: Option<(String, String)>,
) {
    let mut v = SubstituteVisitor {
        subst,
        consts,
        self_rename,
    };
    let _ = v.visit_block(block);
}

fn substitute_expr(
    expr: &mut Expr,
    subst: &BTreeMap<String, Type>,
    consts: &BTreeMap<String, ConstValue>,
) {
    let mut v = SubstituteVisitor {
        subst,
        consts,
        self_rename: None,
    };
    let _ = v.visit_expr(expr);
}

// ===== Name rewriting (calls + struct types) =====
//
// After monomorphization, every concrete instantiation of a generic
// function or struct gets a mangled name (e.g. `id<f32>` -> `id_f32`,
// `Pair<f32>` -> `Pair_f32`). This visitor walks all items and
// rewrites every reference (call sites, type references, struct
// constructors, impl methods on generic structs) to use the mangled
// names. Both fn-template and struct-template rewrites happen in a
// single pass.

struct RewriteNamesVisitor<'a> {
    fn_templates: &'a BTreeMap<String, ItemFn>,
    struct_templates: &'a BTreeMap<String, ItemStruct>,
    /// Mangled names of everything concrete, including instantiated generic
    /// methods — used to confirm a rewritten `Type::method::<T>(...)` call
    /// resolves to a name that was actually generated.
    reserved_names: &'a BTreeSet<String>,
}

impl ParseVisitorMut for RewriteNamesVisitor<'_> {
    fn visit_type(&mut self, ty: &mut Type) -> Result<(), crate::parse::Error> {
        if let Type::Struct {
            ident,
            generic_args,
            ..
        } = ty
            && !generic_args.is_empty()
            && generic_args_concrete(generic_args)
            && self.struct_templates.contains_key(&ident.to_string())
        {
            let mangled = mangle_name(&ident.to_string(), generic_args)
                .expect("mangle_name should not fail for concrete types");
            *ident = Ident::new(&mangled, ident.span());
            generic_args.clear();
        }
        parse_visitor::walk_type(self, ty)
    }

    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        // Deferred calls carry an arg list the macro cannot stamp: a
        // const-param slot the runtime binds from the entry point's
        // consts map, or (conservatively) any type argument referencing
        // an identifier, which may name a const param. The runtime
        // resolver composes the instance name from the resolved
        // arguments, so this pass leaves deferred sites untouched (a
        // stamped body would already have the slots bound; only shipped
        // entry-point bodies reach here symbolic).
        let resolver_owned = match expr {
            Expr::FnCall { path, .. } => match &*path {
                FnPath::Ident { generic_args, .. } => !generic_args_concrete(generic_args),
                FnPath::TypeMethod {
                    struct_args,
                    method_args,
                    ..
                } => !generic_args_concrete(struct_args) || !generic_args_concrete(method_args),
            },
            Expr::Struct { generic_args, .. } => !generic_args_concrete(generic_args),
            _ => false,
        };
        match expr {
            Expr::FnCall { path, .. }
                if !resolver_owned
                    && (match &*path {
                        FnPath::Ident { generic_args, .. } => !generic_args.is_empty(),
                        FnPath::TypeMethod {
                            struct_args,
                            method_args,
                            ..
                        } => !struct_args.is_empty() || !method_args.is_empty(),
                    }) =>
            {
                // First try fn-template name mangling (covers both
                // free generic functions and `Type::method` calls
                // where `Type::method` is a known template fn). The
                // arguments that pair with the template's parameters
                // ride on the path: the fn turbofish on an `Ident`
                // path, the struct segment on a `TypeMethod` path.
                let fn_name = match &*path {
                    FnPath::Ident { ident, .. } => ident.to_string(),
                    FnPath::TypeMethod { ty, method, .. } => {
                        mangle(&[&ty.to_string(), &method.to_string()])
                    }
                };
                if self.fn_templates.contains_key(&fn_name) {
                    let (mangled, span) = match &*path {
                        FnPath::Ident {
                            ident,
                            generic_args,
                        } => (
                            mangle_name(&fn_name, generic_args)
                                .expect("mangle_name should not fail for concrete types"),
                            ident.span(),
                        ),
                        FnPath::TypeMethod {
                            ty, struct_args, ..
                        } => (
                            mangle_name(&fn_name, struct_args)
                                .expect("mangle_name should not fail for concrete types"),
                            ty.span(),
                        ),
                    };
                    *path = FnPath::Ident {
                        ident: Ident::new(&mangled, span),
                        generic_args: Vec::new(),
                    };
                } else if let FnPath::TypeMethod {
                    ty,
                    method,
                    struct_args,
                    method_args,
                    ..
                } = path
                {
                    // Then check for `StructTemplate::method(...)` calls
                    // where `StructTemplate` is a known generic struct, and
                    // for instantiated generic-method calls on concrete self
                    // types (`Type::method::<T>(...)`).
                    let ty_name = ty.to_string();
                    if self.struct_templates.contains_key(&ty_name) && !struct_args.is_empty() {
                        let mangled_struct = mangle_name(&ty_name, struct_args)
                            .expect("mangle_name should not fail for concrete types");
                        if !method_args.is_empty() {
                            // `Struct::<f32>::method::<u32>(..)`: the
                            // instance name folds the struct instance and
                            // the method's own generic arguments, the same
                            // components `instantiate_method` generates the
                            // definition with.
                            let mangled_fn = mangle_method_name(
                                &mangled_struct,
                                &method.to_string(),
                                method_args,
                            )
                            .expect("mangle_type should not fail for concrete types");
                            // Clear the borrowed fields before the path is
                            // replaced: both argument lists live inside
                            // the path.
                            let span = ty.span();
                            struct_args.clear();
                            method_args.clear();
                            *path = FnPath::Ident {
                                ident: Ident::new(&mangled_fn, span),
                                generic_args: Vec::new(),
                            };
                        } else {
                            let mangled_fn = mangle(&[&mangled_struct, &method.to_string()]);
                            let span = ty.span();
                            struct_args.clear();
                            *path = FnPath::Ident {
                                ident: Ident::new(&mangled_fn, span),
                                generic_args: Vec::new(),
                            };
                        }
                    } else if !method_args.is_empty() {
                        // Generic method on a concrete self type,
                        // instantiated by discovery: rewrite only when the
                        // instantiation exists, so unknown heads fall
                        // through untouched. The struct segment drops
                        // unconditionally (parity with the pre-refactor
                        // pass, which cleared the call-level args either
                        // way) — before any path replacement, since both
                        // argument lists borrow the path.
                        struct_args.clear();
                        let head_mangled = crate::parse::builtin_wgsl_type_name(&ty_name)
                            .unwrap_or_else(|| ty_name.clone());
                        let resolved =
                            mangle_method_name(&head_mangled, &method.to_string(), method_args);
                        if let Ok(mangled_fn) = resolved
                            && self.reserved_names.contains(&mangled_fn)
                        {
                            // Clear the borrowed fields before the path
                            // is replaced: the method's arg vecs live
                            // inside the path.
                            let span = ty.span();
                            method_args.clear();
                            *path = FnPath::Ident {
                                ident: Ident::new(&mangled_fn, span),
                                generic_args: Vec::new(),
                            };
                        }
                    }
                }
            }
            Expr::Struct {
                ident,
                generic_args,
                ..
            } if !resolver_owned
                && !generic_args.is_empty()
                && self.struct_templates.contains_key(&ident.to_string()) =>
            {
                let mangled = mangle_name(&ident.to_string(), generic_args)
                    .expect("mangle_name should not fail for concrete types");
                *ident = Ident::new(&mangled, ident.span());
                generic_args.clear();
            }
            _ => {}
        }
        parse_visitor::walk_expr(self, expr)
    }
}

fn rewrite_names_in_item(
    item: &mut Item,
    fn_templates: &BTreeMap<String, ItemFn>,
    struct_templates: &BTreeMap<String, ItemStruct>,
    reserved_names: &BTreeSet<String>,
) {
    let mut v = RewriteNamesVisitor {
        fn_templates,
        struct_templates,
        reserved_names,
    };
    let _ = v.visit_item(item);
}

// ===== Missing turbofish detection =====
//
// Errors if any call to a known generic template function, generic struct
// method, or access to a generic struct's associated constant lacks
// turbofish type arguments. Implemented as a [`ParseVisitorMut`] that
// doesn't actually mutate anything.

struct CheckUnresolvedVisitor<'a> {
    templates: &'a BTreeMap<String, ItemFn>,
    struct_templates: &'a BTreeMap<String, ItemStruct>,
    method_templates: &'a BTreeMap<(String, String), ItemFn>,
}

impl CheckUnresolvedVisitor<'_> {
    /// Build the expected turbofish args hint from a template's params.
    /// Type params appear as their names; const params appear as their
    /// names.
    fn param_names_hint(template: &ItemStruct) -> String {
        let mut param_names: Vec<String> =
            template.type_params.iter().map(|p| p.to_string()).collect();
        param_names.extend(template.const_params.iter().map(|p| p.to_string()));
        param_names.join(", ")
    }
}

impl ParseVisitorMut for CheckUnresolvedVisitor<'_> {
    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        if let Expr::FnCall { path, .. } = expr
            // A bare call has an empty argument list on its path: the fn
            // turbofish on an `Ident` path, the struct segment on a
            // `TypeMethod` path.
            && (match &*path {
                FnPath::Ident { generic_args, .. } => generic_args.is_empty(),
                FnPath::TypeMethod { struct_args, .. } => struct_args.is_empty(),
            })
        {
            match &*path {
                FnPath::Ident { ident, .. } => {
                    let name = ident.to_string();
                    if let Some(template) = self.templates.get(&name) {
                        // Build the expected turbofish args hint from the
                        // template's params. Type params appear as their names;
                        // const params appear as `N` (their names).
                        let mut param_names: Vec<String> =
                            template.type_params.iter().map(|p| p.to_string()).collect();
                        param_names.extend(template.const_params.iter().map(|p| p.to_string()));
                        return Err(crate::parse::Error::unsupported(
                            ident.span(),
                            format!(
                                "calling generic function '{name}' requires generic arguments, \
                                 e.g., {name}::<{}>(...)",
                                param_names.join(", ")
                            ),
                        ));
                    }
                }
                // `Type::method(...)` calls on a generic struct without
                // turbofish render the un-mangled name (`Id_new`), which
                // fails WGSL validation far from the mistake. The call
                // cannot be monomorphized because the concrete type
                // arguments are unknowable at transpile time, so this is
                // a hard error, not a warning (wgsl-rs#237). QSelf forms
                // (`<Pair<u32>>::method()`) carry their concrete type in
                // `qself_ty` and are exempt.
                FnPath::TypeMethod {
                    ty,
                    method,
                    qself_ty,
                    ..
                } if qself_ty.is_none() => {
                    let ty_name = ty.to_string();
                    if let Some(template) = self.struct_templates.get(&ty_name) {
                        return Err(crate::parse::Error::unsupported(
                            ty.span(),
                            format!(
                                "calling generic struct method '{ty_name}::{}' requires generic \
                                 arguments, e.g., {ty_name}::<{}>::{}(...)",
                                method,
                                Self::param_names_hint(template),
                                method
                            ),
                        ));
                    }
                }
                FnPath::TypeMethod { .. } => {}
            }
        }
        // Bare calls to method-level generic templates (`Type::method(...)`
        // with no turbofish) render the un-mangled name and fail WGSL
        // validation far from the mistake — the same hard error as generic
        // struct methods (wgsl-rs#237). Calls carrying method-segment
        // turbofish are the opposite case (resolved by monomorphization) and
        // are exempt here. QSelf forms are included: a bare
        // `<Type>::method(...)` is equally unresolvable, since a QSelf path
        // cannot carry the method's turbofish arguments either.
        if let Expr::FnCall {
            path:
                FnPath::TypeMethod {
                    ty,
                    method,
                    struct_args,
                    method_args,
                    ..
                },
            ..
        } = expr
            && struct_args.is_empty()
            && method_args.is_empty()
            && self
                .method_templates
                .contains_key(&(ty.to_string(), method.to_string()))
        {
            let ty_name = ty.to_string();
            let method_name = method.to_string();
            let template = &self.method_templates[&(ty_name.clone(), method_name.clone())];
            let mut param_names: Vec<String> =
                template.type_params.iter().map(|p| p.to_string()).collect();
            param_names.extend(template.const_params.iter().map(|p| p.to_string()));
            return Err(crate::parse::Error::unsupported(
                ty.span(),
                format!(
                    "calling generic method '{ty_name}::{method_name}' requires generic \
                     arguments, e.g., {ty_name}::<{}>::{method_name}(...)",
                    param_names.join(", ")
                ),
            ));
        }
        // `Type::CONST` associated-constant paths on a generic struct have
        // no turbofish slot, but without concrete type arguments the path
        // renders the un-mangled `Id_NONE` (wgsl-rs#237). Inside the
        // struct's own impl blocks these are written `Self::CONST` and
        // resolve fine; `Self` never names a template.
        if let Expr::TypePath {
            ty,
            member,
            qself_ty,
            ..
        } = expr
            && qself_ty.is_none()
            && let Some(template) = self.struct_templates.get(&ty.to_string())
        {
            let ty_name = ty.to_string();
            let member = member.to_string();
            return Err(crate::parse::Error::unsupported(
                ty.span(),
                format!(
                    "accessing the associated constant '{ty_name}::{member}' of a generic struct \
                     requires generic arguments, e.g., {ty_name}::<{}>::{member}",
                    Self::param_names_hint(template),
                ),
            ));
        }
        parse_visitor::walk_expr(self, expr)
    }
}

/// Check that no calls to generic templates remain without turbofish.
///
/// After monomorphization, all generic templates are removed. Any remaining
/// call to a template name (function, struct method, or associated-constant
/// path) with empty `type_args` means the user forgot the turbofish
/// annotation.
fn check_unresolved_generic_calls(
    item: &mut Item,
    templates: &BTreeMap<String, ItemFn>,
    struct_templates: &BTreeMap<String, ItemStruct>,
    method_templates: &BTreeMap<(String, String), ItemFn>,
) -> Result<(), crate::parse::Error> {
    let mut v = CheckUnresolvedVisitor {
        templates,
        struct_templates,
        method_templates,
    };
    v.visit_item(item)
}

// ===== Cross-module instantiation collection =====
//
// Scans the module's items for turbofish calls/struct constructions that
// reference generic functions or structs defined in other modules. Each
// such reference is rewritten to use a mangled concrete name, and a
// [`CrossModuleInstantiation`] entry is recorded for the consuming module
// to ship as IR constructors.

/// Collect turbofish calls that reference generic functions from imported
/// modules. These become `CrossModuleInstantiation`s that the consuming
/// module uses to generate macro invocations.
///
/// Also rewrites the call sites to use the mangled concrete function name.
fn collect_cross_module_instantiations(
    module: &mut ItemMod,
    local_templates: &BTreeMap<String, ItemFn>,
    local_struct_templates: &BTreeMap<String, ItemStruct>,
    local_method_templates: &BTreeMap<(String, String), ItemFn>,
    local_impl_templates: &BTreeMap<String, Vec<ItemImpl>>,
    local_reserved: &BTreeSet<String>,
) -> Result<Vec<CrossModuleInstantiation>, crate::parse::Error> {
    // Build the import path lookup: for each use statement, record the
    // paths so we can attribute unresolved calls to an imported module.
    // Named imports contribute their module half too — a named import
    // folds the same whole source as a glob, so its module is as valid
    // an instantiation candidate as a glob's (wgsl-rs#114).
    let import_paths: Vec<syn::Path> = module
        .content
        .iter()
        .filter_map(|item| {
            if let Item::Use(use_item) = item {
                let mut paths = use_item.modules.clone();
                paths.extend(use_item.named.iter().map(|(path, _ident)| path.clone()));
                Some(paths)
            } else {
                None
            }
        })
        .flatten()
        .collect();

    let mut instantiations = Vec::new();
    let mut seen_mangled: BTreeSet<String> = BTreeSet::new();

    for item in &mut module.content {
        let mut visitor = CrossModuleVisitor {
            local_templates,
            local_struct_templates,
            local_method_templates,
            local_impl_templates,
            local_reserved,
            import_paths: &import_paths,
            out: &mut instantiations,
            seen: &mut seen_mangled,
        };
        visitor.visit_item(item)?;
    }

    Ok(instantiations)
}

struct CrossModuleVisitor<'a> {
    local_templates: &'a BTreeMap<String, ItemFn>,
    local_struct_templates: &'a BTreeMap<String, ItemStruct>,
    /// Method templates defined in this module — method-turbofish heads
    /// resolving to these are local and are handled by same-module
    /// monomorphization, never reported as cross-module.
    local_method_templates: &'a BTreeMap<(String, String), ItemFn>,
    local_impl_templates: &'a BTreeMap<String, Vec<ItemImpl>>,
    /// Mangled names of everything concrete in this module, used to detect
    /// turbofish calls on local non-generic methods (the right error), as
    /// opposed to genuinely cross-module heads.
    local_reserved: &'a BTreeSet<String>,
    import_paths: &'a [syn::Path],
    out: &'a mut Vec<CrossModuleInstantiation>,
    seen: &'a mut BTreeSet<String>,
}

impl ParseVisitorMut for CrossModuleVisitor<'_> {
    fn visit_type(&mut self, ty: &mut Type) -> Result<(), crate::parse::Error> {
        // Cross-module generic struct usage: `OtherMod::Pair<f32>`.
        // We detect a `Type::Struct` that has generic args but is *not* a
        // local struct template — it must come from an imported module.
        // A const-param slot is resolver-owned: the macro can neither
        // split nor ship it, so the reference is left symbolic and the
        // runtime reports the unbindable slot loudly.
        if let Type::Struct {
            ident,
            generic_args,
            ..
        } = ty
            && !generic_args.is_empty()
            && !carries_const_param(generic_args)
        {
            let struct_name = ident.to_string();
            if !self.local_struct_templates.contains_key(&struct_name) {
                let (types, consts) = split_generic_args(generic_args);
                let mangled_type_args: Vec<String> =
                    types.iter().map(mangle_type).collect::<Result<_, _>>()?;
                let mangled_const_args: Vec<String> =
                    consts.iter().map(|&n| mangle_const_value(n)).collect();
                let mangled_name = mangle_name(&struct_name, generic_args)?;
                let parse_type_args: Vec<Type> = types.clone();
                let parse_const_args: Vec<ConstValue> = consts.clone();

                *ident = Ident::new(&mangled_name, ident.span());
                generic_args.clear();

                if self.seen.insert(mangled_name) {
                    self.out.push(CrossModuleInstantiation {
                        import_paths: self.import_paths.to_vec(),
                        fn_name: struct_name,
                        mangled_type_args,
                        type_args: parse_type_args,
                        mangled_const_args,
                        const_args: parse_const_args,
                    });
                }
                // The argument list has been cleared; nothing left to
                // recurse into.
                return Ok(());
            }
        }
        parse_visitor::walk_type(self, ty)
    }

    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        if let Expr::FnCall {
            path:
                FnPath::TypeMethod {
                    ty,
                    method,
                    method_args,
                    ..
                },
            ..
        } = expr
        {
            self.method_args_guard(ty, method, method_args)?;
        }
        match expr {
            // The call's own turbofish rides on the path: the fn turbofish
            // on an `Ident` path, the struct segment on a `TypeMethod`
            // path. Resolver-owned calls (a const-param slot anywhere on
            // the path) are skipped: the runtime binds them or reports
            // loudly.
            Expr::FnCall { path, params, .. }
                if !path_args_carry_const_param(&*path)
                    && (match &*path {
                        FnPath::Ident { generic_args, .. } => !generic_args.is_empty(),
                        FnPath::TypeMethod { struct_args, .. } => !struct_args.is_empty(),
                    }) =>
            {
                // First check for `OtherStruct::method(...)` calls where
                // `OtherStruct` is a cross-module generic struct.
                if let FnPath::TypeMethod { ty, method, .. } = &*path {
                    let ty_name = ty.to_string();
                    let combined = mangle(&[&ty_name, &method.to_string()]);
                    if !self.local_struct_templates.contains_key(&ty_name)
                        && !self.local_templates.contains_key(&combined)
                    {
                        let call_args = match &*path {
                            FnPath::Ident { generic_args, .. } => generic_args.clone(),
                            FnPath::TypeMethod { struct_args, .. } => struct_args.clone(),
                        };
                        let (types, consts) = split_generic_args(&call_args);
                        let mangled_type_args: Vec<String> =
                            types.iter().map(mangle_type).collect::<Result<_, _>>()?;
                        let mangled_const_args: Vec<String> =
                            consts.iter().map(|&n| mangle_const_value(n)).collect();
                        let parse_type_args: Vec<Type> = types.clone();
                        let parse_const_args: Vec<ConstValue> = consts.clone();
                        let mangled_struct = mangle_name(&ty_name, &call_args)?;
                        let mangled_fn = mangle(&[&mangled_struct, &method.to_string()]);
                        let span = ty.span();
                        *path = FnPath::Ident {
                            ident: Ident::new(&mangled_fn, span),
                            generic_args: vec![],
                        };

                        if self.seen.insert(mangled_struct) {
                            self.out.push(CrossModuleInstantiation {
                                import_paths: self.import_paths.to_vec(),
                                fn_name: ty_name,
                                mangled_type_args,
                                type_args: parse_type_args,
                                mangled_const_args,
                                const_args: parse_const_args,
                            });
                        }
                    }
                }

                // Now handle cross-module free function templates. After
                // the `TypeMethod` path above, the path may have been
                // rewritten to an `Ident` (whose argument list is empty);
                // re-read the call's arguments from the path before
                // continuing.
                let call_args = match &*path {
                    FnPath::Ident { generic_args, .. } => generic_args.clone(),
                    FnPath::TypeMethod { struct_args, .. } => struct_args.clone(),
                };
                if !call_args.is_empty() {
                    let fn_name = match &*path {
                        FnPath::Ident { ident, .. } => ident.to_string(),
                        FnPath::TypeMethod { ty, method, .. } => {
                            mangle(&[&ty.to_string(), &method.to_string()])
                        }
                    };
                    if !self.local_templates.contains_key(&fn_name) {
                        if self.import_paths.is_empty() {
                            let span = match &*path {
                                FnPath::Ident { ident, .. } => ident.span(),
                                FnPath::TypeMethod { ty, .. } => ty.span(),
                            };
                            return Err(crate::parse::Error::unsupported(
                                span,
                                format!(
                                    "generic function '{fn_name}' is not defined in this module \
                                     and no imports are available. Define it in this module or \
                                     import the module that defines it."
                                ),
                            ));
                        }

                        let (types, consts) = split_generic_args(&call_args);
                        let mangled_type_args: Vec<String> = types
                            .iter()
                            .map(mangle_type)
                            .collect::<Result<Vec<_>, _>>()?;
                        let mangled_const_args: Vec<String> =
                            consts.iter().map(|&n| mangle_const_value(n)).collect();
                        let parse_type_args: Vec<Type> = types.clone();
                        let parse_const_args: Vec<ConstValue> = consts.clone();
                        let mangled_name = mangle_name(&fn_name, &call_args)?;

                        let span = match &*path {
                            FnPath::Ident { ident, .. } => ident.span(),
                            FnPath::TypeMethod { ty, .. } => ty.span(),
                        };
                        *path = FnPath::Ident {
                            ident: Ident::new(&mangled_name, span),
                            generic_args: vec![],
                        };

                        if self.seen.insert(mangled_name) {
                            self.out.push(CrossModuleInstantiation {
                                import_paths: self.import_paths.to_vec(),
                                fn_name,
                                mangled_type_args,
                                type_args: parse_type_args,
                                mangled_const_args,
                                const_args: parse_const_args,
                            });
                        }
                    }
                }
                // Recurse into the call arguments so nested
                // turbofish/struct constructions are also collected.
                for param in params.iter_mut() {
                    self.visit_expr(param)?;
                }
                return Ok(());
            }
            Expr::Struct {
                ident,
                generic_args,
                fields,
                ..
            } if !generic_args.is_empty() && !carries_const_param(generic_args) => {
                let struct_name = ident.to_string();
                if !self.local_struct_templates.contains_key(&struct_name) {
                    let (types, consts) = split_generic_args(generic_args);
                    let mangled_type_args: Vec<String> =
                        types.iter().map(mangle_type).collect::<Result<_, _>>()?;
                    let mangled_const_args: Vec<String> =
                        consts.iter().map(|&n| mangle_const_value(n)).collect();
                    let parse_type_args: Vec<Type> = types.clone();
                    let parse_const_args: Vec<ConstValue> = consts.clone();
                    let mangled_name = mangle_name(&struct_name, generic_args)?;

                    *ident = Ident::new(&mangled_name, ident.span());
                    generic_args.clear();

                    if self.seen.insert(mangled_name) {
                        self.out.push(CrossModuleInstantiation {
                            import_paths: self.import_paths.to_vec(),
                            fn_name: struct_name,
                            mangled_type_args,
                            type_args: parse_type_args,
                            mangled_const_args,
                            const_args: parse_const_args,
                        });
                    }
                }
                for f in fields.iter_mut() {
                    self.visit_expr(&mut f.expr)?;
                }
                return Ok(());
            }
            // Cross-module generic struct *method* call through a
            // qualified-self path: `<Id<f32>>::new(...)`. The turbofish
            // arm above is gated on the path's own argument list, which
            // QSelf calls never carry (their arguments live in the
            // retained qself type), so without this arm the struct
            // instantiation the call depends on was never recorded
            // (wgsl-rs#240 family).
            Expr::FnCall {
                path:
                    FnPath::TypeMethod {
                        ty: _,
                        qself_ty: Some(qty),
                        struct_args,
                        ..
                    },
                ..
            } if struct_args.is_empty() => {
                if let Type::Struct {
                    ident,
                    generic_args,
                    ..
                } = qty.as_ref()
                    && !generic_args.is_empty()
                    && !contains_type_param(qty)
                    && !carries_const_param(generic_args)
                    && !self.local_struct_templates.contains_key(&ident.to_string())
                {
                    let struct_name = ident.to_string();
                    let mangled_name = mangle_name(&struct_name, generic_args)?;
                    if self.seen.insert(mangled_name) {
                        let (types, consts) = split_generic_args(generic_args);
                        let mangled_type_args: Vec<String> =
                            types.iter().map(mangle_type).collect::<Result<_, _>>()?;
                        let mangled_const_args: Vec<String> =
                            consts.iter().map(|&n| mangle_const_value(n)).collect();
                        self.out.push(CrossModuleInstantiation {
                            import_paths: self.import_paths.to_vec(),
                            fn_name: struct_name,
                            mangled_type_args,
                            type_args: types,
                            mangled_const_args,
                            const_args: consts,
                        });
                    }
                }
                // `ty` already carries the mangled instance name
                // (derived from the qself structure at parse time), so
                // no rewrite is needed.
                parse_visitor::walk_expr(self, expr)?
            }
            // Cross-module generic struct *associated constant* path:
            // `Id::<f32>::NONE` or `<Id<f32>>::NONE` (the two spellings
            // normalize to the same representation at parse time,
            // wgsl-rs#240). The path's `ty` is already the mangled
            // instance name; what is missing is the instantiation
            // record for the referenced struct template.
            Expr::TypePath {
                qself_ty: Some(qty),
                ..
            } => {
                if let Type::Struct {
                    ident,
                    generic_args,
                    ..
                } = qty.as_ref()
                    && !generic_args.is_empty()
                    && !contains_type_param(qty)
                    && !carries_const_param(generic_args)
                    && !self.local_struct_templates.contains_key(&ident.to_string())
                {
                    let struct_name = ident.to_string();
                    let mangled_name = mangle_name(&struct_name, generic_args)?;
                    if self.seen.insert(mangled_name) {
                        let (types, consts) = split_generic_args(generic_args);
                        let mangled_type_args: Vec<String> =
                            types.iter().map(mangle_type).collect::<Result<_, _>>()?;
                        let mangled_const_args: Vec<String> =
                            consts.iter().map(|&n| mangle_const_value(n)).collect();
                        self.out.push(CrossModuleInstantiation {
                            import_paths: self.import_paths.to_vec(),
                            fn_name: struct_name,
                            mangled_type_args,
                            type_args: types,
                            mangled_const_args,
                            const_args: consts,
                        });
                    }
                }
                parse_visitor::walk_expr(self, expr)?
            }
            _ => {}
        }
        parse_visitor::walk_expr(self, expr)
    }
}

impl<'a> CrossModuleVisitor<'a> {
    /// Cross-module generic method calls (`ImportedStruct::method::<T>(...)`)
    /// cannot be instantiated: the consuming module never sees another
    /// module's method templates at parse time. Local heads (struct
    /// templates, known method templates, generic impl methods, `Self`) are
    /// exempt — they are handled by the same-module machinery.
    fn method_args_guard(
        &self,
        ty: &syn::Ident,
        method: &syn::Ident,
        method_args: &[GenericArg],
    ) -> Result<(), crate::parse::Error> {
        if method_args.is_empty() {
            return Ok(());
        }
        let head = ty.to_string();
        let head_mangled =
            crate::parse::builtin_wgsl_type_name(&head).unwrap_or_else(|| head.clone());
        let local = head_mangled == "Self"
            || self.local_struct_templates.contains_key(&head)
            || self
                .local_method_templates
                .contains_key(&(head_mangled.clone(), method.to_string()))
            || self.local_impl_templates.get(&head).is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block.items.iter().any(|ii| {
                        matches!(
                            ii,
                            crate::parse::ImplItem::Fn(f)
                                if f.ident == *method
                                    && (!f.type_params.is_empty()
                                        || !f.const_params.is_empty())
                        )
                    })
                })
            });
        if local {
            return Ok(());
        }
        let combined = mangle(&[&head_mangled, &method.to_string()]);
        if self.local_reserved.contains(&combined) {
            // A concrete method with this name exists locally but does not
            // take generic arguments.
            return Err(crate::parse::Error::unsupported(
                ty.span(),
                format!(
                    "'{head_mangled}::{}' is not a method with generic parameters, but was called \
                     with generic arguments",
                    method
                ),
            ));
        }
        Err(crate::parse::Error::unsupported(
            ty.span(),
            format!(
                "calling generic method '{head_mangled}::{}' across modules is not yet supported; \
                 method templates are instantiated at macro expansion time in their defining \
                 module",
                method
            ),
        ))
    }
}

// ===== Template dependency scanning =====
//
// Scans a generic function's body for turbofish calls to other generic
// functions, building [`TemplateDep`] entries that map each callee's type
// param to one of the caller's type params by index.

struct ScanDepsVisitor<'a> {
    templates: &'a BTreeMap<String, ItemFn>,
    caller_params: &'a [String],
    out: &'a mut Vec<TemplateDep>,
    seen: &'a mut BTreeSet<(String, Vec<usize>)>,
}

impl ParseVisitorMut for ScanDepsVisitor<'_> {
    fn visit_expr(&mut self, expr: &mut Expr) -> Result<(), crate::parse::Error> {
        // Only `FnPath::Ident` calls are template-to-template
        // dependencies; `TypeMethod` paths are handled by the
        // monomorphizer's struct-method machinery.
        if let Expr::FnCall { path, params, .. } = expr
            && let FnPath::Ident {
                ident,
                generic_args,
            } = &*path
            && !generic_args.is_empty()
        {
            let fn_name = ident.to_string();
            if self.templates.contains_key(&fn_name) {
                let span = ident.span();

                // Dep calls must be const-free on both sides: the call's
                // const arguments have no slot in the dependency record
                // (nor a runtime const-param mapping — recording the dep
                // would silently discard them, baking different consts
                // into the provider's macro-time instance than the
                // runtime one), and a const-generic callee has no
                // runtime const-param mapping to substitute from.
                // Either shape would assemble silently-wrong WGSL, so
                // both are fenced loudly here, at record time.
                if generic_args.iter().any(|arg| arg.as_const().is_some()) {
                    return Err(crate::parse::Error::unsupported(
                        span,
                        format!(
                            "template dependency '{fn_name}' must not carry const arguments; \
                             const-generic template dependencies are not supported yet and the \
                             call's const arguments would be silently discarded"
                        ),
                    ));
                }
                let callee = self
                    .templates
                    .get(&fn_name)
                    .expect("checked contains_key above");
                if !callee.const_params.is_empty() {
                    return Err(crate::parse::Error::unsupported(
                        span,
                        format!(
                            "const-generic template dependency '{fn_name}' is not supported; \
                             dependencies of runtime-instantiated templates may not have const \
                             parameters"
                        ),
                    ));
                }

                // Build the type param mapping: each callee argument must
                // be a `Type::TypeParam` whose name appears in
                // `caller_params`.
                let mut mapping = Vec::with_capacity(generic_args.len());
                for arg in generic_args.iter() {
                    let GenericArg::Type(Type::TypeParam { ident }) = arg else {
                        return Err(crate::parse::Error::unsupported(
                            span,
                            format!(
                                "template dependency '{fn_name}' must use caller type parameters \
                                 directly; concrete dependency type arguments are not supported \
                                 yet"
                            ),
                        ));
                    };
                    let Some(idx) = self
                        .caller_params
                        .iter()
                        .position(|p| p == &ident.to_string())
                    else {
                        return Err(crate::parse::Error::unsupported(
                            span,
                            format!(
                                "template dependency '{fn_name}' uses unknown type parameter \
                                 '{ident}'"
                            ),
                        ));
                    };
                    mapping.push(idx);
                }
                if self.seen.insert((fn_name.clone(), mapping.clone())) {
                    self.out.push(TemplateDep {
                        callee: fn_name,
                        type_param_mapping: mapping,
                    });
                }
            }
            // Recurse into the call arguments.
            for param in params.iter_mut() {
                self.visit_expr(param)?;
            }
            return Ok(());
        }
        parse_visitor::walk_expr(self, expr)
    }
}

/// Scan a block for turbofish calls to other generic functions and build
/// `TemplateDep` entries recording the type param mappings.
fn collect_template_dependencies(
    block: &Block,
    templates: &BTreeMap<String, ItemFn>,
    caller_type_params: &[String],
) -> Result<Vec<TemplateDep>, crate::parse::Error> {
    let mut deps = Vec::new();
    let mut seen: BTreeSet<(String, Vec<usize>)> = BTreeSet::new();
    // The visitor doesn't actually mutate; we clone to satisfy the
    // `&mut Block` signature without imposing `&mut` on our callers.
    // Templates are small (single-function bodies), so this clone is
    // negligible.
    let mut block_clone = block.clone();
    let mut v = ScanDepsVisitor {
        templates,
        caller_params: caller_type_params,
        out: &mut deps,
        seen: &mut seen,
    };
    v.visit_block(&mut block_clone)?;
    Ok(deps)
}

// ===== Type-to-ident conversion =====

/// Extract the base struct ident string from a self type, if it has one.
///
/// Returns `Some(key)` for types that can serve as a generic impl template key
/// for the **non-array** impl path (`impl_templates`).
///
/// For `Type::Struct` (the common case), returns the struct ident (e.g. `Pair`
/// for `impl<T> Pair<T>`).
///
/// For `Type::Array` containing a type param, returns the mangled self type
/// (e.g. `array_t_4` for `[T; 4]`). Note: generic array impls are actually
/// routed through a separate `array_impl_templates` map (keyed by length
/// string) in `MonoCtx::new`, not through `self_ty_base_ident_string`. The
/// `Type::Array` arm here is kept as defense-in-depth for any future code path
/// that calls this function with a generic array self type.
///
/// Returns `None` for other types (scalars, vectors, matrices, etc.) since
/// those are concrete GPU types that don't need generic impl support.
fn self_ty_base_ident_string(ty: &Type) -> Option<String> {
    match ty {
        Type::Struct { ident, .. } => Some(ident.to_string()),
        Type::Array { .. } if contains_type_param(ty) => mangle_type(ty).ok(),
        _ => None,
    }
}

/// Convert a concrete `Type` to the `Ident` used in `FnPath::TypeMethod`
/// and impl block name mangling (e.g., `Type::Scalar { ty: F32, .. }` → `f32`).
///
/// Compound types (arrays, runtime arrays, atomics, pointers) are mangled
/// via [`mangle_type`] so that e.g. `[u32; 4]` becomes `array_u32_4` rather
/// than the lossy `"array"` used previously. This ensures `T::method()`
/// where `T` is a complex type resolves to a unique mangled function name
/// (issue #107).
fn type_to_ident(ty: &Type, span: Span) -> Ident {
    match ty {
        Type::Struct { ident, .. } => return ident.clone(),
        Type::Sampler { ident, .. } => return ident.clone(),
        Type::SamplerComparison { ident } => return ident.clone(),
        Type::Texture { ident, .. } => return ident.clone(),
        Type::TextureDepth { ident, .. } => return ident.clone(),
        Type::TypeParam { ident } => return ident.clone(),
        _ => {}
    }
    let name = mangle_type(ty).unwrap_or_else(|_| "unknown".to_string());
    Ident::new(&name, span)
}

// ===== Name mangling =====
//
// Uses [`wgsl_rs_ir::mangle`] to compose components. Each component that
// contains underscores is escaped as `_N{comp}` so that mangled names are
// unambiguous. See issue #112 for motivation.

/// Mangle a single const generic value into an identifier-safe
/// component. `Int` values keep the pre-bool behavior byte-identical:
/// non-negative values render as plain decimal digits, negative values
/// are encoded with an `n` prefix (e.g. `-4` → `n4`), following rustc's
/// own symbol-mangling convention for negative const values (`-` cannot
/// appear in a WGSL identifier). `Bool` values render as `true` /
/// `false`, the human-readable spelling matching the `n{abs}` precedent.
/// Accepted collision risk: a user fn named `foo_true` can collide with
/// `foo::<true>`, the same accepted class as `clamp_n4`.
fn mangle_const_value(value: ConstValue) -> String {
    match value {
        ConstValue::Int(n) if n < 0 => format!("n{}", n.unsigned_abs()),
        ConstValue::Int(n) => n.to_string(),
        ConstValue::Bool(b) => b.to_string(),
    }
}

/// Split a merged generic-argument list into its type and const halves,
/// preserving each half's positional order. The kind of every element is
/// fixed at parse (a type never lands in `consts`, and a concrete value
/// never lands in `types`), so the split is lossless. Callers gate on
/// [`generic_args_concrete`] or [`carries_const_param`] first: a
/// `ConstArg::Param` slot has no concrete spelling and is owned by the
/// runtime resolver, so reaching it here is an invariant violation.
fn split_generic_args(args: &[GenericArg]) -> (Vec<Type>, Vec<ConstValue>) {
    let mut types = Vec::with_capacity(args.len());
    let mut consts = Vec::with_capacity(args.len());
    for arg in args {
        match arg {
            GenericArg::Type(ty) => types.push(ty.clone()),
            GenericArg::Const {
                arg: ConstArg::Value(value),
                ..
            } => consts.push(*value),
            GenericArg::Const {
                arg: ConstArg::Param(name),
                ..
            } => unreachable!("const-param slot '{name}' is resolver-owned and was gated"),
        }
    }
    (types, consts)
}

/// Rebuild a merged generic-argument list from its parallel halves,
/// types first, then consts. The inverse of [`split_generic_args`]: the
/// request machinery keeps parallel buckets (template params pair with
/// the declared `type_params` / `const_params` lists by bucket), while
/// the manglers take one merged list. Reconstructed const slots carry a
/// call-site span: the original argument spans were consumed by the
/// split and only error diagnostics at parse time need them.
fn merge_generic_args(types: &[Type], consts: &[ConstValue]) -> Vec<GenericArg> {
    types
        .iter()
        .cloned()
        .map(GenericArg::Type)
        .chain(consts.iter().map(|&value| GenericArg::Const {
            arg: ConstArg::Value(value),
            span: Span::call_site(),
        }))
        .collect()
}

/// Whether every slot of a merged generic-argument list is concrete:
/// type elements name no deferred slot anywhere (`TypeParam`, nested
/// `ConstArg::Param`, or an ident with the encoded const-slot shape in
/// an array length — see [`GenericArg::is_symbolic`]), and const
/// elements are concrete values. A deferred slot makes the whole list
/// non-concrete: it is a placeholder the runtime binds from the entry
/// point's consts map, so the macro can neither key it nor stamp an
/// instance from it.
fn generic_args_concrete(args: &[GenericArg]) -> bool {
    args.iter().all(|arg| match arg {
        GenericArg::Type(ty) => !ty.has_symbolic_slots(),
        GenericArg::Const {
            arg: ConstArg::Value(_),
            ..
        } => true,
        GenericArg::Const {
            arg: ConstArg::Param(_),
            ..
        } => false,
    })
}

/// Whether any slot in a merged generic-argument list is a const-param
/// reference. Such calls are resolver-owned: the runtime binds the slot
/// from the entry point's consts map and composes the instance name from
/// the resolved arguments, so every macro pass must leave the call (or
/// struct reference) untouched rather than enqueueing, mangling, or
/// rewriting it.
fn carries_const_param(args: &[GenericArg]) -> bool {
    args.iter().any(|arg| {
        matches!(
            arg,
            GenericArg::Const {
                arg: ConstArg::Param(_),
                ..
            }
        )
    })
}

/// Whether any argument list on a call path carries a const-param
/// reference: the fn turbofish on an `Ident` path, or either segment of a
/// `TypeMethod` path.
fn path_args_carry_const_param(path: &FnPath) -> bool {
    match path {
        FnPath::Ident { generic_args, .. } => carries_const_param(generic_args),
        FnPath::TypeMethod {
            struct_args,
            method_args,
            ..
        } => carries_const_param(struct_args) || carries_const_param(method_args),
    }
}

/// Mangle a turbofish argument.
fn mangle_generic_arg(arg: &GenericArg) -> Result<String, crate::parse::Error> {
    match arg {
        GenericArg::Type(ty) => mangle_type(ty),
        GenericArg::Const {
            arg: ConstArg::Value(v),
            ..
        } => Ok(mangle_const_value(*v)),
        GenericArg::Const {
            arg: ConstArg::Param(p),
            ..
        } => Ok(p.clone()),
    }
}

/// Spell a merged generic-argument list as mangle components, type
/// elements first, then const elements. The bucket order (not the
/// written order) is load-bearing: template parameters pair with the
/// declared `type_params` / `const_params` lists by bucket, and the
/// runtime's instance-name composition (`build_instance_items` in the
/// runtime crate) spells the same order from its parallel type/const
/// vectors, so macro-time and runtime-time names stay byte-identical.
fn mangle_generic_args(args: &[GenericArg]) -> Result<Vec<String>, crate::parse::Error> {
    let mut components = Vec::with_capacity(args.len());
    for arg in args {
        if matches!(arg, GenericArg::Type(_)) {
            components.push(mangle_generic_arg(arg)?);
        }
    }
    for arg in args {
        if !matches!(arg, GenericArg::Type(_)) {
            components.push(mangle_generic_arg(arg)?);
        }
    }
    Ok(components)
}

/// Mangle a generic instantiation name. The result is
/// `mangle(&[base, arg components…])`, with the argument components
/// spelled by [`mangle_generic_args`] (types first, then consts). Each
/// component is treated as a single opaque element (the outer [`mangle`]
/// re-escapes any internal underscores).
fn mangle_name(base: &str, generic_args: &[GenericArg]) -> Result<String, crate::parse::Error> {
    let mangled_args = mangle_generic_args(generic_args)?;
    let mut components: Vec<String> = Vec::with_capacity(1 + mangled_args.len());
    components.push(base.to_string());
    for s in &mangled_args {
        components.push(s.clone());
    }
    let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
    Ok(mangle(&str_components))
}

/// Mangle a generic-method instantiation name:
/// `mangle([self_type, method, arg components…])`. The
/// `[self_type, method]` prefix mirrors how non-generic impl methods are
/// mangled (`mangle(&[instance_type, method])`), with the method's own
/// generic arguments appended as opaque components spelled by
/// [`mangle_generic_args`] (types first, then consts). Sharing this
/// helper between [`MonoCtx::instantiate_method`] (generated
/// definitions) and [`RewriteNamesVisitor`] (rewritten call sites) is
/// what keeps the two names identical.
fn mangle_method_name(
    mangled_self: &str,
    method: &str,
    method_args: &[GenericArg],
) -> Result<String, crate::parse::Error> {
    let mangled_args = mangle_generic_args(method_args)?;
    let mut components: Vec<String> = Vec::with_capacity(2 + mangled_args.len());
    components.push(mangled_self.to_string());
    components.push(method.to_string());
    for s in &mangled_args {
        components.push(s.clone());
    }
    let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
    Ok(mangle(&str_components))
}

/// Mangle a [`Type`] to a single component string suitable for use as a
/// component in [`mangle`]. Compound types (e.g. `array<f32, 3>`) are
/// themselves composed via [`mangle`] so their structure is preserved
/// unambiguously through nesting.
pub(crate) fn mangle_type(ty: &Type) -> Result<String, crate::parse::Error> {
    Ok(match ty {
        Type::Scalar { ty: scalar, .. } => scalar.wgsl_name().to_string(),
        Type::Vector {
            elements,
            scalar_ty,
            ..
        } => format!("vec{}{}", elements, scalar_ty.short_name()),
        Type::Matrix { columns, rows, .. } => format!("mat{}x{}f", columns, rows),
        Type::Struct {
            ident,
            generic_args,
            ..
        } => {
            if generic_args.is_empty() {
                ident.to_string()
            } else {
                let mangled_args = mangle_generic_args(generic_args)?;
                let ident_str = ident.to_string();
                let mut components: Vec<String> = Vec::with_capacity(1 + mangled_args.len());
                components.push(ident_str);
                for s in &mangled_args {
                    components.push(s.clone());
                }
                let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
                mangle(&str_components)
            }
        }
        Type::Array { elem, len, .. } => {
            let elem_m = mangle_type(elem)?;
            let len_s = len_to_string(len);
            mangle(&["array", &elem_m, &len_s])
        }
        Type::RuntimeArray { elem, .. } => {
            let elem_m = mangle_type(elem)?;
            mangle(&["array", &elem_m])
        }
        Type::Atomic { elem, .. } => {
            let elem_m = mangle_type(elem)?;
            mangle(&["atomic", &elem_m])
        }
        Type::Sampler { .. } => "sampler".to_string(),
        Type::SamplerComparison { .. } => "sampler_comparison".to_string(),
        Type::Texture { kind, .. } => kind.wgsl_name().replace("texture_", "tex_"),
        Type::TextureDepth { kind, .. } => kind.wgsl_name().replace("texture_", "tex_"),
        Type::TextureStorage {
            kind,
            format,
            access,
            ..
        } => {
            let k = kind.wgsl_name().replace("texture_", "tex_");
            let f = format.wgsl_name();
            let a = access.wgsl_name();
            mangle(&[&k, f, a])
        }
        // Include address space so that e.g. `ptr<function, f32>` and
        // `ptr<private, f32>` produce distinct mangled names and don't
        // falsely collide.
        Type::Ptr {
            address_space,
            elem,
            ..
        } => {
            let space = match address_space {
                crate::parse::AddressSpace::Function => "function",
                crate::parse::AddressSpace::Private => "private",
                crate::parse::AddressSpace::Workgroup => "workgroup",
            };
            let elem_m = mangle_type(elem)?;
            mangle(&["ptr", space, &elem_m])
        }
        Type::ResourcePack { ident, .. } => {
            return Err(crate::parse::Error::unsupported(
                ident.span(),
                "resource-pack types do not have WGSL names",
            ));
        }
        Type::TypeParam { ident } => {
            // Case-preserving: substitution keys on the param name as
            // written (e.g. "T"), so mangling must not destroy a
            // parameter's identity. This arm is reachable for qself types
            // containing parameters (e.g. `<[T; 4]>::zero()` →
            // `array_T_4`), which `SubstituteVisitor` re-derives from the
            // retained `qself_ty` structure after substitution; keeping
            // the case intact means a concrete ident that merely resembles
            // a parameter's spelling (a struct `t` vs a param `T`) stays
            // distinguishable.
            ident.to_string()
        }
        Type::Phantom { elem, .. } => mangle(&["phantom", &mangle_type(elem)?]),
        Type::AssocType { ty, member, .. } => mangle(&[&mangle_type(ty)?, &member.to_string()]),
    })
}

/// Convert an array length expression to a string for name mangling.
fn len_to_string(expr: &Expr) -> String {
    match expr {
        Expr::Lit(lit) => format!("{lit}"),
        Expr::Ident(id) => id.to_string(),
        _ => "n".to_string(),
    }
}

// ===== Type key conversion =====

fn type_to_key(ty: &Type) -> Result<TypeKey, crate::parse::Error> {
    Ok(match ty {
        Type::Scalar { ty: scalar, .. } => TypeKey::Scalar(scalar.wgsl_name().to_string()),
        Type::Vector {
            elements,
            scalar_ty,
            ..
        } => TypeKey::Vector(
            *elements,
            Box::new(TypeKey::Scalar(scalar_ty.wgsl_name().to_string())),
        ),
        Type::Matrix { columns, rows, .. } => TypeKey::Matrix(*columns, *rows),
        // For generic struct instantiations, the key includes the mangled
        // name so different instantiations get different keys — including
        // const slots, so `Grid::<4>` and `Grid::<8>` differ. The
        // composition is exactly [`mangle_type`]'s struct spelling, so
        // keying through it keeps keys and mangled names in lockstep.
        Type::Struct { .. } => TypeKey::Struct(mangle_type(ty)?),
        Type::Array { elem, len, .. } => {
            TypeKey::Array(Box::new(type_to_key(elem)?), len_to_string(len))
        }
        Type::RuntimeArray { elem, .. } => TypeKey::RuntimeArray(Box::new(type_to_key(elem)?)),
        Type::Atomic { elem, .. } => TypeKey::Atomic(Box::new(type_to_key(elem)?)),
        Type::Sampler { .. } => TypeKey::Sampler,
        Type::SamplerComparison { .. } => TypeKey::SamplerComparison,
        Type::Texture { kind, .. } => TypeKey::Texture(kind.wgsl_name().to_string()),
        Type::TextureDepth { kind, .. } => TypeKey::TextureDepth(kind.wgsl_name().to_string()),
        Type::TextureStorage {
            kind,
            format,
            access,
            ..
        } => TypeKey::TextureStorage(
            kind.wgsl_name().to_string(),
            format.wgsl_name().to_string(),
            access.wgsl_name().to_string(),
        ),
        Type::Ptr {
            address_space,
            elem,
            ..
        } => TypeKey::Ptr(format!("{:?}", address_space), Box::new(type_to_key(elem)?)),
        Type::ResourcePack { ident, .. } => {
            return Err(crate::parse::Error::unsupported(
                ident.span(),
                "resource-pack types do not have WGSL type keys",
            ));
        }
        Type::TypeParam { ident } => TypeKey::TypeParam(ident.to_string()),
        // Reuse the inner type's key: two instantiations are distinct iff
        // their inner types are distinct. The phantom wrapper adds no
        // distinguishing information of its own.
        Type::Phantom { elem, .. } => type_to_key(elem)?,
        Type::AssocType { ty, member, .. } => {
            TypeKey::Struct(mangle(&[&mangle_type(ty)?, &member.to_string()]))
        }
    })
}

/// Returns true if the type contains any unresolved `TypeParam`.
pub(crate) fn contains_type_param(ty: &Type) -> bool {
    match ty {
        Type::TypeParam { .. } => true,
        Type::Array { elem, .. }
        | Type::RuntimeArray { elem, .. }
        | Type::Atomic { elem, .. }
        | Type::Ptr { elem, .. }
        | Type::Phantom { elem, .. } => contains_type_param(elem),
        Type::AssocType { ty, .. } => contains_type_param(ty),
        Type::Struct { generic_args, .. } => generic_args
            .iter()
            .filter_map(GenericArg::as_type)
            .any(contains_type_param),
        Type::ResourcePack { .. } => false,
        Type::Scalar { .. }
        | Type::Vector { .. }
        | Type::Matrix { .. }
        | Type::Sampler { .. }
        | Type::SamplerComparison { .. }
        | Type::Texture { .. }
        | Type::TextureDepth { .. }
        | Type::TextureStorage { .. } => false,
    }
}

// ===== Associated type resolution =====
//
// After monomorphization, `Type::AssocType { ty, member }` projections
// may remain (e.g. `Self::Array` → `Id_f32::Array` after `Self` →
// `Id_f32` substitution). This pass builds an index of all
// `ImplItem::Type` aliases across all impl blocks in the module, then
// resolves every `Type::AssocType` to the concrete type from the index.
// Resolves transitively (e.g. `Something_f32::Array` → `f32::Array` →
// `[u32; 1]`) by iterating to fixpoint.

/// Build an index of `(self_ty_name, assoc_type_name) → Type` from all
/// `ImplItem::Type` in all impl blocks in the module.
fn build_assoc_type_index(module: &ItemMod) -> BTreeMap<(String, String), Type> {
    let mut index = BTreeMap::new();
    for item in &module.content {
        if let Item::Impl(impl_block) = item {
            let self_ty_name = self_ty_base_ident_string(&impl_block.self_ty)
                .or_else(|| mangle_type(&impl_block.self_ty).ok())
                .unwrap_or_else(|| {
                    panic!(
                        "impl block self_ty is not a named type: {}",
                        mangle_type(&impl_block.self_ty)
                            .unwrap_or_else(|_| "<unmangleable>".to_string())
                    )
                });
            for ii in &impl_block.items {
                if let crate::parse::ImplItem::Type(t) = ii {
                    index.insert((self_ty_name.clone(), t.ident.to_string()), (*t.ty).clone());
                }
            }
        }
    }
    index
}

/// Resolve the base name of a `Type` for assoc-type lookup.
/// This is the string used as a key in the assoc-type index.
fn type_name_for_assoc(ty: &Type) -> Option<String> {
    match ty {
        Type::Struct {
            ident,
            generic_args,
            ..
        } => {
            if generic_args.is_empty() {
                Some(ident.to_string())
            } else {
                // Mangled generic struct name (e.g. Something_f32). Only
                // `Type` elements carry nested names; const slots have no
                // nested types to key (they spell through their own value
                // mangling at the sites that compose full names).
                let mut components = vec![ident.to_string()];
                for arg in generic_args {
                    if let GenericArg::Type(ta) = arg {
                        components.push(type_name_for_assoc(ta)?);
                    }
                }
                let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
                Some(mangle(&str_components))
            }
        }
        Type::Scalar { ty, .. } => Some(scalar_wgsl_name(ty).to_string()),
        Type::TypeParam { ident } => Some(ident.to_string()),
        // Concrete array bases (e.g. `<[u32; 4]>::Array` after `Self`
        // substitution inside array impl blocks) key the assoc-type index
        // by their mangled name, matching `build_assoc_type_index`'s
        // fallback for concrete array self types. A miss is a safe no-op —
        // the reference keeps rendering as a WGSL alias name.
        Type::Array { .. } => mangle_type(ty).ok(),
        // Std vector/matrix bases (e.g. `Self::Array` after the `Self`
        // substitution inside a `Vec2f`/`Mat2x3f` impl) key the index by
        // the same `mangle_type` spelling `build_assoc_type_index` uses
        // for its self types (`vec2f`, `mat2x3f`). Without this arm the
        // projection stays symbolic: the signature renders the alias
        // name, and the suffix pass cannot anchor literals through it
        // (wgsl-rs#230 follow-up).
        Type::Vector { .. } | Type::Matrix { .. } => mangle_type(ty).ok(),
        Type::AssocType { ty, member, .. } => {
            let inner = type_name_for_assoc(ty)?;
            Some(mangle(&[&inner, &member.to_string()]))
        }
        _ => None,
    }
}

/// WGSL name for a scalar type (for assoc-type lookup keys).
fn scalar_wgsl_name(s: &ScalarType) -> &'static str {
    match s {
        ScalarType::I32 => "i32",
        ScalarType::U32 => "u32",
        ScalarType::F32 => "f32",
        ScalarType::Bool => "bool",
    }
}

/// Resolve all `Type::AssocType` references in the module by looking
/// up the associated type index. Iterates to fixpoint for transitive
/// projections.
pub fn resolve_assoc_types(module: &mut ItemMod) -> Result<(), crate::parse::Error> {
    let index = build_assoc_type_index(module);
    if index.is_empty() {
        return Ok(());
    }

    // Iterate until no more AssocType nodes can be resolved.
    // Cap at a reasonable bound to prevent infinite loops from
    // cyclic associated type definitions (e.g. `type A = B::X;`
    // / `type X = A::Y;`).
    const MAX_ITERATIONS: usize = 32;
    for _ in 0..MAX_ITERATIONS {
        let mut resolved_any = false;
        for item in &mut module.content {
            if resolve_assoc_types_in_item(item, &index) {
                resolved_any = true;
            }
        }
        if !resolved_any {
            return Ok(());
        }
    }

    Err(crate::parse::Error::unsupported(
        proc_macro2::Span::call_site(),
        "cyclic associated type definition detected — associated type projections could not be \
         resolved within 32 iterations. Check for circular `type` aliases across impl blocks."
            .to_string(),
    ))
}

/// Resolve `Type::AssocType` in a single item. Returns true if any
/// resolution occurred.
fn resolve_assoc_types_in_item(item: &mut Item, index: &BTreeMap<(String, String), Type>) -> bool {
    match item {
        Item::Fn(f) => {
            let mut changed = false;
            for arg in f.inputs.iter_mut() {
                if resolve_assoc_type(&mut arg.ty, index) {
                    changed = true;
                }
            }
            if let ReturnType::Type { ty, .. } = &mut f.return_type
                && resolve_assoc_type(ty, index)
            {
                changed = true;
            }
            if resolve_assoc_in_block(&mut f.block, index) {
                changed = true;
            }
            changed
        }
        Item::Struct(s) => {
            let mut changed = false;
            for field in s.fields.named.iter_mut() {
                if resolve_assoc_type(&mut field.ty, index) {
                    changed = true;
                }
            }
            changed
        }
        Item::Impl(i) => {
            let mut changed = false;
            for ii in &mut i.items {
                match ii {
                    crate::parse::ImplItem::Fn(f) => {
                        for arg in f.inputs.iter_mut() {
                            if resolve_assoc_type(&mut arg.ty, index) {
                                changed = true;
                            }
                        }
                        if let ReturnType::Type { ty, .. } = &mut f.return_type
                            && resolve_assoc_type(ty, index)
                        {
                            changed = true;
                        }
                        if resolve_assoc_in_block(&mut f.block, index) {
                            changed = true;
                        }
                    }
                    crate::parse::ImplItem::Const(c) => {
                        if resolve_assoc_type(&mut c.ty, index) {
                            changed = true;
                        }
                        if resolve_assoc_in_expr(&mut c.expr, index) {
                            changed = true;
                        }
                    }
                    crate::parse::ImplItem::Type(t) => {
                        if resolve_assoc_type(&mut t.ty, index) {
                            changed = true;
                        }
                    }
                }
            }
            changed
        }
        _ => false,
    }
}

/// Resolve `Type::AssocType` in a type tree. Returns true if any
/// resolution occurred.
fn resolve_assoc_type(ty: &mut Type, index: &BTreeMap<(String, String), Type>) -> bool {
    let mut changed = false;
    match ty {
        Type::AssocType {
            ty: base, member, ..
        } => {
            // First, try to resolve the base type itself (it may be an
            // AssocType that needs resolving first).
            if resolve_assoc_type(base, index) {
                changed = true;
            }
            // Now try to resolve this AssocType.
            if let Some(base_name) = type_name_for_assoc(base)
                && let Some(concrete) = index.get(&(base_name, member.to_string()))
            {
                *ty = concrete.clone();
                // Recurse into the replacement in case it contains
                // more AssocType nodes.
                resolve_assoc_type(ty, index);
                return true;
            }
        }
        Type::Struct { generic_args, .. } => {
            for arg in generic_args.iter_mut() {
                if let GenericArg::Type(ta) = arg
                    && resolve_assoc_type(ta, index)
                {
                    changed = true;
                }
            }
        }
        Type::Array { elem, len, .. } => {
            if resolve_assoc_type(elem, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(len, index) {
                changed = true;
            }
        }
        Type::RuntimeArray { elem, .. }
        | Type::Atomic { elem, .. }
        | Type::Ptr { elem, .. }
        | Type::Phantom { elem, .. } => {
            if resolve_assoc_type(elem, index) {
                changed = true;
            }
        }
        _ => {}
    }
    changed
}

/// Resolve `Type::AssocType` in all statements in a block.
fn resolve_assoc_in_block(block: &mut Block, index: &BTreeMap<(String, String), Type>) -> bool {
    let mut changed = false;
    for stmt in block.stmt.iter_mut() {
        if resolve_assoc_in_stmt(stmt, index) {
            changed = true;
        }
    }
    changed
}

fn resolve_assoc_in_stmt(stmt: &mut Stmt, index: &BTreeMap<(String, String), Type>) -> bool {
    let mut changed = false;
    match stmt {
        Stmt::Local(local) => {
            if let Some((_, t)) = &mut local.ty
                && resolve_assoc_type(t, index)
            {
                changed = true;
            }
            if let Some(init) = &mut local.init
                && resolve_assoc_in_expr(&mut init.expr, index)
            {
                changed = true;
            }
        }
        Stmt::Const(c) => {
            if resolve_assoc_type(&mut c.ty, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(&mut c.expr, index) {
                changed = true;
            }
        }
        Stmt::Assignment { lhs, rhs, .. } | Stmt::CompoundAssignment { lhs, rhs, .. } => {
            if resolve_assoc_in_expr(lhs, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(rhs, index) {
                changed = true;
            }
        }
        Stmt::While {
            condition, body, ..
        } => {
            if resolve_assoc_in_expr(condition, index) {
                changed = true;
            }
            if resolve_assoc_in_block(body, index) {
                changed = true;
            }
        }
        Stmt::Loop { body, .. } => {
            if resolve_assoc_in_block(body, index) {
                changed = true;
            }
        }
        Stmt::Expr { expr, .. } => {
            if resolve_assoc_in_expr(expr, index) {
                changed = true;
            }
        }
        Stmt::If(i) => {
            if resolve_assoc_in_expr(&mut i.condition, index) {
                changed = true;
            }
            if resolve_assoc_in_block(&mut i.then_block, index) {
                changed = true;
            }
            if let Some(eb) = &mut i.else_branch {
                match &mut eb.body {
                    crate::parse::ElseBody::Block(b) => {
                        if resolve_assoc_in_block(b, index) {
                            changed = true;
                        }
                    }
                    crate::parse::ElseBody::If(inner) => {
                        if resolve_assoc_in_stmt(&mut Stmt::If(inner.clone()), index) {
                            changed = true;
                        }
                    }
                }
            }
        }
        Stmt::For(f) => {
            if let Some((_, t)) = &mut f.ty
                && resolve_assoc_type(t, index)
            {
                changed = true;
            }
            if resolve_assoc_in_expr(&mut f.from, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(&mut f.to, index) {
                changed = true;
            }
            if resolve_assoc_in_block(&mut f.body, index) {
                changed = true;
            }
        }
        Stmt::Switch(sw) => {
            if resolve_assoc_in_expr(&mut sw.selector, index) {
                changed = true;
            }
            for arm in sw.arms.iter_mut() {
                for sel in &mut arm.selectors {
                    if let crate::parse::CaseSelector::Expr(e) = sel
                        && resolve_assoc_in_expr(e, index)
                    {
                        changed = true;
                    }
                }
                if resolve_assoc_in_block(&mut arm.body, index) {
                    changed = true;
                }
            }
        }
        Stmt::Block(b) => {
            if resolve_assoc_in_block(b, index) {
                changed = true;
            }
        }
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
            ..
        } => {
            if resolve_assoc_in_expr(src, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(src_offset, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(dest, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(dest_offset, index) {
                changed = true;
            }
            if resolve_assoc_in_expr(size, index) {
                changed = true;
            }
        }
        Stmt::Macro { .. }
        | Stmt::Break { .. }
        | Stmt::Continue { .. }
        | Stmt::Discard { .. }
        | Stmt::Return { .. } => {}
    }
    changed
}

fn resolve_assoc_in_expr(expr: &mut Expr, index: &BTreeMap<(String, String), Type>) -> bool {
    // Expressions don't contain Type::AssocType directly, but they may
    // contain casts with type arguments or struct constructors with
    // type args that contain AssocType. Walk recursively.
    let mut changed = false;
    match expr {
        Expr::Cast { ty, .. } => {
            if resolve_assoc_type(ty, index) {
                changed = true;
            }
        }
        Expr::Struct { generic_args, .. } => {
            for arg in generic_args.iter_mut() {
                if let GenericArg::Type(ta) = arg
                    && resolve_assoc_type(ta, index)
                {
                    changed = true;
                }
            }
        }
        Expr::ZeroValueArray { elem_type, .. } => {
            if resolve_assoc_type(elem_type, index) {
                changed = true;
            }
        }
        _ => {}
    }
    // Also walk into nested expressions
    // (The default walk would handle this, but we're not using the
    // visitor here. For now, handle the common cases above.)
    changed
}

#[cfg(test)]
mod test {
    use crate::{
        ir_convert,
        parse::{Item, ItemMod},
    };

    /// Helper: parse a module, run monomorphization, return the WGSL
    /// string produced by the IR pipeline.
    fn mono_wgsl(input: syn::ItemMod) -> String {
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        super::run(&mut wgsl_module).unwrap();
        // Resolve associated type projections, mirroring the `go_wgsl`
        // pipeline order (lib.rs: `run` -> `resolve_assoc_types`) so unit
        // tests cover the resolution pass too.
        super::resolve_assoc_types(&mut wgsl_module).unwrap();
        let ir_items = ir_convert::items_from_parse(&wgsl_module.content)
            .expect("parse -> IR conversion should succeed for monomorphized output");
        wgsl_rs_ir::render_items(&ir_items)
    }

    /// Helper: parse a module, run monomorphization, expect an error.
    fn mono_err(input: syn::ItemMod) -> String {
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        match super::run(&mut wgsl_module) {
            Ok(_) => panic!("expected an error from monomorphization, got Ok"),
            Err(e) => format!("{e}"),
        }
    }

    #[test]
    fn compiled_instances_record_provenance() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Pair<T> {
                    pub a: T,
                    pub b: T,
                }

                impl<T: Copy> Pair<T> {
                    pub fn first(s: Self) -> T {
                        s.a
                    }
                    pub fn my_func<X: Copy>(data: Self, x: X) -> X {
                        x
                    }
                }

                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn calls() -> u32 {
                    identity::<f32>(1.0);
                    let p = Pair::<f32> { a: 1.0, b: 2.0 };
                    Pair::<f32>::my_func::<u32>(p, 7u32)
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        let result = super::run(&mut wgsl_module).unwrap();
        let records = result.compiled_instances;
        assert!(
            records.contains(&("identity_f32".to_string(), "identity".to_string())),
            "fn template instance record missing, got: {records:?}"
        );
        assert!(
            records.contains(&("Pair_f32".to_string(), "Pair".to_string())),
            "struct instance record missing, got: {records:?}"
        );
        assert!(
            records.contains(&("_1Pair_f32_first".to_string(), "Pair".to_string())),
            "struct impl member record missing, got: {records:?}"
        );
        assert!(
            records.contains(&(
                "_1Pair_f32__1my_func_u32".to_string(),
                "Pair_f32".to_string()
            )),
            "method instance record missing, got: {records:?}"
        );
    }

    #[test]
    fn mono_simple() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn caller() -> f32 {
                    identity::<f32>(1.0)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn identity_f32("),
            "Expected monomorphized fn identity_f32, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("identity_f32(1.0"),
            "Expected rewritten call site, got:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("fn identity("),
            "Generic template should be removed, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_transitive() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<T>(x: T) -> T {
                    x
                }

                pub fn outer<T>(x: T) -> T {
                    inner::<T>(x)
                }

                pub fn root() -> f32 {
                    outer::<f32>(1.0)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn outer_f32("),
            "Expected outer_f32, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn inner_f32("),
            "Expected inner_f32 from transitive instantiation, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_multiple_instantiations() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn use_both() -> f32 {
                    let a = identity::<f32>(1.0);
                    let b = identity::<u32>(1u32);
                    a
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn identity_f32("),
            "Expected identity_f32, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn identity_u32("),
            "Expected identity_u32, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_dedup() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn caller() -> f32 {
                    let a = identity::<f32>(1.0);
                    let b = identity::<f32>(2.0);
                    a
                }
            }
        };
        let wgsl = mono_wgsl(input);
        // Should only generate one identity_f32, not two
        let count = wgsl.matches("fn identity_f32(").count();
        assert_eq!(count, 1, "Expected exactly 1 identity_f32, got {count}");
    }

    #[test]
    fn method_template_removed_output_keeps_siblings() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct MyStruct { pub v: f32 }

                impl MyStruct {
                    pub fn scale(x: f32) -> f32 { x }

                    pub fn identity<T>(x: T) -> T { x }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn MyStruct_scale("),
            "Concrete sibling method must survive, got:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("identity"),
            "Method template must be removed until instantiated, got:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("TypeParam"),
            "No TypeParam must reach rendered WGSL, got:\n{wgsl}"
        );
    }

    #[test]
    fn method_template_bare_call_is_error() {
        // A bare call to a generic method renders the un-mangled name that
        // fails WGSL validation far from the mistake — same rule as generic
        // struct methods (wgsl-rs#237).
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct MyStruct { pub v: f32 }

                impl MyStruct {
                    pub fn identity<T>(x: T) -> T { x }
                }

                pub fn caller(x: f32) -> f32 {
                    MyStruct::identity(x)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("calling generic method 'MyStruct::identity' requires generic arguments"),
            "Expected the missing-turbofish method-call error, got: {err}"
        );
        assert!(
            err.contains("MyStruct::<T>::identity(...)"),
            "Expected the error hint to name the turbofish spelling, got: {err}"
        );
    }

    #[test]
    fn method_template_duplicate_name_is_error() {
        // Two impl blocks on the same type both defining a generic method
        // with the same name would emit colliding specializations.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct MyStruct { pub v: f32 }

                impl MyStruct {
                    pub fn identity<T>(x: T) -> T { x }
                }

                impl MyStruct {
                    pub fn identity<U>(y: U) -> U { y }
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("duplicate generic method"),
            "Expected the duplicate generic-method error, got: {err}"
        );
    }

    #[test]
    fn method_template_instantiates_from_turbofish_call() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn add<U>(x: U, y: U) -> U { x + y }
                }

                pub fn caller() -> u32 {
                    Counter::add::<u32>(1u32, 2u32)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn Counter_add_u32("),
            "Expected the instantiated method fn, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("Counter_add_u32(1u, 2u)"),
            "Expected the rewritten call site, got:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("add::<"),
            "No method turbofish may survive to WGSL, got:\n{wgsl}"
        );
    }

    #[test]
    fn method_template_instantiation_dedups() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn add<U>(x: U, y: U) -> U { x + y }
                }

                pub fn caller() -> u32 {
                    let a = Counter::add::<u32>(1u32, 2u32);
                    let b = Counter::add::<u32>(3u32, 4u32);
                    let c = Counter::add::<i32>(1, 2);
                    a + b + c
                }
            }
        };
        let wgsl = mono_wgsl(input);
        let u32_count = wgsl.matches("fn Counter_add_u32(").count();
        assert_eq!(
            u32_count, 1,
            "Expected exactly 1 Counter_add_u32, got {u32_count}"
        );
        assert!(
            wgsl.contains("fn Counter_add_i32("),
            "Expected the second instantiation, got:\n{wgsl}"
        );
    }

    #[test]
    fn generic_impl_method_with_self_instantiates() {
        // The crabslab shape from the bead: `{impl<T> MyStruct<T> {
        // fn my_func<X: Copy>(data: Self) -> X }}`. Struct-level subs
        // (T, Self) and method-level subs (X) are applied together.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Wrapper<T> { pub v: T }

                impl<T> Wrapper<T> {
                    pub fn unwrap_or<X>(data: Self, x: X) -> X { x }
                }

                pub fn caller() -> u32 {
                    let w = Wrapper::<f32> { v: 1.0 };
                    Wrapper::<f32>::unwrap_or::<u32>(w, 1u32)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("struct Wrapper_f32"),
            "Expected the instantiated struct, got:\n{wgsl}"
        );
        // mangle(["Wrapper_f32", "unwrap_or", "u32"]) escapes the
        // underscore-containing components.
        assert!(
            wgsl.contains("_1Wrapper_f32__1unwrap_or_u32("),
            "Expected the instantiated method fn with the instance prefix, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("(data: Wrapper_f32, x: u32)"),
            "Expected `Self` to resolve to the struct instance in the signature, got:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("TypeParam"),
            "No TypeParam may reach rendered WGSL, got:\n{wgsl}"
        );
    }

    #[test]
    fn generic_impl_method_missing_method_turbofish_is_error() {
        // Struct args present but the method turbofish forgotten: loud
        // error at macro time, never an un-mangled identifier (wgsl-rs#237
        // pattern).
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Wrapper<T> { pub v: T }

                impl<T> Wrapper<T> {
                    pub fn unwrap_or<X>(data: Self, x: X) -> X { x }
                }

                pub fn caller(w: Wrapper<f32>) -> u32 {
                    Wrapper::<f32>::unwrap_or(w, 1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("calling generic method 'Wrapper::unwrap_or' requires generic arguments"),
            "Expected the missing method-turbofish error, got: {err}"
        );
        assert!(
            err.contains("Wrapper::<T>::unwrap_or::<...>(...)"),
            "Expected the error hint to name the turbofish spelling, got: {err}"
        );
    }

    #[test]
    fn generic_method_turbofish_on_non_generic_method_is_error() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn bump(x: u32) -> u32 { x }
                }

                pub fn caller() -> u32 {
                    Counter::bump::<u32>(1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("'Counter::bump' is not a method with generic parameters"),
            "Expected the non-generic-method error, got: {err}"
        );
    }

    #[test]
    fn method_template_call_with_template_params_instantiates_same_module() {
        // A generic method called from a template body with the enclosing
        // template's parameters: the method args substitute when the
        // enclosing fn template instantiates, the call-site discovery
        // enqueues the method instantiation, and the same-module pipeline
        // emits and rewrites everything at macro time (wgslrs-17.6).
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn add<U>(x: U, y: U) -> U { x + y }
                }

                pub fn go<T>(x: T, y: T) -> T {
                    Counter::add::<T>(x, y)
                }

                pub fn caller() -> u32 {
                    go::<u32>(1u32, 2u32)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn Counter_add_u32("),
            "Expected the instantiated method, got:\\n{wgsl}"
        );
        assert!(
            wgsl.contains("Counter_add_u32(x, y)"),
            "Expected the rewritten call site inside the inferred go_u32, got:\\n{wgsl}"
        );
        assert!(
            !wgsl.contains("Counter::add::<T>"),
            "No symbolic method call may survive to WGSL, got:\\n{wgsl}"
        );
    }

    #[test]
    fn method_template_call_with_struct_turbofish_inside_template_is_fenced() {
        // A call chained through a struct template's turbofish
        // (`Wrapper::<T>::method::<X>`) needs a struct-instance + method
        // instantiation chain the runtime does not do yet: loud fence
        // (wgslrs-17.6 keeps this v1 boundary pinned).
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Wrapper<T> { pub v: T }

                impl<T> Wrapper<T> {
                    pub fn unwrap_or<X>(data: Self, x: X) -> X { x }
                }

                pub fn go<T>(x: T) -> T {
                    let w = Wrapper::<T> { v: x };
                    Wrapper::<T>::unwrap_or::<f32>(w, 1.0)
                }

                pub fn caller() -> f32 {
                    go::<u32>(1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("requires every method-level generic argument to be a bare reference to"),
            "Expected the shipped-template fence, got: {err}"
        );
        assert!(
            err.contains("'Wrapper::unwrap_or'"),
            "Expected the fence to name the offending method, got: {err}"
        );
    }

    #[test]
    fn method_template_call_with_unmapped_args_is_fenced() {
        // A method call whose args do not all map onto the enclosing
        // template's params stays fenced: the runtime instantiator has no
        // literal-to-symbolic direction.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn mix<A, B>(a: A, b: B) -> u32 { 0u32 }
                }

                pub fn go<T>(x: T) -> u32 {
                    Counter::mix::<T, f32>(x, 1.0)
                }

                pub fn caller() -> u32 {
                    go::<u32>(1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("mixing mapped slots with concrete arguments is not yet expressible"),
            "Expected the shipped-template fence for unmapped args, got: {err}"
        );
        assert!(
            err.contains("'Counter::mix'"),
            "Expected the fence to name the offending method, got: {err}"
        );
    }

    #[test]
    fn method_template_concrete_call_inside_template_instantiates() {
        // A CONCRETE method-turbofish call inside a template body is
        // resolved at shipping time: instantiated eagerly and the call site
        // rewritten, so the template stays routable.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn add<U>(x: U, y: U) -> U { x + y }
                }

                pub fn go<T>(x: T) -> T {
                    Counter::add::<u32>(x, x);
                    x
                }

                pub fn caller() -> u32 {
                    go::<u32>(1u32) + go::<i32>(2)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn Counter_add_u32("),
            "Expected the eagerly instantiated method, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("Counter_add_u32("),
            "Expected the rewritten call site(s), got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn go_u32(") || wgsl.contains("fn go_i32("),
            "Expected the enclosing template instances, got:\n{wgsl}"
        );
    }

    #[test]
    fn method_template_macro_args_get_substituted() {
        // Statement macros carry opaque argument strings; the instantiated
        // method's macro arguments must receive the concrete type so
        // extensions lowering the macro (crabslab's `slab_read!`) see the
        // substituted spelling.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Counter { pub n: u32 }

                impl Counter {
                    pub fn read<T>(x: u32) -> u32 {
                        ext_read!(T, x);
                        x
                    }
                }

                pub fn caller() -> u32 {
                    Counter::read::<f32>(1u32)
                }
            }
        };
        let mut module = ItemMod::try_from(&input).unwrap();
        super::run(&mut module).unwrap();
        let mut found = None;
        for item in &module.content {
            if let Item::Fn(f) = item
                && f.ident == "Counter_read_f32"
            {
                for stmt in &f.block.stmt {
                    if let crate::parse::Stmt::Macro { name, args, .. } = stmt {
                        assert_eq!(name, "ext_read");
                        assert!(
                            args.contains("f32"),
                            "expected the macro args to receive the instantiated type, got: {args}"
                        );
                        assert!(
                            !args.contains("T,"),
                            "expected the type parameter to be substituted away, got: {args}"
                        );
                        found = Some(args.clone());
                    }
                }
            }
        }
        assert!(
            found.is_some(),
            "expected the instantiated Counter_read_f32 fn carrying its macro statement"
        );
    }

    #[test]
    fn method_template_call_via_underscored_type_escapes() {
        // An impl on a type with an underscore escapes through the bijective
        // mangler on both the definition and the call site.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct My_Box { pub n: u32 }

                impl My_Box {
                    pub fn get<U>(x: U) -> U { x }
                }

                pub fn caller() -> u32 {
                    My_Box::get::<u32>(1u32)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        // mangle(["My_Box", "get", "u32"]) -> "_1My_Box_get_u32".
        assert!(
            wgsl.contains("fn _1My_Box_get_u32("),
            "Expected the escaped instantiation, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("_1My_Box_get_u32(1"),
            "Expected the escaped rewritten call site, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_no_type_params_after() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn caller() -> f32 {
                    identity::<f32>(1.0)
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        super::run(&mut wgsl_module).unwrap();

        // Verify no Item::Fn with non-empty type_params
        for item in &wgsl_module.content {
            if let Item::Fn(f) = item {
                assert!(
                    f.type_params.is_empty(),
                    "Found fn '{}' with unresolved type_params",
                    f.ident
                );
            }
        }
    }

    #[test]
    fn mono_name_collision() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn foo<T>(x: T) -> T {
                    x
                }

                pub fn foo_f32(x: f32) -> f32 {
                    x
                }

                pub fn caller() -> f32 {
                    foo::<f32>(1.0)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("collides"),
            "Expected collision error, got: {err}"
        );
    }

    #[test]
    fn mono_multi_type_params() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn pair<T, U>(a: T, b: U) -> T {
                    a
                }

                pub fn caller() -> f32 {
                    pair::<f32, u32>(1.0, 1u32)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn pair_f32_u32("),
            "Expected pair_f32_u32, got:\n{wgsl}"
        );
    }

    #[test]
    fn trait_impl_generates_wgsl() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Doubler {
                    fn double(x: f32) -> f32;
                }

                impl Doubler for f32 {
                    pub fn double(x: f32) -> f32 {
                        x + x
                    }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn f32_double("),
            "Trait impl should generate f32_double, got:\n{wgsl}"
        );
    }

    #[test]
    fn trait_impl_for_array_generates_wgsl() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Zeroable {
                    fn zero() -> Self;
                }

                impl Zeroable for [u32; 4] {
                    fn zero() -> [u32; 4] {
                        [0u32, 0u32, 0u32, 0u32]
                    }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        // [u32; 4] mangles to `array_u32_4`, which has 2 underscores so
        // the outer mangle escapes it as `_2array_u32_4`.
        assert!(
            wgsl.contains("fn _2array_u32_4_zero("),
            "Array trait impl should generate _2array_u32_4_zero, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_with_array_trait_impl() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Zeroable {
                    fn zero() -> Self;
                }

                impl Zeroable for [u32; 4] {
                    fn zero() -> [u32; 4] {
                        [0u32, 0u32, 0u32, 0u32]
                    }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("_2array_u32_4_zero"),
            "Array trait impl should generate _2array_u32_4_zero, got:\n{wgsl}"
        );
    }

    /// A generic array impl's associated type aliases are monomorphized
    /// into module-scope WGSL `alias` declarations, mirroring the struct
    /// impl path (wgsl-rs#144).
    #[test]
    fn mono_generic_array_impl_assoc_type_alias() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Slab {
                    type Array;
                    fn zero() -> Self;
                }

                impl Slab for u32 {
                    type Array = [u32; 1];
                    fn zero() -> u32 {
                        0u32
                    }
                }

                impl<T: Slab> Slab for [T; 4] {
                    type Array = [T; 4];
                    fn zero() -> Self::Array {
                        [T::zero(), T::zero(), T::zero(), T::zero()]
                    }
                }

                pub fn use_it() -> u32 {
                    let a: [u32; 4] = <[u32; 4]>::zero();
                    a[0]
                }
            }
        };
        let wgsl = mono_wgsl(input);
        // `array_u32_4` contains 2 underscores, so composing it with the
        // alias member name escapes it as `_2array_u32_4_Array`.
        assert!(
            wgsl.contains("alias _2array_u32_4_Array = array<u32, 4>;"),
            "Expected array impl assoc type alias to be emitted, got:\n{wgsl}"
        );
        // The scalar impl's alias renders alongside it (no mangling
        // escape needed: `u32` has no underscores).
        assert!(
            wgsl.contains("alias u32_Array = array<u32, 1>;"),
            "Expected scalar impl assoc type alias to be emitted, got:\n{wgsl}"
        );
        // The method still monomorphizes alongside the alias.
        assert!(
            wgsl.contains("_2array_u32_4_zero"),
            "Expected monomorphized array method, got:\n{wgsl}"
        );
        // The `Self::Array` return type resolves to the concrete array
        // type via `resolve_assoc_types` (the `Type::Array` arm in
        // `type_name_for_assoc`) — deleting that arm renders the symbolic
        // alias name here and fails this assertion.
        assert!(
            wgsl.contains("fn _2array_u32_4_zero() -> array<u32, 4>"),
            "Expected the Self::Array return type to resolve to the concrete array type, \
             got:\n{wgsl}"
        );
    }

    /// `Self::Array` in an impl on a std vector self type resolves through
    /// the assoc-type index: the index keys impls by `mangle_type(self_ty)`
    /// (`vec2f`), so the lookup must agree (wgsl-rs#230 follow-up).
    /// Without resolution the signature renders the symbolic alias name
    /// and the suffix pass cannot anchor literals through it.
    #[test]
    fn mono_vector_impl_assoc_type_resolves() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Slab {
                    type Array;
                    fn to_array(data: Self) -> Self::Array;
                }

                impl Slab for Vec2f {
                    type Array = [u32; 2];
                    fn to_array(data: Self) -> Self::Array {
                        [bitcast_u32(data.x), bitcast_u32(data.y)]
                    }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn vec2f__1to_array(data: vec2f) -> array<u32, 2>"),
            "expected Self::Array to resolve to the concrete array type, got:\n{wgsl}"
        );
    }

    /// `Self::Array` on a matrix self type resolves through the same
    /// index — the Matrix arm of `type_name_for_assoc` keys by the
    /// `mangle_type` spelling `build_assoc_type_index` uses (`mat2x3f`)
    /// (wgsl-rs#230 follow-up).
    #[test]
    fn mono_matrix_impl_assoc_type_resolves() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Slab {
                    type Array;
                    fn to_array(data: Self) -> Self::Array;
                }

                impl Slab for Mat2x3f {
                    type Array = [u32; 6];
                    fn to_array(data: Self) -> Self::Array {
                        [0u32, 0u32, 0u32, 0u32, 0u32, 0u32]
                    }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn mat2x3f__1to_array(data: mat2x3f) -> array<u32, 6>"),
            "expected the matrix Self::Array to resolve to array<u32, 6>, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_with_trait_impl() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub trait Doubler {
                    fn double(x: Self) -> Self;
                }

                impl Doubler for f32 {
                    pub fn double(x: f32) -> f32 {
                        x + x
                    }
                }

                pub fn apply<T: Doubler>(x: T) -> T {
                    T::double(x)
                }

                pub fn go() -> f32 {
                    apply::<f32>(1.0)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn f32_double("),
            "Trait impl should generate f32_double, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn apply_f32("),
            "Generic fn should monomorphize to apply_f32, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("f32_double("),
            "Monomorphized apply_f32 should call f32_double, got:\n{wgsl}"
        );
    }

    #[test]
    fn trait_impl_collision_detected() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Foo {}

                impl Foo {
                    pub fn bar() -> f32 {
                        1.0
                    }
                }

                pub trait Baz {
                    fn bar() -> f32;
                }

                impl Baz for Foo {
                    pub fn bar() -> f32 {
                        2.0
                    }
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("duplicate"),
            "Expected collision error, got: {err}"
        );
    }

    #[test]
    fn mono_missing_turbofish_error() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn caller() -> f32 {
                    identity(1.0)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("requires generic arguments"),
            "Expected missing turbofish error, got: {err}"
        );
        assert!(
            err.contains("identity"),
            "Error should name the generic function, got: {err}"
        );
    }

    #[test]
    fn template_macro_generation() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn identity<T>(x: T) -> T {
                    x
                }

                pub fn caller() -> f32 {
                    identity::<f32>(1.0)
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        let result = super::run(&mut wgsl_module).unwrap();

        assert_eq!(result.template_macros.len(), 1, "Expected 1 template macro");
        let tmpl = &result.template_macros[0];
        assert_eq!(tmpl.fn_name, "identity");
        assert_eq!(tmpl.type_param_names, vec!["T"]);
        // The template's items should contain a single function whose
        // body still references the type parameter `T` directly via
        // Type::TypeParam (no string placeholders).
        assert_eq!(tmpl.items.len(), 1);
        let Item::Fn(f) = &tmpl.items[0] else {
            panic!(
                "expected Item::Fn for identity template, got: {:?}",
                tmpl.items.len()
            );
        };
        assert_eq!(f.ident.to_string(), "identity");
        // The argument type should be `Type::TypeParam { ident: "T" }`.
        let arg = f.inputs.first().expect("identity has 1 arg");
        assert!(matches!(
            &arg.ty,
            crate::parse::Type::TypeParam { ident } if ident == "T"
        ));
    }

    /// Render a struct template's shipped items to WGSL (the raw template,
    /// before runtime instantiation renames `Id` to `Id_f32`).
    fn render_struct_template(result: &super::MonoResult, name: &str) -> String {
        let tmpl = result
            .template_macros
            .iter()
            .find(|t| t.fn_name == name)
            .unwrap_or_else(|| panic!("expected a template named {name}"));
        let ir_items =
            ir_convert::items_from_parse(&tmpl.items).expect("template items must convert to IR");
        wgsl_rs_ir::render_items(&ir_items)
    }

    /// A struct template's shipped impl items must have every `Self`
    /// resolved to the template's base ident, and identity turbofish
    /// (`Id::<T>::method(...)`) cleared, so the runtime rename pass
    /// lands every reference on the concrete instantiation
    /// (wgsl-rs#236, wgsl-rs#237).
    #[test]
    fn struct_template_impl_items_resolve_self() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Id<T> {
                    pub index: u32,
                }

                impl<T> Id<T> {
                    pub fn new(index: u32) -> Self {
                        Id::<T> { index }
                    }

                    pub const NONE: Self = Id::<T> { index: 0u32 };

                    pub fn zero(id: Self) -> Self {
                        Self::new(id.index)
                    }

                    pub fn also_zero(id: Id<T>) -> Id<T> {
                        Id::<T>::new(id.index)
                    }
                }

                pub fn use_it() -> Id<f32> {
                    Id::<f32>::new(1u32)
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        let result = super::run(&mut wgsl_module).unwrap();
        let rendered = render_struct_template(&result, "Id");

        // `Self` must be resolved everywhere it can appear.
        assert!(
            !rendered.contains("Self"),
            "`Self` leaked into the shipped template:\n{rendered}"
        );
        // Type positions resolve to the base ident.
        assert!(
            rendered.contains("fn Id_new(index: u32) -> Id"),
            "expected the resolved return type, got:\n{rendered}"
        );
        assert!(
            rendered.contains("const Id_NONE: Id = Id(0u);"),
            "expected the const type and initializer to resolve, got:\n{rendered}"
        );
        // `Self::method()` calls resolve to the base-ident path.
        assert!(
            rendered.contains("Id_new(id.index)"),
            "expected the `Self::new` call to resolve, got:\n{rendered}"
        );
        // Identity turbofish is cleared: no `_T` suffix on the call.
        assert!(
            !rendered.contains("Id_new_T"),
            "identity turbofish leaked into the call name:\n{rendered}"
        );
        assert!(
            rendered.contains("Id_new(id.index)"),
            "expected the identity-turbofish call to render bare, got:\n{rendered}"
        );
    }

    /// Bare calls to a generic struct's methods are a compile error in
    /// concrete module code: they cannot be monomorphized because the
    /// concrete type arguments are unknowable (wgsl-rs#237).
    #[test]
    fn missing_turbofish_struct_method_call_is_error() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Id<T> {
                    pub index: u32,
                }

                impl<T> Id<T> {
                    pub fn new(index: u32) -> Self {
                        Id::<T> { index }
                    }
                }

                pub fn caller() -> Id<f32> {
                    Id::new(0u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("calling generic struct method 'Id::new' requires generic arguments"),
            "expected a missing-turbofish error, got: {err}"
        );
    }

    /// The same error fires inside generic fn template bodies, where the
    /// broken name previously rendered silently at instantiation time.
    #[test]
    fn missing_turbofish_in_template_body_is_error() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Id<T> {
                    pub index: u32,
                }

                impl<T> Id<T> {
                    pub fn new(index: u32) -> Self {
                        Id::<T> { index }
                    }
                }

                pub fn make<T>(index: u32) -> Id<T> {
                    Id::new(index)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("calling generic struct method 'Id::new' requires generic arguments"),
            "expected a missing-turbofish error from the template body, got: {err}"
        );
    }

    /// Bare associated-constant paths on a generic struct render the
    /// un-mangled name and are rejected the same way (wgsl-rs#237).
    #[test]
    fn missing_turbofish_associated_const_is_error() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Id<T> {
                    pub index: u32,
                }

                impl<T> Id<T> {
                    pub const NONE: Self = Id::<T> { index: 0u32 };
                }

                pub fn caller() -> Id<f32> {
                    Id::NONE
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("associated constant 'Id::NONE'"),
            "expected an associated-constant missing-turbofish error, got: {err}"
        );
    }

    /// Control: `Self::method(...)` inside a generic impl block is fine —
    /// it resolves through the struct template's own rename and must not
    /// trip the missing-turbofish check.
    #[test]
    fn self_method_call_in_generic_impl_is_not_error() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Id<T> {
                    pub index: u32,
                }

                impl<T> Id<T> {
                    pub fn new(index: u32) -> Self {
                        Id::<T> { index }
                    }

                    pub fn zero() -> Self {
                        Self::new(0u32)
                    }

                    pub fn magic() -> u32 {
                        Self::MAGIC
                    }
                    pub const MAGIC: u32 = 7u32;
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        super::run(&mut wgsl_module)
            .expect("`Self::` references inside a generic impl must not error");
    }

    #[test]
    fn template_records_turbofish_dependency() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<T>(x: T) -> T {
                    x
                }

                pub fn outer<T>(x: T) -> T {
                    inner::<T>(x)
                }

                pub fn caller() -> f32 {
                    outer::<f32>(1.0)
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        let result = super::run(&mut wgsl_module).unwrap();

        // Find the template for `outer`.
        let outer_tmpl = result
            .template_macros
            .iter()
            .find(|t| t.fn_name == "outer")
            .expect("Expected template for 'outer'");

        // The template should record the turbofish call via the
        // `dependencies` list (a single dependency `inner` mapped from
        // outer's 0th type param).
        assert_eq!(outer_tmpl.dependencies.len(), 1);
        assert_eq!(outer_tmpl.dependencies[0].callee, "inner");
        assert_eq!(outer_tmpl.dependencies[0].type_param_mapping, vec![0]);
    }

    #[test]
    fn template_dependency_metadata() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<T>(x: T) -> T {
                    x
                }

                pub fn outer<T>(x: T) -> T {
                    inner::<T>(x)
                }

                pub fn caller() -> f32 {
                    outer::<f32>(1.0)
                }
            }
        };
        let mut wgsl_module = ItemMod::try_from(&input).unwrap();
        let result = super::run(&mut wgsl_module).unwrap();

        let outer_tmpl = result
            .template_macros
            .iter()
            .find(|t| t.fn_name == "outer")
            .expect("Expected template for 'outer'");

        // outer depends on inner, with T mapped to outer's 0th param
        assert_eq!(outer_tmpl.dependencies.len(), 1);
        assert_eq!(outer_tmpl.dependencies[0].callee, "inner");
        assert_eq!(outer_tmpl.dependencies[0].type_param_mapping, vec![0]);

        // inner has no dependencies
        let inner_tmpl = result
            .template_macros
            .iter()
            .find(|t| t.fn_name == "inner")
            .expect("Expected template for 'inner'");
        assert!(inner_tmpl.dependencies.is_empty());
    }

    #[test]
    fn template_dependency_concrete_type_arg_rejected() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<U>(x: U) -> U {
                    x
                }

                pub fn outer<T>(x: T) -> T {
                    let y: f32 = inner::<f32>(1.0);
                    let _keep = y;
                    x
                }

                pub fn caller() -> u32 {
                    outer::<u32>(1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("concrete dependency type arguments are not supported yet"),
            "Expected dependency mapping error, got: {err}"
        );
    }

    #[test]
    fn template_dependency_const_args_rejected() {
        // A dep call carrying const arguments would have them silently
        // discarded at IR conversion (the IR keeps no call-level const
        // slot), baking different consts into the provider's macro-time
        // instance than the runtime one: loud, at record time.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<U, const N: u32>(x: U) -> U {
                    x
                }

                pub fn outer<T>(x: T) -> T {
                    let y = inner::<T, 5u32>(x);
                    let _keep = y;
                    x
                }

                pub fn caller() -> u32 {
                    outer::<u32>(1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("must not carry const arguments"),
            "Expected const args on dependency call error, got: {err}"
        );
    }

    #[test]
    fn template_dependency_const_generic_target_rejected() {
        // The callee carries a const parameter that a runtime
        // instantiation has no mapping to bind: record time is where
        // this fails loudly, before a no-const instance could leak a
        // param ident into WGSL.
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<U, const N: u32>(x: U) -> U {
                    x
                }

                pub fn outer<T>(x: T) -> T {
                    inner::<T>(x)
                }

                pub fn caller() -> u32 {
                    outer::<u32>(1u32)
                }
            }
        };
        let err = mono_err(input);
        assert!(
            err.contains("const-generic template dependency 'inner' is not supported"),
            "Expected const-generic dependency target error, got: {err}"
        );
    }

    #[test]
    fn mangle_type_matches_ir_type_to_ident() {
        // Byte-identical instance-name composition across the macro
        // boundary: `mangle_type` names macro-time instances, the IR
        // crate's `type_to_ident` composes runtime instance names. The
        // mirror list lives in `crates/wgsl-rs-ir/src/substitute.rs`
        // (`type_to_ident_matches_mangle_type`) — add both or neither.
        use wgsl_rs_ir as ir;

        let arr: syn::Type = syn::parse_quote!([f32; 4]);
        let arr_named_len: syn::Type = syn::parse_quote!([u32; N]);
        let ptr_ty: syn::Type = syn::parse_quote!(ptr<function, f32>);
        // Texture spellings as users write them in Rust source (the
        // Rust-name forms; the WGSL spellings parse as plain user types).
        let tex_ty: syn::Type = syn::parse_quote!(Texture2D<f32>);
        let tex_cube_array: syn::Type = syn::parse_quote!(TextureCubeArray<f32>);
        let depth_ty: syn::Type = syn::parse_quote!(TextureDepth2D);
        let storage_ty: syn::Type = syn::parse_quote!(TextureStorage2D<Rgba8unorm, ReadWrite>);

        let cases: &[(&syn::Type, ir::Type, &str)] = &[
            (
                &arr,
                ir::Type::Array {
                    elem: Box::new(ir::Type::Scalar(ir::ScalarType::F32)),
                    len: ir::Expr::Lit(ir::Lit::Int {
                        digits: "4".into(),
                        suffix: String::new(),
                    }),
                },
                "array_f32_4",
            ),
            (
                &arr_named_len,
                ir::Type::Array {
                    elem: Box::new(ir::Type::Scalar(ir::ScalarType::U32)),
                    len: ir::Expr::Ident("N".to_string()),
                },
                "array_u32_N",
            ),
            (
                &ptr_ty,
                ir::Type::Ptr {
                    address_space: ir::AddressSpace::Function,
                    elem: Box::new(ir::Type::Scalar(ir::ScalarType::F32)),
                },
                "ptr_function_f32",
            ),
            (
                &tex_ty,
                ir::Type::Texture {
                    kind: ir::TextureKind::Texture2D,
                    sampled_type: ir::ScalarType::F32,
                },
                "tex_2d",
            ),
            (
                &tex_cube_array,
                ir::Type::Texture {
                    kind: ir::TextureKind::TextureCubeArray,
                    sampled_type: ir::ScalarType::F32,
                },
                "tex_cube_array",
            ),
            (
                &depth_ty,
                ir::Type::TextureDepth {
                    kind: ir::TextureDepthKind::Depth2D,
                },
                "tex_depth_2d",
            ),
            (
                &storage_ty,
                ir::Type::TextureStorage {
                    kind: ir::TextureStorageKind::Storage2D,
                    format: ir::TexelFormat::Rgba8unorm,
                    access: ir::StorageTextureAccess::ReadWrite,
                },
                "_2tex_storage_2d_rgba8unorm__1read_write",
            ),
        ];
        for (rust_ty, ir_ty, expected) in cases {
            let parse_ty = crate::parse::Type::try_from(*rust_ty).unwrap();
            let mangled = super::mangle_type(&parse_ty).unwrap();
            let ir_mangled = ir::type_to_ident(ir_ty);
            assert_eq!(mangled, *expected, "macro-side mangling for {expected}");
            assert_eq!(ir_mangled, *expected, "ir-side composition for {expected}");
        }
    }

    #[test]
    fn template_dependency_keeps_distinct_mappings_per_callee() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<U>(x: U) -> U {
                    x
                }

                pub fn outer<T, U>(a: T, b: U) -> U {
                    let _a = inner::<T>(a);
                    inner::<U>(b)
                }

                pub fn caller() -> f32 {
                    outer::<i32, f32>(1, 2.0)
                }
            }
        };

        let mut module = crate::parse::ItemMod::try_from(&input).unwrap();
        let result = super::run(&mut module).unwrap();
        let tmpl = result
            .template_macros
            .iter()
            .find(|t| t.fn_name == "outer")
            .expect("Expected template for 'outer'");

        assert_eq!(
            tmpl.dependencies.len(),
            2,
            "Expected both inner::<T> and inner::<U> mappings to be preserved"
        );
        assert!(
            tmpl.dependencies
                .iter()
                .any(|d| d.callee == "inner" && d.type_param_mapping == vec![0]),
            "Missing dependency mapping inner::<T> -> [0]"
        );
        assert!(
            tmpl.dependencies
                .iter()
                .any(|d| d.callee == "inner" && d.type_param_mapping == vec![1]),
            "Missing dependency mapping inner::<U> -> [1]"
        );
    }

    #[test]
    fn mono_generic_struct_simple() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Pair<T> {
                    pub a: T,
                    pub b: T,
                }

                pub fn make_pair() -> f32 {
                    let p: Pair<f32> = Pair::<f32> { a: 1.0, b: 2.0 };
                    return p.a;
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("struct Pair_f32"),
            "Expected monomorphized struct Pair_f32, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("a:") && wgsl.contains("f32"),
            "Expected field 'a: f32' in monomorphized struct, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("b:") && wgsl.contains("f32"),
            "Expected field 'b: f32' in monomorphized struct, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("Pair_f32("),
            "Expected rewritten struct constructor, got:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("struct Pair {"),
            "Generic struct template should be removed, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_generic_struct_multiple_instantiations() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Wrapper<T> {
                    pub value: T,
                }

                pub fn use_both() -> f32 {
                    let a: Wrapper<f32> = Wrapper::<f32> { value: 1.0 };
                    let b: Wrapper<i32> = Wrapper::<i32> { value: 1 };
                    return a.value;
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("struct Wrapper_f32"),
            "Expected Wrapper_f32, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("struct Wrapper_i32"),
            "Expected Wrapper_i32, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_generic_struct_with_impl() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Pair<T> {
                    pub a: T,
                    pub b: T,
                }

                impl<T> Pair<T> {
                    pub fn first(p: Pair<T>) -> T {
                        return p.a;
                    }
                }

                pub fn main_fn() -> f32 {
                    let p: Pair<f32> = Pair::<f32> { a: 1.0, b: 2.0 };
                    return Pair::<f32>::first(p);
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("struct Pair_f32"),
            "Expected monomorphized struct, got:\n{wgsl}"
        );
        // The monomorphized struct name `Pair_f32` contains an
        // underscore, so the method-mangling step (issue #112) escapes
        // it to `_1Pair_f32_first`.
        assert!(
            wgsl.contains("fn _1Pair_f32_first("),
            "Expected monomorphized method, got:\n{wgsl}"
        );
        // The method should take Pair_f32 and return f32
        assert!(
            wgsl.contains("p:Pair_f32") || wgsl.contains("p: Pair_f32"),
            "Expected monomorphized param type, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_generic_struct_in_function_param() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Container<T> {
                    pub val: T,
                }

                pub fn extract(c: Container<f32>) -> f32 {
                    return c.val;
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("struct Container_f32"),
            "Expected monomorphized struct, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("c:Container_f32") || wgsl.contains("c: Container_f32"),
            "Expected monomorphized param type, got:\n{wgsl}"
        );
    }

    #[test]
    fn mono_generic_struct_template_removed() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub struct Pair<T> {
                    pub a: T,
                    pub b: T,
                }

                impl<T> Pair<T> {
                    pub fn first(p: Pair<T>) -> T {
                        return p.a;
                    }
                }

                pub fn use_it() -> f32 {
                    let p: Pair<f32> = Pair::<f32> { a: 1.0, b: 2.0 };
                    return Pair::<f32>::first(p);
                }
            }
        };
        let wgsl = mono_wgsl(input);
        // The generic impl block should be removed
        assert!(
            !wgsl.contains("fn first("),
            "Generic impl methods should be removed from WGSL, got:\n{wgsl}"
        );
    }

    /// Regression: walkers that handle `Stmt::If` must recurse through the
    /// full `else if` chain, not stop at the first `else if`.
    ///
    /// Before the fix, a turbofish call buried in a deeply nested `else
    /// if` branch would be invisible to:
    ///   * `check_unresolved_in_stmt` (would silently miss missing turbofish)
    ///   * `collect_cross_module_from_stmt` (would miss the cross-module call)
    ///   * `scan_stmt_for_deps` (would miss the dependency edge)
    ///
    /// This test exercises all three by placing the only call to a generic
    /// function `id::<f32>(...)` inside the third arm of an else-if chain.
    /// If any walker fails to recurse, the generic template won't be
    /// monomorphized and `mono_wgsl` will not contain `fn id_f32(...)`.
    #[test]
    fn nested_else_if_recursion_finds_calls_in_deep_branches() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn id<T>(x: T) -> T {
                    x
                }

                pub fn caller(n: u32) -> f32 {
                    if n == 0u32 {
                        return 0.0;
                    } else if n == 1u32 {
                        return 1.0;
                    } else if n == 2u32 {
                        // The only turbofish call lives here, three levels
                        // deep into the else-if chain.
                        return id::<f32>(2.0);
                    } else {
                        return 3.0;
                    }
                }
            }
        };
        let wgsl = mono_wgsl(input);
        assert!(
            wgsl.contains("fn id_f32("),
            "Walker missed turbofish in third else-if arm, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("id_f32(2.0"),
            "Call site in third else-if arm not rewritten, got:\n{wgsl}"
        );
    }

    /// Regression: `scan_stmt_for_deps` must recurse through the full
    /// `else if` chain when collecting transitive template dependencies.
    ///
    /// Here `outer<T>` calls `inner::<T>(x)` only inside the third arm of
    /// an else-if chain in `outer`'s body. The dependency must still be
    /// recorded so that calling `outer::<f32>(...)` triggers
    /// instantiation of `inner_f32` too.
    #[test]
    fn nested_else_if_recursion_finds_template_deps_in_deep_branches() {
        let input: syn::ItemMod = syn::parse_quote! {
            mod test_mod {
                pub fn inner<T>(x: T) -> T {
                    x
                }

                pub fn outer<T>(x: T, n: u32) -> T {
                    if n == 0u32 {
                        return x;
                    } else if n == 1u32 {
                        return x;
                    } else if n == 2u32 {
                        return inner::<T>(x);
                    } else {
                        return x;
                    }
                }

                pub fn caller() -> f32 {
                    outer::<f32>(1.0, 2u32)
                }
            }
        };
        let wgsl = mono_wgsl(input);
        // If `scan_if_for_deps` recurses correctly, instantiating
        // `outer<f32>` cascades to instantiate `inner<f32>` too.
        assert!(
            wgsl.contains("fn outer_f32("),
            "outer was not monomorphized, got:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn inner_f32("),
            "inner_f32 should have been instantiated as a transitive dep, got:\n{wgsl}"
        );
    }
}

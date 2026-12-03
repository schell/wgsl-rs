#![doc = include_str!("../../../README.md")]
//! Keep your WGSL in Rust.
//!
//! This crate answers the following questions:
//! 1. How do I write shaders?
//!   * By writing Rust code in a module annotated by the `#[wgsl_rs]` macro.
//!   * It looks like this <https://renderling.xyz/wgsl-rs/manual/examples/hello-triangle.html#rust-source>.
//! 2. How do I package my shaders?
//!   * They are already packaged in that same module, automatically. No need to
//!     deal with shader source files. Instead, you access the module at
//!     runtime.
//! 3. How do I run my shaders?
//!   * That's still up to you, but if your runtime is [`wgpu`](https://crates.io/crates/wgpu),
//!     then with the [`wgsl-rs-linkage-wgpu`](https://crates.io/crates/wgsl-rs-linkage-wgpu)
//!     crate you can avoid a lot of boiler plate by having your [linkage auto-generated](https://renderling.xyz/wgsl-rs/manual/linkage/overview.html?highlight=generate_linkage#high-level-workflow).
//!
//! For more info see the [Operator's Manual](https://renderling.xyz/wgsl-rs/manual/introduction.html).
use ::std::collections::{HashMap, HashSet};

pub use wgsl_rs_macros::{wgsl, wgsl_allow, wgsl_ignore};

pub mod extension;
pub mod linkage;
pub mod source_error;

mod assemble;

pub use extension::{WgslExtension, any_ext_claims, contains_str};

pub use source_error::SourceError;

/// Re-export of the IR crate so the proc-macro and consuming crates can
/// reference IR types via `wgsl_rs::ir::...` without needing to depend on
/// `wgsl-rs-ir` directly.
pub use wgsl_rs_ir as ir;

/// A WGSL source.
///
/// A `Source` is the public-facing spec for a `#[wgsl] mod foo { ... }`
/// block: the macro emits one `pub static foo::WGSL_SOURCE: Source` per
/// module. WGSL itself doesn't support importing modules, but `wgsl-rs`
/// does (glob imports only), so a `Source` can import other `Source`s.
///
/// Concrete and template sources share the same type. Templates are
/// detected at runtime via [`Source::is_template`]; a template source's
/// [`Source::wgsl_source`] returns
/// [`SourceError::TemplateWgsl`] and the caller must use the
/// macro-emitted `instantiate::<…>()` to obtain a concrete
/// [`ir::Module`] first.
///
/// ```rust, ignore
/// #[wgsl]
/// pub mod constants {
///     pub const NUMBER: u32 = 1234;
/// }
/// #[wgsl]
/// pub mod main {
///     use super::constants::*;
///
///     fn add_to_number(n: u32) -> u32 {
///         n + NUMBER
///     }
/// }
#[derive(Clone, Debug)]
pub struct Source {
    /// Identifier for this source, assigned at proc-macro expansion
    /// time from a stable hash of the module's content (its IR
    /// rendering, name, imports, templates, and instantiations) mixed
    /// with the consuming compilation unit's identity (Cargo package
    /// name + version, plus crate/bin target names; wgsl-rs#165,
    /// wgsl-rs#221). Deterministic across builds: identical module
    /// source yields the same id, so adding or moving sibling `#[wgsl]`
    /// mods does not shift it. Distinct content yields distinct ids
    /// probabilistically (64-bit hash). Identical content is
    /// interchangeable, so assembly dedup (diamond import graphs,
    /// same-named sources from different paths) is safe.
    pub id: u64,

    /// Name of the source.
    pub name: &'static str,

    /// Imports of other WGSL sources.
    ///
    /// Every `use` statement is recorded here, private or public:
    /// assembly concatenates all imported sources so a module's own
    /// code keeps resolving.
    pub imports: &'static [&'static Source],

    /// The publicly re-exported subset of [`Self::imports`] (`pub use
    /// …::*;` statements).
    ///
    /// Re-export edges are the only edges cross-module resolution
    /// traverses: a template name resolves through a chain of modules
    /// only along `pub` edges, mirroring Rust re-export semantics. A
    /// module's private imports stay in [`Self::imports`] for assembly,
    /// but they are invisible to downstream modules, exactly as they
    /// are in Rust (wgsl-rs#245).
    ///
    /// Only `pub` is public: `pub(crate)`, `pub(super)`, `pub(in path)`
    /// and plain `use` all record private edges. See the DEVLOG entry
    /// for 2026-10-31 for the reasoning.
    pub reexports: &'static [&'static Source],

    /// The named `pub use path::item;` re-exports: the alias table
    /// mapping each re-exported name to the source the item was
    /// imported from (wgsl-rs#114).
    ///
    /// Pairs with [`Self::reexports`] (the `pub use path::*;`
    /// whole-source edges): a glob re-export exposes every name of its
    /// source, a named re-export exposes exactly one. Downstream
    /// resolution and the #237 template-name harvest follow both kinds
    /// of edge, and assembly folds both — a chunk re-exported through
    /// a hop must be present in downstream assemblies for the items it
    /// re-exports to resolve.
    pub named_exports: &'static [NamedExport],

    /// Constructor function that builds this module's IR.
    ///
    /// **Own items only**: imported sources are not merged. This is the
    /// low-level primitive behind [`Source::wgsl_source`] and
    /// [`Source::assemble_ir`]; use those (or the macro-emitted
    /// `instantiate()`) instead. Building a pipeline from a bare
    /// `(ir_constructor)()` result silently drops every imported item
    /// (wgsl-rs#195).
    ///
    /// The returned IR is owned and freshly constructed on each call; the
    /// caller is free to clone, mutate, or substitute over it.
    pub ir_constructor: fn() -> ir::Module,

    /// Generic function templates defined in this module.
    ///
    /// Consuming modules reference these via `instantiations` to produce
    /// monomorphized functions at source-assembly time. The IR is held as
    /// a constructor, just like the parent module's IR.
    pub templates: &'static [GenericTemplate],

    /// Cross-module template instantiations.
    ///
    /// Each entry references a template from an imported module and provides
    /// the concrete IR type arguments to substitute for the type parameters.
    /// These are resolved at source-assembly time in `wgsl_source()`.
    pub instantiations: &'static [TemplateInstantiation],

    /// Module-level type parameters, in instantiation order.
    ///
    /// Two distinct kinds of declaration contribute to this list:
    ///
    /// * Generic resource packs, e.g. `pub struct DataPack<T> { ... }`. Each of
    ///   a pack's type parameters contributes `"<Pack>_<param>"` (e.g.
    ///   `"DataPack_T"`).
    /// * Generic shader entry points, e.g. `pub fn frag_main<T: Convert<f32>>()
    ///   -> Vec4f`. Each one of an entry point's type parameters contributes a
    ///   positional name of the form `"<fn_name>_<index>"` (e.g.
    ///   `"frag_main_0"`). Source names like `T` are intentionally not used so
    ///   that two entry points sharing a letter don't collide.
    ///
    /// The two groups appear in declaration order: linkage variables
    /// first, then entry points.
    ///
    /// When this slice is empty, the module is concrete and
    /// [`Self::wgsl_source`] produces a directly usable WGSL source.
    /// When it is non-empty, callers should use the `instantiate`
    /// function generated alongside the source, which uses
    /// `wgsl_rs::linkage::Type<Is = ...>` constraints to check at
    /// compile time that every parameter has been bound.
    pub module_type_params: &'static [&'static str],

    /// Names the macro-time monomorphizer compiled while building this
    /// source's IR, each paired with the template that produced it
    /// (wgsl-rs#5).
    ///
    /// Cross-source assembly deduplicates a requested instantiation
    /// against these: when the defining chunk already contains the very
    /// instance the consumer requests (its own compile-time
    /// monomorphization emitted it), the runtime instance is skipped
    /// silently. When the matching name was authored directly instead,
    /// the coincidence would silently retarget the rewritten call at
    /// the wrong definition, so assembly errors loudly instead.
    pub compiled_instances: &'static [CompiledInstanceName],
}

/// One recorded macro-time monomorphization result (wgsl-rs#5): the
/// WGSL name the monomorphizer emitted and the template that produced
/// it.
///
/// Emitted by the `#[wgsl]` macro into [`Source::compiled_instances`];
/// source assembly uses the provenance to distinguish the legitimate
/// "the provider already compiled this instantiation" dedup from a
/// coincidental name collision with an unrelated item.
#[derive(Clone, Copy, Debug)]
pub struct CompiledInstanceName {
    /// The emitted WGSL name (e.g. `foo_true` for `fn foo::<true>()`).
    pub name: &'static str,
    /// The defining template's name (e.g. `foo`). Method instances
    /// record the method's mangled self type.
    pub template_name: &'static str,
}

/// Provenance for a WGSL name already emitted by an assembled source
/// chunk (wgsl-rs#5).
///
/// A runtime template instantiation is deduplicated silently only when
/// every name it would emit was [`Compiled`](EmittedProvenance::Compiled)
/// by the very same template in the very same chunk; any other match is
/// a coincidental collision and errors loudly.
#[derive(Clone, Debug)]
pub(crate) enum EmittedProvenance {
    /// The chunk authored this item directly: any resemblance of its
    /// name to an instantiation is coincidence.
    Authored {
        /// The chunk's source name, for error messages.
        source_name: String,
    },
    /// The chunk's macro-time monomorphizer compiled this
    /// instantiation of the named template (recorded in
    /// [`Source::compiled_instances`]).
    Compiled {
        /// The chunk's source id.
        source_id: u64,
        /// The template that produced the instance.
        template_name: String,
        /// The chunk's source name, for error messages.
        source_name: String,
    },
}

/// Names already emitted by assembled chunks, each with every recorded
/// provenance (the same name can surface from several chunks; a
/// single-`Compiled`-entry match is the only silent-dedup case).
pub(crate) type EmittedNames = HashMap<String, Vec<EmittedProvenance>>;

/// One entry of the named re-export alias table: a
/// `pub use path::item;` statement (wgsl-rs#114).
///
/// Downstream template resolution follows `source` when looking for a
/// template named `name` through a re-export hop. The name is always
/// the item's own WGSL name — renaming in use statements is rejected
/// at parse time.
#[derive(Clone, Copy, Debug)]
pub struct NamedExport {
    /// The name visible to downstream modules.
    pub name: &'static str,
    /// The source the item was imported from.
    pub source: &'static Source,
}

/// A generic function (or struct) template defined within a module.
///
/// The IR is built lazily by calling `ir_constructor`. The returned items
/// reference unresolved [`ir::Type::TypeParam`] nodes whose names match
/// entries in `type_params` and `Expr::Ident` nodes whose names match
/// entries in `const_params`; substitution at instantiation time replaces
/// them with concrete types and values.
#[derive(Debug)]
pub struct GenericTemplate {
    /// The generic function or struct name (e.g., `"id"`, `"Pair"`).
    pub name: &'static str,
    /// Type parameter names (e.g., `["T"]`, `["M", "L", "N"]`).
    pub type_params: &'static [&'static str],
    /// `const` parameter names (e.g., `["N"]` for `const N: u32`).
    pub const_params: &'static [&'static str],
    /// Constructor that builds the un-instantiated IR for this template.
    pub ir_constructor: fn() -> Vec<ir::Item>,
    /// Transitive generic function calls within this template.
    ///
    /// Each entry records a call to another generic function, with a mapping
    /// from the callee's type params back to this template's type params.
    pub dependencies: &'static [TemplateDependency],
    /// Calls to generic method templates inside this template's shipped
    /// body (wgslrs-17.6): each entry instantiates a shipped method
    /// template and rewrites the shipped call site to the method
    /// instance.
    pub method_dependencies: &'static [MethodDependency],
}

/// A transitive dependency from one generic template to another.
#[derive(Clone, Debug)]
pub struct TemplateDependency {
    /// Name of the generic function being called.
    pub callee: &'static str,
    /// Maps each of the callee's type params to one of the caller's type
    /// params, by index. For example, if `quadruple<T>` calls `double::<T>()`,
    /// the mapping is `&[0]` (double's 0th param = quadruple's 0th param).
    pub type_param_mapping: &'static [usize],
}

/// A method-template dependency recorded from a shipped template's body
/// (wgslrs-17.6): instantiating the enclosing template also instantiates
/// the named shipped method template, substituting its own params
/// positionally from the enclosing template's args and rewriting the
/// shipped call site to the method instance.
#[derive(Clone, Debug)]
pub struct MethodDependency {
    /// The shipped method template's name (e.g. `Counter_add` for
    /// `impl Counter { fn add<U>(..) }`), resolved like any template
    /// through `resolve_template`.
    pub template_name: &'static str,
    /// The call site's self type as shipped (e.g. `Counter`); the call
    /// rewrite matches the (renamed) `ty` of the shipped `Type::method`
    /// call against this.
    pub self_name: &'static str,
    /// The method ident; also the shipped fn item's name inside the
    /// method template's items (renamed to the instance name at runtime).
    pub method: &'static str,
    /// For each call argument (in call order), which enclosing-template
    /// parameter it binds: the method template's own type params are
    /// bound from the caller's concrete types, and its own const params
    /// from the caller's consts. This both substitutes the shipped
    /// method template's params and provides the argument components of
    /// the instance name (`mangle([self_name, method, mapped args…])`).
    pub arg_slots: &'static [MethodArgSlot],
}

/// One method-dependency argument slot: which enclosing-template
/// parameter the call site's argument references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MethodArgSlot {
    /// The argument references the enclosing template's type parameter
    /// at this index; the method template's own type param binds from
    /// the caller's concrete type.
    CallerTypeParam(usize),
    /// The argument references the enclosing template's const parameter
    /// at this index (the consts-map key, e.g. `main_c0`); the method
    /// template's own const param binds from the caller's const value.
    CallerConstParam(usize),
}


/// A request to instantiate a generic template with concrete types.
#[derive(Debug)]
pub struct TemplateInstantiation {
    /// Candidate imported sources that may contain the template.
    ///
    /// Resolution must find exactly one matching source; missing or ambiguous
    /// matches are treated as hard failures during `wgsl_source()` assembly.
    pub modules: &'static [&'static Source],
    /// The generic function name to instantiate.
    pub template_name: &'static str,
    /// Constructor that builds the concrete IR types to substitute for the
    /// template's type parameters.
    pub type_args_constructor: fn() -> Vec<ir::Type>,
    /// Identifier-safe mangled type argument names, used for deduplication
    /// keys and the `seen` set (e.g. `"array_f32_4"`, `"ptr_function_f32"`).
    pub mangled_type_args: &'static [&'static str],
    /// Constructor that builds the concrete const values to substitute
    /// for the template's const parameters, integer or bool (see
    /// [`ir::ConstValue`]).
    pub const_args_constructor: fn() -> Vec<ir::ConstValue>,
    /// Identifier-safe mangled const argument names (e.g. `["4"]`).
    pub mangled_const_args: &'static [&'static str],
}

impl Source {
    /// Returns whether this source is a template — i.e. has unresolved
    /// module-level type parameters.
    ///
    /// Template sources cannot be used as shader sources directly; call
    /// `instantiate(...)` to produce a concrete WGSL source.
    pub fn is_template(&self) -> bool {
        !self.module_type_params.is_empty()
    }

    /// Returns the assembled WGSL source for this source and all its
    /// imports, including cross-source template instantiations.
    ///
    /// If this source is a template, the returned error is
    /// [`SourceError::TemplateWgsl`]; the caller must use the
    /// macro-emitted `instantiate::<…>()` to obtain a concrete
    /// [`ir::Module`] first and then call [`ir::Module::wgsl_source`].
    pub fn wgsl_source(&self) -> Result<String, SourceError<'_>> {
        if self.is_template() {
            return Err(SourceError::TemplateWgsl {
                uninstantiated_source: self,
            });
        }
        let mut out = String::new();
        let mut visited_sources: HashSet<u64> = HashSet::new();
        // Seed the assembly root's own id: when the root sits inside an
        // import cycle (A -> B -> A), the recursive descent through the
        // imports would otherwise re-enter and emit the root's chunk a
        // second time before the outer frame renders it (`collect`
        // only marks nodes it descends *into*).
        visited_sources.insert(self.id);
        let mut seen: HashSet<(u64, String, Vec<String>, Vec<String>)> = HashSet::new();
        let mut needs_tier1 = false;
        let mut imports = ir::TypeImports::default();
        // Top-level struct and function names actually emitted by
        // rendered source chunks (see `instantiate_template_into`),
        // with their provenance.
        let mut emitted_names = EmittedNames::new();
        self.collect(
            &mut out,
            &mut visited_sources,
            &mut seen,
            None,
            &mut needs_tier1,
            &mut imports,
            &mut emitted_names,
        )?;
        // WGSL requires `enable` directives at the very start of the
        // translation unit, before any other declarations. Since `collect`
        // assembles multiple modules / instantiations by concatenation, we
        // prepend the directive here after all chunks have been rendered.
        if needs_tier1 {
            out.insert_str(0, "enable texture_formats_tier1;\n\n");
        }
        Ok(out)
    }

    /// Recursively collect this source's WGSL source (and that of its
    /// imports / instantiations) into `out`. When `subst` is `Some`, the
    /// caller's substitution map is applied to *this* source's IR (but not
    /// to imported sources — imports are concrete by construction).
    ///
    /// `visited_sources` tracks source IDs that have already been emitted,
    /// preventing duplicate definitions in diamond import graphs.
    /// `seen` tracks `(source_id, template_name, mangled_type_args,
    /// mangled_const_args)` 4-tuples to deduplicate cross-source template
    /// instantiations. Including const args ensures `foo::<4>` and
    /// `foo::<8>` aren't incorrectly deduplicated.
    /// `imports` accumulates every rendered source's harvested type
    /// environment — globals (consts, linkage declarations), struct
    /// definitions, and user-fn signatures — so later sources anchor
    /// from imported names too (calls, consts, linkage accesses,
    /// struct constructors) via
    /// [`ir::suffix_module_with_type_imports`], with the caller's own
    /// declarations shadowing imported ones.
    #[allow(clippy::too_many_arguments)]
    fn collect(
        &self,
        out: &mut String,
        visited_sources: &mut HashSet<u64>,
        seen: &mut HashSet<(u64, String, Vec<String>, Vec<String>)>,
        subst: Option<&HashMap<String, ir::Type>>,
        needs_tier1: &mut bool,
        imports: &mut ir::TypeImports,
        emitted_names: &mut EmittedNames,
    ) -> Result<(), SourceError<'_>> {
        // 1. Imports first (depth-first, deduplicated by source ID).
        for m in self.imports {
            if visited_sources.insert(m.id) {
                m.collect(
                    out,
                    visited_sources,
                    seen,
                    None,
                    needs_tier1,
                    imports,
                    emitted_names,
                )?;
            }
        }

        // 1b. Public re-export edges fold the same way: downstream
        // modules can name items through them (glob re-exports expose
        // every name of their source, named re-exports exactly one),
        // so the re-exported chunks must be present in the assembly.
        // Without this, an item re-exported through a hop would
        // reference a definition that never lands (wgsl-rs#114).
        for r in self.reexports {
            if visited_sources.insert(r.id) {
                r.collect(
                    out,
                    visited_sources,
                    seen,
                    None,
                    needs_tier1,
                    imports,
                    emitted_names,
                )?;
            }
        }
        for named in self.named_exports {
            if visited_sources.insert(named.source.id) {
                named.source.collect(
                    out,
                    visited_sources,
                    seen,
                    None,
                    needs_tier1,
                    imports,
                    emitted_names,
                )?;
            }
        }

        // 2. Build this source's IR, optionally substituting type params.
        let mut ir_module = (self.ir_constructor)();
        if let Some(s) = subst {
            ir::substitute_types(&mut ir_module, s);
        }
        ir::deshadow_module(&mut ir_module);
        // Flag references to generic templates that were never resolved
        // (wgsl-rs#237): a bare `Id::new(...)` or `Id::NONE` here would
        // render an un-mangled name and fail WGSL validation far from
        // the authoring mistake. Cross-module references cannot be
        // checked at macro time — the consuming module cannot know that
        // an imported name is generic. The name set is harvested per
        // chunk: each module is checked against the names *that module*
        // can name, so a middle module's private imports are still
        // harvested even though they are invisible to the root.
        let mut template_names: HashSet<String> = HashSet::new();
        collect_template_names(self, &mut template_names);
        if let Some(offense) = ir::find_unresolved_template_refs(&ir_module.items, &template_names)
        {
            return Err(SourceError::UnresolvedTemplateRef {
                source_name: self.name.to_string(),
                template_name: offense.template,
                member: offense.member,
                has_type_args: offense.has_type_args,
            });
        }
        // Record this chunk's top-level definitions so later instance
        // chunks can deduplicate against them: a provider's own
        // compile-time monomorphization may already contain the very
        // instantiation a consumer requests. Provenance (wgsl-rs#5):
        // names the chunk's macro recorded as compiled instances carry
        // their template; every other emitted name is authored, and a
        // runtime instantiation colliding with an authored name errors
        // instead of silently skipping. `or_insert_with` keeps the
        // first chunk's provenance when the same name appears in
        // several chunks — the coincidental case that must stay loud.
        for record in self.compiled_instances {
            emitted_names
                .entry(record.name.to_string())
                .or_insert_with(|| {
                    vec![EmittedProvenance::Compiled {
                        source_id: self.id,
                        template_name: record.template_name.to_string(),
                        source_name: self.name.to_string(),
                    }]
                });
        }
        for item in &ir_module.items {
            match item {
                ir::Item::Struct(s) => {
                    emitted_names.entry(s.name.to_string()).or_insert_with(|| {
                        vec![EmittedProvenance::Authored {
                            source_name: self.name.to_string(),
                        }]
                    });
                }
                ir::Item::Fn(f) => {
                    emitted_names.entry(f.name.to_string()).or_insert_with(|| {
                        vec![EmittedProvenance::Authored {
                            source_name: self.name.to_string(),
                        }]
                    });
                }
                _ => {}
            }
        }
        // Pre-seed with the types of cross-source template instances
        // this source calls: instance chunks are appended (and publish
        // their types) after this chunk is suffixed, so a call like
        // `choose::<u32>(select(0, 1, data))` must find the
        // instance's concrete parameter types now.
        for inst in self.instantiations {
            let mangled: Vec<String> = inst
                .mangled_type_args
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let type_args = (inst.type_args_constructor)();
            let mangled_consts: Vec<String> = inst
                .mangled_const_args
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let const_args = (inst.const_args_constructor)();
            imports.extend(instance_type_imports(
                inst.modules,
                inst.template_name,
                &type_args,
                &const_args,
                &mangled,
                &mangled_consts,
            ));
        }
        // Make this source's own globals, structs, and signatures
        // available to later sources, then suffix with every
        // ancestor's types seeded — references to imported names
        // anchor (calls, consts, linkage accesses, struct
        // constructors), and a caller's own declarations shadow
        // imported ones (matching Rust name resolution).
        imports.extend(ir::type_imports(&ir_module));
        ir::suffix_module_with_type_imports(&mut ir_module, imports);
        if ir::items_need_tier1_extension(&ir_module.items) {
            *needs_tier1 = true;
        }
        out.push_str(&ir::render_module(&ir_module));

        // 3. Cross-source template instantiations.
        for inst in self.instantiations {
            let mangled: Vec<String> = inst
                .mangled_type_args
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let type_args = (inst.type_args_constructor)();
            let mangled_consts: Vec<String> = inst
                .mangled_const_args
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let const_args = (inst.const_args_constructor)();
            instantiate_template_into(
                inst.modules,
                inst.template_name,
                &mangled,
                &type_args,
                &mangled_consts,
                &const_args,
                out,
                seen,
                needs_tier1,
                imports,
                emitted_names,
            )?;
        }
        Ok(())
    }
}

/// Harvest every generic template name the given module can name:
/// its own templates, its own imports (any visibility), and — across
/// re-export hops past the first — the public re-export closure of
/// each of those plus its recorded instantiation candidates. Used by
/// source assembly to detect references that were never resolved to a
/// concrete instantiation (wgsl-rs#237) — cross-module references
/// cannot be checked at macro time, because the consuming module
/// cannot know that an imported name is generic.
///
/// The first hop uses [`Source::imports`] (a module can name anything
/// it imports, privately or not); every hop past the first crosses a
/// re-export and follows [`Source::reexports`] only (wgsl-rs#245).
///
/// Called per chunk during assembly (see [`Source::collect`]): each
/// module's references are checked against the names that module
/// itself can name, so a middle module's private imports are
/// harvested even though they are invisible to the root.
pub(crate) fn collect_template_names(source: &Source, names: &mut HashSet<String>) {
    for template in source.templates {
        names.insert(template.name.to_string());
    }
    let mut visited = HashSet::new();
    // Own imports and instantiation candidates are starting points:
    // reachable in full, regardless of visibility.
    for import in source.imports {
        collect_public_template_names(import, names, &mut visited);
    }
    for inst in source.instantiations {
        for module in inst.modules {
            collect_public_template_names(module, names, &mut visited);
        }
    }
}

/// Harvest a starting module's template names and, transitively, those
/// of every module it publicly re-exports (wgsl-rs#245): glob
/// re-exports contribute every name of their source; named re-exports
/// (`pub use path::item;`) contribute their exported name when the
/// source defines a template under it, and their source's pub closure
/// recursively (wgsl-rs#114).
fn collect_public_template_names(
    source: &Source,
    names: &mut HashSet<String>,
    visited: &mut HashSet<u64>,
) {
    if !visited.insert(source.id) {
        return;
    }
    for template in source.templates {
        names.insert(template.name.to_string());
    }
    for reexport in source.reexports {
        collect_public_template_names(reexport, names, visited);
    }
    for named in source.named_exports {
        // A named edge exposes exactly ONE name (wgsl-rs#114): harvest
        // it when the aliased source can actually resolve a template
        // under it — through its own pub edges, name-matched, exactly
        // like `reachable_sources`. The source's OTHER templates stay
        // unharvested: they are not nameable through this edge, and
        // harvesting them would make downstream chunks' references to
        // same-named local items look like unresolved generic
        // templates (#237 false positives).
        if reachable_sources(&[named.source], named.name)
            .iter()
            .any(|m| m.templates.iter().any(|t| t.name == named.name))
        {
            names.insert(named.name.to_string());
        }
    }
}

/// Resolve `template_name` from the given candidate sources, recursively
/// instantiate its dependencies, then render its substituted IR into
/// `out`. Tracks `(source_id, name, mangled_type_args)` triples in `seen`
/// to avoid duplicate emission.
///
/// Returns `Err` with a structured [`SourceError`] for user-facing
/// configuration errors (template not found, ambiguous match). Returns
/// `Ok` for a successful instantiation, or for the early-return dedup case.
#[allow(clippy::too_many_arguments)]
fn instantiate_template_into<'a>(
    sources: &[&'a Source],
    template_name: &str,
    mangled_type_args: &[String],
    type_args: &[ir::Type],
    mangled_const_args: &[String],
    const_args: &[ir::ConstValue],
    out: &mut String,
    seen: &mut HashSet<(u64, String, Vec<String>, Vec<String>)>,
    needs_tier1: &mut bool,
    imports: &mut ir::TypeImports,
    emitted_names: &mut EmittedNames,
) -> Result<(), SourceError<'a>> {
    let (source, template) = resolve_template(sources, template_name, mangled_type_args)?;

    let key = (
        source.id,
        template_name.to_string(),
        mangled_type_args.to_vec(),
        mangled_const_args.to_vec(),
    );
    if !seen.insert(key) {
        return Ok(()); // Already instantiated
    }

    // Recursively instantiate dependencies first.
    for dep in template.dependencies {
        let dep_mangled: Vec<String> = dep
            .type_param_mapping
            .iter()
            .map(|&idx| mangled_type_args[idx].clone())
            .collect();
        let dep_args: Vec<ir::Type> = dep
            .type_param_mapping
            .iter()
            .map(|&idx| type_args[idx].clone())
            .collect();
        // Dependencies currently share the caller's const args by
        // reference; a full const-param-mapping parallel to
        // `type_param_mapping` is a future extension. For now we pass
        // the const args through unchanged.
        instantiate_template_into(
            &[source],
            dep.callee,
            &dep_mangled,
            &dep_args,
            mangled_const_args,
            const_args,
            out,
            seen,
            needs_tier1,
            imports,
            emitted_names,
        )?;
    }

    let mut items = build_instance_items(
        template,
        type_args,
        const_args,
        mangled_type_args,
        mangled_const_args,
    );

    // Method dependencies (wgslrs-17.6): instantiate the shipped method
    // templates referenced by this template's body and rewrite the
    // shipped call sites to the method instances. Each rewrite records
    // the call's mapped method args (the substituted ir arguments the
    // shipped call carries after substitution) so a body calling the
    // same method with two different mappings targets two different
    // instances.
    let mut method_rewrites: Vec<ir::Rewrite> = Vec::new();
    for mdep in template.method_dependencies {
        // Per-slot argument values, in call order: a type slot binds
        // from the caller's concrete types, a const slot from the
        // caller's consts. Either index out of range is loud here
        // rather than silently zipping a short tail.
        let mut spec_args: Vec<ir::GenericArg> = Vec::with_capacity(mdep.arg_slots.len());
        for slot in mdep.arg_slots {
            let arg = match slot {
                MethodArgSlot::CallerTypeParam(k) => {
                    let Some(t) = type_args.get(*k) else {
                        return Err(SourceError::UnresolvedTemplateCall {
                            source_name: source.name.to_string(),
                            message: format!(
                                "method dependency '{}::{}' maps an argument to the enclosing \
                                 template's type parameter {}, but this instantiation was not \
                                 given that many type arguments",
                                mdep.self_name, mdep.method, k
                            ),
                        });
                    };
                    ir::GenericArg::Type(t.clone())
                }
                MethodArgSlot::CallerConstParam(k) => {
                    let Some(c) = const_args.get(*k) else {
                        return Err(SourceError::UnresolvedTemplateCall {
                            source_name: source.name.to_string(),
                            message: format!(
                                "method dependency '{}::{}' maps an argument to the enclosing \
                                 template's const parameter {}, but this instantiation was not \
                                 given that many const arguments",
                                mdep.self_name, mdep.method, k
                            ),
                        });
                    };
                    ir::GenericArg::Const(ir::ConstArg::Value(*c))
                }
            };
            spec_args.push(arg);
        }
        let (instance_name, chunk) = instantiate_method_dep(
            source,
            mdep,
            type_args,
            const_args,
            &spec_args,
            seen,
            emitted_names,
        )?;
        if !chunk.is_empty() {
            let mut resolved_chunk = chunk;
            ir::deshadow_items(&mut resolved_chunk);
            ir::suffix_items_with_type_imports(&mut resolved_chunk, imports);
            imports.extend(ir::type_imports_in_items(&resolved_chunk));
            if ir::items_need_tier1_extension(&resolved_chunk) {
                *needs_tier1 = true;
            }
            out.push_str(&ir::render_items(&resolved_chunk));
        }
        method_rewrites.push(ir::Rewrite {
            self_name: mdep.self_name.to_string(),
            method: mdep.method.to_string(),
            spec_args,
            instance_name,
        });
    }
    ir::rewrite_method_calls(&mut items, &method_rewrites);

    // Cross-chunk dedup with provenance (wgsl-rs#5): the provider's own
    // source chunk may already contain this very instantiation — its
    // macro-time monomorphizer compiled it (recorded in
    // `Source::compiled_instances`), and rendering the runtime instance
    // again would double-define the struct (or fn). The check is
    // against names *emitted by rendered chunks* (`emitted_names`),
    // not against `imports`, which is deliberately pre-seeded with
    // instance types before this chunk renders.
    //
    // Name equality alone cannot tell that provenance from a
    // coincidental match, so the verdict is provenance-based: every
    // checkable item must have been compiled by exactly this template
    // in exactly this source's chunk to skip the chunk silently; any
    // colliding authored (or differently-compiled) definition is a
    // loud error instead, because skipping would retarget the
    // rewritten call at the wrong body.
    let mut already_emitted = true;
    let mut any_colliding: Option<(String, String)> = None;
    for item in &items {
        let name = match item {
            ir::Item::Struct(s) => s.name.as_str(),
            ir::Item::Fn(f) => f.name.as_ref(),
            _ => continue,
        };
        match emitted_names.get(name) {
            Some(entries) => {
                let legit = entries.len() == 1
                    && matches!(
                        &entries[0],
                        EmittedProvenance::Compiled {
                            source_id,
                            template_name: compiled_template,
                            ..
                        } if *source_id == source.id
                            && compiled_template.as_str() == template.name
                    );
                if legit {
                    continue;
                }
                let colliding_source = entries
                    .first()
                    .map(|e| match e {
                        EmittedProvenance::Authored { source_name, .. } => source_name.clone(),
                        EmittedProvenance::Compiled { source_name, .. } => source_name.clone(),
                    })
                    .unwrap_or_else(|| source.name.to_string());
                if any_colliding.is_none() {
                    any_colliding = Some((name.to_string(), colliding_source));
                }
            }
            None => already_emitted = false,
        }
    }
    if let Some((item_name, colliding_source_name)) = any_colliding {
        return Err(SourceError::CollidingInstance {
            source_name: source.name.to_string(),
            template_name: template_name.to_string(),
            mangled_type_args: mangled_type_args.to_vec(),
            item_name,
            colliding_source_name,
        });
    }
    if already_emitted {
        return Ok(());
    }

    ir::deshadow_items(&mut items);
    // Flag references to *other* generic templates that this instance's
    // body could not resolve (e.g. a generic fn body calling
    // `Id::<T>::new(...)` — the instance rename only resolves the
    // template's own name, wgsl-rs#237). Without this the broken name
    // reaches WGSL validation as an un-mangled identifier. The body was
    // written in the defining module, so it is checked against the
    // names *that module* can name.
    let mut template_names: HashSet<String> = HashSet::new();
    collect_template_names(source, &mut template_names);
    if let Some(offense) = ir::find_unresolved_template_refs(&items, &template_names) {
        return Err(SourceError::UnresolvedTemplateRef {
            source_name: source.name.to_string(),
            template_name: offense.template,
            member: offense.member,
            has_type_args: offense.has_type_args,
        });
    }
    // Seed with every ancestor's types (imports and already-
    // instantiated dependency templates), then publish this instance's
    // own (renamed) types for any later chunk.
    ir::suffix_items_with_type_imports(&mut items, imports);
    imports.extend(ir::type_imports_in_items(&items));
    if ir::items_need_tier1_extension(&items) {
        *needs_tier1 = true;
    }
    out.push_str(&ir::render_items(&items));
    Ok(())
}

/// Collect `sources` plus every `Source` reachable from them through
/// **public re-export edges** only, deduplicated by [`Source::id`] and
/// safe against import cycles.
///
/// The starting sources are a module's own `use` paths, reachable in
/// full regardless of visibility (a module can always name what it
/// imports directly). Everything past the first hop crosses a
/// re-export, so only public edges are walked: glob re-exports
/// ([`Source::reexports`]) unconditionally, named re-exports
/// ([`Source::named_exports`], `pub use path::item;`) only when
/// `template_name` matches the exported name (wgsl-rs#114). A module's
/// private imports are not re-export edges and must not be traversed
/// (wgsl-rs#245) — mirroring Rust, where a downstream module cannot
/// reach through another module's private import. Traversing them
/// anyway made privately imported colliding definitions look like
/// template ambiguities that Rust would never compile.
///
/// Module ids are content hashes (see [`Source::id`]), so a defining
/// module reached through two different re-export paths appears once
/// here — diamond imports cannot manufacture a template ambiguity.
/// The macro records an instantiation's candidate modules as the
/// importing module's `use` paths (glob and named alike), so the
/// starting points reach every module a source could have imported
/// from (wgsl-rs#238).
fn reachable_sources<'a>(sources: &[&'a Source], template_name: &str) -> Vec<&'a Source> {
    /// Depth-first visit with an id-based cycle/dedup guard.
    fn visit<'a>(
        source: &'a Source,
        template_name: &str,
        out: &mut Vec<&'a Source>,
        visited: &mut HashSet<u64>,
    ) {
        if !visited.insert(source.id) {
            return;
        }
        out.push(source);
        // `pub use path::*;`: every name of the re-exported source.
        for reexport in source.reexports {
            visit(reexport, template_name, out, visited);
        }
        // `pub use path::item;`: exactly one name per edge.
        for named in source.named_exports {
            if named.name == template_name {
                visit(named.source, template_name, out, visited);
            }
        }
    }

    let mut out = Vec::new();
    let mut visited = HashSet::new();
    for &source in sources {
        visit(source, template_name, &mut out, &mut visited);
    }
    out
}

/// Resolve `template_name` to exactly one template among `sources` or
/// any module reachable from them through the import graph, producing
/// the structured errors `instantiate_template_into` reports.
///
/// Searching transitively makes generic templates available through
/// `pub use` re-export chains: a re-exporting module's own template
/// registry is empty, but the defining module is reachable via the
/// re-exporter's `reexports` (wgsl-rs#238). A macro-side fix is not
/// possible: proc macros cannot introspect what a sibling module
/// re-exports, so only the literal `use` paths can be recorded as
/// candidates.
pub(crate) fn resolve_template<'a>(
    sources: &[&'a Source],
    template_name: &str,
    mangled_type_args: &[String],
) -> Result<(&'a Source, &'a GenericTemplate), SourceError<'a>> {
    let reachable = reachable_sources(sources, template_name);

    let available_templates: Vec<String> = reachable
        .iter()
        .copied()
        .flat_map(|m| m.templates.iter().map(|t| t.name.to_string()))
        .collect();

    let mut matching_sources: Vec<&Source> = reachable
        .into_iter()
        .filter(|m| m.templates.iter().any(|t| t.name == template_name))
        .collect();

    if matching_sources.is_empty() {
        return Err(SourceError::TemplateNotFound {
            template_name: template_name.to_string(),
            mangled_type_args: mangled_type_args.to_vec(),
            available_templates,
        });
    }

    if matching_sources.len() > 1 {
        let source_names: Vec<String> = matching_sources
            .iter()
            .map(|m| m.name.to_string())
            .collect();
        return Err(SourceError::AmbiguousTemplate {
            template_name: template_name.to_string(),
            mangled_type_args: mangled_type_args.to_vec(),
            matching_source_names: source_names,
            available_templates,
        });
    }

    let source = matching_sources
        .pop()
        .expect("matching_sources is guaranteed to be non-empty after checks");

    let Some(template) = source.templates.iter().find(|t| t.name == template_name) else {
        // Invariant: `matching_sources` was built by filtering on
        // `templates.iter().any(|t| t.name == template_name)`, so the
        // sole surviving source must contain the template.
        unreachable!(
            "resolved source '{}' does not contain template '{}'; available templates: {:?}",
            source.name, template_name, available_templates
        );
    };

    Ok((source, template))
}

/// Build a template instance's items: run the template's IR
/// constructor, substitute its type and const parameters, and rename
/// the instance to its mangled name. Uses `ir::mangle` so that names
/// with underscores in either the template name or the type-arg-mangled
/// strings are escaped unambiguously (see issue #112).
pub(crate) fn build_instance_items(
    template: &GenericTemplate,
    type_args: &[ir::Type],
    const_args: &[ir::ConstValue],
    mangled_type_args: &[String],
    mangled_const_args: &[String],
) -> Vec<ir::Item> {
    // Build substitution maps: type params -> concrete types, const
    // params -> concrete const values (integer or bool).
    let mut subst: HashMap<String, ir::Type> = HashMap::new();
    for (param, arg) in template.type_params.iter().zip(type_args.iter()) {
        subst.insert((*param).to_string(), arg.clone());
    }
    let mut consts: HashMap<String, ir::ConstValue> = HashMap::new();
    for (param, arg) in template.const_params.iter().zip(const_args.iter()) {
        consts.insert((*param).to_string(), *arg);
    }

    let mut items = (template.ir_constructor)();
    ir::substitute_items(&mut items, &subst);
    ir::substitute_consts_in_items(&mut items, &consts);

    let instance_name = if mangled_type_args.is_empty() && mangled_const_args.is_empty() {
        template.name.to_string()
    } else {
        let mut components: Vec<String> =
            Vec::with_capacity(1 + mangled_type_args.len() + mangled_const_args.len());
        components.push(template.name.to_string());
        for s in mangled_type_args {
            components.push(s.clone());
        }
        for s in mangled_const_args {
            components.push(s.clone());
        }
        let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
        ir::mangle(&str_components)
    };
    if instance_name != template.name {
        ir::rename_items(&mut items, template.name, &instance_name);
    }
    items
}

/// Instantiates one shipped method template for a method dependency and
/// returns the instance fn name plus the (possibly empty, when the
/// instance was already assembled or is provenance-deduplicated) chunk
/// items (wgslrs-17.6).
///
/// The chunk is named `mangle([self_name, method, mapped args…])` — the
/// same components the macro-time `mangle_method_name` uses — so a
/// consumer-side runtime instance and a provider-side macro-time
/// instance share one name and dedup through thewgsl-rs#5 provenance
/// (method instances record their mangled self type as the template
/// label). The mapping substitutes the shipped method template's own
/// params positionally from the enclosing template's args; the chunk's
/// body calls are renamed to the instance name. The chunk's own fn
/// dependencies are instantiated one level deep; deeper chains trip the
/// #237 unresolved-reference check loudly instead of leaking an
/// un-mangled identifier.
///
/// Const arguments are absent from the dep key, the instance name, and
/// the substitution map, consistently: the macro crate fences
/// const-carrying dep calls and const-generic dep targets at record
/// time (parse time), so a method template's fn dependencies are
/// const-free by construction. Substituting the ENCLOSING template's
/// const args into a dep body would silently bake the caller's const
/// values into an instance keyed without them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn instantiate_method_dep<'a>(
    source: &'a Source,
    dep: &'a MethodDependency,
    enclosing_type_args: &[ir::Type],
    enclosing_const_args: &[ir::ConstValue],
    spec_args: &[ir::GenericArg],
    seen: &mut HashSet<(u64, String, Vec<String>, Vec<String>)>,
    emitted_names: &mut EmittedNames,
) -> Result<(String, Vec<ir::Item>), SourceError<'a>> {
    // The method template's own params bind from the spec slots in the
    // method's declared order: its type params pair with the slots that
    // reference caller type parameters, its const params with the slots
    // that reference caller const parameters. Slot counts that disagree
    // with the callee's declaration are loud rather than silently
    // zipping a short tail.
    let type_slot_values: Vec<ir::Type> = spec_args
        .iter()
        .filter_map(|arg| match arg {
            ir::GenericArg::Type(t) => Some(t.clone()),
            ir::GenericArg::Const(_) => None,
        })
        .collect();
    let const_slot_values: Vec<ir::ConstValue> = spec_args
        .iter()
        .filter_map(|arg| match arg {
            ir::GenericArg::Const(ir::ConstArg::Value(v)) => Some(*v),
            ir::GenericArg::Const(ir::ConstArg::Param(_)) => None,
            ir::GenericArg::Type(_) => None,
        })
        .collect();

    // The instance name is a pure function of (self, method, mapped
    // args) — known before any resolution, so a deduped chunk still
    // returns a usable rewrite spec. Bucketed composition, exactly the
    // macro-side `mangle_method_name` shape (types first, then consts).
    let mapped_types: Vec<String> = type_slot_values.iter().map(ir::type_to_ident).collect();
    let mapped_consts: Vec<String> = const_slot_values
        .iter()
        .map(ir::const_value_to_ident)
        .collect();
    let mut components: Vec<String> =
        Vec::with_capacity(2 + mapped_types.len() + mapped_consts.len());
    components.push(dep.self_name.to_string());
    components.push(dep.method.to_string());
    for arg in mapped_types.iter().chain(mapped_consts.iter()) {
        components.push(arg.clone());
    }
    let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
    let instance_name = ir::mangle(&str_components);

    let key = (
        source.id,
        dep.template_name.to_string(),
        type_slot_values.iter().map(ir::type_to_ident).collect(),
        const_slot_values
            .iter()
            .map(ir::const_value_to_ident)
            .collect(),
    );
    if !seen.insert(key.clone()) {
        return Ok((instance_name, Vec::new()));
    }

    let mapped_mangled = key.2.clone();
    let (_def_source, method_template) =
        resolve_template(&[source], dep.template_name, &mapped_mangled)?;
    if method_template.type_params.len() != type_slot_values.len()
        || method_template.const_params.len() != const_slot_values.len()
    {
        return Err(SourceError::UnresolvedTemplateCall {
            source_name: source.name.to_string(),
            message: format!(
                "method dependency '{}::{}' supplies {} type slot(s) and {} const slot(s), but \\
                 the shipped method template declares {} type + {} const parameter(s)",
                dep.self_name,
                dep.method,
                type_slot_values.len(),
                const_slot_values.len(),
                method_template.type_params.len(),
                method_template.const_params.len()
            ),
        });
    }

    let mut items = (method_template.ir_constructor)();
    let mut subst: HashMap<String, ir::Type> = HashMap::new();
    for (param, arg) in method_template
        .type_params
        .iter()
        .zip(type_slot_values.iter())
    {
        subst.insert((*param).to_string(), arg.clone());
    }
    ir::substitute_items(&mut items, &subst);
    let chunk_consts: HashMap<String, ir::ConstValue> = method_template
        .const_params
        .iter()
        .zip(const_slot_values.iter())
        .map(|(param, arg)| ((*param).to_string(), *arg))
        .collect();
    ir::substitute_consts_in_items(&mut items, &chunk_consts);

    let mapped_types = &type_slot_values;
    let mapped_mangled = &key.2;

    // The chunk's own fn dependencies land BEFORE the method instance
    // fn, deps-first like every other chunk.
    let mut chunk: Vec<ir::Item> = Vec::new();
    for fndep in method_template.dependencies {
        let dep_mangled: Vec<String> = fndep
            .type_param_mapping
            .iter()
            .map(|&i| mapped_mangled[i].clone())
            .collect();
        let dep_args: Vec<ir::Type> = fndep
            .type_param_mapping
            .iter()
            .map(|&i| mapped_types[i].clone())
            .collect();
        let (_dep_source, dep_template) = resolve_template(&[source], fndep.callee, &dep_mangled)?;
        let dep_key = (
            source.id,
            fndep.callee.to_string(),
            dep_mangled.clone(),
            Vec::new(),
        );
        if seen.insert(dep_key) {
            let (dep_chunk_ok, dep_items) = {
                let dep_items = build_instance_items(
                    dep_template,
                    &dep_args,
                    // Deps cannot carry const args (fenced at record
                    // time); the dep's own const params must likewise be
                    // resolvable without binding, which the record-time
                    // fence on const-generic dep targets guarantees.
                    &[],
                    &dep_mangled,
                    &[],
                );
                // Provenance dedup for the fn-dep chunk: skip silently
                // when the defining chunk compiled this very fn instance.
                let compiled = dep_items.iter().all(|item| {
                    let name = match item {
                        ir::Item::Struct(s) => Some(s.name.as_str()),
                        ir::Item::Fn(f) => Some(f.name.as_ref()),
                        _ => None,
                    };
                    match name {
                        Some(name) => emitted_names
                            .get(name)
                            .map(|entries| {
                                entries.len() == 1
                                    && matches!(
                                        &entries[0],
                                        EmittedProvenance::Compiled {
                                            source_id,
                                            template_name,
                                            ..
                                        } if *source_id == source.id
                                            && template_name.as_str() == fndep.callee
                                    )
                            })
                            .unwrap_or(false),
                        None => true,
                    }
                });
                (!compiled, dep_items)
            };
            if dep_chunk_ok && !dep_items.is_empty() {
                for item in &dep_items {
                    match item {
                        ir::Item::Struct(s) => {
                            emitted_names.entry(s.name.to_string()).or_insert_with(|| {
                                vec![EmittedProvenance::Compiled {
                                    source_id: source.id,
                                    template_name: fndep.callee.to_string(),
                                    source_name: source.name.to_string(),
                                }]
                            });
                        }
                        ir::Item::Fn(f) => {
                            emitted_names.entry(f.name.to_string()).or_insert_with(|| {
                                vec![EmittedProvenance::Compiled {
                                    source_id: source.id,
                                    template_name: fndep.callee.to_string(),
                                    source_name: source.name.to_string(),
                                }]
                            });
                        }
                        _ => {}
                    }
                }
                chunk.extend(dep_items);
            }
        }
    }

    ir::rename_items(&mut items, dep.method, &instance_name);
    chunk.extend(items);

    // Cross-chunk provenance dedup + collision check, mirroring the
    // structural instance check: the method instance is deduplicated
    // only when the defining chunk itself compiled this exact
    // instantiation (its macro-time record lives under the mangled
    // self type); an authored or differently-compiled match is a loud
    // wgsl-rs#5 collision.
    let mut colliding: Option<(String, String)> = None;
    let mut already_emitted = true;
    for item in &chunk {
        let name = match item {
            ir::Item::Struct(s) => Some(s.name.as_str()),
            ir::Item::Fn(f) => Some(f.name.as_ref()),
            _ => None,
        };
        let Some(name) = name else { continue };
        match emitted_names.get(name) {
            Some(entries) => {
                // `template_name == dep.self_name` identifies the
                // macro-time record, which the method's monomorphizer
                // keys by the mangled (self, method) shape. This matches
                // on a plain self name because `ShipMethodRewrite`
                // fences struct-turbofish chains
                // (`Wrapper::<T>::method(..)`) and everything else with
                // const args — mappable method deps always carry a
                // single-segment self type. If that gate ever widens,
                // the label recorded at macro time (`dep.self_name`)
                // must widen with it.
                let legit = entries.len() == 1
                    && matches!(
                        &entries[0],
                        EmittedProvenance::Compiled {
                            source_id,
                            template_name,
                            ..
                        } if *source_id == source.id && template_name == dep.self_name
                    );
                if legit {
                    continue;
                }
                let colliding_source = entries
                    .first()
                    .map(|e| match e {
                        EmittedProvenance::Authored { source_name } => source_name.clone(),
                        EmittedProvenance::Compiled { source_name, .. } => source_name.clone(),
                    })
                    .unwrap_or_else(|| source.name.to_string());
                if colliding.is_none() {
                    colliding = Some((name.to_string(), colliding_source));
                }
            }
            None => already_emitted = false,
        }
    }
    if let Some((item_name, colliding_source_name)) = colliding {
        return Err(SourceError::CollidingInstance {
            source_name: source.name.to_string(),
            template_name: dep.template_name.to_string(),
            mangled_type_args: mapped_mangled.clone(),
            item_name,
            colliding_source_name,
        });
    }
    if already_emitted {
        return Ok((instance_name, Vec::new()));
    }

    // #237 unresolved-reference check against the defining source's
    // nameable set (mirrors the structural instance check).
    let mut template_names: HashSet<String> = HashSet::new();
    collect_template_names(source, &mut template_names);
    if let Some(offense) = ir::find_unresolved_template_refs(&chunk, &template_names) {
        return Err(SourceError::UnresolvedTemplateRef {
            source_name: source.name.to_string(),
            template_name: offense.template,
            member: offense.member,
            has_type_args: offense.has_type_args,
        });
    }

    // Publish the emitted names so later chunks dedup against them.
    for item in &chunk {
        match item {
            ir::Item::Struct(s) => {
                emitted_names.entry(s.name.to_string()).or_insert_with(|| {
                    vec![EmittedProvenance::Compiled {
                        source_id: source.id,
                        template_name: dep.self_name.to_string(),
                        source_name: source.name.to_string(),
                    }]
                });
            }
            ir::Item::Fn(f) => {
                emitted_names.entry(f.name.to_string()).or_insert_with(|| {
                    vec![EmittedProvenance::Compiled {
                        source_id: source.id,
                        template_name: dep.self_name.to_string(),
                        source_name: source.name.to_string(),
                    }]
                });
            }
            _ => {}
        }
    }

    Ok((instance_name, chunk))
}

/// Harvest the types a template instance would export, for
/// pre-seeding the type-import accumulator before a calling source's
/// chunk is suffixed — instance chunks are appended (and publish their
/// types) after the caller is suffixed, so a call like
/// `choose::<u32>(select(0, 1, data))` must find the instance's
/// concrete parameter types now.
///
/// Resolution failures are ignored here:
/// [`instantiate_template_into`] reports them with full context when
/// the instance is actually rendered.
fn instance_type_imports(
    sources: &[&Source],
    template_name: &str,
    type_args: &[ir::Type],
    const_args: &[ir::ConstValue],
    mangled_type_args: &[String],
    mangled_const_args: &[String],
) -> ir::TypeImports {
    let Ok((_source, template)) = resolve_template(sources, template_name, mangled_type_args)
    else {
        return ir::TypeImports::default();
    };
    let items = build_instance_items(
        template,
        type_args,
        const_args,
        mangled_type_args,
        mangled_const_args,
    );
    ir::type_imports_in_items(&items)
}

#[cfg(feature = "validation")]
impl Source {
    /// Validates the concatenated WGSL source of this source and its imports.
    ///
    /// This method concatenates the WGSL source from this source and all its
    /// imports (recursively), then validates the result using naga.
    ///
    /// # Returns
    ///
    /// Returns `Ok(())` if validation succeeds, or an error message
    /// describing the validation failure. Template sources return an
    /// `Err(String)` instructing the caller to `instantiate::<…>()`
    /// first (they cannot be validated standalone — their IR contains
    /// `__TP{name}__` placeholders that aren't valid WGSL).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// #[wgsl]
    /// pub mod my_shader {
    ///     // ...
    /// }
    ///
    /// // Validate at runtime
    /// my_shader::WGSL_SOURCE.validate().expect("WGSL validation failed");
    /// ```
    pub fn validate(&self) -> Result<(), String> {
        // Template sources contain unresolved `__TP{name}__` placeholders
        // that aren't valid WGSL identifiers. They cannot be validated
        // standalone — the user must call `instantiate(...)` first.
        if self.is_template() {
            return Err(
                "cannot validate a template source — call instantiate(...) first".to_string(),
            );
        }

        validate_wgsl_source(&self.wgsl_source().expect("concrete source"))
    }
}

/// Validates arbitrary WGSL source text using naga.
///
/// Parses the source, then runs naga's semantic validation. This is useful
/// for validating the output of `instantiate::<...>()` + `ir::render_module()`
/// for generic (template) sources.
///
/// # Returns
///
/// Returns `Ok(())` if validation succeeds, or an error message describing
/// the validation failure.
#[cfg(feature = "validation")]
pub fn validate_wgsl_source(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string(source))?;
    Ok(())
}

pub mod std;

#[cfg(test)]
mod std_splats_test {
    #[crate::wgsl(crate_path = crate)]
    pub mod uses_std_splats {
        // The std glob import alone is sufficient in both worlds: the
        // splat and extend calls lower to WGSL constructors through the
        // function mapping table, so no helper functions are assembled.
        use crate::std::*;

        pub fn splat_and_extend() -> Vec4f {
            let v = vec4f(1.0, 2.0, 3.0, 4.0);
            let w = vec4f_splat(2.0);
            let e = vec4f_from_3(vec3f_from_2(vec2f(5.0, 6.0), 7.0), 8.0);
            v + w + e
        }
    }

    #[test]
    fn splats_and_extends_work_in_both_worlds() {
        // CPU world: plain std functions, reached through the std glob.
        assert_eq!(
            uses_std_splats::splat_and_extend().to_array(),
            [8.0, 10.0, 12.0, 14.0]
        );

        // WGSL world: the calls lower to WGSL's splat and mixed
        // constructors; no helper functions are rendered.
        let src = uses_std_splats::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(src.contains("vec4f(2.0)"), "splat lowered: {src}");
        assert!(
            src.contains("vec3f(vec2f(5.0, 6.0), 7.0)"),
            "extend lowered to the mixed constructor: {src}"
        );
        assert!(
            !src.contains("_splat") && !src.contains("_from_"),
            "no helper functions rendered: {src}"
        );
        #[cfg(feature = "validation")]
        uses_std_splats::WGSL_SOURCE.validate().unwrap();
    }
}

#[cfg(feature = "glm")]
#[crate::wgsl(crate_path = crate)]
pub mod glm {
    //! GLM-lineage helpers over the WGSL vector and matrix types.
    //!
    //! Lineage: GLSL → GLM (C++) → glam (Rust) → this module.
    //! [`crate::std`] already provides the WGSL builtin surface as free
    //! functions (`length`, `normalize`, `mix`, `dot`, `cross`, ...), so
    //! this module only adds what GLM added on top of GLSL, as free
    //! functions over the concrete vector types (`Vec3f` etc.).
    //!
    //! In `#[wgsl]` modules, import this module directly; it re-exports
    //! [`crate::std`], so this one glob brings the whole surface:
    //!
    //! ```ignore
    //! use wgsl_rs::glm::*;
    //! ```
    use crate::std::*;

    // Re-export std so a single glob import brings the helpers and the
    // WGSL builtin surface together.
    pub use crate::std::*;

    // -- Length

    /// Returns the squared length of a 2D vector.
    ///
    /// No square root: exact under CPU/GPU roundtrip, unlike
    /// `length(v) * length(v)`.
    pub fn length_squared2(v: Vec2f) -> f32 {
        dot(v, v)
    }

    /// Returns the squared length of a 3D vector.
    ///
    /// No square root: exact under CPU/GPU roundtrip, unlike
    /// `length(v) * length(v)`.
    pub fn length_squared3(v: Vec3f) -> f32 {
        dot(v, v)
    }

    /// Returns the squared length of a 4D vector.
    ///
    /// No square root: exact under CPU/GPU roundtrip, unlike
    /// `length(v) * length(v)`.
    pub fn length_squared4(v: Vec4f) -> f32 {
        dot(v, v)
    }

    // -- Normalization

    /// Returns `v` normalized, or the zero vector if `v` has zero length.
    ///
    /// Unlike WGSL's `normalize`, never produces NaN for zero input.
    pub fn normalize_or_zero2(v: Vec2f) -> Vec2f {
        select(Vec2f::ZERO, normalize(v), length(v) > 0.0)
    }

    /// Returns `v` normalized, or the zero vector if `v` has zero length.
    ///
    /// Unlike WGSL's `normalize`, never produces NaN for zero input.
    pub fn normalize_or_zero3(v: Vec3f) -> Vec3f {
        select(Vec3f::ZERO, normalize(v), length(v) > 0.0)
    }

    /// Returns `v` normalized, or the zero vector if `v` has zero length.
    ///
    /// Unlike WGSL's `normalize`, never produces NaN for zero input.
    pub fn normalize_or_zero4(v: Vec4f) -> Vec4f {
        select(Vec4f::ZERO, normalize(v), length(v) > 0.0)
    }

    // -- Angles

    /// Returns the angle in radians between two 2D vectors.
    ///
    /// Uses the `atan2` form so near-parallel vectors never hit `acos`
    /// domain errors. Returns 0.0 if either vector is zero: the angle is
    /// undefined there, and the raw `atan2(0, 0)` differs between the
    /// worlds (0 on CPU, NaN on Metal), so it is selected away.
    pub fn angle_between2(a: Vec2f, b: Vec2f) -> f32 {
        let defined = length_squared2(a) * length_squared2(b) > 0.0;
        select(0.0, atan2(a.x * b.y - a.y * b.x, dot(a, b)), defined)
    }

    /// Returns the angle in radians between two 3D vectors.
    ///
    /// Uses the `atan2` form so near-parallel vectors never hit `acos`
    /// domain errors. Returns 0.0 if either vector is zero: the angle is
    /// undefined there, and the raw `atan2(0, 0)` differs between the
    /// worlds (0 on CPU, NaN on Metal), so it is selected away.
    pub fn angle_between3(a: Vec3f, b: Vec3f) -> f32 {
        let defined = length_squared3(a) * length_squared3(b) > 0.0;
        select(0.0, atan2(length(cross(a, b)), dot(a, b)), defined)
    }

    // -- Matrix transforms
    //
    // Column-major, matching glam. Handedness and depth range are
    // explicit per function: `_rh`/`_lh` handedness suffixes, `_gl` for
    // the OpenGL-style -1..1 depth range; the non-`_gl` projections use
    // the wgpu-native 0..1 depth range.

    /// Builds a translation matrix that translates by `v`.
    pub fn translation(v: Vec3f) -> Mat4x4f {
        mat4x4f(
            vec4f(1.0, 0.0, 0.0, 0.0),
            vec4f(0.0, 1.0, 0.0, 0.0),
            vec4f(0.0, 0.0, 1.0, 0.0),
            vec4f(v.x, v.y, v.z, 1.0),
        )
    }

    /// Builds a scaling matrix that scales by `v`.
    pub fn scaling(v: Vec3f) -> Mat4x4f {
        mat4x4f(
            vec4f(v.x, 0.0, 0.0, 0.0),
            vec4f(0.0, v.y, 0.0, 0.0),
            vec4f(0.0, 0.0, v.z, 0.0),
            vec4f(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Builds a rotation matrix around `axis` by `angle` radians
    /// (Rodrigues' formula), matching glam's `from_axis_angle`.
    ///
    /// `axis` must be normalized.
    pub fn rotation_axis_angle(axis: Vec3f, angle: f32) -> Mat4x4f {
        let s = sin(angle);
        let c = cos(angle);
        let dc = 1.0 - c;
        let x = axis.x;
        let y = axis.y;
        let z = axis.z;
        mat4x4f(
            vec4f(x * x * dc + c, y * x * dc + z * s, z * x * dc - y * s, 0.0),
            vec4f(x * y * dc - z * s, y * y * dc + c, z * y * dc + x * s, 0.0),
            vec4f(x * z * dc + y * s, y * z * dc - x * s, z * z * dc + c, 0.0),
            vec4f(0.0, 0.0, 0.0, 1.0),
        )
    }

    /// Post-multiplies a translation onto `m` (`m * translation(v)`),
    /// GLM's `translate`.
    pub fn translate(m: Mat4x4f, v: Vec3f) -> Mat4x4f {
        m * translation(v)
    }

    /// Post-multiplies a rotation onto `m`
    /// (`m * rotation_axis_angle(axis, angle)`), GLM's `rotate`.
    pub fn rotate(m: Mat4x4f, angle: f32, axis: Vec3f) -> Mat4x4f {
        m * rotation_axis_angle(axis, angle)
    }

    /// Post-multiplies a scale onto `m` (`m * scaling(v)`), GLM's
    /// `scale`.
    pub fn scale(m: Mat4x4f, v: Vec3f) -> Mat4x4f {
        m * scaling(v)
    }

    /// Transforms a 2D point by a `Mat3x3f`, matching glam's
    /// `Mat3::transform_point2`.
    pub fn transform_point2(m: Mat3x3f, v: Vec2f) -> Vec2f {
        (m * vec3f(v.x, v.y, 1.0)).xy()
    }

    /// Transforms a 2D direction vector by a `Mat3x3f` (no translation),
    /// matching glam's `Mat3::transform_vector2`.
    pub fn transform_vector2(m: Mat3x3f, v: Vec2f) -> Vec2f {
        (m * vec3f(v.x, v.y, 0.0)).xy()
    }

    /// Transforms a 3D point by a `Mat4x4f`, matching glam's
    /// `Mat4::transform_point3`.
    ///
    /// Affine: no perspective divide. For the projected form multiply
    /// by a `vec4f` directly.
    pub fn transform_point3(m: Mat4x4f, v: Vec3f) -> Vec3f {
        (m * vec4f(v.x, v.y, v.z, 1.0)).xyz()
    }

    /// Transforms a 3D direction vector by a `Mat4x4f` (no translation),
    /// matching glam's `Mat4::transform_vector3`.
    pub fn transform_vector3(m: Mat4x4f, v: Vec3f) -> Vec3f {
        (m * vec4f(v.x, v.y, v.z, 0.0)).xyz()
    }

    /// Builds a right-handed view matrix looking from `eye` at `center`
    /// with `up`, matching glam's `look_at_rh`: the camera looks down
    /// its negative Z axis.
    pub fn look_at_rh(eye: Vec3f, center: Vec3f, up: Vec3f) -> Mat4x4f {
        let z_axis = normalize(eye - center);
        let x_axis = normalize(cross(up, z_axis));
        let y_axis = cross(z_axis, x_axis);
        mat4x4f(
            vec4f(x_axis.x, y_axis.x, z_axis.x, 0.0),
            vec4f(x_axis.y, y_axis.y, z_axis.y, 0.0),
            vec4f(x_axis.z, y_axis.z, z_axis.z, 0.0),
            vec4f(-dot(x_axis, eye), -dot(y_axis, eye), -dot(z_axis, eye), 1.0),
        )
    }

    /// Builds a left-handed view matrix looking from `eye` at `center`
    /// with `up`, matching glam's `look_at_lh`: the camera looks down
    /// its positive Z axis.
    pub fn look_at_lh(eye: Vec3f, center: Vec3f, up: Vec3f) -> Mat4x4f {
        let z_axis = normalize(center - eye);
        let x_axis = normalize(cross(up, z_axis));
        let y_axis = cross(z_axis, x_axis);
        mat4x4f(
            vec4f(x_axis.x, y_axis.x, z_axis.x, 0.0),
            vec4f(x_axis.y, y_axis.y, z_axis.y, 0.0),
            vec4f(x_axis.z, y_axis.z, z_axis.z, 0.0),
            vec4f(-dot(x_axis, eye), -dot(y_axis, eye), -dot(z_axis, eye), 1.0),
        )
    }

    // -- Projections
    //
    // `fov_y_radians` is the vertical field of view; `near` and `far`
    // are positive clip distances. The non-`_gl` variants use the
    // 0..1 depth range (Vulkan/D3D/wgpu); `_gl` variants use -1..1.
    // The set mirrors glam 0.30, which has no `_lh_gl` variants.

    /// Builds a right-handed perspective projection with a 0..1 depth
    /// range, matching glam's `perspective_rh`.
    pub fn perspective_rh(fov_y_radians: f32, aspect_ratio: f32, near: f32, far: f32) -> Mat4x4f {
        let f = 1.0 / tan(fov_y_radians * 0.5);
        mat4x4f(
            vec4f(f / aspect_ratio, 0.0, 0.0, 0.0),
            vec4f(0.0, f, 0.0, 0.0),
            vec4f(0.0, 0.0, far / (near - far), -1.0),
            vec4f(0.0, 0.0, (far * near) / (near - far), 0.0),
        )
    }

    /// Builds a left-handed perspective projection with a 0..1 depth
    /// range, matching glam's `perspective_lh`.
    pub fn perspective_lh(fov_y_radians: f32, aspect_ratio: f32, near: f32, far: f32) -> Mat4x4f {
        let f = 1.0 / tan(fov_y_radians * 0.5);
        mat4x4f(
            vec4f(f / aspect_ratio, 0.0, 0.0, 0.0),
            vec4f(0.0, f, 0.0, 0.0),
            vec4f(0.0, 0.0, far / (far - near), 1.0),
            vec4f(0.0, 0.0, (far * near) / (near - far), 0.0),
        )
    }

    /// Builds a right-handed perspective projection with a -1..1 depth
    /// range, matching glam's `perspective_rh_gl`.
    pub fn perspective_rh_gl(
        fov_y_radians: f32,
        aspect_ratio: f32,
        near: f32,
        far: f32,
    ) -> Mat4x4f {
        let f = 1.0 / tan(fov_y_radians * 0.5);
        mat4x4f(
            vec4f(f / aspect_ratio, 0.0, 0.0, 0.0),
            vec4f(0.0, f, 0.0, 0.0),
            vec4f(0.0, 0.0, (far + near) / (near - far), -1.0),
            vec4f(0.0, 0.0, (2.0 * far * near) / (near - far), 0.0),
        )
    }

    /// Builds a right-handed orthographic projection with a 0..1 depth
    /// range, matching glam's `orthographic_rh`.
    pub fn orthographic_rh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Mat4x4f {
        let rcp_rx = 1.0 / (right - left);
        let rcp_ry = 1.0 / (top - bottom);
        let rcp_rz = 1.0 / (far - near);
        mat4x4f(
            vec4f(2.0 * rcp_rx, 0.0, 0.0, 0.0),
            vec4f(0.0, 2.0 * rcp_ry, 0.0, 0.0),
            vec4f(0.0, 0.0, -rcp_rz, 0.0),
            vec4f(
                -(right + left) * rcp_rx,
                -(top + bottom) * rcp_ry,
                -near * rcp_rz,
                1.0,
            ),
        )
    }

    /// Builds a left-handed orthographic projection with a 0..1 depth
    /// range, matching glam's `orthographic_lh`.
    pub fn orthographic_lh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Mat4x4f {
        let rcp_rx = 1.0 / (right - left);
        let rcp_ry = 1.0 / (top - bottom);
        let rcp_rz = 1.0 / (far - near);
        mat4x4f(
            vec4f(2.0 * rcp_rx, 0.0, 0.0, 0.0),
            vec4f(0.0, 2.0 * rcp_ry, 0.0, 0.0),
            vec4f(0.0, 0.0, rcp_rz, 0.0),
            vec4f(
                -(right + left) * rcp_rx,
                -(top + bottom) * rcp_ry,
                -near * rcp_rz,
                1.0,
            ),
        )
    }

    /// Builds a right-handed orthographic projection with a -1..1 depth
    /// range, matching glam's `orthographic_rh_gl`.
    pub fn orthographic_rh_gl(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Mat4x4f {
        let rcp_rx = 1.0 / (right - left);
        let rcp_ry = 1.0 / (top - bottom);
        let rcp_rz = 1.0 / (far - near);
        mat4x4f(
            vec4f(2.0 * rcp_rx, 0.0, 0.0, 0.0),
            vec4f(0.0, 2.0 * rcp_ry, 0.0, 0.0),
            vec4f(0.0, 0.0, -2.0 * rcp_rz, 0.0),
            vec4f(
                -(right + left) * rcp_rx,
                -(top + bottom) * rcp_ry,
                -(far + near) * rcp_rz,
                1.0,
            ),
        )
    }

    // -- Matrix inverses
    //
    // Hand-written once, shared by both worlds. Singular matrices
    // produce inf/NaN components (IEEE division), matching glam's
    // documented behavior for `inverse`.

    /// Returns the inverse of a `Mat2x2f`.
    pub fn inverse2x2(m: Mat2x2f) -> Mat2x2f {
        let inv_det = 1.0 / determinant(m);
        let c0 = m[0u32];
        let c1 = m[1u32];
        mat2x2f(vec2f(c1.y, -c0.y) * inv_det, vec2f(-c1.x, c0.x) * inv_det)
    }

    /// Returns the inverse of a `Mat3x3f`.
    pub fn inverse3x3(m: Mat3x3f) -> Mat3x3f {
        let inv_det = 1.0 / determinant(m);
        let c0 = m[0u32];
        let c1 = m[1u32];
        let c2 = m[2u32];
        mat3x3f(
            vec3f(
                c1.y * c2.z - c1.z * c2.y,
                c0.z * c2.y - c0.y * c2.z,
                c0.y * c1.z - c0.z * c1.y,
            ) * inv_det,
            vec3f(
                c1.z * c2.x - c1.x * c2.z,
                c0.x * c2.z - c0.z * c2.x,
                c0.z * c1.x - c0.x * c1.z,
            ) * inv_det,
            vec3f(
                c1.x * c2.y - c1.y * c2.x,
                c0.y * c2.x - c0.x * c2.y,
                c0.x * c1.y - c0.y * c1.x,
            ) * inv_det,
        )
    }

    /// Returns the inverse of a `Mat4x4f`.
    ///
    /// Written as an explicit cofactor expansion: `a_rc` names the
    /// element at row `r`, column `c` (`m[c]` component `r`); `cf_rc`
    /// names the cofactor of that element. The inverse is the adjugate
    /// (the transposed cofactor matrix) divided by the determinant.
    pub fn inverse4x4(m: Mat4x4f) -> Mat4x4f {
        let c0 = m[0u32];
        let c1 = m[1u32];
        let c2 = m[2u32];
        let c3 = m[3u32];
        let a00 = c0.x;
        let a01 = c1.x;
        let a02 = c2.x;
        let a03 = c3.x;
        let a10 = c0.y;
        let a11 = c1.y;
        let a12 = c2.y;
        let a13 = c3.y;
        let a20 = c0.z;
        let a21 = c1.z;
        let a22 = c2.z;
        let a23 = c3.z;
        let a30 = c0.w;
        let a31 = c1.w;
        let a32 = c2.w;
        let a33 = c3.w;

        // Minors M_{0,j} (row 0 and column j deleted), for the Laplace
        // determinant expansion along row 0.
        let m00 = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31)
            + a13 * (a21 * a32 - a22 * a31);
        let m01 = a10 * (a22 * a33 - a23 * a32) - a12 * (a20 * a33 - a23 * a30)
            + a13 * (a20 * a32 - a22 * a30);
        let m02 = a10 * (a21 * a33 - a23 * a31) - a11 * (a20 * a33 - a23 * a30)
            + a13 * (a20 * a31 - a21 * a30);
        let m03 = a10 * (a21 * a32 - a22 * a31) - a11 * (a20 * a32 - a22 * a30)
            + a12 * (a20 * a31 - a21 * a30);

        let det = a00 * m00 - a01 * m01 + a02 * m02 - a03 * m03;
        let inv_det = 1.0 / det;

        // Cofactors cf_rc = (-1)^(r+c) * M_{r,c}; column `c` of the
        // inverse is (cf_c0, cf_c1, cf_c2, cf_c3) * inv_det.
        let cf10 = -(a01 * (a22 * a33 - a23 * a32) - a02 * (a21 * a33 - a23 * a31)
            + a03 * (a21 * a32 - a22 * a31));
        let cf11 = a00 * (a22 * a33 - a23 * a32) - a02 * (a20 * a33 - a23 * a30)
            + a03 * (a20 * a32 - a22 * a30);
        let cf12 = -(a00 * (a21 * a33 - a23 * a31) - a01 * (a20 * a33 - a23 * a30)
            + a03 * (a20 * a31 - a21 * a30));
        let cf13 = a00 * (a21 * a32 - a22 * a31) - a01 * (a20 * a32 - a22 * a30)
            + a02 * (a20 * a31 - a21 * a30);
        let cf20 = a01 * (a12 * a33 - a13 * a32) - a02 * (a11 * a33 - a13 * a31)
            + a03 * (a11 * a32 - a12 * a31);
        let cf21 = -(a00 * (a12 * a33 - a13 * a32) - a02 * (a10 * a33 - a13 * a30)
            + a03 * (a10 * a32 - a12 * a30));
        let cf22 = a00 * (a11 * a33 - a13 * a31) - a01 * (a10 * a33 - a13 * a30)
            + a03 * (a10 * a31 - a11 * a30);
        let cf23 = -(a00 * (a11 * a32 - a12 * a31) - a01 * (a10 * a32 - a12 * a30)
            + a02 * (a10 * a31 - a11 * a30));
        let cf30 = -(a01 * (a12 * a23 - a13 * a22) - a02 * (a11 * a23 - a13 * a21)
            + a03 * (a11 * a22 - a12 * a21));
        let cf31 = a00 * (a12 * a23 - a13 * a22) - a02 * (a10 * a23 - a13 * a20)
            + a03 * (a10 * a22 - a12 * a20);
        let cf32 = -(a00 * (a11 * a23 - a13 * a21) - a01 * (a10 * a23 - a13 * a20)
            + a03 * (a10 * a21 - a11 * a20));
        let cf33 = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20);

        mat4x4f(
            vec4f(m00, -m01, m02, -m03) * inv_det,
            vec4f(cf10, cf11, cf12, cf13) * inv_det,
            vec4f(cf20, cf21, cf22, cf23) * inv_det,
            vec4f(cf30, cf31, cf32, cf33) * inv_det,
        )
    }

    // -- Quaternions
    //
    // WGSL has no quaternion type, so `Quat` is a wgsl-rs struct that
    // transpiles to a WGSL struct with four `f32` fields. All the math
    // is hand-written once, shared by both worlds, and checked against
    // glam's conventions: Hamilton product, w-last, unit quats rotate.

    /// A quaternion: `x`, `y`, `z` vector part, `w` scalar part.
    ///
    /// The wire layout matches `glam::Quat` (`[x, y, z, w]`).
    #[derive(Copy, Clone, Default, PartialEq)]
    pub struct Quat {
        pub x: f32,
        pub y: f32,
        pub z: f32,
        pub w: f32,
    }

    impl Quat {
        /// The identity rotation: no rotation at all.
        pub const IDENTITY: Quat = Quat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        };
    }

    /// Builds a quaternion rotating `angle` radians around `axis`.
    ///
    /// `axis` must be normalized, matching glam's `from_axis_angle`.
    pub fn from_axis_angle(axis: Vec3f, angle: f32) -> Quat {
        let s = sin(angle * 0.5);
        Quat {
            x: axis.x * s,
            y: axis.y * s,
            z: axis.z * s,
            w: cos(angle * 0.5),
        }
    }

    /// Builds a quaternion from an orthonormal rotation matrix,
    /// matching glam's `Quat::from_mat3`.
    pub fn from_rotation_mat3(m: Mat3x3f) -> Quat {
        let c0 = m[0u32];
        let c1 = m[1u32];
        let c2 = m[2u32];
        let trace = c0.x + c1.y + c2.z;
        if trace > 0.0 {
            let s = sqrt(trace + 1.0);
            let inv = 0.5 / s;
            Quat {
                x: (c1.z - c2.y) * inv,
                y: (c2.x - c0.z) * inv,
                z: (c0.y - c1.x) * inv,
                w: s * 0.5,
            }
        } else if c0.x > c1.y && c0.x > c2.z {
            let s = sqrt(1.0 + c0.x - c1.y - c2.z);
            let inv = 0.5 / s;
            Quat {
                x: s * 0.5,
                y: (c0.y + c1.x) * inv,
                z: (c0.z + c2.x) * inv,
                w: (c1.z - c2.y) * inv,
            }
        } else if c1.y > c2.z {
            let s = sqrt(1.0 + c1.y - c0.x - c2.z);
            let inv = 0.5 / s;
            Quat {
                x: (c0.y + c1.x) * inv,
                y: s * 0.5,
                z: (c1.z + c2.y) * inv,
                w: (c2.x - c0.z) * inv,
            }
        } else {
            let s = sqrt(1.0 + c2.z - c0.x - c1.y);
            let inv = 0.5 / s;
            Quat {
                x: (c0.z + c2.x) * inv,
                y: (c1.z + c2.y) * inv,
                z: s * 0.5,
                w: (c0.y - c1.x) * inv,
            }
        }
    }

    /// Builds the rotation matrix for `q`, matching glam's
    /// `Mat3::from_quat`.
    pub fn mat3_from_quat(q: Quat) -> Mat3x3f {
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx2 = q.x * x2;
        let xy2 = q.x * y2;
        let xz2 = q.x * z2;
        let yy2 = q.y * y2;
        let yz2 = q.y * z2;
        let zz2 = q.z * z2;
        let wx2 = q.w * x2;
        let wy2 = q.w * y2;
        let wz2 = q.w * z2;
        mat3x3f(
            vec3f(1.0 - yy2 - zz2, xy2 + wz2, xz2 - wy2),
            vec3f(xy2 - wz2, 1.0 - xx2 - zz2, yz2 + wx2),
            vec3f(xz2 + wy2, yz2 - wx2, 1.0 - xx2 - yy2),
        )
    }

    /// Returns the Hamilton product `a * b`, matching glam's
    /// `Quat::mul`.
    pub fn quat_mul(a: Quat, b: Quat) -> Quat {
        Quat {
            x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        }
    }

    /// Rotates `v` by the unit quaternion `q`, matching glam's
    /// `Quat * Vec3`.
    pub fn rotate_vec3(q: Quat, v: Vec3f) -> Vec3f {
        let qv = vec3f(q.x, q.y, q.z);
        let t = cross(qv, v) * 2.0;
        v + t * q.w + cross(qv, t)
    }

    /// Returns the conjugate of `q`: the vector part negated.
    pub fn conjugate(q: Quat) -> Quat {
        Quat {
            x: -q.x,
            y: -q.y,
            z: -q.z,
            w: q.w,
        }
    }

    /// Returns the inverse of `q`.
    ///
    /// For unit quaternions this is the conjugate. The general form
    /// (dividing by the squared length, matching glam's `inverse`) is
    /// used so non-unit inputs stay correct.
    pub fn inverse(q: Quat) -> Quat {
        let inv_len_sq = 1.0 / quat_length_squared(q);
        Quat {
            x: -q.x * inv_len_sq,
            y: -q.y * inv_len_sq,
            z: -q.z * inv_len_sq,
            w: q.w * inv_len_sq,
        }
    }

    /// Returns the squared length of `q`.
    pub fn quat_length_squared(q: Quat) -> f32 {
        q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    }

    /// Returns the dot product of two quaternions.
    pub fn quat_dot(a: Quat, b: Quat) -> f32 {
        a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    }

    /// Returns `q` normalized, or the identity rotation if `q` has zero
    /// length (a zero quaternion has no rotation to preserve).
    pub fn quat_normalize_or_zero(q: Quat) -> Quat {
        let ls = quat_length_squared(q);
        let defined = ls > 0.0;
        let inv = select(0.0, inverse_sqrt(ls), defined);
        Quat {
            x: q.x * inv,
            y: q.y * inv,
            z: q.z * inv,
            w: select(1.0, q.w * inv, defined),
        }
    }

    /// Returns the angle in radians between two unit quaternions.
    pub fn quat_angle_between(a: Quat, b: Quat) -> f32 {
        2.0 * acos(clamp(abs(quat_dot(a, b)), -1.0, 1.0))
    }

    /// Spherical interpolation between unit quaternions, matching
    /// glam's `Quat::slerp`.
    ///
    /// The interpolation takes the shortest path. Nearly-parallel inputs
    /// fall back to normalized linear interpolation for numerical
    /// stability, as glam does.
    pub fn quat_slerp(a: Quat, b: Quat, t: f32) -> Quat {
        let mut d = quat_dot(a, b);
        let mut b = b;
        // Take the shortest path: negate b when the rotations point in
        // opposite directions.
        if d < 0.0 {
            b = Quat {
                x: -b.x,
                y: -b.y,
                z: -b.z,
                w: -b.w,
            };
            d = -d;
        }
        if d > 0.9995 {
            // Nearly parallel: nlerp is stable where sin(theta) is not.
            let q = Quat {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                z: a.z + (b.z - a.z) * t,
                w: a.w + (b.w - a.w) * t,
            };
            return quat_normalize_or_zero(q);
        }
        let theta = acos(clamp(d, -1.0, 1.0));
        let sin_theta = sin(theta);
        let s1 = sin((1.0 - t) * theta) / sin_theta;
        let s2 = sin(t * theta) / sin_theta;
        Quat {
            x: a.x * s1 + b.x * s2,
            y: a.y * s1 + b.y * s2,
            z: a.z * s1 + b.z * s2,
            w: a.w * s1 + b.w * s2,
        }
    }
}

#[cfg(feature = "glm")]
mod glm_quat_conversions {
    //! CPU-side conversions for `glm::Quat`, plain Rust outside the wgsl
    //! module: trait impls and glam types do not transpile.

    use crate::glm::Quat;

    impl Quat {
        /// Returns the components as `[x, y, z, w]`, glam's wire order.
        pub fn to_array(self) -> [f32; 4] {
            [self.x, self.y, self.z, self.w]
        }
    }

    impl From<[f32; 4]> for Quat {
        fn from(a: [f32; 4]) -> Self {
            Self {
                x: a[0],
                y: a[1],
                z: a[2],
                w: a[3],
            }
        }
    }

    impl From<Quat> for [f32; 4] {
        fn from(q: Quat) -> Self {
            q.to_array()
        }
    }

    impl From<glam::Quat> for Quat {
        fn from(q: glam::Quat) -> Self {
            Self::from(q.to_array())
        }
    }

    impl From<Quat> for glam::Quat {
        fn from(q: Quat) -> Self {
            glam::Quat::from_xyzw(q.x, q.y, q.z, q.w)
        }
    }
}

#[cfg(all(test, feature = "glm"))]
mod glm_test {
    #[crate::wgsl(crate_path = crate)]
    pub mod uses_glm {
        use crate::glm::*;

        pub fn squared() -> f32 {
            let v = vec3f(1.0, 2.0, 2.0);
            length_squared3(v)
        }

        pub fn zero_stays_zero() -> Vec3f {
            normalize_or_zero3(vec3f(0.0, 0.0, 0.0))
        }

        pub fn unit_normalize() -> Vec3f {
            normalize_or_zero3(vec3f(3.0, 4.0, 0.0))
        }

        pub fn right_angle() -> f32 {
            angle_between3(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0))
        }

        pub fn flat_angle() -> f32 {
            angle_between2(vec2f(2.0, 0.0), vec2f(-3.0, 0.0))
        }

        pub fn zero_angle() -> f32 {
            angle_between3(vec3f(0.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0))
        }

        pub fn squared_2_4() -> f32 {
            length_squared2(vec2f(3.0, 4.0)) + length_squared4(vec4f(1.0, 1.0, 1.0, 1.0))
        }

        pub fn norm_or_zero_2_4() -> Vec3f {
            let v2 = normalize_or_zero2(vec2f(0.0, 0.0));
            let v4 = normalize_or_zero4(vec4f(2.0, 2.0, 2.0, 2.0));
            vec3f(v2.x, v2.y, v4.x)
        }
    }

    #[test]
    fn glm_helpers_work_in_both_worlds() {
        use crate::std::vec3f;

        // CPU world: the helpers are plain Rust over the concrete types.
        assert_eq!(uses_glm::squared(), 9.0);
        assert_eq!(uses_glm::zero_stays_zero(), vec3f(0.0, 0.0, 0.0));
        let n = uses_glm::unit_normalize();
        assert!(
            (n.x - 0.6).abs() < 1e-6 && (n.y - 0.8).abs() < 1e-6 && n.z == 0.0,
            "unit normalize: {n:?}"
        );
        assert!(
            (uses_glm::right_angle() - std::f32::consts::FRAC_PI_2).abs() < 1e-6,
            "right angle: {}",
            uses_glm::right_angle()
        );
        assert!(
            (uses_glm::flat_angle() - std::f32::consts::PI).abs() < 1e-6,
            "flat angle: {}",
            uses_glm::flat_angle()
        );
        // The angle of a zero vector is selected to 0.0 in both worlds.
        assert_eq!(uses_glm::zero_angle(), 0.0);
        assert_eq!(uses_glm::squared_2_4(), 29.0);
        assert_eq!(uses_glm::norm_or_zero_2_4().to_array(), [0.0, 0.0, 0.5]);

        // WGSL world: helpers assembled from the glm module, naga-valid.
        let src = uses_glm::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(src.contains("length_squared3"), "helper assembled: {src}");
        assert!(
            src.contains("normalize_or_zero3"),
            "helper assembled: {src}"
        );
        assert!(src.contains("angle_between3"), "helper assembled: {src}");
        assert!(src.contains("vec3f_ZERO"), "builtin constant path: {src}");
        #[cfg(feature = "validation")]
        uses_glm::WGSL_SOURCE.validate().unwrap();
    }
}

#[cfg(all(test, feature = "glm"))]
mod glm_matrix_test {
    use crate::{glm::*, std::*};

    /// Renders ours vs glam with per-element context in the failure.
    fn assert_mat4_close(actual: Mat4x4f, expected: glam::Mat4, ctx: &str) {
        let eps = 1e-5;
        let e = expected.to_cols_array();
        for c in 0..4usize {
            let col = actual[c].to_array();
            for r in 0..4usize {
                assert!(
                    (col[r] - e[c * 4 + r]).abs() < eps,
                    "{ctx}: column {c}, row {r}: got {}, want {}",
                    col[r],
                    e[c * 4 + r]
                );
            }
        }
    }

    fn to_glam_mat4(m: &Mat4x4f) -> glam::Mat4 {
        glam::Mat4::from_cols(
            m[0u32].into(),
            m[1u32].into(),
            m[2u32].into(),
            m[3u32].into(),
        )
    }

    #[crate::wgsl(crate_path = crate)]
    pub mod uses_glm_matrices {
        use crate::glm::*;

        pub fn build_view() -> Mat4x4f {
            look_at_rh(
                vec3f(3.0, 4.0, 5.0),
                vec3f(0.0, 0.0, 0.0),
                vec3f(0.0, 1.0, 0.0),
            )
        }

        pub fn build_view_lh() -> Mat4x4f {
            look_at_lh(
                vec3f(0.0, 0.0, 5.0),
                vec3f(0.0, 0.0, 0.0),
                vec3f(0.0, 1.0, 0.0),
            )
        }

        pub fn build_proj() -> Mat4x4f {
            perspective_rh(1.2, 1.5, 0.1, 100.0)
        }

        pub fn build_proj_gl() -> Mat4x4f {
            perspective_rh_gl(1.0, 2.0, 0.5, 10.0)
        }

        pub fn build_ortho() -> Mat4x4f {
            orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.1, 100.0)
        }

        pub fn compose() -> Mat4x4f {
            let m = translation(vec3f(1.0, 2.0, 3.0));
            let m = rotate(m, 0.7, vec3f(0.0, 1.0, 0.0));
            scale(m, vec3f(2.0, 2.0, 2.0))
        }

        pub fn moved() -> Vec3f {
            transform_point3(compose(), vec3f(1.0, 1.0, 1.0))
        }

        pub fn aimed() -> Vec4f {
            build_proj() * build_view() * vec4f(1.0, 2.0, 3.0, 1.0)
        }

        pub fn uninverted() -> Mat4x4f {
            inverse4x4(compose()) * compose()
        }

        pub fn inv2() -> Mat2x2f {
            inverse2x2(mat2x2f(vec2f(4.0, 1.0), vec2f(2.0, 2.0)))
        }

        pub fn inv3() -> Mat3x3f {
            inverse3x3(mat3x3f(
                vec3f(1.0, 0.0, 2.0),
                vec3f(0.0, 2.0, 0.0),
                vec3f(0.0, 0.0, 4.0),
            ))
        }

        pub fn point2() -> Vec2f {
            let m = mat3x3f(
                vec3f(2.0, 0.0, 1.0),
                vec3f(0.0, 3.0, 2.0),
                vec3f(0.0, 0.0, 1.0),
            );
            transform_point2(m, vec2f(1.0, 1.0)) + transform_vector2(m, vec2f(1.0, 0.0))
        }
    }

    #[test]
    fn glm_matrix_builders_match_glam() {
        let t = vec3f(1.0, 2.0, 3.0);
        assert_mat4_close(
            translation(t),
            glam::Mat4::from_translation(t.into()),
            "translation",
        );
        assert_mat4_close(scaling(t), glam::Mat4::from_scale(t.into()), "scaling");
        let axis = vec3f(0.0, 1.0, 0.0);
        assert_mat4_close(
            rotation_axis_angle(axis, 0.7),
            glam::Mat4::from_axis_angle(axis.into(), 0.7),
            "rotation_axis_angle",
        );

        // GLM accumulate form: m * builder.
        let m = uses_glm_matrices::compose();
        let g = glam::Mat4::from_translation(vec3f(1.0, 2.0, 3.0).into())
            * glam::Mat4::from_axis_angle(glam::Vec3::Y, 0.7)
            * glam::Mat4::from_scale(glam::Vec3::splat(2.0));
        assert_mat4_close(m, g, "translate/rotate/scale composition");

        assert_mat4_close(
            translate(m, t),
            g * glam::Mat4::from_translation(t.into()),
            "translate accumulate",
        );
    }

    #[test]
    fn glm_view_and_projections_match_glam() {
        let eye = vec3f(3.0, 4.0, 5.0);
        let center = vec3f(0.0, 0.0, 0.0);
        let up = vec3f(0.0, 1.0, 0.0);
        assert_mat4_close(
            look_at_rh(eye, center, up),
            glam::Mat4::look_at_rh(eye.into(), center.into(), up.into()),
            "look_at_rh",
        );
        assert_mat4_close(
            look_at_lh(eye, center, up),
            glam::Mat4::look_at_lh(eye.into(), center.into(), up.into()),
            "look_at_lh",
        );

        let (fov, aspect, near, far) = (1.2f32, 1.5f32, 0.1f32, 100.0f32);
        assert_mat4_close(
            perspective_rh(fov, aspect, near, far),
            glam::Mat4::perspective_rh(fov, aspect, near, far),
            "perspective_rh",
        );
        assert_mat4_close(
            perspective_lh(fov, aspect, near, far),
            glam::Mat4::perspective_lh(fov, aspect, near, far),
            "perspective_lh",
        );
        assert_mat4_close(
            perspective_rh_gl(fov, aspect, near, far),
            glam::Mat4::perspective_rh_gl(fov, aspect, near, far),
            "perspective_rh_gl",
        );

        let (l, r, b, t, n, f) = (-2.0f32, 3.0, -1.0, 4.0, 0.5, 50.0);
        assert_mat4_close(
            orthographic_rh(l, r, b, t, n, f),
            glam::Mat4::orthographic_rh(l, r, b, t, n, f),
            "orthographic_rh",
        );
        assert_mat4_close(
            orthographic_lh(l, r, b, t, n, f),
            glam::Mat4::orthographic_lh(l, r, b, t, n, f),
            "orthographic_lh",
        );
        assert_mat4_close(
            orthographic_rh_gl(l, r, b, t, n, f),
            glam::Mat4::orthographic_rh_gl(l, r, b, t, n, f),
            "orthographic_rh_gl",
        );

        // The wgsl test module's builders are the same checks, asserted
        // through the module functions.
        let eye = glam::Vec3::new(3.0, 4.0, 5.0);
        assert_mat4_close(
            uses_glm_matrices::build_view(),
            glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y),
            "module build_view",
        );
        assert_mat4_close(
            uses_glm_matrices::build_view_lh(),
            glam::Mat4::look_at_lh(
                glam::Vec3::new(0.0, 0.0, 5.0),
                glam::Vec3::ZERO,
                glam::Vec3::Y,
            ),
            "module build_view_lh",
        );
        assert_mat4_close(
            uses_glm_matrices::build_proj(),
            glam::Mat4::perspective_rh(1.2, 1.5, 0.1, 100.0),
            "module build_proj",
        );
        assert_mat4_close(
            uses_glm_matrices::build_proj_gl(),
            glam::Mat4::perspective_rh_gl(1.0, 2.0, 0.5, 10.0),
            "module build_proj_gl",
        );
        assert_mat4_close(
            uses_glm_matrices::build_ortho(),
            glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.1, 100.0),
            "module build_ortho",
        );

        // aimed() = perspective_rh * look_at_rh * (1, 2, 3, 1).
        let want = glam::Mat4::perspective_rh(1.2, 1.5, 0.1, 100.0)
            * glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y)
            * glam::Vec4::new(1.0, 2.0, 3.0, 1.0);
        let got = uses_glm_matrices::aimed();
        let diff = (got - Vec4f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-4),
            "module aimed: {got:?} vs {want:?}"
        );
    }

    #[test]
    fn glm_transform_point_vector_match_glam() {
        let m = uses_glm_matrices::compose();
        let g = to_glam_mat4(&m);
        let p = vec3f(1.0, 2.0, 3.0);
        let want = g.transform_point3(p.into());
        let got = transform_point3(m, p);
        let diff = (got - Vec3f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-5),
            "transform_point3: {got:?} vs {want:?}"
        );
        let want = g.transform_vector3(p.into());
        let got = transform_vector3(m, p);
        let diff = (got - Vec3f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-5),
            "transform_vector3: {got:?} vs {want:?}"
        );

        let m2 = mat3x3f(
            vec3f(2.0, 0.0, 1.0),
            vec3f(0.0, 3.0, 2.0),
            vec3f(0.0, 0.0, 1.0),
        );
        let g2 = glam::Mat3::from_cols(m2[0u32].into(), m2[1u32].into(), m2[2u32].into());
        let p2 = vec2f(1.0, 1.0);
        let want = g2.transform_point2(p2.into());
        let got = transform_point2(m2, p2);
        let diff = (got - Vec2f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-5),
            "transform_point2: {got:?} vs {want:?}"
        );
        let want = g2.transform_vector2(p2.into());
        let got = transform_vector2(m2, p2);
        let diff = (got - Vec2f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-5),
            "transform_vector2: {got:?} vs {want:?}"
        );

        // Through the wgsl test module: point2() is
        // transform_point2 + transform_vector2 on the same matrix.
        let want = g2.transform_point2(p2.into()) + g2.transform_vector2(glam::Vec2::X);
        let got = uses_glm_matrices::point2();
        let diff = (got - Vec2f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-5),
            "module point2: {got:?} vs {want:?}"
        );

        // Through the wgsl test module: moved() is
        // transform_point3(compose(), (1, 1, 1)).
        let want = g.transform_point3(glam::Vec3::new(1.0, 1.0, 1.0));
        let got = uses_glm_matrices::moved();
        let diff = (got - Vec3f::from(want)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < 1e-5),
            "module moved: {got:?} vs {want:?}"
        );
    }

    #[test]
    fn glm_inverses_match_glam_and_recover_identity() {
        let m = uses_glm_matrices::compose();
        let g = to_glam_mat4(&m);
        assert_mat4_close(inverse4x4(m), g.inverse(), "inverse4x4");

        // inverse * m recovers the identity.
        let recovered = inverse4x4(m) * m;
        for c in 0..4usize {
            let col = recovered[c].to_array();
            for (r, want) in col.iter().zip(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ][c],
            ) {
                assert!((r - want).abs() < 1e-4, "identity recovery: {recovered:?}");
            }
        }

        let m2 = mat2x2f(vec2f(4.0, 1.0), vec2f(2.0, 2.0));
        let g2 = glam::Mat2::from_cols(m2[0u32].into(), m2[1u32].into());
        let want = g2.inverse();
        let got = inverse2x2(m2);
        let e = want.to_cols_array();
        for c in 0..2usize {
            let col = got[c].to_array();
            for r in 0..2usize {
                assert!(
                    (col[r] - e[c * 2 + r]).abs() < 1e-5,
                    "inverse2x2 col {c} row {r}: {} vs {}",
                    col[r],
                    e[c * 2 + r]
                );
            }
        }

        let m3 = mat3x3f(
            vec3f(1.0, 0.0, 2.0),
            vec3f(0.0, 2.0, 0.0),
            vec3f(0.0, 0.0, 4.0),
        );
        let g3 = glam::Mat3::from_cols(m3[0u32].into(), m3[1u32].into(), m3[2u32].into());
        let want = g3.inverse();
        let got = inverse3x3(m3);
        let e = want.to_cols_array();
        for c in 0..3usize {
            let col = got[c].to_array();
            for r in 0..3usize {
                assert!(
                    (col[r] - e[c * 3 + r]).abs() < 1e-5,
                    "inverse3x3 col {c} row {r}: {} vs {}",
                    col[r],
                    e[c * 3 + r]
                );
            }
        }

        // The wgsl-world module exercises the same functions; its source
        // assembles the helpers and naga validates it. inv2()/inv3() and
        // uninverted() assert through the module functions.
        let want =
            glam::Mat2::from_cols(glam::Vec2::new(4.0, 1.0), glam::Vec2::new(2.0, 2.0)).inverse();
        let got = uses_glm_matrices::inv2();
        let e = want.to_cols_array();
        for c in 0..2usize {
            let col = got[c].to_array();
            for r in 0..2usize {
                assert!(
                    (col[r] - e[c * 2 + r]).abs() < 1e-5,
                    "module inv2 col {c} row {r}: {} vs {}",
                    col[r],
                    e[c * 2 + r]
                );
            }
        }
        let want = glam::Mat3::from_cols(
            glam::Vec3::new(1.0, 0.0, 2.0),
            glam::Vec3::new(0.0, 2.0, 0.0),
            glam::Vec3::new(0.0, 0.0, 4.0),
        )
        .inverse();
        let got = uses_glm_matrices::inv3();
        let e = want.to_cols_array();
        for c in 0..3usize {
            let col = got[c].to_array();
            for r in 0..3usize {
                assert!(
                    (col[r] - e[c * 3 + r]).abs() < 1e-5,
                    "module inv3 col {c} row {r}: {} vs {}",
                    col[r],
                    e[c * 3 + r]
                );
            }
        }
        let recovered = uses_glm_matrices::uninverted();
        for c in 0..4usize {
            let col = recovered[c].to_array();
            for (r, want) in col.iter().zip(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ][c],
            ) {
                assert!((r - want).abs() < 1e-4, "module uninverted: {recovered:?}");
            }
        }

        let src = uses_glm_matrices::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(src.contains("fn inverse4x4"), "helper assembled: {src}");
        assert!(src.contains("fn look_at_rh"), "helper assembled: {src}");
        assert!(src.contains("fn perspective_rh"), "helper assembled: {src}");
        #[cfg(feature = "validation")]
        uses_glm_matrices::WGSL_SOURCE.validate().unwrap();
    }
}

#[cfg(all(test, feature = "glm"))]
mod glm_quat_test {
    use crate::{glm::*, std::*};

    fn assert_quat_close(actual: Quat, expected: glam::Quat, ctx: &str) {
        let eps = 1e-5;
        let a = actual.to_array();
        let e = expected.to_array();
        for i in 0..4 {
            assert!(
                (a[i] - e[i]).abs() < eps,
                "{ctx}: component {i}: got {}, want {}",
                a[i],
                e[i]
            );
        }
    }

    fn assert_vec3_close(actual: Vec3f, expected: glam::Vec3, ctx: &str) {
        let eps = 1e-5;
        let diff = (actual - Vec3f::from(expected)).to_array();
        assert!(
            diff.iter().all(|d| d.abs() < eps),
            "{ctx}: {actual:?} vs {expected:?}"
        );
    }

    #[crate::wgsl(crate_path = crate)]
    pub mod uses_glm_quats {
        use crate::glm::*;

        pub fn composed_rotation(angle: f32) -> Quat {
            let a = from_axis_angle(Vec3f::Y, angle);
            let b = from_axis_angle(Vec3f::X, 0.5);
            quat_mul(a, b)
        }

        pub fn rotated(angle: f32) -> Vec3f {
            rotate_vec3(composed_rotation(angle), vec3f(1.0, 2.0, 3.0))
        }

        /// Applying a rotation composed with its own inverse is the
        /// identity.
        pub fn spun(angle: f32) -> Vec3f {
            let q = composed_rotation(angle);
            rotate_vec3(quat_mul(q, inverse(q)), vec3f(1.0, 2.0, 3.0))
        }

        pub fn blended(angle: f32) -> Quat {
            quat_slerp(Quat::IDENTITY, from_axis_angle(Vec3f::Y, angle), 0.25)
        }

        pub fn mat_roundtrip(angle: f32) -> Quat {
            from_rotation_mat3(mat3_from_quat(from_axis_angle(Vec3f::Y, angle)))
        }

        pub fn zero_normalized() -> Quat {
            quat_normalize_or_zero(Quat {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            })
        }

        pub fn angled() -> f32 {
            quat_angle_between(Quat::IDENTITY, from_axis_angle(Vec3f::Y, 1.2))
        }
    }

    #[test]
    fn glm_quat_construction_and_conversions_match_glam() {
        let q = from_axis_angle(Vec3f::Y, 0.7);
        assert_quat_close(
            q,
            glam::Quat::from_axis_angle(glam::Vec3::Y, 0.7),
            "from_axis_angle",
        );
        assert_eq!(Quat::IDENTITY.to_array(), [0.0, 0.0, 0.0, 1.0]);

        // glam conversions roundtrip both ways.
        let g = glam::Quat::from_xyzw(0.1, 0.2, 0.3, 0.9).normalize();
        assert_eq!(Quat::from(g).to_array(), g.to_array());
        assert_eq!(glam::Quat::from(q).to_array(), q.to_array());
        assert_eq!(
            Quat::from([1.0, 2.0, 3.0, 4.0]).to_array(),
            [1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            <[f32; 4]>::from(Quat::from([1.0, 2.0, 3.0, 4.0])),
            [1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn glm_quat_ops_match_glam() {
        let a = from_axis_angle(Vec3f::Y, 0.7);
        let b = from_axis_angle(Vec3f::X, 0.5);
        let ga = glam::Quat::from(a);
        let gb = glam::Quat::from(b);

        assert_quat_close(quat_mul(a, b), ga * gb, "quat_mul");
        assert_vec3_close(
            rotate_vec3(a, vec3f(1.0, 2.0, 3.0)),
            ga * glam::Vec3::new(1.0, 2.0, 3.0),
            "rotate_vec3",
        );
        assert_quat_close(conjugate(a), ga.conjugate(), "conjugate");
        assert_quat_close(inverse(a), ga.inverse(), "inverse");
        assert!((quat_length_squared(a) - ga.length_squared()).abs() < 1e-6);
        assert!((quat_dot(a, b) - glam::Quat::dot(ga, gb)).abs() < 1e-6);

        // q * inverse(q) is the identity, so spinning a vector by the
        // composed rotation and back is a (near) no-op.
        let spun = uses_glm_quats::spun(0.9).to_array();
        for (got, want) in spun.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-6, "spun: {spun:?}");
        }

        // Composition and application through the module fns.
        let want = ga * gb;
        assert_quat_close(uses_glm_quats::composed_rotation(0.7), want, "composed");
        assert_vec3_close(
            uses_glm_quats::rotated(0.7),
            want * glam::Vec3::new(1.0, 2.0, 3.0),
            "rotated",
        );

        // The matrix roundtrip recovers the same rotation (q and -q are
        // the same rotation, so compare applications, not components).
        let q = uses_glm_quats::mat_roundtrip(0.9);
        let v = vec3f(1.0, 2.0, 3.0);
        assert_vec3_close(
            rotate_vec3(q, v),
            q_rotation_reference(0.9) * glam::Vec3::from(v),
            "mat_roundtrip",
        );

        // Zero-length input normalizes to the identity.
        assert_eq!(
            uses_glm_quats::zero_normalized().to_array(),
            [0.0, 0.0, 0.0, 1.0]
        );

        // acos(cos(x)) = x for x in [0, pi], so a 1.2 radian rotation is
        // 1.2 radians away from identity.
        assert!(
            (uses_glm_quats::angled() - 1.2).abs() < 1e-5,
            "angled: {}",
            uses_glm_quats::angled()
        );
    }

    fn q_rotation_reference(angle: f32) -> glam::Quat {
        glam::Quat::from_axis_angle(glam::Vec3::Y, angle)
    }

    #[test]
    fn glm_quat_slerp_matches_glam() {
        let a = from_axis_angle(Vec3f::Y, 0.3);
        let b = from_axis_angle(Vec3f::X, 1.1);
        let ga = glam::Quat::from(a);
        let gb = glam::Quat::from(b);

        // Endpoints are exact.
        assert_quat_close(quat_slerp(a, b, 0.0), ga, "slerp t=0");
        assert_quat_close(quat_slerp(a, b, 1.0), gb, "slerp t=1");
        // Midpoints match glam.
        assert_quat_close(quat_slerp(a, b, 0.25), ga.slerp(gb, 0.25), "slerp t=0.25");
        assert_quat_close(quat_slerp(a, b, 0.5), ga.slerp(gb, 0.5), "slerp t=0.5");
        // Nearly-parallel inputs hit the nlerp fallback on both sides.
        let c = quat_mul(a, from_axis_angle(Vec3f::Y, 0.0001));
        let gc = glam::Quat::from(c);
        assert_quat_close(quat_slerp(a, c, 0.5), ga.slerp(gc, 0.5), "slerp nlerp path");
        // The module's blended() exercises slerp from identity.
        assert_quat_close(
            uses_glm_quats::blended(1.3),
            glam::Quat::IDENTITY.slerp(glam::Quat::from_axis_angle(glam::Vec3::Y, 1.3), 0.25),
            "blended",
        );

        // WGSL world: the quat struct and helpers assemble and naga
        // validates them.
        let src = uses_glm_quats::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(src.contains("struct Quat"), "quat struct rendered: {src}");
        assert!(src.contains("fn quat_mul"), "helper assembled: {src}");
        assert!(src.contains("fn quat_slerp"), "helper assembled: {src}");
        assert!(src.contains("Quat_IDENTITY"), "const mangled: {src}");
        #[cfg(feature = "validation")]
        uses_glm_quats::WGSL_SOURCE.validate().unwrap();
    }
}

#[cfg(test)]
#[allow(dead_code)]
mod test {
    use crate::{
        GenericTemplate, MethodDependency, NamedExport, Source, TemplateDependency,
        TemplateInstantiation, ir, wgsl,
    };

    /// Empty named re-export alias table for hand-built test sources.
    static NO_NAMED: [NamedExport; 0] = [];

    #[wgsl(crate_path = crate)]
    pub mod a {
        pub const THREE: u32 = 3;
    }

    #[wgsl(crate_path = crate)]
    pub mod b {
        use super::a::*;

        pub fn add_three_to_x_minus_y(x: u32, y: u32) -> u32 {
            let i: u32 = (x - y) + THREE;
            i
        }
    }

    #[wgsl(crate_path = crate)]
    pub mod c {
        use super::b::*;

        pub fn main() {
            let _u = add_three_to_x_minus_y(1337, 666);
        }
    }

    #[wgsl(crate_path = crate)]
    pub mod vecs {
        use crate::std::*;

        const _VEC3F_ONE: Vec4f = vec4f(0.0, 1.0, 2.0, 3.0);
    }

    #[test]
    fn module_source() {
        let source = c::WGSL_SOURCE.wgsl_source().unwrap();
        c::main();
        assert!(source.contains("const THREE: u32 = 3u;"), "got:\n{source}");
        assert!(
            source.contains("fn add_three_to_x_minus_y(x: u32, y: u32) -> u32"),
            "got:\n{source}"
        );
        assert!(source.contains("fn main()"), "got:\n{source}");
        // Cross-source call arguments are suffixed via the fn-signature
        // accumulator threaded through `collect` (module `c` imports
        // `add_three_to_x_minus_y` from module `b`).
        assert!(
            source.contains("add_three_to_x_minus_y(1337u, 666u)"),
            "got:\n{source}"
        );

        // Verify that imported source outputs are not duplicated.
        // Source C imports B, which imports A. Source A's `THREE` const
        // should appear exactly once in the concatenated output.
        assert_eq!(
            source.matches("const THREE:").count(),
            1,
            "THREE should appear exactly once (no duplicates from transitive imports), \
             got:\n{source}"
        );
    }

    // Cross-module trait impl test:
    // - trait_provider defines a trait and implements it for f32
    // - trait_consumer imports it and uses the impl via a generic function

    #[wgsl(crate_path = crate)]
    pub mod trait_provider {
        pub trait Scalable {
            fn scale(val: Self, factor: f32) -> Self;
        }

        impl Scalable for f32 {
            fn scale(val: f32, factor: f32) -> f32 {
                val * factor
            }
        }
    }

    #[wgsl(crate_path = crate)]
    pub mod trait_consumer {
        use super::trait_provider::*;

        pub fn apply_scale<T: Scalable>(val: T, factor: f32) -> T {
            T::scale(val, factor)
        }

        pub fn go() -> f32 {
            apply_scale::<f32>(2.0, 3.0)
        }
    }

    #[test]
    fn cross_module_trait_impl() {
        // Verify provider source generates f32_scale
        let provider_src = trait_provider::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(
            provider_src.contains("fn f32_scale("),
            "trait_provider should contain f32_scale, got:\n{provider_src}"
        );

        // Verify consumer source generates the monomorphized `apply_scale<f32>`
        // and that it calls `f32_scale`. Under the robust mangling scheme
        // (issue #112), `apply_scale` has an underscore so the joined name
        // is `_1apply_scale_f32`, not `apply_scale_f32`.
        let consumer_src = trait_consumer::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(
            consumer_src.contains("fn _1apply_scale_f32("),
            "trait_consumer should contain _1apply_scale_f32, got:\n{consumer_src}"
        );
        assert!(
            consumer_src.contains("f32_scale("),
            "_1apply_scale_f32 should call f32_scale, got:\n{consumer_src}"
        );
        assert!(
            consumer_src.contains("fn f32_scale("),
            "concatenated source should have f32_scale (from import), got:\n{consumer_src}"
        );

        // Verify Rust-side execution works too
        let result = trait_consumer::go();
        assert!(
            (result - 6.0).abs() < f32::EPSILON,
            "2.0 * 3.0 should be 6.0, got {result}"
        );
    }

    #[wgsl(crate_path = crate)]
    mod dedupe_provider {
        pub fn id<T: Copy>(v: T) -> T {
            v
        }
    }

    #[wgsl(crate_path = crate)]
    mod dedupe_left {
        use super::dedupe_provider::*;

        pub fn left() -> f32 {
            id::<f32>(1.0)
        }
    }

    #[wgsl(crate_path = crate)]
    mod dedupe_right {
        use super::dedupe_provider::*;

        pub fn right() -> f32 {
            id::<f32>(2.0)
        }
    }

    #[expect(dead_code)]
    #[wgsl(crate_path = crate)]
    mod dedupe_root {
        use super::{dedupe_left::*, dedupe_right::*};

        pub fn root() -> f32 {
            left() + right()
        }
    }

    #[test]
    fn cross_module_instantiations_are_deduped_globally() {
        let full_src = dedupe_root::WGSL_SOURCE.wgsl_source().unwrap();
        assert_eq!(
            full_src.matches("fn id_f32(").count(),
            1,
            "expected id_f32 to appear once, got:\n{full_src}"
        );
    }

    #[wgsl(crate_path = crate)]
    mod mono_provider {
        pub fn id<T: Copy>(v: T) -> T {
            v
        }

        // The provider's own code monomorphizes `id::<u32>` at macro
        // time, so `id_u32` lands in the provider's own chunk.
        pub fn concrete_user() -> u32 {
            id::<u32>(7u32)
        }
    }

    #[expect(dead_code)]
    #[wgsl(crate_path = crate)]
    mod mono_consumer {
        use super::mono_provider::*;

        // Cross-module, so it is recorded as a runtime instantiation
        // against the provider — duplicating the provider's own
        // compile-time monomorphization unless assembly dedups against
        // names already emitted by source chunks.
        pub fn also_user() -> u32 {
            id::<u32>(9u32)
        }
    }

    #[test]
    fn assemble_ir_dedups_provider_monomorphized_instances() {
        let ir_module = mono_consumer::WGSL_SOURCE
            .assemble_ir()
            .expect("concrete assembly");
        let id_u32_count = ir_module
            .items
            .iter()
            .filter(|item| matches!(item, ir::Item::Fn(f) if f.name.as_ref() == "id_u32"))
            .count();
        assert_eq!(
            id_u32_count, 1,
            "the consumer's instantiation must dedup against the provider's own monomorphized \
             chunk, items:\n{ir_module:#?}"
        );
        crate::validate_wgsl_source(&ir_module.wgsl_source())
            .expect("the deduped assembly must render valid WGSL");
    }

    #[test]
    fn text_assembly_dedups_provider_monomorphized_instances() {
        let full_src = mono_consumer::WGSL_SOURCE.wgsl_source().unwrap();
        assert_eq!(
            full_src.matches("fn id_u32(").count(),
            1,
            "expected id_u32 to appear once, got:\n{full_src}"
        );
    }

    #[test]
    fn ambiguous_template_provider_errors() {
        // Build hand-crafted sources where two distinct provider sources
        // both define a generic template named "shared". Resolution must
        // return `Err(SourceError::AmbiguousTemplate { .. })`.
        fn empty_source_ir() -> ir::Module {
            ir::Module {
                name: "stub",
                items: vec![],
                attrs: vec![],
            }
        }
        fn shared_template_items() -> Vec<ir::Item> {
            vec![ir::Item::Fn(ir::ItemFn {
                type_params: vec![],
                const_params: vec![],
                fn_attrs: ir::FnAttrs::None,
                name: "shared".to_string().into(),
                inputs: vec![ir::FnArg {
                    inter_stage_io: vec![],
                    name: "x".to_string(),
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                    attrs: vec![],
                }],
                return_type: ir::ReturnType::Type {
                    annotation: ir::ReturnTypeAnnotation::None,
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                },
                block: ir::Block {
                    stmts: vec![ir::Stmt::Return(Some(ir::Expr::Ident("x".to_string())))],
                },
                attrs: vec![],
            })]
        }
        fn f32_args() -> Vec<ir::Type> {
            vec![ir::Type::Scalar(ir::ScalarType::F32)]
        }
        static DEP: [TemplateDependency; 0] = [];
        static EMPTY_METHOD_DEPS: [MethodDependency; 0] = [];
        static A_TEMPLATES: [GenericTemplate; 1] = [GenericTemplate {
            name: "shared",
            type_params: &["T"],
            const_params: &[],
            ir_constructor: shared_template_items,
            dependencies: &DEP,
            method_dependencies: &EMPTY_METHOD_DEPS,
        }];
        static B_TEMPLATES: [GenericTemplate; 1] = [GenericTemplate {
            name: "shared",
            type_params: &["T"],
            const_params: &[],
            ir_constructor: shared_template_items,
            dependencies: &DEP,
            method_dependencies: &EMPTY_METHOD_DEPS,
        }];
        static EMPTY_SOURCES: [&Source; 0] = [];
        static EMPTY_INSTS: [TemplateInstantiation; 0] = [];
        static EMPTY_TYPE_PARAMS: [&str; 0] = [];
        static MOD_A: Source = Source {
            id: 0,
            name: "a",
            imports: &EMPTY_SOURCES,
            reexports: &EMPTY_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &A_TEMPLATES,
            instantiations: &EMPTY_INSTS,
            module_type_params: &EMPTY_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static MOD_B: Source = Source {
            id: 1,
            name: "b",
            imports: &EMPTY_SOURCES,
            reexports: &EMPTY_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &B_TEMPLATES,
            instantiations: &EMPTY_INSTS,
            module_type_params: &EMPTY_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static ROOT_INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
            modules: &[&MOD_A, &MOD_B],
            template_name: "shared",
            type_args_constructor: f32_args,
            mangled_type_args: &["f32"],
            const_args_constructor: || vec![],
            mangled_const_args: &[],
        }];
        static ROOT: Source = Source {
            id: 2,
            name: "root",
            imports: &EMPTY_SOURCES,
            reexports: &EMPTY_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &ROOT_INSTS,
            module_type_params: &EMPTY_TYPE_PARAMS,
            compiled_instances: &[],
        };

        let err = ROOT.wgsl_source().unwrap_err();
        match &err {
            crate::SourceError::AmbiguousTemplate {
                template_name,
                matching_source_names,
                ..
            } => {
                assert_eq!(template_name, "shared");
                assert!(
                    matching_source_names.contains(&"a".to_string())
                        && matching_source_names.contains(&"b".to_string()),
                    "expected matching sources [a, b], got {matching_source_names:?}"
                );
            }
            other => panic!("expected AmbiguousTemplate, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("ambiguous"), "got: {msg}");
        assert!(msg.contains("shared"), "got: {msg}");
    }

    // --- Template resolution through `pub use` re-export chains (#238) ---

    mod reexport_resolution {
        //! Hand-crafted source graphs for wgsl-rs#238: generic templates
        //! must resolve through `pub use` re-export chains, multi-hop
        //! chains, diamonds, and import cycles.

        use crate::{
            GenericTemplate, MethodDependency, NamedExport, Source, TemplateDependency,
            TemplateInstantiation, ir,
        };

        /// Empty named re-export alias table for hand-built test sources.
        static NO_NAMED: [NamedExport; 0] = [];

        fn empty_source_ir() -> ir::Module {
            ir::Module {
                name: "stub",
                items: vec![],
                attrs: vec![],
            }
        }

        /// The generic fn template `id<T>(x: T) -> T`.
        fn id_template_items() -> Vec<ir::Item> {
            vec![ir::Item::Fn(ir::ItemFn {
                type_params: vec![],
                const_params: vec![],
                fn_attrs: ir::FnAttrs::None,
                name: "id".to_string().into(),
                inputs: vec![ir::FnArg {
                    inter_stage_io: vec![],
                    name: "x".to_string(),
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                    attrs: vec![],
                }],
                return_type: ir::ReturnType::Type {
                    annotation: ir::ReturnTypeAnnotation::None,
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                },
                block: ir::Block {
                    stmts: vec![ir::Stmt::Return(Some(ir::Expr::Ident("x".to_string())))],
                },
                attrs: vec![],
            })]
        }

        fn f32_args() -> Vec<ir::Type> {
            vec![ir::Type::Scalar(ir::ScalarType::F32)]
        }

        fn no_const_args() -> Vec<ir::ConstValue> {
            vec![]
        }

        static DEP: [TemplateDependency; 0] = [];
        static EMPTY_METHOD_DEPS: [MethodDependency; 0] = [];
        static ID_TEMPLATES: [GenericTemplate; 1] = [GenericTemplate {
            name: "id",
            type_params: &["T"],
            const_params: &[],
            ir_constructor: id_template_items,
            dependencies: &DEP,
            method_dependencies: &EMPTY_METHOD_DEPS,
        }];
        static NO_SOURCES: [&Source; 0] = [];
        static NO_INSTS: [TemplateInstantiation; 0] = [];
        static NO_TYPE_PARAMS: [&str; 0] = [];

        // The defining module.
        static DEFS: Source = Source {
            id: 100,
            name: "defs",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &ID_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        // Identical content to DEFS (same id): the same defining module
        // reached through a second re-export path.
        static DEFS_DUPLICATE: Source = Source {
            id: 100,
            name: "defs",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &ID_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        // A distinct defining module that happens to define a template
        // with the same name.
        static OTHER_DEFS: Source = Source {
            id: 106,
            name: "other_defs",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &ID_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// The single re-export hop: an empty registry, one pub re-export.
        static PRELUDE: Source = Source {
            id: 101,
            name: "prelude",
            imports: &[&DEFS],
            reexports: &[&DEFS],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// A second hop re-exporting the prelude.
        static MID: Source = Source {
            id: 102,
            name: "mid",
            imports: &[&PRELUDE],
            reexports: &[&PRELUDE],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// Two re-exporters of the *same* defining module (diamond).
        static HOP_A: Source = Source {
            id: 103,
            name: "hop_a",
            imports: &[&DEFS],
            reexports: &[&DEFS],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static HOP_B: Source = Source {
            id: 104,
            name: "hop_b",
            imports: &[&DEFS_DUPLICATE],
            reexports: &[&DEFS_DUPLICATE],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// Two re-exporters of *distinct* defining modules.
        static PATH_A: Source = Source {
            id: 107,
            name: "path_a",
            imports: &[&DEFS],
            reexports: &[&DEFS],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static PATH_B: Source = Source {
            id: 108,
            name: "path_b",
            imports: &[&OTHER_DEFS],
            reexports: &[&OTHER_DEFS],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// A mixed-visibility cycle: `cyc_b` publicly re-exports `cyc_a`
        /// (which defines the template), while `cyc_a`'s import of `cyc_b`
        /// is private. The walk must terminate through the cycle and the
        /// template must resolve along the public edge.
        static CYC_A: Source = Source {
            id: 109,
            name: "cyc_a",
            imports: &[&CYC_B],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &ID_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static CYC_B: Source = Source {
            id: 110,
            name: "cyc_b",
            imports: &[&CYC_A],
            reexports: &[&CYC_A],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// Build a concrete root whose only content is one instantiation
        /// of `id` against the given candidate modules. Declared per-test
        /// so each graph gets its own statics.
        macro_rules! id_root {
            ($root_id:literal, $candidates:expr) => {{
                static INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
                    modules: $candidates,
                    template_name: "id",
                    type_args_constructor: f32_args,
                    mangled_type_args: &["f32"],
                    const_args_constructor: no_const_args,
                    mangled_const_args: &[],
                }];
                static ROOT: Source = Source {
                    id: $root_id,
                    name: "root",
                    imports: $candidates,
                    reexports: &NO_SOURCES,
                    named_exports: &NO_NAMED,
                    ir_constructor: empty_source_ir,
                    templates: &[],
                    instantiations: &INSTS,
                    module_type_params: &NO_TYPE_PARAMS,
                    compiled_instances: &[],
                };
                &ROOT
            }};
        }

        #[test]
        fn template_resolves_through_single_reexport_hop() {
            let root = id_root!(200, &[&PRELUDE]);
            let src = root
                .wgsl_source()
                .expect("id must resolve through the re-export hop");
            assert!(src.contains("id_f32"), "expected id_f32 in:\n{src}");
        }

        #[test]
        fn template_resolves_through_multi_hop_chain() {
            let root = id_root!(201, &[&MID]);
            let src = root
                .wgsl_source()
                .expect("id must resolve through the two-hop chain");
            assert!(src.contains("id_f32"), "expected id_f32 in:\n{src}");
        }

        #[test]
        fn diamond_reexport_of_same_source_is_not_ambiguous() {
            let root = id_root!(202, &[&HOP_A, &HOP_B]);
            let src = root
                .wgsl_source()
                .expect("same defining module through two paths must resolve");
            assert_eq!(
                src.matches("id_f32").count(),
                1,
                "instance must be emitted exactly once, got:\n{src}"
            );
        }

        #[test]
        fn reexport_cycle_terminates_and_resolves() {
            let root = id_root!(203, &[&CYC_B]);
            let src = root
                .wgsl_source()
                .expect("template behind a mutual re-export cycle must resolve");
            assert!(src.contains("id_f32"), "expected id_f32 in:\n{src}");
        }

        #[test]
        fn distinct_definers_behind_hops_are_ambiguous() {
            let root = id_root!(204, &[&PATH_A, &PATH_B]);
            let err = root.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::AmbiguousTemplate {
                    template_name,
                    matching_source_names,
                    ..
                } => {
                    assert_eq!(template_name, "id");
                    assert!(
                        matching_source_names.contains(&"defs".to_string())
                            && matching_source_names.contains(&"other_defs".to_string()),
                        "expected matching sources [defs, other_defs], got \
                         {matching_source_names:?}"
                    );
                }
                other => panic!("expected AmbiguousTemplate, got {other:?}"),
            }
        }

        #[test]
        fn not_found_lists_reachable_templates_through_hop() {
            static MISSING_INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
                modules: &[&PRELUDE],
                template_name: "no_such_template",
                type_args_constructor: f32_args,
                mangled_type_args: &["f32"],
                const_args_constructor: no_const_args,
                mangled_const_args: &[],
            }];
            static MISSING_ROOT: Source = Source {
                id: 206,
                name: "missing_root",
                imports: &[&PRELUDE],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &MISSING_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let err = MISSING_ROOT.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::TemplateNotFound {
                    template_name,
                    available_templates,
                    ..
                } => {
                    assert_eq!(template_name, "no_such_template");
                    assert!(
                        available_templates.contains(&"id".to_string()),
                        "reachable templates through the hop must be listed, got \
                         {available_templates:?}"
                    );
                }
                other => panic!("expected TemplateNotFound, got {other:?}"),
            }
        }

        // --- Re-export visibility (wgsl-rs#245) ---

        /// The colliding-name shape from the issue: a prelude privately
        /// pulls in one definition of `id` and publicly re-exports
        /// another. Only the public definition is nameable downstream.
        static MIXED_PRELUDE: Source = Source {
            id: 111,
            name: "mixed_prelude",
            imports: &[&OTHER_DEFS, &DEFS],
            reexports: &[&DEFS],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// A prelude whose import of a colliding definition is private:
        /// models both plain `use` and `pub(crate)` (any non-`pub`
        /// visibility records a private edge).
        static PRIVATE_PRELUDE: Source = Source {
            id: 112,
            name: "private_prelude",
            imports: &[&OTHER_DEFS],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn mixed_visibility_resolves_public_definition() {
            // Before the fix this was `AmbiguousTemplate`: the privately
            // imported `other_defs::id` leaked through the hop and
            // collided with the re-exported `defs::id`, even though in
            // Rust only the public definition is in scope downstream.
            let root = id_root!(220, &[&MIXED_PRELUDE]);
            let src = root
                .wgsl_source()
                .expect("only the publicly re-exported definition is nameable");
            assert!(
                src.matches("id_f32").count() == 1,
                "expected id_f32 exactly once, got:\n{src}"
            );
        }

        /// A cross-crate prelude shape (crabslab-style): the prelude
        /// publicly re-exports the real definition while its
        /// `pub(crate)` internal import collides. `pub(crate)` collapses
        /// to a private edge at parse time — the runtime has no crate
        /// identity to enforce it with, and a consumer in another crate
        /// cannot traverse it in Rust either.
        static CRAB_INTERNAL: Source = Source {
            id: 130,
            name: "crab_internal",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &ID_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static CRAB_PRELUDE: Source = Source {
            id: 131,
            name: "crab_prelude",
            // `pub(crate) use super::crab_internal::*;` — a private edge.
            imports: &[&CRAB_INTERNAL],
            // `pub use super::defs::*;` — the only traversable edge.
            reexports: &[&DEFS],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn cross_crate_pub_crated_internal_imports_stay_private() {
            // The downstream lives in another crate and can only reach
            // what the prelude's `pub use` provides. Before the fix the
            // `pub(crate)`-spelled import acted as a re-export edge and
            // this failed with `AmbiguousTemplate` between
            // `crab_internal` and `defs`.
            let root = id_root!(228, &[&CRAB_PRELUDE]);
            let src = root
                .wgsl_source()
                .expect("the pub(crate) internal definition is not nameable across crates");
            assert!(
                src.matches("id_f32").count() == 1,
                "expected id_f32 exactly once, resolved from the pub re-export, got:\n{src}"
            );
        }

        #[test]
        fn private_hop_is_not_traversed() {
            let root = id_root!(221, &[&PRIVATE_PRELUDE]);
            let err = root.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::TemplateNotFound {
                    template_name,
                    available_templates,
                    ..
                } => {
                    assert_eq!(template_name, "id");
                    assert!(
                        !available_templates.contains(&"id".to_string()),
                        "a private import is not a re-export edge; its templates must not be \
                         reachable, got: {available_templates:?}"
                    );
                }
                other => panic!("expected TemplateNotFound, got {other:?}"),
            }
        }

        #[test]
        fn direct_import_alongside_colliding_prelude_resolves() {
            // The graph that worked before #244 and regressed after: the
            // downstream imports the defining module directly AND a
            // prelude that privately imports a colliding definition.
            let root = id_root!(222, &[&PRIVATE_PRELUDE, &DEFS]);
            let src = root
                .wgsl_source()
                .expect("the privately imported colliding definition is not nameable");
            assert!(
                src.matches("id_f32").count() == 1,
                "expected id_f32 exactly once, got:\n{src}"
            );
        }

        #[test]
        fn own_imports_harvest_templates_any_visibility() {
            // #237's unresolved-reference detection must keep seeing
            // templates from the module's own imports even when the
            // import is private: own imports are starting points, only
            // hops past the first follow re-export edges.
            static NO_SUCH_INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
                modules: &[&DEFS],
                template_name: "no_such_template",
                type_args_constructor: f32_args,
                mangled_type_args: &["f32"],
                const_args_constructor: no_const_args,
                mangled_const_args: &[],
            }];
            static OWN_ROOT: Source = Source {
                id: 223,
                name: "own_root",
                imports: &[&DEFS],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &NO_SUCH_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let err = OWN_ROOT.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::TemplateNotFound {
                    available_templates,
                    ..
                } => {
                    assert!(
                        available_templates.contains(&"id".to_string()),
                        "own imports (any visibility) must be harvested, got: \
                         {available_templates:?}"
                    );
                }
                other => panic!("expected TemplateNotFound, got {other:?}"),
            }
        }

        /// Defines `Hidden<T>`; reachable only through `middle`'s
        /// private import.
        fn hidden_template_items() -> Vec<ir::Item> {
            vec![ir::Item::Struct(ir::ItemStruct {
                type_params: vec!["T".to_string()],
                const_params: vec![],
                name: "Hidden".to_string(),
                fields: vec![],
                attrs: vec![],
            })]
        }
        static HIDDEN_TEMPLATES: [GenericTemplate; 1] = [GenericTemplate {
            name: "Hidden",
            type_params: &["T"],
            const_params: &[],
            ir_constructor: hidden_template_items,
            dependencies: &DEP,
            method_dependencies: &EMPTY_METHOD_DEPS,
        }];
        static HIDDEN_DEFS: Source = Source {
            id: 116,
            name: "hidden_defs",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &HIDDEN_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// References `Hidden` without instantiating it (a `Type::Struct`
        /// ref in a fn return type).
        fn middle_ir() -> ir::Module {
            ir::Module {
                name: "middle",
                items: vec![ir::Item::Fn(ir::ItemFn {
                    type_params: vec![],
                    const_params: vec![],
                    fn_attrs: ir::FnAttrs::None,
                    name: "uses_hidden".to_string().into(),
                    inputs: vec![],
                    return_type: ir::ReturnType::Type {
                        annotation: ir::ReturnTypeAnnotation::None,
                        ty: ir::Type::Struct {
                            name: "Hidden".to_string(),
                            generic_args: vec![],
                        },
                    },
                    block: ir::Block { stmts: vec![] },
                    attrs: vec![],
                })],
                attrs: vec![],
            }
        }
        static MIDDLE: Source = Source {
            id: 117,
            name: "middle",
            // `use super::hidden_defs::*;` — a private import.
            imports: &[&HIDDEN_DEFS],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: middle_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static UNRESOLVED_ROOT: Source = Source {
            id: 227,
            name: "root",
            imports: &[&MIDDLE],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn middle_module_private_imports_are_checked() {
            // wgsl-rs#237's unresolved-reference check runs per chunk
            // against that chunk's own nameable set. Here `middle`
            // privately imports `hidden_defs` and references `Hidden`
            // without instantiating it. The root cannot name `Hidden`
            // (so a root-level harvest would miss it), but `middle`
            // can — the check inside `middle`'s chunk must fire instead
            // of letting the un-mangled name leak to WGSL validation.
            let err = UNRESOLVED_ROOT.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::UnresolvedTemplateRef {
                    source_name,
                    template_name,
                    ..
                } => {
                    assert_eq!(source_name, "middle");
                    assert_eq!(template_name, "Hidden");
                }
                other => panic!("expected UnresolvedTemplateRef, got {other:?}"),
            }
        }

        #[test]
        fn assemble_ir_flags_unresolved_template_refs() {
            // The IR path runs the same per-chunk #237 check
            // (wgsl-rs#195 review): `instantiate()` must fail with the
            // structured error, not leak an un-mangled identifier into
            // WGSL validation.
            let err = UNRESOLVED_ROOT.assemble_ir().unwrap_err();
            match &err {
                crate::SourceError::UnresolvedTemplateRef {
                    source_name,
                    template_name,
                    ..
                } => {
                    assert_eq!(source_name, "middle");
                    assert_eq!(template_name, "Hidden");
                }
                other => panic!("expected UnresolvedTemplateRef, got {other:?}"),
            }
        }

        /// A template whose body references another template
        /// (`helper`) without a recorded dependency or instantiation.
        fn outer_template_items() -> Vec<ir::Item> {
            vec![ir::Item::Fn(ir::ItemFn {
                type_params: vec![],
                const_params: vec![],
                fn_attrs: ir::FnAttrs::None,
                name: "outer".to_string().into(),
                inputs: vec![],
                return_type: ir::ReturnType::Type {
                    annotation: ir::ReturnTypeAnnotation::None,
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                },
                block: ir::Block {
                    stmts: vec![ir::Stmt::Return(Some(ir::Expr::TypePath {
                        ty: "helper".to_string(),
                        member: "NONE".to_string(),
                    }))],
                },
                attrs: vec![],
            })]
        }
        fn helper_template_items() -> Vec<ir::Item> {
            vec![ir::Item::Fn(ir::ItemFn {
                type_params: vec![],
                const_params: vec![],
                fn_attrs: ir::FnAttrs::None,
                name: "helper".to_string().into(),
                inputs: vec![],
                return_type: ir::ReturnType::Type {
                    annotation: ir::ReturnTypeAnnotation::None,
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                },
                block: ir::Block {
                    stmts: vec![ir::Stmt::Return(Some(ir::Expr::Ident("x".to_string())))],
                },
                attrs: vec![],
            })]
        }
        static OUTER_DEFS_TEMPLATES: [GenericTemplate; 2] = [
            GenericTemplate {
                name: "outer",
                type_params: &["T"],
                const_params: &[],
                ir_constructor: outer_template_items,
                dependencies: &DEP,
                method_dependencies: &EMPTY_METHOD_DEPS,
            },
            GenericTemplate {
                name: "helper",
                type_params: &["T"],
                const_params: &[],
                ir_constructor: helper_template_items,
                dependencies: &DEP,
                method_dependencies: &EMPTY_METHOD_DEPS,
            },
        ];
        static OUTER_DEFS: Source = Source {
            id: 250,
            name: "outer_defs",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &OUTER_DEFS_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn assemble_ir_flags_unresolved_refs_in_instance_bodies() {
            // Instance-level #237 check (wgsl-rs#195 review): the
            // instance's body was written in the defining module, so
            // its un-resolved reference to `helper` must fail the
            // assembly with the structured error, mirroring the text
            // path.
            static OUTER_INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
                modules: &[&OUTER_DEFS],
                template_name: "outer",
                type_args_constructor: f32_args,
                mangled_type_args: &["f32"],
                const_args_constructor: no_const_args,
                mangled_const_args: &[],
            }];
            static OUTER_ROOT: Source = Source {
                id: 251,
                name: "outer_root",
                imports: &[&OUTER_DEFS],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &OUTER_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let err = OUTER_ROOT.assemble_ir().unwrap_err();
            match &err {
                crate::SourceError::UnresolvedTemplateRef {
                    source_name,
                    template_name,
                    member,
                    ..
                } => {
                    assert_eq!(source_name, "outer_defs");
                    assert_eq!(template_name, "helper");
                    assert_eq!(member.as_deref(), Some("NONE"));
                }
                other => panic!("expected UnresolvedTemplateRef, got {other:?}"),
            }
        }

        #[test]
        fn chunk_assembly_concatenates_private_imports() {
            // Assembly keeps using every import edge: a privately
            // imported helper's items must still land in the output,
            // because the module's own code names them.
            fn helper_const_ir() -> ir::Module {
                ir::Module {
                    name: "helper",
                    items: vec![ir::Item::Const(ir::ItemConst {
                        name: "HELPER_ANSWER".to_string(),
                        ty: ir::Type::Scalar(ir::ScalarType::U32),
                        expr: ir::Expr::Lit(ir::Lit::Int {
                            digits: "42".to_string(),
                            suffix: "u32".to_string(),
                        }),
                        attrs: vec![],
                    })],
                    attrs: vec![],
                }
            }
            static HELPER: Source = Source {
                id: 224,
                name: "helper",
                imports: &NO_SOURCES,
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: helper_const_ir,
                templates: &[],
                instantiations: &NO_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            static USER: Source = Source {
                id: 225,
                name: "user",
                imports: &[&HELPER],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &NO_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let src = USER.wgsl_source().expect("concrete source");
            assert!(
                src.contains("HELPER_ANSWER"),
                "private import chunks must be concatenated, got:\n{src}"
            );
        }

        // --- IR-level assembly (wgsl-rs#195) ---

        /// A module with real items, so IR-level flattening is
        /// observable (the other statics carry empty IRs).
        fn assembled_const_ir() -> ir::Module {
            ir::Module {
                name: "consts_mod",
                items: vec![ir::Item::Const(ir::ItemConst {
                    name: "ASSEMBLED_CONST".to_string(),
                    ty: ir::Type::Scalar(ir::ScalarType::U32),
                    expr: ir::Expr::Lit(ir::Lit::Int {
                        digits: "7".to_string(),
                        suffix: "u32".to_string(),
                    }),
                    attrs: vec![],
                })],
                attrs: vec![],
            }
        }

        static CONSTS_MOD: Source = Source {
            id: 240,
            name: "consts_mod",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: assembled_const_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        fn item_names(module: &ir::Module) -> Vec<String> {
            module
                .items
                .iter()
                .filter_map(|item| match item {
                    ir::Item::Const(c) => Some(c.name.to_string()),
                    ir::Item::Fn(f) => Some(f.name.to_string()),
                    ir::Item::Struct(s) => Some(s.name.to_string()),
                    _ => None,
                })
                .collect()
        }

        #[test]
        fn assemble_ir_flattens_imports_any_visibility() {
            // Assembly concatenates every import edge, private ones
            // included, so the module's own code keeps resolving.
            static PRIVATE_USER: Source = Source {
                id: 241,
                name: "private_user",
                imports: &[&CONSTS_MOD], // a private `use`
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &NO_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let assembled = PRIVATE_USER.assemble_ir().expect("concrete assembly");
            let names = item_names(&assembled);
            assert!(
                names.contains(&"ASSEMBLED_CONST".to_string()),
                "imported items must be flattened into the assembled IR, got: {names:?}"
            );
        }

        #[test]
        fn assemble_ir_resolves_instantiations_through_reexport_hops() {
            // The IR path resolves through pub re-export edges exactly
            // like the text path: the root names the hop, the hop
            // re-exports DEFS.
            static HOP_INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
                modules: &[&PRELUDE],
                template_name: "id",
                type_args_constructor: f32_args,
                mangled_type_args: &["f32"],
                const_args_constructor: no_const_args,
                mangled_const_args: &[],
            }];
            static HOP_ROOT: Source = Source {
                id: 242,
                name: "hop_root",
                imports: &[&CONSTS_MOD, &PRELUDE],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &HOP_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let assembled = HOP_ROOT
                .assemble_ir()
                .expect("instantiation must resolve through the pub re-export hop");
            let names = item_names(&assembled);
            assert!(
                names.contains(&"id_f32".to_string()),
                "the instantiation must be assembled from the re-exported definition, got: \
                 {names:?}"
            );
            assert!(
                names.contains(&"ASSEMBLED_CONST".to_string()),
                "imported items must be flattened too, got: {names:?}"
            );
        }

        /// A cycle whose members carry real items, so duplicate
        /// emission is observable: the assembly root itself sits inside
        /// the cycle (A -> B -> A).
        fn cyc_left_ir() -> ir::Module {
            ir::Module {
                name: "cyc_left",
                items: vec![ir::Item::Const(ir::ItemConst {
                    name: "CYCLE_LEFT_MARK".to_string(),
                    ty: ir::Type::Scalar(ir::ScalarType::U32),
                    expr: ir::Expr::Lit(ir::Lit::Int {
                        digits: "1".to_string(),
                        suffix: "u32".to_string(),
                    }),
                    attrs: vec![],
                })],
                attrs: vec![],
            }
        }
        fn cyc_right_ir() -> ir::Module {
            ir::Module {
                name: "cyc_right",
                items: vec![ir::Item::Const(ir::ItemConst {
                    name: "CYCLE_RIGHT_MARK".to_string(),
                    ty: ir::Type::Scalar(ir::ScalarType::U32),
                    expr: ir::Expr::Lit(ir::Lit::Int {
                        digits: "2".to_string(),
                        suffix: "u32".to_string(),
                    }),
                    attrs: vec![],
                })],
                attrs: vec![],
            }
        }
        static CYC_LEFT: Source = Source {
            id: 260,
            name: "cyc_left",
            imports: &[&CYC_RIGHT],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: cyc_left_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static CYC_RIGHT: Source = Source {
            id: 261,
            name: "cyc_right",
            imports: &[&CYC_LEFT],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: cyc_right_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn assemble_ir_emits_cycle_members_once() {
            // Assembling a module that sits inside an import cycle must
            // emit each member exactly once: without seeding the root's
            // id, the descent through `cyc_right` re-enters `cyc_left`
            // and appends its items before the outer frame does.
            let assembled = CYC_LEFT.assemble_ir().expect("assembly must terminate");
            let names = item_names(&assembled);
            let left_count = names
                .iter()
                .filter(|n| n.as_str() == "CYCLE_LEFT_MARK")
                .count();
            assert_eq!(
                left_count, 1,
                "the cycle member assembling the graph must not be emitted twice, got: {names:?}"
            );
            assert!(
                names.contains(&"CYCLE_RIGHT_MARK".to_string()),
                "the other cycle member must be flattened in, got: {names:?}"
            );
        }

        #[test]
        fn text_assembly_emits_cycle_members_once() {
            let src = CYC_LEFT.wgsl_source().expect("assembly must terminate");
            assert_eq!(
                src.matches("CYCLE_LEFT_MARK").count(),
                1,
                "the cycle member assembling the graph must not be rendered twice, got:\n{src}"
            );
            assert!(
                src.contains("CYCLE_RIGHT_MARK"),
                "the other cycle member must be flattened in, got:\n{src}"
            );
        }

        // --- Named re-exports (wgsl-rs#114) ---

        /// A defining module with a second template the named hop does
        /// NOT re-export, for name-scoping assertions.
        fn unexported_template_items() -> Vec<ir::Item> {
            vec![ir::Item::Fn(ir::ItemFn {
                type_params: vec![],
                const_params: vec![],
                fn_attrs: ir::FnAttrs::None,
                name: "hidden".to_string().into(),
                inputs: vec![],
                return_type: ir::ReturnType::Type {
                    annotation: ir::ReturnTypeAnnotation::None,
                    ty: ir::Type::TypeParam {
                        name: "T".to_string(),
                    },
                },
                block: ir::Block {
                    stmts: vec![ir::Stmt::Return(Some(ir::Expr::Ident("x".to_string())))],
                },
                attrs: vec![],
            })]
        }
        static NAMED_DEFS_TEMPLATES: [GenericTemplate; 2] = [
            GenericTemplate {
                name: "id",
                type_params: &["T"],
                const_params: &[],
                ir_constructor: id_template_items,
                dependencies: &DEP,
                method_dependencies: &EMPTY_METHOD_DEPS,
            },
            GenericTemplate {
                name: "hidden",
                type_params: &["T"],
                const_params: &[],
                ir_constructor: unexported_template_items,
                dependencies: &DEP,
                method_dependencies: &EMPTY_METHOD_DEPS,
            },
        ];
        static NAMED_DEFS: Source = Source {
            id: 268,
            name: "named_defs",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &NAMED_DEFS_TEMPLATES,
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        /// `pub use named_defs::id;` — the alias table entry is the
        /// only pub edge; it exposes exactly the name `id`.
        static NAMED_ID: NamedExport = NamedExport {
            name: "id",
            source: &NAMED_DEFS,
        };
        static NAMED_PRELUDE: Source = Source {
            id: 270,
            name: "named_prelude",
            imports: &[&NAMED_DEFS],
            reexports: &NO_SOURCES,
            named_exports: &[NAMED_ID],
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn named_reexport_resolves_templates() {
            // The crabslab-prelude shape (schell-166): a consumer that
            // only names the prelude resolves a template through the
            // prelude's NAMED re-export edge. Before wgsl-rs#114 this
            // failed with TemplateNotFound — named edges did not exist.
            let root = id_root!(271, &[&NAMED_PRELUDE]);
            let src = root
                .wgsl_source()
                .expect("id must resolve through the named re-export edge");
            assert!(
                src.matches("id_f32").count() == 1,
                "expected id_f32 exactly once, got:\n{src}"
            );
        }

        #[test]
        fn named_reexports_are_name_scoped() {
            // A named re-export exposes exactly ONE name: asking for a
            // different template through the same hop must not reach
            // the aliased source at all.
            static HIDDEN_INSTS: [TemplateInstantiation; 1] = [TemplateInstantiation {
                modules: &[&NAMED_PRELUDE],
                template_name: "hidden",
                type_args_constructor: f32_args,
                mangled_type_args: &["f32"],
                const_args_constructor: no_const_args,
                mangled_const_args: &[],
            }];
            static HIDDEN_ROOT: Source = Source {
                id: 272,
                name: "hidden_root",
                imports: &[&NAMED_PRELUDE],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &HIDDEN_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let err = HIDDEN_ROOT.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::TemplateNotFound {
                    available_templates,
                    ..
                } => {
                    assert!(
                        !available_templates.contains(&"hidden".to_string()),
                        "a named re-export must not leak the source's other templates, got: \
                         {available_templates:?}"
                    );
                }
                other => panic!("expected TemplateNotFound, got {other:?}"),
            }
        }

        /// A second hop that itself re-exports the prelude's name by
        /// name: resolution walks named edges recursively.
        static NAMED_ID_VIA_PRELUDE: NamedExport = NamedExport {
            name: "id",
            source: &NAMED_PRELUDE,
        };
        static NAMED_MID: Source = Source {
            id: 274,
            name: "named_mid",
            imports: &[&NAMED_PRELUDE],
            reexports: &NO_SOURCES,
            named_exports: &[NAMED_ID_VIA_PRELUDE],
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn named_reexports_chain_through_hops() {
            let root = id_root!(275, &[&NAMED_MID]);
            let src = root
                .wgsl_source()
                .expect("id must resolve through the named re-export chain");
            assert!(
                src.matches("id_f32").count() == 1,
                "expected id_f32 exactly once, got:\n{src}"
            );
        }

        #[test]
        fn colliding_named_reexports_are_ambiguous() {
            // `pub use defs::id;` and `pub use other_defs::id;` in one
            // hop: two named edges expose the same name from distinct
            // defining sources — a genuine ambiguity.
            static NAMED_DEFS_ID: NamedExport = NamedExport {
                name: "id",
                source: &DEFS,
            };
            static OTHER_DEFS_ID: NamedExport = NamedExport {
                name: "id",
                source: &OTHER_DEFS,
            };
            static AMBIGUOUS_HOP: Source = Source {
                id: 276,
                name: "ambiguous_hop",
                imports: &[&DEFS, &OTHER_DEFS],
                reexports: &NO_SOURCES,
                named_exports: &[NAMED_DEFS_ID, OTHER_DEFS_ID],
                ir_constructor: empty_source_ir,
                templates: &[],
                instantiations: &NO_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let root = id_root!(277, &[&AMBIGUOUS_HOP]);
            let err = root.wgsl_source().unwrap_err();
            match &err {
                crate::SourceError::AmbiguousTemplate {
                    matching_source_names,
                    ..
                } => {
                    assert!(
                        matching_source_names.contains(&"defs".to_string())
                            && matching_source_names.contains(&"other_defs".to_string()),
                        "expected matching sources [defs, other_defs], got \
                         {matching_source_names:?}"
                    );
                }
                other => panic!("expected AmbiguousTemplate, got {other:?}"),
            }
        }

        /// A pure re-export hop (no imports of its own): assembly must
        /// follow the recorded pub edges — glob and named alike — or
        /// items re-exported through it would reference definitions
        /// that never land.
        static GLOB_HOP_NO_IMPORTS: Source = Source {
            id: 278,
            name: "glob_hop_no_imports",
            imports: &NO_SOURCES,
            reexports: &[&CONSTS_MOD],
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static NAMED_CONST_EXPORT: NamedExport = NamedExport {
            name: "ASSEMBLED_CONST",
            source: &CONSTS_MOD,
        };
        static NAMED_HOP_NO_IMPORTS: Source = Source {
            id: 279,
            name: "named_hop_no_imports",
            imports: &NO_SOURCES,
            reexports: &NO_SOURCES,
            named_exports: &[NAMED_CONST_EXPORT],
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static GLOB_HOP_ROOT: Source = Source {
            id: 280,
            name: "glob_hop_root",
            imports: &[&GLOB_HOP_NO_IMPORTS],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };
        static NAMED_HOP_ROOT: Source = Source {
            id: 281,
            name: "named_hop_root",
            imports: &[&NAMED_HOP_NO_IMPORTS],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: empty_source_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn assembly_follows_pub_edges_of_import_free_hops() {
            let cases: [(&Source, &str); 2] =
                [(&GLOB_HOP_ROOT, "glob"), (&NAMED_HOP_ROOT, "named")];
            for (root, src_name) in cases {
                let assembled = root
                    .assemble_ir()
                    .unwrap_or_else(|e| panic!("{src_name} hop assembly failed: {e}"));
                let names = item_names(&assembled);
                assert!(
                    names.contains(&"ASSEMBLED_CONST".to_string()),
                    "a pub {src_name} re-export edge must fold its source's chunk, got: {names:?}"
                );
                let text = root
                    .wgsl_source()
                    .unwrap_or_else(|e| panic!("{src_name} hop text assembly failed: {e}"));
                assert!(
                    text.contains("ASSEMBLED_CONST"),
                    "a pub {src_name} re-export edge must fold its source's chunk, got:\n{text}"
                );
            }
        }

        // --- Named re-export harvest scoping (wgsl-rs#114 review) ---

        /// A chunk whose fn returns a plain struct named `hidden` — a
        /// template NAMED_DEFS defines but the prelude does NOT
        /// re-export. Because the named edge exposes exactly one name,
        /// `hidden` must NOT be harvested, or the #237 check would
        /// misclassify this reference as an unresolved generic.
        fn local_hidden_ir() -> ir::Module {
            ir::Module {
                name: "local_hidden_root",
                items: vec![ir::Item::Fn(ir::ItemFn {
                    type_params: vec![],
                    const_params: vec![],
                    fn_attrs: ir::FnAttrs::None,
                    name: "uses_local_hidden".to_string().into(),
                    inputs: vec![],
                    return_type: ir::ReturnType::Type {
                        annotation: ir::ReturnTypeAnnotation::None,
                        ty: ir::Type::Struct {
                            name: "hidden".to_string(),
                            generic_args: vec![],
                        },
                    },
                    block: ir::Block { stmts: vec![] },
                    attrs: vec![],
                })],
                attrs: vec![],
            }
        }
        static LOCAL_HIDDEN_ROOT: Source = Source {
            id: 282,
            name: "local_hidden_root",
            imports: &[&NAMED_PRELUDE],
            reexports: &NO_SOURCES,
            named_exports: &NO_NAMED,
            ir_constructor: local_hidden_ir,
            templates: &[],
            instantiations: &NO_INSTS,
            module_type_params: &NO_TYPE_PARAMS,
            compiled_instances: &[],
        };

        #[test]
        fn named_reexports_do_not_harvest_unexported_templates() {
            // Negative: `hidden` is not nameable through the named
            // edge, so the #237 check must not flag the chunk's
            // reference to it — on either assembly path.
            let assembled = LOCAL_HIDDEN_ROOT
                .assemble_ir()
                .expect("an unexported template name must not trip the #237 check");
            let names = item_names(&assembled);
            assert!(
                names.contains(&"uses_local_hidden".to_string()),
                "the chunk must assemble, got: {names:?}"
            );
            LOCAL_HIDDEN_ROOT
                .wgsl_source()
                .expect("the text path must not flag the reference either");

            // Positive control: a chunk referencing the EXPORTED name
            // `id` without instantiating it must still be flagged —
            // the exported name IS harvested through the named edge.
            fn unresolved_id_ir() -> ir::Module {
                ir::Module {
                    name: "unresolved_id_root",
                    items: vec![ir::Item::Fn(ir::ItemFn {
                        type_params: vec![],
                        const_params: vec![],
                        fn_attrs: ir::FnAttrs::None,
                        name: "calls_id".to_string().into(),
                        inputs: vec![],
                        return_type: ir::ReturnType::Default,
                        block: ir::Block {
                            stmts: vec![ir::Stmt::Expr {
                                expr: ir::Expr::FnCall {
                                    path: ir::FnPath::Ident {
                                        name: "id".to_string(),
                                        generic_args: vec![],
                                    },
                                    params: vec![],
                                },
                                has_semi: true,
                            }],
                        },
                        attrs: vec![],
                    })],
                    attrs: vec![],
                }
            }
            static UNRESOLVED_ID_ROOT: Source = Source {
                id: 283,
                name: "unresolved_id_root",
                imports: &[&NAMED_PRELUDE],
                reexports: &NO_SOURCES,
                named_exports: &NO_NAMED,
                ir_constructor: unresolved_id_ir,
                templates: &[],
                instantiations: &NO_INSTS,
                module_type_params: &NO_TYPE_PARAMS,
                compiled_instances: &[],
            };
            let err = UNRESOLVED_ID_ROOT.assemble_ir().unwrap_err();
            match &err {
                crate::SourceError::UnresolvedTemplateRef { template_name, .. } => {
                    assert_eq!(template_name, "id");
                }
                other => panic!("expected UnresolvedTemplateRef, got {other:?}"),
            }
        }
    }

    // --- Cross-module generic struct tests ---

    #[wgsl(crate_path = crate)]
    mod struct_provider {
        pub struct Pair<T: Copy> {
            pub a: T,
            pub b: T,
        }

        impl<T: Copy + std::ops::Add<Output = T>> Pair<T> {
            pub fn sum(p: Pair<T>) -> T {
                p.a + p.b
            }
        }
    }

    #[wgsl(crate_path = crate)]
    mod struct_consumer {
        use super::struct_provider::*;

        pub fn use_pair() -> f32 {
            let p: Pair<f32> = Pair::<f32> { a: 1.0, b: 2.0 };
            Pair::<f32>::sum(p)
        }
    }

    #[test]
    fn cross_module_generic_struct() {
        // The provider should have a template for "Pair"
        assert!(
            struct_provider::WGSL_SOURCE
                .templates
                .iter()
                .any(|t| t.name == "Pair"),
            "struct_provider should have a template named 'Pair', templates: {:?}",
            struct_provider::WGSL_SOURCE
                .templates
                .iter()
                .map(|t| t.name)
                .collect::<Vec<_>>()
        );

        // The consumer should produce WGSL with Pair_f32 and Pair_f32_sum
        let full_src = struct_consumer::WGSL_SOURCE.wgsl_source().unwrap();
        assert!(
            full_src.contains("Pair_f32"),
            "Expected Pair_f32 in assembled WGSL, got:\n{full_src}"
        );
        assert!(
            full_src.contains("Pair_f32_sum"),
            "Expected Pair_f32_sum in assembled WGSL, got:\n{full_src}"
        );

        // Verify Rust-side execution
        let result = struct_consumer::use_pair();
        assert!(
            (result - 3.0).abs() < f32::EPSILON,
            "1.0 + 2.0 should be 3.0, got {result}"
        );
    }

    // --- Generic linkage / generic entry-point tests ---

    #[wgsl(crate_path = crate, validate_with_instantiation_types(f32, f32))]
    pub mod generic_shader {
        use crate::std::*;

        // The uniform is generic via the pack's type parameter. Its
        // module-level type-parameter name is `FramePack_T`, independent of
        // any entry point's type params.
        pub struct FramePack<T> {
            #[uniform(group(0), binding(0))]
            pub frame: Uniform<T>,
        }

        // The fragment entry point has its own type parameter `T`. In the
        // emitted IR this becomes the positional name `frag_main_0`. `Copy`
        // lets `load!` move the value out of the CPU lock guard.
        #[fragment]
        pub fn frag_main<T: Convert<f32> + Wgsl + Copy>(pack: &FramePack<T>) -> Vec4f {
            vec4f(1.0, sin(f32(load!(pack.frame)) / 128.0), 0.0, 1.0)
        }
    }

    #[test]
    fn generic_module_is_template() {
        let m = &generic_shader::WGSL_SOURCE;
        assert!(m.is_template());
        // FramePack_T first (pack type param), then frag_main_0 (entry-point
        // param 0).
        assert_eq!(m.module_type_params, &["FramePack_T", "frag_main_0"]);
    }

    #[test]
    fn generic_module_template_source_wgsl_source_errors() {
        // After C2: `Source::wgsl_source` returns Err(TemplateWgsl) for a
        // template source. To get placeholder text, instantiate first.
        assert!(generic_shader::WGSL_SOURCE.wgsl_source().is_err());
    }

    #[test]
    fn generic_module_instantiate_substitutes_placeholders() {
        // Order matches `module_type_params`: FramePack_T first, then
        // frag_main_0.
        let m = generic_shader::instantiate::<f32, f32>();
        let src = ir::render_module(&m);
        assert!(
            !src.contains("__TPFramePack_T__") && !src.contains("__TPfrag_main_0__"),
            "expected no placeholders after instantiation, got:\n{src}"
        );
        assert!(
            src.contains("framepack__frame") && src.contains("f32"),
            "expected FramePack's uniform with f32 type, got:\n{src}"
        );
    }

    #[cfg(feature = "validation")]
    #[test]
    fn generic_module_validate_rejects_template() {
        // `validate()` returns an error for template sources — they have
        // unresolved placeholders that aren't valid WGSL.
        assert!(
            generic_shader::WGSL_SOURCE.validate().is_err(),
            "template sources should fail validation"
        );
    }

    #[test]
    fn generic_module_instantiate_produces_concrete_ir() {
        // The `instantiate` function produces an `ir::Module` with all type
        // params resolved. Its rendering should be free of placeholders.
        let m = generic_shader::instantiate::<f32, f32>();
        let src = ir::render_module(&m);
        assert!(!src.contains("__TPFramePack_T__"));
        assert!(!src.contains("__TPfrag_main_0__"));
        assert!(src.contains("f32"));
    }

    #[cfg(feature = "validation")]
    #[test]
    fn generic_module_instantiated_source_is_valid_wgsl() {
        let m = generic_shader::instantiate::<f32, f32>();
        let src = ir::render_module(&m);
        crate::validate_wgsl_source(&src)
            .expect("instantiated generic_shader should produce valid WGSL");
    }

    // Generic compute shader exercising two independent pack type
    // parameters, one per storage.
    #[wgsl(crate_path = crate, validate_with_instantiation_types(f32, u32, f32, u32))]
    pub mod generic_compute {
        use crate::std::*;

        pub struct InputPack<T> {
            #[storage(group(0), binding(0), read_write)]
            pub input: Storage<T>,
        }

        pub struct OutputPack<U> {
            #[storage(group(0), binding(1), read_write)]
            pub output: Storage<U>,
        }

        #[compute]
        #[workgroup_size(1)]
        pub fn cs_main<T: Wgsl>(_in_pack: &InputPack<T>) {}

        #[compute]
        #[workgroup_size(1)]
        pub fn cs_out<U: Wgsl>(_out_pack: &OutputPack<U>) {}
    }

    #[test]
    fn generic_compute_has_four_type_params() {
        let m = &generic_compute::WGSL_SOURCE;
        assert!(m.is_template());
        // Pack type params in pack declaration order, then entry-point
        // params in fn order.
        assert_eq!(
            m.module_type_params,
            &["InputPack_T", "OutputPack_U", "cs_main_0", "cs_out_0"]
        );
    }

    #[test]
    fn generic_compute_template_source_errors() {
        // After C2: Source::wgsl_source on a template returns
        // Err(SourceError::TemplateWgsl { .. }).
        let err = generic_compute::WGSL_SOURCE.wgsl_source().unwrap_err();
        match &err {
            crate::SourceError::TemplateWgsl {
                uninstantiated_source,
            } => {
                assert_eq!(uninstantiated_source.name, "generic_compute");
                assert_eq!(
                    uninstantiated_source.module_type_params,
                    &["InputPack_T", "OutputPack_U", "cs_main_0", "cs_out_0"]
                );
            }
            _ => unreachable!("expected TemplateWgsl for generic_compute"),
        }
        // The Display impl lists the source name and the type params so
        // users can quickly see what to instantiate.
        let msg = err.to_string();
        assert!(msg.contains("generic_compute"), "got: {msg}");
        assert!(
            msg.contains("InputPack_T") && msg.contains("OutputPack_U"),
            "got: {msg}"
        );
        assert!(msg.contains("instantiate"), "got: {msg}");
    }

    #[test]
    fn generic_compute_instantiate_substitutes_both() {
        let m = generic_compute::instantiate::<f32, u32, f32, u32>();
        let src = ir::render_module(&m);
        assert!(
            !src.contains("__TPInputPack_T__") && !src.contains("__TPOutputPack_U__"),
            "expect no pack placeholders, got:\n{src}"
        );
        assert!(!src.contains("__TPcs_main_0__") && !src.contains("__TPcs_out_0__"));
        assert!(src.contains("inputpack__input") && src.contains("outputpack__output"));
        assert!(src.contains("f32") && src.contains("u32"));
    }

    #[test]
    fn generic_compute_instantiate_binds_both_storages() {
        let m = generic_compute::instantiate::<f32, u32, f32, u32>();
        let src = ir::render_module(&m);
        assert!(!src.contains("__TPInputPack_T__"));
        assert!(!src.contains("__TPOutputPack_U__"));
        assert!(src.contains("f32") && src.contains("u32"));
    }

    // --- Multi-entry-point type param disambiguation tests ---

    // Module with two entry points that both use the letter `T` and
    // both access the same pack field via `get!`/`get_mut!`. This tests
    // that the `instantiate` function correctly disambiguates the type
    // params and generates the right `Type<Is = ...>` constraints.
    #[wgsl(crate_path = crate, validate_with_instantiation_types(f32, f32, f32))]
    pub mod multi_ep {
        use crate::std::*;

        pub struct DataPack<T> {
            #[storage(group(0), binding(0), read_write)]
            pub data: Storage<T>,
        }

        #[compute]
        #[workgroup_size(1)]
        pub fn read_as<T: Wgsl>(#[builtin(global_invocation_id)] _gid: Vec3u, pack: &DataPack<T>) {
            let _v = get!(pack.data);
        }

        #[compute]
        #[workgroup_size(1)]
        pub fn write_as<T: Wgsl>(#[builtin(global_invocation_id)] _gid: Vec3u, pack: &DataPack<T>) {
            let mut _v = get_mut!(pack.data);
        }
    }

    #[test]
    fn multi_ep_instantiate_substitutes_correctly() {
        // Three type params: DataPack_T, T_read_as, T_write_as.
        // Both entry-point type params are substituted with f32.
        let m = multi_ep::instantiate::<f32, f32, f32>();
        let src = ir::render_module(&m);
        assert!(
            !src.contains("__TPDataPack_T__"),
            "expected no placeholder for DataPack_T, got:\n{src}"
        );
        assert!(
            !src.contains("__TPread_as_0__") && !src.contains("__TPwrite_as_0__"),
            "expected no entry-point placeholders, got:\n{src}"
        );
        assert!(
            src.contains("f32"),
            "expected f32 type in output, got:\n{src}"
        );
    }

    #[test]
    fn multi_ep_disambiguated_type_params_are_independent() {
        // Even though both entry points use the letter `T`, the
        // `instantiate` function should have two independent type params
        // (T_read_as and T_write_as). This test verifies the constraints
        // are correct by using different concrete types: data = f32 for
        // the read path and data = f32 for the write path (they must agree
        // since DataPack_T: Type<Is = T_read_as> and DataPack_T: Type<Is =
        // T_write_as>, so T_read_as must equal T_write_as).
        let m = multi_ep::instantiate::<f32, f32, f32>();
        let src = ir::render_module(&m);
        assert!(!src.contains("__TPDataPack_T__"));
        assert!(src.contains("datapack__data"));
    }

    // --- Integer inter-stage IO (explicit @interpolate(flat)) ---

    // WGSL §13.3.1.4: user-defined vertex outputs and fragment inputs of
    // integer type must always be declared `@interpolate(flat)`. wgpu 30 /
    // naga 30 no longer imply it, so the renderer emits the attribute
    // explicitly when the source does not. The `__validate_wgsl` test
    // auto-emitted for this module fails under naga 30 if the emission
    // goes missing.
    #[wgsl(crate_path = crate)]
    pub mod integer_io {
        use crate::std::*;

        /// Vertex output / fragment input — a single struct shared across
        /// stages, carrying an integer varying at `@location(1)`.
        pub struct Varyings {
            #[builtin(position)]
            pub clip_position: Vec4f,
            #[location(0)]
            pub uv: Vec2f,
            #[location(1)]
            pub material: u32,
        }

        #[vertex]
        pub fn vtx_main(#[builtin(vertex_index)] vertex_index: u32) -> Varyings {
            let x = f32((vertex_index & 1u32) * 2u32) * 2.0 - 1.0;
            let y = f32((vertex_index >> 1u32) * 2u32) * 2.0 - 1.0;
            Varyings {
                clip_position: vec4f(x, y, 0.0, 1.0),
                uv: vec2f((x + 1.0) / 2.0, (y + 1.0) / 2.0),
                material: vertex_index % 3u32,
            }
        }

        #[fragment]
        pub fn frag_main(input: Varyings) -> Vec4f {
            vec4f(input.uv.x, input.uv.y, f32(input.material), 1.0)
        }
    }

    #[test]
    fn integer_location_io_carries_explicit_flat() {
        let src = integer_io::WGSL_SOURCE
            .wgsl_source()
            .expect("non-template source renders");
        assert!(
            src.contains("@location(1) @interpolate(flat) material: u32"),
            "integer location must carry explicit @interpolate(flat), got:\n{src}"
        );
        assert!(
            !src.contains("@location(0) @interpolate"),
            "float location keeps default interpolation, got:\n{src}"
        );
    }
}

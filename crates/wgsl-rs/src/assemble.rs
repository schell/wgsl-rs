//! IR-level source assembly.
//!
//! [`Source::assemble_ir`] is the IR-level counterpart of
//! [`Source::wgsl_source`]: instead of rendering each imported source to
//! WGSL text, it concatenates their IR items — imported sources first
//! (depth-first, deduplicated by [`Source::id`]), then this module's own
//! items, then cross-source template instantiations. The macro-emitted
//! `instantiate()` (concrete modules) and `instantiate::<T>()` (template
//! modules) both return this assembly, so every consumer that builds a
//! pipeline from a module sees every imported item (wgsl-rs#195).
//!
//! The walk mirrors the text path exactly, including its two safeguards:
//! instances that a provider's own compile-time monomorphization already
//! emitted are skipped (the `emitted_names` cross-chunk dedup), and
//! references to generic templates that were never resolved fail with
//! the structured [`SourceError::UnresolvedTemplateRef`] (wgsl-rs#237)
//! instead of leaking an un-mangled identifier into WGSL validation.
//!
//! Template sources assemble too: their own items keep their
//! `Type::TypeParam` nodes, which `instantiate::<T>()` replaces with
//! concrete types after assembly. Imported sources are concrete by
//! construction, so the substitution leaves them untouched.
//!
//! Deshadowing is deliberately deferred, matching the linkage analyzer's
//! expectations: `analyze_ir_module` deshadows the assembled IR, and the
//! text path deshadows per chunk during [`Source::wgsl_source`].
//! Deshadowing here as well would be redundant (the pass is idempotent
//! but wastes work). The #237 checks below do not need deshadowed input:
//! the detector matches type names, which the deshadow pass (a
//! local-variable renamer) never touches.

use std::collections::{HashMap, HashSet};

use crate::{
    EmittedNames, EmittedProvenance, MethodArgSlot, Source, SourceError, build_instance_items,
    collect_template_names, ir, resolve_template,
};

impl Source {
    /// Returns the fully assembled IR for this source and all its
    /// imports, including cross-source template instantiations.
    ///
    /// This is the IR-level counterpart of [`Self::wgsl_source`]: the
    /// same import graph (every edge, any visibility), the same
    /// re-export-aware template resolution, and the same safeguards —
    /// monomorphization cross-chunk dedup and the wgsl-rs#237
    /// unresolved-reference check — but concatenating IR items instead
    /// of rendering text. Template sources are allowed — their own
    /// items keep `Type::TypeParam` nodes for [`ir::substitute_types`]
    /// to replace afterwards.
    ///
    /// Deshadowing is not performed: the linkage analyzer deshadows
    /// during `analyze_ir_module`, and the text path deshadows per
    /// chunk. When you want WGSL text, prefer [`Self::wgsl_source`].
    ///
    /// The returned IR is owned and freshly constructed on each call.
    pub fn assemble_ir(&self) -> Result<ir::Module, SourceError<'_>> {
        let mut visited: HashSet<u64> = HashSet::new();
        // Seed the assembly root's own id: when the root sits inside an
        // import cycle (A -> B -> A), the recursive descent through the
        // imports would otherwise re-enter and emit the root's items a
        // second time before the outer frame appends them (the loop
        // below only marks nodes it descends *into*).
        visited.insert(self.id);
        let mut seen: HashSet<(u64, String, Vec<String>, Vec<String>)> = HashSet::new();
        // Top-level struct and function names actually emitted by
        // assembled source chunks, for the instance cross-chunk dedup,
        // with their provenance.
        let mut emitted_names = EmittedNames::new();
        let mut items: Vec<ir::Item> = Vec::new();
        let mut root_own_bounds: (usize, usize) = (0, 0);
        collect_ir_items(
            self,
            &mut visited,
            &mut seen,
            &mut emitted_names,
            &mut items,
            true,
            &mut root_own_bounds,
        )?;
        Ok(ir::Module {
            name: self.name,
            items,
            attrs: Vec::new(),
        })
    }

    /// Like [`Self::assemble_ir`], but also resolves the same-module
    /// free-function template calls that the macro deferred to the
    /// runtime: the generic calls inside an instantiated generic entry
    /// point (`axis_mul::<D>(..)`), whose const-param slots are
    /// runtime-resolver-owned values the macro can neither key nor
    /// stamp.
    ///
    /// `subst_types` binds type-parameter slots in the deferred calls'
    /// argument lists (the macro-emitted `instantiate::<…>()` type
    /// substitution map, keyed by the entry points' positional encoded
    /// names), and `consts` binds the const-param slots (keyed by the
    /// `{fn}_c{i}` encoding). Each resolved call's target instance is
    /// stamped through the same pipeline cross-source instantiations
    /// use — dependency recursion, method dependencies, the provenance
    /// dedup with the provider's macro-time instances, and the
    /// collision checks — so a resolved instance, a provider-compiled
    /// one, and an assembled dependency instance all share one name
    /// space with one set of loud-failure rules. Unbindable slots are a
    /// loud [`SourceError::UnresolvedTemplateCall`], never a silent
    /// placeholder.
    pub fn assemble_ir_resolved(
        &self,
        subst_types: &HashMap<String, ir::Type>,
        consts: &HashMap<String, ir::ConstValue>,
    ) -> Result<ir::Module, SourceError<'_>> {
        let mut visited: HashSet<u64> = HashSet::new();
        visited.insert(self.id);
        let mut seen: HashSet<(u64, String, Vec<String>, Vec<String>)> = HashSet::new();
        let mut emitted_names = EmittedNames::new();
        let mut items: Vec<ir::Item> = Vec::new();
        let mut root_own_bounds: (usize, usize) = (0, 0);
        collect_ir_items(
            self,
            &mut visited,
            &mut seen,
            &mut emitted_names,
            &mut items,
            true,
            &mut root_own_bounds,
        )?;

        // The resolver's scope is exactly the root's own items chunk:
        // deferred calls can only live there. Template and instantiation
        // chunks are dependency-resolved by the machinery that stamps
        // them (their call sites carry substituted arguments whose
        // composition names the stamped instance), and the macro fences
        // make resolver-owned shapes impossible anywhere else.
        let (start, end) = root_own_bounds;
        let mut chunks: Vec<ir::Item> = Vec::new();
        let resolve_result =
            ir::resolve_free_fn_calls(&mut items[start..end], &mut |name, args| {
                self.resolve_deferred_call(
                    name,
                    args,
                    subst_types,
                    consts,
                    &mut seen,
                    &mut emitted_names,
                    &mut chunks,
                )
                .map_err(|error| error.to_string())
            });
        if let Err(message) = resolve_result {
            return Err(SourceError::UnresolvedTemplateCall {
                source_name: self.name.to_string(),
                message,
            });
        }
        items.extend(chunks);
        Ok(ir::Module {
            name: self.name,
            items,
            attrs: Vec::new(),
        })
    }

    /// Resolve one deferred same-module template call: bind its argument
    /// slots (`subst_types` for type params, `consts` for const-param
    /// slots), compose the instance name the way every other stamping
    /// path composes it (bucketed `mangle([base, type args…, const
    /// args…])`), and stamp it through
    /// [`collect_ir_instantiation`]. Returns the instance fn name the
    /// call site is rewritten to.
    #[allow(clippy::too_many_arguments)]
    fn resolve_deferred_call(
        &self,
        name: &str,
        args: &[ir::GenericArg],
        subst_types: &HashMap<String, ir::Type>,
        consts: &HashMap<String, ir::ConstValue>,
        seen: &mut HashSet<(u64, String, Vec<String>, Vec<String>)>,
        emitted_names: &mut EmittedNames,
        chunks: &mut Vec<ir::Item>,
    ) -> Result<String, SourceError<'_>> {
        let Some(template) = self.templates.iter().find(|t| t.name == name) else {
            return Err(SourceError::UnresolvedTemplateCall {
                source_name: self.name.to_string(),
                message: format!(
                    "deferred call '{name}::<...>' does not name a template of source '{}'; \
                     generic calls inside entry points must target a same-module generic function \
                     with matching generic parameters",
                    self.name
                ),
            });
        };
        let expected = template.type_params.len() + template.const_params.len();
        if expected != args.len() {
            return Err(SourceError::UnresolvedTemplateCall {
                source_name: self.name.to_string(),
                message: format!(
                    "deferred call '{name}::<...>' supplies {} generic argument(s), but the \
                     template expects {} ({} type + {} const)",
                    args.len(),
                    expected,
                    template.type_params.len(),
                    template.const_params.len()
                ),
            });
        }

        let mut types: Vec<ir::Type> = Vec::with_capacity(args.len());
        let mut values: Vec<ir::ConstValue> = Vec::with_capacity(args.len());
        let mut mangled_types: Vec<String> = Vec::with_capacity(args.len());
        let mut mangled_consts: Vec<String> = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                ir::GenericArg::Type(ty) => {
                    // Slot binding is DEEP: a compound type argument
                    // like `[T; D]` carries its slots nested in the
                    // tree, and both kinds must bind or the stamped body
                    // keeps a placeholder and the composed instance name
                    // ignores the bound values. Unbound idents are NOT an
                    // error: a WGSL-visible module constant spelled in an
                    // array length renders as itself.
                    let mut concrete = ty.clone();
                    ir::substitute_type_deep(&mut concrete, subst_types, consts);
                    if ir::type_has_unbound_slot(&concrete) {
                        return Err(SourceError::UnresolvedTemplateCall {
                            source_name: self.name.to_string(),
                            message: format!(
                                "deferred call '{name}::<...>' carries an unbound type-parameter \
                                 slot inside a type argument; every entry-point type parameter \
                                 must be supplied by the instantiate call"
                            ),
                        });
                    }
                    mangled_types.push(ir::type_to_ident(&concrete));
                    types.push(concrete);
                }
                ir::GenericArg::Const(ir::ConstArg::Value(value)) => {
                    values.push(*value);
                    mangled_consts.push(ir::const_value_to_ident(value));
                }
                ir::GenericArg::Const(ir::ConstArg::Param(p)) => {
                    let Some(&value) = consts.get(p) else {
                        return Err(SourceError::UnresolvedTemplateCall {
                            source_name: self.name.to_string(),
                            message: format!(
                                "const-param slot '{p}' of the deferred call '{name}::<...>' has \
                                 no binding in this instantiation's consts; every entry-point \
                                 const parameter must be supplied by the instantiate call"
                            ),
                        });
                    };
                    values.push(value);
                    mangled_consts.push(ir::const_value_to_ident(&value));
                }
            }
        }

        let instance_name = if mangled_types.is_empty() && mangled_consts.is_empty() {
            name.to_string()
        } else {
            let mut components = Vec::with_capacity(1 + mangled_types.len() + mangled_consts.len());
            components.push(name.to_string());
            components.extend(mangled_types.iter().cloned());
            components.extend(mangled_consts.iter().cloned());
            let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
            ir::mangle(&str_components)
        };

        // Stamp (or verify the provenance of) the instance through the
        // same pipeline cross-source instantiations use; a duplicate
        // shape dedups on `seen`, a provider-compiled instance dedups on
        // provenance, and an authored collision fails loudly instead of
        // retargeting the rewritten call at the wrong body.
        collect_ir_instantiation(
            &[self],
            name,
            &mangled_types,
            &mangled_consts,
            &types,
            &values,
            seen,
            emitted_names,
            chunks,
        )?;
        Ok(instance_name)
    }
}

/// Concatenate `source` and its transitive imports' IR items into `out`
/// (imports first, depth-first, deduplicated by id), then append this
/// source's own items and its cross-source template instantiations.
///
/// `root_own_bounds` records the out-slice span of the ROOT source's own
/// items — the only items a root-module assembly can contain deferred
/// same-module template calls in. Nested frames (imports, re-exports)
/// leave it untouched.
#[allow(clippy::too_many_arguments)]
fn collect_ir_items<'a>(
    source: &'a Source,
    visited: &mut HashSet<u64>,
    seen: &mut HashSet<(u64, String, Vec<String>, Vec<String>)>,
    emitted_names: &mut EmittedNames,
    out: &mut Vec<ir::Item>,
    is_root: bool,
    root_own_bounds: &mut (usize, usize),
) -> Result<(), SourceError<'a>> {
    // Imports first (depth-first, deduplicated by source id).
    for m in source.imports {
        if visited.insert(m.id) {
            collect_ir_items(m, visited, seen, emitted_names, out, false, root_own_bounds)?;
        }
    }

    // Public re-export edges fold the same way: downstream modules can
    // name items through them (glob re-exports expose every name of
    // their source, named re-exports exactly one), so the re-exported
    // chunks must be present in the assembly. Without this, an item
    // re-exported through a hop would reference a definition that never
    // lands (wgsl-rs#114).
    for reexport in source.reexports {
        if visited.insert(reexport.id) {
            collect_ir_items(
                reexport,
                visited,
                seen,
                emitted_names,
                out,
                false,
                root_own_bounds,
            )?;
        }
    }
    for named in source.named_exports {
        if visited.insert(named.source.id) {
            collect_ir_items(
                named.source,
                visited,
                seen,
                emitted_names,
                out,
                false,
                root_own_bounds,
            )?;
        }
    }

    // This source's own items. Flag references to generic templates
    // that were never resolved (wgsl-rs#237), mirroring the text path's
    // per-chunk check: the name set is the names *this module* can
    // name, so middle modules' private imports are covered too.
    let ir_module = (source.ir_constructor)();
    let mut template_names: HashSet<String> = HashSet::new();
    collect_template_names(source, &mut template_names);
    if let Some(offense) = ir::find_unresolved_template_refs(&ir_module.items, &template_names) {
        return Err(SourceError::UnresolvedTemplateRef {
            source_name: source.name.to_string(),
            template_name: offense.template,
            member: offense.member,
            has_type_args: offense.has_type_args,
        });
    }
    // Record this chunk's top-level definitions so later instance
    // chunks can deduplicate against them: a provider's own
    // compile-time monomorphization may already contain the very
    // instantiation a consumer requests. Provenance (wgsl-rs#5) mirrors
    // the text path: compiled-instance names carry their template,
    // authored names are plain, and the first chunk's record wins.
    for record in source.compiled_instances {
        emitted_names
            .entry(record.name.to_string())
            .or_insert_with(|| {
                vec![EmittedProvenance::Compiled {
                    source_id: source.id,
                    template_name: record.template_name.to_string(),
                    source_name: source.name.to_string(),
                }]
            });
    }
    for item in &ir_module.items {
        match item {
            ir::Item::Struct(s) => {
                emitted_names.entry(s.name.to_string()).or_insert_with(|| {
                    vec![EmittedProvenance::Authored {
                        source_name: source.name.to_string(),
                    }]
                });
            }
            ir::Item::Fn(f) => {
                emitted_names.entry(f.name.to_string()).or_insert_with(|| {
                    vec![EmittedProvenance::Authored {
                        source_name: source.name.to_string(),
                    }]
                });
            }
            _ => {}
        }
    }
    if is_root {
        root_own_bounds.0 = out.len();
    }
    out.extend(ir_module.items);
    if is_root {
        root_own_bounds.1 = out.len();
    }

    // Cross-source template instantiations.
    for inst in source.instantiations {
        let mangled: Vec<String> = inst
            .mangled_type_args
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let mangled_consts: Vec<String> = inst
            .mangled_const_args
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let type_args = (inst.type_args_constructor)();
        let const_args = (inst.const_args_constructor)();
        collect_ir_instantiation(
            inst.modules,
            inst.template_name,
            &mangled,
            &mangled_consts,
            &type_args,
            &const_args,
            seen,
            emitted_names,
            out,
        )?;
    }
    Ok(())
}

/// Resolve `template_name` among `sources` — through public re-export
/// edges, exactly like text assembly (wgsl-rs#238) — and append the
/// instantiated items to `out`, dependencies first, deduplicating on
/// `(defining source id, template name, mangled type args, mangled
/// const args)` and against names already emitted by source chunks.
#[allow(clippy::too_many_arguments)]
fn collect_ir_instantiation<'a>(
    sources: &[&'a Source],
    template_name: &str,
    mangled_type_args: &[String],
    mangled_const_args: &[String],
    type_args: &[ir::Type],
    const_args: &[ir::ConstValue],
    seen: &mut HashSet<(u64, String, Vec<String>, Vec<String>)>,
    emitted_names: &mut EmittedNames,
    out: &mut Vec<ir::Item>,
) -> Result<(), SourceError<'a>> {
    let (source, template) = resolve_template(sources, template_name, mangled_type_args)?;

    let key = (
        source.id,
        template_name.to_string(),
        mangled_type_args.to_vec(),
        mangled_const_args.to_vec(),
    );
    if !seen.insert(key) {
        return Ok(()); // Already assembled.
    }

    // Recursively assemble dependencies first.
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
        // `type_param_mapping` is a future extension, matching text
        // assembly.
        collect_ir_instantiation(
            &[source],
            dep.callee,
            &dep_mangled,
            mangled_const_args,
            &dep_args,
            const_args,
            seen,
            emitted_names,
            out,
        )?;
    }

    let items = build_instance_items(
        template,
        type_args,
        const_args,
        mangled_type_args,
        mangled_const_args,
    );

    // Method dependencies (wgslrs-17.6): instantiate the shipped method
    // templates referenced by this template's body and rewrite the
    // shipped call sites to the method instances, mirroring the text
    // path. Each rewrite records the call's mapped method args (the
    // substituted ir::Types the shipped call carries after
    // substitution) so a body calling the same method with two
    // different mappings targets two different instances.
    let mut items = items;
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
        let (instance_name, chunk) = crate::instantiate_method_dep(
            source,
            mdep,
            type_args,
            const_args,
            &spec_args,
            seen,
            emitted_names,
        )?;
        if !chunk.is_empty() {
            out.extend(chunk);
        }
        method_rewrites.push(ir::Rewrite {
            self_name: mdep.self_name.to_string(),
            method: mdep.method.to_string(),
            spec_args,
            instance_name,
        });
    }
    ir::rewrite_method_calls(&mut items, &method_rewrites);

    // Cross-chunk dedup with provenance, mirroring the text path
    // (wgsl-rs#5): the provider's own source chunk may already contain
    // this very instantiation — its macro-time monomorphizer compiled
    // it (recorded in `Source::compiled_instances`) — and appending the
    // runtime instance again would double-define the struct (or fn).
    // The check is against names *emitted by assembled chunks*
    // (`emitted_names`), not against the whole item list.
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

    // Flag references to *other* generic templates that this
    // instance's body could not resolve (wgsl-rs#237), mirroring the
    // text path: the body was written in the defining module, so it is
    // checked against the names *that module* can name. Without this
    // the broken name reaches WGSL validation as an un-mangled
    // identifier.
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

    out.extend(items);
    Ok(())
}

//! Render IR to WGSL source text.
//!
//! This module walks an [`crate::Module`] (or any sub-tree) and
//! produces a pretty-printed WGSL string with 4-space indentation.
//! It is the canonical (and only) WGSL emitter in the project.
//!
//! The renderer is responsible for all WGSL-specific lowering that the IR
//! intentionally leaves un-baked:
//!
//! * Builtin Rust function names are translated to WGSL camelCase (see
//!   [`builtin_lookup`]).
//! * `Expr::Struct` field names are dropped and emitted positionally.
//! * `Impl` blocks have their methods / constants name-mangled to
//!   `StructName_member` (via [`crate::mangle()`], which escapes underscores).
//! * Enum discriminants auto-increment starting from 0.
//! * `let mut` (`Local::mutable == true`) renders as `var`; `let` renders as
//!   `let`.
//! * Vector / matrix constructors lower-case their type names.
//! * Integer suffix translation (`u32` / `usize` → `u`, `i32` / `isize` → `i`).

use crate::{
    substitute::{const_value_to_ident, generic_arg_to_ident},
    *,
};

pub mod builtin_lookup;

/// Render a [`Module`] to a complete WGSL source string.
pub fn render_module(module: &Module) -> String {
    render_items(&module.items)
}

/// Whether any storage texture in the given items uses a tier-1 texel
/// format (WGSL §6.6.1), requiring the `texture_formats_tier1` language
/// extension to be enabled. Callers that assemble WGSL from multiple
/// rendered chunks should check this and prepend `enable
/// texture_formats_tier1;` once at the very start of the final source.
pub fn items_need_tier1_extension(items: &[Item]) -> bool {
    fn type_uses_tier1(ty: &Type) -> bool {
        match ty {
            Type::TextureStorage { format, .. } => format.requires_tier1(),
            Type::Array { elem, .. }
            | Type::RuntimeArray { elem }
            | Type::Atomic { elem }
            | Type::Ptr { elem, .. } => type_uses_tier1(elem),
            Type::Struct { generic_args, .. } => generic_args
                .iter()
                .any(|arg| matches!(arg, GenericArg::Type(ty) if type_uses_tier1(ty))),
            _ => false,
        }
    }
    fn fn_uses_tier1(f: &ItemFn) -> bool {
        f.inputs.iter().any(|p| type_uses_tier1(&p.ty))
            || matches!(&f.return_type, ReturnType::Type { ty, .. } if type_uses_tier1(ty))
    }
    items.iter().any(|item| match item {
        Item::Texture(t) => type_uses_tier1(&t.ty),
        Item::Fn(f) => fn_uses_tier1(f),
        Item::Struct(s) => s.fields.iter().any(|f| type_uses_tier1(&f.ty)),
        Item::Const(c) => type_uses_tier1(&c.ty),
        Item::Impl(i) => i.items.iter().any(|impl_item| match impl_item {
            ImplItem::Fn(f) => fn_uses_tier1(f),
            ImplItem::Const(c) => type_uses_tier1(&c.ty),
            ImplItem::Type(_) => false,
        }),
        _ => false,
    })
}

/// Render a slice of [`Item`]s (e.g. an instantiated generic template) to
/// a WGSL source string. No leading or trailing blank lines are inserted
/// beyond what each item produces.
pub fn render_items(items: &[Item]) -> String {
    let mut w = Writer::new();
    for item in items {
        write_item(&mut w, item);
    }
    w.finish()
}

/// Render a single [`Item`] to a WGSL source string.
pub fn render_item(item: &Item) -> String {
    let mut w = Writer::new();
    write_item(&mut w, item);
    w.finish()
}

/// Render a single [`Type`] to its WGSL source form (e.g. `f32`,
/// `vec4f`, `array<u32, 4>`). Does not include any indentation or
/// trailing newline.
pub fn render_type(ty: &Type) -> String {
    let mut w = Writer::new();
    write_type(&mut w, ty);
    let mut out = std::mem::take(&mut w.cur);
    if !w.lines.is_empty() {
        // Shouldn't happen for a Type, but fall back to joining anyway.
        let mut joined = w.lines.join("\n");
        if !out.is_empty() {
            joined.push('\n');
            joined.push_str(&out);
        }
        out = joined;
    }
    out
}

/// Render a single [`Expr`] to its WGSL source form. Does not include
/// any indentation or trailing newline.
pub fn render_expr(expr: &Expr) -> String {
    let mut w = Writer::new();
    write_expr(&mut w, expr);
    let mut out = std::mem::take(&mut w.cur);
    if !w.lines.is_empty() {
        let mut joined = w.lines.join("\n");
        if !out.is_empty() {
            joined.push('\n');
            joined.push_str(&out);
        }
        out = joined;
    }
    out
}

/// Render a single [`Stmt`] to its WGSL source form, including a
/// trailing newline (and any nested block content). Indentation starts
/// at zero.
pub fn render_stmt(stmt: &Stmt) -> String {
    let mut w = Writer::new();
    write_stmt(&mut w, stmt);
    w.finish()
}

/// Render a single [`Block`] to its WGSL source form, including the
/// surrounding braces.
pub fn render_block(block: &Block) -> String {
    let mut w = Writer::new();
    write_block(&mut w, block);
    w.finish()
}

// ===== Writer =====

struct Writer {
    /// Already-finalized lines.
    lines: Vec<String>,
    /// The current in-progress line (no trailing newline).
    cur: String,
    /// Current indentation level (in 4-space steps).
    indent: usize,
}

impl Writer {
    fn new() -> Self {
        Self {
            lines: Vec::new(),
            cur: String::new(),
            indent: 0,
        }
    }

    /// Finish, returning the joined source. Joins with `\n` and ensures a
    /// final newline.
    fn finish(mut self) -> String {
        if !self.cur.is_empty() {
            self.lines.push(std::mem::take(&mut self.cur));
        }
        // Drop trailing empty lines.
        while self.lines.last().map(|s| s.is_empty()).unwrap_or(false) {
            self.lines.pop();
        }
        let mut out = self.lines.join("\n");
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    /// Push the current line into [`lines`] and start a new one.
    fn newline(&mut self) {
        // If we're starting a fresh line and the current line is empty, we
        // still emit one (this is how blank separator lines are produced).
        let line = std::mem::take(&mut self.cur);
        self.lines.push(line);
    }

    /// Ensure that the next write begins on a fresh, properly-indented
    /// line.
    fn start_line(&mut self) {
        if !self.cur.is_empty() {
            self.newline();
        }
        for _ in 0..self.indent {
            self.cur.push_str("    ");
        }
    }

    /// Ensure there is at least one fully-blank line between the previous
    /// content and the next item to be written.
    fn blank_line(&mut self) {
        if !self.cur.is_empty() {
            self.newline();
        }
        // If the last line isn't already blank and we have prior output,
        // add one blank line.
        match self.lines.last() {
            None => {}
            Some(last) if last.is_empty() => {}
            _ => self.lines.push(String::new()),
        }
    }

    fn write(&mut self, s: &str) {
        self.cur.push_str(s);
    }

    fn space(&mut self) {
        self.cur.push(' ');
    }
}

// ===== Items =====

fn write_item(w: &mut Writer, item: &Item) {
    match item {
        Item::Const(c) => {
            w.start_line();
            write_const(w, c);
            w.newline();
        }
        Item::Uniform(u) => {
            w.start_line();
            w.write(&format!("@group({}) @binding({}) ", u.group, u.binding));
            w.write("var<uniform> ");
            w.write(&u.name);
            w.write(": ");
            write_type(w, &u.ty);
            w.write(";");
            w.newline();
        }
        Item::Storage(s) => {
            w.start_line();
            w.write(&format!("@group({}) @binding({}) ", s.group, s.binding));
            let acc = match s.access {
                StorageAccess::Read => "read",
                StorageAccess::ReadWrite => "read_write",
            };
            w.write(&format!("var<storage, {acc}> "));
            w.write(&s.name);
            w.write(": ");
            write_type(w, &s.ty);
            w.write(";");
            w.newline();
        }
        Item::Workgroup(wg) => {
            w.start_line();
            w.write("var<workgroup> ");
            w.write(&wg.name);
            w.write(": ");
            write_type(w, &wg.ty);
            w.write(";");
            w.newline();
        }
        Item::Sampler(s) => {
            w.start_line();
            w.write(&format!("@group({}) @binding({}) ", s.group, s.binding));
            w.write("var ");
            w.write(&s.name);
            w.write(": ");
            write_type(w, &s.ty);
            w.write(";");
            w.newline();
        }
        Item::Texture(t) => {
            w.start_line();
            w.write(&format!("@group({}) @binding({}) ", t.group, t.binding));
            w.write("var ");
            w.write(&t.name);
            w.write(": ");
            write_type(w, &t.ty);
            w.write(";");
            w.newline();
        }
        Item::Fn(f) => {
            w.blank_line();
            write_fn(w, f, None);
        }
        Item::Struct(s) => {
            w.blank_line();
            write_struct(w, s);
        }
        Item::Impl(i) => {
            for ii in &i.items {
                match ii {
                    ImplItem::Const(c) => {
                        let mangled = mangle(&[&i.self_ty, &c.name]);
                        let mc = ItemConst {
                            name: mangled,
                            ty: c.ty.clone(),
                            expr: c.expr.clone(),
                            attrs: c.attrs.clone(),
                        };
                        w.start_line();
                        write_const(w, &mc);
                        w.newline();
                    }
                    ImplItem::Fn(f) => {
                        let mangled = mangle(&[&i.self_ty, &f.name]);
                        w.blank_line();
                        write_fn(w, f, Some(&mangled));
                    }
                    ImplItem::Type(t) => {
                        // Emit as a module-scope WGSL `alias`.
                        let mangled = mangle(&[&i.self_ty, &t.name]);
                        w.start_line();
                        w.write("alias ");
                        w.write(&mangled);
                        w.write(" = ");
                        write_type(w, &t.ty);
                        w.write(";");
                        w.newline();
                    }
                }
            }
        }
        Item::Enum(e) => {
            w.start_line();
            w.write("alias ");
            w.write(&e.name);
            w.write(" = u32;");
            w.newline();
            let mut next: u32 = 0;
            for v in &e.variants {
                let value = if let Some(d) = v.discriminant {
                    next = d;
                    d
                } else {
                    next
                };
                let variant_name = mangle(&[&e.name, &v.name]);
                w.start_line();
                w.write("const ");
                w.write(&variant_name);
                w.write(": u32 = ");
                w.write(&format!("{value}u"));
                w.write(";");
                w.newline();
                next = next.wrapping_add(1);
            }
        }
    }
}

fn write_const(w: &mut Writer, c: &ItemConst) {
    w.write("const ");
    w.write(&c.name);
    w.write(": ");
    write_type(w, &c.ty);
    w.write(" = ");
    write_expr(w, &c.expr);
    w.write(";");
}

fn write_struct(w: &mut Writer, s: &ItemStruct) {
    w.start_line();
    w.write("struct ");
    w.write(&s.name);
    w.write(" {");
    w.newline();
    w.indent += 1;
    // Omit phantom fields from the rendered WGSL. They are retained in the
    // IR for extension visibility (so an extension can see which type
    // parameter each phantom slot binds) but have no WGSL representation.
    let renderable: Vec<&Field> = s.fields.iter().filter(|f| !is_phantom(&f.ty)).collect();
    let n = renderable.len();
    for (i, f) in renderable.iter().enumerate() {
        w.start_line();
        write_inter_stage_io_attrs(w, &f.inter_stage_io, &f.ty);
        w.write(&f.name);
        w.write(": ");
        write_type(w, &f.ty);
        if i + 1 < n {
            w.write(",");
        }
        w.newline();
    }
    w.indent -= 1;
    w.start_line();
    w.write("}");
    w.newline();
}

/// Returns true if `ty` is a `PhantomData<_>` marker that should be omitted
/// from rendered WGSL.
fn is_phantom(ty: &Type) -> bool {
    matches!(ty, Type::Phantom { .. })
}

fn write_fn(w: &mut Writer, f: &ItemFn, override_name: Option<&str>) {
    w.start_line();
    match &f.fn_attrs {
        FnAttrs::None => {}
        FnAttrs::Vertex => {
            w.write("@vertex ");
        }
        FnAttrs::Fragment => {
            w.write("@fragment ");
        }
        FnAttrs::Compute { workgroup_size } => {
            w.write("@compute ");
            w.write("@workgroup_size(");
            w.write(&workgroup_size.x.to_string());
            if let Some(y) = workgroup_size.y {
                w.write(", ");
                w.write(&y.to_string());
            }
            if let Some(z) = workgroup_size.z {
                w.write(", ");
                w.write(&z.to_string());
            }
            w.write(") ");
        }
    }
    w.write("fn ");
    w.write(override_name.unwrap_or(&f.name));
    w.write("(");
    let n = f.inputs.len();
    if n > 4 {
        w.newline();
        w.indent += 1;
        for arg in f.inputs.iter() {
            w.start_line();
            write_inter_stage_io_attrs(w, &arg.inter_stage_io, &arg.ty);
            w.write(&arg.name);
            w.write(": ");
            write_type(w, &arg.ty);
            // Always emit a trailing comma when arguments are spread
            // across multiple lines.
            w.write(",");
            w.newline();
        }
        w.indent -= 1;
        w.start_line();
        let _ = n;
    } else {
        for (i, arg) in f.inputs.iter().enumerate() {
            write_inter_stage_io_attrs(w, &arg.inter_stage_io, &arg.ty);
            w.write(&arg.name);
            w.write(": ");
            write_type(w, &arg.ty);
            if i + 1 < n {
                w.write(", ");
            }
        }
    }
    w.write(")");
    match &f.return_type {
        ReturnType::Default => {}
        ReturnType::Type { annotation, ty } => {
            w.write(" -> ");
            write_return_annotation(w, annotation);
            // Integer-typed `@location` returns (vertex outputs) must be
            // declared `@interpolate(flat)`.
            if matches!(
                annotation,
                ReturnTypeAnnotation::Location(_) | ReturnTypeAnnotation::DefaultLocation
            ) && is_integer_io_type(ty)
            {
                w.write("@interpolate(flat) ");
            }
            write_type(w, ty);
        }
    }
    w.space();
    write_block(w, &f.block);
    w.newline();
}

fn write_return_annotation(w: &mut Writer, ann: &ReturnTypeAnnotation) {
    match ann {
        ReturnTypeAnnotation::None => {}
        ReturnTypeAnnotation::BuiltIn(b) => {
            w.write("@builtin(");
            w.write(builtin_name(*b));
            w.write(") ");
        }
        ReturnTypeAnnotation::Location(n) => {
            w.write(&format!("@location({n}) "));
        }
        ReturnTypeAnnotation::DefaultBuiltInPosition => {
            w.write("@builtin(position) ");
        }
        ReturnTypeAnnotation::DefaultLocation => {
            w.write("@location(0) ");
        }
    }
}

/// Returns true if `ty` is an integer scalar or vector. WGSL §13.3.1.4
/// requires user-defined vertex outputs and fragment inputs of integer
/// type to always be declared `@interpolate(flat)`. Since wgpu 30 /
/// naga 30 no longer imply flat for integer IO, the renderer emits the
/// attribute explicitly wherever the source does not provide one.
fn is_integer_io_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Scalar(ScalarType::I32 | ScalarType::U32)
            | Type::Vector {
                scalar_ty: Some(ScalarType::I32 | ScalarType::U32),
                ..
            }
    )
}

/// Writes a declaration's inter-stage IO attributes, each followed by a
/// space, appending an explicit `@interpolate(flat)` when an
/// integer-typed `@location` declaration carries no explicit
/// interpolation.
fn write_inter_stage_io_attrs(w: &mut Writer, io: &[InterStageIo], ty: &Type) {
    for attr in io {
        write_inter_stage_io(w, attr);
        w.space();
    }
    let has_location = io
        .iter()
        .any(|attr| matches!(attr, InterStageIo::Location(_)));
    let has_interpolation = io
        .iter()
        .any(|attr| matches!(attr, InterStageIo::Interpolate(_)));
    if has_location && !has_interpolation && is_integer_io_type(ty) {
        w.write("@interpolate(flat)");
        w.space();
    }
}

fn write_inter_stage_io(w: &mut Writer, io: &InterStageIo) {
    match io {
        InterStageIo::BuiltIn(b) => {
            w.write("@builtin(");
            w.write(builtin_name(*b));
            w.write(")");
        }
        InterStageIo::Location(n) => {
            w.write(&format!("@location({n})"));
        }
        InterStageIo::BlendSrc(n) => {
            w.write(&format!("@blend_src({n})"));
        }
        InterStageIo::Interpolate(i) => {
            w.write("@interpolate(");
            w.write(interp_type_name(i.ty));
            if let Some(s) = i.sampling {
                w.write(", ");
                w.write(interp_sampling_name(s));
            }
            w.write(")");
        }
        InterStageIo::Invariant => {
            w.write("@invariant");
        }
    }
}

fn builtin_name(b: BuiltIn) -> &'static str {
    match b {
        BuiltIn::VertexIndex => "vertex_index",
        BuiltIn::InstanceIndex => "instance_index",
        BuiltIn::Position => "position",
        BuiltIn::FrontFacing => "front_facing",
        BuiltIn::FragDepth => "frag_depth",
        BuiltIn::SampleIndex => "sample_index",
        BuiltIn::SampleMask => "sample_mask",
        BuiltIn::LocalInvocationId => "local_invocation_id",
        BuiltIn::LocalInvocationIndex => "local_invocation_index",
        BuiltIn::GlobalInvocationId => "global_invocation_id",
        BuiltIn::WorkgroupId => "workgroup_id",
        BuiltIn::NumWorkgroups => "num_workgroups",
        BuiltIn::SubgroupInvocationId => "subgroup_invocation_id",
        BuiltIn::SubgroupSize => "subgroup_size",
        BuiltIn::PrimitiveIndex => "primitive_index",
        BuiltIn::SubgroupId => "subgroup_id",
        BuiltIn::NumSubgroups => "num_subgroups",
    }
}

fn interp_type_name(t: InterpolationType) -> &'static str {
    match t {
        InterpolationType::Perspective => "perspective",
        InterpolationType::Linear => "linear",
        InterpolationType::Flat => "flat",
    }
}

fn interp_sampling_name(s: InterpolationSampling) -> &'static str {
    match s {
        InterpolationSampling::Center => "center",
        InterpolationSampling::Centroid => "centroid",
        InterpolationSampling::Sample => "sample",
        InterpolationSampling::First => "first",
        InterpolationSampling::Either => "either",
    }
}

fn write_type_or_const_param_placeholder(w: &mut Writer, name: &str) {
    w.write(&format!("__TP{name}__"));
}

// ===== Generics =====

fn write_const_generic_arg(w: &mut Writer, cg: &ConstArg) {
    match cg {
        // Byte-mirrors the macro-side instance-name composition: a
        // concrete const spells its identifier form (negative ints get
        // the `n` prefix), so an un-rewritten concrete call composes the
        // exact name a macro-time instance carries.
        ConstArg::Value(value) => w.write(&const_value_to_ident(value)),
        ConstArg::Param(p) => write_type_or_const_param_placeholder(w, p),
    }
}

fn write_generic_arg(w: &mut Writer, arg: &GenericArg) {
    match arg {
        GenericArg::Type(ta) => write_type(w, ta),
        GenericArg::Const(ca) => write_const_generic_arg(w, ca),
    }
}

// ===== Types =====

fn write_type(w: &mut Writer, ty: &Type) {
    match ty {
        Type::Scalar(s) => w.write(scalar_name(*s)),
        Type::Vector {
            elements,
            scalar_ty,
        } => {
            // WGSL accepts both `vec4<f32>` and the shorthand `vec4f`.
            // We emit the shorthand when the scalar is known — except
            // for bool: the spec predeclares no `vecNb` alias, so bool
            // vectors must use the generic `vecN<bool>` form
            // (wgsl-rs#169). Without a scalar the abstract `vec4` form
            // is used (only valid in const contexts).
            w.write(&format!("vec{elements}"));
            match scalar_ty {
                Some(ScalarType::Bool) => w.write("<bool>"),
                Some(st) => w.write(scalar_short(*st)),
                None => {}
            }
        }
        Type::Matrix {
            columns,
            rows,
            scalar_ty,
        } => {
            w.write(&format!("mat{columns}x{rows}"));
            if let Some(st) = scalar_ty {
                w.write("<");
                w.write(scalar_name(*st));
                w.write(">");
            } else {
                w.write("f");
            }
        }
        Type::Array { elem, len } => {
            w.write("array<");
            write_type(w, elem);
            w.write(", ");
            write_expr(w, len);
            w.write(">");
        }
        Type::RuntimeArray { elem } => {
            w.write("array<");
            write_type(w, elem);
            w.write(">");
        }
        Type::Atomic { elem } => {
            w.write("atomic<");
            write_type(w, elem);
            w.write(">");
        }
        Type::Struct { name, .. } => {
            // The IR may carry generic args on Struct types when
            // describing a generic instantiation pre-substitution (e.g.
            // `Pair<T>`, `Grid::<D>`), but at render time we expect the
            // name to already be monomorphized. Any leftover arguments
            // are ignored.
            w.write(name);
        }
        Type::Ptr {
            address_space,
            elem,
        } => {
            w.write("ptr<");
            w.write(address_space_name(*address_space));
            w.write(", ");
            write_type(w, elem);
            w.write(">");
        }
        Type::Sampler => w.write("sampler"),
        Type::SamplerComparison => w.write("sampler_comparison"),
        Type::Texture { kind, sampled_type } => {
            w.write(texture_kind_name(*kind));
            w.write("<");
            w.write(scalar_name(*sampled_type));
            w.write(">");
        }
        Type::TextureDepth { kind } => {
            w.write(texture_depth_kind_name(*kind));
        }
        Type::TextureStorage {
            kind,
            format,
            access,
        } => {
            w.write(kind.wgsl_name());
            w.write("<");
            w.write(format.wgsl_name());
            w.write(", ");
            w.write(access.wgsl_name());
            w.write(">");
        }
        Type::TypeParam { name } => {
            // Templates leave TypeParam unresolved; we render a unique
            // placeholder. This should not normally be reached when
            // rendering instantiated modules.
            write_type_or_const_param_placeholder(w, name);
        }
        Type::Phantom { .. } => {
            unreachable!(
                "phantom types are filtered out of struct fields by `write_struct` and have no \
                 WGSL representation"
            )
        }
        Type::AssocType { ty, member } => {
            // Render as `Type_member` (mangled). If an `alias` was emitted
            // from a matching `ImplItem::Type`, this name resolves at the
            // WGSL level.
            let ty_name = type_base_name(ty);
            w.write(&crate::mangle::mangle(&[&ty_name, member]));
        }
    }
}

/// Extract the base name string from a type for use in mangling.
fn type_base_name(ty: &Type) -> String {
    match ty {
        Type::Scalar(s) => scalar_name(*s).to_string(),
        Type::Vector {
            elements,
            scalar_ty,
            ..
        } => {
            let suffix = match scalar_ty {
                Some(st) => scalar_short(*st).to_string(),
                None => String::new(),
            };
            format!("vec{elements}{suffix}")
        }
        Type::Matrix { columns, rows, .. } => format!("mat{columns}x{rows}f"),
        Type::Struct {
            name, generic_args, ..
        } => {
            if generic_args.is_empty() {
                name.clone()
            } else {
                // Mangled generic struct name (e.g. Something_f32). Type
                // elements first, then const slots — the bucket order the
                // macro-side manglers compose with, so this name and a
                // macro-stamped instance stay byte-identical. A const
                // slot spells its identifier form (value mangling, raw
                // encoded name for params), like `generic_arg_to_ident`.
                let mut components: Vec<String> = vec![name.clone()];
                for arg in generic_args {
                    if let GenericArg::Type(ta) = arg {
                        components.push(type_base_name(ta));
                    }
                }
                for arg in generic_args {
                    if let GenericArg::Const(cg) = arg {
                        components.push(match cg {
                            ConstArg::Value(value) => const_value_to_ident(value),
                            ConstArg::Param(p) => p.clone(),
                        });
                    }
                }
                let str_components: Vec<&str> = components.iter().map(|s| s.as_str()).collect();
                crate::mangle::mangle(&str_components)
            }
        }
        Type::Array { elem, len, .. } => {
            let elem_name = type_base_name(elem);
            let len_str = match len {
                Expr::Lit(Lit::Int { digits, .. }) => digits.clone(),
                _ => "N".to_string(),
            };
            crate::mangle::mangle(&["array", &elem_name, &len_str])
        }
        Type::AssocType { ty, member } => {
            let inner = type_base_name(ty);
            crate::mangle::mangle(&[&inner, member])
        }
        Type::TypeParam { name } => name.clone(),
        _ => "unknown".to_string(),
    }
}

fn scalar_name(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I32 => "i32",
        ScalarType::U32 => "u32",
        ScalarType::F32 => "f32",
        ScalarType::Bool => "bool",
    }
}

/// Single-letter scalar suffix used in vec/mat shorthand types.
fn scalar_short(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I32 => "i",
        ScalarType::U32 => "u",
        ScalarType::F32 => "f",
        ScalarType::Bool => "b",
    }
}

/// The WGSL address-space keyword for a pointer type's address space.
pub(crate) fn address_space_name(a: AddressSpace) -> &'static str {
    match a {
        AddressSpace::Function => "function",
        AddressSpace::Private => "private",
        AddressSpace::Workgroup => "workgroup",
    }
}

/// The WGSL name of a sampled texture kind (`texture_2d`, ...).
pub(crate) fn texture_kind_name(k: TextureKind) -> &'static str {
    match k {
        TextureKind::Texture1D => "texture_1d",
        TextureKind::Texture2D => "texture_2d",
        TextureKind::Texture2DArray => "texture_2d_array",
        TextureKind::Texture3D => "texture_3d",
        TextureKind::TextureCube => "texture_cube",
        TextureKind::TextureCubeArray => "texture_cube_array",
        TextureKind::TextureMultisampled2D => "texture_multisampled_2d",
    }
}

/// The WGSL name of a depth texture kind (`texture_depth_2d`, ...).
pub(crate) fn texture_depth_kind_name(k: TextureDepthKind) -> &'static str {
    match k {
        TextureDepthKind::Depth2D => "texture_depth_2d",
        TextureDepthKind::Depth2DArray => "texture_depth_2d_array",
        TextureDepthKind::DepthCube => "texture_depth_cube",
        TextureDepthKind::DepthCubeArray => "texture_depth_cube_array",
        TextureDepthKind::DepthMultisampled2D => "texture_depth_multisampled_2d",
    }
}

// ===== Expressions =====

fn write_expr(w: &mut Writer, e: &Expr) {
    match e {
        Expr::Lit(l) => write_lit(w, l),
        Expr::Ident(name) => w.write(name),
        Expr::Array { elems } => {
            w.write("array(");
            for (i, x) in elems.iter().enumerate() {
                if i > 0 {
                    w.write(", ");
                }
                write_expr(w, x);
            }
            w.write(")");
        }
        Expr::Paren(inner) => {
            // A paren directly around a binary expression is redundant now
            // that `Binary` self-parenthesizes (wgsl-rs#159): unwrap so
            // idiomatic Rust like `!(a & b)` renders `~(a & b)`, not
            // `~((a & b))`.
            if matches!(&**inner, Expr::Binary { .. }) {
                write_expr(w, inner);
            } else {
                w.write("(");
                write_expr(w, inner);
                w.write(")");
            }
        }
        // Parenthesized: Rust and WGSL disagree on the relative precedence
        // of the bitwise ops and the comparisons (Rust binds `& ^ |`
        // tighter than `== !=`; WGSL the reverse), so a flat rendering is
        // re-parsed with a different structure — `let x = 0 & 0 == 0;`
        // parsed as `(0 & 0) == 0` in Rust re-parses as `0 & (0 == 0)` in
        // WGSL and fails naga validation. Parens preserve the Rust tree
        // exactly (wgsl-rs#159).
        Expr::Binary { lhs, op, rhs } => {
            w.write("(");
            write_expr(w, lhs);
            w.space();
            w.write(binop_str(*op));
            w.space();
            write_expr(w, rhs);
            w.write(")");
        }
        Expr::Unary { op, expr } => {
            w.write(unop_str(*op));
            write_expr(w, expr);
        }
        Expr::ArrayIndexing { lhs, index } => {
            write_expr(w, lhs);
            w.write("[");
            write_expr(w, index);
            w.write("]");
        }
        Expr::Swizzle {
            lhs,
            swizzle,
            params,
        } => {
            write_expr(w, lhs);
            w.write(".");
            w.write(swizzle);
            if let Some(args) = params {
                w.write("(");
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        w.write(", ");
                    }
                    write_expr(w, a);
                }
                w.write(")");
            }
        }
        Expr::Cast { lhs, ty } => {
            write_type(w, ty);
            w.write("(");
            write_expr(w, lhs);
            w.write(")");
        }
        Expr::FnCall { path, params } => {
            // Binary-operator builtins (#164): `cmp_eq(a, b)` renders as
            // `(a == b)` instead of a function call. Requires exactly two
            // arguments and no turbofish; anything else falls through to
            // the ordinary call rendering (the macro rejects such calls at
            // parse time, so this is defense in depth).
            let lowered_as_binop = match path {
                FnPath::Ident { generic_args, .. }
                    if generic_args.is_empty() && params.len() == 2 =>
                {
                    let FnPath::Ident { name, .. } = path else {
                        unreachable!("matched Ident above")
                    };
                    builtin_lookup::lookup_binary_op(name)
                }
                _ => None,
            };
            if let Some(op) = lowered_as_binop {
                // Spaced to match the Binary arm's rendering.
                w.write("(");
                write_expr(w, &params[0]);
                w.write(" ");
                w.write(binop_str(op));
                w.write(" ");
                write_expr(w, &params[1]);
                w.write(")");
            } else {
                write_fn_path(w, path);
                w.write("(");
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        w.write(", ");
                    }
                    write_expr(w, p);
                }
                w.write(")");
            }
        }
        Expr::Struct {
            name,
            generic_args: _,
            fields,
        } => {
            // Leftover generic args (from a pre-substitution generic
            // construction expression) are ignored at render time — the
            // name is already monomorphized.
            //
            // Std type spellings resolve like TypeMethod above
            // (wgsl-rs#230): `Vec2f { x, y }` renders the WGSL
            // constructor `vec2f(..)`. Bool vectors additionally lower
            // through the function table's `vecNb` → `vecN<bool>`
            // entries — the shorthand is a valid identifier fragment but
            // not a predeclared WGSL constructor (#169). Exact-match
            // lookups leave user struct names untouched.
            let resolved = builtin_lookup::lookup_type_name(name).unwrap_or(name);
            let lowered = builtin_lookup::lookup(resolved).unwrap_or(resolved);
            w.write(lowered);
            w.write("(");
            for (i, f) in fields.iter().enumerate() {
                if i > 0 {
                    w.write(", ");
                }
                write_expr(w, &f.expr);
            }
            w.write(")");
        }
        Expr::FieldAccess { base, field } => {
            write_expr(w, base);
            w.write(".");
            w.write(field);
        }
        Expr::TypePath { ty, member } => {
            // Same written-spelling resolution as TypeMethod above:
            // ir_convert already resolves user-written paths, but
            // extension-built IR carries written spellings straight to
            // the renderer (wgsl-rs#230).
            let ty = builtin_lookup::lookup_type_name(ty).unwrap_or(ty);
            w.write(&mangle(&[ty, member]));
        }
        Expr::Reference(inner) => {
            w.write("&");
            write_expr(w, inner);
        }
        Expr::ZeroValueArray { elem_type, len } => {
            w.write("array<");
            write_type(w, elem_type);
            w.write(", ");
            write_expr(w, len);
            w.write(">()");
        }
    }
}

fn write_fn_path(w: &mut Writer, p: &FnPath) {
    match p {
        FnPath::Ident { name, generic_args } => {
            let name = builtin_lookup::lookup(name).unwrap_or(name);
            w.write(name);
            for ga in generic_args {
                w.write("_");
                write_generic_arg(w, ga);
            }
        }
        FnPath::TypeMethod {
            ty,
            method,
            struct_args,
            method_args,
        } => {
            // Resolve written Rust spellings (`Vec2f`) to the WGSL
            // predeclared name (`vec2f`) before mangling, so call sites
            // match the definition-side mangling (`mangle_type` prefixes
            // method names with the resolved spelling). Extension-lowered
            // IR names types by their written Rust spelling and never
            // passes through the macro crate, so this resolution must
            // live here (wgsl-rs#230).
            let ty = builtin_lookup::lookup_type_name(ty).unwrap_or(ty);
            // Nested composition, matching the macro-stamp shape exactly:
            // the struct segment first folds into the self-type name
            // (`mangle([ty, struct args…])`, the `mangle_name` shape), and
            // the method instantiates over that self name
            // (`mangle([mangled self, method, method args…])`, the
            // `mangle_method_name` shape). A flat single-level composition
            // (`mangle([ty, struct args…, method, …])`) would differ for
            // any call whose struct segment is non-empty — the outer
            // `mangle` re-escapes the folded self name's internal
            // underscores — and the rewritten call could not target the
            // generated method definition. With an empty struct segment
            // both shapes are identical, which is every runtime-resolved
            // and dependency-recorded call.
            let self_name = if struct_args.is_empty() {
                ty.to_string()
            } else {
                let mut comps = vec![ty.to_string()];
                comps.extend(struct_args.iter().map(generic_arg_to_ident));
                let strs: Vec<&str> = comps.iter().map(|s| s.as_str()).collect();
                mangle(&strs)
            };
            let mut comps = vec![self_name];
            comps.push(method.clone());
            comps.extend(method_args.iter().map(generic_arg_to_ident));
            let strs: Vec<&str> = comps.iter().map(|s| s.as_str()).collect();
            w.write(&mangle(&strs));
        }
    }
}

fn write_lit(w: &mut Writer, l: &Lit) {
    match l {
        Lit::Bool(b) => w.write(if *b { "true" } else { "false" }),
        Lit::Int { digits, suffix } => {
            let wgsl_suffix = match suffix.as_str() {
                "u32" | "usize" => "u",
                "i32" | "isize" => "i",
                "" => "",
                other => other,
            };
            w.write(digits);
            w.write(wgsl_suffix);
        }
        Lit::Float { text } => w.write(text),
    }
}

fn binop_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::Shl => "<<",
        BinOp::Shr => ">>",
    }
}

fn compound_str(op: CompoundOp) -> &'static str {
    match op {
        CompoundOp::AddAssign => "+=",
        CompoundOp::SubAssign => "-=",
        CompoundOp::MulAssign => "*=",
        CompoundOp::DivAssign => "/=",
        CompoundOp::RemAssign => "%=",
        CompoundOp::BitAndAssign => "&=",
        CompoundOp::BitOrAssign => "|=",
        CompoundOp::BitXorAssign => "^=",
        CompoundOp::ShlAssign => "<<=",
        CompoundOp::ShrAssign => ">>=",
    }
}

fn unop_str(op: UnOp) -> &'static str {
    match op {
        UnOp::Not => "!",
        UnOp::Complement => "~",
        UnOp::Neg => "-",
        UnOp::Deref => "*",
    }
}

// ===== Statements / blocks =====

fn write_block(w: &mut Writer, b: &Block) {
    w.write("{");
    w.newline();
    w.indent += 1;
    for stmt in &b.stmts {
        write_stmt(w, stmt);
    }
    w.indent -= 1;
    w.start_line();
    w.write("}");
}

fn write_stmt(w: &mut Writer, s: &Stmt) {
    match s {
        Stmt::Local(l) => {
            w.start_line();
            w.write(if l.mutable { "var " } else { "let " });
            w.write(&l.name);
            if let Some(t) = &l.ty {
                w.write(": ");
                write_type(w, t);
            }
            if let Some(e) = &l.init {
                w.write(" = ");
                write_expr(w, e);
            }
            w.write(";");
            w.newline();
        }
        Stmt::Const(c) => {
            w.start_line();
            write_const(w, c);
            w.newline();
        }
        Stmt::Assignment { lhs, rhs } => {
            w.start_line();
            write_expr(w, lhs);
            w.write(" = ");
            write_expr(w, rhs);
            w.write(";");
            w.newline();
        }
        Stmt::CompoundAssignment { lhs, op, rhs } => {
            w.start_line();
            write_expr(w, lhs);
            w.space();
            w.write(compound_str(*op));
            w.space();
            write_expr(w, rhs);
            w.write(";");
            w.newline();
        }
        Stmt::While { condition, body } => {
            w.start_line();
            w.write("while ");
            write_expr(w, condition);
            w.space();
            write_block(w, body);
            w.newline();
        }
        Stmt::Loop { body } => {
            w.start_line();
            w.write("loop ");
            write_block(w, body);
            w.newline();
        }
        Stmt::Expr { expr, has_semi } => {
            w.start_line();
            if !*has_semi {
                w.write("return ");
            }
            write_expr(w, expr);
            w.write(";");
            w.newline();
        }
        Stmt::If(i) => {
            w.start_line();
            write_if(w, i);
            w.newline();
        }
        Stmt::Break => {
            w.start_line();
            w.write("break;");
            w.newline();
        }
        Stmt::Continue => {
            w.start_line();
            w.write("continue;");
            w.newline();
        }
        Stmt::Return(e) => {
            w.start_line();
            w.write("return");
            if let Some(e) = e {
                w.space();
                write_expr(w, e);
            }
            w.write(";");
            w.newline();
        }
        Stmt::For(f) => {
            w.start_line();
            w.write("for (var ");
            w.write(&f.var);
            if let Some(t) = &f.var_ty {
                w.write(": ");
                write_type(w, t);
            }
            w.write(" = ");
            write_expr(w, &f.from);
            w.write("; ");
            w.write(&f.var);
            w.write(if f.inclusive { " <= " } else { " < " });
            write_expr(w, &f.to);
            w.write("; ");
            w.write(&f.var);
            w.write("++) ");
            write_block(w, &f.body);
            w.newline();
        }
        Stmt::Switch(s) => {
            w.start_line();
            write_switch(w, s);
            w.newline();
        }
        Stmt::Block(b) => {
            w.start_line();
            write_block(w, b);
            w.newline();
        }
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
        } => {
            w.start_line();
            w.write("for (var _i: u32 = 0u; _i < ");
            write_expr(w, size);
            w.write("; _i++) {");
            w.newline();
            w.indent += 1;
            w.start_line();
            write_expr(w, dest);
            w.write("[");
            write_expr(w, dest_offset);
            w.write(" + _i] = ");
            write_expr(w, src);
            w.write("[");
            write_expr(w, src_offset);
            w.write(" + _i];");
            w.newline();
            w.indent -= 1;
            w.start_line();
            w.write("}");
            w.newline();
        }
        Stmt::Discard => {
            w.start_line();
            w.write("discard;");
            w.newline();
        }
        Stmt::Macro { name, args } => {
            panic!(
                "unclaimed statement macro `{}!({})` survived to render time — no extension that \
                 claims this macro in `MACROS` lowered it in `modify_ir`. This is an \
                 extension-author bug.",
                name, args,
            );
        }
    }
}

fn write_if(w: &mut Writer, i: &StmtIf) {
    w.write("if ");
    write_expr(w, &i.condition);
    w.space();
    write_block(w, &i.then_block);
    if let Some(eb) = &i.else_branch {
        w.write(" else ");
        match eb {
            ElseBranch::Block(b) => write_block(w, b),
            ElseBranch::If(inner) => write_if(w, inner),
        }
    }
}

fn write_switch(w: &mut Writer, s: &StmtSwitch) {
    w.write("switch ");
    write_expr(w, &s.selector);
    w.write(" {");
    w.newline();
    w.indent += 1;
    for arm in &s.arms {
        w.start_line();
        let mut has_default = false;
        let mut case_selectors: Vec<&CaseSelector> = Vec::new();
        for sel in &arm.selectors {
            match sel {
                CaseSelector::Default => {
                    has_default = true;
                }
                _ => case_selectors.push(sel),
            }
        }
        if !case_selectors.is_empty() {
            w.write("case ");
            for (i, sel) in case_selectors.iter().enumerate() {
                if i > 0 {
                    w.write(", ");
                }
                match sel {
                    CaseSelector::Literal(l) => write_lit(w, l),
                    CaseSelector::Expr(e) => write_expr(w, e),
                    CaseSelector::Default => unreachable!(),
                }
            }
            if has_default {
                w.write(", default");
            }
            w.write(": ");
        } else if has_default {
            w.write("default: ");
        }
        write_block(w, &arm.body);
        w.newline();
    }
    if !s.has_explicit_default {
        w.start_line();
        w.write("default: { }");
        w.newline();
    }
    w.indent -= 1;
    w.start_line();
    w.write("}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ScalarType, Type};

    /// Binary expressions render fully parenthesized so the Rust parse
    /// tree survives WGSL's different precedence table (wgsl-rs#159):
    /// `(0 & 0) == 0` must not flatten to `0 & 0 == 0`, which WGSL
    /// re-parses as `0 & (0 == 0)` — a type error under naga.
    #[test]
    fn renders_binary_parenthesized() {
        let zero = || {
            Expr::Lit(Lit::Int {
                digits: "0".into(),
                suffix: "u32".into(),
            })
        };
        let expr = Expr::Binary {
            lhs: Box::new(Expr::Binary {
                lhs: Box::new(zero()),
                op: BinOp::BitAnd,
                rhs: Box::new(zero()),
            }),
            op: BinOp::Eq,
            rhs: Box::new(zero()),
        };
        assert_eq!(render_expr(&expr), "((0u & 0u) == 0u)");
    }

    /// A binary child of a unary inherits the child's parens: `-(1 + 2)`
    /// must not flatten to `-1 + 2`, which both worlds re-parse as
    /// `(-1) + 2`.
    #[test]
    fn renders_unary_of_binary() {
        let int = |digits: &str| {
            Expr::Lit(Lit::Int {
                digits: digits.into(),
                suffix: String::new(),
            })
        };
        let expr = Expr::Unary {
            op: UnOp::Neg,
            expr: Box::new(Expr::Binary {
                lhs: Box::new(int("1")),
                op: BinOp::Add,
                rhs: Box::new(int("2")),
            }),
        };
        assert_eq!(render_expr(&expr), "-(1 + 2)");
    }

    /// Bool vectors render as the generic `vecN<bool>` form: the WGSL
    /// spec predeclares f/i/u shorthand aliases only, so `vecNb` is an
    /// unknown identifier to naga (wgsl-rs#169).
    #[test]
    fn renders_bool_vector_as_generic_form() {
        for (elements, wgsl) in [(2, "vec2<bool>"), (3, "vec3<bool>"), (4, "vec4<bool>")] {
            let ty = Type::Vector {
                elements,
                scalar_ty: Some(ScalarType::Bool),
            };
            assert_eq!(render_type(&ty), wgsl);
        }
    }

    /// Numeric vectors keep the spec's predeclared shorthand aliases, and
    /// an unknown scalar keeps the abstract form.
    #[test]
    fn renders_numeric_vector_shorthands() {
        for (elements, st, wgsl) in [
            (2, ScalarType::F32, "vec2f"),
            (3, ScalarType::I32, "vec3i"),
            (4, ScalarType::U32, "vec4u"),
        ] {
            let ty = Type::Vector {
                elements,
                scalar_ty: Some(st),
            };
            assert_eq!(render_type(&ty), wgsl);
        }

        let abstract_ty = Type::Vector {
            elements: 2,
            scalar_ty: None,
        };
        assert_eq!(render_type(&abstract_ty), "vec2");
    }

    /// Square matrices render as `matCxC<T>` or the shorthand `matCxCf` when
    /// `scalar_ty` is `None`.
    #[test]
    fn renders_square_matrix() {
        let m = Type::Matrix {
            columns: 4,
            rows: 4,
            scalar_ty: Some(ScalarType::F32),
        };
        assert_eq!(render_type(&m), "mat4x4<f32>");

        let m_short = Type::Matrix {
            columns: 3,
            rows: 3,
            scalar_ty: None,
        };
        assert_eq!(render_type(&m_short), "mat3x3f");
    }

    /// Non-square matrices render with distinct columns/rows.
    #[test]
    fn renders_nonsquare_matrix() {
        let m = Type::Matrix {
            columns: 2,
            rows: 3,
            scalar_ty: Some(ScalarType::F32),
        };
        assert_eq!(render_type(&m), "mat2x3<f32>");

        let m_short = Type::Matrix {
            columns: 4,
            rows: 2,
            scalar_ty: None,
        };
        assert_eq!(render_type(&m_short), "mat4x2f");
    }

    /// A `TypeMethod` call naming a std type by its written Rust spelling
    /// resolves to the WGSL predeclared spelling before mangling, so the
    /// call matches the definition (`vec2f__1from_array`); the written
    /// spelling (`Vec2f__1from_array`) dangles (wgsl-rs#230).
    #[test]
    fn type_method_call_resolves_builtin_type_spelling() {
        let e = Expr::FnCall {
            path: FnPath::TypeMethod {
                ty: "Vec2f".to_string(),
                method: "from_array".to_string(),
                struct_args: Vec::new(),
                method_args: Vec::new(),
            },
            params: vec![],
        };
        assert_eq!(render_expr(&e), "vec2f__1from_array()");

        let e = Expr::FnCall {
            path: FnPath::TypeMethod {
                ty: "Mat2x3f".to_string(),
                method: "zero".to_string(),
                struct_args: Vec::new(),
                method_args: Vec::new(),
            },
            params: vec![],
        };
        assert_eq!(render_expr(&e), "mat2x3f_zero()");
    }

    /// User type names pass through untouched — only exact builtin
    /// spellings resolve.
    #[test]
    fn type_method_call_keeps_user_type_spelling() {
        let e = Expr::FnCall {
            path: FnPath::TypeMethod {
                ty: "MyStruct".to_string(),
                method: "get".to_string(),
                struct_args: Vec::new(),
                method_args: Vec::new(),
            },
            params: vec![],
        };
        assert_eq!(render_expr(&e), "MyStruct_get()");

        // Lookalikes must not resolve (anchored full-identifier match).
        let e = Expr::FnCall {
            path: FnPath::TypeMethod {
                ty: "MyVec3f".to_string(),
                method: "get".to_string(),
                struct_args: Vec::new(),
                method_args: Vec::new(),
            },
            params: vec![],
        };
        assert_eq!(render_expr(&e), "MyVec3f_get()");
    }

    /// `TypePath` const access resolves the same written spellings —
    /// extension-lowered IR carries them straight to the renderer.
    #[test]
    fn type_path_resolves_builtin_type_spelling() {
        let e = Expr::TypePath {
            ty: "Vec2f".to_string(),
            member: "ZERO".to_string(),
        };
        assert_eq!(render_expr(&e), "vec2f_ZERO");

        let e = Expr::TypePath {
            ty: "Light".to_string(),
            member: "INTENSITY".to_string(),
        };
        assert_eq!(render_expr(&e), "Light_INTENSITY");
    }

    /// Struct-literal constructors naming a std type by its written Rust
    /// spelling render the WGSL constructor (`Vec2f { x, y }` →
    /// `vec2f(..)`); bool vectors lower to the generic form, whose
    /// shorthand is not a predeclared WGSL constructor (#169). User
    /// struct names pass through untouched.
    #[test]
    fn expr_struct_resolves_builtin_type_spelling() {
        let e = Expr::Struct {
            name: "Vec2f".to_string(),
            generic_args: vec![],
            fields: vec![
                FieldValue {
                    member: "x".to_string(),
                    expr: Expr::Lit(Lit::Float {
                        text: "1.0".to_string(),
                    }),
                },
                FieldValue {
                    member: "y".to_string(),
                    expr: Expr::Lit(Lit::Float {
                        text: "2.0".to_string(),
                    }),
                },
            ],
        };
        assert_eq!(render_expr(&e), "vec2f(1.0, 2.0)");

        let e = Expr::Struct {
            name: "Vec2b".to_string(),
            generic_args: vec![],
            fields: vec![FieldValue {
                member: "x".to_string(),
                expr: Expr::Lit(Lit::Bool(true)),
            }],
        };
        assert_eq!(render_expr(&e), "vec2<bool>(true)");

        let e = Expr::Struct {
            name: "Light".to_string(),
            generic_args: vec![],
            fields: vec![],
        };
        assert_eq!(render_expr(&e), "Light()");
    }

    /// Storage texture types render as `texture_storage_Nd<format, access>`.
    #[test]
    fn renders_storage_texture_2d_write() {
        let ty = Type::TextureStorage {
            kind: crate::types::TextureStorageKind::Storage2D,
            format: crate::types::TexelFormat::Rgba8unorm,
            access: crate::types::StorageTextureAccess::Write,
        };
        assert_eq!(render_type(&ty), "texture_storage_2d<rgba8unorm, write>");
    }

    #[test]
    fn renders_storage_texture_1d_read() {
        let ty = Type::TextureStorage {
            kind: crate::types::TextureStorageKind::Storage1D,
            format: crate::types::TexelFormat::Rgba8uint,
            access: crate::types::StorageTextureAccess::Read,
        };
        assert_eq!(render_type(&ty), "texture_storage_1d<rgba8uint, read>");
    }

    #[test]
    fn renders_storage_texture_3d_read_write() {
        let ty = Type::TextureStorage {
            kind: crate::types::TextureStorageKind::Storage3D,
            format: crate::types::TexelFormat::R32float,
            access: crate::types::StorageTextureAccess::ReadWrite,
        };
        assert_eq!(render_type(&ty), "texture_storage_3d<r32float, read_write>");
    }

    /// A module with a tier-1 storage texture format is detected by
    /// `items_need_tier1_extension`.
    #[test]
    fn module_emits_tier1_directive() {
        use crate::types::{ItemTexture, TextureStorageKind};

        let module = Module {
            name: "test",
            items: vec![Item::Texture(ItemTexture {
                group: 0.into(),
                binding: 0.into(),
                name: "TEX".to_string(),
                ty: Type::TextureStorage {
                    kind: TextureStorageKind::Storage2D,
                    format: crate::types::TexelFormat::R16float,
                    access: crate::types::StorageTextureAccess::Write,
                },
                filterable: true.into(),
                attrs: vec![],
            })],
            attrs: vec![],
        };
        assert!(
            items_need_tier1_extension(&module.items),
            "Expected tier-1 detection for R16float format"
        );
    }

    /// A module with only core (non-tier-1) storage textures is NOT
    /// flagged by `items_need_tier1_extension`.
    #[test]
    fn module_no_tier1_directive_for_core_format() {
        use crate::types::{ItemTexture, TextureStorageKind};

        let module = Module {
            name: "test",
            items: vec![Item::Texture(ItemTexture {
                group: 0.into(),
                binding: 0.into(),
                name: "TEX".to_string(),
                ty: Type::TextureStorage {
                    kind: TextureStorageKind::Storage2D,
                    format: crate::types::TexelFormat::Rgba8unorm,
                    access: crate::types::StorageTextureAccess::Write,
                },
                filterable: true.into(),
                attrs: vec![],
            })],
            attrs: vec![],
        };
        assert!(
            !items_need_tier1_extension(&module.items),
            "Did not expect tier-1 detection for Rgba8unorm (core format)"
        );
    }

    /// A tier-1 storage texture format used only inside an impl method
    /// signature is detected by `items_need_tier1_extension`.
    #[test]
    fn tier1_detected_in_impl_method() {
        use crate::types::{ImplItem, ItemFn, ItemImpl, TextureStorageKind};

        let module = Module {
            name: "test",
            items: vec![Item::Impl(ItemImpl {
                type_params: vec![],
                const_params: vec![],
                self_ty: "MyStruct".to_string(),
                items: vec![ImplItem::Fn(ItemFn {
                    type_params: vec![],
                    const_params: vec![],
                    fn_attrs: crate::types::FnAttrs::None,
                    name: "method".into(),
                    inputs: vec![crate::types::FnArg {
                        inter_stage_io: vec![],
                        name: "tex".to_string(),
                        ty: Type::TextureStorage {
                            kind: TextureStorageKind::Storage2D,
                            format: crate::types::TexelFormat::R16float,
                            access: crate::types::StorageTextureAccess::Write,
                        },
                        attrs: vec![],
                    }],
                    return_type: crate::types::ReturnType::Default,
                    block: crate::types::Block { stmts: vec![] },
                    attrs: vec![],
                })],
                attrs: vec![],
            })],
            attrs: vec![],
        };
        assert!(
            items_need_tier1_extension(&module.items),
            "Expected tier-1 detection for R16float format in impl method param"
        );
    }

    /// Renders a declaration's inter-stage IO attributes for assertion.
    /// Attribute emission never spans lines, so the current line holds
    /// the full output.
    fn render_io_attrs(io: &[InterStageIo], ty: &Type) -> String {
        let mut w = Writer::new();
        write_inter_stage_io_attrs(&mut w, io, ty);
        std::mem::take(&mut w.cur)
    }

    /// Integer-typed `@location` declarations gain an explicit
    /// `@interpolate(flat)` when the user specified none: WGSL §13.3.1.4
    /// requires it, and naga 30 / wgpu 30 no longer imply it.
    #[test]
    fn renders_flat_for_integer_location() {
        let io = &[InterStageIo::Location(1)];
        for ty in [
            Type::Scalar(ScalarType::I32),
            Type::Scalar(ScalarType::U32),
            Type::Vector {
                elements: 2,
                scalar_ty: Some(ScalarType::I32),
            },
            Type::Vector {
                elements: 4,
                scalar_ty: Some(ScalarType::U32),
            },
        ] {
            let out = render_io_attrs(io, &ty);
            assert!(
                out.contains("@interpolate(flat)"),
                "integer location should carry explicit flat, got: {out}"
            );
        }
    }

    /// Float-typed locations keep the default interpolation.
    #[test]
    fn renders_no_flat_for_float_location() {
        let io = &[InterStageIo::Location(0)];
        for ty in [
            Type::Scalar(ScalarType::F32),
            Type::Vector {
                elements: 3,
                scalar_ty: Some(ScalarType::F32),
            },
        ] {
            let out = render_io_attrs(io, &ty);
            assert!(
                !out.contains("@interpolate"),
                "float location should keep default interpolation, got: {out}"
            );
        }
    }

    /// An explicit `#[interpolate]` is respected, never duplicated or
    /// overridden.
    #[test]
    fn renders_no_duplicate_flat_when_explicit() {
        let io = &[
            InterStageIo::Location(0),
            InterStageIo::Interpolate(crate::types::Interpolate {
                ty: crate::types::InterpolationType::Flat,
                sampling: None,
            }),
        ];
        let ty = Type::Scalar(ScalarType::U32);
        let out = render_io_attrs(io, &ty);
        assert_eq!(
            out.matches("@interpolate").count(),
            1,
            "explicit interpolation must not be duplicated, got: {out}"
        );
    }

    /// Integer builtins carry no interpolation: `@interpolate` may only
    /// be applied to declarations that have a `@location` attribute.
    #[test]
    fn renders_no_flat_for_builtin() {
        let io = &[InterStageIo::BuiltIn(crate::types::BuiltIn::InstanceIndex)];
        let ty = Type::Scalar(ScalarType::U32);
        assert!(!render_io_attrs(io, &ty).contains("@interpolate"));
    }

    /// Integer-typed `@location` *return* annotations (vertex outputs)
    /// also gain explicit flat. This exercises the return-type branch in
    /// `write_fn`, which is separate code from
    /// [`write_inter_stage_io_attrs`].
    #[test]
    fn renders_flat_for_integer_location_return() {
        let fn_with = |annotation, ty| {
            Item::Fn(crate::types::ItemFn {
                type_params: vec![],
                const_params: vec![],
                fn_attrs: crate::types::FnAttrs::Vertex,
                name: "vtx_main".into(),
                inputs: vec![],
                return_type: ReturnType::Type { annotation, ty },
                block: crate::types::Block { stmts: vec![] },
                attrs: vec![],
            })
        };
        let module = |annotation, ty| Module {
            name: "test",
            items: vec![fn_with(annotation, ty)],
            attrs: vec![],
        };

        for annotation in [
            ReturnTypeAnnotation::Location(1),
            ReturnTypeAnnotation::DefaultLocation,
        ] {
            let src = render_module(&module(annotation, Type::Scalar(ScalarType::U32)));
            assert!(
                src.contains("@location(") && src.contains("@interpolate(flat) u32"),
                "integer location return must carry explicit flat, got:\n{src}"
            );
        }

        let src = render_module(&module(
            ReturnTypeAnnotation::Location(0),
            Type::Scalar(ScalarType::F32),
        ));
        assert!(
            !src.contains("@interpolate"),
            "float location return keeps default interpolation, got:\n{src}"
        );
    }
}

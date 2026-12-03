//! Generic type-parameter substitution over the IR.
//!
//! [`substitute_types`] walks an IR module (or any sub-tree) and replaces
//! every [`Type::TypeParam`] with the corresponding concrete type from a
//! caller-supplied map. The replacement is applied recursively into all
//! nested types, expressions, and statements.
//!
//! [`substitute_consts`] is the parallel pass for `const` generic
//! parameters: it replaces every `Expr::Ident(name)` referencing a const
//! param with a concrete literal. [`ConstValue::Int`] values substitute
//! as integer literals, [`ConstValue::Bool`] values as `true` / `false`.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use crate::*;

/// Substitute every [`Type::TypeParam`] in `module` whose name appears in
/// `subst` with the corresponding concrete type. Mutates in place.
pub fn substitute_types(module: &mut Module, subst: &HashMap<String, Type>) {
    for item in &mut module.items {
        sub_item(item, subst);
    }
}

/// Substitute every [`Type::TypeParam`] in a slice of items (e.g. a
/// generic template's body).
pub fn substitute_items(items: &mut [Item], subst: &HashMap<String, Type>) {
    for item in items {
        sub_item(item, subst);
    }
}

/// Substitute every const-param reference (`Expr::Ident(name)`) in
/// `module` whose name appears in `consts` with a concrete literal.
/// Mutates in place.
///
/// This is the const-generic parallel of [`substitute_types`]. It walks
/// the same IR tree but rewrites array length expressions (and any other
/// `Expr::Ident` naming a const param) to the concrete literal:
/// [`ConstValue::Int`] substitutes as an integer literal, and
/// [`ConstValue::Bool`] as `Expr::Lit(Lit::Bool(..))`. The two passes
/// are independent and can be run in either order.
pub fn substitute_consts(module: &mut Module, consts: &HashMap<String, ConstValue>) {
    for item in &mut module.items {
        sub_item_const(item, consts);
    }
}

/// Like [`substitute_consts`] but over a slice of items (e.g. a generic
/// template's body, as used by the cross-module template machinery).
pub fn substitute_consts_in_items(items: &mut [Item], consts: &HashMap<String, ConstValue>) {
    for item in items {
        sub_item_const(item, consts);
    }
}

/// Deeply substitute a single type argument in place: [`Type::TypeParam`]
/// slots from `subst` over the whole tree, and const-param references —
/// `Expr::Ident` in array lengths and `ConstArg::Param` slots — from
/// `consts`. This is the runtime resolver's per-argument binding for
/// compound type arguments like `[T; D]`, whose slots are nested rather
/// than top-level.
///
/// Unmatched idents (e.g. a WGSL-visible module constant spelled in an
/// array length) remain; callers that must not leak symbolic material
/// into instance names run their own loud checks after binding.
pub fn substitute_type_deep(
    ty: &mut Type,
    subst: &HashMap<String, Type>,
    consts: &HashMap<String, ConstValue>,
) {
    sub_type(ty, subst);
    sub_type_const(ty, consts);
}

/// Rename every reference to `from` (as a struct / function name) to
/// `to` across the supplied IR items. Used at template instantiation
/// time to mangle generic names like `Pair` → `Pair_f32` and `id` →
/// `id_f32` after type substitution.
///
/// The rename touches:
/// * `Item::Struct.name` and `Item::Impl.self_ty`
/// * Top-level `Item::Fn.name` (and impl-method names through
///   `Item::Impl.self_ty`)
/// * `Type::Struct.name` references
/// * `FnPath::Ident` and `FnPath::TypeMethod.ty` references in expressions
/// * `Expr::Struct.name` references
pub fn rename_items(items: &mut [Item], from: &str, to: &str) {
    for item in items {
        rename_item(item, from, to);
    }
}

fn rename_item(item: &mut Item, from: &str, to: &str) {
    match item {
        Item::Const(c) => rename_const(c, from, to),
        Item::Uniform(u) => rename_type(&mut u.ty, from, to),
        Item::Storage(s) => rename_type(&mut s.ty, from, to),
        Item::Workgroup(w) => rename_type(&mut w.ty, from, to),
        Item::Sampler(sa) => rename_type(&mut sa.ty, from, to),
        Item::Texture(t) => rename_type(&mut t.ty, from, to),
        Item::Fn(f) => {
            if f.name == from {
                f.name = Cow::Owned(to.to_string());
            }
            rename_fn(f, from, to);
        }
        Item::Struct(s) => {
            if s.name == from {
                s.name = to.to_string();
            }
            for f in &mut s.fields {
                rename_type(&mut f.ty, from, to);
            }
        }
        Item::Impl(i) => {
            if i.self_ty == from {
                i.self_ty = to.to_string();
            }
            for ii in &mut i.items {
                match ii {
                    ImplItem::Fn(f) => rename_fn(f, from, to),
                    ImplItem::Const(c) => rename_const(c, from, to),
                    ImplItem::Type(t) => rename_type(&mut t.ty, from, to),
                }
            }
        }
        Item::Enum(_) => {}
    }
}

fn rename_const(c: &mut ItemConst, from: &str, to: &str) {
    rename_type(&mut c.ty, from, to);
    rename_expr(&mut c.expr, from, to);
}

fn rename_fn(f: &mut ItemFn, from: &str, to: &str) {
    for arg in &mut f.inputs {
        rename_type(&mut arg.ty, from, to);
    }
    if let ReturnType::Type { ty, .. } = &mut f.return_type {
        rename_type(ty, from, to);
    }
    rename_block(&mut f.block, from, to);
}

fn rename_generic_arg(arg: &mut GenericArg, from: &str, to: &str) {
    if let GenericArg::Type(ty) = arg {
        rename_type(ty, from, to);
    }
}

fn rename_type(ty: &mut Type, from: &str, to: &str) {
    match ty {
        Type::Struct { name, generic_args } => {
            if name == from {
                *name = to.to_string();
            }
            for arg in generic_args {
                rename_generic_arg(arg, from, to);
            }
        }
        Type::Array { elem, len } => {
            rename_type(elem, from, to);
            rename_expr(len, from, to);
        }
        Type::RuntimeArray { elem } | Type::Atomic { elem } | Type::Ptr { elem, .. } => {
            rename_type(elem, from, to)
        }
        Type::Phantom { elem } => rename_type(elem, from, to),
        Type::AssocType { ty, .. } => rename_type(ty, from, to),
        _ => {}
    }
}

fn rename_expr(e: &mut Expr, from: &str, to: &str) {
    match e {
        Expr::Lit(_) => {}
        Expr::Ident(name) => {
            if name == from {
                *name = to.to_string();
            }
        }
        Expr::TypePath { ty, .. } => {
            if ty == from {
                *ty = to.to_string();
            }
        }
        Expr::Array { elems } => {
            for x in elems {
                rename_expr(x, from, to);
            }
        }
        Expr::Paren(inner) | Expr::Reference(inner) => rename_expr(inner, from, to),
        Expr::Binary { lhs, rhs, .. } => {
            rename_expr(lhs, from, to);
            rename_expr(rhs, from, to);
        }
        Expr::Unary { expr, .. } => rename_expr(expr, from, to),
        Expr::ArrayIndexing { lhs, index } => {
            rename_expr(lhs, from, to);
            rename_expr(index, from, to);
        }
        Expr::Swizzle { lhs, params, .. } => {
            rename_expr(lhs, from, to);
            if let Some(args) = params {
                for a in args {
                    rename_expr(a, from, to);
                }
            }
        }
        Expr::Cast { lhs, ty } => {
            rename_expr(lhs, from, to);
            rename_type(ty, from, to);
        }
        Expr::FnCall { path, params } => {
            match path {
                FnPath::Ident {
                    name: called,
                    generic_args,
                } => {
                    if called == from {
                        *called = to.to_string();
                    }
                    generic_args
                        .iter_mut()
                        .for_each(|arg| rename_generic_arg(arg, from, to));
                }
                FnPath::TypeMethod {
                    ty,
                    struct_args,
                    method_args,
                    ..
                } => {
                    if ty == from {
                        *ty = to.to_string();
                    }
                    struct_args
                        .iter_mut()
                        .chain(method_args.iter_mut())
                        .for_each(|arg| rename_generic_arg(arg, from, to));
                }
            }
            for p in params {
                rename_expr(p, from, to);
            }
        }
        Expr::Struct {
            name,
            generic_args,
            fields,
        } => {
            if name == from {
                *name = to.to_string();
            }
            for arg in generic_args {
                rename_generic_arg(arg, from, to);
            }
            for f in fields {
                rename_expr(&mut f.expr, from, to);
            }
        }
        Expr::FieldAccess { base, .. } => rename_expr(base, from, to),
        Expr::ZeroValueArray { elem_type, len } => {
            rename_type(elem_type, from, to);
            rename_expr(len, from, to);
        }
    }
}

fn rename_block(b: &mut Block, from: &str, to: &str) {
    for s in &mut b.stmts {
        rename_stmt(s, from, to);
    }
}

fn rename_stmt(s: &mut Stmt, from: &str, to: &str) {
    match s {
        Stmt::Local(l) => {
            if let Some(t) = &mut l.ty {
                rename_type(t, from, to);
            }
            if let Some(e) = &mut l.init {
                rename_expr(e, from, to);
            }
        }
        Stmt::Const(c) => rename_const(c, from, to),
        Stmt::Assignment { lhs, rhs } => {
            rename_expr(lhs, from, to);
            rename_expr(rhs, from, to);
        }
        Stmt::CompoundAssignment { lhs, rhs, .. } => {
            rename_expr(lhs, from, to);
            rename_expr(rhs, from, to);
        }
        Stmt::While { condition, body } => {
            rename_expr(condition, from, to);
            rename_block(body, from, to);
        }
        Stmt::Loop { body } => rename_block(body, from, to),
        Stmt::Expr { expr, .. } => rename_expr(expr, from, to),
        Stmt::If(i) => rename_if(i, from, to),
        Stmt::Break | Stmt::Continue | Stmt::Discard => {}
        Stmt::Return(e) => {
            if let Some(e) = e {
                rename_expr(e, from, to);
            }
        }
        Stmt::For(f) => {
            if let Some(t) = &mut f.var_ty {
                rename_type(t, from, to);
            }
            rename_expr(&mut f.from, from, to);
            rename_expr(&mut f.to, from, to);
            rename_block(&mut f.body, from, to);
        }
        Stmt::Switch(sw) => {
            rename_expr(&mut sw.selector, from, to);
            for arm in &mut sw.arms {
                for sel in &mut arm.selectors {
                    if let CaseSelector::Expr(e) = sel {
                        rename_expr(e, from, to);
                    }
                }
                rename_block(&mut arm.body, from, to);
            }
        }
        Stmt::Block(b) => rename_block(b, from, to),
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
        } => {
            rename_expr(src, from, to);
            rename_expr(src_offset, from, to);
            rename_expr(dest, from, to);
            rename_expr(dest_offset, from, to);
            rename_expr(size, from, to);
        }
        Stmt::Macro { .. } => {}
    }
}

fn rename_if(i: &mut StmtIf, from: &str, to: &str) {
    rename_expr(&mut i.condition, from, to);
    rename_block(&mut i.then_block, from, to);
    if let Some(eb) = &mut i.else_branch {
        match eb {
            ElseBranch::Block(b) => rename_block(b, from, to),
            ElseBranch::If(inner) => rename_if(inner, from, to),
        }
    }
}

// ===== Items =====

fn sub_item(item: &mut Item, s: &HashMap<String, Type>) {
    match item {
        Item::Const(c) => sub_const(c, s),
        Item::Uniform(u) => sub_type(&mut u.ty, s),
        Item::Storage(st) => sub_type(&mut st.ty, s),
        Item::Workgroup(w) => sub_type(&mut w.ty, s),
        Item::Sampler(sa) => sub_type(&mut sa.ty, s),
        Item::Texture(t) => sub_type(&mut t.ty, s),
        Item::Fn(f) => sub_fn(f, s),
        Item::Struct(st) => {
            for f in &mut st.fields {
                sub_type(&mut f.ty, s);
            }
        }
        Item::Impl(i) => {
            for ii in &mut i.items {
                match ii {
                    ImplItem::Fn(f) => sub_fn(f, s),
                    ImplItem::Const(c) => sub_const(c, s),
                    ImplItem::Type(t) => sub_type(&mut t.ty, s),
                }
            }
        }
        Item::Enum(_) => {}
    }
}

fn sub_const(c: &mut ItemConst, s: &HashMap<String, Type>) {
    sub_type(&mut c.ty, s);
    sub_expr(&mut c.expr, s);
}

fn sub_fn(f: &mut ItemFn, s: &HashMap<String, Type>) {
    for arg in &mut f.inputs {
        sub_type(&mut arg.ty, s);
    }
    if let ReturnType::Type { ty, .. } = &mut f.return_type {
        sub_type(ty, s);
    }
    sub_block(&mut f.block, s);
}

// ===== Types =====

fn sub_type_in_generic_arg(arg: &mut GenericArg, s: &HashMap<String, Type>) {
    if let GenericArg::Type(ty) = arg {
        sub_type(ty, s);
    }
}

fn sub_type(ty: &mut Type, s: &HashMap<String, Type>) {
    // Outer match first to detect a TypeParam at the top of the tree.
    if let Type::TypeParam { name } = ty {
        if let Some(replacement) = s.get(name) {
            *ty = replacement.clone();
            // Recurse into the replacement in case it itself contains
            // type parameters that should be further substituted.
            sub_type(ty, s);
            return;
        } else {
            // No mapping for this type param: leave it unchanged.
            return;
        }
    }
    match ty {
        Type::Scalar(_)
        | Type::Sampler
        | Type::SamplerComparison
        | Type::Texture { .. }
        | Type::TextureDepth { .. }
        | Type::TextureStorage { .. }
        | Type::Vector { .. }
        | Type::Matrix { .. } => {}
        Type::Array { elem, len } => {
            sub_type(elem, s);
            sub_expr(len, s);
        }
        Type::RuntimeArray { elem } | Type::Atomic { elem } => sub_type(elem, s),
        Type::Struct { generic_args, .. } => {
            for arg in generic_args {
                sub_type_in_generic_arg(arg, s);
            }
        }
        Type::Ptr { elem, .. } => sub_type(elem, s),
        Type::Phantom { elem } => sub_type(elem, s),
        Type::AssocType { ty, .. } => sub_type(ty, s),
        Type::TypeParam { .. } => unreachable!("handled above"),
    }
}

// ===== Expressions =====

fn sub_expr(e: &mut Expr, s: &HashMap<String, Type>) {
    match e {
        Expr::Lit(_) | Expr::Ident(_) | Expr::TypePath { .. } => {}
        Expr::Array { elems } => {
            for x in elems {
                sub_expr(x, s);
            }
        }
        Expr::Paren(inner) | Expr::Reference(inner) => sub_expr(inner, s),
        Expr::Binary { lhs, rhs, .. } => {
            sub_expr(lhs, s);
            sub_expr(rhs, s);
        }
        Expr::Unary { expr, .. } => sub_expr(expr, s),
        Expr::ArrayIndexing { lhs, index } => {
            sub_expr(lhs, s);
            sub_expr(index, s);
        }
        Expr::Swizzle { lhs, params, .. } => {
            sub_expr(lhs, s);
            if let Some(args) = params {
                for a in args {
                    sub_expr(a, s);
                }
            }
        }
        Expr::Cast { lhs, ty } => {
            sub_expr(lhs, s);
            sub_type(ty, s);
        }
        Expr::FnCall { path, params } => {
            // `Type::method()` calls where `Type` is a type param need
            // their `ty` rewritten too. The IR keeps the path as a String,
            // so we convert the concrete substitution to its identifier
            // form (mangled name). The method segment's own type args
            // (preserved for runtime method-instantiation, wgslrs-17.6)
            // are substituted as well: a shipped call like
            // `Counter::add::<T>` inside a template instantiated with
            // `T = u32` becomes a concrete call the method-dep pass can
            // key on. Every path now owns its arguments, so the
            // substitution reaches both argument lists on the path.
            match path {
                FnPath::Ident { generic_args, .. } => {
                    for ga in generic_args.iter_mut() {
                        sub_type_in_generic_arg(ga, s);
                    }
                }
                FnPath::TypeMethod {
                    ty,
                    struct_args,
                    method_args,
                    ..
                } => {
                    if let Some(concrete) = s.get(ty.as_str()) {
                        *ty = type_to_ident(concrete);
                    }
                    for ta in struct_args.iter_mut() {
                        sub_type_in_generic_arg(ta, s);
                    }
                    for arg in method_args.iter_mut() {
                        sub_type_in_generic_arg(arg, s);
                    }
                }
            }
            for p in params {
                sub_expr(p, s);
            }
        }
        Expr::Struct {
            name,
            generic_args,
            fields,
        } => {
            // Struct construction expressions like `T { ... }` where `T`
            // is a type param: rewrite the name to the substituted form.
            if let Some(concrete) = s.get(name.as_str()) {
                *name = type_to_ident(concrete);
            }
            for arg in generic_args {
                sub_type_in_generic_arg(arg, s);
            }
            for f in fields {
                sub_expr(&mut f.expr, s);
            }
        }
        Expr::FieldAccess { base, .. } => sub_expr(base, s),
        Expr::ZeroValueArray { elem_type, len } => {
            sub_type(elem_type, s);
            sub_expr(len, s);
        }
    }
}

/// Mangles a const value the way the macro-side `mangle_const_value`
/// does: negative ints with an `n` prefix (a `-` cannot appear in a WGSL
/// identifier), bools spelled `true`/`false` (wgslrs-17.6). The render
/// side's instance name composition and the macro-side instance naming
/// must agree byte-for-byte, so this helper owns the const spelling.
pub fn const_value_to_ident(value: &ConstValue) -> String {
    match value {
        ConstValue::Int(n) if *n < 0 => format!("n{}", n.unsigned_abs()),
        ConstValue::Int(n) => n.to_string(),
        ConstValue::Bool(b) => b.to_string(),
    }
}

/// The identifier component carried by one generic argument, wherever an
/// argument list composes into a mangled name (e.g. the
/// `mangle_method_name` component list). Types spell via
/// [`type_to_ident`]; concrete const values spell via
/// [`const_value_to_ident`]; a `ConstArg::Param` carries its raw encoded
/// name, the deliberate "un-mangled name" spelling for symbolic method
/// args that must fail WGSL validation loudly if never rewritten.
pub fn generic_arg_to_ident(arg: &GenericArg) -> String {
    match arg {
        GenericArg::Type(ty) => type_to_ident(ty),
        GenericArg::Const(ConstArg::Value(value)) => const_value_to_ident(value),
        GenericArg::Const(ConstArg::Param(p)) => p.clone(),
    }
}

/// Convert a concrete IR type to an identifier string suitable for use
/// where a struct / function name is expected (i.e. as the `ty` field of
/// a `FnPath::TypeMethod`, the `name` of an `Expr::Struct`, or a
/// method-instance name component, wgslrs-17.6). For scalar types this
/// is the WGSL name (`f32`); for user structs the struct name.
///
/// Compound types compose exactly like the macro crate's `mangle_type`
/// (the canonical mangler): the array length is kept
/// (`array_f32_4`), each texture kind is spelled as `tex_<kind>`
/// (storage textures as
/// `tex_storage_2d_rgba8unorm_write`), and pointer types include
/// their address space (`ptr_function_f32`). That parity is
/// load-bearing: runtime template instantiation composes instance
/// names from this helper while the macro-time monomorphizer composes
/// them from `mangle_type`, and the two names must be byte-identical
/// for the provenance dedup (wgsl-rs#5) to see them as the same
/// instantiation. The scalar / vector / matrix / struct cases were the
/// original match; the compound cases are pinned by the
/// `type_to_ident_matches_mangle_type` test here and the
/// `mangle_type_matches_ir_type_to_ident` test in the macro crate —
/// keep the two in lockstep.
pub fn type_to_ident(t: &Type) -> String {
    match t {
        Type::Scalar(s) => match s {
            ScalarType::I32 => "i32".to_string(),
            ScalarType::U32 => "u32".to_string(),
            ScalarType::F32 => "f32".to_string(),
            ScalarType::Bool => "bool".to_string(),
        },
        Type::Vector {
            elements,
            scalar_ty,
        } => match scalar_ty {
            Some(s) => format!("vec{}{}", elements, scalar_short(*s)),
            None => format!("vec{}", elements),
        },
        Type::Matrix {
            columns,
            rows,
            scalar_ty,
        } => match scalar_ty {
            Some(s) => format!("mat{}x{}{}", columns, rows, scalar_short(*s)),
            None => format!("mat{}x{}f", columns, rows),
        },
        Type::Array { elem, len } => {
            mangle(&["array", &type_to_ident(elem), &array_len_ident(len)])
        }
        Type::RuntimeArray { elem } => mangle(&["array", &type_to_ident(elem)]),
        Type::Atomic { elem } => mangle(&["atomic", &type_to_ident(elem)]),
        Type::Struct { name, generic_args } => {
            if generic_args.is_empty() {
                name.clone()
            } else {
                // The macro-side `mangle_type`'s struct composition:
                // bucketed argument spelling (types first, then consts),
                // folded under the struct name, so runtime-resolved and
                // macro-stamped instances share one name for the same
                // binding. `Wrapper<4>` and `Wrapper<8>` differ; ignoring
                // the args would collapse them.
                let mut comps = vec![name.clone()];
                for arg in generic_args {
                    if !matches!(arg, GenericArg::Type(_)) {
                        comps.push(generic_arg_to_ident(arg));
                    }
                }
                for arg in generic_args {
                    if matches!(arg, GenericArg::Type(_)) {
                        comps.push(generic_arg_to_ident(arg));
                    }
                }
                let strs: Vec<&str> = comps.iter().map(|s| s.as_str()).collect();
                mangle(&strs)
            }
        }
        Type::Ptr {
            address_space,
            elem,
        } => mangle(&[
            "ptr",
            crate::render::address_space_name(*address_space),
            &type_to_ident(elem),
        ]),
        Type::Sampler => "sampler".to_string(),
        Type::SamplerComparison => "sampler_comparison".to_string(),
        Type::Texture { kind, .. } => {
            crate::render::texture_kind_name(*kind).replace("texture_", "tex_")
        }
        Type::TextureDepth { kind, .. } => {
            crate::render::texture_depth_kind_name(*kind).replace("texture_", "tex_")
        }
        Type::TextureStorage {
            kind,
            format,
            access,
        } => mangle(&[
            &kind.wgsl_name().replace("texture_", "tex_"),
            format.wgsl_name(),
            access.wgsl_name(),
        ]),
        Type::TypeParam { name } => name.clone(),
        Type::Phantom { elem } => format!("phantom_{}", type_to_ident(elem)),
        Type::AssocType { ty, member } => format!("{}_{}", type_to_ident(ty), member),
    }
}

/// Render an IR array-length expression as a name-mangling component,
/// in parity with the macro crate's `len_to_string`: literal digits in
/// the concrete case, named consts by their ident, and an opaque `n`
/// marker for anything else — the same marker both sides emit for
/// lengths that cannot be spelled.
fn array_len_ident(len: &Expr) -> String {
    match len {
        Expr::Lit(Lit::Int { digits, .. }) => digits.clone(),
        Expr::Lit(Lit::Float { text }) => text.clone(),
        Expr::Lit(Lit::Bool(b)) => b.to_string(),
        Expr::Ident(name) => name.clone(),
        _ => "n".to_string(),
    }
}

fn scalar_short(s: ScalarType) -> &'static str {
    match s {
        ScalarType::I32 => "i",
        ScalarType::U32 => "u",
        ScalarType::F32 => "f",
        ScalarType::Bool => "b",
    }
}

// ===== Statements / blocks =====

fn sub_block(b: &mut Block, s: &HashMap<String, Type>) {
    for stmt in &mut b.stmts {
        sub_stmt(stmt, s);
    }
}

fn sub_stmt(st: &mut Stmt, s: &HashMap<String, Type>) {
    match st {
        Stmt::Local(l) => {
            if let Some(t) = &mut l.ty {
                sub_type(t, s);
            }
            if let Some(e) = &mut l.init {
                sub_expr(e, s);
            }
        }
        Stmt::Const(c) => sub_const(c, s),
        Stmt::Assignment { lhs, rhs } => {
            sub_expr(lhs, s);
            sub_expr(rhs, s);
        }
        Stmt::CompoundAssignment { lhs, rhs, .. } => {
            sub_expr(lhs, s);
            sub_expr(rhs, s);
        }
        Stmt::While { condition, body } => {
            sub_expr(condition, s);
            sub_block(body, s);
        }
        Stmt::Loop { body } => sub_block(body, s),
        Stmt::Expr { expr, .. } => sub_expr(expr, s),
        Stmt::If(i) => sub_if(i, s),
        Stmt::Break | Stmt::Continue | Stmt::Discard => {}
        Stmt::Return(e) => {
            if let Some(e) = e {
                sub_expr(e, s);
            }
        }
        Stmt::For(f) => {
            if let Some(t) = &mut f.var_ty {
                sub_type(t, s);
            }
            sub_expr(&mut f.from, s);
            sub_expr(&mut f.to, s);
            sub_block(&mut f.body, s);
        }
        Stmt::Switch(sw) => {
            sub_expr(&mut sw.selector, s);
            for arm in &mut sw.arms {
                for sel in &mut arm.selectors {
                    if let CaseSelector::Expr(e) = sel {
                        sub_expr(e, s);
                    }
                }
                sub_block(&mut arm.body, s);
            }
        }
        Stmt::Block(b) => sub_block(b, s),
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
        } => {
            sub_expr(src, s);
            sub_expr(src_offset, s);
            sub_expr(dest, s);
            sub_expr(dest_offset, s);
            sub_expr(size, s);
        }
        Stmt::Macro { .. } => {}
    }
}

fn sub_if(i: &mut StmtIf, s: &HashMap<String, Type>) {
    sub_expr(&mut i.condition, s);
    sub_block(&mut i.then_block, s);
    if let Some(eb) = &mut i.else_branch {
        match eb {
            ElseBranch::Block(b) => sub_block(b, s),
            ElseBranch::If(inner) => sub_if(inner, s),
        }
    }
}

// ===== Const substitution =====
//
// Parallel to the type substitution walkers above, but replaces
// `Expr::Ident(name)` with the literal built from a [`ConstValue`] when
// `name` names a const generic parameter. The substitution target is
// always a bare ident because stable Rust only allows bare idents (or
// literals) as const generic arguments in type position.

/// Resolve a binding-owned filterability parameter without changing the
/// binding's WGSL type.
fn sub_filterability_const(filterable: &mut Filterability, consts: &HashMap<String, ConstValue>) {
    let Filterability::Param(name) = filterable else {
        return;
    };
    let Some(value) = consts.get(name) else {
        return;
    };
    match value {
        ConstValue::Bool(value) => *filterable = Filterability::Concrete(*value),
        ConstValue::Int(value) => panic!(
            "integer const generic value {value} cannot substitute filterability parameter \
             {name}; filterability requires a bool"
        ),
    }
}

/// Resolve one parameterized address component, enforcing WGSL's u32 address
/// range and rejecting boolean substitutions.
fn sub_binding_address_const(
    address: &mut BindingAddress,
    resource_name: &str,
    component: &str,
    consts: &HashMap<String, ConstValue>,
) {
    let BindingAddress::Param(name) = address else {
        return;
    };
    let Some(value) = consts.get(name) else {
        return;
    };
    let ConstValue::Int(value) = value else {
        panic!(
            "bool const generic value cannot substitute {component} parameter {name} on binding \
             {resource_name:?}; addresses require integers"
        );
    };
    let concrete = u32::try_from(*value).unwrap_or_else(|_| {
        panic!(
            "const generic value {value} for {component} parameter {name} on binding \
             {resource_name:?} is outside the u32 address range"
        )
    });
    *address = BindingAddress::Concrete(concrete);
}

/// Validate global binding names and every concrete `(group, binding)` pair.
/// Parameterized pairs are checked again after const substitution.
pub fn validate_binding_addresses(module: &Module) -> Result<(), String> {
    let mut names = HashMap::<&str, &str>::new();
    let mut addresses = HashMap::<(u32, u32), &str>::new();
    for item in &module.items {
        let (name, group, binding) = match item {
            Item::Uniform(item) => (&item.name, &item.group, &item.binding),
            Item::Storage(item) => (&item.name, &item.group, &item.binding),
            Item::Sampler(item) => (&item.name, &item.group, &item.binding),
            Item::Texture(item) => (&item.name, &item.group, &item.binding),
            _ => continue,
        };
        if let Some(previous) = names.insert(name, name) {
            return Err(format!(
                "duplicate resource name {name:?}: global resource names must be unique (first \
                 declared as {previous:?})"
            ));
        }
        let (Some(group), Some(binding)) = (group.concrete(), binding.concrete()) else {
            continue;
        };
        if let Some(previous) = addresses.insert((group, binding), name) {
            return Err(format!(
                "duplicate resource address @group({group}) @binding({binding}): resources \
                 {previous:?} and {name:?} conflict"
            ));
        }
    }
    Ok(())
}

fn sub_item_const(item: &mut Item, consts: &HashMap<String, ConstValue>) {
    match item {
        Item::Const(c) => {
            sub_type_const(&mut c.ty, consts);
            sub_expr_const(&mut c.expr, consts);
        }
        Item::Uniform(u) => {
            sub_type_const(&mut u.ty, consts);
            sub_binding_address_const(&mut u.group, &u.name, "group", consts);
            sub_binding_address_const(&mut u.binding, &u.name, "binding", consts);
        }
        Item::Storage(st) => {
            sub_type_const(&mut st.ty, consts);
            sub_binding_address_const(&mut st.group, &st.name, "group", consts);
            sub_binding_address_const(&mut st.binding, &st.name, "binding", consts);
        }
        Item::Workgroup(w) => sub_type_const(&mut w.ty, consts),
        Item::Sampler(sa) => {
            sub_type_const(&mut sa.ty, consts);
            sub_filterability_const(&mut sa.filterable, consts);
            sub_binding_address_const(&mut sa.group, &sa.name, "group", consts);
            sub_binding_address_const(&mut sa.binding, &sa.name, "binding", consts);
        }
        Item::Texture(t) => {
            sub_type_const(&mut t.ty, consts);
            sub_filterability_const(&mut t.filterable, consts);
            sub_binding_address_const(&mut t.group, &t.name, "group", consts);
            sub_binding_address_const(&mut t.binding, &t.name, "binding", consts);
        }
        Item::Fn(f) => sub_fn_const(f, consts),
        Item::Struct(st) => {
            for f in &mut st.fields {
                sub_type_const(&mut f.ty, consts);
            }
        }
        Item::Impl(i) => {
            for ii in &mut i.items {
                match ii {
                    ImplItem::Fn(f) => sub_fn_const(f, consts),
                    ImplItem::Const(c) => {
                        sub_type_const(&mut c.ty, consts);
                        sub_expr_const(&mut c.expr, consts);
                    }
                    ImplItem::Type(t) => sub_type_const(&mut t.ty, consts),
                }
            }
        }
        Item::Enum(_) => {}
    }
}

fn sub_fn_const(f: &mut ItemFn, consts: &HashMap<String, ConstValue>) {
    for arg in &mut f.inputs {
        sub_type_const(&mut arg.ty, consts);
    }
    if let ReturnType::Type { ty, .. } = &mut f.return_type {
        sub_type_const(ty, consts);
    }
    sub_block_const(&mut f.block, consts);
}

fn sub_type_const(ty: &mut Type, consts: &HashMap<String, ConstValue>) {
    match ty {
        Type::Scalar(_)
        | Type::Sampler
        | Type::SamplerComparison
        | Type::Texture { .. }
        | Type::TextureDepth { .. }
        | Type::TextureStorage { .. }
        | Type::Vector { .. }
        | Type::Matrix { .. }
        | Type::TypeParam { .. } => {}
        Type::Array { elem, len } => {
            expect_nonneg_const(len, consts);
            sub_type_const(elem, consts);
            sub_expr_const(len, consts);
        }
        Type::RuntimeArray { elem } | Type::Atomic { elem } => sub_type_const(elem, consts),
        Type::Struct { generic_args, .. } => {
            for arg in generic_args {
                sub_const_in_generic_arg(arg, consts);
            }
        }
        Type::Ptr { elem, .. } => sub_type_const(elem, consts),
        Type::Phantom { elem } => sub_type_const(elem, consts),
        Type::AssocType { ty, .. } => sub_type_const(ty, consts),
    }
}

/// Build the IR expression for a concrete const-generic value.
///
/// `Int`: non-negative values render as a bare abstract-int literal,
/// byte-identical to the output before signed const support. Negative
/// values are wrapped in parentheses so they stay unambiguous in every
/// expression context (e.g. `2 - (-4)` rather than `2 - -4`, and
/// `-(-4)` rather than `--4`).
///
/// `Bool`: renders as `Lit::Bool`, the same node a written `true` /
/// `false` literal parses to, so a feature-flag branch substitutes
/// into valid WGSL in boolean positions (`if true { .. }`).
fn const_value_expr(value: ConstValue) -> Expr {
    match value {
        ConstValue::Int(n) => {
            let lit = Expr::Lit(Lit::Int {
                digits: n.unsigned_abs().to_string(),
                suffix: String::new(),
            });
            if n < 0 {
                Expr::Paren(Box::new(Expr::Unary {
                    op: UnOp::Neg,
                    expr: Box::new(lit),
                }))
            } else {
                lit
            }
        }
        ConstValue::Bool(b) => Expr::Lit(Lit::Bool(b)),
    }
}

/// Guard an array-length position against const values that can never
/// form a valid WGSL length: negative integers and bools. Both are
/// unreachable through wgsl-rs macros, because rustc requires array
/// sizes to evaluate to `usize` (so neither an `i32` nor a `bool` const
/// param can occupy this position in valid Rust), but hand-rolled IR
/// (extensions) could produce them, and the failure would otherwise
/// surface as an opaque WGSL validation error far from the cause.
/// Zero-length arrays are deliberately not guarded here: they are
/// legal Rust (`[f32; 0]`) and reachable through the macro, so WGSL
/// validation reports them like any other invalid length.
fn expect_nonneg_const(len: &Expr, consts: &HashMap<String, ConstValue>) {
    if let Expr::Ident(name) = len
        && let Some(&value) = consts.get(name)
    {
        match value {
            ConstValue::Int(n) if n < 0 => panic!(
                "negative const generic value {n} substituted into an array length; negative \
                 lengths are never valid (unreachable through wgsl-rs macros, which only allow \
                 `usize` array lengths; this indicates hand-rolled IR)"
            ),
            ConstValue::Bool(_) => panic!(
                "bool const generic value substituted into an array length; bool lengths are \
                 never valid (unreachable through wgsl-rs macros, which only allow `usize` array \
                 lengths; this indicates hand-rolled IR)"
            ),
            ConstValue::Int(_) => {}
        }
    }
}

fn sub_const_in_generic_arg(arg: &mut GenericArg, consts: &HashMap<String, ConstValue>) {
    match arg {
        GenericArg::Type(ty) => sub_type_const(ty, consts),
        GenericArg::Const(value) => {
            if let ConstArg::Param(p) = value {
                if let Some(replacement) = consts.get(p) {
                    *value = ConstArg::Value(*replacement);
                }
            }
        }
    }
}

fn sub_expr_const(e: &mut Expr, consts: &HashMap<String, ConstValue>) {
    match e {
        Expr::Ident(name) => {
            if let Some(&value) = consts.get(name) {
                *e = const_value_expr(value);
            }
        }
        Expr::Lit(_) | Expr::TypePath { .. } => {}
        Expr::Array { elems } => {
            for x in elems {
                sub_expr_const(x, consts);
            }
        }
        Expr::Paren(inner) | Expr::Reference(inner) => sub_expr_const(inner, consts),
        Expr::Binary { lhs, rhs, .. } => {
            sub_expr_const(lhs, consts);
            sub_expr_const(rhs, consts);
        }
        Expr::Unary { expr, .. } => sub_expr_const(expr, consts),
        Expr::ArrayIndexing { lhs, index } => {
            sub_expr_const(lhs, consts);
            sub_expr_const(index, consts);
        }
        Expr::Swizzle { lhs, params, .. } => {
            sub_expr_const(lhs, consts);
            if let Some(args) = params {
                for a in args {
                    sub_expr_const(a, consts);
                }
            }
        }
        Expr::Cast { lhs, ty } => {
            sub_expr_const(lhs, consts);
            sub_type_const(ty, consts);
        }
        Expr::FnCall { path, params } => {
            // Note: do NOT rewrite `FnPath::TypeMethod.ty` here — that's
            // a type name, not a const-param reference. Const
            // substitution targets only bare `Expr::Ident` nodes (e.g.
            // `N` in an array length `[u32; N]`), which are handled at the
            // top of `sub_expr_const`. Rewriting type/method paths here
            // would corrupt them if a type name happened to match a
            // const-param name. The paths' type-argument lists are still
            // walked: array-length consts can ride in turbofish args
            // (`foo::<[u32; N]>`).
            let mut args = vec![];
            match path {
                FnPath::Ident { generic_args, .. } => {
                    args.extend(generic_args.iter_mut());
                }
                FnPath::TypeMethod {
                    struct_args,
                    method_args,
                    ..
                } => {
                    args.extend(struct_args.iter_mut());
                    args.extend(method_args.iter_mut());
                }
            }
            for arg in args.iter_mut() {
                sub_const_in_generic_arg(arg, consts);
            }
            for p in params {
                sub_expr_const(p, consts);
            }
        }
        Expr::Struct {
            name: _,
            generic_args,
            fields,
        } => {
            // Note: do NOT rewrite `name` here — it's a struct type
            // name, not a const-param reference (see the note on
            // `Expr::FnCall` above).
            for arg in generic_args {
                sub_const_in_generic_arg(arg, consts);
            }
            for f in fields {
                sub_expr_const(&mut f.expr, consts);
            }
        }
        Expr::FieldAccess { base, .. } => sub_expr_const(base, consts),
        Expr::ZeroValueArray { elem_type, len } => {
            expect_nonneg_const(len, consts);
            sub_type_const(elem_type, consts);
            sub_expr_const(len, consts);
        }
    }
}

fn sub_block_const(b: &mut Block, consts: &HashMap<String, ConstValue>) {
    for stmt in &mut b.stmts {
        sub_stmt_const(stmt, consts);
    }
}

fn sub_stmt_const(st: &mut Stmt, consts: &HashMap<String, ConstValue>) {
    match st {
        Stmt::Local(l) => {
            if let Some(t) = &mut l.ty {
                sub_type_const(t, consts);
            }
            if let Some(e) = &mut l.init {
                sub_expr_const(e, consts);
            }
        }
        Stmt::Const(c) => {
            sub_type_const(&mut c.ty, consts);
            sub_expr_const(&mut c.expr, consts);
        }
        Stmt::Assignment { lhs, rhs } => {
            sub_expr_const(lhs, consts);
            sub_expr_const(rhs, consts);
        }
        Stmt::CompoundAssignment { lhs, rhs, .. } => {
            sub_expr_const(lhs, consts);
            sub_expr_const(rhs, consts);
        }
        Stmt::While { condition, body } => {
            sub_expr_const(condition, consts);
            sub_block_const(body, consts);
        }
        Stmt::Loop { body } => sub_block_const(body, consts),
        Stmt::Expr { expr, .. } => sub_expr_const(expr, consts),
        Stmt::If(i) => sub_if_const(i, consts),
        Stmt::Break | Stmt::Continue | Stmt::Discard => {}
        Stmt::Return(e) => {
            if let Some(e) = e {
                sub_expr_const(e, consts);
            }
        }
        Stmt::For(f) => {
            if let Some(t) = &mut f.var_ty {
                sub_type_const(t, consts);
            }
            sub_expr_const(&mut f.from, consts);
            sub_expr_const(&mut f.to, consts);
            sub_block_const(&mut f.body, consts);
        }
        Stmt::Switch(sw) => {
            sub_expr_const(&mut sw.selector, consts);
            for arm in &mut sw.arms {
                for sel in &mut arm.selectors {
                    if let CaseSelector::Expr(e) = sel {
                        sub_expr_const(e, consts);
                    }
                }
                sub_block_const(&mut arm.body, consts);
            }
        }
        Stmt::Block(b) => sub_block_const(b, consts),
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
        } => {
            sub_expr_const(src, consts);
            sub_expr_const(src_offset, consts);
            sub_expr_const(dest, consts);
            sub_expr_const(dest_offset, consts);
            sub_expr_const(size, consts);
        }
        Stmt::Macro { .. } => {}
    }
}

fn sub_if_const(i: &mut StmtIf, consts: &HashMap<String, ConstValue>) {
    sub_expr_const(&mut i.condition, consts);
    sub_block_const(&mut i.then_block, consts);
    if let Some(eb) = &mut i.else_branch {
        match eb {
            ElseBranch::Block(b) => sub_block_const(b, consts),
            ElseBranch::If(inner) => sub_if_const(inner, consts),
        }
    }
}

// ===== Unresolved template reference detection =====
//
// Companion to the substitution and rename passes: scans IR that is about
// to be rendered for references to generic template *names* that were
// never resolved to a concrete instantiation (wgsl-rs#237). A bare call
// `Id::new(...)` or an un-rewritten `Id::<T>::new(...)` in a generic
// context renders the un-mangled name and fails WGSL validation far from
// the authoring mistake; the runtime source-assembly path uses this scan
// to report the offense with an actionable message instead.

/// A reference to a generic template that was not resolved to a concrete
/// instantiation before rendering (wgsl-rs#237).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnresolvedTemplateRef {
    /// The referenced template's name (e.g. `Id` in `Id::new(...)`).
    pub template: String,
    /// The referenced member for method calls, associated constants, and
    /// field types (e.g. `new`); `None` for a bare call to a generic
    /// function template.
    pub member: Option<String>,
    /// Whether the reference carried explicit type arguments that could
    /// not be resolved (e.g. `Id::<T>::new(...)` inside a generic
    /// context). `false` for references with no type arguments at all.
    pub has_type_args: bool,
}

/// Scan IR items for the first reference to any name in `template_names`
/// that would render without a concrete instantiation. Returns `None`
/// when every reference is resolved.
///
/// Covered positions: calls to generic function templates without
/// turbofish, calls to generic struct methods (with or without leftover
/// turbofish), associated-constant paths, and type references. Bare
/// struct-constructor expressions are deliberately not flagged: they
/// are a documented known limitation with let-annotation workarounds,
/// not a call-site mistake.
pub fn find_unresolved_template_refs(
    items: &[Item],
    template_names: &HashSet<String>,
) -> Option<UnresolvedTemplateRef> {
    for item in items {
        if let Some(offense) = ref_item(item, template_names) {
            return Some(offense);
        }
    }
    None
}

fn ref_item(item: &Item, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    match item {
        Item::Const(c) => ref_const(c, t),
        Item::Uniform(u) => ref_type(&u.ty, t),
        Item::Storage(s) => ref_type(&s.ty, t),
        Item::Workgroup(w) => ref_type(&w.ty, t),
        Item::Sampler(sa) => ref_type(&sa.ty, t),
        Item::Texture(tx) => ref_type(&tx.ty, t),
        Item::Fn(f) => ref_fn(f, t),
        Item::Struct(s) => {
            for f in &s.fields {
                if let Some(o) = ref_type(&f.ty, t) {
                    return Some(o);
                }
            }
            None
        }
        Item::Impl(i) => {
            if t.contains(i.self_ty.as_str()) {
                return Some(UnresolvedTemplateRef {
                    template: i.self_ty.to_string(),
                    member: None,
                    has_type_args: false,
                });
            }
            for ii in &i.items {
                let offense = match ii {
                    ImplItem::Fn(f) => ref_fn(f, t),
                    ImplItem::Const(c) => ref_const(c, t),
                    ImplItem::Type(a) => ref_type(&a.ty, t),
                };
                if let Some(o) = offense {
                    return Some(o);
                }
            }
            None
        }
        Item::Enum(_) => None,
    }
}

fn ref_fn(f: &ItemFn, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    for arg in &f.inputs {
        if let Some(o) = ref_type(&arg.ty, t) {
            return Some(o);
        }
    }
    if let ReturnType::Type { ty, .. } = &f.return_type
        && let Some(o) = ref_type(ty, t)
    {
        return Some(o);
    }
    ref_block(&f.block, t)
}

fn ref_const(c: &ItemConst, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    ref_type(&c.ty, t).or_else(|| ref_expr(&c.expr, t))
}

/// One pending rewrite of a symbolic `Type::method(..)` call inside an
/// instantiated template body: the method instance the shipped call
/// resolves to.
///
/// Built by the runtime instantiator, one per resolved
/// `crate::MethodDependency` (a runtime-side record) with the enclosing
/// template's type args substituted into [`Rewrite::spec_args`], and
/// consumed by [`crate::substitute::rewrite_method_calls`]. A matching
/// call site becomes `FnPath::Ident { name: instance_name }` with every
/// argument list on the path cleared, byte-for-byte what the
/// macro-time instantiation writes.
#[derive(Clone, Debug, PartialEq)]
pub struct Rewrite {
    /// The call head's self-type name exactly as written in the shipped
    /// body (e.g. `Counter`), matched verbatim against the call's `ty`
    /// after the enclosing template's substitution ran. Concrete by
    /// construction: symbolic method-dep heads (`Wrapper::<T>::…`) are
    /// fenced at the macro crate, so this can never name a type param.
    pub self_name: String,
    /// The method segment name (e.g. `add`).
    pub method: String,
    /// The method segment's arguments as the call site carries them *after*
    /// the enclosing template's substitution: concrete values and types
    /// substituted from the enclosing template's parameters, in the call's
    /// declared order. Part of the match key on purpose: one shipped body
    /// may call the same `(self_name, method)` with two different mappings,
    /// and each call site must target its own instance. Matching on
    /// `(self_name, method)` alone would rewrite both call sites to the
    /// first instance.
    pub spec_args: Vec<GenericArg>,
    /// The mangled instance fn name a matching call is rewritten to
    /// (e.g. `Counter_add_4`), composed as
    /// `mangle([self_name, method, spec_args…])`. Those are the same
    /// components the macro-side `mangle_method_name` uses, so a
    /// runtime-resolved instance and a provider's macro-time instance
    /// share one name and dedup through the wgsl-rs#5 provenance.
    pub instance_name: String,
}

/// Canonical bucketed view of an argument list, types first then consts
/// — the comparison order shared by a rewrite specification and a call
/// site's (post-substitution) argument list, so written order between
/// kinds never splits a match.
fn bucket_generic_args(args: &[GenericArg]) -> Vec<&GenericArg> {
    let mut out: Vec<&GenericArg> = args
        .iter()
        .filter(|a| matches!(a, GenericArg::Type(_)))
        .collect();
    out.extend(args.iter().filter(|a| !matches!(a, GenericArg::Type(_))));
    out
}

impl Rewrite {
    /// Whether a call site's path matches this rewrite: same self name,
    /// same method, and the (post-substitution) method segment args
    /// identical — compared in the bucketed types-then-consts order both
    /// sides are canonicalized to, so a call whose const slots are
    /// written ahead of its type slots matches the same
    /// specification another site spells in the macro's composition
    /// order. The equality lives here so the rewrite key semantics
    /// have exactly one definition, next to the fields that make it up.
    pub fn matches_call(&self, ty: &str, method: &str, method_args: &[GenericArg]) -> bool {
        self.self_name == ty
            && self.method == method
            && bucket_generic_args(self.spec_args.as_slice()) == bucket_generic_args(method_args)
    }
}

/// Rewrites method-turbofish calls in `items` to their instantiated
/// fn names (wgslrs-17.6).
///
/// A `Type::method::<Args>(...)` call whose `(ty, method, args)` spec
/// matches one of `rewrites` becomes
/// `FnPath::Ident(instance_fn_name)` with the method args cleared —
/// the same end state monomorphization's rewrite produces at macro
/// time. The call's substituted method arguments are part of the
/// match: a template body calling the same method with two different
/// mappings (e.g. `Counter::add::<T>(..)` and `Counter::add::<U>(..)`
/// in `go<T, U>`) instantiates two chunks, and matching on
/// `(ty, method)` alone would rewrite both call sites to the first
/// instance, orphaning the second chunk and retargeting the call at
/// the wrong specialization. Specs and calls whose shapes differ are
/// untouched.
pub fn rewrite_method_calls(items: &mut [Item], rewrites: &[Rewrite]) {
    if rewrites.is_empty() {
        return;
    }
    for item in items {
        rewrite_method_calls_in_item(item, rewrites);
    }
}

fn rewrite_method_calls_in_item(item: &mut Item, rewrites: &[Rewrite]) {
    match item {
        Item::Fn(f) => rewrite_method_calls_in_fn(f, rewrites),
        Item::Impl(i) => {
            for ii in &mut i.items {
                if let ImplItem::Fn(f) = ii {
                    rewrite_method_calls_in_fn(f, rewrites);
                }
            }
        }
        Item::Struct(s) => {
            for field in &mut s.fields {
                rewrite_method_calls_in_type(&mut field.ty, rewrites);
            }
        }
        Item::Const(c) => rewrite_method_calls_in_expr(&mut c.expr, rewrites),
        Item::Uniform(u) => rewrite_method_calls_in_type(&mut u.ty, rewrites),
        Item::Storage(s) => rewrite_method_calls_in_type(&mut s.ty, rewrites),
        Item::Workgroup(w) => rewrite_method_calls_in_type(&mut w.ty, rewrites),
        Item::Sampler(sa) => rewrite_method_calls_in_type(&mut sa.ty, rewrites),
        Item::Texture(tx) => rewrite_method_calls_in_type(&mut tx.ty, rewrites),
        Item::Enum(_) => {}
    }
}

fn rewrite_method_calls_in_fn(f: &mut ItemFn, rewrites: &[Rewrite]) {
    for arg in &mut f.inputs {
        rewrite_method_calls_in_type(&mut arg.ty, rewrites);
    }
    if let ReturnType::Type { ty, .. } = &mut f.return_type {
        rewrite_method_calls_in_type(ty, rewrites);
    }
    rewrite_method_calls_in_block(&mut f.block, rewrites);
}

fn rewrite_method_calls_in_type(ty: &mut Type, rewrites: &[Rewrite]) {
    match ty {
        Type::Struct { generic_args, .. } => {
            for arg in generic_args.iter_mut() {
                rewrite_method_calls_in_generic_arg(arg, rewrites);
            }
        }
        Type::Array { elem, len } => {
            rewrite_method_calls_in_type(elem, rewrites);
            rewrite_method_calls_in_expr(len, rewrites);
        }
        Type::RuntimeArray { elem } | Type::Atomic { elem } => {
            rewrite_method_calls_in_type(elem, rewrites)
        }
        Type::Ptr { elem, .. } => rewrite_method_calls_in_type(elem, rewrites),
        Type::Phantom { elem } => rewrite_method_calls_in_type(elem, rewrites),
        Type::AssocType { ty: inner, .. } => rewrite_method_calls_in_type(inner, rewrites),
        _ => {}
    }
}

fn rewrite_method_calls_in_generic_arg(arg: &mut GenericArg, rewrites: &[Rewrite]) {
    if let GenericArg::Type(ty) = arg {
        rewrite_method_calls_in_type(ty, rewrites);
    }
}

fn rewrite_method_calls_in_expr(e: &mut Expr, rewrites: &[Rewrite]) {
    match e {
        Expr::FnCall { path, params: _ } => {
            // The rewrite targets a matched (ty, method) call: the path is
            // replaced by a plain instance-name ident with every argument
            // list cleared (the E0506 pattern the macro-side rewrites hit
            // too - clear the borrowed vecs before touching the path).
            let rewrite = match path {
                FnPath::TypeMethod {
                    ty,
                    method,
                    struct_args,
                    method_args,
                    ..
                } => {
                    let instance_name = rewrites
                        .iter()
                        .find(|rewrite| rewrite.matches_call(ty, method, method_args))
                        .map(|rewrite| rewrite.instance_name.clone());
                    if instance_name.is_some() {
                        struct_args.clear();
                        method_args.clear();
                    }
                    instance_name
                }
                _ => None,
            };
            if let Some(instance_name) = rewrite {
                *path = FnPath::Ident {
                    name: instance_name,
                    generic_args: Vec::new(),
                };
            }
            if let FnPath::TypeMethod { struct_args, .. } = path {
                for ta in struct_args.iter_mut() {
                    rewrite_method_calls_in_generic_arg(ta, rewrites);
                }
            }
        }
        Expr::Array { elems } => {
            for elem in elems.iter_mut() {
                rewrite_method_calls_in_expr(elem, rewrites);
            }
        }
        Expr::Paren(inner) | Expr::Reference(inner) => {
            rewrite_method_calls_in_expr(inner, rewrites)
        }
        Expr::Binary { lhs, rhs, .. } => {
            rewrite_method_calls_in_expr(lhs, rewrites);
            rewrite_method_calls_in_expr(rhs, rewrites);
        }
        Expr::Unary { expr, .. } => rewrite_method_calls_in_expr(expr, rewrites),
        Expr::ArrayIndexing { lhs, index } => {
            rewrite_method_calls_in_expr(lhs, rewrites);
            rewrite_method_calls_in_expr(index, rewrites);
        }
        Expr::Swizzle { lhs, params, .. } => {
            rewrite_method_calls_in_expr(lhs, rewrites);
            if let Some(args) = params {
                for arg in args.iter_mut() {
                    rewrite_method_calls_in_expr(arg, rewrites);
                }
            }
        }
        Expr::Cast { lhs, ty } => {
            rewrite_method_calls_in_expr(lhs, rewrites);
            rewrite_method_calls_in_type(ty, rewrites);
        }
        Expr::Struct { fields, .. } => {
            for field in fields.iter_mut() {
                rewrite_method_calls_in_expr(&mut field.expr, rewrites);
            }
        }
        Expr::ZeroValueArray { elem_type, len } => {
            rewrite_method_calls_in_type(elem_type, rewrites);
            rewrite_method_calls_in_expr(len, rewrites);
        }
        _ => {}
    }
}

fn rewrite_method_calls_in_block(block: &mut Block, rewrites: &[Rewrite]) {
    for stmt in &mut block.stmts {
        rewrite_method_calls_in_stmt(stmt, rewrites);
    }
}

fn rewrite_method_calls_in_stmt(stmt: &mut Stmt, rewrites: &[Rewrite]) {
    match stmt {
        Stmt::Local(l) => {
            if let Some(ty) = &mut l.ty {
                rewrite_method_calls_in_type(ty, rewrites);
            }
            if let Some(init) = &mut l.init {
                rewrite_method_calls_in_expr(init, rewrites);
            }
        }
        Stmt::Const(c) => rewrite_method_calls_in_expr(&mut c.expr, rewrites),
        Stmt::Assignment { lhs, rhs } => {
            rewrite_method_calls_in_expr(lhs, rewrites);
            rewrite_method_calls_in_expr(rhs, rewrites);
        }
        Stmt::CompoundAssignment { lhs, rhs, .. } => {
            rewrite_method_calls_in_expr(lhs, rewrites);
            rewrite_method_calls_in_expr(rhs, rewrites);
        }
        Stmt::While { condition, body } => {
            rewrite_method_calls_in_expr(condition, rewrites);
            rewrite_method_calls_in_block(body, rewrites);
        }
        Stmt::Loop { body } => rewrite_method_calls_in_block(body, rewrites),
        Stmt::Expr { expr, .. } => rewrite_method_calls_in_expr(expr, rewrites),
        Stmt::If(i) => rewrite_method_calls_in_if(i, rewrites),
        Stmt::Return(Option::Some(e)) => rewrite_method_calls_in_expr(e, rewrites),
        Stmt::For(f) => {
            if let Some(ty) = &mut f.var_ty {
                rewrite_method_calls_in_type(ty, rewrites);
            }
            rewrite_method_calls_in_expr(&mut f.from, rewrites);
            rewrite_method_calls_in_expr(&mut f.to, rewrites);
            rewrite_method_calls_in_block(&mut f.body, rewrites);
        }
        Stmt::Switch(sw) => {
            rewrite_method_calls_in_expr(&mut sw.selector, rewrites);
            for arm in &mut sw.arms {
                rewrite_method_calls_in_block(&mut arm.body, rewrites);
            }
        }
        Stmt::Block(b) => rewrite_method_calls_in_block(b, rewrites),
        _ => {}
    }
}

fn rewrite_method_calls_in_if(i: &mut StmtIf, rewrites: &[Rewrite]) {
    rewrite_method_calls_in_expr(&mut i.condition, rewrites);
    rewrite_method_calls_in_block(&mut i.then_block, rewrites);
    match &mut i.else_branch {
        Some(ElseBranch::Block(b)) => rewrite_method_calls_in_block(b, rewrites),
        Some(ElseBranch::If(inner)) => rewrite_method_calls_in_if(inner, rewrites),
        None => {}
    }
}

// ===== Deferred-call resolution (runtime same-module resolver) =====
//
// The runtime resolver walks an assembled module and rewrites the
// generic free-function calls the macro deferred to it (`axis_mul::<D>`
// inside an instantiated generic entry point). The traversal is
// callback-driven, mirroring how [`rewrite_method_calls`] pairs a spec
// list with this same walk shape: the IR crate owns the recursion, the
// caller owns the per-call resolution (consts-map binding, template
// lookup, instance stamping, dedup) and returns the instance fn name.

/// Whether one generic-argument slot is a deferred placeholder. Deep: a
/// `Type::TypeParam` anywhere in the type, a `ConstArg::Param` slot
/// nested in struct arguments, or an identifier with the entry-point
/// const-slot encoding (`{fn}_c{i}`) in an array length — the
/// representations a resolver-owned argument can carry after parse
/// (`[u32; D]` inside an entry body becomes an `Expr::Ident` length
/// spelling the encoded slot). Concrete slots — builtin constructor
/// arguments like `vec4::<f32>(..)`, module-constant lengths spelled
/// through by name — are not the resolver's to rewrite.
pub fn is_symbolic_generic_arg(arg: &GenericArg) -> bool {
    match arg {
        GenericArg::Type(ty) => type_has_symbolic_slot(ty),
        GenericArg::Const(ConstArg::Param(_)) => true,
        GenericArg::Const(ConstArg::Value(_)) => false,
    }
}

/// Whether any slot of a merged argument list is deferred (see
/// [`is_symbolic_generic_arg`]).
fn has_symbolic_slot(args: &[GenericArg]) -> bool {
    args.iter().any(is_symbolic_generic_arg)
}

/// Whether `ty` carries a deferred slot anywhere (see
/// [`is_symbolic_generic_arg`]).
pub fn type_has_symbolic_slot(ty: &Type) -> bool {
    match ty {
        Type::TypeParam { .. } => true,
        Type::Array { elem, len, .. } => {
            type_has_symbolic_slot(elem)
                || matches!(len, Expr::Ident(name) if is_encoded_const_name(name))
        }
        Type::RuntimeArray { elem } | Type::Atomic { elem } => type_has_symbolic_slot(elem),
        Type::Ptr { elem, .. } | Type::Phantom { elem } => type_has_symbolic_slot(elem),
        Type::AssocType { ty: inner, .. } => type_has_symbolic_slot(inner),
        Type::Struct { generic_args, .. } => generic_args.iter().any(|arg| match arg {
            // A nested `ConstArg::Param` slot (`Grid<D>` inside a
            // turbofish) is deferred exactly as a top-level one.
            GenericArg::Const(ConstArg::Param(_)) => true,
            GenericArg::Type(t) => type_has_symbolic_slot(t),
            GenericArg::Const(ConstArg::Value(_)) => false,
        }),
        _ => false,
    }
}

/// Whether `ty` still carries an unresolved TYPE-parameter or `Param`
/// slot after binding: both must have been bound by the instantiation's
/// maps before an instance name is composed, because their spellings
/// cannot be emitted into WGSL. Unbound IDENT lengths are NOT
/// unresolved — a WGSL-visible module constant spells its own name.
pub fn type_has_unbound_slot(ty: &Type) -> bool {
    match ty {
        Type::TypeParam { .. } => true,
        Type::Array { elem, .. } | Type::RuntimeArray { elem } | Type::Atomic { elem } => {
            type_has_unbound_slot(elem)
        }
        Type::Ptr { elem, .. } | Type::Phantom { elem } => type_has_unbound_slot(elem),
        Type::AssocType { ty: inner, .. } => type_has_unbound_slot(inner),
        Type::Struct { generic_args, .. } => generic_args.iter().any(|arg| match arg {
            GenericArg::Const(ConstArg::Param(_)) => true,
            GenericArg::Type(t) => type_has_unbound_slot(t),
            GenericArg::Const(ConstArg::Value(_)) => false,
        }),
        _ => false,
    }
}

/// Whether an identifier carries the encoded entry-point const-slot
/// shape (`{fn}_c{i}`): a trailing digit run after `_c`, with at least
/// one function-prefix character. The macro's encode/consts-map keying
/// owns this namespace, so a module constant only false-positives if
/// the user named it `*_c{digits}` — accepted risk mirroring the
/// namespace design (the resolver stamps such a call with the constant
/// spelled through).
fn is_encoded_const_name(name: &str) -> bool {
    let trimmed = name.trim_end_matches(|c: char| c.is_ascii_digit());
    name.len() > trimmed.len() && trimmed.ends_with("_c") && trimmed.len() > 2
}


/// Rewrite surviving *deferred* generic `FnPath::Ident` call sites in
/// `items` through `resolve`. A call site qualifies when its argument
/// list is non-empty and carries a symbolic slot: concrete calls arrive
/// already rewritten to plain instance names (or keep a purely concrete
/// argument list whose composition names a builtin, like
/// `vec4::<f32>(..)`), method-turbofish calls belong to the
/// method-dependency machinery, and dependency-recorded call sites
/// inside stamped instance chunks are resolved by that machinery (their
/// substituted arguments compose the stamped instance name at render
/// time). The only calls still carrying symbolic slots at resolution
/// time are the same-module free-fn template calls the macro could
/// neither key nor stamp: a const-param slot is a runtime-resolver-owned
/// value.
///
/// The callback receives the callee base name and the call's argument
/// list and returns the instance fn name, whose ident replaces the
/// call's name with the argument list cleared. Errors surface loud,
/// verbatim, as the `Err` half of the callback's own `Result`.
pub fn resolve_free_fn_calls<F>(items: &mut [Item], resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    for item in items {
        resolve_free_fn_calls_in_item(item, resolve)?;
    }
    Ok(())
}

fn resolve_free_fn_calls_in_item<F>(item: &mut Item, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    match item {
        Item::Fn(f) => resolve_free_fn_calls_in_fn(f, resolve),
        Item::Impl(i) => {
            for ii in &mut i.items {
                if let ImplItem::Fn(f) = ii {
                    resolve_free_fn_calls_in_fn(f, resolve)?;
                }
            }
            Ok(())
        }
        Item::Struct(s) => {
            for field in &mut s.fields {
                resolve_free_fn_calls_in_type(&mut field.ty, resolve)?;
            }
            Ok(())
        }
        Item::Const(c) => resolve_free_fn_calls_in_expr(&mut c.expr, resolve),
        Item::Uniform(u) => resolve_free_fn_calls_in_type(&mut u.ty, resolve),
        Item::Storage(s) => resolve_free_fn_calls_in_type(&mut s.ty, resolve),
        Item::Workgroup(w) => resolve_free_fn_calls_in_type(&mut w.ty, resolve),
        Item::Sampler(sa) => resolve_free_fn_calls_in_type(&mut sa.ty, resolve),
        Item::Texture(tx) => resolve_free_fn_calls_in_type(&mut tx.ty, resolve),
        Item::Enum(_) => Ok(()),
    }
}
fn resolve_free_fn_calls_in_fn<F>(f: &mut ItemFn, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    for arg in &mut f.inputs {
        resolve_free_fn_calls_in_type(&mut arg.ty, resolve)?;
    }
    if let ReturnType::Type { ty, .. } = &mut f.return_type {
        resolve_free_fn_calls_in_type(ty, resolve)?;
    }
    resolve_free_fn_calls_in_block(&mut f.block, resolve)
}

fn resolve_free_fn_calls_in_type<F>(ty: &mut Type, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    match ty {
        Type::Struct { generic_args, .. } => {
            for arg in generic_args.iter_mut() {
                resolve_free_fn_calls_in_generic_arg(arg, resolve)?;
            }
        }
        Type::Array { elem, len } => {
            resolve_free_fn_calls_in_type(elem, resolve)?;
            resolve_free_fn_calls_in_expr(len, resolve)?;
        }
        Type::RuntimeArray { elem } | Type::Atomic { elem } => {
            resolve_free_fn_calls_in_type(elem, resolve)?;
        }
        Type::Ptr { elem, .. } | Type::Phantom { elem } => {
            resolve_free_fn_calls_in_type(elem, resolve)?;
        }
        Type::AssocType { ty: inner, .. } => resolve_free_fn_calls_in_type(inner, resolve)?,
        _ => {}
    }
    Ok(())
}

fn resolve_free_fn_calls_in_generic_arg<F>(
    arg: &mut GenericArg,
    resolve: &mut F,
) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    if let GenericArg::Type(ty) = arg {
        resolve_free_fn_calls_in_type(ty, resolve)?;
    }
    Ok(())
}

fn resolve_free_fn_calls_in_expr<F>(e: &mut Expr, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    match e {
        Expr::FnCall { path, params } => {
            match path {
                FnPath::Ident { name, generic_args } => {
                    if has_symbolic_slot(generic_args) {
                        let instance = resolve(name, generic_args)?;
                        // Rewrite in place through the path borrow: the
                        // instance name replaces the callee and every
                        // argument slot is cleared, exactly the shape a
                        // macro-time rewrite produces.
                        *name = instance;
                        generic_args.clear();
                    }
                }
                FnPath::TypeMethod {
                    ty,
                    method,
                    struct_args,
                    method_args,
                    ..
                } => {
                    if has_symbolic_slot(struct_args) || has_symbolic_slot(method_args) {
                        return Err(format!(
                            "generic method call '{}::{}::<...>' cannot be resolved by the \
                             runtime resolver: method calls from generic entry points must be \
                             concretized at macro time or moved into a template body recorded as \
                             a method dependency",
                            ty, method
                        ));
                    }
                }
            }
            for p in params {
                resolve_free_fn_calls_in_expr(p, resolve)?;
            }
        }
        Expr::Array { elems } => {
            for elem in elems.iter_mut() {
                resolve_free_fn_calls_in_expr(elem, resolve)?;
            }
        }
        Expr::Paren(inner) | Expr::Reference(inner) => {
            resolve_free_fn_calls_in_expr(inner, resolve)?
        }
        Expr::Binary { lhs, rhs, .. } => {
            resolve_free_fn_calls_in_expr(lhs, resolve)?;
            resolve_free_fn_calls_in_expr(rhs, resolve)?;
        }
        Expr::Unary { expr, .. } => resolve_free_fn_calls_in_expr(expr, resolve)?,
        Expr::ArrayIndexing { lhs, index } => {
            resolve_free_fn_calls_in_expr(lhs, resolve)?;
            resolve_free_fn_calls_in_expr(index, resolve)?;
        }
        Expr::FieldAccess { base, .. } => resolve_free_fn_calls_in_expr(base, resolve)?,
        Expr::Swizzle { lhs, params, .. } => {
            resolve_free_fn_calls_in_expr(lhs, resolve)?;
            if let Some(args) = params {
                for arg in args.iter_mut() {
                    resolve_free_fn_calls_in_expr(arg, resolve)?;
                }
            }
        }
        Expr::Cast { lhs, ty } => {
            resolve_free_fn_calls_in_expr(lhs, resolve)?;
            resolve_free_fn_calls_in_type(ty, resolve)?;
        }
        Expr::Struct {
            name,
            generic_args,
            fields,
        } => {
            // A struct construction the macro deferred (a resolver-owned
            // slot in its argument list) has no runtime stamping path:
            // struct instances are folded into WGSL by macro-time
            // monomorphization, and the renderer spells the name as
            // written. Deferring one would render the un-specialized
            // struct name, so the failure surfaces here at assembly,
            // with the concrete struct named, instead of at WGSL
            // validation.
            if has_symbolic_slot(generic_args) {
                return Err(format!(
                    "generic struct construction '{}::<...>' cannot be resolved by the runtime \
                     resolver: construct it with concrete arguments outside generic entry-point \
                     bodies, or concretize the whole call chain at macro time",
                    name
                ));
            }
            for field in fields.iter_mut() {
                resolve_free_fn_calls_in_expr(&mut field.expr, resolve)?;
            }
        }
        Expr::ZeroValueArray { elem_type, len } => {
            resolve_free_fn_calls_in_type(elem_type, resolve)?;
            resolve_free_fn_calls_in_expr(len, resolve)?;
        }
        _ => {}
    }
    Ok(())
}

fn resolve_free_fn_calls_in_block<F>(block: &mut Block, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    for stmt in &mut block.stmts {
        resolve_free_fn_calls_in_stmt(stmt, resolve)?;
    }
    Ok(())
}

fn resolve_free_fn_calls_in_stmt<F>(stmt: &mut Stmt, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    match stmt {
        Stmt::Local(l) => {
            if let Some(ty) = &mut l.ty {
                resolve_free_fn_calls_in_type(ty, resolve)?;
            }
            if let Some(init) = &mut l.init {
                resolve_free_fn_calls_in_expr(init, resolve)?;
            }
        }
        Stmt::Const(c) => resolve_free_fn_calls_in_expr(&mut c.expr, resolve)?,
        Stmt::Assignment { lhs, rhs } => {
            resolve_free_fn_calls_in_expr(lhs, resolve)?;
            resolve_free_fn_calls_in_expr(rhs, resolve)?;
        }
        Stmt::CompoundAssignment { lhs, rhs, .. } => {
            resolve_free_fn_calls_in_expr(lhs, resolve)?;
            resolve_free_fn_calls_in_expr(rhs, resolve)?;
        }
        Stmt::While { condition, body } => {
            resolve_free_fn_calls_in_expr(condition, resolve)?;
            resolve_free_fn_calls_in_block(body, resolve)?;
        }
        Stmt::Loop { body } => resolve_free_fn_calls_in_block(body, resolve)?,
        Stmt::Expr { expr, .. } => resolve_free_fn_calls_in_expr(expr, resolve)?,
        Stmt::If(i) => resolve_free_fn_calls_in_if(i, resolve)?,
        Stmt::Return(Option::Some(e)) => resolve_free_fn_calls_in_expr(e, resolve)?,
        Stmt::For(f) => {
            if let Some(ty) = &mut f.var_ty {
                resolve_free_fn_calls_in_type(ty, resolve)?;
            }
            resolve_free_fn_calls_in_expr(&mut f.from, resolve)?;
            resolve_free_fn_calls_in_expr(&mut f.to, resolve)?;
            resolve_free_fn_calls_in_block(&mut f.body, resolve)?;
        }
        Stmt::Switch(sw) => {
            resolve_free_fn_calls_in_expr(&mut sw.selector, resolve)?;
            for arm in &mut sw.arms {
                resolve_free_fn_calls_in_block(&mut arm.body, resolve)?;
            }
        }
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
        } => {
            for expr in [src, src_offset, dest, dest_offset, size] {
                resolve_free_fn_calls_in_expr(expr, resolve)?;
            }
        }
        Stmt::Block(b) => resolve_free_fn_calls_in_block(b, resolve)?,
        _ => {}
    }
    Ok(())
}

fn resolve_free_fn_calls_in_if<F>(i: &mut StmtIf, resolve: &mut F) -> Result<(), String>
where
    F: FnMut(&str, &[GenericArg]) -> Result<String, String>,
{
    resolve_free_fn_calls_in_expr(&mut i.condition, resolve)?;
    resolve_free_fn_calls_in_block(&mut i.then_block, resolve)?;
    match &mut i.else_branch {
        Some(ElseBranch::Block(b)) => resolve_free_fn_calls_in_block(b, resolve)?,
        Some(ElseBranch::If(inner)) => resolve_free_fn_calls_in_if(inner, resolve)?,
        None => {}
    }
    Ok(())
}

fn ref_generic_arg(arg: &GenericArg, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    match arg {
        GenericArg::Type(ty) => ref_type(ty, t),
        GenericArg::Const(_) => None,
    }
}

fn ref_type(ty: &Type, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    match ty {
        Type::Struct { name, generic_args } => {
            if t.contains(name.as_str()) {
                return Some(UnresolvedTemplateRef {
                    template: name.to_string(),
                    member: None,
                    has_type_args: !generic_args.is_empty(),
                });
            }
            for arg in generic_args {
                if let Some(o) = ref_generic_arg(arg, t) {
                    return Some(o);
                }
            }
            None
        }
        Type::Array { elem, len } => ref_type(elem, t).or_else(|| ref_expr(len, t)),
        Type::RuntimeArray { elem } | Type::Atomic { elem } => ref_type(elem, t),
        Type::Ptr { elem, .. } => ref_type(elem, t),
        Type::Phantom { elem } => ref_type(elem, t),
        Type::AssocType { ty, .. } => ref_type(ty, t),
        Type::Scalar(_)
        | Type::Sampler
        | Type::SamplerComparison
        | Type::Texture { .. }
        | Type::TextureDepth { .. }
        | Type::TextureStorage { .. }
        | Type::Vector { .. }
        | Type::Matrix { .. }
        | Type::TypeParam { .. } => None,
    }
}

fn ref_expr(e: &Expr, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    match e {
        Expr::Lit(_) | Expr::Ident(_) => None,
        Expr::TypePath { ty, member } => {
            if t.contains(ty.as_str()) {
                return Some(UnresolvedTemplateRef {
                    template: ty.to_string(),
                    member: Some(member.to_string()),
                    has_type_args: false,
                });
            }
            None
        }
        Expr::Array { elems } => elems.iter().find_map(|x| ref_expr(x, t)),
        Expr::Paren(inner) | Expr::Reference(inner) => ref_expr(inner, t),
        Expr::Binary { lhs, rhs, .. } => ref_expr(lhs, t).or_else(|| ref_expr(rhs, t)),
        Expr::Unary { expr, .. } => ref_expr(expr, t),
        Expr::ArrayIndexing { lhs, index } => ref_expr(lhs, t).or_else(|| ref_expr(index, t)),
        Expr::Swizzle { lhs, params, .. } => ref_expr(lhs, t).or_else(|| {
            params
                .as_ref()
                .and_then(|args| args.iter().find_map(|a| ref_expr(a, t)))
        }),
        Expr::Cast { lhs, ty } => ref_expr(lhs, t).or_else(|| ref_type(ty, t)),
        Expr::FnCall { path, params } => {
            let direct = match path {
                FnPath::Ident { name, generic_args }
                    if generic_args.is_empty() && t.contains(name.as_str()) =>
                {
                    Some(UnresolvedTemplateRef {
                        template: name.clone(),
                        member: None,
                        has_type_args: false,
                    })
                }
                FnPath::TypeMethod {
                    ty,
                    method,
                    struct_args,
                    method_args,
                    ..
                } if t.contains(ty.as_str()) => Some(UnresolvedTemplateRef {
                    template: ty.clone(),
                    member: Some(method.clone()),
                    // Either segment's turbofish counts: the diagnostic
                    // should tell the user the call already carried one
                    // (a method-segment turbofish the runtime could not
                    // map is the same unresolved shape).
                    has_type_args: !struct_args.is_empty() || !method_args.is_empty(),
                }),
                _ => None,
            };
            direct
                .or_else(|| match path {
                    FnPath::Ident { generic_args, .. } => {
                        generic_args.iter().find_map(|ta| ref_generic_arg(ta, t))
                    }
                    FnPath::TypeMethod {
                        struct_args,
                        method_args,
                        ..
                    } => struct_args
                        .iter()
                        .chain(method_args.iter())
                        .find_map(|ta| ref_generic_arg(ta, t)),
                })
                .or_else(|| params.iter().find_map(|p| ref_expr(p, t)))
        }
        // Bare struct-constructor expressions (`Pair { a, b }`) are a
        // documented known limitation with let-annotation workarounds;
        // they are not flagged here. Their *field* expressions may still
        // contain flagged references.
        Expr::Struct { fields, .. } => fields.iter().find_map(|f| ref_expr(&f.expr, t)),
        Expr::FieldAccess { base, .. } => ref_expr(base, t),
        Expr::ZeroValueArray { elem_type, len } => {
            ref_type(elem_type, t).or_else(|| ref_expr(len, t))
        }
    }
}

fn ref_block(b: &Block, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    for s in &b.stmts {
        if let Some(o) = ref_stmt(s, t) {
            return Some(o);
        }
    }
    None
}

fn ref_stmt(s: &Stmt, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    match s {
        Stmt::Local(l) => {
            if let Some(ty) = &l.ty
                && let Some(o) = ref_type(ty, t)
            {
                return Some(o);
            }
            if let Some(init) = &l.init {
                return ref_expr(init, t);
            }
            None
        }
        Stmt::Const(c) => ref_const(c, t),
        Stmt::Assignment { lhs, rhs } | Stmt::CompoundAssignment { lhs, rhs, .. } => {
            ref_expr(lhs, t).or_else(|| ref_expr(rhs, t))
        }
        Stmt::While { condition, body } => ref_expr(condition, t).or_else(|| ref_block(body, t)),
        Stmt::Loop { body } => ref_block(body, t),
        Stmt::Expr { expr, .. } => ref_expr(expr, t),
        Stmt::If(i) => ref_if(i, t),
        Stmt::Break | Stmt::Continue | Stmt::Discard => None,
        Stmt::Return(e) => e.as_ref().and_then(|e| ref_expr(e, t)),
        Stmt::For(f) => {
            if let Some(ty) = &f.var_ty
                && let Some(o) = ref_type(ty, t)
            {
                return Some(o);
            }
            ref_expr(&f.from, t)
                .or_else(|| ref_expr(&f.to, t))
                .or_else(|| ref_block(&f.body, t))
        }
        Stmt::Switch(sw) => {
            if let Some(o) = ref_expr(&sw.selector, t) {
                return Some(o);
            }
            for arm in &sw.arms {
                for sel in &arm.selectors {
                    if let CaseSelector::Expr(e) = sel
                        && let Some(o) = ref_expr(e, t)
                    {
                        return Some(o);
                    }
                }
                if let Some(o) = ref_block(&arm.body, t) {
                    return Some(o);
                }
            }
            None
        }
        Stmt::Block(b) => ref_block(b, t),
        Stmt::SlabCopy {
            src,
            src_offset,
            dest,
            dest_offset,
            size,
        } => ref_expr(src, t)
            .or_else(|| ref_expr(src_offset, t))
            .or_else(|| ref_expr(dest, t))
            .or_else(|| ref_expr(dest_offset, t))
            .or_else(|| ref_expr(size, t)),
        Stmt::Macro { .. } => None,
    }
}

fn ref_if(i: &StmtIf, t: &HashSet<String>) -> Option<UnresolvedTemplateRef> {
    ref_expr(&i.condition, t)
        .or_else(|| ref_block(&i.then_block, t))
        .or_else(|| {
            i.else_branch.as_ref().and_then(|eb| match eb {
                ElseBranch::Block(b) => ref_block(b, t),
                ElseBranch::If(inner) => ref_if(inner, t),
            })
        })
}

#[cfg(test)]
mod type_to_ident_parity_tests {
    use super::*;

    fn ident(t: &Type) -> String {
        type_to_ident(t)
    }

    /// Pins `type_to_ident`'s compound-type composition to the EXACT
    /// strings the macro crate's `mangle_type` emits; the
    /// `mangle_type_matches_ir_type_to_ident` test mirrors this list in
    /// `crates/wgsl-rs-macros`. Runtime instance names and macro-time
    /// instance names must be byte-identical so the provenance dedup
    /// (wgsl-rs#5) recognizes the same instantiation across the two
    /// sides — keep the two test lists in lockstep.
    #[test]
    fn type_to_ident_matches_mangle_type() {
        // Scalar spellings stay the WGSL names.
        assert_eq!(ident(&Type::Scalar(ScalarType::F32)), "f32");
        assert_eq!(
            ident(&Type::Vector {
                elements: 3,
                scalar_ty: Some(ScalarType::U32)
            }),
            "vec3u"
        );

        // Fixed-size arrays KEEP their length in the name: `[u32; 2]`
        // and `[u32; 4]` are distinct instantiations.
        assert_eq!(
            ident(&Type::Array {
                elem: Box::new(Type::Scalar(ScalarType::F32)),
                len: Expr::Lit(Lit::Int {
                    digits: "4".into(),
                    suffix: String::new()
                }),
            }),
            "array_f32_4",
        );
        assert_eq!(
            ident(&Type::Array {
                elem: Box::new(Type::Scalar(ScalarType::U32)),
                len: Expr::Ident("N".to_string()),
            }),
            "array_u32_N",
        );
        assert_ne!(
            ident(&Type::Array {
                elem: Box::new(Type::Scalar(ScalarType::U32)),
                len: Expr::Lit(Lit::Int {
                    digits: "2".into(),
                    suffix: String::new()
                }),
            }),
            ident(&Type::Array {
                elem: Box::new(Type::Scalar(ScalarType::U32)),
                len: Expr::Lit(Lit::Int {
                    digits: "4".into(),
                    suffix: String::new()
                }),
            }),
            "distinct array lengths must not collapse to one name",
        );

        // Runtime arrays and atomics match the macro-side composition.
        assert_eq!(
            ident(&Type::RuntimeArray {
                elem: Box::new(Type::Scalar(ScalarType::F32))
            }),
            "array_f32",
        );
        assert_eq!(
            ident(&Type::Atomic {
                elem: Box::new(Type::Scalar(ScalarType::I32))
            }),
            "atomic_i32",
        );

        // Pointers include their address space.
        assert_eq!(
            ident(&Type::Ptr {
                address_space: AddressSpace::Function,
                elem: Box::new(Type::Scalar(ScalarType::F32)),
            }),
            "ptr_function_f32",
        );
        assert_eq!(
            ident(&Type::Ptr {
                address_space: AddressSpace::Private,
                elem: Box::new(Type::Scalar(ScalarType::F32)),
            }),
            "ptr_private_f32",
        );

        // Texture kinds are spelled `tex_<kind>`, not collapsed.
        assert_eq!(
            ident(&Type::Texture {
                kind: TextureKind::Texture2D,
                sampled_type: ScalarType::F32,
            }),
            "tex_2d",
        );
        assert_eq!(
            ident(&Type::Texture {
                kind: TextureKind::TextureCubeArray,
                sampled_type: ScalarType::I32,
            }),
            "tex_cube_array",
        );
        assert_eq!(
            ident(&Type::TextureDepth {
                kind: TextureDepthKind::Depth2D
            }),
            "tex_depth_2d",
        );
        assert_eq!(
            ident(&Type::TextureDepth {
                kind: TextureDepthKind::DepthMultisampled2D,
            }),
            "tex_depth_multisampled_2d",
        );

        // Storage textures include kind, texel format, and access mode
        // (the kind component's underscores escape, as everywhere else).
        assert_eq!(
            ident(&Type::TextureStorage {
                kind: TextureStorageKind::Storage2D,
                format: TexelFormat::Rgba8unorm,
                access: StorageTextureAccess::Write,
            }),
            "_2tex_storage_2d_rgba8unorm_write",
        );
        assert_eq!(
            ident(&Type::TextureStorage {
                kind: TextureStorageKind::Storage3D,
                format: TexelFormat::R32uint,
                access: StorageTextureAccess::ReadWrite,
            }),
            "_2tex_storage_3d_r32uint__1read_write",
        );
    }
}

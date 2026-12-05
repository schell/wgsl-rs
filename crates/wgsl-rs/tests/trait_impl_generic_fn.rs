//! Tests that generics can be used on functions inside impl blocks, with
//! the crabslab slab-read/write pattern driven through a `Stmt::Macro`
//! extension.
//!
//! The hope is that after lifting the restriction on generics on functions
//! in impl blocks, crates like `crabslab` can write impls for bind-group
//! structs, allowing them to be used in generic contexts for reading and
//! writing arbitrary values from/to a slab. Due to the way wgsl-rs treats
//! generics as templates and the way functions with resource packs get
//! those packs _removed_ from function arguments, those functions are
//! stamped out and specialized, essentially allowing the
//! `unrestricted_pointer_parameters` flow without wgpu support for it.
//!
//! This file is self-contained: instead of depending on `crabslab` (which
//! must remain out of `wgsl-rs`'s dependency tree), it reproduces the
//! shape with a mock `SlabItem` trait, a mock `slab_read!`/`slab_write!`
//! pair, and a `WgslExtension` that lowers the statement macros to word
//! copies against the pack's mangled storage global. `crabslab` proves the
//! full product in its own repo.
//!
//! The mock uses a plain companion struct for the operations (trait impls
//! and inherent impls over pack types are rejected at parse: "resource-pack
//! types do not have WGSL names"), whose methods take pack params like
//! crabslab's do.

use wgsl_rs::{WgslExtension, ir, std::*, wgsl};

/// The mock's CPU-side `SlabItem` impls live outside the `#[wgsl]` mod (the
/// WGSL side of a trait impl would render their method bodies, which are
/// full of CPU-only Rust). The trait declaration stays in the mod so the
/// generic bounds resolve without a WGSL import edge.
impl shader::SlabItem for u32 {
    fn slab_read(slab: &[u32], index: u32) -> u32 {
        slab[index as usize]
    }
    fn slab_write(slab: &mut [u32], index: u32, value: &u32) {
        slab[index as usize] = *value;
    }
}

impl shader::SlabItem for Vec4f {
    fn slab_read(slab: &[u32], index: u32) -> Self {
        vec4f(
            f32::from_bits(slab[index as usize]),
            f32::from_bits(slab[(index + 1) as usize]),
            f32::from_bits(slab[(index + 2) as usize]),
            f32::from_bits(slab[(index + 3) as usize]),
        )
    }
    fn slab_write(slab: &mut [u32], index: u32, value: &Self) {
        slab[index as usize] = value.x.to_bits();
        slab[(index + 1) as usize] = value.y.to_bits();
        slab[(index + 2) as usize] = value.z.to_bits();
        slab[(index + 3) as usize] = value.w.to_bits();
    }
}

/// CPU-side expansion of `slab_read!`.
///
/// On the GPU (inside `#[wgsl]`) the `MockSlabExt` extension lowers the
/// `Stmt::Macro` to word copies against the pack's mangled storage global;
/// on the CPU the slab is plain `u32` words behind the pack's lock.
macro_rules! slab_read {
    ($ty:ty, $pack:expr, $index:expr, $out:ident) => {
        $out = <$ty as SlabItem>::slab_read(&$pack.slab.get().data, $index);
    };
}

/// CPU-side expansion of `slab_write!` (mirrors `slab_read!`).
macro_rules! slab_write {
    ($ty:ty, $pack:expr, $index:expr, $value:ident) => {
        <$ty as SlabItem>::slab_write(&mut $pack.slab.get_mut().data, $index, &$value);
    };
}

/// The WGSL-side spellings of a `vec4`'s components, indexed by word.
const COMPONENTS: [&str; 4] = ["x", "y", "z", "w"];

#[wgsl(crate_path = wgsl_rs, extensions = [super::MockSlabExt])]
pub mod shader {
    use wgsl_rs::std::*;

    /// CPU-side only: how a value reads from / writes to the `u32` words
    /// of the slab. WGSL never sees this trait (bounds are stripped from
    /// WGSL and the trait definition itself passes through as a Rust-only
    /// item).
    #[wgsl_ignore]
    pub trait SlabItem {
        fn slab_read(slab: &[u32], index: u32) -> Self;
        fn slab_write(slab: &mut [u32], index: u32, value: &Self);
    }

    /// The live crabslab pattern: a generic handle with a phantom marker.
    pub struct Id<T> {
        pub index: u32,
        _marker: PhantomData<T>,
    }

    impl<T> Id<T> {
        pub const fn new(index: u32) -> Self {
            Id::<T> {
                index,
                _marker: PhantomData,
            }
        }
    }

    pub struct MyBindGroup {
        #[storage(group(0), binding(0), read_write)]
        pub slab: Storage<RuntimeArray<u32>>,
    }

    /// A plain companion type for slab operations: trait impls and
    /// inherent impls over pack types are rejected at parse ("resource-pack
    /// types do not have WGSL names"), while methods on ordinary structs
    /// that take pack params are supported.
    #[allow(dead_code)]
    pub struct SlabOps {
        pub unused: f32,
    }

    impl SlabOps {
        pub fn read<T: SlabItem>(data: &MyBindGroup, id: Id<T>) -> T {
            // An initialized-by-assignment immutable local: WGSL renders
            // uninitialized `let` as `var` (valid; `let` needs an
            // initializer), and Rust allows deferred initialization.
            let output: T;
            slab_read!(T, data, id.index, output);
            output
        }
        pub fn write<T: SlabItem>(data: &MyBindGroup, id: Id<T>, value: T) {
            slab_write!(T, data, id.index, value);
        }
    }

    #[vertex]
    pub fn vertex(#[builtin(vertex_index)] vertex_index: u32, my_bg: &MyBindGroup) -> Vec4f {
        let id = Id::<Vec4f>::new(vertex_index);
        SlabOps::read::<Vec4f>(my_bg, id)
    }

    #[compute]
    #[workgroup_size(1)]
    pub fn write_at(my_bg: &MyBindGroup) {
        let id = Id::<u32>::new(4u32);
        SlabOps::write::<u32>(my_bg, id, 99u32);
    }
}

/// Returns the mangled name of the module's single storage field `slab`.
///
/// Resource-pack fields lower to `pack__field` WGSL globals, so the mock
/// extension finds the global by suffix instead of carrying the pack name.
fn find_slab_global(module: &ir::Module) -> String {
    for item in &module.items {
        if let ir::Item::Storage(storage) = item {
            if let Some((_, field)) = storage.name.rsplit_once("__") {
                if field == "slab" {
                    return storage.name.clone();
                }
            }
        }
    }
    panic!("mock slab extension found no storage field named `slab`");
}

/// Builds a dotted path expression like `id.index`.
fn dotted_expr(path: &str) -> ir::Expr {
    let mut segments = path.split('.');
    let mut expr = ir::Expr::Ident(
        segments
            .next()
            .expect("dot path is never empty")
            .to_string(),
    );
    for segment in segments {
        expr = ir::Expr::FieldAccess {
            base: Box::new(expr),
            field: segment.to_string(),
        };
    }
    expr
}

/// Builds a `u32`-suffixed integer literal expression.
fn u32_literal(value: u32) -> ir::Expr {
    ir::Expr::Lit(ir::Lit::Int {
        digits: value.to_string(),
        suffix: "u32".to_string(),
    })
}

/// Adds `offset` to `base`, or returns `base` unchanged when adding zero.
fn offset_index(base: ir::Expr, offset: u32) -> ir::Expr {
    if offset == 0 {
        base
    } else {
        ir::Expr::Binary {
            lhs: Box::new(base),
            op: ir::BinOp::Add,
            rhs: Box::new(u32_literal(offset)),
        }
    }
}

/// Builds `out.x`-style component access on `out`.
fn component(out: &str, word: usize) -> ir::Expr {
    ir::Expr::Swizzle {
        lhs: Box::new(ir::Expr::Ident(out.to_string())),
        swizzle: COMPONENTS[word].to_string(),
        params: None,
    }
}

/// Builds a `bitcast<T>(expr)` call via the builtin function table.
fn bitcast(path: &str, expr: ir::Expr) -> ir::Expr {
    ir::Expr::FnCall {
        path: ir::FnPath::Ident {
            name: path.to_string(),
            type_args: Vec::new(),
        },
        params: vec![expr],
    }
}

/// Word count of the mock's supported slab item spellings.
///
/// The macro args arrive post-substitution with the concrete type spelling.
fn word_count(ty: &str) -> usize {
    match ty {
        "u32" => 1,
        "Vec4u" | "vec4u" | "Vec4f" | "vec4f" => 4,
        other => {
            panic!("mock slab_read!/slab_write! support `u32`, `vec4u`, and `vec4f`; got `{other}`")
        }
    }
}

/// Wraps a read word in a bitcast when the value type is `vec4f`.
fn read_word(ty: &str, word: ir::Expr) -> ir::Expr {
    match ty {
        "Vec4f" | "vec4f" => bitcast("bitcast_f32", word),
        _ => word,
    }
}

/// Wraps a written word in a bitcast when the value type is `vec4f`.
fn write_word(ty: &str, word: ir::Expr) -> ir::Expr {
    match ty {
        "Vec4f" | "vec4f" => bitcast("bitcast_u32", word),
        _ => word,
    }
}

/// Lowers one `slab_read!`/`slab_write!` `Stmt::Macro`.
///
/// Args: `(type, pack access, index path, value/output ident)`. The pack
/// access arg is CPU-only; the mock ignores it and indexes the pack's
/// mangled storage global directly.
fn lower_macro_stmt(name: &str, args: &str, slab_global: &str) -> Vec<ir::Stmt> {
    let parts: Vec<&str> = args.split(',').map(str::trim).collect();
    assert_eq!(
        parts.len(),
        4,
        "mock slab macros take `(type, pack, index, value)`, got: {args:?}"
    );
    let ty = parts[0];
    let index = dotted_expr(parts[2]);
    let value = parts[3];
    let words = word_count(ty);
    let read = name == "slab_read";
    (0..words)
        .map(|word| {
            let indexed = ir::Expr::ArrayIndexing {
                lhs: Box::new(ir::Expr::Ident(slab_global.to_string())),
                index: Box::new(offset_index(index.clone(), word as u32)),
            };
            let lhs = if read {
                if words == 1 {
                    ir::Expr::Ident(value.to_string())
                } else {
                    component(value, word)
                }
            } else {
                indexed.clone()
            };
            let rhs = if read {
                read_word(ty, indexed)
            } else if words == 1 {
                ir::Expr::Ident(value.to_string())
            } else {
                write_word(ty, component(value, word))
            };
            ir::Stmt::Assignment { lhs, rhs }
        })
        .collect()
}

/// Walks a block, lowering claimed statement macros in place (recursing
/// through nested blocks for good measure).
fn lower_in_block(block: &mut ir::Block, slab_global: &str) {
    let mut i = 0;
    while i < block.stmts.len() {
        let lowered: Option<Vec<ir::Stmt>> = if let ir::Stmt::Macro { name, args } = &block.stmts[i]
        {
            if name == "slab_read" || name == "slab_write" {
                Some(lower_macro_stmt(name, args, slab_global))
            } else {
                panic!("mock extension does not lower `{name}!`");
            }
        } else {
            None
        };
        match lowered {
            Some(stmts) => {
                let added = stmts.len();
                block.stmts.splice(i..i + 1, stmts);
                i += added;
            }
            None => {
                match &mut block.stmts[i] {
                    ir::Stmt::If(if_stmt) => {
                        lower_in_block(&mut if_stmt.then_block, slab_global);
                        if let Some(ir::ElseBranch::Block(else_block)) = &mut if_stmt.else_branch {
                            lower_in_block(else_block, slab_global);
                        }
                    }
                    ir::Stmt::While { body, .. } => lower_in_block(body, slab_global),
                    ir::Stmt::Loop { body, .. } => lower_in_block(body, slab_global),
                    ir::Stmt::For(for_stmt) => lower_in_block(&mut for_stmt.body, slab_global),
                    ir::Stmt::Block(block_stmt) => lower_in_block(block_stmt, slab_global),
                    ir::Stmt::Switch(switch_stmt) => {
                        for arm in &mut switch_stmt.arms {
                            lower_in_block(&mut arm.body, slab_global);
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
    }
}

/// The mock `WgslExtension`: lowers `slab_read!`/`slab_write!` statements
/// to word copies against the pack's mangled storage global.
pub struct MockSlabExt;

impl WgslExtension for MockSlabExt {
    const MACROS: &'static [&'static str] = &["slab_read", "slab_write"];

    fn modify_ir(module: &mut ir::Module) {
        let slab_global = find_slab_global(module);
        for item in &mut module.items {
            match item {
                ir::Item::Fn(function) => lower_in_block(&mut function.block, &slab_global),
                ir::Item::Impl(impl_block) => {
                    for impl_item in &mut impl_block.items {
                        if let ir::ImplItem::Fn(function) = impl_item {
                            lower_in_block(&mut function.block, &slab_global);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

#[test]
fn polymorphic() {
    // CPU world: populate the slab words for vec4f(1., 2., 3., 4.) at index
    // 0 and a scalar word at index 4, then exercise the generic methods in
    // both directions.
    let initial = vec4f(1.0, 2.0, 3.0, 4.0);
    let mut slab = RuntimeArray::new();
    for value in [
        initial.x.to_bits(),
        initial.y.to_bits(),
        initial.z.to_bits(),
        initial.w.to_bits(),
        55u32,
    ] {
        slab.push(value);
    }
    let bind_group = shader::MyBindGroup {
        slab: Storage::new(slab),
    };

    let read: Vec4f = shader::SlabOps::read::<Vec4f>(&bind_group, shader::Id::<Vec4f>::new(0u32));
    assert_eq!(read, vec4f(1.0, 2.0, 3.0, 4.0));

    shader::SlabOps::write::<u32>(&bind_group, shader::Id::<u32>::new(4u32), 99u32);
    assert_eq!(bind_group.slab.get()[4usize], 99u32);

    assert_eq!(shader::vertex(0u32, &bind_group), vec4f(1.0, 2.0, 3.0, 4.0));

    // WGSL world: the generic methods monomorphize into specializations
    // that read/write the pack's mangled storage global directly, with no
    // pack params and no un-mangled type params.
    let source = shader::WGSL_SOURCE.wgsl_source().unwrap();
    assert!(
        source.contains("fn SlabOps_read_vec4f(id: Id_vec4f) -> vec4f"),
        "expected the mangled read specialization, got:\n{source}"
    );
    assert!(
        source.contains("fn SlabOps_write_u32(id: Id_u32, value: u32)"),
        "expected the mangled write specialization, got:\n{source}"
    );
    assert!(
        source.contains("bitcast<f32>(mybindgroup__slab[(id.index + 3u)])"),
        "expected the vec4f read to bitcast the slab's u32 words, got:\n{source}"
    );
    assert!(
        source.contains("mybindgroup__slab[id.index] = value;"),
        "expected the u32 write to store a word, got:\n{source}"
    );
    assert!(
        source.contains("var<storage, read_write> mybindgroup__slab: array<u32>"),
        "expected the pack's storage field to lower to a global, got:\n{source}"
    );
    assert!(
        source.contains("SlabOps_read_vec4f(id)") && source.contains("SlabOps_write_u32(id, 99u)"),
        "expected entry-point call sites with the pack arg removed:\n{source}"
    );
    assert!(
        !source.contains("my_bg"),
        "pack params must not reach WGSL, got:\n{source}"
    );
    assert!(
        !source.contains("Id<") && !source.contains("__TP"),
        "un-instantiated type params must not reach WGSL, got:\n{source}"
    );
}

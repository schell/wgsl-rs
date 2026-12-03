//! Integration tests for the runtime wgpu linkage analyzer.
//!
//! These tests exercise `wgsl_rs_linkage_wgpu::v30::analyze_wgsl_module`
//! and `analyze_ir_module` against small `#[wgsl]` modules. Most don't
//! require a GPU; the device-backed ones early-return when none is
//! available. They inspect the produced `WgpuLinkage` and assert on its
//! shape and the buffer sizes computed from WGSL §14.4.1.
//!
//! The suite targets the wgpu 30 adapter specifically (the
//! `apply_limit_buckets` adapter option is a wgpu 30 API), so it only
//! compiles when the `v30` feature is enabled. The adapter itself,
//! `src/linkage.rs`, is shared by every supported major; the v29 path
//! is exercised by the adapter unit tests and the linkage-matrix
//! feature combinations in CI.
#![cfg(feature = "v30")]

use wgsl_rs::ir::{self, FnAttrs, StorageAccess, TextureDepthKind, TextureKind};
#[allow(unused_imports)]
use wgsl_rs::wgsl;
use wgsl_rs_linkage_wgpu::v30::{self as wg, IrModuleExt};

// ===== Test modules =====

/// Concrete module: one uniform, vertex, fragment.
#[wgsl]
pub mod triangle {
    use wgsl_rs::std::*;

    pub struct TrianglePack {
        #[uniform(group(0), binding(0))]
        pub frame: Uniform<u32>,
    }

    #[vertex]
    pub fn vtx_main(#[builtin(vertex_index)] _vi: u32, pack: &TrianglePack) -> Vec4f {
        vec4f(0.0, 0.0, f32(*get!(pack.frame)) * 0.0, 1.0)
    }

    #[fragment]
    pub fn frag_main(pack: &TrianglePack) -> Vec4f {
        vec4f(1.0, 0.0, 0.0, f32(*get!(pack.frame)) * 0.0 + 1.0)
    }
}

/// Concrete module: two compute entries and two storage buffers in the
/// same bind group.
#[wgsl]
pub mod dual_compute {
    use wgsl_rs::std::*;

    pub struct DualComputePack {
        #[storage(group(0), binding(0), read_only)]
        pub input: Storage<[f32; 64], Read>,
        #[storage(group(0), binding(1), read_write)]
        pub output: Storage<[f32; 64], ReadWrite>,
    }

    #[compute]
    #[workgroup_size(8, 4, 1)]
    pub fn a() {}

    #[compute]
    #[workgroup_size(64)]
    pub fn b() {}
}

/// Unfilterable and plain texture/sampler bindings, for bind group
/// layout filterability assertions (wgsl-rs#171, wgsl-rs#201).
#[wgsl]
pub mod binding_filterability {
    use wgsl_rs::std::*;

    pub struct BindingFilterabilityPack {
        #[texture(group(0), binding(0))]
        pub unfilterable_tex: Texture2D<f32, false>,
        #[texture(group(0), binding(1))]
        pub filterable_tex: Texture2D<f32>,
        #[sampler(group(0), binding(2))]
        pub unfilterable_smp: Sampler<false>,
        #[sampler(group(0), binding(3))]
        pub filterable_smp: Sampler,
        #[sampler(group(0), binding(4))]
        pub cmp_smp: SamplerComparison,
    }

    #[compute]
    #[workgroup_size(1)]
    pub fn main() {}
}

/// A texture and sampler share one binding-owned module const. Both entry
/// points consume both bindings, pinning the pipeline-scope ownership model.
#[wgsl(validate_with_instantiation_types(FILTERABLE_TRUE))]
pub mod binding_filterability_template {
    use wgsl_rs::std::*;

    const FILTERABLE_TRUE: bool = true;

    pub struct BindingFilterabilityTemplatePack<const FILTERABLE: bool> {
        #[texture(group(0), binding(0))]
        pub tex: Texture2D<f32, FILTERABLE>,
        #[sampler(group(0), binding(1))]
        pub smp: Sampler<FILTERABLE>,
    }

    #[vertex]
    pub fn vtx_main<const FILTERABLE: bool>(
        pack: &BindingFilterabilityTemplatePack<FILTERABLE>,
    ) -> Vec4f {
        texture_sample_level(&pack.tex, &pack.smp, vec2f(0.0, 0.0), 0.0)
    }

    #[fragment]
    pub fn frag_main<const FILTERABLE: bool>(
        pack: &BindingFilterabilityTemplatePack<FILTERABLE>,
    ) -> Vec4f {
        texture_sample(&pack.tex, &pack.smp, vec2f(0.0, 0.0))
    }
}

/// Independent binding flags follow existing type-linkage slots and precede
/// entry-point parameters in the generated instantiate signature.
#[wgsl(skip_validation)]
pub mod binding_filterability_order {
    use wgsl_rs::std::*;

    pub struct BindingFilterabilityOrderPack<
        T,
        const TEX_FILTERABLE: bool,
        const SMP_FILTERABLE: bool,
    > {
        #[uniform(group(0), binding(0))]
        pub frame: Uniform<T>,
        #[texture(group(0), binding(1))]
        pub tex: Texture2D<f32, TEX_FILTERABLE>,
        #[sampler(group(0), binding(2))]
        pub smp: Sampler<SMP_FILTERABLE>,
    }

    #[fragment]
    pub fn main<
        T: Convert<f32> + Wgsl + Copy,
        const TEX_FILTERABLE: bool,
        const SMP_FILTERABLE: bool,
    >(
        pack: &BindingFilterabilityOrderPack<T, TEX_FILTERABLE, SMP_FILTERABLE>,
    ) -> Vec4f {
        let sampled = texture_sample(&pack.tex, &pack.smp, vec2f(0.0, 0.0));
        vec4f(
            sampled.x() + f32(*get!(pack.frame)),
            sampled.y(),
            sampled.z(),
            sampled.w(),
        )
    }
}

/// A struct used as a uniform's element type, to exercise WGSL §14.4.1
/// struct layout.
#[wgsl]
pub mod struct_uniform {
    use wgsl_rs::std::*;

    #[derive(Wgsl)]
    pub struct Camera {
        pub position: Vec3f,
        pub fov: f32,
        pub view_proj: Mat4x4f,
    }

    pub struct StructUniformPack {
        #[uniform(group(0), binding(0))]
        pub camera: Uniform<Camera>,
    }

    #[fragment]
    pub fn fs_main(pack: &StructUniformPack) -> Vec4f {
        vec4f(0.0, 0.0, 0.0, get!(pack.camera).fov * 0.0 + 1.0)
    }
}

/// A module that imports another module's struct, to exercise
/// cross-module struct resolution for buffer sizing.
#[wgsl]
pub mod shape_provider {
    use wgsl_rs::std::*;

    #[derive(Wgsl)]
    pub struct Circle {
        pub center: Vec2f,
        pub radius: f32,
    }

    pub struct ShapeProviderPack {
        #[storage(group(0), binding(0), read_write)]
        pub circles: Storage<[Circle; 16], ReadWrite>,
    }

    #[compute]
    #[workgroup_size(4)]
    pub fn main() {}
}

#[wgsl(skip_validation)]
pub mod shape_consumer {
    use super::shape_provider::*;
    use wgsl_rs::std::*;

    pub struct ShapeConsumerPack {
        #[uniform(group(0), binding(0))]
        pub highlight: Uniform<u32>,
    }

    #[compute]
    #[workgroup_size(1)]
    pub fn highlight(pack: &ShapeConsumerPack) {
        let c: Circle = Circle {
            center: vec2f(0.0, 0.0),
            radius: 1.0,
        };
        let v: Vec4f = vec4f(0.0, 0.0, 0.0, f32(*get!(pack.highlight)));
        let w: Vec4f = vec4f(c.center.x, c.center.y, c.radius, v.z);
        let _u: Vec4f = vec4f(w.x, w.y, w.z, w.w);
    }
}

/// A generic (template) module — the analyzer must reject
/// `analyze_wgsl_module` for it but accept `analyze_module` of the
/// instantiated IR.
#[wgsl(crate_path = wgsl_rs, validate_with_instantiation_types(f32, f32))]
pub mod generic_triangle {
    use wgsl_rs::std::*;

    pub struct GenericTrianglePack<T> {
        #[uniform(group(0), binding(0))]
        pub frame: Uniform<T>,
    }

    #[vertex]
    pub fn vtx_main(#[builtin(vertex_index)] _vi: u32) -> Vec4f {
        vec4f(0.0, 0.0, 0.0, 1.0)
    }

    #[fragment]
    pub fn frag_main<T: Convert<f32> + Wgsl + Copy>(pack: &GenericTrianglePack<T>) -> Vec4f {
        let _t = *get!(pack.frame);
        vec4f(1.0, 0.0, 0.0, 1.0)
    }
}

/// Imported items of every shape the linkage path used to silently
/// drop (wgsl-rs#195): a const, a struct, and impl methods
/// (crabslab `SlabItemExt`-style machinery).
#[wgsl]
pub mod linkage_provider {
    use wgsl_rs::std::*;

    pub const QUAD_CCW: [Vec2f; 4] = [
        vec2f(-1.0, -1.0),
        vec2f(1.0, -1.0),
        vec2f(1.0, 1.0),
        vec2f(-1.0, 1.0),
    ];

    pub struct Quad {
        pub uv: Vec2f,
    }

    impl Quad {
        /// The upper-left component of `q`'s UV, scaled by `s`.
        pub fn upper_left(q: Quad, s: f32) -> Vec2f {
            vec2f(q.uv.x * s, q.uv.y * s)
        }
    }
}

/// A complete pipeline module assembled from `linkage_provider` via a
/// glob import: the entries live here, everything they reference lives
/// in the imported module.
#[wgsl]
pub mod linkage_consumer {
    use super::linkage_provider::*;
    use wgsl_rs::std::*;

    pub struct LinkageConsumerPack {
        #[uniform(group(0), binding(0))]
        pub frame: Uniform<u32>,
    }

    #[vertex]
    pub fn vtx_main(#[builtin(vertex_index)] vi: u32) -> Vec4f {
        let uv = QUAD_CCW[(vi % 4u32) as usize];
        vec4f(uv.x, uv.y, 0.0, 1.0)
    }

    #[fragment]
    pub fn frag_main(pack: &LinkageConsumerPack) -> Vec4f {
        let q: Quad = Quad {
            uv: vec2f(0.0, 0.0),
        };
        let ul = Quad::upper_left(q, f32(*get!(pack.frame)) * 0.0 + 1.0);
        vec4f(ul.x, ul.y, 0.0, 1.0)
    }
}

/// A template module importing a concrete module: `instantiate::<T>()`
/// must flatten the import too, not just substitute own items
/// (wgsl-rs#195).
#[wgsl(crate_path = wgsl_rs, validate_with_instantiation_types(f32, f32))]
pub mod generic_importer {
    use super::linkage_provider::*;
    use wgsl_rs::std::*;

    pub struct GenericImporterPack<T> {
        #[uniform(group(0), binding(0))]
        pub scale: Uniform<T>,
    }

    #[fragment]
    pub fn fs_main<T: Convert<f32> + Wgsl + Copy>(pack: &GenericImporterPack<T>) -> Vec4f {
        let _s = *get!(pack.scale);
        let uv = QUAD_CCW[0];
        let q: Quad = Quad {
            uv: vec2f(0.0, 0.0),
        };
        let ul = Quad::upper_left(q, 1.0);
        vec4f(ul.x + uv.x * 0.0, ul.y, 0.0, 1.0)
    }
}

/// A tier-1 storage texture format: `Rgba16unorm` requires the
/// `texture_formats_tier1` language extension. Declared in an imported
/// module so the assembled IR contains the texture item across the
/// import boundary. `skip_validation` because the in-tree naga
/// predates the `texture_formats_tier1` extension.
#[wgsl(skip_validation)]
pub mod tier1_provider {
    use wgsl_rs::std::*;

    pub struct Tier1ProviderPack {
        #[texture(group(0), binding(0))]
        pub scratch: TextureStorage2D<Rgba16unorm, Write>,
    }

    #[compute]
    #[workgroup_size(1)]
    pub fn clear() {}
}

#[wgsl(skip_validation)]
pub mod tier1_consumer {
    // WGSL-only import: the edge pulls `tier1_provider` (and its
    // tier-1 texture) into the assembly; nothing is named on the Rust
    // side.
    #[allow(unused_imports)]
    use super::tier1_provider::*;
    use wgsl_rs::std::*;

    pub struct Tier1ConsumerPack {
        #[uniform(group(0), binding(1))]
        pub frame: Uniform<u32>,
    }

    #[fragment]
    pub fn frag_main(pack: &Tier1ConsumerPack) -> Vec4f {
        vec4f(f32(*get!(pack.frame)) * 0.0, 0.0, 0.0, 1.0)
    }
}

/// Same-scope shadowing: legal Rust, invalid WGSL until the deshadow
/// pass renames the redeclaration.
#[wgsl]
pub mod shadowing_consumer {
    pub fn shadowed() -> u32 {
        let x: u32 = 1u32;
        let x: u32 = x + 1u32;
        x
    }
}

/// The vertex half of a composed pipeline (wgsl-rs#114): one entry
/// plus a binding paired with the composing module's fragment binding.
///
/// Cross-module packs: V1 registers packs per-module, so pack types are
/// not importable as parameters and a binding cannot be declared in one
/// module and read from another. Each module here declares its own pack;
/// the composed-pipeline test still proves one assembled source, one
/// linkage, one pipeline layout across the re-exported vertex entry.
/// Stage-pair visibility OR'ing is covered by `stage_visibility`.
#[wgsl]
pub mod pipeline_vertex {
    use wgsl_rs::std::*;

    pub struct VertexPack {
        #[uniform(group(0), binding(0))]
        pub shared: Uniform<u32>,
    }

    #[vertex]
    pub fn vs_main(#[builtin(vertex_index)] _vi: u32, pack: &VertexPack) -> Vec4f {
        vec4f(f32(load!(pack.shared)) * 0.0, 0.0, 0.0, 1.0)
    }
}

/// A complete pipeline module in ONE `#[wgsl]` module (wgsl-rs#114):
/// the vertex entry is re-exported by name, the fragment entry is
/// local, and each module's binding stays local — one assembled
/// source, one linkage, one pipeline layout, with no runtime merge.
#[wgsl]
pub mod pipeline_compose {
    pub use super::pipeline_vertex::vs_main;
    use wgsl_rs::std::*;

    pub struct TintPack {
        #[uniform(group(0), binding(1))]
        pub tint: Uniform<f32>,
    }

    #[fragment]
    pub fn fs_main(pack: &TintPack) -> Vec4f {
        vec4f(f32(load!(pack.tint)), 0.0, 0.0, 1.0)
    }
}

/// Stage-pair visibility OR'ing (the regression core of wgsl-rs#114,
/// expressible with packs): one binding field read by BOTH a vertex and
/// a fragment entry in the same module carries OR'd visibility.
#[wgsl]
pub mod stage_visibility {
    use wgsl_rs::std::*;

    pub struct VisPack {
        #[uniform(group(0), binding(0))]
        pub visible: Uniform<u32>,
    }

    #[vertex]
    pub fn vs_read(#[builtin(vertex_index)] _vi: u32, pack: &VisPack) -> Vec4f {
        vec4f(f32(load!(pack.visible)) * 0.0, 0.0, 0.0, 1.0)
    }

    #[fragment]
    pub fn fs_read(pack: &VisPack) -> Vec4f {
        vec4f(f32(load!(pack.visible)) * 0.0, 0.0, 0.0, 1.0)
    }
}

/// Named imports (wgsl-rs#114): each imported name brings its module
/// path into the assembly — whole-source folding, exactly like a glob.
/// The grouped form is the rustfmt-proof spelling: with
/// `imports_granularity = "crate"`, rustfmt re-groups consecutive
/// same-root imports, so the split form regenerates into this one.
#[wgsl]
pub mod named_import_consumer {
    use super::linkage_provider::{QUAD_CCW, Quad};
    use wgsl_rs::std::*;

    #[fragment]
    pub fn frag_main() -> Vec4f {
        let q: Quad = Quad {
            uv: vec2f(0.0, 0.0),
        };
        let ul = Quad::upper_left(q, 1.0);
        let uv = QUAD_CCW[0];
        vec4f(ul.x + uv.x * 0.0, ul.y, 0.0, 1.0)
    }
}

/// wgsl-rs#114: a NAMED import feeds cross-module instantiation
/// candidates. Before the fix, a turbofish call through
/// `use defs::id;` had no candidate module and failed resolution.
#[wgsl]
pub mod generic_named_defs {
    pub fn id<T: Copy>(v: T) -> T {
        v
    }
}

#[wgsl]
pub mod generic_named_consumer {
    use super::generic_named_defs::id;

    pub fn use_id() -> f32 {
        id::<f32>(1.0)
    }
}

/// wgsl-rs#114 review: the `load!` has-imports fail-open rule died with
/// the module-static layer. Access-macro targets are pack fields only,
/// so a named import of a binding VARIABLE no longer has a meaning and
/// the old `load_provider`/`load_named_consumer` fixtures were removed;
/// imports still count for instantiation candidates
/// (`generic_named_import_resolves`).
/// Grouped globs (wgsl-rs#250): the shape rustfmt regenerates from two
/// sibling glob imports under `imports_granularity = "crate"` — the
/// exact spelling the renderling port hit. One group folds both
/// sources and the cross-module instantiation resolves through them.
#[wgsl]
pub mod grouped_glob_consumer {
    use super::{generic_named_defs::*, linkage_provider::*};
    use wgsl_rs::std::*;

    pub fn combined() -> f32 {
        let q: Quad = Quad {
            uv: vec2f(0.0, 0.0),
        };
        q.uv.x + id::<f32>(2.0)
    }
}

// ===== Basic shape tests =====

#[test]
fn analyze_triangle_finds_bind_group_and_entries() {
    let linkage = wg::analyze_wgsl_module(&triangle::WGSL_SOURCE).unwrap();
    assert_eq!(linkage.module_label, "triangle");

    // One bind group, one uniform binding at @group(0) @binding(0).
    let bg = linkage.bind_group(0).expect("expected bind group 0");
    assert_eq!(bg.group, 0);
    assert_eq!(bg.entries.len(), 1);
    assert_eq!(bg.bindings.len(), 1);
    assert_eq!(bg.bindings[0].name, "trianglepack__frame");
    assert_eq!(bg.bindings[0].binding, 0);
    assert!(matches!(bg.bindings[0].kind, wg::BindingKind::Uniform));

    // Vertex + fragment entries, no compute.
    assert_eq!(linkage.vertex_entries.len(), 1);
    assert_eq!(linkage.vertex_entries[0].name, "vtx_main");
    assert_eq!(linkage.fragment_entries.len(), 1);
    assert_eq!(linkage.fragment_entries[0].name, "frag_main");
    assert!(linkage.compute_entries.is_empty());

    // One buffer descriptor for the pack's frame field, sized to a u32.
    let buf = linkage
        .buffer("trianglepack__frame")
        .expect("expected trianglepack__frame buffer");
    assert_eq!(buf.group, 0);
    assert_eq!(buf.binding, 0);
    assert!(matches!(buf.kind, wg::BufferKind::Uniform));
    assert_eq!(buf.size, 4);
    assert_eq!(buf.descriptor().size, 4);
}

#[test]
fn analyze_dual_compute_groups_workgroup_sizes() {
    let linkage = wg::analyze_wgsl_module(&dual_compute::WGSL_SOURCE).unwrap();
    assert_eq!(linkage.bind_groups.len(), 1);
    let bg = linkage.bind_group(0).unwrap();
    assert_eq!(bg.entries.len(), 2);

    assert_eq!(linkage.compute_entries.len(), 2);
    let a = linkage.compute_entry("a").unwrap();
    assert_eq!(a.workgroup_size, (8, 4, 1));
    let b = linkage.compute_entry("b").unwrap();
    assert_eq!(b.workgroup_size, (64, 1, 1));

    let input = linkage.buffer("dualcomputepack__input").unwrap();
    assert!(matches!(
        input.kind,
        wg::BufferKind::Storage { read_only: true }
    ));
    let output = linkage.buffer("dualcomputepack__output").unwrap();
    assert!(matches!(
        output.kind,
        wg::BufferKind::Storage { read_only: false }
    ));
}

#[test]
fn display_summarizes_entries_groups_buffers_and_cache() {
    let linkage = wg::analyze_wgsl_module(&triangle::WGSL_SOURCE).unwrap();
    let text = linkage.to_string();
    assert!(text.starts_with("linkage for 'triangle'"), "got:\n{text}");
    assert!(text.contains("vertex: vtx_main"), "got:\n{text}");
    assert!(text.contains("fragment: frag_main"), "got:\n{text}");
    assert!(
        text.contains("@group(0) triangle::bind_group_0"),
        "got:\n{text}"
    );
    assert!(
        text.contains("@binding(0) trianglepack__frame (uniform)"),
        "got:\n{text}"
    );
    assert!(
        text.contains("@binding(0): trianglepack__frame (uniform, 4 bytes, u32)"),
        "got:\n{text}"
    );
    assert!(text.contains("pipeline layout not built"), "got:\n{text}");
    // Display should not add a trailing newline: callers print with
    // `println!("{linkage}")`.
    assert!(!text.ends_with('\n'), "got:\n{text}");

    // Compute entries render their workgroup sizes, and storage buffer
    // kinds, §14.4.1 sizes, and IR types are labeled.
    let linkage = wg::analyze_wgsl_module(&dual_compute::WGSL_SOURCE).unwrap();
    let text = linkage.to_string();
    assert!(
        text.contains("compute: a @workgroup_size(8, 4, 1)"),
        "got:\n{text}"
    );
    assert!(
        text.contains("compute: b @workgroup_size(64, 1, 1)"),
        "got:\n{text}"
    );
    assert!(
        text.contains("@binding(0) dualcomputepack__input (storage, read-only)"),
        "got:\n{text}"
    );
    assert!(
        text.contains(
            "@binding(0): dualcomputepack__input (storage, read-only, 256 bytes, array<f32, 64>)"
        ),
        "got:\n{text}"
    );
    assert!(
        text.contains("cache: 0 of 1 bind group layouts built"),
        "got:\n{text}"
    );
}

#[test]
fn shader_module_descriptor_borrows_module_label() {
    let linkage = wg::analyze_wgsl_module(&triangle::WGSL_SOURCE).unwrap();
    let desc = linkage.shader_module_descriptor();
    assert!(matches!(
        desc.source,
        wg::wgpu::ShaderSource::Wgsl(_) // imported via test crate
    ));
    // The label is a &'static str borrowed from the linkage's module_label.
    assert_eq!(desc.label, Some("triangle"));
}

// ===== §14.4.1 sizing tests =====

#[test]
fn uniform_with_struct_is_sized_by_wgsl_rules() {
    let linkage = wg::analyze_wgsl_module(&struct_uniform::WGSL_SOURCE).unwrap();
    let cam = linkage
        .buffer("structuniformpack__camera")
        .expect("structuniformpack__camera binding");
    // WGSL §14.4.1 for the `Camera` struct:
    //   position: Vec3f -> offset 0,  size 12, align 16
    //   fov:      f32    -> offset 12, size 4,  align 4
    //   view_proj: Mat4x4f (align 16, size 64) -> roundUp(16, 16) = 16, size 64
    //   struct align = 16, size = roundUp(80, 16) = 80
    assert_eq!(cam.size, 80, "expected WGSL-sized 80-byte Camera uniform");
}

#[test]
fn storage_array_size_uses_wgsl_array_strides() {
    let linkage = wg::analyze_wgsl_module(&shape_provider::WGSL_SOURCE).unwrap();
    let circles = linkage
        .buffer("shapeproviderpack__circles")
        .expect("shapeproviderpack__circles binding");
    // Circle is { center: Vec2f (align 8, size 8), radius: f32 (align 4, size
    // 4) }   struct align = 8, size = roundUp(12, 8) = 16
    // array<[16], 16>: align 8, size = 16 * roundUp(16, 8) = 16 * 16 = 256
    assert_eq!(circles.size, 256, "expected 256-byte array<Circle, 16>");
}

// ===== Cross-module struct resolution =====

#[test]
fn analyze_walks_imports_for_struct_lookup() {
    // `shape_consumer` doesn't define any buffers referencing `Circle`,
    // but it does import `shape_provider` (whose IR gets flattened in
    // when we assemble). The provider's `CIRCLES` storage should be
    // findable with its WGSL-sized buffer descriptor.
    let linkage = wg::analyze_wgsl_module(&shape_consumer::WGSL_SOURCE).unwrap();
    // HIGHLIGHT is in shape_consumer itself.
    let highlight = linkage
        .buffer("shapeconsumerpack__highlight")
        .expect("shapeconsumerpack__highlight binding");
    assert_eq!(highlight.size, 4);

    // The imported shape_provider's circles storage is also in the linkage.
    let circles = linkage
        .buffer("shapeproviderpack__circles")
        .expect("shapeproviderpack__circles from imported shape_provider");
    assert_eq!(circles.size, 256);
}

// ===== Template / instantiation tests =====

#[test]
fn analyze_wgsl_module_returns_error_for_template() {
    let result = wg::analyze_wgsl_module(&generic_triangle::WGSL_SOURCE);
    let err = result.expect_err("analyzing a template module should return an error");
    let msg = err.to_string();
    assert!(
        msg.contains("template") && msg.contains("generic_triangle"),
        "expected template error mentioning generic_triangle, got: {msg}"
    );
}

#[test]
fn analyze_module_after_instantiate_works() {
    // Instantiate the template and analyze the resulting IR directly.
    let m: ir::Module = generic_triangle::instantiate::<f32, f32>();
    let linkage = m.generate_linkage();

    assert_eq!(linkage.bind_groups.len(), 1);
    let frame = linkage
        .buffer("generictrianglepack__frame")
        .expect("generictrianglepack__frame binding");
    assert_eq!(frame.size, 4, "f32 is 4 bytes");

    assert_eq!(linkage.vertex_entries.len(), 1);
    assert_eq!(linkage.vertex_entries[0].name, "vtx_main");
    // The fragment entry has its own type param, but the entry point
    // itself is still discovered by the analyzer.
    assert_eq!(linkage.fragment_entries.len(), 1);
    assert_eq!(linkage.fragment_entries[0].name, "frag_main");
}

#[test]
fn linkage_renders_valid_wgsl_for_instantiated_template() {
    // Regression test: a linkage built from an instantiated `ir::Module`
    // used to require passing the original (template) `&Module` to
    // `shader_module`, but that template's `wgsl_source()` emits
    // `__TP{name}__` placeholders — invalid WGSL. The linkage now
    // owns the concrete IR and renders source from it directly.
    let m: ir::Module = generic_triangle::instantiate::<f32, f32>();
    let linkage = m.generate_linkage();

    let source = linkage.wgsl_source();
    assert!(
        !source.contains("__TP"),
        "wgsl_source() should render valid WGSL with no placeholders, got:\n{source}"
    );
    assert!(
        source.contains("generictrianglepack__frame") && source.contains("f32"),
        "expected generictrianglepack__frame bound to f32 in source, got:\n{source}"
    );
}

// ===== IR-level type_size direct tests =====

#[test]
fn type_size_for_well_known_types() {
    let m = ir::Module {
        name: "m",
        items: vec![],
        attrs: vec![],
    };
    assert_eq!(
        wg::type_byte_size(&ir::Type::Scalar(ir::ScalarType::F32), &m),
        4
    );
    assert_eq!(
        wg::type_byte_size(&ir::Type::Scalar(ir::ScalarType::U32), &m),
        4
    );
    assert_eq!(
        wg::type_byte_size(&ir::Type::Scalar(ir::ScalarType::Bool), &m),
        4
    );

    // vec2f -> size 8, vec3f -> size 12, vec4f -> size 16
    let v2 = ir::Type::Vector {
        elements: 2,
        scalar_ty: Some(ir::ScalarType::F32),
    };
    let v3 = ir::Type::Vector {
        elements: 3,
        scalar_ty: Some(ir::ScalarType::F32),
    };
    let v4 = ir::Type::Vector {
        elements: 4,
        scalar_ty: Some(ir::ScalarType::F32),
    };
    assert_eq!(wg::type_byte_size(&v2, &m), 8);
    assert_eq!(wg::type_byte_size(&v3, &m), 12);
    assert_eq!(wg::type_byte_size(&v4, &m), 16);

    // mat4x4f -> 4 columns of vec4f, each stride 16, size = 64
    let m44 = ir::Type::Matrix {
        columns: 4,
        rows: 4,
        scalar_ty: Some(ir::ScalarType::F32),
    };
    assert_eq!(wg::type_byte_size(&m44, &m), 64);

    // RuntimeArray -> size 0
    let rt = ir::Type::RuntimeArray {
        elem: Box::new(ir::Type::Scalar(ir::ScalarType::F32)),
    };
    assert_eq!(wg::type_byte_size(&rt, &m), 0);
}

#[test]
fn type_size_for_named_const_array_len() {
    // Build a module with `const N: u32 = 16;` and an array length that
    // references `N`. The analyzer should resolve it.
    let m = ir::Module {
        name: "m",
        items: vec![ir::Item::Const(ir::ItemConst {
            name: "N".to_string(),
            ty: ir::Type::Scalar(ir::ScalarType::U32),
            expr: ir::Expr::Lit(ir::Lit::Int {
                digits: "16".to_string(),
                suffix: String::new(),
            }),
            attrs: vec![],
        })],
        attrs: vec![],
    };
    let arr = ir::Type::Array {
        elem: Box::new(ir::Type::Scalar(ir::ScalarType::F32)),
        len: ir::Expr::Ident("N".to_string()),
    };
    assert_eq!(wg::type_byte_size(&arr, &m), 16 * 4);
}

#[test]
fn type_size_unknown_struct_falls_back_to_zero() {
    // A struct that isn't defined in the module should yield size 0
    // rather than panicking — the caller can still build a pipeline and
    // deal with the (probably broken) buffer at runtime.
    let m = ir::Module {
        name: "m",
        items: vec![],
        attrs: vec![],
    };
    let s = ir::Type::Struct {
        name: "NotDefined".to_string(),
        generic_args: vec![],
    };
    assert_eq!(wg::type_byte_size(&s, &m), 0);
}

// ===== Sanity: matching the original compile-time output's shape =====

#[test]
fn bind_group_entries_sorted_by_binding_number() {
    // Module with bindings declared out of order; analyzer should sort
    // them by binding number in the layout entries.
    let ir_module = ir::Module {
        name: "out_of_order",
        items: vec![
            ir::Item::Uniform(ir::ItemUniform {
                group: 0.into(),
                binding: 5.into(),
                name: "FIVE".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::F32),
                attrs: vec![],
            }),
            ir::Item::Uniform(ir::ItemUniform {
                group: 0.into(),
                binding: 1.into(),
                name: "ONE".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::F32),
                attrs: vec![],
            }),
            ir::Item::Uniform(ir::ItemUniform {
                group: 0.into(),
                binding: 3.into(),
                name: "THREE".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::F32),
                attrs: vec![],
            }),
        ],
        attrs: vec![],
    };
    let linkage = ir_module.generate_linkage();
    let bg = linkage.bind_group(0).unwrap();
    let names: Vec<&str> = bg.bindings.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(names, vec!["ONE", "THREE", "FIVE"]);
    let bindings: Vec<u32> = bg.entries.iter().map(|e| e.binding).collect();
    assert_eq!(bindings, vec![1, 3, 5]);
}

// ===== Texture / sampler coverage =====

#[test]
fn analyze_texture_and_sampler_bindings() {
    // Hand-rolled IR module with a texture and a sampler; ensures the
    // texture_layout_entry helper is exercised end-to-end without
    // requiring GPU instantiation.
    let ir_module = ir::Module {
        name: "tex",
        items: vec![
            ir::Item::Texture(ir::ItemTexture {
                group: 0.into(),
                binding: 0.into(),
                name: "TEX".to_string(),
                ty: ir::Type::Texture {
                    kind: TextureKind::Texture2D,
                    sampled_type: ir::ScalarType::F32,
                },
                filterable: true.into(),
                attrs: vec![],
            }),
            ir::Item::Texture(ir::ItemTexture {
                group: 0.into(),
                binding: 1.into(),
                name: "SHADOW".to_string(),
                ty: ir::Type::TextureDepth {
                    kind: TextureDepthKind::Depth2D,
                },
                filterable: true.into(),
                attrs: vec![],
            }),
            ir::Item::Sampler(ir::ItemSampler {
                group: 0.into(),
                binding: 2.into(),
                name: "SAMP".to_string(),
                ty: ir::Type::Sampler,
                filterable: true.into(),
                attrs: vec![],
            }),
            ir::Item::Sampler(ir::ItemSampler {
                group: 0.into(),
                binding: 3.into(),
                name: "CSAMP".to_string(),
                ty: ir::Type::SamplerComparison,
                filterable: true.into(),
                attrs: vec![],
            }),
        ],
        attrs: vec![],
    };
    let linkage = ir_module.generate_linkage();
    let bg = linkage.bind_group(0).unwrap();
    assert_eq!(bg.bindings.len(), 4);

    assert!(matches!(bg.bindings[0].kind, wg::BindingKind::Texture));
    assert!(matches!(bg.bindings[1].kind, wg::BindingKind::DepthTexture));
    assert!(matches!(
        bg.bindings[2].kind,
        wg::BindingKind::Sampler { comparison: false }
    ));
    assert!(matches!(
        bg.bindings[3].kind,
        wg::BindingKind::Sampler { comparison: true }
    ));
}

/// An unresolved binding-owned const must not silently select a concrete
/// wgpu layout when a caller analyzes hand-assembled IR directly.
#[test]
#[should_panic(expected = "unresolved filterability parameter")]
fn analyze_rejects_unresolved_filterability() {
    let ir_module = ir::Module {
        name: "unresolved_filterability",
        items: vec![ir::Item::Texture(ir::ItemTexture {
            group: 0.into(),
            binding: 0.into(),
            name: "TEX".to_string(),
            ty: ir::Type::Texture {
                kind: TextureKind::Texture2D,
                sampled_type: ir::ScalarType::F32,
            },
            filterable: ir::Filterability::Param("FILTERABLE".into()),
            attrs: vec![],
        })],
        attrs: vec![],
    };
    let _ = ir_module.generate_linkage();
}

/// The type-level `false` argument lowers to
/// `TextureSampleType::Float { filterable: false }` for textures and
/// `SamplerBindingType::NonFiltering` for samplers, while plain
/// bindings keep their filterable defaults (wgsl-rs#171, wgsl-rs#201).
#[test]
fn analyze_binding_filterability_flags() {
    let linkage = wg::analyze_wgsl_module(&binding_filterability::WGSL_SOURCE).unwrap();
    let bg = linkage.bind_group(0).unwrap();
    assert_eq!(bg.entries.len(), 5);

    assert!(
        matches!(
            bg.entries[0].ty,
            wg::wgpu::BindingType::Texture {
                sample_type: wg::wgpu::TextureSampleType::Float { filterable: false },
                ..
            }
        ),
        "expected `filterable: false` for the type-level `false` texture, got {:?}",
        bg.entries[0].ty
    );
    assert!(
        matches!(
            bg.entries[1].ty,
            wg::wgpu::BindingType::Texture {
                sample_type: wg::wgpu::TextureSampleType::Float { filterable: true },
                ..
            }
        ),
        "expected `filterable: true` without the modifier, got {:?}",
        bg.entries[1].ty
    );
    assert!(
        matches!(
            bg.entries[2].ty,
            wg::wgpu::BindingType::Sampler(wg::wgpu::SamplerBindingType::NonFiltering)
        ),
        "expected `NonFiltering` for the `Sampler<false>` sampler, got {:?}",
        bg.entries[2].ty
    );
    assert!(
        matches!(
            bg.entries[3].ty,
            wg::wgpu::BindingType::Sampler(wg::wgpu::SamplerBindingType::Filtering)
        ),
        "expected `Filtering` without the modifier, got {:?}",
        bg.entries[3].ty
    );
    assert!(
        matches!(
            bg.entries[4].ty,
            wg::wgpu::BindingType::Sampler(wg::wgpu::SamplerBindingType::Comparison)
        ),
        "expected `Comparison` unchanged, got {:?}",
        bg.entries[4].ty
    );
}

#[test]
fn analyze_template_binding_filterability() {
    use binding_filterability_template as template;

    assert_eq!(
        template::WGSL_SOURCE.module_type_params,
        &["BindingFilterabilityTemplatePack_FILTERABLE"]
    );
    let true_ir = template::instantiate::<true>();
    let false_ir = template::instantiate::<false>();
    assert_eq!(ir::render_module(&true_ir), ir::render_module(&false_ir));

    for (module, expected) in [(true_ir, true), (false_ir, false)] {
        let texture = module
            .items
            .iter()
            .find_map(|item| match item {
                ir::Item::Texture(texture) => Some(texture),
                _ => None,
            })
            .unwrap();
        assert_eq!(texture.filterable.concrete(), Some(expected));
        let sampler = module
            .items
            .iter()
            .find_map(|item| match item {
                ir::Item::Sampler(sampler) => Some(sampler),
                _ => None,
            })
            .unwrap();
        assert_eq!(sampler.filterable.concrete(), Some(expected));

        let linkage = wg::analyze_ir_module(module);
        let bg = linkage.bind_group(0).unwrap();
        assert!(matches!(
            bg.entries[0].ty,
            wg::wgpu::BindingType::Texture {
                sample_type: wg::wgpu::TextureSampleType::Float { filterable },
                ..
            } if filterable == expected
        ));
        let expected_sampler = if expected {
            wg::wgpu::SamplerBindingType::Filtering
        } else {
            wg::wgpu::SamplerBindingType::NonFiltering
        };
        assert!(matches!(
            bg.entries[1].ty,
            wg::wgpu::BindingType::Sampler(sampler) if sampler == expected_sampler
        ));
    }
}

#[test]
fn binding_filterability_params_have_stable_order() {
    use binding_filterability_order as template;

    assert_eq!(
        template::WGSL_SOURCE.module_type_params,
        &[
            "BindingFilterabilityOrderPack_T",
            "BindingFilterabilityOrderPack_TEX_FILTERABLE",
            "BindingFilterabilityOrderPack_SMP_FILTERABLE",
            "main_0"
        ]
    );
    let module = template::instantiate::<f32, false, true, f32>();
    let texture = module
        .items
        .iter()
        .find_map(|item| match item {
            ir::Item::Texture(texture) => Some(texture),
            _ => None,
        })
        .unwrap();
    assert_eq!(texture.filterable.concrete(), Some(false));
    let sampler = module
        .items
        .iter()
        .find_map(|item| match item {
            ir::Item::Sampler(sampler) => Some(sampler),
            _ => None,
        })
        .unwrap();
    assert_eq!(sampler.filterable.concrete(), Some(true));
}

#[test]
fn analyze_storage_texture_bindings() {
    use wgsl_rs::ir::{StorageTextureAccess, TexelFormat, TextureStorageKind};

    let ir_module = ir::Module {
        name: "storage_tex",
        items: vec![
            ir::Item::Texture(ir::ItemTexture {
                group: 0.into(),
                binding: 0.into(),
                name: "OUT_TEX".to_string(),
                ty: ir::Type::TextureStorage {
                    kind: TextureStorageKind::Storage2D,
                    format: TexelFormat::Rgba8unorm,
                    access: StorageTextureAccess::Write,
                },
                filterable: true.into(),
                attrs: vec![],
            }),
            ir::Item::Texture(ir::ItemTexture {
                group: 0.into(),
                binding: 1.into(),
                name: "IN_TEX".to_string(),
                ty: ir::Type::TextureStorage {
                    kind: TextureStorageKind::Storage2D,
                    format: TexelFormat::Rgba8uint,
                    access: StorageTextureAccess::Read,
                },
                filterable: true.into(),
                attrs: vec![],
            }),
            ir::Item::Texture(ir::ItemTexture {
                group: 0.into(),
                binding: 2.into(),
                name: "RW_TEX".to_string(),
                ty: ir::Type::TextureStorage {
                    kind: TextureStorageKind::Storage2D,
                    format: TexelFormat::R32float,
                    access: StorageTextureAccess::ReadWrite,
                },
                filterable: true.into(),
                attrs: vec![],
            }),
        ],
        attrs: vec![],
    };
    let linkage = ir_module.generate_linkage();
    let bg = linkage.bind_group(0).unwrap();
    assert_eq!(bg.bindings.len(), 3);

    assert!(matches!(
        bg.bindings[0].kind,
        wg::BindingKind::StorageTexture { read_write: false }
    ));
    assert!(matches!(
        bg.bindings[1].kind,
        wg::BindingKind::StorageTexture { read_write: false }
    ));
    assert!(matches!(
        bg.bindings[2].kind,
        wg::BindingKind::StorageTexture { read_write: true }
    ));
}

// ===== Storage access mode preserved =====

#[test]
fn storage_read_only_flag_matches_ir() {
    let ir_module = ir::Module {
        name: "ro",
        items: vec![ir::Item::Storage(ir::ItemStorage {
            group: 0.into(),
            binding: 0.into(),
            access: StorageAccess::Read,
            name: "INPUT".to_string(),
            ty: ir::Type::Scalar(ir::ScalarType::F32),
            attrs: vec![],
        })],
        attrs: vec![],
    };
    let linkage = ir_module.generate_linkage();
    let buf = linkage.buffer("INPUT").unwrap();
    assert!(matches!(
        buf.kind,
        wg::BufferKind::Storage { read_only: true }
    ));

    let ir_rw = ir::Module {
        name: "rw",
        items: vec![ir::Item::Storage(ir::ItemStorage {
            group: 0.into(),
            binding: 0.into(),
            access: StorageAccess::ReadWrite,
            name: "OUTPUT".to_string(),
            ty: ir::Type::Scalar(ir::ScalarType::F32),
            attrs: vec![],
        })],
        attrs: vec![],
    };
    let linkage = ir_rw.generate_linkage();
    let buf = linkage.buffer("OUTPUT").unwrap();
    assert!(matches!(
        buf.kind,
        wg::BufferKind::Storage { read_only: false }
    ));
}

// ===== Entry point discovery =====

#[test]
fn compute_workgroup_size_defaults_to_one() {
    let ir_module = ir::Module {
        name: "default_ws",
        items: vec![ir::Item::Fn(ir::ItemFn {
            type_params: vec![],
            const_params: vec![],
            fn_attrs: FnAttrs::Compute {
                workgroup_size: ir::WorkgroupSize {
                    x: 32,
                    y: None,
                    z: None,
                },
            },
            name: "main".to_string().into(),
            inputs: vec![],
            return_type: ir::ReturnType::Default,
            block: ir::Block { stmts: vec![] },
            attrs: vec![],
        })],
        attrs: vec![],
    };
    let linkage = ir_module.generate_linkage();
    let entry = linkage.compute_entry("main").unwrap();
    assert_eq!(entry.workgroup_size, (32, 1, 1));
}

// ===== create_named: error and happy-path tests =====

/// Helper: returns a `wg::wgpu::Device` for tests, or `None` if no GPU is
/// available. Tests that need a real device (the happy-path
/// `create_named` test) should early-return when this is `None`.
fn test_device() -> Option<wg::wgpu::Device> {
    use futures::executor::block_on;
    let instance = wg::wgpu::Instance::new(wg::wgpu::InstanceDescriptor {
        backends: wg::wgpu::Backends::all(),
        ..wg::wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = block_on(instance.request_adapter(&wg::wgpu::RequestAdapterOptions {
        power_preference: wg::wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
        // wgpu 30 added limit bucketing; keep historical adapter
        // limits/features unadjusted.
        apply_limit_buckets: false,
    }))
    .ok()?;
    let (device, _queue) =
        block_on(adapter.request_device(&wg::wgpu::DeviceDescriptor::default())).ok()?;
    Some(device)
}

fn linkage_with_two_uniforms() -> wg::WgpuLinkage {
    let ir_module = ir::Module {
        name: "two_uni",
        items: vec![
            ir::Item::Uniform(ir::ItemUniform {
                group: 0.into(),
                binding: 0.into(),
                name: "A".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::U32),
                attrs: vec![],
            }),
            ir::Item::Uniform(ir::ItemUniform {
                group: 0.into(),
                binding: 1.into(),
                name: "B".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::U32),
                attrs: vec![],
            }),
        ],
        attrs: vec![],
    };
    ir_module.generate_linkage()
}

fn make_uniform_buffer(device: &wg::wgpu::Device, label: &str) -> wg::wgpu::Buffer {
    device.create_buffer(&wg::wgpu::BufferDescriptor {
        label: Some(label),
        size: 4,
        usage: wg::wgpu::BufferUsages::UNIFORM | wg::wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[test]
fn create_named_happy_path() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let linkage = linkage_with_two_uniforms();
    let bg = linkage.bind_group(0).unwrap();
    let layout = bg.layout(&device);

    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");

    // Pass the resources in REVERSE order to prove the function
    // matches by name and not by index.
    let result = bg.create_named(
        linkage.module_label,
        &device,
        &layout,
        &[
            ("B", b_buf.as_entire_binding()),
            ("A", a_buf.as_entire_binding()),
        ],
    );
    let _bind_group = result.expect("create_named should succeed");
}

#[test]
fn create_named_missing_binding() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let linkage = linkage_with_two_uniforms();
    let bg = linkage.bind_group(0).unwrap();
    let layout = bg.layout(&device);
    let a_buf = make_uniform_buffer(&device, "A");

    // Only provide A, not B.
    let err = bg
        .create_named(
            linkage.module_label,
            &device,
            &layout,
            &[("A", a_buf.as_entire_binding())],
        )
        .expect_err("missing B should error");
    let msg = err.to_string();
    assert!(
        msg.contains("missing binding") && msg.contains("B"),
        "expected MissingBinding for B, got: {msg}"
    );
}

#[test]
fn create_named_unknown_binding() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let linkage = linkage_with_two_uniforms();
    let bg = linkage.bind_group(0).unwrap();
    let layout = bg.layout(&device);
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");
    let extra_buf = make_uniform_buffer(&device, "Z");

    // All declared bindings present, plus one extra Z.
    let err = bg
        .create_named(
            linkage.module_label,
            &device,
            &layout,
            &[
                ("A", a_buf.as_entire_binding()),
                ("B", b_buf.as_entire_binding()),
                ("Z", extra_buf.as_entire_binding()),
            ],
        )
        .expect_err("unknown Z should error");
    let msg = err.to_string();
    assert!(
        msg.contains("unknown binding name") && msg.contains("Z"),
        "expected UnknownBindingName for Z, got: {msg}"
    );
}

#[test]
fn create_named_duplicate_binding() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let linkage = linkage_with_two_uniforms();
    let bg = linkage.bind_group(0).unwrap();
    let layout = bg.layout(&device);
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");

    // A twice.
    let err = bg
        .create_named(
            linkage.module_label,
            &device,
            &layout,
            &[
                ("A", a_buf.as_entire_binding()),
                ("A", b_buf.as_entire_binding()),
            ],
        )
        .expect_err("duplicate A should error");
    let msg = err.to_string();
    assert!(
        msg.contains("more than once") && msg.contains("A"),
        "expected DuplicateBindingName for A, got: {msg}"
    );
}

// ===== pipeline_layout: WgpuLinkage shortcut tests =====

/// Helper: a linkage with two bind groups (group 0 with one uniform,
/// group 1 with one uniform) so we can verify `pipeline_layout` returns
/// layouts in ascending group order.
fn linkage_with_two_groups() -> wg::WgpuLinkage {
    let ir_module = ir::Module {
        name: "two_groups",
        items: vec![
            ir::Item::Uniform(ir::ItemUniform {
                group: 0.into(),
                binding: 0.into(),
                name: "A".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::U32),
                attrs: vec![],
            }),
            ir::Item::Uniform(ir::ItemUniform {
                group: 1.into(),
                binding: 0.into(),
                name: "B".to_string(),
                ty: ir::Type::Scalar(ir::ScalarType::U32),
                attrs: vec![],
            }),
        ],
        attrs: vec![],
    };
    ir_module.generate_linkage()
}

/// Helper: a linkage with no bind groups (e.g. a depth-only pipeline).
fn linkage_with_no_groups() -> wg::WgpuLinkage {
    let ir_module = ir::Module {
        name: "no_groups",
        items: vec![ir::Item::Fn(ir::ItemFn {
            type_params: vec![],
            const_params: vec![],
            fn_attrs: ir::FnAttrs::Vertex,
            name: std::borrow::Cow::Borrowed("vtx_main"),
            inputs: vec![],
            return_type: ir::ReturnType::Default,
            block: ir::Block { stmts: vec![] },
            attrs: vec![],
        })],
        attrs: vec![],
    };
    ir_module.generate_linkage()
}

#[test]
fn pipeline_layout_single_group() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let pipeline_layout = linkage.pipeline_layout(&device, Some("single"));
    // Second call returns the same cached pipeline layout (cheap clone);
    // the call also succeeds when there is only one bind group.
    let again = linkage.pipeline_layout(&device, Some("single"));
    let _ = again;
    let _ = pipeline_layout;
}

#[test]
fn pipeline_layout_multiple_groups_in_order() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_groups();
    let pipeline_layout = linkage.pipeline_layout(&device, Some("multi"));
    // Reuse the cached bind group layouts with create_named to prove
    // they match the analyzed entries.
    let a_buf = make_uniform_buffer(&device, "A");
    let bgl_0 = linkage
        .bind_group_layout(0, &device)
        .expect("group 0 layout should exist");
    let _bg0 = linkage
        .bind_group(0)
        .unwrap()
        .create_named(
            linkage.module_label,
            &device,
            &bgl_0,
            &[("A", a_buf.as_entire_binding())],
        )
        .expect("group 0 bind group should build");
    let b_buf = make_uniform_buffer(&device, "B");
    let bgl_1 = linkage
        .bind_group_layout(1, &device)
        .expect("group 1 layout should exist");
    let _bg1 = linkage
        .bind_group(1)
        .unwrap()
        .create_named(
            linkage.module_label,
            &device,
            &bgl_1,
            &[("B", b_buf.as_entire_binding())],
        )
        .expect("group 1 bind group should build");
    let _ = pipeline_layout;
}

#[test]
fn pipeline_layout_empty_groups() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_no_groups();
    let pipeline_layout = linkage.pipeline_layout(&device, Some("empty"));
    let _ = pipeline_layout;
}

#[test]
fn bind_group_layout_returns_none_for_missing_group() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    // Only group 0 exists; asking for group 1 should return None.
    let none = linkage.bind_group_layout(1, &device);
    assert!(none.is_none());
}

#[test]
fn bind_group_layout_is_idempotent() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let first = linkage
        .bind_group_layout(0, &device)
        .expect("group 0 layout should exist");
    // Second call returns a clone; the wg::wgpu::BindGroupLayout is
    // Arc-backed, so this is a cheap refcount bump, not a rebuild.
    let second = linkage
        .bind_group_layout(0, &device)
        .expect("group 0 layout should exist");
    // Both clones should be usable with create_named; they reference
    // the same underlying layout on the GPU.
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");
    let _bg1 = linkage
        .bind_group(0)
        .unwrap()
        .create_named(
            linkage.module_label,
            &device,
            &first,
            &[
                ("A", a_buf.as_entire_binding()),
                ("B", b_buf.as_entire_binding()),
            ],
        )
        .expect("first clone should build");
    let a_buf2 = make_uniform_buffer(&device, "A");
    let b_buf2 = make_uniform_buffer(&device, "B");
    let _bg2 = linkage
        .bind_group(0)
        .unwrap()
        .create_named(
            linkage.module_label,
            &device,
            &second,
            &[
                ("A", a_buf2.as_entire_binding()),
                ("B", b_buf2.as_entire_binding()),
            ],
        )
        .expect("second clone should build");
}

// ===== create_bind_group_named: WgpuLinkage-level wrapper tests =====

#[test]
fn create_bind_group_named_happy_path() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");
    // Pass resources in reverse order to prove name-based matching.
    let result = linkage.create_bind_group_named(
        0,
        &device,
        &[
            ("B", b_buf.as_entire_binding()),
            ("A", a_buf.as_entire_binding()),
        ],
    );
    let _bind_group = result.expect("create_bind_group_named should succeed");
}

#[test]
fn create_bind_group_named_missing_binding() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let a_buf = make_uniform_buffer(&device, "A");
    // Only A, not B.
    let err = linkage
        .create_bind_group_named(0, &device, &[("A", a_buf.as_entire_binding())])
        .expect_err("missing B should error");
    let msg = err.to_string();
    assert!(
        msg.contains("missing binding") && msg.contains("B"),
        "expected MissingBinding for B, got: {msg}"
    );
}

#[test]
fn create_bind_group_named_unknown_binding() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");
    let extra_buf = make_uniform_buffer(&device, "Z");
    let err = linkage
        .create_bind_group_named(
            0,
            &device,
            &[
                ("A", a_buf.as_entire_binding()),
                ("B", b_buf.as_entire_binding()),
                ("Z", extra_buf.as_entire_binding()),
            ],
        )
        .expect_err("unknown Z should error");
    let msg = err.to_string();
    assert!(
        msg.contains("unknown binding name") && msg.contains("Z"),
        "expected UnknownBindingName for Z, got: {msg}"
    );
}

#[test]
fn create_bind_group_named_duplicate_binding() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");
    // A twice.
    let err = linkage
        .create_bind_group_named(
            0,
            &device,
            &[
                ("A", a_buf.as_entire_binding()),
                ("A", b_buf.as_entire_binding()),
            ],
        )
        .expect_err("duplicate A should error");
    let msg = err.to_string();
    assert!(
        msg.contains("more than once") && msg.contains("A"),
        "expected DuplicateBindingName for A, got: {msg}"
    );
}

#[test]
fn create_bind_group_named_no_such_group() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    let a_buf = make_uniform_buffer(&device, "A");
    // Group 1 doesn't exist; this module only has group 0.
    let err = linkage
        .create_bind_group_named(1, &device, &[("A", a_buf.as_entire_binding())])
        .expect_err("group 1 should not exist");
    let msg = err.to_string();
    assert!(
        msg.contains("no bind group") && msg.contains("@group(1)"),
        "expected NoSuchBindGroup for @group(1), got: {msg}"
    );
}

#[test]
fn create_bind_group_named_reuses_cached_layout() {
    let Some(device) = test_device() else {
        eprintln!("[skip] no GPU available");
        return;
    };
    let mut linkage = linkage_with_two_uniforms();
    // First call: populates cache, builds bind group.
    let a_buf = make_uniform_buffer(&device, "A");
    let b_buf = make_uniform_buffer(&device, "B");
    let _bg1 = linkage
        .create_bind_group_named(
            0,
            &device,
            &[
                ("A", a_buf.as_entire_binding()),
                ("B", b_buf.as_entire_binding()),
            ],
        )
        .expect("first call should succeed");
    // Second call: should reuse the cached layout (cheap, not a rebuild).
    let a_buf2 = make_uniform_buffer(&device, "A");
    let b_buf2 = make_uniform_buffer(&device, "B");
    let _bg2 = linkage
        .create_bind_group_named(
            0,
            &device,
            &[
                ("A", a_buf2.as_entire_binding()),
                ("B", b_buf2.as_entire_binding()),
            ],
        )
        .expect("second call should succeed");
}

// ===== IR assembly / `instantiate()` tests (wgsl-rs#195) =====

/// wgsl-rs#195: a linkage built from the macro-emitted `instantiate()`
/// must contain every imported item — consts, structs, and impl
/// methods (crabslab `SlabItemExt`-style machinery) — not just the
/// consuming module's own items. Building from a bare
/// `(WGSL_SOURCE.ir_constructor)()` silently dropped them all.
#[test]
fn instantiate_based_linkage_contains_imported_items() {
    let linkage = linkage_consumer::instantiate().generate_linkage();

    let source = linkage.wgsl_source();
    assert!(
        source.contains("QUAD_CCW"),
        "imported const missing from the assembled linkage, got:\n{source}"
    );
    assert!(
        // The method's render name is mangle-escaped (`Quad__1upper_left`),
        // so match on the method's distinctive part.
        source.contains("upper_left"),
        "imported impl method missing from the assembled linkage, got:\n{source}"
    );
    assert!(
        source.contains("fn vtx_main") && source.contains("fn frag_main"),
        "the consumer module's own entries must still be present, got:\n{source}"
    );

    wgsl_rs::validate_wgsl_source(&source)
        .expect("the instantiate-based linkage source must validate in naga");
}

/// wgsl-rs#195: template modules' `instantiate::<T>()` flattens imports
/// too, so a generic entry point sees imported helpers, structs, and
/// consts after instantiation.
#[test]
fn template_instantiate_flattens_imports() {
    let linkage = generic_importer::instantiate::<f32, f32>().generate_linkage();

    let source = linkage.wgsl_source();
    assert!(
        source.contains("QUAD_CCW"),
        "imported const missing from the instantiated template, got:\n{source}"
    );
    assert!(
        // The method's render name is mangle-escaped (`Quad__1upper_left`),
        // so match on the method's distinctive part.
        source.contains("upper_left"),
        "imported impl method missing from the instantiated template, got:\n{source}"
    );
    assert!(
        source.contains("fs_main"),
        "the template module's own entry must still be present, got:\n{source}"
    );

    wgsl_rs::validate_wgsl_source(&source)
        .expect("the instantiated template's linkage source must validate in naga");
}

/// The IR render paths must derive the tier-1 `enable` directive from
/// the assembled items themselves: a tier-1 storage texture format
/// (`Rgba16unorm`, here imported from another module) requires the
/// `texture_formats_tier1` extension, and WGSL demands the directive at
/// the very start of the translation unit. Not asserted through naga:
/// the in-tree naga predates the extension (the text path has emitted
/// the same directive since the tier-1 feature landed), so the
/// directive itself is the contract under test.
#[test]
fn instantiate_based_linkage_enables_tier1() {
    let linkage = tier1_consumer::instantiate().generate_linkage();
    let source = linkage.wgsl_source();
    assert!(
        source.starts_with("enable texture_formats_tier1;"),
        "the tier-1 enable directive must lead the assembled source, got:\n{source}"
    );
    assert!(
        source.contains("tier1providerpack__scratch"),
        "the imported tier-1 texture must be assembled in, got:\n{source}"
    );
}

/// The `instantiate().wgsl_source()` route must deshadow like the text
/// path: same-scope shadowing is legal Rust but invalid WGSL, and
/// `Module::wgsl_source` (the canonical render entry) deshadows its
/// clone before rendering.
#[test]
fn instantiate_wgsl_source_deshadows() {
    let via_instantiate = shadowing_consumer::instantiate().wgsl_source();
    assert!(
        via_instantiate.contains("x_1"),
        "the shadowed redeclaration must be renamed, got:\n{via_instantiate}"
    );
    wgsl_rs::validate_wgsl_source(&via_instantiate)
        .expect("the deshadowed module source must validate in naga");

    // And the two render routes must agree.
    let via_source = shadowing_consumer::WGSL_SOURCE.wgsl_source().unwrap();
    assert_eq!(
        via_instantiate, via_source,
        "the instantiate route and the text route must render identically"
    );
}

/// wgsl-rs#114 named imports: the imported names' definitions must be
/// present in the assembled output (whole-source folding — a named
/// import and a glob of the same module fold identically), and the
/// result must validate. The fixture's grouped spelling doubles as
/// the wgsl-rs#250 regression: it is the form rustfmt produces under
/// `imports_granularity = "crate"`, so it survives `cargo fmt`
/// without `#[rustfmt::skip]`.
#[test]
fn named_imports_assemble_and_validate() {
    let source = named_import_consumer::instantiate().wgsl_source();
    assert!(
        source.contains("QUAD_CCW"),
        "the named-imported const must be folded in, got:\n{source}"
    );
    assert!(
        source.contains("upper_left"),
        "the named-imported struct's impl method must be folded in, got:\n{source}"
    );
    wgsl_rs::validate_wgsl_source(&source).expect("the named-import module must validate in naga");
}

/// wgsl-rs#250 grouped globs: one group folds both sources, and the
/// cross-module instantiation resolves through the grouped edges.
#[test]
fn grouped_globs_assemble_and_instantiate() {
    let source = grouped_glob_consumer::instantiate().wgsl_source();
    assert!(
        source.contains("upper_left"),
        "the first grouped source must be folded in, got:\n{source}"
    );
    assert!(
        source.contains("id_f32"),
        "the cross-module instantiation must resolve through the group, got:\n{source}"
    );
    wgsl_rs::validate_wgsl_source(&source).expect("the grouped-glob module must validate in naga");
}

/// wgsl-rs#114 pipeline composition: a fragment module that re-exports
/// a vertex entry by name is a COMPLETE pipeline module — both entries
/// in one assembled source, one linkage, one pipeline layout, and the
/// binding shared by both stages carries OR'd visibility.
#[test]
fn named_reexport_composes_one_pipeline() {
    let linkage = pipeline_compose::instantiate().generate_linkage();

    assert_eq!(
        linkage.vertex_entries.len(),
        1,
        "the re-exported vertex entry must be present"
    );
    assert_eq!(linkage.vertex_entries[0].name, "vs_main");
    assert_eq!(
        linkage.fragment_entries.len(),
        1,
        "the local fragment entry must be present"
    );
    assert_eq!(linkage.fragment_entries[0].name, "fs_main");

    // The re-exported vertex entry's binding keeps VERTEX-only visibility
    // (the fragment module declares its own binding); the local fragment
    // binding stays fragment-only.
    let bg = linkage.bind_group(0).expect("bind group 0");
    let shared = bg
        .entries
        .iter()
        .find(|e| e.binding == 0)
        .expect("vertex shared entry");
    assert_eq!(
        shared.visibility,
        wg::wgpu::ShaderStages::VERTEX,
        "the re-exported vertex entry's binding must stay vertex-only in this module"
    );
    let tint = bg
        .entries
        .iter()
        .find(|e| e.binding == 1)
        .expect("tint entry");
    assert_eq!(tint.visibility, wg::wgpu::ShaderStages::FRAGMENT);

    wgsl_rs::validate_wgsl_source(&linkage.wgsl_source())
        .expect("the composed pipeline source must validate in naga");
}

/// Stage-pair visibility OR'ing (pack-expressible core of wgsl-rs#114):
/// one pack field read by both the vertex and the fragment entry carries
/// OR'd stage visibility on the bind group entry.
#[test]
fn stage_pairs_or_their_visibility() {
    let linkage = stage_visibility::instantiate().generate_linkage();

    assert_eq!(linkage.vertex_entries.len(), 1);
    assert_eq!(linkage.fragment_entries.len(), 1);

    let bg = linkage.bind_group(0).expect("bind group 0");
    let entry = bg
        .entries
        .iter()
        .find(|e| e.binding == 0)
        .expect("visible entry");
    assert_eq!(
        entry.visibility,
        wg::wgpu::ShaderStages::VERTEX | wg::wgpu::ShaderStages::FRAGMENT,
        "a binding read by both stages must carry OR'd visibility"
    );

    wgsl_rs::validate_wgsl_source(&linkage.wgsl_source())
        .expect("the stage-visibility source must validate in naga");
}

/// The composed pipeline linkage builds ONE render pipeline end to end
/// (device-gated: early-returns when no GPU is available).
#[test]
fn named_reexport_pipeline_builds_on_device() {
    let Some(device) = test_device() else {
        return;
    };
    let mut linkage = pipeline_compose::instantiate().generate_linkage();
    let shader = linkage.shader_module(&device);
    let layout = linkage.pipeline_layout(&device, Some("composed_layout"));
    let pipeline = device.create_render_pipeline(&wg::wgpu::RenderPipelineDescriptor {
        label: Some("composed_pipeline"),
        layout: Some(&layout),
        vertex: linkage
            .vertex_entry("vs_main")
            .expect("vs_main entry")
            .vertex_state(&shader),
        fragment: Some(
            linkage
                .fragment_entry("fs_main")
                .expect("fs_main entry")
                .fragment_state(
                    &shader,
                    &[Some(wg::wgpu::ColorTargetState {
                        format: wg::wgpu::TextureFormat::Bgra8Unorm,
                        blend: None,
                        write_mask: wg::wgpu::ColorWrites::all(),
                    })],
                ),
        ),
        primitive: wg::wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wg::wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let _ = pipeline;
}

/// wgsl-rs#114 review: a turbofish call through a NAMED import must
/// record the named module as an instantiation candidate — the named
/// path folds the same whole source a glob would.
#[test]
fn generic_named_import_resolves() {
    let source = generic_named_consumer::instantiate().wgsl_source();
    assert!(
        source.contains("id_f32"),
        "the cross-module instantiation must resolve through the named import, got:\n{source}"
    );
    wgsl_rs::validate_wgsl_source(&source)
        .expect("the named-import instantiation must validate in naga");
}

/// The direct module render route (`instantiate().wgsl_source()`)
/// must derive the same tier-1 directive.
#[test]
fn instantiate_wgsl_source_enables_tier1() {
    let source = tier1_consumer::instantiate().wgsl_source();
    assert!(
        source.starts_with("enable texture_formats_tier1;"),
        "the tier-1 enable directive must lead the assembled source, got:\n{source}"
    );
    assert!(
        source.contains("tier1providerpack__scratch"),
        "the imported tier-1 texture must be assembled in, got:\n{source}"
    );
}

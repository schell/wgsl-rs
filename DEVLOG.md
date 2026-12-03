# devlog

## design decisions

### 2025-12-08: User must write regular Rust code

No translation of Rust code will occur in the `#[wgsl]` macro.
The macro is strictly additive in that it _adds_ more Rust code
to the user's written code.
Specifically, it will add the transpiled WGSL source code and imports.

### 2025-12-08: Swizzles as function calls

Swizzles are tricky because in Rust they could be accomplished with traits like `glam`'s
`Vec4Swizzle` trait (and friends), but in WGSL they look like field accessors.
Because the Rust code must be un-altered (see 2025-12-08 design decision above), we use
functions similar to the `Vec4Swizzle` strategy. So to swizzle `xyz` in WGSL you would
just call `.xyz()` in Rust.

### 2025-12-08: One-trait-per-numeric-builtin strategy

WGSL numeric builtin functions have small differences across type overloads, and some
may eventually need generic associated types for correct typing. Rather than a single
mega-trait, each builtin gets its own trait (e.g., `NumericBuiltinAbs`, `NumericBuiltinAcos`).
This has proven flexible enough to handle all builtins encountered so far.

### 2025-12-10: Default annotations on vertex/fragment return values

Rust can't put annotations on return types, so IO locations and builtins must be specified
on the shader stage attribute macros (`#[vertex]`, `#[fragment]`, `#[compute]`).

When a vertex shader returns a plain `Vec4f` without an explicit location or builtin,
`wgsl-rs` automatically inserts `@builtin(position)`. For fragment shaders returning `Vec4f`,
it inserts `@location(0)`. For custom IO, users annotate struct fields with `#[builtin(...)]`
and `#[location(...)]`, mirroring WGSL's `@builtin` / `@location` syntax.

### 2025-12-27: Rust type system catches all WGSL errors

`wgsl-rs` should never produce Rust code that compiles but produces invalid WGSL.
If your Rust compiles, your shader will too. The Rust type system serves as the
first line of defense against shader errors.

### 2025-12-27: Macros for non-Rust WGSL constructs

Rust folks are used to macros, and we **must** use macros for all WGSL syntax that
can't be represented with valid Rust. For example, `uniform!(binding(0), group(0), BRIGHTNESS: f32);`
declares a WGSL uniform binding — there is no way to express this in plain Rust syntax.

### 2025-12-27: Module import strategy

With `wgsl-rs` you can import other modules, but with significant restrictions.
You can only glob-import other WGSL modules written with `wgsl-rs`, or `wgsl_rs::std::*`.
Importing arbitrary modules produces a compiler error about `WGSL_MODULE` not being in scope.
This keeps the import graph visible to the proc-macro for full-module transpilation.

### 2026-01-03: `#[wgsl_allow]` for suppressing for-loop bounds warnings

`for i in 0..n` transpiles to `for (var i = 0; i < n; i++)` and `for i in 0..=n` transpiles
to `for (var i = 0; i <= n; i++)`. Only bounded ranges are supported (WGSL requires explicit bounds).

For-loops with non-literal bounds (where the bounds cannot be verified at compile-time to be
ascending) emit a compile error on stable since warnings can't be emitted through the
proc-macro system. On nightly they emit a warning. Use `#[wgsl_allow(non_literal_loop_bounds)]`
on the for-loop to suppress these errors/warnings.

### 2026-01-24: `RuntimeArray<T>` representation

`RuntimeArray<T>` represents WGSL runtime-sized arrays (`array<T>` without a size parameter),
typically used as the last field of a struct in storage buffers. On CPU, `RuntimeArray<T>`
is backed by `Vec<T>` with full indexing support. Transpiles to `array<T>` in WGSL.

### 2026-01-29: Pointer type representation with `ptr!` macro

`ptr!(address_space, T)` declares WGSL pointer types in function parameters.
Supports `function` and `private` address spaces (the only ones passable to functions
without extensions). Expands to `&mut T` on CPU and transpiles to `ptr<function, T>` or
`ptr<private, T>` in WGSL. Both `&x` and `&mut x` transpile to `&x` in WGSL since
mutability is determined by access mode. Includes dereference operator (`*`) support.

### 2026-01-31: Atomic types and workgroup variables

`Atomic<T>` represents WGSL `atomic<T>` (where T is `i32` or `u32`), backed on CPU by
`std::sync::atomic::{AtomicI32, AtomicU32}` with full atomic operations.

`workgroup!(NAME: TYPE)` declares workgroup-scoped variables shared across compute shader
invocations. Transpiles to `var<workgroup> NAME: TYPE;` in WGSL. On CPU, backed by
`LazyLock<RwLock<T>>` for thread-safe shared state.

### 2026-02-11: Variadic WGSL builtins via multi-function name mapping

WGSL builtins can be variadic and called with different types, potentially returning
different types. This presents two sub-problems:

1. **Parameter types**: When a parameter type differs between WGSL builtin "flavors",
   we use a trait that makes the parameter types dependent on a type parameter — either
   through an associated type or `impl AnotherTrait` bounds.

2. **Variadic functions**: When a WGSL builtin accepts varying parameter counts,
   we create multiple Rust functions, one per variation. Each Rust function maps to the
   same WGSL builtin via `BUILTIN_NAME_CASE_MAP`. For example:
   * `texture_sample` → `textureSample`
   * `texture_sample_array` → `textureSample`
   * `texture_sample_array_offset` → `textureSample`

### 2026-02-13: Synchronization builtins as CPU no-ops

Barrier functions (`storageBarrier()`, `workgroupBarrier()`, `textureBarrier()`) are no-ops
on the CPU side since there is no parallel dispatch runtime yet. `workgroupUniformLoad()`
uses a `WorkgroupUniformLoad` trait with impls for `Workgroup<T: Clone>` and
`Workgroup<Atomic<{u32,i32}>>`. The `ptr!` macro and parser were extended to support the
`workgroup` address space.

### 2026-03-16: `discard!()` via thread-local flag

`discard!()` transpiles to `discard;` in WGSL fragment shaders. On the CPU side, it sets a
thread-local flag checked by `dispatch_fragments` to suppress the fragment output. Execution
continues after `discard!()` — matching WGSL semantics where helper invocations keep running
for derivative computation — but the output is discarded. Works from any function reachable
from a fragment entry point, not just the entry point itself.

### 2026-04-08: Generic function monomorphization at macro time

Generic free functions are monomorphized at macro time. Turbofish syntax is required at call
sites (e.g., `foo::<f32>(x)`). Trait bounds are Rust-only and stripped from WGSL output.
Supports transitive generic calls, multiple type parameters, and deduplication. Generic entry
points stay explicitly rejected (that half of the MVP scope is still in force). Generic impl
methods were rejected here too; they now parse and monomorphize — see the 2026-11-29 entry.

### 2026-04-17: Generic struct monomorphization

Same-module generic structs monomorphize to concrete WGSL structs. `pub struct Pair<T> { a: T, b: T }`
used as `Pair<f32>` becomes `struct Pair_f32 { a: f32, b: f32 }` in WGSL. Generic impl blocks
(`impl<T> Pair<T>`) produce concrete methods (`Pair_f32_first`, etc.). Struct construction
`Pair::<f32> { a: 1.0, b: 2.0 }` becomes `Pair_f32(1.0, 2.0)` in WGSL. Cross-module generic
structs use the same template infrastructure as generic functions — the struct definition and
all its impl methods are combined into a single template with `__TP__` placeholders.

### 2026-04-17: Strip IO attrs via `StripIoAttrs` visitor

Inter-stage IO structs no longer need `#[input]` or `#[output]` wrapper attributes. The
`#[wgsl]` macro strips IO field attributes (`#[builtin]`, `#[location]`, `#[interpolate]`,
`#[blend_src]`, `#[invariant]`) from emitted Rust output via a `StripIoAttrs` visitor, following
the same pattern as the existing `StripWgslAllowAttrs` visitor. The two wrapper attributes were
semantically identical and only existed to clean up field attributes for Rust compilation.
Removing them enables the natural pattern of using a single struct as both vertex output and
fragment input, mirroring standard WGSL.

### 2026-05-06: Generic linkages via template modules

Shader entry points (`#[vertex]`, `#[fragment]`, `#[compute]`) and module linkages
(`uniform!`, `storage!`, `workgroup!`) can declare type parameters. A module with such
generics produces a *template* WGSL source with `__TP{name}__` placeholders;
`Module::instantiate` substitutes concrete types at runtime. Rust-side linkage statics
use `Uniform`/`Storage`/`Workgroup` with a default `WgslTypeVariable` type parameter,
backed by a `TypeId`-keyed map inside `ModuleVar`. Access is via the `get!(VAR, T)` /
`get_mut!(VAR, T)` two-arg form. Per-entry-point type params are unioned into a single
`module_type_params` slice on `Module`. Linkage-wgpu generation and WGSL validation are
skipped for template modules — callers must instantiate first.

### 2026-05-07: IR crate for runtime type substitution

Replaced the string-based `__TP{name}__` placeholder system with an owned IR. New crate
`wgsl-rs-ir` defines `Module`, `Type`, `Expr`, `Stmt`, `Item`, etc., with `String`/`Vec<T>`
storage and no `syn` dependency, plus `render_module` (IR → WGSL) and `substitute_types`
(walks the IR replacing `Type::TypeParam`). The proc-macro converts `parse::*` to `ir::*`
and emits `fn() -> ir::Module` constructors. `instantiate(&[ir::Type])` performs IR-level
substitution with `rename_items` to mangle generic template instances (e.g., `Pair` →
`Pair_f32`). Compile-time WGSL validation was dropped in favor of runtime validation via
`Module::validate()` and auto-generated `__validate_wgsl` tests.

### 2026-05-10: Non-square matrix IR representation

`ir::Type::Matrix` stores separate `columns: u8, rows: u8` fields, enabling all 9 WGSL
matrix shapes (`mat2x2` through `mat4x4`). Parse-side recognition added for `MatCxRf`
shorthand (e.g., `Mat2x3f`, `Mat3x4f`).

### 2026-05-11: Decoupled generic linkages

Generic linkage variables are decoupled from entry-point type parameters. Linkage variable
syntax is now `impl Trait`: `uniform!(group(0), binding(0), FRAME: impl Convert<f32>)`.
Bare-ident generics (`FRAME: T`) are no longer recognised; the previous module-level
coupling between linkage and entry-point type params has been removed.

Module-level type parameters in the IR use distinct, unambiguous names. Linkage variables
contribute their own identifier (e.g., `"FRAME"`); entry-point type parameters use a
positional encoding (`"<fn_name>_<index>"`, e.g., `"frag_main_0"`). This is implemented
via `ParseContext::type_param_renames`, populated for entry-point function bodies but left
empty for non-entry generic functions and structs, which still go through same-module
monomorphization on source names.

### 2026-05-11: `Type<Is = ...>` trait for compile-time type enforcement

A unified `instantiate` function replaces the typestate `ModuleBuilder`. `get!(VAR, T)` or
`get_mut!(VAR, T)` inside an entry point generates a constraint `VAR: Type<Is = T>` in
the `where` clause of `instantiate`, so conflicting types are caught by the Rust compiler
at compile time. The `Type` trait lives in `wgsl_rs::linkage`: `T: Type<Is = U>` is
satisfied iff `T` and `U` are the same type.

### 2026-05-15: WgslExtension trait and IR attributes

Downstream crates need to inspect and modify the IR before type instantiation
(e.g., a `crabslab` extension adding `SlabItem`-aware field offsets).
`ir::Attribute` stores Rust `#[...]` attributes as `(path: String, args:
Vec<String>)` pairs on every IR item, `Field`, `FnArg`, and `Module`. Attributes
are not rendered in WGSL output — they exist solely for extension inspection,
intentionally duplicating some information already in dedicated fields like
`fn_attrs` and `inter_stage_io`.
The `WgslExtension` trait (`fn modify_ir(&mut Module)`) is called in the
generated constructor via `#[wgsl(extensions = [path::Ext1, ...])]`, after IR
construction but before type instantiation. `FnArgs` now accept multiple
attributes, restricting only to one inter-stage IO annotation.

### 2026-05-18: Bijective name mangling

Replaced ad-hoc `{a}_{b}` concatenation with a centralized `wgsl_rs_ir::mangle` module
using a simplified subset of `wesl-rs`'s `EscapeMangler`: each component containing `N>0`
underscores is rewritten as `_N{comp}` before components are joined with `_`, making
mangling a bijection. This prevents collision bugs like `Foo_bar::baz` vs `Foo::bar_baz`.
Entry-point type-param slot encoding `{fn}_{i}` is intentionally left raw — its collision
risk is covered by the reserved-names check and changing it would break the public API.

### 2026-05-26: Doc-visible binding macros for runtime access

`texture!` and `sampler!` declare a two-level binding pattern: a `#[doc(hidden)]`
private backing `static __NAME` that owns the resource, and a `pub const NAME`
reference for callers. Previously both items were `#[doc(hidden)]`, which hid
bindings from downstream users who need to know what resources a module exposes.
The `pub const NAME` binding is now doc-visible, consistent with `storage!`,
`uniform!`, and `workgroup!` which all generate visible `pub static` bindings.
Only the backing `static __NAME` remains `#[doc(hidden)]` — it exists solely so
callers can pass the binding by value (without `&`) to texture/sampler functions.

### 2026-05-26: Depth texture fill via `frag_depth` render pass

Metal forbids uploading data to `Depth32Float` textures. Rather than gating
depth tests per-platform, depth values are rendered using a fragment shader
that outputs `#[builtin(frag_depth)]` with a deterministic position-based
formula. The CPU path writes the same data directly via `TextureDepth2D::set()`.
Both paths compute identical pixel values — only the delivery mechanism differs.
This pattern is reusable for any future cross-platform test that needs
pre-populated depth data.

### 2026-05-29: `wgsl-rs-layout` — a standalone extension crate

`wgsl-rs` needs to inform tools of how to marshal data to/from the GPU. The
WGSL spec §14.4.1 defines strict alignment, size, and offset rules for all
types, and getting these wrong silently produces bad data. A `#[derive(Layout)]`
macro computes these values at compile time.

The extension lives in two new crates:
- `wgsl-rs-layout` (regular lib): `WgslLayout` and `Layout` traits, `FieldLayout`
  struct, and `WgslLayout` impls for all WGSL scalar/vector/matrix/array types.
- `wgsl-rs-layout-macros` (proc-macro): `#[derive(Layout)]` for structs.

This is the first extension that dogfoods `wgsl-rs` as a dependency — it depends
on `wgsl-rs` for concrete type definitions (`Vec3f`, `Mat4x4f`, `Atomic<u32>`,
etc.) but is otherwise self-contained. It demonstrates the extension pattern
where downstream crates consume `wgsl-rs` types directly.

**How it works:**
1. The derive macro generates an inherent `impl` with private associated constants
   (`__OFFSET_0`, `__SIZE_0`, `__ALIGN_0`, ...) for each field, computed via
   `roundUp` per the spec's recursive definition. These are accessible from both
   the `WgslLayout` and `Layout` trait impls through `Self::`.
2. `WgslLayout` is implemented for all built-in types (scalars, vectors, matrices,
   arrays). Each type is a simple const mapping per the spec table.
3. `Layout` extends `WgslLayout` with `FIELDS: &'static [FieldLayout]` for
   per-field offset/size/align/pad_after info.
4. Generic structs are supported — type parameters receive a `T: WgslLayout` bound.

**`FieldLayout::pad_after`:**
Inter-field padding is expressed as bytes after each field's data: `pad_after`
on field `i` is the gap between the end of field `i` and the start of the next
field (or the struct end for the last field). This is intuitive for
sequential marshalling — write the field, then write `pad_after` zero bytes.

**Runtime arrays:** `RuntimeArray<T>::SIZE` is 0 (runtime-dependent).

**Empty structs:** `SIZE = 0, ALIGN = 1, FIELDS = &[]` (identity element,
consistent with common practice; WGSL spec does not define this case).

**What this is NOT:** The derive only computes WGSL memory layout — it does not
attempt to align Rust CPU-side layout to match. `#[repr(C)]` on a struct with a
`Vec3f` field gives Rust align 4, but WGSL `vec3<f32>` has align 16. The crate
stays focused on answering "where do bytes go in the GPU buffer?"

### 2026-05-29: Inherent consts over deeply nested inline expressions

The initial inline expression approach (`roundUp(roundUp(0 + s0,a1) + s1,a2)`)
broke on structs with 3+ fields because Rust's const evaluator hits complexity
limits. The fix uses inherent associated constants (`Self::__OFFSET_0`,
`Self::__SIZE_0`, etc.) to break the recursive computation into individually
evaluable steps. These consts live on the struct (not any trait impl) so they're
visible from both the `WgslLayout` and `Layout` trait impls.

### 2026-06-06: Runtime wgpu linkage via IR traversal (issue #120)

`wgpu` linkage code (bind group layouts, vertex/fragment state descriptors,
compute pipeline descriptors, buffer descriptors, per-binding `create_X_buffer`
helpers) used to be emitted by the `#[wgsl]` proc-macro walking its `syn`
parse tree in `crates/wgsl-rs-macros/src/linkage.rs` (~650 lines). This
predated `wgsl-rs-ir` and was skipped entirely for template modules
because the generated WGSL source was a template with `__TP{name}__`
placeholders, so a `wgpu::ShaderModule` couldn't be built from it.

The new `wgsl_rs::linkage::wgpu` module walks the runtime IR instead. The
same `analyze_wgsl_module` function works for both concrete modules and
template modules after instantiation via the macro-emitted
`instantiate::<...>()` function (which returns a concrete `ir::Module`).
For templates this enables building wgpu pipelines from
generic shader modules that previously had no linkage.

The proc-macro no longer generates the `pub mod linkage { ... }` block, nor
the per-binding `create_X_buffer` and `X_BUFFER_DESCRIPTOR` items. Consumers
find the buffer they want by name via `linkage.buffer("FRAME")` and call
`.create_buffer(device)`. The compile-time `linkage-wgpu` feature flag on
`wgsl-rs-macros` is now a no-op (kept for backwards compatibility); the
`linkage-wgpu` feature on `wgsl-rs` continues to gate the runtime module.

Sizing follows WGSL §14.4.1 ("Alignment and Size"), implemented inline
against `ir::Type` rather than via the `wgsl-rs-layout` crate, which
operates on Rust types. Covers scalars, vectors, matrices, fixed-size
arrays (including named `const` lengths), runtime arrays (size `0`),
atomics, and user structs (looked up by name in the assembled IR).
The previous `size_of::<T>()`-based sizing could disagree with WGSL
layout for non-`repr(C)` structs; the new sizes are correct for the GPU.

The convenience methods (`EntryPointInfo::vertex_state`,
`EntryPointInfo::fragment_state`, `BindGroupInfo::create`,
`BufferDescriptorInfo::create_buffer`, etc.) replace the old typed
`create(device, layout, frame_uniform_buffer)` named-parameter form
with slice-based `create(device, layout, &[resource, ...])`. The
verbosity is the price of resilience to binding reordering; the
old `create_FRAME_buffer(device)` ergonomic for a single-binding
module is gone.

### 2026-07-11: `WgpuLinkage` owns the concrete IR it was built from

`WgpuLinkage::shader_module` (and `shader_module_descriptor`) used to take
a `&wgsl_rs::Module` argument and render the shader's WGSL source by
calling `module.wgsl_source()` on it. This had two problems:

1. The API was awkward — callers always had to re-pass the same
   `WGSL_MODULE` they had just analyzed, even though the linkage was
   derived from it.
2. There was a correctness gap. If the linkage came from an
   instantiated `ir::Module` (the `Linkage` impl for `ir::Module`),
   there was no `&wgsl_rs::Module` to pass that would render the same
   source the linkage was built from. And the original template module's
   `wgsl_source()` would emit `__TP{name}__` placeholders — invalid
   WGSL. The function only worked by accident for concrete modules
   whose `wgsl_source()` happened to equal the linkage's assembled IR.

The fix makes `WgpuLinkage` own the concrete `ir::Module` it was
analyzed from (via a new private `ir` field) and render WGSL with
`ir::render_module(&self.ir)`. Both `analyze_wgsl_module` (which
already had to assemble the concrete IR via `assemble_ir`) and
`analyze_ir_module` (which now takes the `ir::Module` by value)
populate this field. The `&Module` parameter is removed from
`shader_module`, `shader_module_descriptor`, and a new
`WgpuLinkage::wgsl_source()` accessor exposes the rendered text.

The linkage now correctly renders the same source it was analyzed
from, regardless of whether the linkage came from a concrete
`wgsl_rs::Module` or an instantiated `ir::Module` from a template.
Template handling itself is unchanged: `analyze_wgsl_module` on a
template `Source` still returns `Error::TemplateResolution` (via
`From<SourceError>`); callers must still instantiate via the
macro-emitted `instantiate::<...>()` first.

### 2026-07-18: Per-binding `ShaderStages` visibility in the linkage analyzer

The `WgpuLinkage` analyzer was hardcoding `wgpu::ShaderStages::all()`
for every binding's `BindGroupLayoutEntry::visibility`. For a
`read_write` storage binding, `ShaderStages::all()` includes VERTEX,
which silently demands the `VERTEX_WRITABLE_STORAGE` (now
`STORAGE_WRITE_TO_VERTEX`) feature on the device. This made every
linkage-driven compute dispatch of a `read_write` storage buffer fail
with a wgpu validation error the first time the harness tried to run
them.

The fix: the analyzer now walks each entry-point function body and
collects every `ir::Expr::Ident` reference. For each binding name that
appears in a function's body, the analyzer unions that function's
`FnAttrs`-derived `ShaderStages` (VERTEX / FRAGMENT / COMPUTE) into a
per-binding visibility map. The final entry's visibility is the
union of all stages that actually reference the binding. Bindings that
no entry-point references get a default of `COMPUTE` — the
`wgsl-rs` roundtrip-test convention. This silently fixed every B3
roundtrip that was failing with `VERTEX_WRITABLE_STORAGE` required.

The dependency-graph walker had to be threaded through a two-pass
analysis: pass one walks the IR to collect the per-binding reference
set, pass two populates the entries. The same pattern is used in
`render_module` for unresolved type-parameter substitution.

### 2026-07-18: `WgpuLinkage` layout cache ergonomics

The original `WgpuLinkage::pipeline_layout(&self, device, label)` returned
`(wgpu::PipelineLayout, Vec<wgpu::BindGroupLayout>)`. Callers had to
destructure the tuple and thread `&bg_layouts[0]` back into
`BindGroupInfo::create_named`, knowing which index in the `Vec`
corresponded to which `@group(N)`. The call pattern was:

```rust
let (pipeline_layout, bg_layouts) = linkage.pipeline_layout(device, label);
let bg = linkage.bind_group(0).unwrap().create_named(
    linkage.module_label, device, &bg_layouts[0], &[("U_RESOLUTION", res)],
)?;
```

The cache ergonomics rework adds two lazy-cached fields to
`WgpuLinkage`: `bind_group_layouts: HashMap<u32, wgpu::BindGroupLayout>`
keyed by `@group(N)`, and `pipeline_layout: Option<wgpu::PipelineLayout>`.
Both methods take `&mut self` (plain `&mut`, not `RefCell`) and return
owned values — `wgpu::PipelineLayout` and `wgpu::BindGroupLayout` are
Arc-backed, so the cached `clone()` is a cheap refcount bump. The
`&mut self` borrow ends at the call site (returns owned values), so
`pipeline_layout` followed by a `&mut self` call on the same linkage
works fine without borrow conflicts.

The new `WgpuLinkage::create_bind_group_named(group, device, resources)`
hides the layout-threading wart: callers just pass the `@group(N)`
index and the resource list. The method looks up (and builds+caches
on first access) the bind group layout for that group, then delegates
to `BindGroupInfo::create_named` (kept public as the low-level
implementation). A new `Error::NoSuchBindGroup` variant fires when the
requested `@group(N)` is not declared in the linkage; the error
message lists the available groups so the user can quickly see what
went wrong.

### 2026-07-18: `ir::Module` as the AST; `wgsl_rs::Source` is the spec

The wgsl-rs public surface is now structured around two distinct
types. `wgsl_rs::Source` is the public-facing spec: a static emitted
by the `#[wgsl]` macro (renamed from `WGSL_MODULE` to `WGSL_SOURCE`),
describing the source code the user wrote. `Source::wgsl_source`
returns `Result<String, SourceError>`: `Ok` for concrete sources,
`Err(SourceError::TemplateWgsl { .. })` for templates (with a clear
hint pointing at the macro-emitted `instantiate::<…>()`). The
new `SourceError` enum lives in its own module (`wgsl_rs::source_error`)
so it's clearly distinct from the linkage error type.

`wgsl_rs_ir::Module` is the AST: a concrete IR with no
`Type::TypeParam` nodes, reachable from a template only via
`mod::instantiate::<…>()`. The methods that produce WGSL or build
wgpu linkages live on `ir::Module`:

- `ir::Module::wgsl_source(&self) -> String` — inherent, lives in
  `wgsl-rs-ir` (no `wgsl-rs` types needed).
- `ir::Module::generate_linkage(&self) -> WgpuLinkage` and
  `ir::Module::validate(&self) -> Result<(), String>` — via the
  `IrModuleExt` extension trait in `wgsl-rs::linkage::wgpu`, re-exported
  via `wgsl_rs::*` so `m.generate_linkage()` works after
  `use wgsl_rs;` without an explicit import.

The original bead note for C3 said "ADD INHERENT METHODS ON ir::Module"
in `wgsl-rs-ir`. That's impossible because `wgsl-rs-ir` cannot
depend on `wgsl-rs` (would create a cycle). Inherent `wgsl_source` is
the only method that doesn't need `wgsl-rs` types and so can be added
in `wgsl-rs-ir`; the rest have to live in an extension trait. The
call shape `m.generate_linkage()` from the bead is preserved.

The `Linkage<T>` trait and `Wgpu` marker struct were dropped along
with the `Linkage<Wgpu> for Source` and `Linkage<Wgpu> for ir::Module`
impls. `Error::Monomorphize` is gone (unreachable — `analyze_wgsl_module`
on a template now returns `Error::TemplateResolution` via a
`From<SourceError> for Error` impl). The `Type<Is = U>` trait stays —
it's the mechanism the macro uses to generate
`where T: Type<Is = U>` clauses for the `instantiate` function.

User recovery pattern from a template:
```rust
let source = match my_mod::WGSL_SOURCE.wgsl_source() {
    Ok(src) => src,
    Err(SourceError::TemplateWgsl { .. }) => {
        my_mod::instantiate::<f32, f32>().wgsl_source()
        // or: .generate_linkage() for the linkage path
    }
};
```

### 2026-08-02: Trait impls on complex types transpile to mangled WGSL functions

**Problem:** `impl Zeroable for [u32; 4]` was rejected by the proc-macro with
"impl block type must be a simple struct name" (issue #107). Only simple
struct/ident self types were accepted.

**Decision:** Widen `parse::ItemImpl.self_ty` from `Ident` to `Type`, reusing
the existing `Type::parse` machinery. Complex self types (arrays, fully-applied
generic structs) are mangled via the existing `monomorphize::mangle_type`
function (e.g. `[u32; 4]` → `array_u32_4`) and the impl's methods are emitted
as flattened WGSL functions prefixed with that mangled name (e.g.
`_2array_u32_4_zero`).

**Key distinction:** For *generic* impl blocks (`impl<T> Pair<T>`), the base
struct ident is used as `self_ty` in the IR so that `ir::rename_items` can
substitute it during runtime instantiation. For *concrete* impl blocks
(`impl Zeroable for [u32; 4]`), the full mangled self type is used directly.
This distinction is detected via `contains_type_param` (which was fixed to
recurse into `Type::Struct` type_args) rather than `type_params.is_empty()`
because the monomorphization pass clears `type_params` before IR conversion.

**Limitation:** Direct `<[u32; 4]>::method()` call syntax (QSelf paths) is not
yet supported — only `T::method()` (resolved via monomorphization). Tracked in
GitHub issue #131.

### 2026-08-02: QSelf call syntax reuses mangled TypeMethod (resolves #131)

**Problem:** The previous entry left direct `<[u32; 4]>::zero()` call syntax
unsupported — the proc-macro rejected any `Expr::Path` carrying a `qself`
with "QSelf unsupported" (in both the `Expr::Call` and `Expr::Path` branches).
Callers therefore had to route complex-type method calls through a generic
function (`fn go<T: Trait>() -> T { T::zero() }` then `go::<[u32; 4]>()`), an
awkward indirection for what is a single direct call.

**Decision:** Handle QSelf in both parse branches by reusing
`monomorphize::mangle_type` to collapse `qself.ty` into the same mangled
`Ident` that the impl-block self-type already produces (e.g. `[u32; 4]` →
`array_u32_4`). The result is stored unchanged in the existing
`FnPath::TypeMethod { ty, .. }` / `Expr::TypePath { ty, .. }` fields, so the
IR, monomorphization, substitution, and render layers need no changes — they
already treat `ty` as an opaque mangled string. This guarantees
`<[u32; 4]>::zero()` and `impl Zeroable for [u32; 4] { fn zero() ... }`
produce the same WGSL identifier and thus resolve to the same function.

**Bare type parameters:** `<T>::method()` inside a generic function (where
`T` is a type parameter, not a concrete type) must keep `T` as the ident
verbatim rather than mangling it: monomorphization substitution keys on the
param name as written. For the same reason `mangle_type`'s `Type::TypeParam`
arm preserves the identifier's case — it was previously lowercased as a
"shouldn't happen" fallback, but QSelf types containing parameters make that
arm reachable, and lowercasing would destroy a parameter's identity
(a struct `t` and a param `T` mangle identically). Preserving the ident lets
`<T>::method()` be rewritten to `u32_method()` exactly like the plain
`T::method()` form.

**Compound types containing parameters:** a qself type that *contains* a
type parameter but is not itself a bare parameter — `<[T; 4]>::zero()` or
`<Pair<T>>::zero()` — is eagerly mangled (`array_T_4`, `Pair_T`), and that
mangled ident matches no substitution key. Decomposing the mangled string
to substitute inside it is unsound: ordinary Rust identifiers can contain
underscores, so a component could be a real ident (`Foo_bar`) rather than
a nested mangling, and after the fact the two are indistinguishable in the
mangled string. Instead, `FnPath::TypeMethod` and `Expr::TypePath` gained
an optional `qself_ty` field retaining the parsed qself type; when it
contains type parameters, `SubstituteVisitor` substitutes the *structure*
(`substitute_type`) and re-derives the mangled ident with `mangle_type` —
the same derivation the instantiation machinery uses, so
`<[T; 4]>::zero()` resolves to `array_u32_4_zero` and `<Pair<T>>::zero()`
to `Pair_u32_zero`, exactly like the impl blocks emit them. Concrete
qself types (with or without underscores, and however their spelling
relates to a parameter's) are never touched. The field is dropped at IR
conversion — the IR is unchanged. Instantiation of the target impl/struct
still piggybacks on the concrete type appearing in a type
position (signature or local) — the same constraint the pre-existing
`T::method()` form has.

**Const-generic lengths:** `<[u32; N]>::zero()` inside a `const N: usize`
function puts the parameter in the array *length* — an `Expr`, not a
`TypeParam` — so no type-parameter detection can gate the rewrite. The
structural substitution is therefore unconditional whenever a `qself_ty`
is retained: substituting and re-mangling a concrete type is an identity,
so there is nothing to detect. Const references are rewritten by the same
`substitute_type` pass (via `visit_expr` on array lengths), turning
`array_u32_N` into `array_u32_4` for `N = 4`. Writing the regression test
exposed a latent leak in the template-removal pass: `apply` classified
templates by type params only, so const-only template functions (and
structs/impls) were emitted *raw* with their const params unresolved
(e.g. `fn sum_n(arr: array<u32, N>)` next to the correct `_1sum_n_4`
instantiation). The retain check now mirrors the collection
classification (type *or* const params). A full end-to-end const-generic
QSelf call additionally needs a WGSL-side target impl; const-generic
array impls (`impl<T, const N> ... for [T; N]`) remain unsupported (#133),
so the regression test uses a `#[wgsl_ignore]`d CPU-side impl for Rust
resolution and asserts the rewrite.

**Rejection of `<T as Trait>::...`:** The `as Trait` disambiguation form is
rejected with a helpful error. Trait impls are matched by self type only
(the trait path is discarded throughout wgsl-rs — see `ItemImpl`'s handling),
so naming the trait explicitly has no meaning here. The error message points
callers at the plain `<T>::method(...)` form.

**Why no IR change:** `ir::FnPath::TypeMethod.ty` is already a `String`, and
`ir::substitute::type_to_ident` already produces mangled identifiers for
complex types when substituting type params. The parse layer was the only
place that assumed `ty` was a single source-level ident; relaxing that
assumption (by computing the mangled ident at parse time) is the whole fix.

### 2026-08-05: `PhantomData<T>` marker fields are retained in the IR, omitted from WGSL

**Problem:** A `#[wgsl]` struct carrying `PhantomData<T>` (e.g. for a slab-id
type tag) had no way to declare that field — `PhantomData` wasn't a recognized
WGSL type, and the parser fell through to the generic-struct branch, emitting
invalid WGSL referencing a nonexistent `PhantomData` struct. Naively skipping
the field at parse time would also discard the T↔field binding that extensions
need: for `struct Foo<T, A> { x: f32, t: PhantomData<T>, a: PhantomData<A> }`,
an extension inspecting the IR would see `type_params: ["T", "A"]` but only
`{ x: f32 }`, with no way to recover which phantom slot bound which parameter.

**Decision:** Add a dedicated `Type::Phantom { elem: Box<Type> }` variant to
**both** the parse-side `Type` (in `wgsl-rs-macros/src/parse.rs`) and the IR
`Type` (in `wgsl-rs-ir/src/types.rs`). `PhantomData<T>` is recognized in
`Type::parse`'s angle-bracketed arm (single segment `PhantomData` with one
type arg) and converted to `Type::Phantom`. The field is retained through
IR conversion and monomorphization so extensions can observe which type
parameter each phantom slot binds; substitution recurses into `Phantom.elem`.

The rendered WGSL omits phantom fields: `render::write_struct` filters out
fields whose type is `Type::Phantom(_)`, and `render::write_type` arms
`Phantom` with `unreachable!` (defensive — phantom types should never reach
the type writer since `write_struct` strips them first).

Struct construction expressions (`Foo { x: 1.0, m: PhantomData }`) are
handled at parse time: the `syn::Expr::Struct` arm skips any `FieldValue`
whose `expr` is `Expr::Ident("PhantomData")` (bare form only — the type
parameter is inferred from the struct context, so the turbofish form
`PhantomData::<T>` is unnecessary and remains unsupported). This keeps the
rendered positional constructor's arity correct.

**Why both parse-side and IR variants:** Adding the variant to both enums
makes the special-casing explicit at parse time (rather than letting
`PhantomData<T>` fall through to the generic-struct branch and converting
inline at IR conversion). This mirrors how `Type::TypeParam` is treated —
the parse-side carries it, monomorphization recognizes it, and `ty_from_parse`
maps it to the IR variant.

**Why retain in the IR rather than skip at parse time:** The IR is the
extension boundary. Extensions consuming the IR via `WgslExtension::modify_ir`
must be able to see the full type-parameter binding structure of a generic
struct; parse-side skipping would destroy the T↔field provenance before any
extension runs. The `wgsl-rs-layout` crate's reflection-based approach doesn't
need this, but downstream extensions that manipulate generic instantiations do.

**Re-export:** `PhantomData` is re-exported from `wgsl_rs::std` so
`use wgsl_rs::std::*` brings it into scope. Fully-qualified
`std::marker::PhantomData<T>` continues to be rejected by the existing
single-segment-path rule (a `use` import is required).

### 2026-08-07: Trait-impl associated consts may omit `pub`

Associated constants provided by a trait impl (`impl Trait for Type {
const N: usize = 1; ... }`) are now accepted without a `pub` visibility
qualifier, matching the relaxation already applied to trait-impl
methods.

**Problem:** Rust forbids `pub` on any item in a trait impl (`E0449:
visibility qualifiers are not permitted here`), so trait-impl methods
were long ago exempted from wgsl-rs's "impl items must be `pub`" rule
(`ItemFn::try_from_impl_fn` gates the `pub` requirement on
`!is_trait_impl`). The same exemption was never added for
`ItemConst::try_from_impl_const`, which always required `pub`. The
result: `impl SlabItem for u32 { const SLAB_SIZE: usize = 1; ... }`
was unrepresentable — Rust rejects `pub`, wgsl-rs required `pub`.

**Decision:** Thread `is_trait_impl` into `try_from_impl_const` and gate
the `pub` requirement the same way `try_from_impl_fn` does. Inherent
impl consts (`impl Type { pub const ... }`) are unchanged — they still
require `pub`. The trait definition itself remains Rust-only passthrough
(`Item::Trait` produces no WGSL); only the trait impl's const value is
emitted, mangled to `Type_MEMBER` (escaped per `wgsl_rs_ir::mangle`
when the member name contains underscores, e.g. `SLAB_SIZE` →
`u32__1SLAB_SIZE`).



### 2026-08-06: Storage texture support (texture_storage_*)

**Problem:** A user asked if storage textures (`texture_storage_*`) were
supported — they were not. wgsl-rs covered sampled, multisampled, and depth
textures, but the four WGSL storage texture types (`texture_storage_1d`,
`texture_storage_2d`, `texture_storage_2d_array`, `texture_storage_3d`) were
missing from the IR, the macro parser, the runtime std types, and the wgpu
linkage. The `TextureStore`/`TextureStoreArray` traits and
`texture_store`/`texture_store_array` builtins existed but had no legal
receiver type.

**Decision:** Add storage textures as a new `Type::TextureStorage` IR variant
(rather than extending the existing `Type::Texture`), mirroring the
`Type::TextureDepth` precedent. Storage textures are parameterized by three
things: a dimensionality kind (`TextureStorageKind`), a texel format
(`TexelFormat` — all ~30 formats from WGSL §6.6.1), and an access mode
(`StorageTextureAccess` — `Read`/`Write`/`ReadWrite`).

A new `StorageTextureAccess` enum was added rather than extending the existing
`StorageAccess` (used for storage buffers, which only allow `Read`/
`ReadWrite`). This keeps the storage-buffer invariant intact — the type system
prevents invalid write-only storage buffers at IR construction rather than
deferring to render-time validation.

On the Rust side, the API uses unit-struct format markers (e.g. `Rgba8unorm`,
`R32float`) and access mode markers (`Read`, `Write`, `ReadWrite` — shared
with storage buffer access modes in `std.rs`) as type parameters:
`TextureStorage2D<Rgba8unorm, Write>`. This mirrors the existing
sampled-texture convention where the Rust generic IS the WGSL parameter
(`Texture2D<f32>` ↔ `texture_2d<f32>`), just with marker types standing in for
WGSL enumerants instead of Rust scalars. The `WgslTexelFormat` trait carries
an associated `Value` type (`Vec4f`/`Vec4u`/`Vec4i`) and `Scalar` type
(`f32`/`u32`/`i32`) so the shader-side value type and CPU-side storage type are
compile-time known from the format.

The `enable texture_formats_tier1;` directive is hoisted to the very start of
the final assembled WGSL translation unit in `Source::wgsl_source()`, rather
than being emitted per-chunk inside `render_module`/`render_items`. A
`needs_tier1` flag is threaded through `collect` and
`instantiate_template_into`, ensuring valid placement regardless of
import/instantiation order.

Access mode gating uses `ReadableStorageAccess` and `WritableStorageAccess`
marker traits to constrain `TextureLoadStorage` impls to `Read`/`ReadWrite`
and `TextureStore` impls to `Write`/`ReadWrite` at compile time. A separate
`texture_load_storage` builtin function (mapping to `textureLoad` in WGSL)
is used for storage texture loads because the WGSL storage overload takes no
`level` parameter, unlike the sampled texture `textureLoad` overload.
### 2026-08-07: Extensible statement macros via `Stmt::Macro` passthrough

**Problem:** The `#[wgsl]` parser hardcodes a whitelist of statement macros
(`slab_read_array!`, `slab_write_array!`, `discard!`) and rejects unknown
ones at parse time. Downstream crates like crabslab cannot register their
own statement macros (e.g. `slab_read!`, `slab_write!`) without either
wrapping `#[wgsl]` in a competing attribute macro (which doesn't compose
with other downstream wrappers) or hardcoding their macros into wgsl-rs
(which couples wgsl-rs to crabslab).

**Decision:** Pass unrecognized statement macros through the parser as
`ir::Stmt::Macro { name, args }` instead of rejecting them. A
`WgslExtension` can then claim the macro by name (via a new
`const MACROS: &[&str]` associated const) and lower it in `modify_ir` to
real IR statements. The `#[wgsl]` macro emits compile-time `const _: ()`
blocks that read each listed extension's `MACROS` const and verify every
`Stmt::Macro` name is claimed — so a typo or missing extension is a
compile error (`E0080`), not a runtime error.

**Justification:**
- Composable: multiple extensions stack in `extensions = [A, B, C]`; each
  handles its own macro names. No wrapper-macro monopoly.
- Compile-time safety: `str::PartialEq` is not yet const-stable, so we
  use a hand-written `const fn` byte comparison. `panic!` with a string
  literal IS const-stable and gives a clear `E0080` error naming the
  unclaimed macro. `format!` is not const, so the macro name is baked into
  a per-macro `panic!` string literal.
- Backward-compatible: `MACROS` defaults to `&[]`; existing extensions
  that don't lower macros are unaffected.
- The `args` field is `String` (the syn-free IR crate can't hold
  `proc_macro2::TokenStream`); extensions re-parse with their own `syn`
  dependency. See crabslab issue schell-hw9.1 for the args-representation
  trade-off.

**Why not expression-position macros?** `#[wgsl]` runs before
`macro_rules!` expand, so expression-position macros are untyped black
boxes — the parser can only accept ones it recognizes by name and knows
the return type of (like `get!`/`get_mut!`). Statement-position macros
don't need return types, so they can be passed through as `Stmt::Macro`.
This is why crabslab's `slab_read!`/`slab_write!` are statement macros
(4 args including a dest name) rather than expressions.


### 2026-08-23: Implement all WGSL matrix * vector, vector * matrix, and matrix * matrix combinations

**Problem:**
wgsl-rs only implemented `Mat * Vec` for the three square matrix types
(`Mat2x2f`, `Mat3x3f`, `Mat4x4f`), delegating to glam. The row-vector * matrix
product (`v * m`) was not implemented at all (GitHub issue #152), and neither
were any non-square `Mat * Vec` or any non-square `Mat * Mat` combinations.
glam has no non-square matrix types, so those cases had no glam fallback.

**Decision:**
Implement every WGSL-spec-valid multiplication combination in
`crates/wgsl-rs/src/std/matrix.rs` via three macros:

- `impl_mat_vec_mul!`: all 9 `matCxR * vecC -> vecR` cases. Row i of the
  output is the dot product of row i of the matrix with the input vector.
- `impl_vec_mat_mul!`: all 9 `vecR * matCxR -> vecC` cases. Component i of
  the output is `dot(v, m.columns[i])` (the spec's
  `transpose(transpose(m) * transpose(v))` lowered to column dots).
- `impl_mat_mat_mul!`: all 27 `matKxR * matCxK -> matCxR` cases. Column j
  of the output is `a * b.columns[j]`, reusing the `Mat * Vec` impl.

Square `Mat * Mat` and `Mat * Vec` cases were previously delegated to glam;
they now go through the same macro path as non-square cases for uniformity
and so that all the linear-algebra semantics live in one auditable place.
Scalar * matrix (and matrix * scalar) for the square types still delegate
to glam; non-square scalar multiplication is implemented with a small
`impl_mat_scalar_mul!` macro that multiplies each column vector.

**Justification:**
- Spec-compliant: the WGSL spec (`arithmetic-expr` section) defines all
  three product kinds for every compatible shape combination; wgsl-rs
  should mirror that on the CPU side so the "two worlds" agree.
- GPU-side is trivial: the `#[wgsl]` macro lowers `*` to the WGSL `*`
  operator regardless of operand shapes, so the GPU already handled every
  case correctly. The fix is purely CPU-side trait impls so Rust type
  inference resolves and the CPU `dispatch_workgroups` path matches.
- Macro-based: the three macros keep the 45 total impls compact and ensure
  every combination uses the same computation shape, making it easy to
  audit against the spec. The `:tt` fragment specifier is used for the
  dimension arguments so they can be matched against literal `2`/`3`/`4`
  in the internal helper arms.
- Verified by roundtrip tests: six new `#[wgsl]` compute shader modules
  in `roundtrip-tests` (vec3*mat2x3, vec2*mat3x2, mat2x3*vec2, mat3x2*vec3,
  mat2x3*mat3x2, mat3x2*mat2x3) confirm CPU and GPU outputs agree to within
  ~1e-5 on Apple M4 Max / Metal.

**Why not delegate non-square to glam?** glam 0.30 has no `Mat2x3`/`Mat3x2`/
etc. types, so there is no glam implementation to delegate to. A manual
implementation is required for non-square cases, and using the same manual
path for square cases keeps the code uniform and removes a glam dependency
from the multiplication hot path.

**Performance tradeoff:** moving square `Mat*Mat` and `Mat*Vec` off glam
trades glam's SIMD path for scalar component arithmetic on the two most
common CPU-side matrix ops (`Mat4f * Vec4f`, `Mat4f * Mat4f`). This is
acceptable because the CPU path in wgsl-rs exists primarily to validate
the GPU path in roundtrip tests, not as a hot execution path. Revisit if
CPU matrix math shows up in a profile for a downstream crate.

### 2026-09-15: Module ids derived from crate identity (issue #165)

**Problem:** Every `#[wgsl]` module gets a `u64` id baked into its
`WGSL_SOURCE` static, and the runtime assembler deduplicates imported
sources by that id. Ids came from a per-process `AtomicU64` counter in
the proc-macro. The proc-macro's statics are per rustc invocation, so
the counter restarts at 0 for every crate — and every target — being
compiled. Two modules in different crates routinely shared an id, the
assembler dropped one as a "duplicate" import, and the surviving
module's calls into the dropped one failed with unknown-identifier
parse errors.

**Decision:** Derive the id by FNV-1a-64 hashing the consuming
compilation unit's identity — `CARGO_PKG_NAME`, `CARGO_PKG_VERSION`,
`CARGO_CRATE_NAME`, and `CARGO_BIN_NAME` (for binary targets), each
NUL-separated — and XOR-ing in the per-process counter (see
`wgsl-rs-macros/src/module_id.rs`).

**Justification:**
- Within one compilation unit only the counter varies, and XOR with a
  fixed hash is a bijection in the counter, so ids are *exactly*
  unique — the old guarantee, precisely.
- Across units the identity hash separates ids. Including the crate/bin
  target names (added after PR #173 review) also separates a package's
  lib target from its integration-test and bin targets, which share
  the package identity but each restart the counter; including the
  version separates two semver-incompatible copies of one package,
  which cargo can legally compile into one binary.
- Cross-unit separation is probabilistic, like any 64-bit hash: it
  fails only if two distinct identities hash to values differing by a
  small counter XOR (~2^-64 per pair; the birthday bound bites around
  2^32 modules). Accepted — exact ids would require widening the
  public `u64` id to a string or (crate, path) key. Residual edge:
  two targets of one package with aliasing `CARGO_CRATE_NAME` values
  (e.g. an integration test named exactly after the lib crate).
- FNV-1a is ~10 lines and *stable*: ids are baked into each crate at
  its own compile time, so the hash must not vary between rustc
  versions — which rules out `DefaultHasher`.
- Outside cargo the env vars are absent, and ids degrade to the old
  counter-only scheme, so non-cargo builds behave exactly as before.

### 2026-09-15: Vector `==`/`!=` lowering and `cmp_eq`/`cmp_ne` masks (issue #164)

**Problem:** Rust's `==` on vectors yields a `bool` (elementwise-all,
per `PartialEq`), but WGSL's `==` yields a `vecN<bool>` mask. So
`let x: bool = vec2f(0., 0.) == vec2f(0., 0.);` compiled in Rust but
produced WGSL where a `vecN<bool>` fed a `bool` binding — naga rejected
the shader. Worse, the mismatch was a silent CPU/GPU divergence: an
unannotated `let m = a == b;` is `bool` on the CPU and `vecN<bool>` on
the GPU. No CPU-valid Rust could ever obtain the componentwise mask from
`==`, because `==` *is* `bool` in Rust.

**Decision:** two composed lowerings.
1. A post-monomorphization pass (`wgsl-rs-macros/src/vector_cmp.rs`)
   walks the parse AST and rewrites vector `==` to `all(lhs == rhs)` and
   `!=` to `!(all(lhs == rhs))` when both operands infer vector-typed.
   Inference uses a module symbol table (fn returns, struct fields,
   module consts) plus per-function locals walked in statement order
   with proper scoping; constructors, casts, swizzles, indexing and
   arithmetic propagate types. The inner operator of the `!=` wrap is
   `==`: `all(a != b)` means "every component differs", which is not
   `PartialEq::ne`. Types that cannot be inferred are left untouched
   (fail-open) so CPU-only code keeps compiling and un-inferable
   comparisons behave exactly as before.
2. `cmp_eq(a, b)` / `cmp_ne(a, b)` free functions in std are the
   componentwise escape hatch. They render as the raw WGSL operators
   `(a == b)` / `(a != b)` via a new `BINARY_OPS` table in
   `builtin_lookup`, extended to accept operator entries; the macros
   crate mirrors the table (names reserved against user definitions,
   arity/turbofish checked at parse time). The Rust return type is free
   to vary per impl (an associated `Mask` type — generic over
   `Vec2/3/4<T: PartialEq>`).

**Justification:**
- Post-mono placement means monomorphized generic functions have
  concrete parameter types and get wrapped. Runtime-instantiated generic
  entry-point templates still carry `TypeParam` types when their IR is
  built, so vector `==` inside them is not wrapped — the same known
  limitation as the #160 `!` -> `~` lowering.
- `cmp_eq` lowers at render time, not in the pass: a `FnCall` node can
  never be re-wrapped by (1), so the two lowerings cannot interfere.
- Fail-open beats erroring: today a vector `==` compiles on the CPU via
  Rust's `PartialEq`, and erroring on un-inferable comparisons would
  break working CPU-only code.
- Discovered along the way (not fixed here, separate issue): bool-vector
  types in signatures render as the literal alias `vec2b`, which naga
  rejects as an unknown identifier.
- Tests: `wgsl-rs/tests/vector_equality.rs` (exact-substring pinning of
  both lowerings, naga validation, CPU parity) and a roundtrip-test
  category (`vector_equality`) driving `==`, `!=`, `cmp_eq`, `cmp_ne`
  on GPU vs CPU.

**Review follow-ups (PR #176):** the initial pass failed open on three
operand families it could have inferred, recreating the #164 bug in
narrower shapes: `cmp_eq`/`cmp_ne` results (masks now infer as
`vecN<bool>` of the operands' shape), vector-preserving builtins
(`normalize`, `abs`, `min`, ... now return their first argument's type),
and impl-method calls (`Type::method()` now infers via a
`Type_method`-keyed table built from concrete struct impls). Nested
modules are no longer folded into the enclosing module's symbol table —
their names used to shadow the enclosing module's functions during
inference. The binary-operator rendering now spaces its operator
(`(a == b)`) to match the ordinary Binary arm. One Copilot claim was
verified false: clippy's `let_and_return` does not fire on the repro
(annotated `let` bindings are exempt) and the CI clippy job uploads
SARIF with `continue-on-error` rather than failing on warnings.

**Second review round (PR #176):** inference now also covers `uniform!` /
`storage!` / `workgroup!` linkage values (`get!(VAR)` resolves against the
module's declarations), associated consts (`Vec2f::ZERO` via the type
alias shape, user `impl` consts via the mangled `Type_member` table), and
twelve more vector-preserving builtins (`step`, the hyperbolic inverses,
the bit-manipulation set). One finding is a genuine, documented
limitation rather than a fix: functions imported from other modules
(`use provider::*`) are un-inferable because each `#[wgsl]` module
expands in isolation and the macro never sees the provider's AST —
comparisons of imported call results fail open, same as before this PR.
CI fixes: docs job tripped on un-backticked `vec4<bool>` in doc comments
(rustdoc reads it as an HTML tag); the format job's pinned nightly
enforces `imports_granularity = "crate"`, which merges the new module's
two `use crate::...` statements — stable rustfmt cannot enforce that
option, so this repo's contributors need a nightly toolchain to check
formatting locally.

### 2026-09-17: Feature-gated `serde` impls for `std` math types (issue #147)

Downstream users embedding `wgsl_rs::std` math types in their own structs
cannot add `Serialize`/`Deserialize` for those types themselves — the
orphan rule forbids it — and routing everything through `glam`
conversions (`.into()` everywhere) is friction they reasonably want gone
(GitHub #147, jakkos-net).

Decision: `wgsl-rs` gains a non-default `serde` cargo feature that turns
on `derive(serde::Serialize, serde::Deserialize)` for the plain-data math
types — `Vec2/3/4<T>` (all aliases included) and the nine `MatCxRf`
shapes — via `#[cfg_attr(feature = "serde", ...)]`. The feature forwards
`half/serde` so `Vec2<f16>` and friends serialize out of the box.

Wire format: serde's default derived shape is kept — vectors serialize
as `{"x":1.0,"y":2.0}`, matrices as
`{"columns":[{"x":1.0,"y":2.0},{"x":3.0,"y":4.0}]}` — rather than
hand-rolled tuple or array forms like `glam`'s. The derived form is
self-describing and free to maintain; a compact or glam-compatible wire
format can later ride `serde(with = ...)` helpers without breaking
changes.

Scope boundary: only the plain-data math types gain impls. Textures,
samplers, and storage bindings are runtime handles; `Atomic*`,
`ModfResult`, `FrexpResult` are shader-internal. Those can be follow-ups
if requested.

### 2026-09-18: `Eq`/`Hash` on `VecN<T>` only — matrices stay out

GitHub #161 asked for `VecN`-typed HashMap keys (e.g. `HashMap<Vec3u, _>`).
`Vec2/3/4<T>` now derive `Eq, Hash`, which is safe because derives on a
generic struct emit *conditional* impls (`impl<T: Hash> Hash for Vec3<T>`)
— so `Vec3u`/`Vec3i`/`Vec3b` gain the traits while `Vec3f` keeps neither,
matching Rust's own stance that floats make poor hash keys (NaN/-0.0).
A trybuild compile-fail case pins this: using `Vec3f` as a `HashMap` key
is rejected because `f32: Hash`/`f32: Eq` don't hold.

The same cannot extend to the `MatNxMf` types: WGSL matrices are `f32`-only
(there are no integer matrices in the spec), so the Rust-side types are
concrete `f32` structs, not generics. `f32` implements neither `Eq` nor
`Hash`, so deriving either would not compile, and hand-writing the impls
would reintroduce exactly the footgun the conditional bound avoids.
If integer-bearing matrix keys are ever wanted, the path is a generic
`Mat<T>` — a nontrivial refactor with no WGSL counterpart, and out of
scope.

### 2026-09-20: Binding stage visibility is resolved transitively from entry-point call graphs

**Problem.** The wgpu linkage analysis computed per-binding `ShaderStages`
visibility by scanning only entry-point function bodies for identifier
references. A binding used only inside a helper fn called from an entry
point resolved as "unreferenced", fell back to the `COMPUTE` default, and
vertex/fragment pipeline creation then failed with "Visibility flags
don't include the shader stage" (wgsl-rs#177).

**Decision.** Visibility is now resolved per entry point by a reachability
walk over the module's fn call graph. Every function (entry point, helper,
and impl methods, under their mangled `Type_method` render names) records
its referenced value identifiers and its call edges, and each entry point
unions in the identifiers of every function it transitively calls.
`collect_refs_in_stmt` / `collect_refs_in_expr` record `Expr::Ident`
references and `Expr::FnCall` callee paths in separate sets, so the walk
discovers helper chains while a local (or parameter) shadowing a
helper-fn name is not mistaken for a call.

A whole-module per-stage scan was rejected: it would over-broaden
visibility (a helper used only by an unused fn would still leak its stage),
which can force demands like `VERTEX_WRITABLE_STORAGE` that most users don't
want.

The `COMPUTE` default in `visibility_for` for declared-but-unused bindings
is kept — see its doc comment for that earlier decision.

### 2026-09-20: Fully parenthesized binary expressions in WGSL rendering (issue #159)

**Problem:** Rust and WGSL disagree about the relative precedence of the
comparison operators and the bitwise/shift operators. Rust binds
`& ^ | << >>` tighter than `== != < > <= >=`; WGSL binds the reverse.
The renderer emitted `Expr::Binary` flat (`lhs op rhs`), so a Rust tree
parsed as `(0 & 0) == 0` was emitted as `0 & 0 == 0` — which WGSL
re-parses as `0 & (0 == 0)`, a type error under naga (issue #159). The
same flat-rendering class silently miscompiled `-(a + b)` into `-a + b`.

**Decision:** always parenthesize. `Expr::Binary` renders as
`(lhs op rhs)` — parens are the universal disambiguator and preserve
the Rust parse tree exactly, in every context (child of a unary, cast,
array indexing, or swizzle). Full parenthesization was chosen over a
precedence-aware renderer (emitting parens only when the child's WGSL
precedence would re-bind) because correctness on a P1 bug outweighs
output polish; the precedence-aware variant remains a possible
follow-up. To keep idiomatic explicit Rust parens from doubling up
(`!(a & b)` is `Expr::Paren(Binary)`), the `Paren` arm unwraps when its
inner expression is itself a `Binary`, which now brings its own parens.
The `cmp_eq`/`cmp_ne` builtin lowering (#164) already parenthesized its
emission, so the renderer is now uniformly parenthesized. Coverage:
unit tests pin `(lhs op rhs)` and `-(a + b)`; the `binary_ops_example`
module gained a `test_precedence` entry point with the issue repro; the
roundtrip suite gained `bit_precedence_u32` (bitwise/shift vs
comparison on both worlds — the logical operators do not diverge
between Rust and WGSL, so the coverage lives in `bit_manipulation`).

### 2026-09-21: Literal-suffix inference runs at the deshadow slot (wgsl-rs#145)

**Problem:** Rust infers unsuffixed integer literals from context (`0` is
`u32` when the return type is `u32`), but WGSL defaults them to i32 through
polymorphic builtins — `select(0, 1, data)` in a `u32` context compiles in
Rust and fails naga validation (issue #145, discovered during crabslab
`SlabItem` development). Bare `Lit::Int` nodes reach the renderer from four
distinct sources: the user's source (preserved as-is by `#[wgsl]`), runtime
const substitution (`substitute_consts_in_items` inserts `Lit::Int` with an
empty suffix), runtime type substitution (`substitute_types` /
`substitute_items`), and extension lowering (`WgslExtension::modify_ir`).
No compile-time placement can see all four.

**Decision:** the suffix pass lives in `wgsl-rs-ir` (like `deshadow`) and
runs exactly where deshadow already runs — on freshly built and
substituted IR, immediately after `deshadow_*` and immediately before
`render_*`. Three call sites: `Source::collect` (wgsl-rs/src/lib.rs),
`instantiate_template_into` (items-level, for cross-source templates,
mirroring `deshadow_items`), and `analyze_ir_module`
(wgsl-rs/src/linkage/wgpu.rs — the linkage stores the suffixed IR, so
`WgpuLinkage::wgsl_source` renders it as-is).

Rejected alternatives: running in the macro-emitted constructors or
`instantiate` (builder.rs) — misses runtime substitution and extension
lowering, and would need every emitted call site regenerated. Running
inside `render_module` — the renderer is pure `&Module` (and renders
template placeholder modules too); inference is a whole-module mutation
and belongs in the pipeline, not the emitter.

**Semantics:** a scope-tracking walk propagates expected types from anchors
(function return types, `Local.ty`, const items, assignment and compound
assignment RHS, array/struct/vector constructors, casts, builtin and
user-function call args, binary operands) down to leaf literals, writing
Rust-style suffixes (`u32` / `i32` — the forms `render` already translates)
only onto empty-suffix ints with a concrete scalar expectation. Only empty
suffixes are written, so the pass is idempotent and re-runnable. Type
positions (`Type::Array.len`, `Expr::ZeroValueArray.len`) are never
suffixed — WGSL wants abstract integers there. Floats are out of scope:
WGSL abstract-float coerces, and Rust cannot place an unsuffixed int in an
f32 context without an explicit conversion call. Ordering with deshadow:
suffix runs after — deshadow is the name authority (it renames declarations
and uses consistently, so either order is correct, but one order is
specified).

### 2026-09-21: Suffix pass coverage extended to `instantiate` and `Module::wgsl_source` (review follow-up)

**Problem (review of the #145 PR):** the deshadow-slot wiring covered
`Source::wgsl_source` and the linkage path, but three public paths still
emitted un-normalized IR: the macro-emitted `instantiate::<…>()`
returns a concrete module whose callers (and the generated validation
tests, which call `render_module` directly) rendered bare literals;
`Module::wgsl_source` was a pure render of possibly-substituted IR; and
each source chunk was suffixed in isolation, so calls to *imported* user
functions had no signature to anchor from.

**Decision:** the emitted `instantiate` applies `suffix_module` after
its substitutions (builder.rs) — so every module flowing out of the
generic path is normalized; `Module::wgsl_source` clones, suffixes, and
renders (`render_module` itself stays a pure emitter, per the original
placement decision); and `Source::collect` threads a fn-signature
accumulator (`ir::fn_signatures` / `ir::suffix_module_with_imports`)
through its depth-first import walk — imports render first, so every
source suffixes with all ancestor signatures seeded, and a caller's own
signatures shadow imported ones, matching Rust name resolution. Impl
associated consts (`ImplItem::Const`) anchor from their declared types
like module-level consts. The lookup environment's global fallback
covers module consts and linkage declarations (uniforms, storage,
workgroup vars) — uses lower to `Expr::Ident`, so
`get_mut!(OUTPUT)[0] = …` anchors from the declared buffer type. Cross-source template instantiation seeds from
the same accumulator (`suffix_items_with_imports`), and each instantiated
template publishes its renamed signatures (`fn_signatures_in_items`) for
later chunks — dependency templates are instantiated first, so
template-to-template calls are covered too. Imported struct-constructor
field types are not threaded across chunks; WGSL's abstract-integer
coercion keeps those valid, so the unsuffixed fields are a documented
cosmetic gap.

### 2026-09-22: The suffix pass is an anchoring pass, not a type checker

**Problem:** five review rounds on the #145 PR each surfaced new gaps in
the suffix pass's partial inference — missing environment entries
(imports, linkage declarations, associated constants), missing node
kinds in the type oracle (`expr_ty`), and missing propagation paths
(selectors, unaries, indexed bases, unannotated locals). Each finding
was real, and several were genuine invalid-WGSL bugs; but the pattern
has a single root cause: the pass emulates type inference with ad-hoc
per-node rules, and any node kind or environment entry those rules do
not cover is a latent review finding.

**Decision:** land the current coverage — the signature registry carries
return types (`FnSig`), un-annotated locals register a type provable
from their initializer, and associated constants register under their
mangled render name — and draw the boundary explicitly: the pass
anchors literals where a type is provable; it is not a type checker.
Contexts it cannot prove must render *valid* WGSL with bare literals —
WGSL's abstract-integer coercion is the safety net, and bare literals
only break validity through polymorphic overload resolution, which the
builtin-group rules cover. If future review rounds surface more
validity-class gaps, the fix is a follow-up PR consolidating the walk
into a proper bottom-up `infer(expr) -> Type` over one environment
struct — not another round of per-node patches inside this PR.

### 2026-09-22: Bottom-up infer for the suffix pass

**Problem:** the suffix pass's type resolution lived as
`SuffixPass::expr_ty`, a partial oracle ending in a `_ => None`
catch-all. Seven review rounds on the #145 PR each surfaced new gaps in
it — every `Expr` variant or `Type` shape the oracle did not cover was
a latent review finding (the last one, vector/matrix indexing, became
wgsl-rs#196). The environment fields (scopes, globals, structs,
fn_sigs) were interleaved with walk state on `SuffixPass`, so adding
knowledge meant editing the walker.

**Decision:** consolidate the pass's type knowledge into a `TypeEnv`
struct — scope stack, module globals, struct registry, fn signatures,
collected once per module plus any imported signatures — exposing
`infer(&self, expr: &Expr) -> Option<Type>`, the complete bottom-up
oracle. The match over `Expr` is exhaustive with no catch-all: every
variant either has a derivable rule or an explicit `None` with a
comment naming why, so adding an `Expr` variant is a compile error
until someone consciously decides whether it anchors. `Option<Type>`
rather than an in-enum `Type::Unknown` keeps the shared IR vocabulary
unpolluted and composes with `expect`'s existing `Option<&Type>`
top-down contract, which is unchanged — the mutation walk still
propagates expectations and delegates upward questions to
`env.infer`. `None` keeps its boundary meaning from the entry above:
"unprovable — do not anchor", never a guess.

The consolidation closed the known gap class structurally: the
`ArrayIndexing` rule now resolves vector bases to their scalar element
and matrix bases to a column vector (`m[i][j]` recurses through the
vector case — the wgsl-rs#196 fix), and `Deref` resolves the pointee
of a provable `Type::Ptr`. Abstract forms (`scalar_ty: None`) and
external builtins (texture sampling, atomics, derivatives — no
signature table) stay explicitly `None`.

### 2026-09-23: Cross-source suffixing threads the whole type environment

**Problem:** the cross-source accumulator seeded into each chunk's
suffix pass carried only user-function signatures
(`HashMap<String, FnSig>`). A consumer chunk suffixing in isolation
could not see imported linkage declarations —
`get_mut!(IMPORTED_OUTPUT)[0] = select(0, 1, cond)` stayed bare, the
wgsl-rs#145 bug class in cross-source form — nor imported
module/associated consts (`min(LIMIT, 0)`) nor imported struct
definitions (a select inside an imported constructor's field). The
2026-09-21 entry had recorded the struct-constructor part as a
cosmetic gap; with polymorphic builtins inside imported constructors
it is a validity gap.

**Decision:** the accumulator is now `TypeImports` — globals (module
consts, linkage declarations, associated consts under mangled render
names), struct definitions, and fn signatures — harvested per source
and per instantiated template (post-rename) via `ir::type_imports` /
`ir::type_imports_in_items`, threaded depth-first through
`Source::collect` and `instantiate_template_into`. Each chunk suffixes
with every ancestor's types seeded, and its own declarations shadow
imported ones, matching Rust name resolution. The fields are opaque
outside the crate (construct via the harvest fns, combine via
`TypeImports::extend`), keeping the shared vocabulary unpolluted; the
signature-only entry points (`fn_signatures*`, `*_with_imports`)
remain for direct-use compatibility.

### 2026-09-22: Trait-path method turbofish stays rejected; docs point at QSelf

**Problem:** `book/src/generics/generic-structs.md` showed
`Zeroable::zero::<[u32; 4]>()` — turbofish on the *method* segment of a
trait path — as the way to call a complex-type trait impl, but the parser
rejects that form ("generic arguments on the method segment are not
supported"). The example was stale: the only working spellings were the
generic-function route (`fn go<T: Trait>() -> T { T::zero() }` then
`go::<[u32; 4]>()`).

**Decision:** Keep the rejection. Now that direct QSelf call syntax is
supported (#131, PR #193), `<[u32; 4]>::zero()` covers the use case with a
single syntax per operation, and accepting a second spelling
(`Trait::method::<T>()`) would add parser surface for no new capability.
The doc example now uses the QSelf form, the parser's error message points
callers at it, and a trybuild compile-fail test pins the rejection.
Turbofish on the *type* segment (`Pair::<f32>::first`) and free-function
turbofish (`go::<T>()`) remain supported as before.

### 2026-09-22: Modules whose only generics are impl blocks run the full
monomorphization pipeline

**Problem:** `run()` gated discovery, instantiation, and `apply` on
`has_templates`, which counted only generic *functions* and *structs*. A
module whose only generics are impl templates (`impl<T> Trait for [T; 4]`
with concrete callers) skipped the pipeline entirely: the generic impl
stayed in the item list and rendered raw with `__TP{N}__` placeholders
(`fn _2array_T_4_zero() -> array<__TPT__, 4>` calling the nonexistent
`T_zero()`), while its call sites referenced instantiations that were
never generated. The old doc example never exposed this because the
parser rejected its trait-path turbofish form before monomorphization;
the merged QSelf form gets past parsing and surfaced the gap.

**Decision:** `has_templates` now also counts `array_impl_templates` and
`impl_templates`, so impl-only-generic modules get the same treatment as
function/struct-only ones: templates removed, instantiations generated,
names rewritten. Regression test added to `generic_array_impl.rs` pinning
the documented generic-impl-plus-QSelf-caller form with an impl-only
module (no generic functions).

**Call-site discovery (Copilot PR review follow-up):** counting the impl
maps in `has_templates` was necessary but not sufficient —
`discover_instantiations` reached array-impl templates only through
`visit_type` on *type positions* (signatures, locals), and `walk_expr`
never visits a QSelf path's retained type. A caller like
`fn caller() -> u32 { <[u32; 4]>::value() }` — where the array type
appears nowhere else — had the generic impl removed by `apply` while the
instantiation its call referenced was never emitted. `MonoCtx::visit_expr`
now routes the retained `qself_ty` through `visit_type`, so the concrete
QSelf type triggers array-impl / struct instantiation from the call
itself; types still containing type parameters fall through
`visit_type`'s concreteness gates and are resolved transitively when the
enclosing template is instantiated. The regression module gained the
scalar-returning caller, which previously had nothing to piggyback on.

The scalar-returning regression then exposed a second pre-existing gap:
`instantiate_array_impl`'s dedup set was keyed by the mangled self type
alone (`array_u32_4`), so with *several* impls targeting the same array
type (`impl<T> Zeroable for [T; 4]` and `impl<T> Valued for [T; 4]`), the
first instantiation marked the self type seen and every further impl was
silently dropped. The seen-key now identifies the impl block by its
member names (methods, consts, assoc types — the trait path is discarded
by design, and impls whose members all share a name would collide in
reserved-names mangling regardless), so each distinct impl instantiates
once per concrete self type.

### 2026-09-23: Bool vectors render as `vecN<bool>` — never a `vecNb` shorthand

**Problem:** `write_type` emitted every known-scalar vector as the WGSL
shorthand (`vec4f`, `vec4i`, ...) via `scalar_short`, and
`scalar_short(Bool)` returned `"b"` — producing `vec2b`. The WGSL spec
predeclares f/i/u vector aliases only; `vecNb` is an unknown identifier
to naga (wgsl-rs#169). The gap had been noted as a separate issue during
the #164 `cmp_eq`/`cmp_ne` mask work: bool-vector params and let
annotations (`let x: Vec2b = vec2b(false, false);`) broke module
validation while constructors already lowered correctly through
`builtin_lookup`'s `("vec2b", "vec2<bool>")` entry — so the bug only
showed in type position.

**Decision:** in the `Type::Vector` arm of `write_type`, `Bool` renders
the generic form (`vec2<bool>`) instead of a shorthand suffix; numeric
shorthands and the abstract `vecN` (unknown scalar) are unchanged. The
issue suggested emitting `alias vec2b = vec2<bool>;` into the generated
WGSL, but direct rendering was chosen: it matches the constructor
lowering (already `vec2<bool>(...)`), needs no alias-emission plumbing or
per-module usage scan, and cannot collide with user identifiers.
`type_base_name` keeps the `"b"` suffix for mangling — those are
identifier fragments, not type references, and mangled names are valid
WGSL identifiers either way.

**Tests:** `render::tests::renders_bool_vector_as_generic_form` and
`renders_numeric_vector_shorthands` pin the render; the pinned
`builtin_shorthand_types_still_parse_in_type_position` table in
`wgsl-rs-macros` now expects `vecN<bool>` for the bool rows.

### 2026-09-24: `filterable` is a binding property on `ItemTexture`, not a type variant

**Problem:** `WgpuLinkage` hard-coded `TextureSampleType::Float {
filterable: true }` for every f32-sampled texture binding (wgsl-rs#171), so
binding a texture with a non-filterable format (e.g. `R32Float`) to
`texture!(group(0), binding(0), MY_TEX: Texture2D<f32>);` failed wgpu's
bind group validation. The backing format is unknown at macro time, so the
generated layout cannot infer it.

**Decision:** filterability lives on `ir::ItemTexture` as a `filterable:
bool` (default `true`) rather than on `Type::Texture`. It is a *host
binding layout* property — WGSL has no unfilterable variant of
`texture_2d<f32>`, so the rendered WGSL is unchanged; only the generated
wgpu bind group layout reads the flag. The `texture!` macro exposes it
with a trailing `, unfilterable` token. Rejected alternatives: a distinct
`UnfilterableTexture2D<f32>` Rust/IR type (would ripple through
`Type::Texture`, substitution/mangling, CPU `std` types, and every texture
builtin, with no WGSL analog to justify it) and a `#[unfilterable]` Rust
attribute (proc macros cannot see outer attributes, so standalone
`texture!` declarations would silently drop it — only in-module
declarations could work).

### 2026-09-25: Non-filtering samplers reuse the texture `filterable` pattern

**Problem:** after wgsl-rs#171, unfilterable texture bindings could be
declared but not sampled: `WgpuLinkage` declared every non-comparison
`sampler!` binding as `SamplerBindingType::Filtering`, and wgpu rejects
that pairing with `Float { filterable: false }` at pipeline validation.
The manual documented `texture_load` as the only path (wgsl-rs#201).

**Decision:** samplers mirror the 2026-09-24 `filterable`-on-`ItemTexture`
decision exactly: a host-side `filterable: bool` on `ir::ItemSampler`
(default `true`) exposed through a trailing `, unfilterable` token on
`sampler!`. WGSL has no non-filtering variant of `sampler`, so the
rendered WGSL is unchanged; the flag only selects
`SamplerBindingType::NonFiltering` in the generated bind group layout.
The token is rejected on `sampler_comparison` declarations, whose layout
is always `Comparison`. The CPU sampler is untouched: a non-filtering
GPU sampler is nearest-only by definition, which is exactly
`SamplerState::default()`.

### 2026-09-25: Backward loop-variable inference is a probe, not a constraint solver (wgsl-rs#154)

**Problem:** `for i in 0..1 { let x: u32 = i + 1; }` compiled as Rust —
rustc infers `i: u32` backward from the body — but rendered invalid
WGSL: the suffix pass inferred the loop variable's type only forward
from the range bounds, so a fully-bare range left the variable
untyped, WGSL concretized it to i32, and the body's `1` (anchored u32
by the `let`) rendered as `i + 1u`, which naga rejects as an i32+u32
add. This was the original #154 repro; the typed-bound forms
(`0..1u32`, `0u32..1u32`) were already covered by the forward rule.
A blanket error or warning on bare bounds was rejected: bare i32 loops
are idiomatic and working (`for i in 0..16` in the roundtrip corpus),
parse-time placement cannot see template or runtime-substituted bounds
(the 2026-09-21 deshadow-slot decision), and rustc accepting the
source means a diagnostic would enshrine the two-worlds divergence as
policy instead of fixing the bug.

**Decision:** extend `walk_for` with a probe — the pass stays an
anchoring pass, never a type checker. When neither bound proves the
variable's type, the body is walked once with the variable registered
as an unprovable scope binding and its name pushed onto a probe frame;
`expect`'s identifier case records every concrete `u32`/`i32`
expectation that lands on the name, targeting the innermost matching
frame so same-name shadowing records to the shadowing loop. Unanimous
anchors adopt the type: the bounds get suffixed and the body re-walks
with the variable typed (idempotent — only empty suffixes are ever
written). Conflicting anchors (source that would not have compiled as
Rust) or none leave the loop bare, preserving the "unprovable — do
not anchor" boundary from 2026-09-22. Shift and shift-assign counts
never pin the variable, mirroring rustc (u32 in WGSL but independently
typed in Rust — `x << i` compiles with an i32 count). Recording also
requires the
scope lookup to resolve the name unprovable, so an adopted variable on
the body re-walk and inner shadowing `let`s never record. The PR review
tightened casts further: the pass's pre-existing cast-target
expectation (`5 as u32` suffixing the literal to `5u`) suffixes
mixed-type operands invalid — `(i + 1) as u32` with an i32 loop
variable rendered `u32(i + 1u)`, an i32+u32 add naga rejects — and
rustc infers cast operands independently of the target anyway (the
literal falls back to i32), so cast operands are walked bare and
anchor only through their own typed siblings.

Known one-hop limits, consistent with the pass's design: transitive
anchoring (`let y = i; let x: u32 = y + 1;`) and array indexing
(`a[i]` anchors nothing; index positions rely on abstract-int
coercion) do not pin the variable — indexing with a bare-range loop
variable remains invalid WGSL and needs its own decision, as does the
WGSL-side shift-count typing when the count is the variable itself.

### 2026-09-25: Non-depth sampled textures take `f32` levels only; cube gather reuses the 2D gather (wgsl-rs#157)

**Problem:** `TextureSampleLevel<_, i32>` and `<_, u32>` existed for
`Texture1D<f32>`, `Texture2D<f32>`, `Texture3D<f32>`, and `TextureCube<f32>`,
but the WGSL spec only permits integer levels on *depth* textures. The
runtime's trait impls are the Rust-world type checker — this is the
mechanism behind "Rust type system catches all WGSL errors" (see
2025-12-27) — so these impls let Rust-world code compile while the
rendered `textureSampleLevel(tex, s, coords, 1u)` failed WGSL
validation. The `texture_cube<ST>` and `texture_cube_array<ST>`
`textureGather` overloads (`ST` in {f32, i32, u32}) were also missing
entirely.

**Decision:** delete the integer-level impls; only `TextureSampleLevel<_, f32>`
remains for non-depth sampled textures (depth textures keep their
integer-level overloads per the spec — this crate does not expose them).
For gather, the 4-texel gather logic (address modes, `floor(u*w - 0.5)`
texel selection, clamping, and the spec's `(u_min,v_max), (u_max,v_max),
(u_max,v_min), (u_min,v_min)` component order) moved from the
`Texture2D<f32>` impl into a generic `gather_texture_2d` helper.
`TextureGather<Vec3f>` for `TextureCube<f32/i32/u32>` and
`TextureGatherArray<Vec3f, u32|i32>` for `TextureCubeArray<f32/i32/u32>`
layer on top: `select_cube_face` maps the direction to a face and
projected `(u, v)`, then the shared helper gathers from that face's 2D
data. This mirrors the sampling side, where `sample_texture_cube` already
delegates to `sample_texture_2d`, and keeps one gather code path for all
texture kinds. Integer sampled types return `Vec4i`/`Vec4u`, and i32
array indices clamp negatives to 0 the same way the existing i32-index
sample impls do.

**Known divergence (cube face edges):** the GPU roundtrip test (Metal,
`advanced_cube_gather`/`advanced_cube_array_gather`) exposed that GPU
cube `textureGather` fetches texels that fall past a face edge
*seamlessly* from the adjacent face (standard cube-map hardware
behavior, matching the spec's "handled as in ordinary texture sampling"),
while this crate's CPU clamps within the face — for gather and for
`textureSample` alike, since `sample_texture_cube` delegates to the
face-clamping 2D path. The two worlds agree bit-exactly whenever the 2x2
gather footprint stays inside the face; the roundtrip sweep keeps
directions in the face interior for that reason. Matching the seamless
behavior would require per-texel re-projection through the inverse cube
transform for gather and cross-face bilinear interpolation for
`textureSample` — a follow-up of its own; cube *corners* (footprint off
the face on both axes) are additionally hardware-ambiguous (observed: a
component-2 gather returning a value not present in any face's blue
channel).

### 2026-09-26: `load!` — value semantics for module variables (wgsl-rs#86, #153)

**Problem:** `get!(VAR)` returns a `ModuleVarReadGuard<T>` on the CPU, so
uniform reads in expressions needed guard bridging — `f32(get!(U_TIME))`,
`vec2f(get!(U_RESOLUTION).x(), get!(U_RESOLUTION).y())` — and the bridge
rendered as identity constructors in WGSL. Worse, `*get!(VAR)` (the natural
Rust spelling for dereferencing the guard) compiled fine but rendered
`*VAR`, which wgpu rejects because module vars are value references in
WGSL, not pointers (wgsl-rs#153).

**Decision:** add a `load!` macro alongside `get!`/`get_mut!`. On the CPU it
copies the value out of the read guard (`{ let v = *get!(X); v }`, so the
value type must be `Copy`); in WGSL it renders the bare variable name, so
`load!(U)` works directly in arithmetic with no bridge. `get!`/`get_mut!`
keep their guard semantics — borrow-style uses like `&get!(A)` for atomics
and `get!(SLAB)[idx]` indexing still work as before. Both `load!(VAR)` and
`load!(VAR, T)` forms exist, mirroring `get!`.

### 2026-09-26: `load!` targets are validated at expansion time; generics fail open

**Problem:** without checks, `load!` could target bindings whose WGSL
counterpart is not a loadable value — textures and samplers (handles),
`Atomic<T>` values (WGSL requires `atomicLoad`), runtime-sized arrays
(not copyable) — and each of these compiled fine, then failed wgpu
validation at runtime. The same bug class as wgsl-rs#153: Rust code that
compiles must not produce invalid WGSL (see 2025-12-27).

**Decision:** validate `load!` targets in a dedicated pass
(`load_validation.rs`) that runs after monomorphization, over the module
body and every template body. A module-var table (name → kind + declared
type) is built from the declarations; `load!` idents that resolve in the
table are checked for binding kind (texture/sampler → error) and type
shape (`Atomic`/`RuntimeArray` → error with the WGSL-correct alternative
in the note). Unknown idents error too — unless the module imports
another wgsl module (the prelude import `use <crate>::std::*` does not
count), in which case the ident may be an imported module variable that
the table cannot see, so validation fails open.

Generic declarations (`uniform!(..., FRAME: impl Convert<f32>)`) with
`load!(FRAME, T)` also fail open: the concrete type is only known at
instantiation, and the `validate_with_instantiation_types` auto-test plus
runtime wgpu validation backstop those cases. The two-argument form's
type argument is still checked syntactically at its outermost
constructor (`load!(BINS, RuntimeArray<f32>)` → error;
`load!(BINS, Vec4<T>)` → allow). These checks are a footgun net, not a
type system. One-argument `load!` on a generic variable errors with
"use the two-argument form" — clearer than rustc's method-not-found. The
two-argument form on a *concrete* variable is rejected the same way (it
has no `get_typed` on the CPU side, so it would fail to compile there
regardless).
Note: wgsl-rs only supports `read_only`/`read_write` storage access
modes (no write-only), so no access-mode check is needed — every
`storage!` declaration is readable.

### 2026-09-26: Guard-artifact derefs are elided; value-local derefs are compile errors (wgsl-rs#153)

**Problem:** `*get!(VAR)` compiles on the CPU (the guard derefs to `T`)
but rendered `*VAR` in WGSL — module variables are value references, not
pointers, so wgpu rejected the shader ("the operand of the `*` operator
must be a pointer"). The same applied to the left-hand side
(`*get_mut!(VAR) = v`) and through a local (`let u = get!(U); *u`). In
each case Rust code that compiles produced invalid WGSL — the bug class
the 2025-12-27 decision forbids.

**Decision:** a deref whose operand is a linkage accessor
(`get!`/`get_mut!`/`load!`, one- or two-argument) is a Rust-side guard
artifact: it is elided at IR conversion and the bare variable reference
is emitted instead, on both sides of an assignment (`*get!(U)` renders
`U`; `*get_mut!(DATA) = v` renders `DATA = v`). Real WGSL pointers —
`&expr` references (including the atomics pattern
`atomic_load(&get!(A))`) and `ptr!` — are untouched. Dereferencing a
*local* that provably holds a module variable value (bound via
`get!`/`get_mut!`/`load!`, or `*get!(VAR)`) is a compile error whose
note points at `load!`; locals of unprovable shape (parameters, calls,
names shadowed with mixed shapes) fail open — wgpu validation is the
backstop. Rejected alternatives: a `store!(VAR, v)` macro (larger API
surface; the natural Rust spelling now works), making `get!` return `T`
directly (breaks borrow-style atomics and indexing), render-time type
checks (local-value typing lives in the macro crate, which also gives
better spans).

Notably, the validator caught latent invalid WGSL in an existing
`skip_validation` template test (`generic_linkage_specialization`):
`let mut bins = get_mut!(BINS, T); *bins = T::zero();` had been
rendering `*bins` all along. It now assigns through the accessor:
`*get_mut!(BINS, T) = T::zero();`.

### 2026-09-30: Associated type aliases on array impls mirror the struct path (wgsl-rs#144)

**Problem:** PR #143 monomorphized `ImplItem::Type` aliases for generic
struct impls but left the array-impl branch (`instantiate_array_impl`) a
no-op — the alias was silently dropped, and any `Type::AssocType`
reference to `[T; N]::Array` failed to find a WGSL alias at render time.

**Decision:** Mirror the struct emission, with one divergence: the
synthetic impl block carries the concrete `Type::Array` as its self type
instead of a `Type::Struct` holding the mangled name. `ir_convert`
already mangles concrete array self types and the IR renderer composes
alias names and `Type::AssocType` reference names from the same mangled
components, so the alias and its references agree with no renderer
changes. The parse-side assoc-type resolution pass
(`resolve_assoc_types`) also gained a `Type::Array` arm in
`type_name_for_assoc`, keyed by `mangle_type`, so array-based
projections resolve to concrete types in signatures like struct-based
projections do rather than rendering as symbolic alias names.

### 2026-09-30: Ship the beta as a semver pre-release (`0.1.0-beta.1`), not plain `0.1.0`

**Problem:** NLnet M1's deliverable is explicitly a *beta* release, but
every manifest sat at `0.1.0`, which reads as a normal release. Shipping
`0.1.0` now would also permanently burn that version slot on a beta;
crates.io has no take-backs.

**Decision:** All five publishable crates (`wgsl-rs`, `wgsl-rs-ir`,
`wgsl-rs-macros`, `wgsl-rs-layout`, `wgsl-rs-layout-macros`) bump to
`0.1.0-beta.1` and publish together at that version, in dependency order.

- The pre-release names the milestone honestly and leaves room to iterate
  (`beta.2`, `beta.3`, ...) on the same train before a clean `0.1.0` marks
  the eventual stable.
- One shared version keeps the inter-crate path-dep requirements a single
  story.
- Tradeoff accepted: cargo will not resolve a bare `wgsl-rs` requirement to
  a prerelease, so early adopters must pin `=0.1.0-beta.1` (or `cargo add
  wgsl-rs@0.1.0-beta.1`). For a beta whose consumers are known early
  adopters, that friction beats a misleading version number.
- MSRV: `rust-version = "1.87"` on all five, driven by wgpu/naga 29
  (both declare `rust_version = "1.87"`; edition 2024 alone would need only
  1.85).

### 2026-10-12: Variant attributes are preserved in the IR; `#[default]` synthesizes a `default()` method

Problem: `ir::EnumVariant` carried only `name` and `discriminant`, so
variant attributes were dropped at parse time. Nothing downstream could
see `#[default]` — which matters because enum deserializers need an
unknown-discriminant fallback, and the CPU-side fallback (`Default::default()`)
disagrees with any fallback an extension might invent on its own. The
concrete consumer is crabslab's `SlabItemExt` (GPU enum slab serialization).

Decision, in three parts:

- **Information**: `ir::EnumVariant` gains `attrs: Vec<Attribute>`,
  populated via the existing `syn_attrs_to_ir`. This closes the one gap
  in the "attrs exist for downstream inspection" doctrine — enums,
  structs, fns, and modules already preserved attrs; variants did not.
- **The default value**: wgsl-rs synthesizes, for an enum carrying
  `#[default]`, an inherent impl rendering as
  `fn Kind_default() -> Kind { return Kind_Alpha; }`. The method —
  not a const — matches the Rust calling convention, so
  `Kind::default()` inside a `#[wgsl]` module works in both worlds:
  the GPU renders the mangled call, the CPU resolves through the
  `Default` trait impl generated by `#[derive(Default)]` — which the
  `#[default]` attribute requires — that the
  method mirrors. A const would have been usable only in wgsl-rs
  spelling; nothing needs the default in a const-expression context.
- **The policy stays downstream**: what an unknown discriminant falls
  back to (when to call `default()`, whether to call it at all) is a
  consumer decision — wgsl-rs only guarantees both worlds agree on
  what the default value *is*.

Justification for synthesizing at parse (items_from_parse) rather than
render: IR items remain the source of truth and rendering stays a pure
emitter, matching how the enum's alias + variant consts lowering
predates this.

Limitations documented in the manual: trait-qualified calls
(`Default::default()`) cannot resolve at GPU call sites (the parser
drops trait paths; no call-site type inference) — the supported
spelling is `<Type>::default()`. A module global of the same mangled
name (a free `fn Kind_default()`, an impl method named `default` on
the same type, a variant named `default`) is rejected at expansion
time with an error naming the colliding kind, rather than rendered
twice and failing WGSL validation far from the cause — a check that
lives with the synthesis (`ensure_default_name_is_free`) because
monomorphize's `reserved_names` pass runs before synthesis and does
not cover impl-method mangled names. Synthesis happens only when
`#[default]` is present; enums without it are untouched.

Semver: additive IR field plus new synthesis — next beta bump, which
crabslab needs (its extension is the consumer that motivated this).

### 2026-10-14: Versioned wgpu linkage crates

**Problem.** wgpu linkage output is wgpu *types* (`BindGroupLayout`,
`ShaderModule`, `VertexState`, ...), and wgpu majors are semver-
incompatible: a `BindGroupLayout` from wgpu 29 and one from wgpu 30 are
distinct, non-interoperating types in the same build. Linkage lived
inside `wgsl-rs` behind a `linkage-wgpu` feature with a single optional
`wgpu` dependency, so a crate can pin exactly one major — every user was
forced onto whatever `wgsl-rs` happened to pin, and users on the other
major could not use linkage at all. Cargo features cannot fix this:
features are additive, so two graph members requesting different majors
both compile the one in-crate module, and the single optional `wgpu`
dependency resolves to exactly one major — features cannot select a
dependency's version. Separate crates can: cargo resolves
semver-incompatible majors as distinct graph nodes (this PR's lockfile
holds wgpu 29 and 30 simultaneously).

**Decision.** Linkage generation moves out of `wgsl-rs` into versioned
crates, one per supported wgpu major:

- `wgsl-rs-linkage-wgpu-v30` owns the canonical implementation (the
  former `crates/wgsl-rs/src/linkage/wgpu.rs`) and compiles it against
  `wgpu = "30"`, re-exporting `pub use wgpu` so consumers get every
  produced type from one path.
- `wgsl-rs-linkage-wgpu-v29` compiles *the same source* against
  `wgpu = "29"` — the version crates keep byte-identical copies of the
  canonical file, and `cargo xtask ci linkage-matrix` fails if they
  drift. (A `#[path]` include of the v30 crate's file worked in the
  workspace but cannot resolve inside a published package: registry
  tarballs are self-contained, and cargo's package verification failed
  on it. A version crate forks its copy only when a wgpu major actually
  diverges from the template; first divergence found so far: wgpu 30's
  `RequestAdapterOptions` gained `apply_limit_buckets`, but that was in
  test code, not the template.)
- `wgsl-rs-linkage-wgpu` is the facade: default features pull only the
  latest major and re-export it at the crate root ("`linkage-wgpu`
  implies the latest one"); each older major is a feature-gated `vNN`
  module. Gating keeps users compiling only the wgpu they use — wgpu is
  minutes of build time. Both majors may be enabled at once (feature
  unification); the modules coexist with distinct, incompatible types,
  and the root always re-exports the latest.

The facade cannot live inside `wgsl-rs`: the version crates depend on
`wgsl-rs` (for `Source`, `ir`, rendering), and cargo forbids dependency
cycles. `wgsl-rs` is now wgpu-free; the `linkage-wgpu` feature, the
optional `wgpu` dep, and the vestigial `wgsl-rs-macros/linkage-wgpu`
no-op feature are all removed.

**Policy.** A new crate per wgpu major, on demand: when a major ships,
the template moves to the newest version crate and older majors get
version crates built from it (forking where APIs diverge). The facade
flips to the newest, which is a semver-breaking change to the facade —
fine at 0.x. Older-major crates are maintained on request. Both majors
stay green in CI via `cargo xtask ci linkage-matrix` (which also fails
if the version crates' template copies drift, then builds and tests
each version crate directly, plus the facade at default and
pinned-vNN feature combinations). Publishing order matters: `wgsl-rs`
and the version crates must be on the registry before the facade,
whose dependencies they are.

**Related correctness change.** wgpu 30 / naga 30 no longer imply
`@interpolate(flat)` for integer-typed `@location` shader IO. The IR
renderer now emits it explicitly whenever the source omits it (WGSL
§13.3.1.4 requires it; valid on wgpu 29 too), and the workspace `naga`
dependency tracks the latest wgpu's naga so CPU-side validation matches
what devices enforce.

### 2026-10-15: One linkage crate, per-major adapter modules

**Problem.** The 2026-10-14 versioned-crate design (three crates:
`wgsl-rs-linkage-wgpu-v29`, `-v30`, plus a facade) served its purpose
but costs at every release: three crates to version and publish in
lockstep, two byte-identical 2,255-line template copies guarded by a
CI drift check, and a new crates.io name per future wgpu major. None
of the three are published yet, and beta.5 is the first publish:
crates.io names are permanent, so the only cheap window to collapse
the structure is before that publish, not after.

**Decision.** One crate, `wgsl-rs-linkage-wgpu`, with a feature per
supported major and a renamed optional dependency per major:

- `wgpu29 = { package = "wgpu", version = "29", optional = true }` and
  `wgpu30 = { package = "wgpu", version = "30", optional = true }`;
  features `v29 = ["dep:wgpu29"]`, `v30 = ["dep:wgpu30"]`, default
  `["v30", "validation"]`.
- The wgpu-free core (errors, IR assembly, WGSL §14.4.1 sizing, binding
  metadata, and the #177 stage analysis) lives in `src/analysis.rs`,
  compiled exactly once; a bare `--no-default-features` build contains
  zero wgpu.
- The wgpu-facing adapter lives in one shared `src/linkage.rs`,
  textually included (`include!`) into each feature-gated `vNN` module
  with that major's `wgpu` aliased in scope
  (`pub use wgpu29 as wgpu;`). The core module is named `analysis`, not
  `core`, because the adapter contains `impl core::fmt::Display` and a
  crate-root `core` module would shadow the `core` crate into an
  ambiguity error.
- The crate root re-exports the latest enabled major (v30 when both are
  enabled; the pinned major in a vNN-only build).

**Why this supersedes the 2026-10-14 rationale.** That entry ruled out
cargo features selecting a dependency's version. That is true for a
single dependency entry; but two renamed entries are distinct graph
nodes, and features select between them fine (the standard multi-version
optional-dependency pattern). The cross-crate `#[path]` include that
failed registry packaging is gone entirely: the new `include!` is
intra-crate, and `src/linkage.rs` ships in the package tarball like any
other source file.

**Policy.** A new wgpu major is a feature plus a renamed dependency
entry, not a new crate. The fork-on-divergence policy stays: when a
major's API genuinely diverges, that `vNN` module includes its own
adapter file and drops the shared include for that module only (first
known divergence: wgpu 30's
`RequestAdapterOptions::apply_limit_buckets`, in test code only). CI
(`cargo xtask ci linkage-matrix`) now asserts, per feature combination,
both the tests and the exact wgpu majors resolved in the dependency
tree. Consumers are unaffected: same crate name, same features, same
import paths.

**De-dupe.** The byte-identical template copies are gone: exactly one
copy of every linkage line exists in-tree. The per-binding stage
analysis produces a wgpu-free `Stages` set (compiled and unit-tested
once, even in the bare build); the adapter maps it to
`wgpu::ShaderStages`, preserving the documented COMPUTE default for
unreferenced bindings.

### 2026-10-18: Static IR data replaces the runtime IR constructor function (wgsl-rs#221)

**Problem:** The macro emitted each module's IR as a Rust *function*
(`__wgsl_module_ctor`) that constructed the `ir::Module`
expression-by-expression at runtime. A ~1000-line shader expands to a
~12,000-line ctor; at `opt-level=1` (the common dev setting for
projects too slow to run unoptimized) LLVM spent ~14s per incremental
rebuild, ~13.9s of it in thinlto. Every edit inside or above the
`#[wgsl]` mod retriggered it, as did any change shifting the mod's
spans.

**Decision:** Emit the IR as *data, not code*. `wgsl-rs-ir` gained a
lifetime-generic borrowed mirror of its owned types
(`ir::static_ir::StaticX<'a>`: `String` becomes `&str`, `Vec<T>`
becomes `&[T]`, `Box<T>` becomes `&T`; the 19 IR types that are pure
const data are reused rather than mirrored). The macro emits a static
literal of the mirror plus a slim shim that converts to the owned IR
with plain `From` impls. All heavy code lives once in `wgsl-rs-ir`;
the per-module expansion is only data. Extensions still run in the
ctor: the shim converts, then calls `modify_ir`, preserving run order
and the extension contract.

**Why this bridge:** three candidates were on the table. Serde plus
bincode/postcard is the least code, but the decoder would force serde
and a format crate as transitive deps on every user; vetoed. A
hand-rolled binary codec is dependency-free, but a desync between
encoder and decoder reaches users as a *runtime panic* in their
shader. The static-mirror bridge is dependency-free *and* rustc
checked: the macro's owned-to-mirror emission matches every IR enum
exhaustively, and the mirror's fields are type-checked against the
real types, so a bridge mistake is a compile error in this workspace,
never a user bug.

**Bench:** `cargo xtask bench` (new `compile-bench` crate with the
psrdnoise3 mvp fixture, opt-level=1, medians of N=3) went from ~14.6s
per incremental rebuild, on both retrigger modes listed in the issue,
to 0.60s (edit inside the mod) and 0.43s (line above the mod). jak's
mvp serde experiment predicted the magnitude; the shipped bridge
achieves it without the dependency.

**Tests:** `static_ir` kitchen-sink round-trip (every mirrored
variant, every variant of every reused enum, both conversion
directions, exact equality, plus an independent hand-written literal
test); full suite plus roundtrip 142/142 green in both emission modes.

### 2026-10-18: `fast-compile` is default-on; the ctor path is a rollback off-state

**Problem:** A new emission path should not ship behind an opt-in
flag (opt-in fixes never reach users), but it is also brand-new and
needs an escape hatch if it misbehaves in the wild.

**Decision:** The static-IR emission is selected by a `fast-compile`
feature, default-on in `wgsl-rs` (forwarded to `wgsl-rs-macros`).
Opting out requires `default-features = false` plus re-enabling the
wanted defaults, and is only meaningful whole-build-graph: cargo
feature unification means one crate keeping the defaults turns the
feature back on everywhere. The legacy constructor emission stays
fully functional as the off-state. Plan: once a release cycle proves
the new path out, delete the fallback and make the static emission
unconditional. The book's Cargo Features reference documents the
feature and the unification caveat.

### 2026-10-18: Deterministic module ids: content hash replaces the counter (wgsl-rs#221)

**Problem:** `MODULE_ID` came from a per-process counter XORed with a
cargo-identity hash. Adding, removing, or moving any sibling `#[wgsl]`
mod shifted the ids of every later module in the crate and invalidated
builds whose source did not change (the second retrigger class in
wgsl-rs#221).

**Decision:** Hash the module's content instead of its allocation
order. The id is `fnv1a64(unit_identity) ^ fnv1a64(content_descriptor)`,
where the descriptor is the canonical `ir_emit_static` rendering of the
module IR plus its imports, templates (including their IR),
instantiations, and module type params. Reusing the static emission as
the hash input avoids maintaining a third traversal of the IR.

The cargo-unit-identity mixing (wgsl-rs#165 rationale) stays: without
it, byte-identical modules in different crates would share an id and
assembly dedup would drop one, even though their `crate::`-relative
imports resolve to different sources. Within one unit, exact
counter-based uniqueness is traded for determinism: distinct content
yields distinct ids probabilistically (~2^-64 per pair), and identical
content shares an id, which is safe because such modules are
interchangeable in assembly.

**Tests:** determinism and identical-content-same-id; the wgsl-rs#165
and PR #173 cross-crate/target/version cases kept; the id-collision
workspace fixtures and both-mode roundtrips green.

### 2026-10-19: `Self` substitution in impls is structural (wgsl-rs#230)

**Problem:** `resolve_self` replaced every `Self` in an impl block with
the *written base ident* of the self type. For `impl SlabItem for Vec2f`
a `data: Self` parameter became `Type::Struct { ident: "Vec2f" }`, which
rendered verbatim — while the method *name* prefix was mangled through
`mangle_type`, which resolves `Type::Vector` to `vec2f`. The emitted
signature named a type that does not exist in WGSL
(`fn vec2f__1to_array(data: Vec2f)`), and naga rejected the module. The
same class hit expression positions: `Self::from_array(..)` inside the
impl rendered `Vec2f__1from_array(..)`, dangling against the
`vec2f__1from_array` definition.

**Decision:** substitution is structural, coverage is unchanged.
Type positions replace the `Self` node with a clone of the full parsed
self type, so std self types render their WGSL predeclared spelling
(`vec2f`, `mat2x3f`); expression ident positions — which cannot hold a
full type — receive the self type's mangled ident via `mangle_type`,
the same resolution the method-name mangler uses, so `Self::method()`
resolves to the name the impl emits. Scalars and plain structs are
identical to the old behavior (written spelling == WGSL spelling,
mangled ident == written ident); regression tests pin that.

**Scope decision:** concrete arrays (`[u32; 4]`) and fully-applied
structs (`Pair<f32>`) keep the documented "avoid `Self`" behavior —
`self_ty_base_ident` still gates substitution. Neither has a confirmed
use case, and the fully-applied-struct case needs its own verified pass
through monomorphization's `Pair<f32>` → `Pair_f32` name rewrite before
`Self` could safely appear there. Generic impls still skip resolution
entirely: monomorphization's `SubstituteVisitor` substitutes `Self`
structurally per instantiation.

### 2026-10-19: The renderer resolves written std-type spellings in method/const paths (wgsl-rs#230)

**Problem:** `write_fn_path` rendered `FnPath::TypeMethod { ty, method }`
as `mangle(&[ty, method])` verbatim. Any call naming a std type by its
written Rust spelling produced a dangling identifier — user-written
`Vec2f::from_array(x)` rendered `Vec2f__1from_array(..)` against the
emitted `vec2f__1from_array` definition. `Expr::TypePath` (associated
consts) already resolved through `builtin_wgsl_type_name` in
ir_convert, but only for paths that pass through the macro crate:
extension-lowered IR (crabslab's `slab_read!(Vec2f, ...)`) builds
`ir::FnPath::TypeMethod { ty: "Vec2f" }` directly and bypasses
ir_convert entirely, so the renderer was the only place that could
fix it.

**Decision:** `wgsl-rs-ir` gained a builtin *type*-name table
(`builtin_lookup::TYPE_TABLE`, `Vec2f` → `vec2f`, ... — the exact
spelling set `builtin_wgsl_type_name` produces, bool shorthand
included to match `mangle_type`'s definition-side prefixes), applied
in `write_fn_path`'s TypeMethod arm and the `Expr::TypePath` arm
before mangling, and to `Expr::Struct` constructor names (composed
with the function table's `vecNb` → `vecN<bool>` entries for bool
vectors, whose shorthand is not a predeclared WGSL constructor). Exact-match keys cannot misfire on user structs:
`Vec2f` in type position already parses as `Type::Vector`, so no user
struct can carry a builtin spelling as its name. The table follows
the existing duplicated-table pattern — the macro crate pins it in
sync via a test in `wgsl-rs-macros/src/builtins.rs`, same as the
function-name table.

### 2026-10-19: Assoc-type projections resolve for std self types (wgsl-rs#230 follow-up)

**Problem:** `Self::Array` inside `impl SlabItem for Vec4b` stayed a
symbolic projection. The assoc-type index keys each impl's aliases by
`mangle_type(self_ty)` (which handles vectors: `vec4b`), but the lookup
`type_name_for_assoc` only handled scalars, type params, structs, and
arrays — vector/matrix bases fell to `None`, so the projection never
resolved to the concrete type. Pre-#230 this was masked: the
projection rendered a dangling written-spelling name and naga failed at
the signature. After #230 fixed the spelling, the alias name became
valid and the failure moved into the body — the #145 suffix pass cannot
anchor literals through a symbolic projection, so `select(0, 1, c)`
elements concretized to i32 and mismatched the declared `array<u32, 4>`.

**Decision:** `type_name_for_assoc` gained Vector/Matrix arms keyed by
`mangle_type`, restoring symmetry with `build_assoc_type_index`.
`Self::Array` on a std self type now resolves to the impl's concrete
type at macro time; the signature renders `array<u32, 4>` and the
suffix pass anchors literals through it, matching Rust's own
inference (`select(0, 1, c)` is u32 on the CPU via the return type).

### 2026-10-20: `Self` in generic impls resolves at template-shipping time (wgsl-rs#236)

**Problem:** `impl<T> Id<T>` blocks work in the same-module compile-time
path (the monomorphizer's substitution map carries `Self` → mangled
struct per instantiation), but the runtime template path shipped the
impl blocks verbatim with `Self` intact. Neither
`ir::substitute_items` nor `ir::rename_items` knows about `Self`, so
instantiated items rendered `Self` literally — method signatures
(`-> Self`), const type annotations (`: Self`), and `Self::method()`
call sites (`Self_new`). Naga rejected the source with a far-removed
"unknown identifier `Self`" error.

**Decision:** Resolve `Self` in the shipped clone at
`generate_template_macros` time, to the struct template's *base ident*
(`Id`), reusing the `resolve_self` walker family from parse.rs
(`ItemImpl::resolve_self_for_template`). The runtime rename pass then
rewrites that ident to the mangled instance name (`Id_f32`) in lockstep
with the struct definition itself, so every `Self` position —
signatures, const types, `Self::method()`, `Self { .. }` constructors,
`Self::CONST` paths — lands on the concrete instantiation for free.
Extending parse-time `resolve_self` to generic impls instead was
considered and rejected: it would rewrite `Self::new` into a bare
`Id::new` in the compile-time path too, where `Self` is resolved
through the instantiation's substitution map — turning a working
construct into the #237 silent-failure case. Two companion fixes fell
out of the same investigation: impl-block *consts* now parse with the
impl's type-param context (a `T` in a const used to parse as
`Type::Struct`, never substitute, and leak into rendered names), and
identity turbofish (`Id::<T>::new(..)`) inside shipped impl items is
cleared so the call renders without a bogus `_f32` suffix after
renaming.

### 2026-10-20: Missing turbofish on generic struct members is a loud error (wgsl-rs#237)

**Problem:** `Id::new(0u32)` — a call to a generic struct's method
without turbofish — typechecks in Rust (the concrete type is inferrable)
but transpiles the un-mangled name (`Id_new`), which fails WGSL
validation as "unknown identifier", or silently corrupts
`skip_validation` modules. The existing check only covered module-level
generic *functions*.

**Decision:** Three detection points, ordered by proximity to the
mistake. (1) Macro time, same-module: the missing-turbofish visitor now
also flags `Type::method(..)` calls and `Type::CONST` paths with no
generic arguments when the type is a known generic struct — including
inside generic fn template bodies and generic impl bodies, which were
previously silent (the templates are removed from module content before
the old check ran). `Self::…` inside the impl's own block is exempt.
(2) Source-assembly time, cross-module: the consuming module's macro
cannot know an imported name is generic, so `wgsl_source()` harvests
every reachable template name and flags surviving references with an
actionable message (supply turbofish). This also flags instances whose
bodies reference *other* templates unresolvably (generic fn bodies
calling `Id::<T>::new(..)` — the rename only resolves the template's
own name). (3) Return-type-annotation inference (the "at best" from the
issue) is explicitly deferred: the loud error covers the authoring
mistake; inference is a separate feature with its own collision rules.
Known follow-up gaps: resolving generic struct *types* referenced from
generic fn template bodies, and turbofish on associated-const paths,
remain unsupported and are tracked separately.

### 2026-10-20: Fn calls in const initializers are a parse error (wgsl-rs#239)

**Problem:** `pub const OTHER_THING: MyThing = MyThing::thing();` is valid
Rust (a `const fn` call in a const initializer) but invalid WGSL: const
initializers must be const-expressions, and per WGSL §11.3 user-declared
functions can *never* be const-functions, so the rendered call is
categorically wrong, not merely unsupported-yet. naga rejected it far
from the source with "operation not supported in a const context", or
worse, `skip_validation` modules carried the broken source silently.

**Decision:** Reject user-function calls in const initializers at parse
time, in all three const positions (module-level, impl-level, and
`Stmt::Const` inside fn bodies), with an error that names the const and
points at the struct-literal alternative. The legality test is
spec-grounded rather than name-guessing: `FnPath::TypeMethod` calls
always mangle to a user-defined name (reject unconditionally), while
`FnPath::Ident` calls are allowed when the callee is a WGSL value
constructor (§17.1: `vecN`/`matNxM` families, scalar constructors,
`array`), a builtin marked `@const` in the spec (a checked-in list of 81
names extracted from the `cargo xtask wgsl-spec` snapshot), or a wgsl-rs
Rust alias whose *WGSL* spelling is `@const` (the alias table also holds
runtime-only builtins like atomics and barriers, so the alias itself is
not sufficient). Calls to runtime builtins that are not `@const` are
left to naga validation rather than a parse-time list, because that list
is large and moves with the spec.

### 2026-10-20: Turbofish const paths normalize to the qualified-self form (wgsl-rs#240)

**Problem:** `Id::<T>::NONE` and `<Id<T>>::NONE` are synonyms in Rust
but produced different results: the qualified-self form parsed (routing
through `parse_qself_ty`, which retains the path's full type structure
for later substitution), while the turbofish form was rejected with
"generic arguments in type paths are not supported". Downstream, the
compile-time monomorphizer already substituted the retained structure
correctly — the parse layer was the only divergence.

**Decision:** The `Type::member` path parser now parses first-segment
turbofish arguments (type and const) into the same struct-type form
`Type::parse` produces, then routes it through the same
mangle-and-retain treatment as the qualified-self form. The two
spellings produce byte-identical `Expr::TypePath` output, so every
downstream pass treats them uniformly by construction. Two adjacent
gaps fell out of the same investigation and were fixed alongside:
(1) cross-module const paths (`Id::<f32>::NONE` in a consuming module)
never recorded the referenced struct template's instantiation, so the
const rendered against a chunk that was never emitted — the
cross-module visitor now records concrete (param-free) qualified
references for both const paths and qualified-self method calls;
(2) a provider module that instantiates its own generic struct at
compile time plus a consumer requesting the same instantiation at
runtime double-defined the struct ("redefinition of `Id_f32`") —
instance chunks now deduplicate against a threaded set of top-level
names emitted by already-rendered source chunks (not against
`TypeImports`, which is deliberately pre-seeded with instance types
before the chunks render, so a name's presence there proves nothing).
Still open (tracked in the template-resolution follow-up): const paths
*inside shipped template bodies* (`Array<T>`'s impl referencing
`Id<T>::NONE` at runtime instantiation) — the IR drops the retained
path structure, and generic-struct references from template bodies need
struct-template dependency tracking first.

### 2026-10-21: Generic templates resolve through the import graph at runtime (wgsl-rs#238)

**Problem:** Instantiating a cross-module generic searched only the
candidate modules recorded for that instantiation — the literal `use`
paths of the importing module. Importing through a re-export chain
(`use crate::prelude::*` where `prelude` is a wgsl module doing
`pub use defs::*`) failed with `TemplateNotFound { available_templates: [] }`
even though the defining module was in the source graph: the
re-exporting module's `Source.imports` includes the defining module,
but nothing walked that hop. Name harvesting already recursed through
`imports` (that is why `available_templates` was empty rather than
merely wrong), which pinned the failure to resolution, not
reachability.

**Decision:** The macro cannot fix this. Proc macros expand one item at
a time and cannot introspect what a sibling module re-exports, so only
the literal `use` paths can be recorded as candidates. The fix is in
the runtime: `resolve_template` now searches every `Source` reachable
through the candidates' import graph (`reachable_sources`, depth-first
with an id-keyed visited set, cycle-safe). Because module ids are
content hashes, the same defining module reached through two re-export
paths is a single candidate — diamond imports cannot manufacture an
`AmbiguousTemplate`; two distinct defining modules with the same
template name remain a genuine ambiguity. `TemplateNotFound` now lists
every template name reachable through the import graph, so the error
context describes the graph the resolver actually searched.

### 2026-10-22: std vector/matrix `Debug`/`Display` output shapes

**Problem.** CPU-side parity-test failures printed wgsl-rs's vector
types through the derived `Debug` (`Vec2 { x: 1.0, y: 2.0 }`), which
is noise to read and cannot be pasted into shader code. The nine
matrix types had no `Debug` or `Display` at all, and no `PartialEq`,
so `assert_eq!` on a matrix did not compile — the serde tests
compared JSON trees instead of values.

**Decision.** `Debug` prints the WGSL constructor form
(`vec2f(1.0, 2.0)`, `mat2x2f(...)`) and `Display` prints the bare
value form (`(1, 2)`), following the Rust convention that `Debug`
carries the type name and `Display` is the value. Matrices list
components in column-major order, matching the `matCxR(...)`
constructor argument order. Vector `Debug` is bounded on
`WgslScalar`: spelling the WGSL type name goes through the IR type
renderer, so printed names are byte-identical with rendered WGSL
(`vec2f`, `vec3i`, `vec4u`, and `vec2<bool>` for bool components,
which have no predeclared alias); vector `Display` keeps the plain
`T: fmt::Display` bound, like a derived impl. Matrices gained a
derived `PartialEq` alongside the fmt impls so `assert_eq!` works
on them at all.

**Why.** `f32`'s `Debug` is already shortest-round-trip, so printed
constructor literals reparse to the identical bits: a failed parity
assertion hands you a value you can paste straight into WGSL source
and trust. These are CPU-world impls only.

### 2026-10-31: Only `pub use` edges are re-export edges for template resolution

**Problem.** The parser discarded `vis` when converting
`syn::ItemUse`, so `Source.imports` mixed private `use` statements
with `pub use` re-exports. Template resolution walks the import graph
transitively (2026-10-20, wgsl-rs#238), so private helper imports
acted as re-export edges: a prelude that privately imports one
definition of a name and publicly re-exports another made downstream
instantiation fail with `AmbiguousTemplate`, even though Rust
resolves the name to the public definition alone, violating "Rust
compiles, shader works" (2025-12-27). Worse, a downstream importing
the defining module directly alongside such a prelude worked before
the #238 fix and regressed after.

**Decision.** Visibility is now real. The parser keeps `vis` on the
parsed use item, and `Source` carries a second slice, `reexports`,
holding the `pub use` subset of `imports`. The two lists have
distinct jobs:

- `imports` (all edges, any visibility) still drives chunk assembly
  (`Source::collect`, `assemble_ir`): a module's own code can name
  anything it imports, privately or not, so every imported source is
  concatenated.
- `reexports` (public edges only) is what cross-module resolution
  traverses: `resolve_template`'s reachable-set walk and the #237
  template-name harvest cross a hop only along `pub use` edges. A
  module's own imports and its recorded instantiation candidates are
  starting points, reachable regardless of visibility. The #237
  harvest runs per chunk during assembly, so each module's
  unresolved-reference check uses the names *that module* can name
  (a middle module's private imports included), not the root's — a
  single root-level set would go blind to names the root cannot see.

Only `pub` counts. `pub(crate)`, `pub(super)`, `pub(in path)` and
plain `use` all record private edges. The runtime walk has no crate
identity to enforce `pub(crate)` boundaries with, and cross-crate
consumers (crabslab-style shader crates) cannot traverse them in
Rust, so treating them as public would reintroduce the same false
ambiguities one crate over. The honest spelling for a chain meant to
resolve is `pub use`.

Re-export edges are deliberately excluded from the module-id content
descriptor: flipping `use` to `pub use` changes only what downstream
modules may resolve through this module, not this module's own
assembled content (assembly concatenates every import either way),
so ids, and with them assembly dedup, stay byte-stable.

> Superseded 2026-11-01 (the named-imports entry below): re-export
> edges — glob and named alike — ARE part of the descriptor. The
> byte-stability property conflicts with walk correctness when a
> public and a private variant of the same content coexist in one
> graph. A unit test
pins this.

**Why.** The alternative (flag-carrying import entries) changes the
type of `imports` everywhere: every hand-built `Source` static, the
linkage assembly, the macro emission, for no behavioral gain, and
keeps a single list whose edges mean two different things depending
on the consumer. Two slices name the two jobs. The known follow-on:
two colliding same-name definitions from different modules still
collide at WGSL redefinition time when both chunks concatenate;
cross-module collision rules (loud assembly-time errors,
qualification) are future work.

### 2026-11-01: Named imports fold whole sources; named re-exports are a name-keyed alias table

**Problem.** `#[wgsl]` modules only registered glob imports, so
`use path::item;` parsed as Rust but never resolved for the
transpiler, and named `pub use path::item;` re-exports were
unsupported. Both block the prelude shape (a prelude that re-exports
one name at a time) and pipeline composition (a fragment module
re-exporting a vertex entry to become a complete pipeline module).

**Decision.** Four calls.

1. **Whole-source folding for named imports** (the granularity
   question): a named import records its *module path* as an import
   edge, exactly like a glob of the same module. Assembly folds whole
   sources either way, so importing `Id` folds the defining module's
   entire chunk — the other items ride along. This is deliberately
   coarse; item-level reachability is tree-shaking territory
   (wgsl-rs#113), not an import question. Consequence worth noting:
   a named import and a glob of the same module produce *identical*
   assemblies and *identical* module-id descriptors, which is
   correct — the id hashes what assembles, and both assemble the
   same thing.

2. **Named re-exports are a name-keyed alias table**: `Source` gains
   `named_exports: &[NamedExport { name, source }]`, populated from
   `pub use path::item;` statements (building on the #245
   visibility-carrying edges: only `pub` spellings enter). Resolution
   and the #237 harvest walk it name-matched — a named edge exposes
   exactly one name, where a glob edge (`reexports`) exposes every
   name of its source. Two hops exporting the same name from distinct
   sources is a genuine `AmbiguousTemplate`, mirroring rustc. Both
   named entries AND glob re-export edges are part of the module-id
   descriptor: two modules importing the same source can re-export
   different names (`pub use defs::Id;` vs
   `pub use defs::Hidden;`) or differ only in a glob's visibility
   (`use defs::*` vs `pub use defs::*`), and hashing either pair to
   one id makes the id-keyed visited sets of the resolution and
   harvest walks collapse the two modules — with the variant carrying
   fewer edges visited first, the other's edges are silently dropped
   and downstream resolution depends on traversal order. This
   supersedes the 2026-10-31 #245 exclusion: the "byte-stable on
   visibility flip" property was nice to have, but walk correctness
   when both variants coexist in one graph is a real requirement,
   and content-identical sources (the diamond-dedup contract) still
   hash identically because their pub-edge sets are identical too.

3. **Assembly follows pub edges**: chunk folding walks `imports` (all
   edges, any visibility) *plus* the pub edges (`reexports` and
   `named_exports`) at every hop. For macro-emitted sources this is
   redundant with the imports walk (every `pub use` also records its
   path in `imports`), but it makes the runtime contract
   self-consistent — a minimal hand-built hop whose only record is
   the pub edge still assembles the chunks it re-exports.

4. **Rejected spellings**: renaming (`use path::item as other;`) —
   the WGSL name of an imported item is always its own, and a rename
   would silently split the two worlds; grouped use
   (`use path::{a, b};`) — separately tracked work (superseded the
   same day, see the grouped-use entry below); bare module
   imports (`use path;`) — namespaces do not transpile, only items
   do, and the diagnostic says which spellings to use instead.
   Path-qualified bare module imports (`use super::defs;`) are
   syntactically indistinguishable at macro time from item imports
   (`use super::Item;` where the parent is a wgsl module), so the
   item interpretation wins: the emitted edge targets the parent
   module's source, which fails loudly (`WGSL_SOURCE` not found in
   `super`) when the parent is not a wgsl module — the common case
   for a namespace-import mistake.

Binding-name collisions across imported sources keep today's
behavior: WGSL redefinition at validation is the loud error
(within one assembled module that is the correct rule), and
assembly-time `(group, binding)` duplicate detection is separately
tracked work.

**Why.** The alias table is the exact shape the prelude needs (a
prelude IS a named re-export list), and name-keyed edges keep
resolution as precise as rustc's own visibility rules — the #245
lesson. Pipeline composition then falls out of existing machinery
with zero new merge rules: both entries in one module, the shared
binding OR'd to `VERTEX | FRAGMENT` by the existing per-entry
reachability analysis, one linkage, one pipeline layout —
`pub use super::vertex::vs_main;` is now a complete pipeline module.

### 2026-11-01: Module construction unifies on `instantiate`; `ir_constructor` is a primitive

**Problem.** Building a `WgpuLinkage` (or any shader module) from
`(WGSL_SOURCE.ir_constructor)()` silently produced a pipeline over the
module's own items only: `Source.imports` were never merged, so
imported consts, functions, structs, and extension machinery vanished
from the generated WGSL, and naga failed with unknown-identifier
errors far from the cause. The docs recommended exactly that call
shape, and the template path had the same hole: `instantiate::<T>()`
substituted over own items without flattening imports either.

**Decision.** One construction path. The runtime gained
`Source::assemble_ir` — the IR-level counterpart of `wgsl_source()`
(imports depth-first, own items, cross-source template
instantiations) — moved out of the linkage crate so macro-emitted code
can call it. The macro now emits `instantiate()` for every module:
zero-argument for concrete modules, generic `instantiate::<T>()` for
templates, both returning the assembled IR. Template instantiation
assembles first and substitutes after: imported sources are concrete
by construction, so substitution only touches the module's own items.
`analyze_wgsl_module` routes a `Source` through the same assembly,
and the linkage crate's parallel `assemble_ir` free function is gone.
`ir_constructor` remains as the documented own-items primitive, with
warnings at the field and in the book. Deshadowing stays in
`analyze_ir_module` per the existing note.

A side effect worth recording: the IR path now resolves template
instantiations through pub re-export edges and deduplicates on const
args, matching the text path. The two paths previously disagreed —
the old IR-path resolver looked at direct candidate modules only — so
a consumer instantiating through a prelude hop worked as text and
failed as IR. Sharing `resolve_template` and `build_instance_items`
pins the two worlds together, as does mirroring the text path's other
two safeguards after review: the `emitted_names` cross-chunk dedup
(a provider's own compile-time monomorphization already contains the
instantiation a consumer requests, and the runtime instance is
skipped instead of double-defining it) and the per-chunk plus
per-instance wgsl-rs#237 unresolved-reference checks, so
`instantiate()` fails with the structured
`UnresolvedTemplateRef` error rather than leaking an un-mangled
identifier into WGSL validation. The IR render routes
(`ir::Module::wgsl_source` and `WgpuLinkage::wgsl_source`) likewise
derive the tier-1 `enable texture_formats_tier1;` directive from the
items themselves at render time, so no assembly bookkeeping can drop
it — matching the text path's per-chunk accumulation — and
`ir::Module::wgsl_source` deshadows its clone before rendering, so
the direct `instantiate().wgsl_source()` route renders the same valid
WGSL as the text path for same-scope shadowing. Assembly still
defers deshadowing; the linkage analyzer's own deshadow becomes an
idempotent no-op.

**Why.** Every consumer that built a pipeline from a module had to
know which constructor flattens imports; now there is one documented
shape for concrete and template modules alike. Two assemblies of the
same graph drifting apart is the actual bug class here. One emission
constraint learned the hard way: the emitted `instantiate` bodies use
`.expect(...)`, not `unwrap_or_else(|e| panic!(...))` — in a generic
function with deliberately contradictory `Type<Is = ...>` bounds
(the `generic_linkage_specialization` fixture), a closure inference
variable makes rustc try to solve those bounds at the definition and
the module stops compiling.

### 2026-11-05: Grouped use statements flatten at parse time

**Problem.** `use a::{b, c};` was rejected outright, which is worse
than missing sugar: `rustfmt.toml` pins `imports_granularity =
"crate"`, so rustfmt regenerates the grouped form from every pair of
consecutive same-root imports inside `#[wgsl]` modules — the
unsupported syntax resurrected itself on every format and blocked the
whole module (hit live in the renderling port and twice in the
named-imports PR, whose fixtures needed `#[rustfmt::skip]`).

**Decision.** Groups flatten at parse time: the `UseTree::Group` arm
converts each item through the existing `ItemUse` conversion and
merges its `modules`/`named` entries, so the parent `Path` arms
prefix everything as usual. A group therefore produces *exactly* the
edges of the split form — same imports, same re-exports, same
alias-table entries, same id descriptors — and every downstream
consumer (assembly, instantiation candidates, `load!` validation,
harvest) works without change because it only ever sees the merged
entry lists. Two boundaries, both documented in the book: a group
inherits its statement's visibility (`pub use a::{b, c};` re-exports
both; spell separate statements when imports need different
visibility — per-item `pub` inside groups is out of scope), and empty
groups (`use a::{};`) reject with a targeted diagnostic, because a
no-op entry cannot be expressed without colliding with the
glob-fallback chain that materializes module paths.

**Why.** Flattening at the leaf keeps exactly one edge model (the
#114 lesson: no parallel machinery), and the equivalence to the
split form is the test contract: parse tests assert the flattened
entries are identical, the fixture that previously needed
`#[rustfmt::skip]` now uses the grouped spelling as its proof, and a
grouped-glob fixture covers the exact renderling shape
(`use super::{a::*, b::*};`) with a cross-module instantiation
resolving through it.

### 2026-11-25: Filterability is a binding-owned const generic

**Problem.** The trailing `, unfilterable` token expresses only one concrete
layout choice. A template module could not reuse the same texture and sampler
bindings with filtering enabled in one pipeline and disabled in another. Moving
filterability into the texture or sampler type makes it a bool const parameter,
but it still must not change WGSL: neither `texture_2d<f32>` nor `sampler` has a
filterable type variant.

**Decision.** Sampled textures and plain samplers now accept a defaulted bool
const, so `Texture2D<f32, false>` and `Sampler<false>` are the canonical
concrete spellings and the omitted argument remains `true`. Inside `#[wgsl]`, a
bare identifier introduces a binding-owned module parameter, allowing
`instantiate::<false>()` to specialize the host layout. Repeated identifiers
share one argument; distinct identifiers produce separate arguments.
Instantiation order is existing `impl Trait` type linkages first, binding-owned
consts in first-occurrence declaration order, then entry-point parameters.

The IR stores `Filterability::{Concrete, Param}` on `ItemTexture` and
`ItemSampler`, including the static mirror. `substitute_consts` resolves only
`ConstValue::Bool`; wgpu layout analysis rejects unresolved parameters instead
of silently defaulting them. `ir::Type` and rendered WGSL remain unchanged.
The trailing `, unfilterable` token stays temporarily as a compatibility alias,
but combining it with an explicit const is an error. First-party code and the
manual use the type-level spelling.

**Why the binding owns the parameter.** There are three independent reasons:

1. Rust scoping: a module-scope binding macro cannot reference an entry
   point's function-local generic parameter in the Rust AST.
2. wgpu semantics: a bind group layout belongs to the pipeline and is shared
   by every entry point using the binding, so assigning its layout to one entry
   point's const would be incoherent.
3. Existing template structure: `impl Trait` linkage declarations already
   introduce module-level parameters in declaration order. Binding-owned bool
   consts are the const-valued counterpart, not a new entry-point coupling.

**CPU trait tradeoffs.** All sampled-texture inherent, query, load, sample, and
gather impls propagate the texture const. Plain-sampler traits instead add a
defaulted trait-level `SAMPLER_FILTERABLE` const, and their methods accept
`Sampler<SAMPLER_FILTERABLE>`. The default preserves existing
`TextureSample<C>`-style bounds and custom default-sampler impls, while a
method-level generic would force every custom impl to change and sacrifice dyn
compatibility. Texture and sampler consts are independent because a
non-filtering sampler may sample a filterable texture. Compile-time pairing
validation is intentionally out of scope; invalid unfilterable/filtering pairs
retain the existing wgpu validation behavior.

One Rust inference limitation is documented at `Sampler::new`: default consts
are not inferred for an otherwise unconstrained bare `Sampler::new()` call.
Direct CPU callers annotate `Sampler` or write `Sampler::<true>::new()`;
macro-generated statics always have explicit types. This does not affect the
binding declaration syntax.

### 2026-11-26: Resource packs use annotated ordinary Rust structs

**Problem.** Related resources need a Rust-level container that can be passed
through entry points and helpers, but WGSL has no resource structs or resource
references. The CPU side still needs real resource values and addresses, and
the GPU side needs global bindings with coherent generic layouts. An earlier
wrapper-based direction would have split those responsibilities across
`Binding<B, T>`, a `#[bindings]` marker, and an `import()` API.

**Decision.** Any public struct with `#[texture]`, `#[sampler]`, `#[storage]`,
or `#[uniform]` fields is registered as a resource pack. No marker on the
struct or parameter is needed. The emitted Rust keeps an ordinary struct and a
generated `new()` constructs its resources from the annotated addresses.
Storage and uniform declarations name their inner value types, while their
Rust fields use the existing runtime `Storage` and `Uniform` resources. The
WGSL-facing parse keeps no struct item: each field becomes a global IR resource
named after the field.

Entry points and helpers explicitly accept `&Pack<...>`. WGSL lowering removes
those parameters and their call arguments. The only resource-access form is a
direct field borrow such as `&pack.field`; it resolves to the global resource.
This deliberately rejects destructuring and local aliases rather than growing
a second alias-resolution system. Existing receiver rules remain unchanged,
including associated functions with an explicit pack parameter but no new
`self` support.

Each pack const has a deterministic pack-owned module slot. Entry-point consts
used in its type are aliases, so every stage sharing a pack receives one value
for body code and layout metadata. Separate packs namespace their slots and
remain independent. Matching concrete uses specialize immediately; conflicting
concrete or concrete/generic uses are errors. Address and name validation runs
again after substitution, including u32 range checks for group and binding.

**Why the exclusions.** `Binding<B, T>` and `import()` introduce a second
resource declaration model even though field annotations already carry the
same information as the existing IO model. Destructuring would require local
resource aliases and statement removal, which are separable from the core
lowering. Combined builtin/resource structs would obscure WGSL's strict split
between invocation IO and global resources. V1 keeps both kinds of struct
annotation-driven without making only resources type-driven.

**Future direction.** A later phase may make resource packs and interstage IO
structs type-driven together. That is a broader, coherent design change;
changing only bindings would create two incompatible ways to describe shader
data. The current direct-field-borrow boundary leaves that future work open
without committing to wrappers, `import()`, destructuring, or receiver
lowering.

### 2026-11-26: Pack const slots reject collisions instead of re-encoding

**Problem.** Pack-owned const slots are encoded as `{pack}_{param}`
(`pack_const_slot_name`), which is not injective: `PackA_B::<const C>` and
`PackA::<const B_C>` both produce `PackA_B_C`. Distinct packs sharing a slot
key collapse to one entry in the generated `instantiate` const-substitution
map, silently pointing one pack's addresses or filterability at the other
pack's values, with no diagnostic anywhere.

**Decision.** Reject the collision at the second pack's declaration
(`validate_pack_const_slots`, run next to `validate_resources`) instead of
re-encoding the key. The error names both producers and the shared slot and
suggests a rename.

**Why not an injective encoding.** No underscore-joining scheme can be
unambiguous because `_` is legal inside Rust identifiers. Length-prefixed
keys (e.g. `5_PackA_B_C`) are injective but stop being valid WGSL
identifiers, and slot names are user-facing in rendered template source
(`@group(SharedPack_GROUP)`) and in `Source::module_type_params`. Rejection
keeps the readable encoding for every realistic module and costs only a
targeted error in the pathological case. Collisions between pack slots and
the other substitution-namespace members (`impl Trait` linkage slots,
entry-point positional keys) were already rejected in
`collect_module_params`; this closes the pack-vs-pack pair. A pack slot
colliding with a user-authored module const of the same name remains
unchecked; that edge predates packs and is inherited from the standalone
declaration world.

### 2026-11-26: Type-generic resource packs substitute through pack-owned slots

**Problem.** Resource packs are becoming the canonical binding model, but
packs rejected type parameters while the legacy `impl Trait` linkage style
provided generic bindings. Rust struct fields cannot use `impl Trait`, so
the generic form of the pack model needed pack type parameters.

**Decision.** `parse_resource_pack` accepts type parameters and renames them
to pack-owned slots (`Pack_T`) at field parse time, exactly the namespacing
const parameters use. Every type parameter of a pack becomes one
module-level generic: a pack declaring `DataPack<T>` is a template by
declaration, with no concrete-use specialization. Entry-point type arguments
generate `linkage::Type<Is = ...>` constraints — the same machinery as
`get!(VAR, T)` — so rustc rejects inconsistent instantiations; helpers with
a type parameter used only in the pack parameter read the slot directly
(the type-parameter mirror of const aliasing) and may not use it in other
parameter or return positions. The generated CPU constructor replays the
struct's declared bounds plus `Wgsl` on every type parameter.

**Why.** A type slot cannot mirror the const Fixed/Shared split: one
parameterized binding used as several concrete types across entry points is
the legacy linkage pattern (`generic_linkage_specialization`), and
Fixed-style rejection would break it. Always-generic slots plus constraints
preserve that behavior with the pack spelling. The bare-or-nested-element
field-type restriction follows the IR: composite field types like `Vec4<T>`
have no TypeParam-bearing representation, matching the `impl Trait` world,
while `RuntimeArray<T>` and other nested `Type` positions carry the slot
through.

**Slot encoding note.** Type and const parameters share the `{pack}_{param}`
encoding and one namespace; `validate_pack_param_slots` rejects collisions
across both kinds together.

### 2026-11-26: Pack fields declare their runtime wrapper types

**Problem.** Pack uniform/storage fields declared their WGSL inner types
(`slab: RuntimeArray<Vec4f>`) and the macro rewrote the emitted Rust field
types to `Storage<...>` wrappers and generated a `new()` constructor. The
macro mutated user code, hid the CPU representation hosts reason about, and
the `impl Trait` statics world still supplied the access story.

**Decision (user, 2026-11-26).** Fields declare the runtime wrapper types
(`Uniform<T>`, `Storage<T, AM>`); the transpiler extracts the WGSL inner type
from the wrapper's first generic argument. No constructors are generated and
the `new`-collision check is deleted: hosts construct packs by hand over
non-private fields, and user-written constructors are free (typically
`#[wgsl_ignore]`-ed inherent impls). Storage access may come from the
annotation, the type marker, or both; when both are present they must agree,
and an annotation-named access whose marker is absent is inserted into the
emitted Rust so CPU capability follows the annotation.

**Why.** The CPU side of a pack is now exactly what the user wrote; emission
touches pack structs only for attribute stripping and marker insertion,
restoring the strictly-additive charter (2025-12-08) for everything else.
Hand construction also makes value-taking resource constructors natural:
the host supplies values where it constructs.

### 2026-11-26: Resource values are constructed, never deferred

**Problem.** Pack `Uniform`/`Storage`/`Workgroup` fields wrapped the
type-erased `ModuleVar` (`LazyLock<Arc<RwLock<TypeMap>>>`): reads panicked
until the host called `set`, every access downcast, and CPU resource types
carried address metadata that duplicated what annotations already state.

**Decision (user, 2026-11-26).** The three wrappers hold `RwLock<T>` directly
and take their value at construction (`Uniform::new(value)`,
`Storage::new(value)`, `Workgroup::new(value)`); no `Default` bounds, no
unset-read panics, and no address metadata on CPU resources (annotations are
the single source of group/binding; `group()`/`binding()` accessors are
deleted, as are their fields on texture and sampler types, whose
constructors take no arguments).

**Statics bridge.** Standalone declarations cannot take construction values
(statics), which is exactly why `ModuleVar` exists. The declaration macros
(`uniform!`, `storage!`, `workgroup!`) re-point their expansions to
`ModuleVar` statics, whose accessors are renamed `get_typed`/`get_mut_typed`
with `get`/`get_mut` aliases matching the access-macro surface; the
`WorkgroupUniformLoad` CPU builtin gains `ModuleVar` impls so statics keep
working through the same builtins. The bridge keeps the 359 unmigrated sites
green until the removal pass deletes the declaration macros and the
`ModuleVar` layer with them. Textures and samplers keep their lazy
`ModuleVar` storage for now (their pixel data cannot be const-constructed in
statics); their value-holding form is a decision for the removal pass.

### 2026-11-27: Binding keys are two axes, canonicalized at lookup

**Problem.** Pack fields mangle into WGSL global names (`atlasbindgroup__slab`),
so every host that binds by name has to hand-mangle strings, and the mangled
spelling leaks into error messages and user code (the renderling atlas port
hit exactly this with `MissingBinding { name: "atlasbindgroup__slab" }`).

**Decision.** A binding is keyed by two axes, `(group, "Pack::field")`, using
the Rust path spelling as the canonical key. The linkage does not store the
friendly form: lookups canonicalize `"Pack::field"` to the mangled name at
match time (lowercased pack segment joined to the field with `__`, mirroring
the macro's `mangle_resource_name`), so the IR and the analysis are
unchanged and both spellings resolve in `create_bind_group_named`,
`BindGroupInfo::create_named`, and `buffer`/`take_buffer`.

Per-field key consts are generated onto the pack, and layout-only consts
(`FILTERABLE`) vanish from the key: the spelling is parameter-independent,
so every instantiation shares one const value. Consts that select the group
axis cannot be formatted into a string at compile time, so the group rides a
`{PARAM}_N` value const instead (`MyBg::<1>::GROUP_N == 1`); the group is
always the positional argument, never part of the name. One name therefore
resolves in any number of groups without collision (the "three slabs" driver).

**Why canonicalization over storage.** Storing a second friendly name per
binding in the IR would touch the IR, the analyzer, and the Display output
for a spelling that is derivable from the mangled name. The `::` separator
cannot appear in a WGSL identifier, so friendly keys can never collide with
legacy or mangled names; mixing both spellings of one field is detected as a
duplicate. This keeps Phase A a small, reversible change on top of the
positional `create_bind_group`, while the later typed `BindGroup` derive
sits on the same canonical keys.

### 2026-11-27: Typed bind groups via an opt-in derive, not auto-apply

**Problem.** The binding-key design called for `#[derive(BindGroup)]` to be
"auto-applied inside `#[wgsl]`" - every pack silently gaining the typed impl.
But the generated impl references `::wgsl_rs_linkage_wgpu::...`, and
`wgsl-rs` is deliberately wgpu-free (a documented crate boundary; the
linkage crate depends on wgsl-rs, never the reverse). Eager path resolution
means auto-apply would break every CPU-only pack user - including wgsl-rs's
own test suite - unless they add a wgpu dependency they do not use.

**Decision.** The derive is opt-in: one `#[derive(BindGroup)]` line per pack,
spelled with a path inside `#[wgsl]` modules
(`#[derive(wgsl_rs_linkage_wgpu::BindGroup)]`) and usable on standalone
annotated structs in host crates. When the `#[wgsl]` macro sees the derive
on a pack it stops stripping the field annotations, so the derive re-reads
them from the emitted struct (the derive registers them as helper
attributes, keeping them legal Rust); both entry points share one expansion
in `bind_group.rs`. This preserves the zero-ceremony property where it is
free (no wgsl attribute, no constructor call, just the derive) while keeping
CPU-only crates link-clean.

The generated shape follows the agreed design: a NAMED `{Pack}Resources<'a>`
struct forbids the silent same-kind swaps a tuple would allow; resource kinds
map by annotation (`Storage`/`Uniform` -> `BufferBinding`, textures ->
`&TextureView`, samplers -> `&Sampler`, `#[workgroup]` skipped); bindings
resolve from field attributes and generated keys, never declaration order;
layout-only consts leave `Resources` flavor-agnostic; the group rides the
pack's const parameter, so `MyBg::<1>` *is* group 1. One call builds one
bind group, so the derive rejects packs whose fields select different
groups. The trait lives inside `linkage.rs` (compiled per wgpu major, like
the rest of the linkage) and creation panics on instantiation mismatch
with the linkage's own error - the accepted gap, since nothing statically
ties a pack instantiation to a module instantiation's linkage.

### 2026-11-28: Pack-only bindings; the module-static layer is gone

**Problem.** With annotated pack structs in place (fields carrying
`@group`/`@binding` annotations, packs constructed by hand, entry points
taking pack parameters), the five standalone declaration macros
(`uniform!`, `storage!`, `texture!`, `sampler!`, `workgroup!`) and the
type-erased static layer they expand to (`ModuleVar`, the `TypeMap`/
`LazyLock` machinery, `WgslTypeVariable`, the `get_typed`/`set_typed`/
`get_mut_typed` accessors, and the two-argument forms of `get!`/`get_mut!`/
`load!`) had no remaining purpose - yet they remained first-class API and
kept the "two spellings for every binding" confusion alive.

**Decision.** Declarations become targeted parse errors that name the pack
spelling; the machinery is deleted outright. Access macros accept exactly
one target shape, a pack parameter's field (`pack.field` or `&pack.field`),
with all kind-specific rules (handles, uniform mutability, storage access
mode, atomics, runtime arrays) validated against the pack's fields by
`BodyLowerer`. The old `load!` declaration-table pass (which fail-opened
when the module had imports) shrank to a thin bare-identifier rejection:
with packs as the only binding declaration, an unknown bare `load!(IDENT)`
is always an error, and "could be imported from another module" no longer
has a meaning.

**What replaced the deleted machinery.**

- The `impl Trait` linkage-variable feature died with the statics. Pack
  type parameters cover the same ground: a pack field typed
  `Storage<T>`, entry points at `&DataPack<T>` (or through their own
  generic `T` tied by `Type<Is = ...>` constraints), instantiating the
  pack slot like any other module parameter. Generic template tests were
  rewritten this way; module_type_params now name pack slots
  (`"DataPack_T"`) instead of variable names.
- The CPU texture/sampler wrappers lost their `ModuleVar<T>` backing
  store - and its `Option`-shaped two-phase `new()`/`init()` dance with
  it. Textures now construct eagerly, `Texture2D::new(width, height)`
  zero-filled under `T: WgslTextureScalar + Default + Copy` (every scalar
  qualifies), and samplers default their state in `new()`; `init` is
  gone. This matches the pack-world rule documented on
  `Uniform`/`Storage`/`Workgroup`: values are constructed, never
  defaulted, and the "texture data was never initialized" runtime panic
  class disappears outright.
- Cross-module workgroup uniform load: the old thread-local workgroup
  barrier story is the same, but `WorkgroupUniformLoad` is implemented on
  the value types only.

**The cross-module binding story (explicitly decided, not accidentally
dropped).** V1 packs register per-module: a pack type cannot be imported
as an entry-point parameter, and a binding cannot be declared in one
module and read from another. The old statics-based cross-module
composition fixtures showed bindings with OR'd stage visibility through
module VARIABLE imports; that expression is gone. What survives - one
assembled source across re-exported entries, one linkage, one pipeline
layout - is still tested, and the OR'd-visibility regression is preserved
in a pack-expressible form: one pack field read by both stages of the
same module. If cross-module packs become a goal, that is a deliberate
future design (pack type visibility through imports), not a removal
oversight.

**A validation-ordering subtlety worth keeping.** Deref-of-value-local
validation (`let u = get!(pack.u); *u`, wgsl-rs#153) MUST run before
`resource::lower_module`: lowering rewrites accessor expressions into
mangled globals, after which a value-holding local looks like a plain
ident and the check would silently fail open. It now runs immediately
after parsing. Pack-bindings derefs were invisible in the old ordering
exactly because statics had no lowering step at binding sites.

### 2026-11-29: Generic impl methods monomorphize at macro time

**Problem.** The 2026-04-08 MVP scope kept a parse rejection on impl methods
that declare their own type/const parameters, so helper-heavy crates
(crabslab-style impls over resource packs that read a slab) had to
hand-stamp per-type reads. The rejection also blocked the static
approximation of wgpu's unsupported `unrestricted_pointer_parameters`:
pack parameters are elided from WGSL signatures, so a monomorphized
generic method reading the pack's storage global directly is exactly the
specialization shape pointer-passing would have provided.

**Decision.** Methods declare their own generics like free functions. The
parse lift accepts type and const parameters on impl methods whose self
type is concrete AND on generic impl blocks
(`impl<T> Pair<T> { fn my_func<X>(..) }` — a user-approved scope revision
that superseded the planned generic-impl rejection from the parse lift).
Trait bounds and where clauses stay Rust-only, as with free functions.
Monomorphization stamps instances at macro time from method-segment
turbofish call sites, keyed by `(mangled self type, method name)`, named
via `mangle_method_name` shared with the call-site rewrite so
definitions and calls match byte-for-byte; `Self` resolves at
instantiation.

**Call syntax.** The turbofish belongs on the METHOD segment
(`Type::method::<T>()`), and struct-level + method-level turbofish are
distinct (their arguments never merge). What still rejects: missing
method turbofish (loud, not silent mangling), turbofish on non-generic
methods, cross-module method-turbofish heads, turbofish on a trait path,
and QSelf method arguments.

**Shipped templates record runtime method deps.** Concrete-argument
method-turbofish calls inside shipped template bodies instantiate eagerly
and rewrite to the instance name; symbolic calls map onto the enclosing
template's parameters on a CONCRETE self type and are recorded as
`MethodDependency`s (with the shipped call kept in the body): the
runtime template instantiator substitutes the method template's params
from the enclosing template's args, names the chunk
`mangle_method_name(...)` shared with the macro side, rewrites the call
site, and dedups against provider-compiled instances through the
wgsl-rs#5 provenance. Same-module instantiations skip the runtime
entirely (macro-time substitution + discovery + rewrite). v1
boundaries, each a loud fence or loud assembly error: calls chained
through a struct template's turbofish (`Wrapper::<T>::…`), method
turbofish const args, method args not mapping to enclosing params, and
deeper-than-one-level fn-dep chains inside method chunks.

**Statement macro args substitute toward extensions.** `Stmt::Macro` args
are opaque token strings invisible to every substitution visitor, but
method and type substitution now re-tokenize them and replace parameter
identifiers with concrete spellings, so extensions like crabslab's
`slab_read!(T, ..)` receive substituted args (which use the WGSL alias
spelling, e.g. `vec4f`).

### 2026-12-03: One merged generic-argument list, positionally, end to end

**Problem.** Turbofish arguments existed as parallel kind vecs at every
layer (`type_args` + `const_args` on calls, `method_type_args` +
`method_const_args` on paths, two ctor lists), and a bare ident naming an
entry point's const parameter fell through `Type::parse`'s struct
fallback into `Type::Struct { ident: "D" }`. The const-blind call then
stamped `_axis_mul_D` with an empty consts map and failed naga with "no
definition in scope", far from the source. The parallel-vec shape made
this silent: every conversion site had an untyped `..` pattern that
dropped whichever bucket it didn't name.

**Decision.** Call sites, struct references, and struct constructors all
carry ONE merged positional list: parse-side `GenericArg::Type(Type) |
Const { Param(encoded), Value }`, mirrored at IR by `GenericArg { Type,
Const(ConstArg) }` — and, as of this arc, on `Type::Struct` and
`Expr::Struct` in the IR too, so every layer downstream of parse can
represent and bind both kinds. `Param` carries the positional encoded
name (`{fn}_c{i}` for entry points), which is directly the runtime
consts-map key; kind mismatches against the declaration are loud errors,
never re-typing.

**Macro/runtime contract.** Calls whose arguments are all concrete stamp
at macro time; calls carrying a `ConstArg::Param` are RESOLVER-OWNED:
they ship through IR untouched (macro passes must neither key, enqueue,
nor rewrite them) and the runtime binds them while assembling an
instantiated module — `assemble_ir_resolved` walks the source's own
items, binds slots from the builder's type/consts maps, composes
`mangle([name, type args…, const args…])`, and stamps the target
instance through the same pipeline cross-source instantiations use, so
provenance dedup and the authored-collision check apply unchanged.
Leftover unbindable slots fail loudly. Two spelling rules are
load-bearing and deliberate: instance-name composition is BUCKETED
(types then consts — matching `build_instance_items`, which composes
from parallel vectors and loses written order), while the fn-path suffix
loop and TypeMethod composition spell per-slot identifier forms
(`const_value_to_ident` negatives, raw encoded names for `Param`s).
Mixed method calls (some args concrete, some params) still fence: the
`MethodTemplateDep` record only expresses positional type parameters,
with no literal or const slots; extending that alphabet is the natural
next step if demand appears.

**Why not earlier.** The unification had to land below every consumer at
once: a half-migrated layer re-creates exactly the silent-drop class
this kills. The committed fixture (`free_fn_const_generics_with_resources`)
pins the bug: its three `__validate_wgsl_instantiated_*` tests only pass
when parse, IR, static mirror, monomorphization, the runtime resolver,
and the renderer all agree on one list shape.

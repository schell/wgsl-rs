# syn-first rehome: design

- Epic: [wgslrs-20](#beads/wgslrs-20)
- Decided: 2026-12-04, planning session (Schell + agent)
- Status: design agreed; implementation is delegated to children [wgslrs-20.1](#beads/wgslrs-20.1) .. [wgslrs-20.7](#beads/wgslrs-20.7)
- Companion records: DEVLOG entries + book rewrite land in [wgslrs-20.6](#beads/wgslrs-20.6)

## 1. Problem

The pipeline maintains four representations of the same module plus three connector layers:

| # | Shape | Where | Lines |
|---|---|---|---|
| 1 | syn ItemMod | macro input | - |
| 2 | curated parse AST | wgsl-rs-macros/src/parse.rs | 12,420 |
| 3 | parallel visitor over shape 2 | parse_visitor.rs | 399 |
| 4 | owned IR | wgsl-rs-ir/src/types.rs | 1,255 |
| 5 | borrowed static mirror of shape 4 | static_ir.rs | 2,531 |
| 6 | convert 2 into 4 | ir_convert.rs | 1,284 |
| 7 | emit 4 as ctor fn / as static literals | ir_emit.rs + ir_emit_static.rs | 1,145 + 1,171 |

Every WGSL feature today crosses four type systems. The rewrite collapses the tree to
one shape (syn) and one wire format (the tokenized module text:
`to_token_stream().to_string()`), decoded at load by `syn::parse_str::<syn::File>`.

## 2. Line fate (measured 2026-12-04, wc -l)

| File (crates/wgsl-rs-macros unless noted) | Lines | Fate |
|---|---|---|
| parse.rs | 12,420 | deleted; the validation surface ports to the gate; the shape half is simply lost work |
| parse_visitor.rs | 399 | deleted; syn visit/fold replaces it |
| ir_convert.rs | 1,284 | deleted |
| ir_emit.rs | 1,145 | deleted |
| ir_emit_static.rs | 1,171 | deleted |
| wgsl-rs-ir/static_ir.rs | 2,531 | deleted |
| wgsl-rs-ir/types.rs | 1,255 | deleted (D7) |
| module_id.rs | 258 | deleted; id = hash(text + metadata) |
| monomorphize.rs | 6,075 | shrinks to validate + record; stamping dissolves into the runtime resolver (D5) |
| substitute.rs 1,789, suffix.rs 1,352, deshadow.rs 684, render.rs 2,166 (wgsl-rs-ir) | 5,991 | rewritten as syn Fold passes + a syn emitter |

Estimated net: -9 to -10k lines, roughly 40 percent of the macro + IR core, on top of
[wgslrs-19](#beads/wgslrs-19).

## 3. Decisions

All agreed 2026-12-04. Each is a stable point: revisit one and the design shifts with it.

| # | Decision | Consequence |
|---|---|---|
| D1 | `Source::text` is the tokenized module content, post-gate. WGSL-facing attributes stay in the text; the emitted CPU Rust keeps them stripped (as today); CPU-only items are dropped from the text | the text re-parses at load; linkage re-derives from annotations |
| D2 | Resource-pack lowering runs at load | one lowering implementation; the artifact stays close to authored code |
| D3 | `wgsl-rs-ir` is repurposed in place: the syn toolkit (gate, Fold passes, render); crate layout and publish setup unchanged | `wgsl_rs::ir` re-export is un-exposed; syn becomes a runtime dep of `wgsl-rs` (accepted while beta) |
| D4 | Extensions run at build: `WgslExtension::modify_module(&mut syn::ItemMod)`, after the gate, before serialization | the modified tree is the artifact; the runtime never links extension code; `MACROS` and the claim check are unchanged |
| D5 | Templates dissolve: no `GenericTemplate`, no `TemplateInstantiation`, no slicing metadata | runtime monomorphization discovers generic items by traversal over the parsed trees (wgslrs-19 stage 3) |
| D6 | Caches per `Source` (parsed tree, rendered WGSL); `instantiate()` returns an owned `Module` | no lifetime coupling between users and static data |
| D7 | The WGSL `Type` enum dies | Rust-spelled syn types everywhere; render-time name translation; tiny decoders only where Rust type syntax cannot carry WGSL semantics |

API breaks taken while beta: `Source::ir_constructor` removed; `GenericTemplate`,
`TemplateDependency`, `MethodDependency`, `TemplateInstantiation`,
`CompiledInstanceName` deleted; `Wgsl::to_ir` re-shaped (and `#[derive(Wgsl)]`
regenerated); `WgslExtension::modify_ir` re-shaped.

## 4. Architecture

### 4.1 Build time (proc macro)

```mermaid
flowchart TD
  A["#[wgsl] mod, as written"] --> B["syn::ItemMod, spans real"]
  B --> G["gate: validate + harvest<br/>syn Visit, errors collected"]
  G --> E["extensions: modify_module"]
  E --> T["text projection:<br/>tokenized module"]
  E --> C["CPU projection:<br/>strip WGSL attrs, pack rewrites<br/>identical to today minus parse.rs"]
  T --> S["WGSL_SOURCE id, name, text, edges, params"]
  G --> K["claim const + validation tests + builder"]
  S --> X["expansion"]
  C --> X
  K --> X
```

### 4.2 Load time (wgsl-rs runtime)

```mermaid
flowchart TD
  W["WGSL_SOURCE.text"] --> P["syn::parse_str::<syn::File><br/>cached per Source"]
  P --> L["lower Fold:<br/>packs, access macros, slab_copy, discard, vector cmp"]
  L --> AS["assemble graph:<br/>imports, then pub re-exports, then own items<br/>dedup by id"]
  AS --> M["runtime mono:<br/>discover, substitute, rename, rewrite calls"]
  M --> DS["deshadow Fold"]
  DS --> SUF["suffix Fold"]
  SUF --> RN["render: syn to WGSL"]
  RN --> OUT1["wgsl_source():<br/>rendered string, cached per Source"]
  RN --> OUT2["instantiate():<br/>owned Module"]
```

### 4.3 Two projections of one gated tree (D1)

```mermaid
flowchart LR
  T["gated syn tree,<br/>spans alive"] -->|"to_token_stream().to_string()"| X["Source.text:<br/>annotations kept"]
  T -->|"attr strip + CPU rewrites"| R["emitted Rust mod:<br/>annotations stripped"]
```

The gate runs once, pre-projection, against source with real spans. The text keeps stage,
IO and pack annotations so the runtime can re-derive IO tables and linkage; the CPU
projection strips exactly what rustc cannot digest, unchanged from today.

## 5. The wire format

### 5.1 Source after the flip

```rust
pub static WGSL_SOURCE: Source = Source {
    id: /* hash(text + metadata) */,
    name: "mymod",
    text: "/* tokenized module content, parseable as syn::File */",
    imports: &[&other::WGSL_SOURCE],
    reexports: &[&defs::WGSL_SOURCE],
    named_exports: &[NamedExport { .. }],
    module_type_params: &["frag_main_0", ..],
};
```

Deleted: `ir_constructor`, `templates`, `instantiations`, `compiled_instances`, and the
types they carried (`GenericTemplate`, `TemplateDependency`, `MethodDependency`,
`TemplateInstantiation`, `CompiledInstanceName`).

### 5.2 What survives into the text

| Kept | Why |
|---|---|
| fn, struct, enum, const, type-alias, impl items | the WGSL surface |
| stage attrs: `#[vertex]` `#[fragment]` `#[compute]` `#[workgroup_size(..)]` | runtime entry-point tables |
| IO annotations: `#[builtin(..)]` `#[location(N)]` `#[blend_src(N)]` `#[interpolate(..)]` `#[invariant]` | WGSL output + linkage |
| pack field annotations: `#[uniform(..)]` `#[storage(..)]` `#[texture(..)]` `#[sampler(..)]` `#[workgroup]` | loader lowering, `#[derive(BindGroup)]`, static analyzer |
| extension-visible attributes as left by extenders (derive, path attrs, ..) | extensibility + analysis |
| `ptr!(function, T)` in type position | not expressible in ordinary Rust type syntax |
| body access macros: `get!` `get_mut!` `load!` `slab_copy!` `discard!` | lowered at load (D2) |
| every generic item, with its type and const params | the resolver discovers by traversal (D5); dead generics are simply never resolved |

| Dropped | Why |
|---|---|
| `use` items | edges move to metadata; no Rust name resolution exists at load |
| `#[wgsl_ignore]` items and statement regions | CPU-only |
| `macro_rules!` items | CPU-only |
| `#[wgsl_allow(..)]` attributes | the gate consumed them |
| line comments | tokenization drops them; doc comments survive as `#[doc]` attribute tokens |

### 5.3 Ids

`id = hash(text + metadata)`: the text plus import/re-export/named-export paths plus
`module_type_params`. The `module_id.rs` descriptor (static-IR renderings of module,
templates, instantiations, extensions) is deleted. The two
`module_id_distinguishes_*` tests re-key onto the new inputs: re-export visibility and
named-export spellings must still split ids.

### 5.4 Module (owned)

```rust
pub struct Module {
    pub name: String,
    pub items: Vec<syn::Item>, // assembled + substituted + lowered
}
```

Internal state built per assembly: the struct registry, the signature table, and the
suffix type-import env. `wgsl_source()` renders to text; `instantiate()` (zero-arg for
concrete modules, `<T>` with `Type<Is = ..>` constraints for template modules) returns a
fresh owned `Module`.

Caches per `Source` (D6): the parsed tree in a `OnceLock`, and the assembled + rendered
string in a `OnceLock`. Assembly for `instantiate()` re-runs the graph over the cached
tree; it does not re-parse.

## 6. The gate (wgslrs-20.1)

One `syn::visit::Visit` over the pre-extension tree:

- **Infallible traversal, collected errors.** syn visitors return nothing, so every
  subset violation accumulates into a `Vec<Error>` (snafu, spanned). At the end the error
  list combines into one compile-error stream: all diagnostics for a module emit together
  (loud-early, loud-together).
- **Port map.** Each narrowing `TryFrom` in parse.rs becomes a gate check: swizzles,
  access-macro classification, zero-value arrays and suffix discipline, type-qualified
  paths, `ptr!` and deref rules (deref_validation.rs), pack annotation rules and body
  access rules (resource.rs), literal forms, entry-point attrs, `#[wgsl_allow]` warning
  names.
- **Harvest outputs.** Import, re-export and named-export edges (as path tokens, with the
  visibility split from the 2026-10-31 DEVLOG entry); `module_type_params` in the
  established encoding (pack slots, entry-point positional names); entry-point
  attributes; macro-claim names for the emitted claim const.
- **Post-gate discipline.** Downstream passes assume validated trees and hit
  `unreachable!()` on shapes the gate proves absent, per repo code style.
- **Home.** The gate lives in `wgsl-rs-ir` (shared crate), so both the proc-macro and, if
  it ever becomes useful, the runtime share one implementation.
- **Unchanged.** The emitted `any_ext_claims` compile-time checks and the
  `validate_with_instantiation_types` tests.

## 7. Extensions (D4, wgslrs-20.5)

```rust
pub trait WgslExtension {
    const MACROS: &[&str] = &[];
    fn modify_module(m: &mut syn::ItemMod);
}
```

Timing: build, after the gate, before serialization. The modified tree is the serialized
artifact, so the runtime never links extension code and extension cost never lands at
shader load.

Statement macros that extensions lower were opaque token strings before; as syn nodes
(`Expr::Macro`, statement `ItemMacro`) they fold natively, and the old
re-tokenization choreography for substituted macro args disappears with it.

Downstream migrations (crabslab, renderling) ride wgslrs-20.5. The claim check is
unchanged: gate-harvested macro names must each be claimed by one listed extension
`MACROS` const, verified at compile time.

## 8. Runtime monomorphization (D5)

Templates as a runtime concept are gone. What remains is a resolver traversal over the
parsed trees, the wgslrs-19 principle (the macro validates and records, the runtime is
the single monomorphizer) taken to the end of the road:

```mermaid
flowchart TD
  A["assembled item list"] --> B["walk bodies:<br/>turbofish calls, method turbofish,<br/>struct turbofish, reachability"]
  B --> C{"callee generic?"}
  C -->|"yes"| D["resolve item by name<br/>pub edges for downstream,<br/>all edges for own assembly"]
  D --> E["substitute args:<br/>Wgsl trait syn types + const literals"]
  E --> F["rename:<br/>mangle + instance names + methods"]
  F --> G["rewrite call sites"]
  G --> B
  C -->|"no"| H["keep as written"]
  H --> I["dedup key: source id, name, rendered args"]
```

- **Naming.** `mangle.rs` is unchanged. Fn instances: name + mangled args. Struct
  template instances rename the struct and its members. Methods use
  `mangle_method_name`. Struct turbofish spellings in bodies rewrite to instance names.
- **Const args.** The wgslrs-4.7 binder maps onto native syn const-generic argument
  nodes; no owned binder remains.
- **Dedup.** Key `(source id, item name, rendered args)` per assembly. The macro-time
  stamping and its provenance records are gone.
- **Dead generics** never resolve, so they never reach WGSL; no elision machinery.
- **Error timing** moves to assembly, per wgslrs-19: cross-module mangling collisions,
  instance explosion, and unresolved-template references are loud at load with
  `SourceError`. The rustc-vs-WGSL reachability gap (WGSL-only entry points) is
  documented in 20.6.

## 9. Passes over syn (wgslrs-20.3)

| Pass | Today | After |
|---|---|---|
| render | walk owned IR, 4-space writer | walk syn; writer style carried over; golden-identical output is the bar |
| deshadow | IR mutation | Fold; Rust scoping read straight from blocks and patterns |
| suffix | expected-type propagation over IR | Fold over syn expressions; anchors unchanged (return types, lets, operands, ranges, selectors) |
| substitute + rename | IR maps | Fold; instance renaming included |
| lower (new) | build-time rewrites | load-time Fold: packs, access macros, slab_copy, discard, vector cmp |
| names | mangle.rs, builtin_lookup.rs | kept as tables |

Order at load mirrors today: lower, then mono/substitute, then deshadow, then suffix,
then render. Byte-identical WGSL versus the IR path is the acceptance bar for every
roundtrip fixture, gpu-tests shader, and example module in the parity harness.

## 10. Types without a Type enum (D7)

There is no WGSL type model left. Trees carry Rust-spelled types; substitution splices
syn nodes; rendering translates names.

```rust
pub trait Wgsl {
    fn wgsl_type() -> syn::Type; // Rust-spelled, parse-quote built
}
```

- `#[derive(Wgsl)]` emits `parse_quote!(Ident)` for structs and `parse_quote!(u32)` for
  enums. std types spell themselves (`Vec4f`, `RuntimeArray<u32>`, ..).
- Render carries the Rust-to-WGSL name table (`Vec4f` to `vec4<f32>`,
  `Texture2D<f32>` to `texture_2d<f32>`, literal suffix discipline) plus instance-name
  lookups for renamed struct templates.
- Decoders exist only where Rust type syntax cannot carry WGSL semantics: `ptr!` macro
  args, texture and storage wrapper kinds, texel formats, atomics. One small decoder
  module in `wgsl-rs-ir`.
- WGSL section 14.4.1 buffer sizing runs on parsed field types plus the struct
  registry; the analyzer and render share one decoding story.

## 11. Linkage analyzer (wgslrs-20.7)

`wgsl-rs-linkage-wgpu/src/analysis.rs` consumes assembled trees instead of
`ir::Module`: pack annotations give binding kinds, group/binding pairs, access modes
and inner types (wrapper first-generic-arg rule); stage attributes and
`workgroup_size` give entry-point tables; transitive stage reachability (wgsl-rs#177)
walks syn fn bodies; sizing uses parsed structs. It must land before the 20.4 flip;
IR-based fallbacks die with it.

## 12. Migration plan

| Order | Bead | Lands | Dies with it |
|---|---|---|---|
| 1 | [wgslrs-20.1](#beads/wgslrs-20.1) | gate over syn, additive, IR path untouched | nothing |
| 2 | [wgslrs-20.2](#beads/wgslrs-20.2) | `Source.text` + metadata + parse cache; dual path behind a `legacy-ir` feature on `wgsl-rs` | nothing |
| 3 | [wgslrs-20.3](#beads/wgslrs-20.3) | render + Fold passes over syn; golden parity | nothing |
| 4 | [wgslrs-20.5](#beads/wgslrs-20.5) | `modify_module`; two downstream extension migrations | nothing |
| 5 | [wgslrs-20.7](#beads/wgslrs-20.7) | linkage analyzer on trees | nothing |
| 6 | [wgslrs-20.4](#beads/wgslrs-20.4) | flip default to text | everything in the fate table, the `legacy-ir` feature, dead IR fallbacks |
| 7 | [wgslrs-20.6](#beads/wgslrs-20.6) | DEVLOG entries, book rewrite, bench record | - |

20.4 stays last among the code stages; it is the only stage that deletes, and the flip
must follow 20.7 so the analyzer never runs without trees.

**Parity harness.** From 20.2 onward, one binary in `roundtrip-tests` renders every
fixture through the IR path and the text path and asserts byte equality across the
roundtrip suite, gpu-tests, and every `crates/example` module. Deleted at 20.4.

**Bench (the #221 arc).** Baseline today (fast-compile statics): incremental edit-in-mod
0.60s, line-above 0.43s, macro expansion 1.098s median on the 44-mod project. The text
emission target: expansion below both prior states, since the artifact is a string
literal (data, not codegen) plus metadata slices; LLVM stays inert. Measure with
`cargo xtask bench` at 20.4 and record both directions in the DEVLOG entry.

## 13. Risks

| Risk | Weight | Mitigation |
|---|---|---|
| gate completeness (the parse.rs port surface) | the biggest chunk of 20.1, slow not hard | ui tests + the parity harness; errors emit together so authors fix in one pass |
| render byte-equivalence over syn | medium | golden fixtures; writer carried over; each divergence recorded as an explicit accepted diff |
| syn in user binaries | accepted | beta; workspace pins syn; documented cost |
| upstream syn churn | accepted | bump discipline; gate keeps subset shape independent of syn drift where cheap |
| mono error timing at assembly | accepted per wgslrs-19 | documented in 20.6; SourceError keeps locality |
| extension API break | two downstream migrate in 20.5 | lands while beta |

## 14. Open questions

1. `#[cfg(..)]` on wgsl-facing items: rejected today either way? Decide during the gate
   port; default is a loud rejection.
2. Array lengths after substitution: const-param and abstract-integer rendering. Pin
   during 20.3 against the WGSL spec section.
3. Cache invalidation: never (`Source` is static and id-addressed). Confirm during 20.2
   profiling.
4. `builder.rs` shape: `Type<Is = ..>` constraints stay; the substitution map keys are
   `module_type_params` slot names. Confirm during 20.2 and 20.4.

## 15. References

- Epic and children: [wgslrs-20](#beads/wgslrs-20), 20.1 to 20.7.
- Supersedes: [wgslrs-18](#beads/wgslrs-18) (static-mirror derive; stays open until this
  epic lands, then closes), schell-186.2 (postcard emission, closed).
- Composes with: [wgslrs-19](#beads/wgslrs-19) (macro validates + records, the runtime
  monomorphizes) and wgslrs-4.7 (const-arg binder onto syn nodes, closed).
- DEVLOG context: 2026-11-29 (macro-time mono), the #221/#222 static-literal arc.
- GitHub: issues #221 #222 #114 #195 #237 #238 #245.
- Book chapters touched in 20.6: the-wgsl-macro, modules-and-imports, generics,
  extensions, reference/ir-types (deleted), reference/supported-subset, validation.

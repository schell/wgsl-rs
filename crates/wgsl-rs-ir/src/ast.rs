//! `syn` based AST.
use snafu::prelude::*;
use syn::visit::{self, Visit};

pub mod attributes;

#[derive(Debug, Snafu)]
pub enum SyntaxError {
    #[snafu(
        display("Encountered unsupported Rust syntax{}",
        if note.is_empty() { ".".into() } else { format!(":\n{note}.")})
    )]
    Unsupported {
        span: proc_macro2::Span,
        note: String,
    },
}

impl SyntaxError {
    fn span(&self) -> proc_macro2::Span {
        match self {
            SyntaxError::Unsupported { span, .. } => *span,
        }
    }
}

#[derive(Default)]
pub struct Dummy {}

impl<'ast> visit::Visit<'ast> for Dummy {}

#[derive(Default)]
pub struct ValidateSupportedSyntax {
    errors: Vec<SyntaxError>,
}

impl<'ast> ValidateSupportedSyntax {
    /// Run the validator.
    pub fn run(&mut self, item_mod: &'ast syn::ItemMod) {
        if let Some((_, items)) = &item_mod.content {
            items.iter().for_each(|i| self.visit_item(i));
        }
    }

    /// Enqueue an "unsupported syntax" error.
    fn unsupported(&mut self, note: impl AsRef<str>, node: &'ast impl syn::spanned::Spanned) {
        self.errors.push(
            UnsupportedSnafu {
                note: note.as_ref().to_string(),
                span: node.span(),
            }
            .build(),
        );
    }

    /// Combine every collected syntax error into one compile-error block.
    /// `syn::Error::combine` keeps each error's own span, so the compiler
    /// annotates each offending source location separately.
    pub fn compile_errors(&self) -> Option<proc_macro2::TokenStream> {
        let mut combined: Option<syn::Error> = None;
        for error in self.errors.iter() {
            // snafu renders `SyntaxError` via Display; spans from a
            // proc-macro's parsed input are real source spans on stable.
            let error = syn::Error::new(error.span(), error.to_string());
            match &mut combined {
                None => combined = Some(error),
                Some(previous) => previous.combine(error),
            }
        }
        combined.map(|error| error.to_compile_error())
    }
}

impl<'ast> visit::Visit<'ast> for ValidateSupportedSyntax {
    // ===== Unsupported items =====
    //
    // Category nodes only. The root module is never visited here (`run`
    // seeds on its contents). Nested mods reject: they never produced
    // WGSL, and a silent no-op module is the exact failure mode the gate
    // exists to prevent; the CPU-only spelling is an explicit
    // `#[wgsl_ignore]`.
    //
    // Literals reject in expression position, not `visit_lit`,
    // because attribute metadata (`#[doc = "text"]`) carries string
    // literals that are legal to keep. Type, statement and item macros are
    // NOT rejected here: `ptr!(..)` types and extension-consumed macros
    // must survive the gate; classification by macro name comes at
    // harvest.

    // ===== Attributes =====
    //
    // An attribute meta's VALUE is never a WGSL expression. In syn 2
    // doc comments arrive as `#[doc = "..."]` name-value metas whose
    // value is a visited expression; without this override every doc
    // comment on every fn in a module trips the expression-position
    // literal check below. The attribute's path still walks so
    // per-attribute classification can extend here over time.

    fn visit_attribute(&mut self, node: &'ast syn::Attribute) {
        self.visit_path(node.meta.path());
    }

    /// A `mod` nested below the root of a `#[wgsl]` module never produces
    /// WGSL and its names are invisible to the WGSL world, so silently
    /// accepting it misleads authors into expecting GPU behavior. CPU-only
    /// scopes are declared explicitly with `#[wgsl_ignore]`, which this
    /// gate exempts before reaching here.
    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        self.unsupported(
            "modules nested inside a WGSL module produce no WGSL; if this \
             module is CPU-only, mark it `#[wgsl_ignore]`",
            node,
        );
    }

    fn visit_item_extern_crate(&mut self, node: &'ast syn::ItemExternCrate) {
        self.unsupported("`extern crate` has no WGSL representation", node);
    }

    fn visit_item_foreign_mod(&mut self, node: &'ast syn::ItemForeignMod) {
        self.unsupported("foreign items have no WGSL representation", node);
    }

    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        self.unsupported("statics have no WGSL representation", node);
    }

    fn visit_item_union(&mut self, node: &'ast syn::ItemUnion) {
        self.unsupported("unions have no WGSL representation", node);
    }

    fn visit_item_trait_alias(&mut self, node: &'ast syn::ItemTraitAlias) {
        self.unsupported("trait aliases have no WGSL representation", node);
    }

    /// Macro output the gate cannot see into cannot carry WGSL semantics:
    /// reject on principle. (Empty verbatim tokens are parse artifacts and
    /// pass.) CPU-only items carrying `#[wgsl_ignore]` are exempt from the
    /// walk entirely (statement-level regions come with the wgslrs-2 port;
    /// today only items are honored here).
    fn visit_item(&mut self, node: &'ast syn::Item) {
        if attributes::item_has_wgsl_ignore(node) {
            return;
        }
        if let syn::Item::Verbatim(tokens) = node
            && !tokens.is_empty()
        {
            self.unsupported("opaque (macro-produced) items are not supported", node);
            return;
        }
        visit::visit_item(self, node);
    }

    // ===== Unsupported types =====

    // `ptr!(..)` in type position is a `TypeMacro` and stays legal; this
    // rejects Rust `fn` pointer types.
    fn visit_type_bare_fn(&mut self, node: &'ast syn::TypeBareFn) {
        self.unsupported("fn pointers have no WGSL representation", node);
    }

    // WGSL pointers are spelled `ptr!(..)`; `*const`/`*mut` do not exist
    // in WGSL.
    fn visit_type_ptr(&mut self, node: &'ast syn::TypePtr) {
        self.unsupported("raw pointer types are not supported; use `ptr!()`", node);
    }

    fn visit_type_slice(&mut self, node: &'ast syn::TypeSlice) {
        self.unsupported("slice types have no WGSL representation", node);
    }

    fn visit_type_tuple(&mut self, node: &'ast syn::TypeTuple) {
        self.unsupported("tuple types have no WGSL representation", node);
    }

    fn visit_type_trait_object(&mut self, node: &'ast syn::TypeTraitObject) {
        self.unsupported("trait objects have no WGSL representation", node);
    }

    fn visit_type_impl_trait(&mut self, node: &'ast syn::TypeImplTrait) {
        self.unsupported("`impl Trait` argument types are not supported", node);
    }

    fn visit_type_infer(&mut self, node: &'ast syn::TypeInfer) {
        self.unsupported("`_` types are not supported", node);
    }

    // TODO(verify): confirm against the parse-level rejection.
    fn visit_type_never(&mut self, node: &'ast syn::TypeNever) {
        self.unsupported("the never type has no WGSL representation", node);
    }

    // ===== Lifetimes =====
    //
    // References (`&T`, `&mut T`) stay legal because packs and `ptr!`
    // expansions use them, but WGSL has no lifetimes of its own.
    // TODO(verify) against parse.rs.

    fn visit_lifetime_param(&mut self, node: &'ast syn::LifetimeParam) {
        self.unsupported("lifetimes are not supported", node);
    }

    fn visit_bound_lifetimes(&mut self, node: &'ast syn::BoundLifetimes) {
        self.unsupported(
            "higher-ranked lifetimes (`for<'a>`) are not supported",
            node,
        );
    }

    fn visit_precise_capture(&mut self, node: &'ast syn::PreciseCapture) {
        self.unsupported("`use<..>` precise captures are not supported", node);
    }

    fn visit_predicate_lifetime(&mut self, node: &'ast syn::PredicateLifetime) {
        self.unsupported("lifetime bounds are not supported", node);
    }

    fn visit_variadic(&mut self, node: &'ast syn::Variadic) {
        self.unsupported("variadic parameters are not supported", node);
    }

    // ===== Verbatim expressions =====

    fn visit_expr(&mut self, node: &'ast syn::Expr) {
        if let syn::Expr::Verbatim(tokens) = node
            && !tokens.is_empty()
        {
            self.unsupported(
                "opaque (macro-produced) expressions are not supported",
                node,
            );
            return;
        }
        visit::visit_expr(self, node);
    }

    // ===== Unsupported expressions =====

    fn visit_expr_closure(&mut self, node: &'ast syn::ExprClosure) {
        self.unsupported("closures have no WGSL representation", node);
    }

    fn visit_expr_async(&mut self, node: &'ast syn::ExprAsync) {
        self.unsupported("async blocks are not supported", node);
    }

    fn visit_expr_await(&mut self, node: &'ast syn::ExprAwait) {
        self.unsupported("await expressions are not supported", node);
    }

    fn visit_expr_try(&mut self, node: &'ast syn::ExprTry) {
        self.unsupported("the `?` operator is not supported", node);
    }

    fn visit_expr_try_block(&mut self, node: &'ast syn::ExprTryBlock) {
        self.unsupported("`try { .. }` blocks are not supported", node);
    }

    fn visit_expr_yield(&mut self, node: &'ast syn::ExprYield) {
        self.unsupported("yield expressions are not supported", node);
    }

    fn visit_expr_unsafe(&mut self, node: &'ast syn::ExprUnsafe) {
        self.unsupported("unsafe expressions are not supported", node);
    }

    fn visit_expr_raw_addr(&mut self, node: &'ast syn::ExprRawAddr) {
        self.unsupported("`&raw` expressions are not supported", node);
    }

    // TODO(verify) against the parse-level rejection.
    fn visit_expr_const(&mut self, node: &'ast syn::ExprConst) {
        self.unsupported("inline `const { .. }` blocks are not supported", node);
    }

    // TODO(verify): `match` covers what `if/while let` can express.
    fn visit_expr_let(&mut self, node: &'ast syn::ExprLet) {
        self.unsupported(
            "`if let` / `while let` are not supported; use `match`",
            node,
        );
    }

    fn visit_expr_infer(&mut self, node: &'ast syn::ExprInfer) {
        self.unsupported("`_` expressions are not supported", node);
    }

    // Literals reject in expression position only, never via `visit_lit`:
    // attribute metadata (`#[doc = "text"]`) carries string literals.
    fn visit_expr_lit(&mut self, node: &'ast syn::ExprLit) {
        match &node.lit {
            syn::Lit::Bool(_) | syn::Lit::Int(_) | syn::Lit::Float(_) => {
                visit::visit_expr_lit(self, node)
            }
            _ => self.unsupported(
                "string, char, c-string and byte literals have no WGSL representation",
                node,
            ),
        }
    }

    // ===== Unsupported patterns =====
    //
    // The subset is: identifier patterns (optionally typed), wildcards in
    // match default arms, and or-patterns in match-arm selector position
    // (`1 | 2 | 3` lowers to WGSL's multi-selector `case 1, 2, 3:`,
    // proven supported by parse.rs's `parse_match_arm_pattern`). The
    // ported match-arm checker owns the or-pattern RULES (mixed default
    // selectors, expression selectors under wgsl_allow); the gate only
    // fences shapes that checker never sees. Everything else rejects.

    fn visit_pat_tuple(&mut self, node: &'ast syn::PatTuple) {
        self.unsupported("tuple patterns (destructuring) are not supported", node);
    }

    fn visit_pat_tuple_struct(&mut self, node: &'ast syn::PatTupleStruct) {
        self.unsupported("tuple-struct patterns are not supported", node);
    }

    fn visit_pat_struct(&mut self, node: &'ast syn::PatStruct) {
        self.unsupported("struct patterns (destructuring) are not supported", node);
    }

    // Range patterns reject at the generic pattern node: syn models
    // `Pat::Range` as `ExprRange` (`PatRange = ExprRange`), so
    // `visit_expr_range` cannot distinguish a for-loop bound (legal) from
    // a range pattern (invalid: WGSL case selectors are const
    // expressions). One check on `Pat::Range` here covers match arms and
    // lets.
    fn visit_pat(&mut self, node: &'ast syn::Pat) {
        if let syn::Pat::Range(_) = node {
            self.unsupported(
                "range patterns are not supported; WGSL case selectors are const expressions",
                node,
            );
            return;
        }
        visit::visit_pat(self, node);
    }

    fn visit_pat_slice(&mut self, node: &'ast syn::PatSlice) {
        self.unsupported("slice patterns are not supported", node);
    }

    fn visit_pat_rest(&mut self, node: &'ast syn::PatRest) {
        self.unsupported("rest patterns (`..`) are not supported", node);
    }

    fn visit_pat_reference(&mut self, node: &'ast syn::PatReference) {
        self.unsupported("`&x` patterns are not supported", node);
    }

    // TODO(verify) against the parse-level rejection.
    fn visit_pat_paren(&mut self, node: &'ast syn::PatParen) {
        self.unsupported("parenthesized patterns are not supported", node);
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn hello_triangle() {
        const SRC: &str = r#"
            pub mod hello_triangle {
                //! This is a "hello world" shader that shows a triangle with changing
                //! color. Original source is [here](https://google.github.io/tour-of-wgsl/).

                // Glob and named imports work, but hey, imports work!
                use wgsl_rs::std::*;

                // Define a uniform in both Rust and WGSL as a pack field.
                pub struct HelloTrianglePack {
                    #[uniform(group(0), binding(0))]
                    pub frame: Uniform<u32>,
                }

                #[vertex]
                pub fn vtx_main(#[builtin(vertex_index)] vertex_index: u32) -> Vec4f {
                    const POS: [Vec2f; 3] = [vec2f(0.0, 0.5), vec2f(-0.5, -0.5), vec2f(0.5, -0.5)];

                    let position = POS[vertex_index as usize];
                    vec4f(position.x, position.y, 0.0, 1.0)
                }

                #[fragment]
                pub fn frag_main(pack: &HelloTrianglePack) -> Vec4f {
                    vec4f(1.0, sin(f32(load!(pack.frame)) / 128.0), 0.0, 1.0)
                }
            }
        "#;

        let item_mod: syn::ItemMod = syn::parse_str(SRC).unwrap();
        let mut validator = ValidateSupportedSyntax::default();
        validator.run(&item_mod);
        if let Some(err) = validator.compile_errors() {
            panic!("{err}");
        }
    }
}

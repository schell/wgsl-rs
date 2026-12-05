//! Collecting and operating on AST attributes.

pub fn item_attrs(node: &syn::Item) -> &[syn::Attribute] {
    match node {
        syn::Item::Const(i) => &i.attrs,
        syn::Item::Enum(i) => &i.attrs,
        syn::Item::ExternCrate(i) => &i.attrs,
        syn::Item::Fn(i) => &i.attrs,
        syn::Item::ForeignMod(i) => &i.attrs,
        syn::Item::Impl(i) => &i.attrs,
        syn::Item::Macro(i) => &i.attrs,
        syn::Item::Mod(i) => &i.attrs,
        syn::Item::Static(i) => &i.attrs,
        syn::Item::Struct(i) => &i.attrs,
        syn::Item::Trait(i) => &i.attrs,
        syn::Item::TraitAlias(i) => &i.attrs,
        syn::Item::Type(i) => &i.attrs,
        syn::Item::Union(i) => &i.attrs,
        syn::Item::Use(i) => &i.attrs,
        // syn enums are #[non_exhaustive]; an unknown future variant has
        // no attrs we can read, so the conservative answer is empty.
        _ => &[],
    }
}

/// Whether an attribute slice carries `#[wgsl_ignore]`.
pub(crate) fn has_wgsl_ignore(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| attr.path().is_ident("wgsl_ignore"))
}

/// Whether a top-level item carries `#[wgsl_ignore]`.
///
/// `syn::Item` is an enum whose variants each carry their own `attrs`
/// fields; there is no unified accessor, so one match it is.
pub(crate) fn item_has_wgsl_ignore(node: &syn::Item) -> bool {
    has_wgsl_ignore(item_attrs(node))
}

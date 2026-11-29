//! Runtime method-template dependencies (wgslrs-17.6): a shipped template
//! body calling a generic method with the enclosing template's params
//! instantiates the shipped method template and rewrites the call site at
//! runtime, on both the text and the IR assembly paths.
//!
//! The provider's `go<T>` calls `Counter::add::<T>`; when the consumer
//! instantiates `go::<u32>(..)` the assembled source contains
//! `go_u32` calling `Counter_add_u32`, naga-valid. The wgsl-rs#5
//! provenance keeps provider-compiled instances deduplicated to a single
//! definition.

use wgsl_rs::wgsl;

#[wgsl(crate_path = wgsl_rs)]
pub mod provider {
    pub struct Counter {
        pub n: u32,
    }

    impl Counter {
        pub fn add<U: std::ops::Add<Output = U>>(x: U, y: U) -> U {
            x + y
        }
    }

    pub fn go<T: std::ops::Add<Output = T>>(x: T, y: T) -> T {
        Counter::add::<T>(x, y)
    }

    /// The provider's own call compiles `go_u32` and `Counter_add_u32`
    /// into its chunk at macro time, exercising the wgsl-rs#5 provenance
    /// dedup against the consumer's runtime instantiation.
    pub fn direct() -> u32 {
        go::<u32>(3u32, 4u32)
    }
}

#[wgsl(crate_path = wgsl_rs)]
pub mod consumer {
    use super::provider::*;

    pub fn run() -> u32 {
        go::<u32>(1u32, 2u32)
    }
}

#[test]
fn runtime_method_dep_both_worlds() {
    // CPU: plain Rust, the macro-time monomorphization path.
    assert_eq!(provider::direct(), 7u32);
    assert_eq!(consumer::run(), 3u32);

    // Text path: the method chunk lands and the shipped call site is
    // rewritten.
    let source = consumer::WGSL_SOURCE.wgsl_source().unwrap();
    assert_eq!(
        source.matches("fn Counter_add_u32(").count(),
        1,
        "expected exactly one Counter_add_u32 definition, got:\n{source}"
    );
    assert!(
        source.contains("return Counter_add_u32(x, y);"),
        "expected the method call rewritten inside go_u32, got:\n{source}"
    );
    assert!(
        !source.contains("Counter::add::<"),
        "no symbolic method call may reach WGSL, got:\n{source}"
    );
    assert!(
        source.contains("fn go_u32("),
        "expected the go instance, got:\n{source}"
    );

    // IR path assembles the same instances and naga validates.
    let assembled = consumer::WGSL_SOURCE.assemble_ir().unwrap();
    let rendered = assembled.wgsl_source();
    assert_eq!(
        rendered.matches("fn Counter_add_u32(").count(),
        1,
        "expected exactly one Counter_add_u32 definition, got:\n{rendered}"
    );
    assert!(
        rendered.contains("return Counter_add_u32(x, y);"),
        "expected the method call rewritten inside go_u32, got:\n{rendered}"
    );
    #[cfg(feature = "validation")]
    {
        wgsl_rs::validate_wgsl_source(&source).expect("text path output must naga-validate");
        wgsl_rs::validate_wgsl_source(&rendered).expect("IR path output must naga-validate");
    }
}

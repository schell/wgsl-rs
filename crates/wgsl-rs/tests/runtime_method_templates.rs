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

#[wgsl(crate_path = wgsl_rs)]
pub mod multi_counter {
    pub struct Counter {
        pub n: u32,
    }

    impl Counter {
        pub fn add<U: std::ops::Add<Output = U>>(x: U, y: U) -> U {
            x + y
        }
    }

    /// Two dep targets of the same method in one shipped body: with T
    /// and U as the enclosing params, `add::<T>` and `add::<U>` record
    /// two MethodDependencies ([0] and [1]) and each call site must be
    /// rewritten to its OWN instance, not to the first in the list.
    pub fn pair_go<T: std::ops::Add<Output = T> + Copy, U: std::ops::Add<Output = U> + Copy>(
        t: T,
        u: U,
    ) -> U {
        Counter::add::<T>(t, t);
        Counter::add::<U>(u, u)
    }
}

#[wgsl(crate_path = wgsl_rs)]
pub mod multi_mapping {
    use super::multi_counter::*;

    pub fn run() -> f32 {
        pair_go::<u32, f32>(2u32, 3.0f32)
    }
}

#[wgsl(crate_path = wgsl_rs)]
pub mod compound_provider {
    pub struct Counter {
        pub n: u32,
    }

    impl Counter {
        pub fn take<U>(u: U) -> U {
            u
        }
    }

    pub fn go<T>(x: T) -> T {
        Counter::take::<T>(x)
    }

    pub fn go_array_alias() -> u32 {
        go::<[u32; 4]>([1u32, 2u32, 3u32, 4u32])[1]
    }

    /// The provider's own call compiles `go_array_u32_4` and
    /// `Counter_take_array_u32_4` into its chunk at macro time,
    /// pinning macro-side name composition for compound args.
    pub fn direct() -> u32 {
        go_array_alias()
    }
}

#[wgsl(crate_path = wgsl_rs)]
pub mod compound_consumer {
    use super::compound_provider::*;

    pub fn run() -> u32 {
        go::<[u32; 4]>([7u32, 8u32, 9u32, 10u32])[3]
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

#[test]
fn runtime_method_dep_two_mappings_target_their_own_instances() {
    // CPU: plain Rust, the macro-time monomorphization path also resolves
    // through multi_counter (the runtime assembly re-instantiates both
    // chunks from the consumer's concrete call).
    assert_eq!(multi_mapping::run(), 6.0f32);

    // Runtime: both method instances exist exactly once, and each call
    // site points at its own mapping's instance.
    let source = multi_mapping::WGSL_SOURCE.wgsl_source().unwrap();
    assert!(
        source.contains("fn Counter_add_u32("),
        "expected the T-mapped instance, got:\n{source}"
    );
    assert!(
        source.contains("fn Counter_add_f32("),
        "expected the U-mapped instance, got:\n{source}"
    );
    assert!(
        source.contains("Counter_add_u32(t, t);"),
        "expected the T call on its own instance, got:\n{source}"
    );
    assert!(
        source.contains("Counter_add_f32(u, u);"),
        "expected the U call on its own instance, got:\n{source}"
    );
    assert!(
        !source.contains("Counter_add_u32(u, u)"),
        "the U call must not be retargeted at the first rewrite, got:\n{source}"
    );

    // IR path assembles the same two instances and naga validates.
    let rendered = multi_mapping::WGSL_SOURCE
        .assemble_ir()
        .unwrap()
        .wgsl_source();
    assert!(
        rendered.contains("fn Counter_add_u32(") && rendered.contains("fn Counter_add_f32("),
        "expected both instances on the IR path too, got:\n{rendered}"
    );
    assert!(
        rendered.contains("Counter_add_f32(u, u);"),
        "expected the U call on its own instance on the IR path, got:\n{rendered}"
    );
    #[cfg(feature = "validation")]
    {
        wgsl_rs::validate_wgsl_source(&source).expect("text path output must naga-validate");
        wgsl_rs::validate_wgsl_source(&rendered).expect("IR path output must naga-validate");
    }
}

#[test]
fn runtime_method_dep_compound_args_match_macro_time_names() {
    // CPU: the provider's own call compiles `go_array_u32_4` and
    // `Counter_take_array_u32_4` into its chunk at macro time.
    assert_eq!(compound_provider::direct(), 2u32);
    assert_eq!(compound_consumer::run(), 10u32);

    // Runtime: the consumer's instantiation must reuse the provider's
    // provenance to dedup to exactly one definition of each, with the
    // instance name composed EXACTLY as the macro-side mangle_method_name
    // does (the mangled array component escapes identically on both
    // sides, per `type_to_ident` parity).
    let source = compound_consumer::WGSL_SOURCE.wgsl_source().unwrap();
    assert_eq!(
        source.matches("fn Counter_take__2array_u32_4(").count(),
        1,
        "expected exactly one Counter_take__2array_u32_4 (length-mangled) definition, \
         got:\n{source}"
    );
    assert_eq!(
        source.matches("fn go__2array_u32_4(").count(),
        1,
        "expected exactly one go__2array_u32_4 definition, got:\n{source}"
    );
    assert!(
        source.contains("return Counter_take__2array_u32_4(x);"),
        "expected the method call rewritten inside go__2array_u32_4, got:\n{source}"
    );

    // IR path: identical parity with the macro-side names.
    let rendered = compound_consumer::WGSL_SOURCE
        .assemble_ir()
        .unwrap()
        .wgsl_source();
    assert_eq!(
        rendered.matches("fn Counter_take__2array_u32_4(").count(),
        1,
        "expected exactly one Counter_take__2array_u32_4 on the IR path, got:\n{rendered}"
    );
    #[cfg(feature = "validation")]
    {
        wgsl_rs::validate_wgsl_source(&source).expect("text path output must naga-validate");
        wgsl_rs::validate_wgsl_source(&rendered).expect("IR path output must naga-validate");
    }
}

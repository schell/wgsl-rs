//! Cross-source assembly dedup must tell provenance from coincidence.
//!
//! A runtime template instantiation is silently deduplicated only when
//! the defining source's chunk contains the very same compiled instance
//! (its macro-time monomorphizer emitted it, recorded in
//! `Source::compiled_instances`). A name that merely coincides — an
//! unrelated fn the provider authored — used to silently skip the
//! runtime instance, retargeting the rewritten call at the wrong
//! definition (wgsl-rs#5); assembly now errors instead, on both the
//! text and the IR path.

use wgsl_rs::wgsl;

#[wgsl(crate_path = wgsl_rs)]
pub mod legit_provider {
    pub fn check<const B: bool>(value: u32) -> u32 {
        if B { value + 1u32 } else { value }
    }

    /// The provider's own call compiles `check_true` at macro time, so
    /// its chunk contains the very instance a consumer requests.
    pub fn self_call(value: u32) -> u32 {
        check::<true>(value)
    }
}

#[wgsl(crate_path = wgsl_rs)]
pub mod legit_consumer {
    use super::legit_provider::*;

    pub fn run(value: u32) -> u32 {
        check::<true>(value)
    }
}

#[wgsl(crate_path = wgsl_rs, skip_validation)]
pub mod colliding_provider {
    pub fn check<const B: bool>(value: u32) -> u32 {
        if B { value * 2u32 } else { value }
    }

    /// An unrelated concrete fn whose name coincides with the mangled
    /// instantiation of `check::<true>`.
    pub fn check_true() -> u32 {
        42u32
    }
}

#[wgsl(crate_path = wgsl_rs, skip_validation)]
pub mod colliding_consumer {
    use super::colliding_provider::*;

    pub fn run(value: u32) -> u32 {
        check::<true>(value)
    }
}

#[test]
fn own_instantiation_dedup_still_skips_silently() {
    // CPU world: both worlds agree on the call's value.
    assert_eq!(legit_provider::self_call(1u32), 2u32);
    assert_eq!(legit_consumer::run(1u32), 2u32);
    let run_value = legit_consumer::run(3u32);

    // WGSL world: the provider's chunk contains the compiled instance;
    // assembling the consumer must skip the runtime chunk (no double
    // definition) and `check_true` must appear exactly once.
    let source = legit_consumer::WGSL_SOURCE.wgsl_source().unwrap();
    assert_eq!(
        source.matches("fn check_true(").count(),
        1,
        "expected exactly one emitted check_true, got:\n{source}"
    );
    let ir = legit_consumer::WGSL_SOURCE.assemble_ir().unwrap();
    let ir_source = ir.wgsl_source();
    assert_eq!(
        ir_source.matches("fn check_true(").count(),
        1,
        "expected exactly one emitted check_true, got:\n{ir_source}"
    );
    let _ = run_value;
}

#[test]
fn coincidental_name_collisions_error_loudly() {
    // The consumer requests check::<true>; the provider's chunk already
    // defines `check_true` as an authored, unrelated fn. Both assembly
    // paths must report the collision instead of silently skipping the
    // instance (which would retarget the call at the unrelated body).
    let text_err = colliding_consumer::WGSL_SOURCE.wgsl_source().unwrap_err();
    let text_msg = text_err.to_string();
    assert!(
        text_msg.contains("instantiating template 'check'")
            && text_msg.contains("already defines 'check_true'"),
        "expected the wgsl_source() collision error, got: {text_msg}"
    );

    let ir_err = colliding_consumer::WGSL_SOURCE.assemble_ir().unwrap_err();
    let ir_msg = ir_err.to_string();
    assert!(
        ir_msg.contains("already defines 'check_true'"),
        "expected the assemble_ir() collision error, got: {ir_msg}"
    );
    assert_eq!(text_msg, ir_msg, "the two assembly paths must agree");
}

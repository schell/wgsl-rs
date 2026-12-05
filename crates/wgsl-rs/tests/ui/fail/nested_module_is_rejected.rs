use wgsl_rs::wgsl;

// A mod nested inside a `#[wgsl]` module never produces WGSL and its
// names are invisible to the WGSL world; bare nested mods are rejected
// by the gate so authors learn immediately instead of at shader-load
// time. CPU-only scopes are declared `#[wgsl_ignore] mod ...` instead.
#[wgsl(crate_path = wgsl_rs, skip_validation)]
mod nested_module {
    pub mod inner {
        pub fn make() -> f32 {
            0.0
        }
    }
}

fn main() {}

use wgsl_rs::wgsl;

#[wgsl(
    validate_with_instantiation_types(DIM_X),
    validate_with_instantiation_types(DIM_Y),
    validate_with_instantiation_types(DIM_Z)
)]
pub mod shader {
    use wgsl_rs::glm::*;

    pub const DIM_X: u32 = 0;
    pub const DIM_Y: u32 = 1;
    pub const DIM_Z: u32 = 2;

    #[derive(Wgsl)]
    pub struct Output {
        pub inner: f32,
    }

    pub struct ComputeShaderPack {
        // Read-only input buffer
        #[storage(group(0), binding(0), read_only)]
        pub input: Storage<[f32; 256], Read>,
        #[storage(group(0), binding(1), read_only)]
        pub vecs: Storage<[Vec3f; 256], Read>,
        // Read-write output buffer
        #[storage(group(0), binding(2), read_write)]
        pub output: Storage<Output, ReadWrite>,
    }

    pub fn axis_mul<const D: u32>(input: f32, v: ptr!(function, Vec3f)) {
        match D {
            0 => {
                v.x *= input;
            }
            1 => {
                v.y *= input;
            }
            2 => {
                v.z *= input;
            }
            _ => {}
        }
    }

    #[compute]
    #[workgroup_size(64)]
    pub fn main<const D: u32>(
        #[builtin(global_invocation_id)] global_id: Vec3u,
        pack: &ComputeShaderPack,
    ) {
        // Compute the index from global invocation ID
        let idx = global_id.x() as usize;
        // Use the `get!` macro to access the storage
        let input = get!(pack.input)[idx];
        let mut vec = get!(pack.vecs)[idx];

        axis_mul::<D>(input, &mut vec);

        // Use the `get_mut!` macro to access the storage mutably
        get_mut!(pack.output).inner = input;
    }
}

fn _go() {
    let _module = shader::instantiate::<0>();
}

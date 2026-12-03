//! Tests that calling a type method with generic struct and method args works.

#[wgsl_rs::wgsl]
pub mod mod_a {
    use wgsl_rs::std::*;

    #[derive(Copy, Clone)]
    pub struct Id<T> {
        pub index: u32,
        pub(crate) _phantom: PhantomData<T>,
    }

    impl<T> Id<T> {
        pub fn new(index: u32) -> Id<T> {
            Id {
                index,
                _phantom: PhantomData,
            }
        }
    }

    pub fn write_a<T, const N: usize>(id: Id<T>, values: [u32; N], bg: &Abg) {
        let pointer = &mut get_mut!(bg.slab);
        for i in 0usize..N {
            pointer[id.index as usize + i] = values[i];
        }
    }

    pub struct Abg {
        #[storage(group(0), binding(0), read_write)]
        pub slab: Storage<RuntimeArray<u32>, ReadWrite>,
    }

    #[compute]
    #[workgroup_size(8)]
    pub fn a_compute(#[builtin(global_invocation_id)] global_id: Vec3u, bg: &Abg) {
        let index = global_id.x;
        let id = Id::<u32>::new(index);
        let values = [global_id.x, global_id.y, global_id.z];
        write_a::<u32, 3>(id, values, bg);
    }
}

#[test]
/// Tests that a struct that derives a trait can use that trait in CPU code.
fn can_use_derived_trait() {
    fn copy_the_thing<T: Copy>(thing: &T) -> T {
        *thing
    }
    let a = mod_a::Id::<u32>::new(0);
    let _b = copy_the_thing(&a);
}

#[wgsl_rs::wgsl]
pub mod b {
    use super::mod_a::Id;
    use wgsl_rs::std::*;

    pub struct Bbg {
        #[storage(group(0), binding(0), read_write)]
        pub slab: Storage<RuntimeArray<u32>, ReadWrite>,
    }

    pub fn write_b<T, const N: usize>(id: Id<T>, values: [u32; N], bg: &Bbg) {
        let pointer = &mut get_mut!(bg.slab);
        let mut i = 0usize;
        while i < N {
            pointer[id.index as usize + i] = values[i];
            i += 1;
        }
    }

    #[compute]
    #[workgroup_size(8)]
    pub fn b_compute(#[builtin(global_invocation_id)] global_id: Vec3u, bg: &Bbg) {
        let index = global_id.x;
        let id = Id::<u32>::new(index);
        let values = [global_id.x, global_id.y, global_id.z];
        write_b::<u32, 3>(id, values, bg);
    }
}

#[test]
fn print_mod_b() {
    let module = b::instantiate();
    let src = module.wgsl_source();
    panic!("mod b:\n{src}");
}

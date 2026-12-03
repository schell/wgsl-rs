//! Tests that calling a type method with generic struct and method args works.

#[wgsl_rs::wgsl]
pub mod a {
    use wgsl_rs::std::*;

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
}

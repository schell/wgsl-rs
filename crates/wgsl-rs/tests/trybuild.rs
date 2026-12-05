#[test]
fn mixed_local_and_cross_module_generics_compile() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/mixed_local_and_cross_module_generics.rs");
}

#[test]
fn extensions_basic_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/extensions_basic.rs");
}

#[test]
fn extensions_not_impl_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/extensions_not_impl.rs");
}

#[test]
fn match_mixed_default_selectors_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/match_mixed_default_selectors.rs");
}

#[test]
fn linkage_access_in_const_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/linkage_access_in_const.rs");
}

#[test]
fn multi_segment_type_path_in_struct_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/path_in_struct.rs");
}

#[test]
fn typed_literal_f64_suffix_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/typed_literal_f64_suffix.rs");
}

#[test]
fn generic_struct_method_missing_turbofish_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/generic_struct_method_missing_turbofish.rs");
}

#[test]
fn const_fn_call_in_const_initializer_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/const_fn_call_in_const_initializer.rs");
}

#[test]
fn texture_sample_level_int_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/texture_sample_level_int_is_rejected.rs");
}

#[test]
fn vec3f_hash_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/vec3f_hash_is_rejected.rs");
}

#[test]
fn generic_impl_on_array_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/generic_impl_on_array.rs");
}

#[test]
fn generic_impl_const_generic_array_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/generic_impl_const_generic_array.rs");
}

#[test]
fn const_generics_compile() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/const_generics.rs");
}

#[test]
fn phantom_data_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/phantom_data.rs");
}

#[test]
fn phantom_data_qualified_path_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/phantom_data_qualified_path.rs");
}

#[test]
fn phantom_data_in_non_field_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/phantom_data_in_non_field.rs");
}

#[test]
fn extension_stmt_macro_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/extension_stmt_macro.rs");
}

#[test]
fn extension_unclaimed_macro_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/extension_unclaimed_macro.rs");
}

#[test]
fn assoc_type_basic_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/assoc_type_basic.rs");
}

#[test]
fn assoc_type_generic_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/assoc_type_generic.rs");
}

#[test]
fn assoc_type_on_array_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/assoc_type_on_array.rs");
}

#[test]
fn qself_as_trait_form_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/qself_as_trait_rejected.rs");
}

#[test]
fn method_segment_turbofish_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/method_segment_turbofish_rejected.rs");
}

#[test]
fn load_on_texture_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/load_texture.rs");
}

#[test]
fn load_on_sampler_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/load_sampler.rs");
}

#[test]
fn load_concrete_two_arg_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/load_concrete_two_arg.rs");
}

#[test]
fn load_on_atomic_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/load_atomic.rs");
}

#[test]
fn load_on_runtime_array_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/load_runtime_array.rs");
}

#[test]
fn load_on_undeclared_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/load_undeclared.rs");
}

#[test]
fn deref_of_value_local_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/deref_value_local.rs");
}

#[test]
fn trait_default_method_body_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/trait_default_method_body.rs");
}

#[test]
fn enum_default_name_collision_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/enum_default_name_collision.rs");
}

#[test]
fn enum_default_impl_const_collision_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/enum_default_impl_const_collision.rs");
}

#[test]
fn enum_default_generic_entry_point_collision_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/enum_default_generic_entry_point_collision.rs");
}

#[test]
fn signed_const_generics_compile() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/signed_const_generics.rs");
}

#[test]
fn bool_const_generics_compile() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/bool_const_generics.rs");
}

#[test]
fn type_level_filterability_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/type_level_filterability.rs");
}

#[test]
fn const_param_unsupported_type_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/const_param_unsupported_type.rs");
}

#[test]
fn const_param_i32_in_array_length_is_rejected_by_rustc() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/const_param_i32_in_array_length.rs");
}

#[test]
fn const_param_bool_in_array_length_is_rejected_by_rustc() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/const_param_bool_in_array_length.rs");
}

#[test]
fn reserved_generated_names_are_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/reserved_generated_names.rs");
}

#[test]
fn resource_pack_mixed_io_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_mixed_io.rs");
}

#[test]
fn resource_pack_non_resource_field_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_non_resource_field.rs");
}

#[test]
fn resource_pack_multiple_bindings_are_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_multiple_bindings.rs");
}

#[test]
fn resource_pack_builtin_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_builtin.rs");
}

#[test]
fn resource_pack_duplicate_address_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_duplicate_address.rs");
}

#[test]
fn resource_pack_field_name_reuse_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/resource_pack_field_name_reuse.rs");
}

#[test]
fn resource_pack_user_constructor_compiles() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass/resource_pack_user_constructor.rs");
}

#[test]
fn resource_pack_wrapper_required_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_wrapper_required.rs");
}

#[test]
fn resource_pack_access_mismatch_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_access_mismatch.rs");
}

#[test]
fn resource_pack_workgroup_args_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_workgroup_args.rs");
}

#[test]
fn resource_pack_workgroup_wrapper_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_workgroup_wrapper.rs");
}

#[test]
fn resource_pack_get_mut_on_uniform_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_get_mut_uniform.rs");
}

#[test]
fn resource_pack_missing_group_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_missing_group.rs");
}

#[test]
fn resource_pack_duplicate_parameter_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_duplicate_parameter.rs");
}

#[test]
fn resource_pack_local_alias_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_local_alias.rs");
}

#[test]
fn resource_pack_mismatched_call_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_mismatched_call.rs");
}

#[test]
fn resource_pack_by_value_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_by_value.rs");
}

#[test]
fn resource_pack_unknown_reference_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_unknown_reference.rs");
}

#[test]
fn resource_pack_conflicting_consts_are_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_conflicting_consts.rs");
}

#[test]
fn resource_pack_reused_const_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_reused_const.rs");
}

#[test]
fn resource_pack_slot_collision_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_slot_collision.rs");
}

#[test]
fn resource_pack_key_name_collision_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_key_name_collision.rs");
}

#[test]
fn bind_group_duplicate_annotation_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/bind_group_duplicate_annotation.rs");
}

#[test]
fn bind_group_multi_group_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/bind_group_multi_group.rs");
}

#[test]
fn bind_group_unannotated_field_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/bind_group_unannotated_field.rs");
}

#[test]
fn uniform_declaration_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/uniform_declaration_is_rejected.rs");
}

#[test]
fn storage_declaration_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/storage_declaration_is_rejected.rs");
}

#[test]
fn texture_declaration_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/texture_declaration_is_rejected.rs");
}

#[test]
fn sampler_declaration_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/sampler_declaration_is_rejected.rs");
}

#[test]
fn workgroup_declaration_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/workgroup_declaration_is_rejected.rs");
}

#[test]
fn macro_access_bare_ident_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/macro_access_bare_ident_is_rejected.rs");
}

#[test]
fn resource_pack_unused_type_param_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_unused_type_param.rs");
}

#[test]
fn resource_pack_tied_type_param_misuse_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_tied_type_param_misuse.rs");
}

#[test]
fn resource_pack_type_arg_count_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/resource_pack_type_arg_count.rs");
}

#[test]
fn nested_module_is_rejected() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/fail/nested_module_is_rejected.rs");
}

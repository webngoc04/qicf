use std::ffi::CString;

#[link(name = "ollasm_core_c")]
#[link(name = "ollasm_asm_avx2")]
#[link(name = "ollasm_asm_sse_dot")]
extern "C" {
    fn olm_model_load(path: *const std::ffi::c_char) -> *mut std::ffi::c_void;
    fn olm_model_free(m: *mut std::ffi::c_void);
    fn olm_model_eval(
        m: *mut std::ffi::c_void,
        tokens: *const i32,
        n_tokens: i32,
        n_past: i32,
        logits: *mut f32,
    ) -> i32;
}

#[test]
fn test_load_gguf() {
    let path = CString::new("../../../llama-1b.gguf").unwrap();
    let model = unsafe { olm_model_load(path.as_ptr()) };
    if model.is_null() {
        println!("SKIP: llama-1b.gguf not available or not loadable");
        return;
    }

    let tokens = [128000i32];
    let mut logits = vec![0.0f32; 128256];
    let result = unsafe { olm_model_eval(model, tokens.as_ptr(), 1, 0, logits.as_mut_ptr()) };
    assert_eq!(result, 1);

    let has_nan = logits.iter().any(|&v| v.is_nan());
    assert!(!has_nan, "Logits should not contain NaN");

    let has_valid = logits.iter().any(|&v| v != 0.0 && v.is_finite());
    assert!(has_valid, "At least some logits should be non-zero");

    unsafe { olm_model_free(model) };
}

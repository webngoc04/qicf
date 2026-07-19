use std::ffi::CString;

#[link(name = "ollasm_core_c")]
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

fn main() {
    let path = CString::new("llama-1b.gguf").unwrap();
    println!("Loading model: llama-1b.gguf");
    let model = unsafe { olm_model_load(path.as_ptr()) };
    if model.is_null() {
        eprintln!("Failed to load model!");
        return;
    }
    println!("Model loaded!");

    // Test with a single token
    let tokens = [1i32]; // BOS token
    let mut logits = [0.0f32; 32000];
    let result = unsafe { olm_model_eval(model, tokens.as_ptr(), 1, 0, logits.as_mut_ptr()) };
    println!("Eval result: {}", result);
    println!("First 5 logits: {:?}", &logits[..5]);

    unsafe { olm_model_free(model) };
    println!("Done!");
}

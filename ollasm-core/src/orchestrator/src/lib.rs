#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::CStr;

mod ffi {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_float, c_double, c_void, c_uchar, c_schar};

    #[repr(C)]
    pub enum olm_type {
        OLM_TYPE_F32  = 0,  OLM_TYPE_F16  = 1,  OLM_TYPE_BF16 = 2,
        OLM_TYPE_Q4_0 = 3,  OLM_TYPE_Q4_1 = 4,  OLM_TYPE_Q5_0 = 5,
        OLM_TYPE_Q5_1 = 6,  OLM_TYPE_Q8_0 = 7,  OLM_TYPE_Q8_1 = 8,
        OLM_TYPE_Q2_K = 9,  OLM_TYPE_Q3_K = 10, OLM_TYPE_Q4_K = 11,
        OLM_TYPE_Q5_K = 12, OLM_TYPE_Q6_K = 13, OLM_TYPE_Q8_K = 14,
        OLM_TYPE_IQ2_XXS = 15, OLM_TYPE_IQ2_XS = 16, OLM_TYPE_IQ2_S = 17,
        OLM_TYPE_IQ3_XXS = 18, OLM_TYPE_IQ1_S = 19, OLM_TYPE_IQ1_M = 20,
        OLM_TYPE_IQ4_NL = 21, OLM_TYPE_IQ4_XS = 22, OLM_TYPE_IQ3_S = 23,
        OLM_TYPE_TQ1_0 = 24, OLM_TYPE_TQ2_0 = 25, OLM_TYPE_MXFP4 = 26,
        OLM_TYPE_NVFP4 = 27, OLM_TYPE_Q1_0 = 28, OLM_TYPE_Q2_0 = 29,
        OLM_TYPE_COUNT,
    }

    #[repr(C)]
    pub struct olm_tensor {
        pub name: *const c_char,
        pub type_: olm_type,
        pub ne: [i64; 4],
        pub offset: usize,
    }

    #[repr(C)]
    pub struct qicf_coord {
        pub x: i32, pub y: i32, pub z: i32,
    }

    #[repr(C)]
    pub struct qicf_block_info {
        pub name: [c_char; 64],
        pub description: [c_char; 256],
        pub min_coord: qicf_coord,
        pub max_coord: qicf_coord,
        pub tag_hash: u64,
    }

    #[repr(C)]
    pub struct qicf_node_info {
        pub coord: qicf_coord,
        pub tag_hash: u64,
        pub quant_type: olm_type,
        pub dims: [i64; 4],
        pub n_dims: u32,
        pub data_offset: u64,
        pub data_size: u64,
    }

    extern "C" {
        pub fn olm_init_empty() -> *mut c_void;
        pub fn olm_init_from_file(fname: *const c_char, params: *const c_void) -> *mut c_void;
        pub fn olm_free(ctx: *mut c_void);
        pub fn olm_type_name(type_: olm_type) -> *const c_char;
        pub fn olm_type_size(type_: olm_type) -> usize;
        pub fn olm_type_nelements(type_: olm_type) -> i64;

        pub fn qicf_init_empty() -> *mut c_void;
        pub fn qicf_init_from_file(fname: *const c_char) -> *mut c_void;
        pub fn qicf_free(ctx: *mut c_void);
        pub fn qicf_get_version(ctx: *const c_void) -> u32;
        pub fn qicf_get_model_name(ctx: *const c_void) -> *const c_char;
        pub fn qicf_get_author(ctx: *const c_void) -> *const c_char;
        pub fn qicf_get_total_blocks(ctx: *const c_void) -> u64;
        pub fn qicf_get_total_nodes(ctx: *const c_void) -> u64;
        pub fn qicf_get_context_len(ctx: *const c_void) -> u32;
        pub fn qicf_get_embed_dim(ctx: *const c_void) -> u32;
        pub fn qicf_get_algo_flags(ctx: *const c_void) -> u64;

        pub fn qicf_exec_init(path: *const c_char) -> *mut c_void;
        pub fn qicf_exec_free(ctx: *mut c_void);
        pub fn qicf_exec_decode_prompt(ctx: *mut c_void, tokens: *const i32, num_tokens: u64) -> bool;
        pub fn qicf_exec_activate_shard(ctx: *mut c_void, block_id: u64) -> bool;
        pub fn qicf_exec_multi_threaded_run(ctx: *mut c_void) -> bool;
        pub fn qicf_exec_active_shard_count(ctx: *const c_void) -> i32;

        pub fn qicf_conv_init(grid_scale: i32) -> *mut c_void;
        pub fn qicf_conv_free(ctx: *mut c_void);
        pub fn qicf_conv_write_qicf(ctx: *mut c_void, path: *const c_char) -> bool;

        pub fn qicf_vk_init() -> *mut c_void;
        pub fn qicf_vk_free(ctx: *mut c_void);
        pub fn qicf_vk_is_ray_query_supported(ctx: *const c_void) -> bool;
        pub fn qicf_vk_load_shader_spv(ctx: *mut c_void, path: *const c_char, stage: i32) -> bool;
        pub fn qicf_vk_create_bvh_build_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_create_ray_query_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_create_dequant_pipeline(ctx: *mut c_void, quant_type: i32) -> bool;
        pub fn qicf_vk_create_matmul_pipeline(ctx: *mut c_void) -> bool;
    }
}

pub struct OlmContext {
    inner: *mut std::ffi::c_void,
}

impl OlmContext {
    pub fn new(inner: *mut std::ffi::c_void) -> Self {
        Self { inner }
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let cpath = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let params = std::ptr::null();
        let ctx = unsafe { ffi::olm_init_from_file(cpath.as_ptr(), params) };
        if ctx.is_null() {
            Err("Failed to load model".into())
        } else {
            Ok(Self { inner: ctx })
        }
    }
}

impl Drop for OlmContext {
    fn drop(&mut self) {
        unsafe { ffi::olm_free(self.inner); }
    }
}

pub struct QicfContext {
    inner: *mut std::ffi::c_void,
}

impl QicfContext {
    pub fn load(path: &str) -> Result<Self, String> {
        let cpath = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let ctx = unsafe { ffi::qicf_init_from_file(cpath.as_ptr()) };
        if ctx.is_null() {
            Err("Failed to load QICF model".into())
        } else {
            Ok(Self { inner: ctx })
        }
    }

    pub fn version(&self) -> u32 {
        unsafe { ffi::qicf_get_version(self.inner as *const _) }
    }

    pub fn model_name(&self) -> &str {
        unsafe {
            CStr::from_ptr(ffi::qicf_get_model_name(self.inner as *const _))
                .to_str().unwrap_or("")
        }
    }

    pub fn total_blocks(&self) -> u64 {
        unsafe { ffi::qicf_get_total_blocks(self.inner as *const _) }
    }

    pub fn total_nodes(&self) -> u64 {
        unsafe { ffi::qicf_get_total_nodes(self.inner as *const _) }
    }
}

impl Drop for QicfContext {
    fn drop(&mut self) {
        unsafe { ffi::qicf_free(self.inner); }
    }
}

pub struct QicfExecContext {
    inner: *mut std::ffi::c_void,
}

impl QicfExecContext {
    pub fn new(path: &str) -> Result<Self, String> {
        let cpath = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let ctx = unsafe { ffi::qicf_exec_init(cpath.as_ptr()) };
        if ctx.is_null() {
            Err("Failed to init execution context".into())
        } else {
            Ok(Self { inner: ctx })
        }
    }

    pub fn decode_prompt(&self, tokens: &[i32]) -> bool {
        unsafe { ffi::qicf_exec_decode_prompt(self.inner, tokens.as_ptr(), tokens.len() as u64) }
    }

    pub fn activate_shard(&self, block_id: u64) -> bool {
        unsafe { ffi::qicf_exec_activate_shard(self.inner, block_id) }
    }

    pub fn run(&self) -> bool {
        unsafe { ffi::qicf_exec_multi_threaded_run(self.inner) }
    }

    pub fn active_shard_count(&self) -> i32 {
        unsafe { ffi::qicf_exec_active_shard_count(self.inner as *const _) }
    }
}

impl Drop for QicfExecContext {
    fn drop(&mut self) {
        unsafe { ffi::qicf_exec_free(self.inner); }
    }
}

pub struct QicfConverter {
    inner: *mut std::ffi::c_void,
}

impl QicfConverter {
    pub fn new(grid_scale: i32) -> Self {
        let ctx = unsafe { ffi::qicf_conv_init(grid_scale) };
        Self { inner: ctx }
    }

    pub fn write_qicf(&self, path: &str) -> bool {
        let cpath = std::ffi::CString::new(path).unwrap_or_default();
        unsafe { ffi::qicf_conv_write_qicf(self.inner, cpath.as_ptr()) }
    }
}

impl Drop for QicfConverter {
    fn drop(&mut self) {
        unsafe { ffi::qicf_conv_free(self.inner); }
    }
}

pub struct QicfVkContext {
    inner: *mut std::ffi::c_void,
}

impl QicfVkContext {
    pub fn new() -> Option<Self> {
        let ctx = unsafe { ffi::qicf_vk_init() };
        if ctx.is_null() {
            None
        } else {
            Some(Self { inner: ctx })
        }
    }

    pub fn is_ray_query_supported(&self) -> bool {
        unsafe { ffi::qicf_vk_is_ray_query_supported(self.inner as *const _) }
    }

    pub fn load_shader(&self, path: &str, stage: i32) -> bool {
        let cpath = std::ffi::CString::new(path).unwrap_or_default();
        unsafe { ffi::qicf_vk_load_shader_spv(self.inner, cpath.as_ptr(), stage) }
    }

    pub fn create_bvh_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_bvh_build_pipeline(self.inner) }
    }

    pub fn create_ray_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_ray_query_pipeline(self.inner) }
    }

    pub fn create_dequant_pipeline(&self, quant_type: ffi::olm_type) -> bool {
        unsafe { ffi::qicf_vk_create_dequant_pipeline(self.inner, quant_type as i32) }
    }

    pub fn create_matmul_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_matmul_pipeline(self.inner) }
    }
}

impl Drop for QicfVkContext {
    fn drop(&mut self) {
        unsafe { ffi::qicf_vk_free(self.inner); }
    }
}

pub struct Quantizer;

impl Quantizer {
    pub fn type_name(t: ffi::olm_type) -> &'static str {
        unsafe {
            CStr::from_ptr(ffi::olm_type_name(t)).to_str().unwrap_or("unknown")
        }
    }

    pub fn type_size(t: ffi::olm_type) -> usize {
        unsafe { ffi::olm_type_size(t) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type_info() {
        assert_eq!(Quantizer::type_name(ffi::olm_type::OLM_TYPE_Q4_0), "q4_0");
        assert!(Quantizer::type_size(ffi::olm_type::OLM_TYPE_Q4_0) > 0);
    }

    #[test]
    fn test_qicf_exec_init_fail() {
        let result = QicfExecContext::new("/nonexistent/test.qicf");
        assert!(result.is_err());
    }

    #[test]
    fn test_qicf_converter_create() {
        let conv = QicfConverter::new(1000);
        let result = conv.write_qicf("/tmp/test_conv.qicf");
    }
}

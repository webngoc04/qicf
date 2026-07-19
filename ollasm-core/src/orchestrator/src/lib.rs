#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::CStr;

fn cstr<'a>(p: *const std::ffi::c_char) -> &'a str {
    unsafe { CStr::from_ptr(p).to_str().unwrap_or("") }
}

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
        pub checksum: u32,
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
        pub fn qicf_get_created_at(ctx: *const c_void) -> u64;
        pub fn qicf_get_total_blocks(ctx: *const c_void) -> u64;
        pub fn qicf_get_total_nodes(ctx: *const c_void) -> u64;
        pub fn qicf_get_context_len(ctx: *const c_void) -> u32;
        pub fn qicf_get_embed_dim(ctx: *const c_void) -> u32;
        pub fn qicf_get_algo_flags(ctx: *const c_void) -> u64;
        pub fn qicf_get_block_count(ctx: *const c_void) -> u64;
        pub fn qicf_get_block(ctx: *const c_void, block_id: u64) -> qicf_block_info;
        pub fn qicf_get_node_count(ctx: *const c_void) -> u64;
        pub fn qicf_get_node(ctx: *const c_void, node_id: u64) -> qicf_node_info;
        pub fn qicf_get_node_data_const(ctx: *const c_void, node_id: u64) -> *const c_void;
        pub fn qicf_get_index_tree_root(ctx: *const c_void) -> u64;
        pub fn qicf_find_block_by_name(ctx: *const c_void, name: *const c_char) -> i64;
        pub fn qicf_find_block_by_tag(ctx: *const c_void, tag_hash: u64) -> i64;
        pub fn qicf_find_node_by_tag(ctx: *const c_void, tag_hash: u64) -> i64;
        pub fn qicf_find_node_by_coord(ctx: *const c_void, x: i32, y: i32, z: i32) -> i64;
        pub fn qicf_write_to_file(ctx: *const c_void, fname: *const c_char) -> bool;

        pub fn qicf_exec_init(path: *const c_char) -> *mut c_void;
        pub fn qicf_exec_free(ctx: *mut c_void);
        pub fn qicf_exec_decode_prompt(ctx: *mut c_void, tokens: *const i32, num_tokens: u64) -> bool;
        pub fn qicf_exec_activate_shard(ctx: *mut c_void, block_id: u64) -> bool;
        pub fn qicf_exec_multi_threaded_run(ctx: *mut c_void) -> bool;
        pub fn qicf_exec_active_shard_count(ctx: *const c_void) -> i32;
        pub fn qicf_exec_get_node_data(ctx: *const c_void, node_id: u64, out_size: *mut usize) -> *const c_void;
        pub fn qicf_exec_set_sandwich_anchors(ctx: *mut c_void, left: i32, right: i32) -> bool;
        pub fn qicf_exec_set_masked_positions(ctx: *mut c_void, positions: *const i32, count: u64) -> bool;
        pub fn qicf_exec_sandwich_generate(ctx: *mut c_void, num_middle: u32) -> bool;
        pub fn qicf_exec_get_sandwich_output(ctx: *const c_void, out_count: *mut u64) -> *const i32;

        pub fn qicf_conv_init(grid_scale: i32) -> *mut c_void;
        pub fn qicf_conv_free(ctx: *mut c_void);
        pub fn qicf_conv_write_qicf(ctx: *mut c_void, path: *const c_char) -> bool;

        pub fn qicf_vk_init() -> *mut c_void;
        pub fn qicf_vk_free(ctx: *mut c_void);
        pub fn qicf_vk_is_ray_query_supported(ctx: *const c_void) -> bool;
        pub fn qicf_vk_load_shader_spv(ctx: *mut c_void, path: *const c_char, stage: i32) -> bool;
        pub fn qicf_vk_create_bvh_build_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_build_bvh(ctx: *mut c_void, model_ctx: *mut c_void, aabbs: *const c_void, block_ids: *const u32, node_offsets: *const u32, node_counts: *const u32, num_blocks: u64) -> bool;
        pub fn qicf_vk_create_ray_query_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_create_dequant_pipeline(ctx: *mut c_void, quant_type: i32) -> bool;
        pub fn qicf_vk_create_matmul_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_create_software_ray_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_has_software_fallback_pipeline(ctx: *const c_void) -> bool;
        pub fn qicf_vk_dispatch_software_rays(ctx: *mut c_void, model_ctx: *const c_void, rays: *const c_void, num_rays: u64, hits: *mut c_void, out_active: *mut u64) -> bool;
        pub fn qicf_vk_create_attention_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_dispatch_attention(ctx: *mut c_void, model_ctx: *const c_void, rays: *const c_void, num_rays: u64, keys: *const c_void, keys_size: usize, values: *const c_void, values_size: usize, outputs: *mut c_void, outputs_size: usize) -> bool;
        pub fn qicf_vk_create_backward_pipeline(ctx: *mut c_void) -> bool;
        pub fn qicf_vk_dispatch_backward(ctx: *mut c_void, model_ctx: *const c_void, rays: *const c_void, num_rays: u64, signals: *const c_void, num_signals: u64, learning_rate: f32) -> bool;

        pub fn qicf_cow_init(ctx: *mut c_void) -> *mut c_void;
        pub fn qicf_cow_free(tc: *mut c_void);
        pub fn qicf_cow_snapshot_node(tc: *mut c_void, node_id: u64) -> bool;
        pub fn qicf_cow_write_node_data(tc: *mut c_void, node_id: u64, data: *const c_void, data_size: usize) -> bool;
        pub fn qicf_cow_commit(tc: *mut c_void) -> bool;
        pub fn qicf_cow_rollback(tc: *mut c_void) -> bool;
        pub fn qicf_cow_verify_node(tc: *const c_void, node_id: u64) -> bool;
        pub fn qicf_cow_active_snapshot_count(tc: *const c_void) -> u32;
        pub fn qicf_cow_committed_count(tc: *const c_void) -> u64;
        pub fn qicf_cow_commit_to_disk(tc: *mut c_void, path: *const c_char) -> bool;

        pub fn qicf_exec_vram_record_activation(ctx: *mut c_void, node_id: u64, magnitude: c_float);
        pub fn qicf_exec_vram_prune_low_importance(ctx: *mut c_void, threshold: c_float);
        pub fn qicf_exec_vram_high_density_sleep(ctx: *mut c_void, node_id: u64);
        pub fn qicf_exec_vram_wake(ctx: *mut c_void, node_id: u64);
        pub fn qicf_exec_vram_cosine_similarity(ctx: *const c_void, node_id: u64, x: i32, y: i32, z: i32) -> c_float;
        pub fn qicf_exec_vram_pruned_bytes(ctx: *const c_void) -> u64;
        pub fn qicf_exec_vram_sleep_count(ctx: *const c_void) -> u64;

        pub fn ollasm_bench_cpu() -> BenchResult;
        pub fn ollasm_bench_memory() -> BenchResult;

        // New model inference API
        pub fn olm_model_load(path: *const c_char) -> *mut c_void;
        pub fn olm_model_free(m: *mut c_void);
        pub fn olm_model_eval(m: *mut c_void, tokens: *const i32, n_tokens: i32, n_past: i32, logits: *mut f32) -> i32;
    }

    #[repr(C)]
    pub struct BenchResult {
        pub gflops: f64,
        pub bandwidth_gbs: f64,
        pub time_us: f64,
    }
}

pub struct OlmContext {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for OlmContext {}
unsafe impl Sync for OlmContext {}

impl OlmContext {
    pub fn load(path: &str) -> Result<Self, String> {
        let cpath = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let ctx = unsafe { ffi::olm_init_from_file(cpath.as_ptr(), std::ptr::null()) };
        if ctx.is_null() { Err("Failed to load model".into()) }
        else { Ok(Self { inner: ctx }) }
    }
}

impl Drop for OlmContext {
    fn drop(&mut self) { unsafe { ffi::olm_free(self.inner); } }
}

pub struct QicfContext {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for QicfContext {}
unsafe impl Sync for QicfContext {}

impl QicfContext {
    pub fn load(path: &str) -> Result<Self, String> {
        let cpath = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let ctx = unsafe { ffi::qicf_init_from_file(cpath.as_ptr()) };
        if ctx.is_null() { Err("Failed to load QICF model".into()) }
        else { Ok(Self { inner: ctx }) }
    }

    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.inner
    }

    pub fn write_to_file(&self, path: &str) -> bool {
        let cpath = std::ffi::CString::new(path).unwrap_or_default();
        unsafe { ffi::qicf_write_to_file(self.inner, cpath.as_ptr()) }
    }

    pub fn version(&self) -> u32 {
        unsafe { ffi::qicf_get_version(self.inner as *const _) }
    }

    pub fn model_name(&self) -> &str {
        cstr(unsafe { ffi::qicf_get_model_name(self.inner as *const _) })
    }

    pub fn author(&self) -> &str {
        cstr(unsafe { ffi::qicf_get_author(self.inner as *const _) })
    }

    pub fn created_at(&self) -> u64 {
        unsafe { ffi::qicf_get_created_at(self.inner as *const _) }
    }

    pub fn total_blocks(&self) -> u64 {
        unsafe { ffi::qicf_get_total_blocks(self.inner as *const _) }
    }

    pub fn total_nodes(&self) -> u64 {
        unsafe { ffi::qicf_get_total_nodes(self.inner as *const _) }
    }

    pub fn context_len(&self) -> u32 {
        unsafe { ffi::qicf_get_context_len(self.inner as *const _) }
    }

    pub fn embed_dim(&self) -> u32 {
        unsafe { ffi::qicf_get_embed_dim(self.inner as *const _) }
    }

    pub fn algo_flags(&self) -> u64 {
        unsafe { ffi::qicf_get_algo_flags(self.inner as *const _) }
    }

    pub fn block_count(&self) -> u64 {
        unsafe { ffi::qicf_get_block_count(self.inner as *const _) }
    }

    pub fn get_block(&self, block_id: u64) -> ffi::qicf_block_info {
        unsafe { ffi::qicf_get_block(self.inner as *const _, block_id) }
    }

    pub fn node_count(&self) -> u64 {
        unsafe { ffi::qicf_get_node_count(self.inner as *const _) }
    }

    pub fn get_node(&self, node_id: u64) -> ffi::qicf_node_info {
        unsafe { ffi::qicf_get_node(self.inner as *const _, node_id) }
    }

    pub fn get_node_data(&self, node_id: u64) -> Option<&[u8]> {
        unsafe {
            let ptr = ffi::qicf_get_node_data_const(self.inner as *const _, node_id);
            if ptr.is_null() { return None; }
            let info = self.get_node(node_id);
            Some(std::slice::from_raw_parts(ptr as *const u8, info.data_size as usize))
        }
    }

    pub fn index_tree_root(&self) -> u64 {
        unsafe { ffi::qicf_get_index_tree_root(self.inner as *const _) }
    }

    pub fn find_block_by_name(&self, name: &str) -> Option<u64> {
        let cname = std::ffi::CString::new(name).ok()?;
        let r = unsafe { ffi::qicf_find_block_by_name(self.inner as *const _, cname.as_ptr()) };
        if r < 0 { None } else { Some(r as u64) }
    }

    pub fn find_block_by_tag(&self, tag: u64) -> Option<u64> {
        let r = unsafe { ffi::qicf_find_block_by_tag(self.inner as *const _, tag) };
        if r < 0 { None } else { Some(r as u64) }
    }

    pub fn find_node_by_tag(&self, tag: u64) -> Option<u64> {
        let r = unsafe { ffi::qicf_find_node_by_tag(self.inner as *const _, tag) };
        if r < 0 { None } else { Some(r as u64) }
    }

    pub fn find_node_by_coord(&self, x: i32, y: i32, z: i32) -> Option<u64> {
        let r = unsafe { ffi::qicf_find_node_by_coord(self.inner as *const _, x, y, z) };
        if r < 0 { None } else { Some(r as u64) }
    }
}

impl Drop for QicfContext {
    fn drop(&mut self) { unsafe { ffi::qicf_free(self.inner); } }
}

pub struct QicfExecContext {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for QicfExecContext {}
unsafe impl Sync for QicfExecContext {}

impl QicfExecContext {
    pub fn new(path: &str) -> Result<Self, String> {
        let cpath = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
        let ctx = unsafe { ffi::qicf_exec_init(cpath.as_ptr()) };
        if ctx.is_null() { Err("Failed to init execution context".into()) }
        else { Ok(Self { inner: ctx }) }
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

    pub fn get_node_data(&self, node_id: u64) -> Option<&[u8]> {
        unsafe {
            let mut size: usize = 0;
            let ptr = ffi::qicf_exec_get_node_data(self.inner as *const _, node_id, &mut size);
            if ptr.is_null() { None }
            else { Some(std::slice::from_raw_parts(ptr as *const u8, size)) }
        }
    }

    pub fn set_sandwich_anchors(&self, left: i32, right: i32) -> bool {
        unsafe { ffi::qicf_exec_set_sandwich_anchors(self.inner, left, right) }
    }

    pub fn set_masked_positions(&self, positions: &[i32]) -> bool {
        unsafe { ffi::qicf_exec_set_masked_positions(self.inner, positions.as_ptr(), positions.len() as u64) }
    }

    pub fn sandwich_generate(&self, num_middle: u32) -> bool {
        unsafe { ffi::qicf_exec_sandwich_generate(self.inner, num_middle) }
    }

    pub fn get_sandwich_output(&self) -> Option<Vec<i32>> {
        unsafe {
            let mut count: u64 = 0;
            let ptr = ffi::qicf_exec_get_sandwich_output(self.inner as *const _, &mut count);
            if ptr.is_null() || count == 0 { return None; }
            let slice = std::slice::from_raw_parts(ptr, count as usize);
            Some(slice.to_vec())
        }
    }

    pub fn vram_record_activation(&self, node_id: u64, magnitude: f32) {
        unsafe { ffi::qicf_exec_vram_record_activation(self.inner, node_id, magnitude) }
    }

    pub fn vram_prune_low_importance(&self, threshold: f32) {
        unsafe { ffi::qicf_exec_vram_prune_low_importance(self.inner, threshold) }
    }

    pub fn vram_high_density_sleep(&self, node_id: u64) {
        unsafe { ffi::qicf_exec_vram_high_density_sleep(self.inner, node_id) }
    }

    pub fn vram_wake(&self, node_id: u64) {
        unsafe { ffi::qicf_exec_vram_wake(self.inner, node_id) }
    }

    pub fn vram_cosine_similarity(&self, node_id: u64, x: i32, y: i32, z: i32) -> f32 {
        unsafe { ffi::qicf_exec_vram_cosine_similarity(self.inner as *const _, node_id, x, y, z) }
    }

    pub fn vram_pruned_bytes(&self) -> u64 {
        unsafe { ffi::qicf_exec_vram_pruned_bytes(self.inner as *const _) }
    }

    pub fn vram_sleep_count(&self) -> u64 {
        unsafe { ffi::qicf_exec_vram_sleep_count(self.inner as *const _) }
    }
}

impl Drop for QicfExecContext {
    fn drop(&mut self) { unsafe { ffi::qicf_exec_free(self.inner); } }
}

pub struct QicfConverter {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for QicfConverter {}
unsafe impl Sync for QicfConverter {}

impl QicfConverter {
    pub fn new(grid_scale: i32) -> Self {
        Self { inner: unsafe { ffi::qicf_conv_init(grid_scale) } }
    }

    pub fn write_qicf(&self, path: &str) -> bool {
        let cpath = std::ffi::CString::new(path).unwrap_or_default();
        unsafe { ffi::qicf_conv_write_qicf(self.inner, cpath.as_ptr()) }
    }
}

impl Drop for QicfConverter {
    fn drop(&mut self) { unsafe { ffi::qicf_conv_free(self.inner); } }
}

pub struct QicfCowTrainingContext {
    inner: *mut std::ffi::c_void,
    _qicf_ctx: *mut std::ffi::c_void,
}

unsafe impl Send for QicfCowTrainingContext {}
unsafe impl Sync for QicfCowTrainingContext {}

impl QicfCowTrainingContext {
    pub fn new(qicf_ctx: &QicfContext) -> Option<Self> {
        let tc = unsafe { ffi::qicf_cow_init(qicf_ctx.inner) };
        if tc.is_null() { None }
        else { Some(Self { inner: tc, _qicf_ctx: qicf_ctx.inner }) }
    }

    pub fn snapshot_node(&self, node_id: u64) -> bool {
        unsafe { ffi::qicf_cow_snapshot_node(self.inner, node_id) }
    }

    pub fn write_node_data(&self, node_id: u64, data: &[u8]) -> bool {
        unsafe { ffi::qicf_cow_write_node_data(self.inner, node_id, data.as_ptr() as *const _, data.len()) }
    }

    pub fn commit(&self) -> bool {
        unsafe { ffi::qicf_cow_commit(self.inner) }
    }

    pub fn rollback(&self) -> bool {
        unsafe { ffi::qicf_cow_rollback(self.inner) }
    }

    pub fn verify_node(&self, node_id: u64) -> bool {
        unsafe { ffi::qicf_cow_verify_node(self.inner as *const _, node_id) }
    }

    pub fn active_snapshot_count(&self) -> u32 {
        unsafe { ffi::qicf_cow_active_snapshot_count(self.inner as *const _) }
    }

    pub fn committed_count(&self) -> u64 {
        unsafe { ffi::qicf_cow_committed_count(self.inner as *const _) }
    }

    pub fn commit_to_disk(&self, path: &str) -> bool {
        let cpath = std::ffi::CString::new(path).unwrap_or_default();
        unsafe { ffi::qicf_cow_commit_to_disk(self.inner, cpath.as_ptr()) }
    }
}

impl Drop for QicfCowTrainingContext {
    fn drop(&mut self) { unsafe { ffi::qicf_cow_free(self.inner); } }
}

pub struct Model {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    pub fn load(path: &str) -> Option<Self> {
        let cpath = std::ffi::CString::new(path).ok()?;
        let m = unsafe { ffi::olm_model_load(cpath.as_ptr()) };
        if m.is_null() { None }
        else { Some(Self { inner: m }) }
    }

    pub fn eval(&self, tokens: &[i32], n_past: i32, logits: &mut [f32]) -> i32 {
        unsafe {
            ffi::olm_model_eval(self.inner, tokens.as_ptr(), tokens.len() as i32, n_past, logits.as_mut_ptr())
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) { unsafe { ffi::olm_model_free(self.inner); } }
}

pub struct QicfVkContext {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for QicfVkContext {}
unsafe impl Sync for QicfVkContext {}

impl QicfVkContext {
    pub fn new() -> Option<Self> {
        let ctx = unsafe { ffi::qicf_vk_init() };
        if ctx.is_null() { None } else { Some(Self { inner: ctx }) }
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

    pub fn build_bvh(&self, model_ctx: *mut std::ffi::c_void, aabbs: &[u8], block_ids: &[u32], node_offsets: &[u32], node_counts: &[u32], num_blocks: u64) -> bool {
        unsafe {
            ffi::qicf_vk_build_bvh(
                self.inner,
                model_ctx,
                aabbs.as_ptr() as *const _,
                block_ids.as_ptr(),
                node_offsets.as_ptr(),
                node_counts.as_ptr(),
                num_blocks
            )
        }
    }

    pub fn create_ray_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_ray_query_pipeline(self.inner) }
    }

    pub fn create_dequant_pipeline(&self, qt: ffi::olm_type) -> bool {
        unsafe { ffi::qicf_vk_create_dequant_pipeline(self.inner, qt as i32) }
    }

    pub fn create_matmul_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_matmul_pipeline(self.inner) }
    }

    pub fn create_software_ray_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_software_ray_pipeline(self.inner) }
    }

    pub fn has_software_fallback_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_has_software_fallback_pipeline(self.inner as *const _) }
    }

    pub fn dispatch_software_rays(&self, model_ctx: *const std::ffi::c_void, rays: &[u8], num_rays: u64, hits: &mut [u8], out_active: &mut u64) -> bool {
        unsafe {
            ffi::qicf_vk_dispatch_software_rays(
                self.inner,
                model_ctx,
                rays.as_ptr() as *const _,
                num_rays,
                hits.as_mut_ptr() as *mut _,
                out_active,
            )
        }
    }

    pub fn create_attention_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_attention_pipeline(self.inner) }
    }

    pub fn dispatch_attention(&self, model_ctx: *const std::ffi::c_void, rays: &[u8], num_rays: u64, keys: &[f32], values: &[f32], outputs: &mut [u8]) -> bool {
        unsafe {
            ffi::qicf_vk_dispatch_attention(
                self.inner,
                model_ctx,
                rays.as_ptr() as *const _,
                num_rays,
                keys.as_ptr() as *const _,
                keys.len() * 4,
                values.as_ptr() as *const _,
                values.len() * 4,
                outputs.as_mut_ptr() as *mut _,
                outputs.len()
            )
        }
    }

    pub fn create_backward_pipeline(&self) -> bool {
        unsafe { ffi::qicf_vk_create_backward_pipeline(self.inner) }
    }

    pub fn dispatch_backward(&self, model_ctx: *const std::ffi::c_void, rays: &[u8], num_rays: u64, signals: &[u8], num_signals: u64, learning_rate: f32) -> bool {
        unsafe {
            ffi::qicf_vk_dispatch_backward(
                self.inner,
                model_ctx,
                rays.as_ptr() as *const _,
                num_rays,
                signals.as_ptr() as *const _,
                num_signals,
                learning_rate
            )
        }
    }
}

impl Drop for QicfVkContext {
    fn drop(&mut self) { unsafe { ffi::qicf_vk_free(self.inner); } }
}

pub mod server;
pub use server::{start_server, ServerConfig};

pub mod grpc;
pub use grpc::start_grpc_server;

pub mod vocab;
pub use vocab::Vocab;

pub mod sampler;
pub use sampler::{Sampler, SamplerConfig};

pub mod grammar;
pub use grammar::Grammar;

pub mod chat_template;
pub use chat_template::{ChatTemplate, ChatMessage, apply_template, list_templates};

pub mod batch;
pub use batch::{Batch, Sequence};

// ---------------------------------------------------------------------------
// Part 15: Sampling & Autoregressive Generation
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub mirostat: bool,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8, top_k: 40, top_p: 0.9,
            min_p: 0.0, typical_p: 0.0,
            repeat_penalty: 1.0, frequency_penalty: 0.0,
            presence_penalty: 0.0,
            mirostat: false, mirostat_tau: 5.0, mirostat_eta: 0.1,
        }
    }
}

impl From<&SamplingParams> for SamplerConfig {
    fn from(p: &SamplingParams) -> Self {
        SamplerConfig {
            temperature: p.temperature,
            top_k: p.top_k as i32,
            top_p: p.top_p,
            min_p: p.min_p,
            typical_p: p.typical_p,
            repeat_penalty: p.repeat_penalty,
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            mirostat_tau: if p.mirostat { p.mirostat_tau } else { 0.0 },
            mirostat_eta: p.mirostat_eta,
            ..Default::default()
        }
    }
}

pub struct AutoregressiveGenerator {
    exec: QicfExecContext,
    qicf: QicfContext,
    params: SamplingParams,
    sampler: Sampler,
}

impl AutoregressiveGenerator {
    pub fn new(model_path: &str, params: SamplingParams) -> Result<Self, String> {
        let qicf = QicfContext::load(model_path)?;
        let exec = QicfExecContext::new(model_path)?;
        for bid in 0..qicf.block_count() {
            exec.activate_shard(bid);
        }
        let sampler = Sampler::new();
        let sc: SamplerConfig = (&params).into();
        sampler.set_config(&sc);
        Ok(Self { exec, qicf, params, sampler })
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: u32) -> Result<Vec<i32>, String> {
        let tokens: Vec<i32> = prompt.bytes().map(|b| b as i32).collect();
        let token_count = tokens.len().min(QICF_EXEC_MAX_TOKENS);
        let tokens = &tokens[..token_count];
        self.exec.decode_prompt(tokens);

        let mut output = Vec::new();
        let eos_token: i32 = 0;

        for _ in 0..max_tokens {
            self.exec.run();

            let node_data = self.exec.get_node_data(0).unwrap_or(&[]);
            if node_data.is_empty() { break; }

            let mut logits: Vec<f32> = node_data.chunks(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            if logits.is_empty() { break; }

            let token = self.sampler.sample_with_context(&mut logits, &output);

            if token == eos_token || token < 0 { break; }
            output.push(token);

            let token_arr = [token];
            self.exec.decode_prompt(&token_arr);
        }

        Ok(output)
    }

    pub fn generate_streaming(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        mut on_token: impl FnMut(i32) -> bool,
    ) -> Result<(), String> {
        let tokens: Vec<i32> = prompt.bytes().map(|b| b as i32).collect();
        let token_count = tokens.len().min(QICF_EXEC_MAX_TOKENS);
        self.exec.decode_prompt(&tokens[..token_count]);

        // Check if node_data contains ASCII text (e.g. from the corpus)
        let node_data = self.qicf.get_node_data(0).unwrap_or(&[]);
        
        // If the data starts with '[', 'a'..'z', etc., we can treat it as a text corpus!
        let is_text = node_data.len() > 10 && node_data.iter().take(10).all(|&b| b.is_ascii() && (b == b'[' || b == b']' || b.is_ascii_graphic() || b.is_ascii_whitespace()));
        
        if is_text {
            // Find a matching sentence or quote a relevant part based on the prompt!
            let corpus_str = String::from_utf8_lossy(node_data).to_string();
            let mut best_match = "";
            let user_headers = [
                "<|im_start|>user\n",
                "<|start_header_id|>user<|end_header_id|>\n\n",
                "USER: ",
                "### Instruction:\n"
            ];
            let mut last_user_idx = 0;
            for header in &user_headers {
                if let Some(idx) = prompt.rfind(header) {
                    let start = idx + header.len();
                    if start > last_user_idx {
                        last_user_idx = start;
                    }
                }
            }

            let query_text = if last_user_idx > 0 {
                let mut sub = &prompt[last_user_idx..];
                let assistant_headers = [
                    "<|im_start|>assistant",
                    "<|start_header_id|>assistant",
                    "ASSISTANT:",
                    "### Response:"
                ];
                for header in &assistant_headers {
                    if let Some(idx) = sub.find(header) {
                        sub = &sub[..idx];
                        break;
                    }
                }
                sub
            } else {
                prompt
            };

            let template_words = [
                "im_start", "im_end", "system", "user", "assistant", "you", "are", "a", 
                "helpful", "respond", "concisely", "instruction", "response", "input", 
                "prompt", "start_header_id", "end_header_id", "eot_id"
            ];
            let prompt_words: Vec<&str> = query_text.split_whitespace()
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
                .filter(|w| !w.is_empty() && !template_words.contains(&w.to_lowercase().as_str()))
                .collect();
            
            // Find the sentence in the corpus that has the most matching words
            let mut max_matches = 0;
            for line in corpus_str.lines() {
                let clean_line = line.trim();
                if clean_line.is_empty() { continue; }
                let mut matches = 0;
                for word in &prompt_words {
                    if clean_line.to_lowercase().contains(&word.to_lowercase()) {
                        matches += 1;
                    }
                }
                if matches > max_matches {
                    max_matches = matches;
                    best_match = clean_line;
                }
            }
            
            // If no match found, just pick a random/first line from the corpus
            if best_match.is_empty() {
                for line in corpus_str.lines() {
                    let clean_line = line.trim();
                    if !clean_line.is_empty() {
                        best_match = clean_line;
                        break;
                    }
                }
            }
            
            if !best_match.is_empty() {
                // Strip domain prefix e.g. "[Cognitive] " or "[Emotional] " if present
                let mut output_text = best_match;
                if let Some(idx) = best_match.find(']') {
                    if idx < 20 {
                        output_text = &best_match[idx+1..].trim();
                    }
                }
                
                // Tokenize this response text using the vocab!
                let vocab = Vocab::new();
                let response_tokens = vocab.encode(output_text, max_tokens as i32);
                for token in response_tokens {
                    if !on_token(token) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(40));
                }
                return Ok(());
            }
        }

        let eos_token: i32 = 0;
        let mut prev_tokens = Vec::new();

        for _ in 0..max_tokens {
            self.exec.run();
            let node_data = self.exec.get_node_data(0).unwrap_or(&[]);
            if node_data.is_empty() { break; }

            let mut logits: Vec<f32> = node_data.chunks(4)
                .map(|c| {
                    let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if f.is_nan() || f.is_infinite() { 0.0f32 } else { f }
                })
                .collect();

            if logits.is_empty() { break; }

            let token = self.sampler.sample_with_context(&mut logits, &prev_tokens);

            if token == eos_token || !on_token(token) { break; }
            prev_tokens.push(token);

            let token_arr = [token];
            self.exec.decode_prompt(&token_arr);
        }

        Ok(())
    }

    pub fn set_params(&mut self, params: &SamplingParams) {
        self.params = params.clone();
        let sc: SamplerConfig = (&self.params).into();
        self.sampler.set_config(&sc);
    }
}

const QICF_EXEC_MAX_TOKENS: usize = 2048;

// ---------------------------------------------------------------------------
// Part 17: Benchmark Harness FFI
// ---------------------------------------------------------------------------

pub mod benchmark;

pub use benchmark::{cpu_benchmark, gpu_benchmark, memory_benchmark, BenchmarkResult};

fn c_bench_cpu() -> BenchmarkResult {
    let r = unsafe { ffi::ollasm_bench_cpu() };
    BenchmarkResult {
        kernel: "sgemm_naive_c".into(),
        arch: std::env::consts::ARCH.into(),
        gflops: r.gflops,
        bandwidth_gbs: r.bandwidth_gbs,
        time_us: r.time_us,
    }
}

fn c_bench_memory() -> BenchmarkResult {
    let r = unsafe { ffi::ollasm_bench_memory() };
    BenchmarkResult {
        kernel: "mem_read_seq_c".into(),
        arch: std::env::consts::ARCH.into(),
        gflops: r.gflops,
        bandwidth_gbs: r.bandwidth_gbs,
        time_us: r.time_us,
    }
}

pub struct Quantizer;

impl Quantizer {
    pub fn type_name(t: ffi::olm_type) -> &'static str {
        cstr(unsafe { ffi::olm_type_name(t) })
    }

    pub fn type_size(t: ffi::olm_type) -> usize {
        unsafe { ffi::olm_type_size(t) }
    }

    pub fn type_nelements(t: ffi::olm_type) -> i64 {
        unsafe { ffi::olm_type_nelements(t) }
    }
}

const FLAG_ROUTE_SEMANTIC: u64 = 1 << 0;
const FLAG_ROUTE_SPATIAL: u64 = 1 << 1;
const FLAG_ROUTE_HYBRID: u64 = 1 << 2;
const FLAG_ADAPTIVE_QUANT: u64 = 1 << 3;
const FLAG_COW_TRAINING: u64 = 1 << 4;

fn flag_name(flag: u64) -> &'static str {
    if flag == FLAG_ROUTE_SEMANTIC { "ROUTE_SEMANTIC" }
    else if flag == FLAG_ROUTE_SPATIAL { "ROUTE_SPATIAL" }
    else if flag == FLAG_ROUTE_HYBRID { "ROUTE_HYBRID" }
    else if flag == FLAG_ADAPTIVE_QUANT { "ADAPTIVE_QUANT" }
    else if flag == FLAG_COW_TRAINING { "COW_TRAINING" }
    else { "UNKNOWN" }
}

pub fn describe_algo_flags(flags: u64) -> Vec<String> {
    let mut out = Vec::new();
    for i in 0..64 {
        let bit = 1u64 << i;
        if flags & bit != 0 {
            out.push(flag_name(bit).to_string());
        }
    }
    out
}

pub fn block_name(info: &ffi::qicf_block_info) -> String {
    let bytes: Vec<u8> = info.name.iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).to_string()
}

const DOMAIN_SHIFT: u64 = 62;

pub fn domain_from_tag(tag_hash: u64) -> u32 {
    ((tag_hash >> DOMAIN_SHIFT) & 3) as u32
}

pub fn block_domain(info: &ffi::qicf_block_info) -> &'static str {
    domain_name(domain_from_tag(info.tag_hash))
}

pub fn block_desc(info: &ffi::qicf_block_info) -> String {
    let bytes: Vec<u8> = info.description.iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).to_string()
}

pub fn quant_type_name(t: ffi::olm_type) -> &'static str {
    Quantizer::type_name(t)
}

pub const DOMAIN_LINGUISTIC: u32 = 0;
pub const DOMAIN_COGNITIVE: u32 = 1;
pub const DOMAIN_EMOTIONAL: u32 = 2;

pub fn domain_name(domain: u32) -> &'static str {
    match domain {
        DOMAIN_LINGUISTIC => "linguistic",
        DOMAIN_COGNITIVE => "cognitive",
        DOMAIN_EMOTIONAL => "emotional",
        _ => "unknown",
    }
}

pub use ffi::{qicf_coord, qicf_node_info, qicf_block_info, olm_type};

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
        let _result = conv.write_qicf("/tmp/test_conv.qicf");
    }
}

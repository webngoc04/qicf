use std::os::raw::{c_int, c_float};

mod ffi {
    use std::os::raw::{c_int, c_float, c_void, c_uint};

    #[repr(C)]
    pub struct olm_sampler_config {
        pub temperature: c_float,
        pub top_k: c_int,
        pub top_p: c_float,
        pub min_p: c_float,
        pub typical_p: c_float,
        pub xtc_probability: c_float,
        pub xtc_threshold: c_float,
        pub mirostat_tau: c_float,
        pub mirostat_eta: c_float,
        pub mirostat_m: c_int,
        pub dry_multiplier: c_float,
        pub dry_base: c_float,
        pub dry_allowed_length: c_int,
        pub dry_penalty_last_n: c_int,
        pub presence_penalty: c_float,
        pub frequency_penalty: c_float,
        pub repeat_penalty: c_float,
        pub repeat_last_n: c_int,
        pub penalty_prompt_tokens: c_float,
        pub penalty_prompt_n: c_int,
    }

    pub struct olm_logit_bias {
        pub token: c_int,
        pub bias: c_float,
    }

    extern "C" {
        pub fn olm_sampler_init() -> *mut c_void;
        pub fn olm_sampler_free(ctx: *mut c_void);
        pub fn olm_sampler_set_config(
            ctx: *mut c_void, cfg: *const olm_sampler_config,
        );
        pub fn olm_sampler_apply(
            ctx: *mut c_void, logits: *mut c_float, n_logits: c_int,
            tokens: *const c_int, n_tokens: c_int,
            output: *mut c_int, n_output: c_int,
        );
        pub fn olm_sampler_sample_greedy(
            logits: *const c_float, n: c_int,
        ) -> c_int;
        pub fn olm_sampler_apply_logit_bias(
            logits: *mut c_float, n: c_int,
            biases: *const olm_logit_bias, n_biases: c_int,
        );
    }
}

#[derive(Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub mirostat_m: i32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub penalty_prompt_tokens: f32,
    pub penalty_prompt_n: i32,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            typical_p: 0.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat_tau: 0.0,
            mirostat_eta: 0.1,
            mirostat_m: 100,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            penalty_prompt_tokens: 0.0,
            penalty_prompt_n: 0,
        }
    }
}

pub struct Sampler {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for Sampler {}
unsafe impl Sync for Sampler {}

impl Sampler {
    pub fn new() -> Self {
        Self {
            inner: unsafe { ffi::olm_sampler_init() },
        }
    }

    pub fn set_config(&self, cfg: &SamplerConfig) {
        let c = ffi::olm_sampler_config {
            temperature: cfg.temperature,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            min_p: cfg.min_p,
            typical_p: cfg.typical_p,
            xtc_probability: cfg.xtc_probability,
            xtc_threshold: cfg.xtc_threshold,
            mirostat_tau: cfg.mirostat_tau,
            mirostat_eta: cfg.mirostat_eta,
            mirostat_m: cfg.mirostat_m,
            dry_multiplier: cfg.dry_multiplier,
            dry_base: cfg.dry_base,
            dry_allowed_length: cfg.dry_allowed_length,
            dry_penalty_last_n: cfg.dry_penalty_last_n,
            presence_penalty: cfg.presence_penalty,
            frequency_penalty: cfg.frequency_penalty,
            repeat_penalty: cfg.repeat_penalty,
            repeat_last_n: cfg.repeat_last_n,
            penalty_prompt_tokens: cfg.penalty_prompt_tokens,
            penalty_prompt_n: cfg.penalty_prompt_n,
        };
        unsafe { ffi::olm_sampler_set_config(self.inner, &c) }
    }

    pub fn sample(&self, logits: &mut [f32]) -> i32 {
        let mut output = [0i32; 1];
        unsafe {
            ffi::olm_sampler_apply(
                self.inner,
                logits.as_mut_ptr(),
                logits.len() as i32,
                std::ptr::null(),
                0,
                output.as_mut_ptr(),
                1,
            );
        }
        output[0]
    }

    pub fn sample_with_context(
        &self, logits: &mut [f32], prev_tokens: &[i32],
    ) -> i32 {
        let mut output = [0i32; 1];
        unsafe {
            ffi::olm_sampler_apply(
                self.inner,
                logits.as_mut_ptr(),
                logits.len() as i32,
                prev_tokens.as_ptr(),
                prev_tokens.len() as i32,
                output.as_mut_ptr(),
                1,
            );
        }
        output[0]
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { ffi::olm_sampler_free(self.inner); }
    }
}

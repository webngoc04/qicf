use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_float, c_uint};

mod ffi {
    use std::os::raw::{c_char, c_int, c_float, c_uint, c_void};

    pub enum olm_vocab_type {
        OLM_VOCAB_NONE = 0,
        OLM_VOCAB_BPE = 1,
        OLM_VOCAB_SPM = 2,
        OLM_VOCAB_WPM = 3,
        OLM_VOCAB_UGM = 4,
        OLM_VOCAB_RWKV = 5,
    }

    extern "C" {
        pub fn olm_vocab_init() -> *mut c_void;
        pub fn olm_vocab_free(vocab: *mut c_void);
        pub fn olm_vocab_add_token(
            vocab: *mut c_void, text: *const c_char, score: c_float,
        ) -> c_int;
        pub fn olm_vocab_set_special(
            vocab: *mut c_void, id: c_int, which: c_int,
        );
        pub fn olm_vocab_n_tokens(vocab: *const c_void) -> c_int;
        pub fn olm_vocab_find_token(
            vocab: *const c_void, text: *const c_char,
        ) -> c_int;
        pub fn olm_vocab_token_bos(vocab: *const c_void) -> c_int;
        pub fn olm_vocab_token_eos(vocab: *const c_void) -> c_int;
        pub fn olm_vocab_id_to_token(
            vocab: *const c_void, id: c_int, out: *mut c_char, max_len: c_int,
        ) -> c_int;
        pub fn olm_vocab_add_bpe_rank(
            vocab: *mut c_void, a: c_uint, b: c_uint, rank: c_int,
        ) -> bool;
        pub fn olm_vocab_encode(
            vocab: *const c_void, text: *const c_char,
            output: *mut c_int, max_tokens: c_int,
        ) -> c_int;
        pub fn olm_vocab_decode(
            vocab: *const c_void, tokens: *const c_int, n_tokens: c_int,
            text: *mut c_char, max_len: c_int,
        ) -> c_int;
        pub fn olm_vocab_is_eog(
            vocab: *const c_void, token: c_int,
        ) -> bool;
        pub fn olm_vocab_load_from_model_file(
            path: *const c_char,
        ) -> *mut c_void;
    }
}

pub struct Vocab {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for Vocab {}
unsafe impl Sync for Vocab {}
impl Vocab {
    pub fn new() -> Self {
        let inner = unsafe { ffi::olm_vocab_init() };
        let vocab = Self { inner };
        
        // Populate standard byte fallback tokens <0x00> to <0xFF>
        for b in 0..=255 {
            let token_str = format!("<0x{:02X}>", b);
            vocab.add_token(&token_str, 0.0);
        }
        
        // Also populate standard ASCII characters directly so they can be matched
        for c in 32..=126 {
            if let Some(ch) = std::char::from_u32(c) {
                let token_str = ch.to_string();
                vocab.add_token(&token_str, 0.0);
            }
        }
        
        // Set special tokens
        vocab.set_special(0, 1); // bos
        vocab.set_special(2, 2); // eos
        
        vocab
    }

    pub fn add_token(&self, text: &str, score: f32) -> i32 {
        let c = CString::new(text).unwrap_or_default();
        unsafe { ffi::olm_vocab_add_token(self.inner, c.as_ptr(), score) }
    }

    pub fn set_special(&self, id: i32, which: i32) {
        unsafe { ffi::olm_vocab_set_special(self.inner, id, which) }
    }

    pub fn n_tokens(&self) -> i32 {
        unsafe { ffi::olm_vocab_n_tokens(self.inner as *const _) }
    }

    pub fn find_token(&self, text: &str) -> i32 {
        let c = CString::new(text).unwrap_or_default();
        unsafe { ffi::olm_vocab_find_token(self.inner as *const _, c.as_ptr()) }
    }

    pub fn token_bos(&self) -> i32 {
        unsafe { ffi::olm_vocab_token_bos(self.inner as *const _) }
    }

    pub fn token_eos(&self) -> i32 {
        unsafe { ffi::olm_vocab_token_eos(self.inner as *const _) }
    }

    pub fn id_to_token(&self, id: i32) -> String {
        let mut buf = vec![0u8; 256];
        let len = unsafe {
            ffi::olm_vocab_id_to_token(
                self.inner as *const _,
                id,
                buf.as_mut_ptr() as *mut c_char,
                256,
            )
        };
        if len > 0 {
            let valid = &buf[..len as usize];
            String::from_utf8_lossy(valid).to_string()
        } else {
            String::new()
        }
    }

    pub fn add_bpe_rank(&self, a: u32, b: u32, rank: i32) -> bool {
        unsafe { ffi::olm_vocab_add_bpe_rank(self.inner, a, b, rank) }
    }

    pub fn encode(&self, text: &str, max_tokens: i32) -> Vec<i32> {
        let c = CString::new(text).unwrap_or_default();
        let mut out = vec![0i32; max_tokens as usize];
        let n = unsafe {
            ffi::olm_vocab_encode(
                self.inner as *const _,
                c.as_ptr(),
                out.as_mut_ptr(),
                max_tokens,
            )
        };
        if n > 0 {
            out.truncate(n as usize);
            out
        } else {
            Vec::new()
        }
    }

    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut buf = vec![0u8; 4096];
        let n = unsafe {
            ffi::olm_vocab_decode(
                self.inner as *const _,
                tokens.as_ptr(),
                tokens.len() as i32,
                buf.as_mut_ptr() as *mut c_char,
                4096,
            )
        };
        if n > 0 {
            let valid = &buf[..n as usize];
            String::from_utf8_lossy(valid).to_string()
        } else {
            String::new()
        }
    }

    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { ffi::olm_vocab_is_eog(self.inner as *const _, token) }
    }

    pub fn load_from_model(path: &str) -> Option<Self> {
        let cpath = std::ffi::CString::new(path).ok()?;
        let inner = unsafe { ffi::olm_vocab_load_from_model_file(cpath.as_ptr()) };
        if inner.is_null() { None }
        else { Some(Self { inner }) }
    }
}

impl Clone for Vocab {
    fn clone(&self) -> Self {
        // Create a new vocab with the same tokens by going through text
        let new = Vocab::new();
        let n = self.n_tokens();
        for i in 0..n {
            let text = self.id_to_token(i);
            if !text.is_empty() {
                new.add_token(&text, 0.0);
            }
        }
        new
    }
}

impl Drop for Vocab {
    fn drop(&mut self) {
        unsafe { ffi::olm_vocab_free(self.inner); }
    }
}

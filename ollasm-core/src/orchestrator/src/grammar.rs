use std::ffi::CString;
use std::os::raw::c_int;

mod ffi {
    use std::os::raw::{c_char, c_int, c_uint, c_void};

    extern "C" {
        pub fn olm_grammar_init() -> *mut c_void;
        pub fn olm_grammar_free(g: *mut c_void);
        pub fn olm_grammar_parse_ebnf(
            g: *mut c_void, source: *const c_char,
        ) -> bool;
        pub fn olm_grammar_compile(g: *mut c_void) -> bool;
        pub fn olm_grammar_accepts_token(
            g: *const c_void, state_id: c_uint,
            token: c_int, vocab_ids: *const c_int,
            n_vocab: c_int, vocab_text: *const c_char,
        ) -> bool;
        pub fn olm_grammar_next_state(
            g: *const c_void, state_id: c_uint, char_code: c_uint,
        ) -> c_uint;
    }
}

pub struct Grammar {
    inner: *mut std::ffi::c_void,
    source: String,
}

unsafe impl Send for Grammar {}
unsafe impl Sync for Grammar {}

impl Grammar {
    pub fn new() -> Self {
        Self {
            inner: unsafe { ffi::olm_grammar_init() },
            source: String::new(),
        }
    }

    pub fn parse(&mut self, source: &str) -> Result<(), String> {
        let c = CString::new(source).map_err(|e| e.to_string())?;
        if unsafe { ffi::olm_grammar_parse_ebnf(self.inner, c.as_ptr()) } {
            self.source = source.to_string();
            if unsafe { ffi::olm_grammar_compile(self.inner) } {
                Ok(())
            } else {
                Err("Grammar compilation failed".into())
            }
        } else {
            Err("Grammar parse failed".into())
        }
    }

    pub fn accepts_token(
        &self, state_id: u32, token: i32,
        vocab_ids: &[i32], vocab_text: &str,
    ) -> bool {
        let vt = CString::new(vocab_text).unwrap_or_default();
        unsafe {
            ffi::olm_grammar_accepts_token(
                self.inner as *const _,
                state_id,
                token,
                vocab_ids.as_ptr(),
                vocab_ids.len() as i32,
                vt.as_ptr(),
            )
        }
    }

    pub fn next_state(&self, state_id: u32, char_code: u32) -> u32 {
        unsafe {
            ffi::olm_grammar_next_state(self.inner as *const _, state_id, char_code)
        }
    }
}

impl Drop for Grammar {
    fn drop(&mut self) {
        unsafe { ffi::olm_grammar_free(self.inner); }
    }
}

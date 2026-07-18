use std::os::raw::c_int;

mod ffi {
    use std::os::raw::{c_int, c_void};

    extern "C" {
        pub fn olm_batch_init(capacity: c_int) -> *mut c_void;
        pub fn olm_batch_free(batch: *mut c_void);
        pub fn olm_batch_add(
            batch: *mut c_void, token: c_int, seq_id: c_int,
            pos: c_int, embd: bool,
        ) -> c_int;
        pub fn olm_batch_clear(batch: *mut c_void);
        pub fn olm_batch_remove_seq(batch: *mut c_void, seq_id: c_int);
        pub fn olm_batch_copy_seq(
            batch: *mut c_void, src: c_int, dst: c_int,
        );
        pub fn olm_batch_count_seq(
            batch: *const c_void, seq_id: c_int,
        ) -> c_int;
        pub fn olm_batch_last_token(
            batch: *const c_void, seq_id: c_int,
        ) -> c_int;

        pub fn olm_seq_init(seq_id: c_int, capacity: c_int) -> *mut c_void;
        pub fn olm_seq_free(seq: *mut c_void);
        pub fn olm_seq_push(
            seq: *mut c_void, token: c_int,
        ) -> bool;
        pub fn olm_seq_clear(seq: *mut c_void);
        pub fn olm_seq_copy_from(
            seq: *mut c_void, src: *const c_void,
        );
        pub fn olm_seq_keep(seq: *mut c_void, n_keep: c_int);
    }
}

pub struct Batch {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

impl Batch {
    pub fn new(capacity: i32) -> Self {
        Self {
            inner: unsafe { ffi::olm_batch_init(capacity) },
        }
    }

    pub fn add(&self, token: i32, seq_id: i32, pos: i32, embd: bool) -> i32 {
        unsafe { ffi::olm_batch_add(self.inner, token, seq_id, pos, embd) }
    }

    pub fn clear(&self) {
        unsafe { ffi::olm_batch_clear(self.inner) }
    }

    pub fn remove_seq(&self, seq_id: i32) {
        unsafe { ffi::olm_batch_remove_seq(self.inner, seq_id) }
    }

    pub fn copy_seq(&self, src: i32, dst: i32) {
        unsafe { ffi::olm_batch_copy_seq(self.inner, src, dst) }
    }

    pub fn count_seq(&self, seq_id: i32) -> i32 {
        unsafe { ffi::olm_batch_count_seq(self.inner as *const _, seq_id) }
    }

    pub fn last_token(&self, seq_id: i32) -> i32 {
        unsafe { ffi::olm_batch_last_token(self.inner as *const _, seq_id) }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        unsafe { ffi::olm_batch_free(self.inner); }
    }
}

pub struct Sequence {
    inner: *mut std::ffi::c_void,
}

unsafe impl Send for Sequence {}
unsafe impl Sync for Sequence {}

impl Sequence {
    pub fn new(seq_id: i32, capacity: i32) -> Self {
        Self {
            inner: unsafe { ffi::olm_seq_init(seq_id, capacity) },
        }
    }

    pub fn push(&self, token: i32) -> bool {
        unsafe { ffi::olm_seq_push(self.inner, token) }
    }

    pub fn clear(&self) {
        unsafe { ffi::olm_seq_clear(self.inner) }
    }

    pub fn copy_from(&self, src: &Sequence) {
        unsafe { ffi::olm_seq_copy_from(self.inner, src.inner) }
    }

    pub fn keep(&self, n_keep: i32) {
        unsafe { ffi::olm_seq_keep(self.inner, n_keep) }
    }
}

impl Drop for Sequence {
    fn drop(&mut self) {
        unsafe { ffi::olm_seq_free(self.inner); }
    }
}

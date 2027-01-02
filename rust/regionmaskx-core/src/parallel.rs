//! Centralized, type-erased parallel work dispatchers for `regionmaskx`.
//!
//! All coarse-grained Rayon parallelism across workspace crates routes through the
//! single `#[inline(never)]` `rayon::join` dispatcher in [`par_for_each_worker`] to avoid
//! per-caller Rayon iterator monomorphization bloat while maintaining lock-free
//! contiguous binary-split locality and `O(num_threads)` per-worker scratch buffers.

use std::cell::UnsafeCell;
use std::mem::{self, MaybeUninit};
use std::sync::atomic::{AtomicBool, Ordering};

/// Returns the active Rayon worker thread count.
#[inline]
pub fn current_num_threads() -> usize {
    rayon::current_num_threads()
}

/// Core `#[inline(never)]` type-erased range dispatcher.
///
/// Recursively splits `0..n_items` via a single `rayon::join` call site so workers
/// receive **contiguous** index ranges (matching `rayon::par_chunks*` NUMA/THP
/// locality) with `O(log n_items)` wakeup and only one monomorphized join frame
/// across the entire workspace.
#[inline(never)]
pub fn par_for_each_worker(n_items: usize, body: &(dyn Fn(usize) + Sync)) {
    if n_items == 0 {
        return;
    }
    if n_items == 1 || rayon::current_num_threads() <= 1 {
        for idx in 0..n_items {
            body(idx);
        }
        return;
    }
    fn split(start: usize, end: usize, body: &(dyn Fn(usize) + Sync)) {
        let len = end - start;
        if len <= 1 {
            if len == 1 {
                body(start);
            }
            return;
        }
        let mid = start + len / 2;
        rayon::join(|| split(start, mid, body), || split(mid, end, body));
    }
    split(0, n_items, body);
}

/// Lock-free, panic-safe, `O(num_threads)` per-worker scratch pool keyed by
/// `rayon::current_thread_index()`.
///
/// Falls back to a stack-local scratch value if a nested parallel call runs on
/// the same thread or from outside the Rayon pool.
struct ScratchPool<S, Init> {
    slots: Vec<UnsafeCell<Option<S>>>,
    busy: Vec<AtomicBool>,
    init: Init,
}

// SAFETY: Each slot `i` is only accessed while the calling thread exclusively holds
// `busy[i]` (acquired via `compare_exchange(false, true, Acquire, Relaxed)`).
// `rayon::join` joins all workers before `ScratchPool` is dropped.
unsafe impl<S: Send, Init: Sync> Sync for ScratchPool<S, Init> {}
// SAFETY: Owns all slot values exclusively; `S` is `Send`.
unsafe impl<S: Send, Init: Send> Send for ScratchPool<S, Init> {}

struct ScratchLease<'a> {
    flag: &'a AtomicBool,
}

impl<S, Init: Fn() -> S> ScratchPool<S, Init> {
    fn new(n_slots: usize, init: Init) -> Self {
        let mut slots = Vec::with_capacity(n_slots);
        let mut busy = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(UnsafeCell::new(None));
            busy.push(AtomicBool::new(false));
        }
        Self { slots, busy, init }
    }

    #[inline]
    fn with_scratch<R>(&self, f: impl FnOnce(&mut S) -> R) -> R {
        if let Some(tid) = rayon::current_thread_index() {
            if let Some(flag) = self.busy.get(tid) {
                if flag
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    let _lease = ScratchLease { flag };
                    // SAFETY: `busy[tid]` was just acquired exclusively by this thread,
                    // and `ScratchPool::new` allocates `slots` and `busy` with equal length.
                    let slot = unsafe { &mut *self.slots[tid].get() };
                    let scratch = slot.get_or_insert_with(&self.init);
                    return f(scratch);
                }
            }
        }
        let mut local = (self.init)();
        f(&mut local)
    }
}

impl Drop for ScratchLease<'_> {
    #[inline]
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// Invokes `body(idx)` for every `idx` in `0..n_items` across the Rayon pool.
#[inline]
pub fn par_for_each_index(n_items: usize, body: impl Fn(usize) + Sync) {
    par_for_each_worker(n_items, &body);
}

/// Invokes `body(&mut scratch, idx)` for every `idx` in `0..n_items` with
/// `O(num_threads)` per-worker scratch buffers initialized and dropped on the
/// owning worker thread.
#[inline]
pub fn par_for_each_index_with_init<S, Init, F>(n_items: usize, init: Init, body: F)
where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize) + Sync,
{
    if n_items == 0 {
        return;
    }
    let n_threads = rayon::current_num_threads().max(1);
    if n_items == 1 || n_threads <= 1 {
        let mut scratch = init();
        for idx in 0..n_items {
            body(&mut scratch, idx);
        }
        return;
    }
    let pool = ScratchPool::new(n_threads, init);
    par_for_each_worker(n_items, &|idx| {
        pool.with_scratch(|scratch| body(scratch, idx));
    });
}

/// Returns `true` if `pred(idx)` returns `true` for any `idx` in `0..n_items`.
///
/// Uses a shared `AtomicBool` to stop claiming remaining work once a match is found.
#[inline]
pub fn par_any(n_items: usize, pred: impl Fn(usize) -> bool + Sync) -> bool {
    if n_items == 0 {
        return false;
    }
    if n_items == 1 || rayon::current_num_threads() <= 1 {
        return (0..n_items).any(pred);
    }
    let found = AtomicBool::new(false);
    par_for_each_worker(n_items, &|idx| {
        if found.load(Ordering::Relaxed) {
            return;
        }
        if pred(idx) {
            found.store(true, Ordering::Relaxed);
        }
    });
    found.load(Ordering::Relaxed)
}

/// Raw pointer wrapper permitting disjoint mutable slice access from scoped workers.
///
/// Callers must guarantee that each worker accesses a strictly non-overlapping range
/// within `0..len` and that all workers finish before the underlying slice borrow ends.
struct SendMutPtr<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: Access is partitioned into disjoint index ranges across scoped workers that
// join before `SendMutPtr` is dropped, so no two threads ever alias the same element.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Same disjoint-range exclusivity guarantee as `Send` above.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T: Send> SendMutPtr<T> {
    #[inline]
    fn from_slice(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// Reconstructs an exclusive mutable sub-slice covering `start..end`.
    ///
    /// # Safety
    /// Callers must ensure `start <= end <= self.len` and that no other thread
    /// reads or writes any element in `start..end` for the lifetime of the returned slice.
    #[inline]
    #[expect(
        clippy::mut_from_ref,
        reason = "par_for_each_worker dispatches pairwise-disjoint index ranges across workers"
    )]
    unsafe fn range_mut(&self, start: usize, end: usize) -> &mut [T] {
        debug_assert!(start <= end && end <= self.len);
        // SAFETY: Caller guarantees bounds and disjointness across all workers.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }
}

/// Splits `slice` into chunks of length `chunk_len` and invokes `body(chunk_idx, chunk)`
/// in parallel across the Rayon pool.
#[inline]
pub fn par_for_each_chunk_mut<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    body: impl Fn(usize, &mut [T]) + Sync,
) {
    if slice.is_empty() || chunk_len == 0 {
        return;
    }
    let n_chunks = slice.len().div_ceil(chunk_len);
    if n_chunks <= 1 || rayon::current_num_threads() <= 1 || mem::size_of::<T>() == 0 {
        for (chunk_idx, chunk) in slice.chunks_mut(chunk_len).enumerate() {
            body(chunk_idx, chunk);
        }
        return;
    }
    let total = slice.len();
    let base = SendMutPtr::from_slice(slice);
    par_for_each_worker(n_chunks, &|chunk_idx| {
        let start = chunk_idx * chunk_len;
        let end = (start + chunk_len).min(total);
        // SAFETY: `par_for_each_worker` dispatches each `chunk_idx` strictly once,
        // so `[start..end]` ranges are pairwise disjoint within `0..total`.
        let chunk = unsafe { base.range_mut(start, end) };
        body(chunk_idx, chunk);
    });
}

/// Splits `slice` into chunks of length `chunk_len` and invokes
/// `body(&mut scratch, chunk_idx, chunk)` with `O(num_threads)` per-worker scratch buffers.
#[inline]
pub fn par_for_each_chunk_mut_with_init<T: Send, S, Init, F>(
    slice: &mut [T],
    chunk_len: usize,
    init: Init,
    body: F,
) where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [T]) + Sync,
{
    if slice.is_empty() || chunk_len == 0 {
        return;
    }
    let n_chunks = slice.len().div_ceil(chunk_len);
    let n_threads = rayon::current_num_threads().max(1);
    if n_chunks <= 1 || n_threads <= 1 || mem::size_of::<T>() == 0 {
        let mut scratch = init();
        for (chunk_idx, chunk) in slice.chunks_mut(chunk_len).enumerate() {
            body(&mut scratch, chunk_idx, chunk);
        }
        return;
    }
    let total = slice.len();
    let base = SendMutPtr::from_slice(slice);
    let pool = ScratchPool::new(n_threads, init);
    par_for_each_worker(n_chunks, &|chunk_idx| {
        let start = chunk_idx * chunk_len;
        let end = (start + chunk_len).min(total);
        // SAFETY: `par_for_each_worker` dispatches each `chunk_idx` strictly once,
        // guaranteeing pairwise-disjoint mutable sub-slices within `0..total`.
        let chunk = unsafe { base.range_mut(start, end) };
        pool.with_scratch(|scratch| body(scratch, chunk_idx, chunk));
    });
}

/// Disjoint output slot container tracking per-slot initialization for panic safety.
struct SlotGuard<T> {
    slots: Vec<UnsafeCell<MaybeUninit<T>>>,
    ready: Vec<AtomicBool>,
}

// SAFETY: Each slot `idx` is written strictly once by the single worker that claimed `idx`.
// `rayon::join` joins all workers before `into_vec` or `Drop` runs.
unsafe impl<T: Send> Sync for SlotGuard<T> {}
// SAFETY: Owns the `Vec` backing memory exclusively; elements are `Send`.
unsafe impl<T: Send> Send for SlotGuard<T> {}

impl<T> SlotGuard<T> {
    fn new(len: usize) -> Self {
        let mut slots = Vec::with_capacity(len);
        let mut ready = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(UnsafeCell::new(MaybeUninit::uninit()));
            ready.push(AtomicBool::new(false));
        }
        Self { slots, ready }
    }

    /// Writes `value` into slot `idx` (must be called at most once per `idx`).
    #[inline]
    fn write_slot(&self, idx: usize, value: T) {
        // SAFETY: `idx` is exclusively owned by the calling worker.
        unsafe {
            (*self.slots[idx].get()).write(value);
        }
        self.ready[idx].store(true, Ordering::Release);
    }

    /// Extracts all initialized slots into a `Vec<T>` after all workers have joined.
    ///
    /// Returns `None` if any slot was never initialized (defensive guard).
    fn into_vec(mut self) -> Option<Vec<T>> {
        let len = self.slots.len();
        if !self.ready.iter_mut().all(|flag| *flag.get_mut()) {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        for (slot, flag) in self.slots.iter().zip(self.ready.iter_mut()) {
            *flag.get_mut() = false;
            // SAFETY: Flag was just verified `true` and cleared before reading, so each
            // initialized element is moved out strictly once and never double-dropped.
            out.push(unsafe { (*slot.get()).assume_init_read() });
        }
        Some(out)
    }
}

impl<T> Drop for SlotGuard<T> {
    fn drop(&mut self) {
        for (slot, flag) in self.slots.iter().zip(self.ready.iter_mut()) {
            if *flag.get_mut() {
                *flag.get_mut() = false;
                // SAFETY: Flag is `true` only for initialized slots not yet moved out.
                unsafe {
                    (*slot.get()).assume_init_drop();
                }
            }
        }
    }
}

/// Splits two mutable slices of equal chunk count into chunks of length `chunk_len`
/// and invokes `body(&mut scratch, chunk_idx, chunk_a, chunk_b)` with `O(num_threads)`
/// per-worker scratch buffers.
#[inline]
pub fn par_for_each_chunk_mut_pair_with_init<A: Send, B: Send, S, Init, F>(
    slice_a: &mut [A],
    slice_b: &mut [B],
    chunk_len: usize,
    init: Init,
    body: F,
) where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [A], &mut [B]) + Sync,
{
    if slice_a.is_empty() || slice_b.is_empty() || chunk_len == 0 {
        return;
    }
    let n_chunks = slice_a
        .len()
        .div_ceil(chunk_len)
        .min(slice_b.len().div_ceil(chunk_len));
    let n_threads = rayon::current_num_threads().max(1);
    if n_chunks <= 1 || n_threads <= 1 || mem::size_of::<A>() == 0 || mem::size_of::<B>() == 0 {
        let mut scratch = init();
        for (chunk_idx, (ca, cb)) in slice_a
            .chunks_mut(chunk_len)
            .zip(slice_b.chunks_mut(chunk_len))
            .enumerate()
        {
            body(&mut scratch, chunk_idx, ca, cb);
        }
        return;
    }
    let len_a = slice_a.len();
    let len_b = slice_b.len();
    let base_a = SendMutPtr::from_slice(slice_a);
    let base_b = SendMutPtr::from_slice(slice_b);
    let pool = ScratchPool::new(n_threads, init);
    par_for_each_worker(n_chunks, &|chunk_idx| {
        let start = chunk_idx * chunk_len;
        let end_a = (start + chunk_len).min(len_a);
        let end_b = (start + chunk_len).min(len_b);
        // SAFETY: `par_for_each_worker` dispatches each `chunk_idx` strictly once,
        // giving pairwise-disjoint mutable sub-slices in both `slice_a` and `slice_b`.
        let ca = unsafe { base_a.range_mut(start, end_a) };
        // SAFETY: Same disjoint-chunk exclusivity guarantee for `slice_b`.
        let cb = unsafe { base_b.range_mut(start, end_b) };
        pool.with_scratch(|scratch| body(scratch, chunk_idx, ca, cb));
    });
}

/// Splits two mutable slices into chunks of length `chunk_len` and invokes
/// `body(chunk_idx, chunk_a, chunk_b)` in parallel.
#[inline]
pub fn par_for_each_chunk_mut_pair<A: Send, B: Send>(
    slice_a: &mut [A],
    slice_b: &mut [B],
    chunk_len: usize,
    body: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    par_for_each_chunk_mut_pair_with_init(
        slice_a,
        slice_b,
        chunk_len,
        || (),
        |_, idx, ca, cb| body(idx, ca, cb),
    );
}

/// Splits a mutable slice `out` into chunks of length `chunk_out` and a read-only slice
/// `src` into chunks of length `chunk_src`, invoking
/// `body(&mut scratch, chunk_idx, out_chunk, src_chunk)` with `O(num_threads)` per-worker scratch.
#[inline]
pub fn par_for_each_chunk_mut_and_ref_with_init<A: Send, B: Sync, S, Init, F>(
    out: &mut [A],
    chunk_out: usize,
    src: &[B],
    chunk_src: usize,
    init: Init,
    body: F,
) where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [A], &[B]) + Sync,
{
    if out.is_empty() || src.is_empty() || chunk_out == 0 || chunk_src == 0 {
        return;
    }
    let n_chunks = out
        .len()
        .div_ceil(chunk_out)
        .min(src.len().div_ceil(chunk_src));
    let n_threads = rayon::current_num_threads().max(1);
    if n_chunks <= 1 || n_threads <= 1 || mem::size_of::<A>() == 0 {
        let mut scratch = init();
        for (chunk_idx, (oc, sc)) in out
            .chunks_mut(chunk_out)
            .zip(src.chunks(chunk_src))
            .enumerate()
        {
            body(&mut scratch, chunk_idx, oc, sc);
        }
        return;
    }
    let total_out = out.len();
    let total_src = src.len();
    let base_out = SendMutPtr::from_slice(out);
    let pool = ScratchPool::new(n_threads, init);
    par_for_each_worker(n_chunks, &|chunk_idx| {
        let s_out = chunk_idx * chunk_out;
        let e_out = (s_out + chunk_out).min(total_out);
        let s_src = chunk_idx * chunk_src;
        let e_src = (s_src + chunk_src).min(total_src);
        // SAFETY: `par_for_each_worker` dispatches each `chunk_idx` strictly once,
        // yielding pairwise-disjoint mutable sub-slices within `0..total_out`.
        let oc = unsafe { base_out.range_mut(s_out, e_out) };
        pool.with_scratch(|scratch| body(scratch, chunk_idx, oc, &src[s_src..e_src]));
    });
}

/// Splits a mutable slice `out` into chunks of length `chunk_out` and a read-only slice
/// `src` into chunks of length `chunk_src`, invoking `body(chunk_idx, out_chunk, src_chunk)`.
#[inline]
pub fn par_for_each_chunk_mut_and_ref<A: Send, B: Sync>(
    out: &mut [A],
    chunk_out: usize,
    src: &[B],
    chunk_src: usize,
    body: impl Fn(usize, &mut [A], &[B]) + Sync,
) {
    par_for_each_chunk_mut_and_ref_with_init(
        out,
        chunk_out,
        src,
        chunk_src,
        || (),
        |_, idx, oc, sc| body(idx, oc, sc),
    );
}

/// Moves each element of `items` to a worker strictly once and invokes
/// `body(&mut scratch, item)` with `O(num_threads)` per-worker scratch buffers.
#[inline]
pub fn par_for_each_owned_with_init<T: Send, S, Init, F>(items: Vec<T>, init: Init, body: F)
where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, T) + Sync,
{
    let n_items = items.len();
    if n_items == 0 {
        return;
    }
    let n_threads = rayon::current_num_threads().max(1);
    if n_items == 1 || n_threads <= 1 {
        let mut scratch = init();
        for item in items {
            body(&mut scratch, item);
        }
        return;
    }
    struct OwnedSlots<T> {
        slots: Vec<UnsafeCell<MaybeUninit<T>>>,
        live: Vec<AtomicBool>,
    }
    // SAFETY: Each slot is taken strictly once by `par_for_each_worker`,
    // and `rayon::join` joins all workers before `OwnedSlots` is dropped.
    unsafe impl<T: Send> Sync for OwnedSlots<T> {}
    // SAFETY: Owns all slot values exclusively; elements are `Send`.
    unsafe impl<T: Send> Send for OwnedSlots<T> {}
    impl<T> OwnedSlots<T> {
        /// Moves out the element at `idx` (must be called at most once per `idx`).
        #[inline]
        fn take_slot(&self, idx: usize) -> T {
            self.live[idx].store(false, Ordering::Release);
            // SAFETY: Caller ensures each `idx` is claimed strictly once, and `live[idx]`
            // is cleared before reading so the element is never dropped twice.
            unsafe { (*self.slots[idx].get()).assume_init_read() }
        }
    }
    impl<T> Drop for OwnedSlots<T> {
        fn drop(&mut self) {
            for (slot, live) in self.slots.iter().zip(self.live.iter_mut()) {
                if *live.get_mut() {
                    *live.get_mut() = false;
                    // SAFETY: Flag is `true` only for elements not yet taken out.
                    unsafe {
                        (*slot.get()).assume_init_drop();
                    }
                }
            }
        }
    }
    let mut slots = Vec::with_capacity(n_items);
    let mut live = Vec::with_capacity(n_items);
    for item in items {
        slots.push(UnsafeCell::new(MaybeUninit::new(item)));
        live.push(AtomicBool::new(true));
    }
    let container = OwnedSlots { slots, live };
    let pool = ScratchPool::new(n_threads, init);
    par_for_each_worker(n_items, &|idx| {
        let item = container.take_slot(idx);
        pool.with_scratch(|scratch| body(scratch, item));
    });
}

/// Evaluates `body(idx)` for every `idx` in `0..n_items` in parallel and returns the
/// collected results in index order `0..n_items`.
#[inline]
pub fn par_map_collect<T: Send>(n_items: usize, body: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n_items == 0 {
        return Vec::new();
    }
    if n_items == 1 || rayon::current_num_threads() <= 1 {
        return (0..n_items).map(body).collect();
    }
    let guard = SlotGuard::new(n_items);
    par_for_each_worker(n_items, &|idx| {
        guard.write_slot(idx, body(idx));
    });
    // `par_for_each_worker` visits every index strictly once on normal return.
    guard.into_vec().unwrap_or_default()
}

/// Evaluates `body(&mut scratch, idx)` for every `idx` in `0..n_items` in parallel with
/// `O(num_threads)` per-worker scratch buffers and returns results in index order.
#[inline]
pub fn par_map_collect_with_init<T: Send, S, Init, F>(n_items: usize, init: Init, body: F) -> Vec<T>
where
    S: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> T + Sync,
{
    if n_items == 0 {
        return Vec::new();
    }
    let n_threads = rayon::current_num_threads().max(1);
    if n_items == 1 || n_threads <= 1 {
        let mut scratch = init();
        return (0..n_items).map(|idx| body(&mut scratch, idx)).collect();
    }
    let guard = SlotGuard::new(n_items);
    let pool = ScratchPool::new(n_threads, init);
    par_for_each_worker(n_items, &|idx| {
        let value = pool.with_scratch(|scratch| body(scratch, idx));
        guard.write_slot(idx, value);
    });
    // `par_for_each_worker` assigns every index in `0..n_items` strictly once on normal return.
    guard.into_vec().unwrap_or_default()
}

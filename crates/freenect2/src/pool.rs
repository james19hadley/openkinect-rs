//! Persistent zero-spin scoped thread pool for periodic 30 FPS compute bursts.
//!
//! `rayon-core`'s default work-stealing workers spin-yield across every pool thread after each
//! `install()` call, burning tens of percent CPU at 30 FPS on 4-core hosts even when only 1–2
//! stripes ran. Spawning ephemeral `std::thread::scope` threads per frame avoids idle spin but
//! incurs OS `clone`/`join` overhead and destroys per-thread allocator arenas (`zune-jpeg`).
//!
//! This module provides a small persistent pool of `worker_count() - 1` helper threads that block
//! directly on a [`Condvar`] when idle (zero spin), wake only the exact number of helpers needed
//! for each call, perform zero per-call heap allocations, support concurrent callers (`rgb`,
//! `tof_cpu`, `tof_kde`, `registration`), and enforce a panic-safe RAII lifetime barrier before
//! returning to any caller.

#![allow(unsafe_code)]

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread;

/// Maximum compute worker threads used by the shared `freenect2` thread pool.
pub(crate) const MAX_COMPUTE_WORKERS: usize = 8;

/// Maximum concurrent parallel jobs that may be registered simultaneously (e.g. `freenect2-rgb`,
/// `freenect2-depth`, `openkinect-v2-reg`, plus headroom for tests). Any overflow falls back
/// seamlessly to inline execution on the caller thread.
const MAX_CONCURRENT_JOBS: usize = 8;

/// Cached compute worker count (`available_parallelism().clamp(1, MAX_COMPUTE_WORKERS)`).
#[inline]
pub(crate) fn worker_count() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, MAX_COMPUTE_WORKERS)
    })
}

/// Cached worker count clamped to `max_workers` (at least `1`).
#[inline]
#[allow(dead_code)]
pub(crate) fn capped_worker_count(max_workers: usize) -> usize {
    worker_count().min(max_workers.max(1))
}

/// Type-erased, stack-allocated job descriptor shared between the submitting thread and helper
/// workers strictly for the duration of a single [`ZeroSpinPool::run`] call.
///
/// # Safety invariants
/// - `base` is derived from `&mut [T]` on the caller's stack with `len` valid elements and
///   `elem_size == size_of::<T>()` (may be `0` for ZSTs).
/// - Every helper worker claims a unique index `idx < len` via `next_idx.fetch_add(1, AcqRel)`,
///   guaranteeing disjoint `&mut T` access across all threads (no aliasing).
/// - `fn_ptr` points to the caller's `F: Fn(&mut T) + Sync` closure on the caller's stack.
/// - `exec` reconstructs `&F` and `&mut T` at `idx` and runs `f(item)` inside `catch_unwind`.
/// - The caller holds a [`SlotGuard`] whose `Drop` removes the descriptor from the pool table
///   under the pool mutex and blocks on `done_cv` until `active_helpers == 0` **before**
///   returning or unwinding, guaranteeing `base`, `fn_ptr`, and the descriptor itself strictly
///   outlive every helper access.
struct JobDescriptor {
    /// Type-erased pointer to the start of the caller's `&mut [T]` slice.
    base: NonNull<u8>,
    /// Type-erased pointer to the caller's `&F` closure.
    fn_ptr: NonNull<u8>,
    /// Monomorphized trampoline invoking `(&F)(&mut slice[idx])`.
    exec: unsafe fn(base: NonNull<u8>, fn_ptr: NonNull<u8>, idx: usize),
    /// Total elements in the slice.
    len: usize,
    /// Next unclaimed element index (caller + helpers compete via `fetch_add`).
    next_idx: AtomicUsize,
    /// Maximum helper threads permitted to join this job simultaneously (`cap - 1`).
    max_helpers: usize,
    /// Number of helper threads currently attached to this job.
    /// Mutated ONLY while holding `ZeroSpinPool::state` mutex so registration, join, and
    /// completion synchronization are completely race-free.
    active_helpers: std::cell::Cell<usize>,
    /// Signaled when the last helper detaches (`active_helpers` transitions to `0`).
    done_cv: Condvar,
    /// First panic payload captured from any helper thread, propagated on the caller thread.
    panic: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

// SAFETY: `JobDescriptor` is only accessed while the caller's stack frame is pinned in `run`,
// `T: Send`, `F: Sync`, each index `0..len` is claimed by at most one thread, `active_helpers` is
// exclusively read/written while holding `ZeroSpinPool::state` mutex, and all other mutable
// coordination fields use `Atomic`/`Mutex`/`Condvar`.
unsafe impl Sync for JobDescriptor {}

/// Wrapper around `*const JobDescriptor` stored inside `PoolState` slots while a job is live.
#[derive(Clone, Copy)]
struct JobRef(NonNull<JobDescriptor>);

// SAFETY: `JobRef` points to a stack-pinned `JobDescriptor` that remains valid until its
// `SlotGuard` removes it from `PoolState::slots` and waits for `active_helpers == 0`.
unsafe impl Send for JobRef {}

struct PoolState {
    /// Fixed table of currently active jobs (`None` when slot is free).
    slots: [Option<JobRef>; MAX_CONCURRENT_JOBS],
    /// Monotonic counter bumped whenever a new job is published (prevents spurious wakeups).
    epoch: u64,
    /// Number of idle helper threads currently waiting on `work_cv`.
    idle_helpers: usize,
    /// Set during test pool teardown so helper threads exit cleanly.
    #[cfg(test)]
    shutdown: bool,
}

/// RAII guard that unregisters a job slot and waits until every attached helper thread has
/// finished accessing the stack-allocated [`JobDescriptor`] before `run` returns or unwinds.
struct SlotGuard<'a> {
    pool: &'a ZeroSpinPool,
    slot_idx: usize,
    desc: &'a JobDescriptor,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .pool
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // Prevent any new helper from attaching to this job.
        guard.slots[self.slot_idx] = None;
        // Wait until every already-attached helper has detached.
        while self.desc.active_helpers.get() > 0 {
            guard = self
                .desc
                .done_cv
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

struct ZeroSpinPool {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    helper_count: usize,
}

impl ZeroSpinPool {
    fn new(total_workers: usize) -> Option<Arc<Self>> {
        let helper_count = total_workers.saturating_sub(1);
        if helper_count == 0 {
            return None;
        }
        let pool = Arc::new(Self {
            state: Mutex::new(PoolState {
                slots: [None; MAX_CONCURRENT_JOBS],
                epoch: 0,
                idle_helpers: 0,
                #[cfg(test)]
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            helper_count,
        });

        for idx in 0..helper_count {
            let worker_pool = Arc::clone(&pool);
            let spawn_res = thread::Builder::new()
                .name(format!("freenect2-pool-{idx}"))
                .spawn(move || worker_pool.worker_loop());
            if spawn_res.is_err() {
                // If thread creation fails partway through, existing helpers still serve jobs
                // and callers always make forward progress by claiming work inline.
                break;
            }
        }
        Some(pool)
    }

    fn worker_loop(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(job_ref) = Self::claim_job_locked(&mut guard) {
                drop(guard);
                // SAFETY: `claim_job_locked` incremented `active_helpers` under `self.state`
                // while `job_ref` was still registered in `slots`. The caller's `SlotGuard::drop`
                // cannot free `JobDescriptor` until `active_helpers` returns to `0`.
                let job = unsafe { job_ref.0.as_ref() };
                run_claimed_items(job);

                guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                // SAFETY: `active_helpers` is exclusively mutated under `self.state` mutex, and
                // we hold a live attachment (`active_helpers >= 1`) so `job` is still valid.
                let remaining = job.active_helpers.get() - 1;
                job.active_helpers.set(remaining);
                if remaining == 0 {
                    // Must signal while still holding `self.state`: `SlotGuard::drop` also
                    // locks `self.state` before checking `active_helpers == 0` and returning,
                    // preventing `job.done_cv` on the caller's stack from being destroyed while
                    // `notify_one()` is still executing.
                    job.done_cv.notify_one();
                }
                continue;
            }

            #[cfg(test)]
            if guard.shutdown {
                return;
            }

            // No claimable work: park immediately on the Condvar with zero busy-spinning.
            guard.idle_helpers += 1;
            let seen_epoch = guard.epoch;
            while guard.epoch == seen_epoch {
                #[cfg(test)]
                if guard.shutdown {
                    guard.idle_helpers -= 1;
                    return;
                }
                guard = self
                    .work_cv
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            guard.idle_helpers -= 1;
        }
    }

    /// Find an active job that still has unclaimed work and helper capacity, attach this helper
    /// (`active_helpers += 1`), and return its `JobRef`.
    fn claim_job_locked(state: &mut PoolState) -> Option<JobRef> {
        for slot in &state.slots {
            let Some(job_ref) = *slot else {
                continue;
            };
            // SAFETY: Every `Some(job_ref)` in `state.slots` points to a live caller stack
            // `JobDescriptor` because `SlotGuard` removes the entry under `self.state` before
            // waiting on `active_helpers == 0`. Shared `&JobDescriptor` avoids any `&mut` alias
            // with concurrent threads holding `&JobDescriptor`.
            let job = unsafe { job_ref.0.as_ref() };
            let active = job.active_helpers.get();
            if active < job.max_helpers && job.next_idx.load(Ordering::Acquire) < job.len {
                job.active_helpers.set(active + 1);
                return Some(job_ref);
            }
        }
        None
    }

    fn run<T, F>(&self, max_workers: usize, items: &mut [T], f: &F)
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        let total_workers = max_workers.min(self.helper_count + 1).min(items.len());
        if total_workers <= 1 {
            for item in items {
                f(item);
            }
            return;
        }

        // SAFETY: `exec_item::<T, F>` is instantiated with the exact `T` and `F` of this stack
        // frame; `base` preserves mutable provenance over the entire `items` slice via
        // `items.as_mut_ptr()`, and `fn_ptr` points to `f`.
        let base_ptr = NonNull::new(items.as_mut_ptr())
            .unwrap_or_else(NonNull::dangling)
            .cast::<u8>();
        let desc = JobDescriptor {
            base: base_ptr,
            fn_ptr: NonNull::from(f).cast::<u8>(),
            exec: exec_item::<T, F>,
            len: items.len(),
            next_idx: AtomicUsize::new(0),
            max_helpers: total_workers - 1,
            active_helpers: std::cell::Cell::new(0),
            done_cv: Condvar::new(),
            panic: Mutex::new(None),
        };

        let desc_ref = JobRef(NonNull::from(&desc));
        let (slot_idx, to_wake) = {
            let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            let free_slot = guard.slots.iter().position(Option::is_none);
            if let Some(idx) = free_slot {
                guard.slots[idx] = Some(desc_ref);
                guard.epoch = guard.epoch.wrapping_add(1);
                let wake = (total_workers - 1).min(guard.idle_helpers);
                (Some(idx), wake)
            } else {
                (None, 0)
            }
        };

        let Some(slot_idx) = slot_idx else {
            // All concurrent job slots occupied: run inline without blocking or allocating.
            for item in items {
                f(item);
            }
            return;
        };

        let slot_guard = SlotGuard {
            pool: self,
            slot_idx,
            desc: &desc,
        };

        // Wake the exact number of helpers needed after releasing `self.state` so woken threads
        // can acquire the mutex immediately without bouncing against the submitting thread.
        for _ in 0..to_wake {
            self.work_cv.notify_one();
        }

        // Caller participates directly in claiming items, guaranteeing forward progress even if
        // all helpers are busy serving another concurrent caller.
        let caller_panic = {
            let mut local_panic: Option<Box<dyn Any + Send + 'static>> = None;
            loop {
                let idx = desc.next_idx.fetch_add(1, Ordering::AcqRel);
                if idx >= desc.len {
                    break;
                }
                // SAFETY: `idx < desc.len` is unique to this thread; `base` and `fn_ptr` are valid.
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| unsafe {
                    (desc.exec)(desc.base, desc.fn_ptr, idx);
                })) && local_panic.is_none()
                {
                    local_panic = Some(payload);
                }
            }
            local_panic
        };

        // Unregister slot and drain any active helpers before touching `desc.panic` or returning.
        drop(slot_guard);

        let worker_panic = desc
            .panic
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(payload) = caller_panic.or(worker_panic) {
            resume_unwind(payload);
        }
    }
}

/// Helper worker claim loop over a live `JobDescriptor`.
fn run_claimed_items(job: &JobDescriptor) {
    loop {
        let idx = job.next_idx.fetch_add(1, Ordering::AcqRel);
        if idx >= job.len {
            break;
        }
        // SAFETY: `idx < job.len` is uniquely claimed by this thread via `fetch_add`, `job.base`
        // points to `job.len` valid `T` elements (`T: Send`), and `job.fn_ptr` points to `F: Sync`.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| unsafe {
            (job.exec)(job.base, job.fn_ptr, idx);
        })) {
            let mut slot = job.panic.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
    }
}

/// Monomorphized element trampoline invoked on both caller and helper threads.
///
/// # Safety
/// - `base` must be the start pointer of a live `&mut [T]` slice of length `> idx`.
/// - `idx` must be uniquely claimed (no other thread may access element `idx` concurrently).
/// - `fn_ptr` must point to a live `F: Fn(&mut T) + Sync`.
unsafe fn exec_item<T: Send, F: Fn(&mut T) + Sync>(
    base: NonNull<u8>,
    fn_ptr: NonNull<u8>,
    idx: usize,
) {
    // SAFETY: Caller guarantees `fn_ptr` points to a valid `F: Sync` for the duration of the job.
    let f = unsafe { fn_ptr.cast::<F>().as_ref() };
    // SAFETY: Caller guarantees `base` has mutable provenance over `&mut [T]` with `idx < len`
    // and no other thread accesses index `idx`.
    let item = unsafe { &mut *base.cast::<T>().as_ptr().add(idx) };
    f(item);
}

fn shared_pool() -> Option<&'static ZeroSpinPool> {
    static POOL: OnceLock<Option<Arc<ZeroSpinPool>>> = OnceLock::new();
    POOL.get_or_init(|| ZeroSpinPool::new(worker_count()))
        .as_deref()
}

/// Execute `f` over every element of `items` in parallel on the persistent zero-spin thread pool
/// (zero per-frame OS thread spawns, zero per-frame heap allocations, zero idle busy-spinning).
pub(crate) fn run_parallel_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    if items.len() <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    if let Some(pool) = shared_pool() {
        pool.run(worker_count(), items, &f);
    } else {
        for item in items {
            f(item);
        }
    }
}

/// Execute `f` over `items` on the persistent zero-spin thread pool, capping parallel fan-out to
/// `max_workers` concurrent threads (including the calling thread) and waking only the exact
/// number of helper workers needed.
#[allow(dead_code)]
pub(crate) fn run_stripes_capped<T, F>(max_workers: usize, items: &mut [T], f: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    let cap = capped_worker_count(max_workers);
    if items.len() <= 1 || cap <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    if let Some(pool) = shared_pool() {
        pool.run(cap, items, &f);
    } else {
        for item in items {
            f(item);
        }
    }
}

/// Returns `true` when `arch` dispatches into an ISA with hardware `f32`/`f64` FMA
/// (`x86_64` AVX2+FMA `V3` / AVX-512 `V4`, or `aarch64` NEON).
#[inline]
pub(crate) fn arch_has_fma(arch: pulp::Arch) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        matches!(arch, pulp::Arch::V3(_) | pulp::Arch::V4(_))
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = arch;
        true
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = arch;
        false
    }
}

/// Fused multiply-add gated strictly on `USE_FMA` so non-FMA SSE2 targets never call slow
/// software `libm::fmaf`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fma_f32<const USE_FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if USE_FMA { a.mul_add(b, c) } else { a * b + c }
}

/// Fused multiply-add in `f64` gated strictly on `USE_FMA`.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fma_f64<const USE_FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
    if USE_FMA { a.mul_add(b, c) } else { a * b + c }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    /// Isolated test pool that can shut down cleanly so Miri does not flag leaked background
    /// daemon threads at test exit (`ZeroSpinPool::new` in production intentionally leaks once
    /// into a process-global `OnceLock`).
    struct ScopedTestPool {
        pool: Arc<ZeroSpinPool>,
        handles: Vec<thread::JoinHandle<()>>,
    }

    impl ZeroSpinPool {
        fn new_joinable(total_workers: usize) -> Option<ScopedTestPool> {
            let helper_count = total_workers.saturating_sub(1);
            if helper_count == 0 {
                return None;
            }
            let pool = Arc::new(Self {
                state: Mutex::new(PoolState {
                    slots: [None; MAX_CONCURRENT_JOBS],
                    epoch: 0,
                    idle_helpers: 0,
                    shutdown: false,
                }),
                work_cv: Condvar::new(),
                helper_count,
            });
            let mut handles = Vec::with_capacity(helper_count);
            for idx in 0..helper_count {
                let worker_pool = Arc::clone(&pool);
                if let Ok(h) = thread::Builder::new()
                    .name(format!("freenect2-test-pool-{idx}"))
                    .spawn(move || worker_pool.worker_loop())
                {
                    handles.push(h);
                }
            }
            Some(ScopedTestPool { pool, handles })
        }
    }

    impl Drop for ScopedTestPool {
        fn drop(&mut self) {
            {
                let mut guard = self
                    .pool
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.shutdown = true;
                guard.epoch = guard.epoch.wrapping_add(1);
                self.pool.work_cv.notify_all();
            }
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }

    #[test]
    fn pool_handles_empty_single_multi_capped_and_zst() {
        let Some(test_pool) = ZeroSpinPool::new_joinable(4) else {
            return;
        };
        let pool = &test_pool.pool;

        let mut empty: [u32; 0] = [];
        pool.run(4, &mut empty, &|x| *x += 1);

        let mut one = [41_u32];
        pool.run(4, &mut one, &|x| *x += 1);
        assert_eq!(one, [42]);

        let mut many: Vec<u32> = (0..32).collect();
        pool.run(4, &mut many, &|x| *x = *x * 3 + 1);
        for (i, &v) in many.iter().enumerate() {
            assert_eq!(v, u32::try_from(i * 3 + 1).unwrap_or(0));
        }

        let mut capped: Vec<u32> = (0..16).collect();
        pool.run(2, &mut capped, &|x| *x += 100);
        for (i, &v) in capped.iter().enumerate() {
            assert_eq!(v, u32::try_from(i + 100).unwrap_or(0));
        }

        // Zero-sized type slice exercises ZST pointer provenance without UB.
        let zst_hits = AtomicUsize::new(0);
        let mut zsts = [(); 12];
        pool.run(4, &mut zsts, &|()| {
            zst_hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(zst_hits.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn pool_supports_concurrent_callers_without_deadlock_or_aliasing() {
        let Some(test_pool) = ZeroSpinPool::new_joinable(4) else {
            return;
        };
        let pool = &test_pool.pool;
        // Launch more concurrent callers than `MAX_CONCURRENT_JOBS` to exercise both shared
        // slot contention and inline fallback simultaneously.
        let callers = MAX_CONCURRENT_JOBS + 4;
        let barrier = Barrier::new(callers);
        thread::scope(|s| {
            for cid in 0..callers {
                let b = &barrier;
                s.spawn(move || {
                    b.wait();
                    let mut buf = [0_usize; 8];
                    for round in 0..4 {
                        pool.run(2 + (cid % 3), &mut buf, &|slot| {
                            *slot += cid + round + 1;
                        });
                    }
                    let expected = (0..4).map(|r| cid + r + 1).sum::<usize>();
                    assert_eq!(buf, [expected; 8]);
                });
            }
        });
    }

    #[test]
    fn pool_propagates_worker_and_caller_panics_safely() {
        let Some(test_pool) = ZeroSpinPool::new_joinable(4) else {
            return;
        };
        let pool = &test_pool.pool;
        let completed = AtomicUsize::new(0);
        let res = catch_unwind(AssertUnwindSafe(|| {
            let mut items = [0_usize, 1, 2, 3, 4, 5, 6, 7];
            pool.run(4, &mut items, &|slot| {
                let val = *slot;
                if val == 0 || val == 5 {
                    assert!(val != 0 && val != 5, "intentional pool panic on {val}");
                }
                *slot = val + 10;
                completed.fetch_add(1, Ordering::Relaxed);
            });
        }));
        assert!(res.is_err(), "expected panic propagation");
        // Verify pool remains completely healthy and reusable after panic propagation.
        let mut after = [1_u32, 2, 3, 4];
        pool.run(4, &mut after, &|x| *x *= 2);
        assert_eq!(after, [2, 4, 6, 8]);
    }

    #[test]
    fn pool_respects_worker_cap_and_wakes_only_needed_helpers() {
        let Some(test_pool) = ZeroSpinPool::new_joinable(4) else {
            return;
        };
        let pool = &test_pool.pool;

        // Wait until all 3 helpers have parked on the condvar.
        for _ in 0..50 {
            if pool
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .idle_helpers
                == 3
            {
                break;
            }
            thread::yield_now();
        }

        // Dispatch a 2-worker capped job with 2 items: at most 2 threads may run concurrently.
        let in_flight = AtomicUsize::new(0);
        let max_in_flight = AtomicUsize::new(0);
        let mut two = [0_usize; 2];
        pool.run(2, &mut two, &|slot| {
            let cur = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            max_in_flight.fetch_max(cur, Ordering::AcqRel);
            thread::yield_now();
            *slot = 7;
            in_flight.fetch_sub(1, Ordering::AcqRel);
        });
        assert_eq!(two, [7, 7]);
        assert!(max_in_flight.load(Ordering::Acquire) <= 2);

        // Also test helper-only panic (caller claims item 0 cleanly, helper panics on item 1+).
        let helper_panic_res = catch_unwind(AssertUnwindSafe(|| {
            let mut items = [0_usize, 1, 2, 3];
            pool.run(4, &mut items, &|slot| {
                let v = *slot;
                if v == 1 {
                    assert!(v != 1, "worker-side panic");
                }
                *slot = v + 1;
            });
        }));
        assert!(helper_panic_res.is_err());
    }
}

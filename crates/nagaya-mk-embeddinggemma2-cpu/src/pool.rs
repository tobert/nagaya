//! Persistent worker pool for the EmbeddingGemma 2 CPU kernels (spec 3.2c): `threads` workers named
//! `nagaya-cpu-eg2-<index>` per calling thread. Workers inherit the CPU affinity mask of the thread that starts them
//! (the CPU-group thread inside `nagaya`).

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Spin iterations before parking on the condvar.
const SPINS: u32 = 1 << 14;

/// Type-erased job pointer. `Pool::run` blocks until every worker finishes, so the target outlives every worker read.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn(usize) + Sync));

// SAFETY: `Job` wraps a `&dyn (Fn(usize) + Sync)` kept alive until `Pool::run` returns.
unsafe impl Send for Job {}

struct Shared {
    state: Mutex<(Option<Job>, bool)>,
    wake: Condvar,
    done: Condvar,
    generation: AtomicU64,
    remaining: AtomicUsize,
    panicked: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            state: Mutex::new((None, false)),
            wake: Condvar::new(),
            done: Condvar::new(),
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        let mut pool = Pool {
            shared,
            workers: Vec::with_capacity(threads),
        };
        for i in 0..threads {
            let shared = pool.shared.clone();
            match std::thread::Builder::new()
                .name(format!("nagaya-cpu-eg2-{i}"))
                .spawn(move || work(&shared, i))
            {
                Ok(w) => pool.workers.push(w),
                Err(e) => panic!("cannot start the worker thread nagaya-cpu-eg2-{i}: {e}"),
            }
        }
        pool
    }

    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let s = &*self.shared;
        // SAFETY: only the lifetime is erased; `Pool::run` waits until `remaining == 0` before returning.
        let job = Job(unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) });
        {
            let mut st = s.state.lock().unwrap();
            st.0 = Some(job);
            s.panicked.store(false, Ordering::Relaxed);
            s.remaining.store(self.workers.len(), Ordering::Relaxed);
            s.generation.fetch_add(1, Ordering::Release);
            s.wake.notify_all();
        }
        let mut spins = 0;
        while s.remaining.load(Ordering::Acquire) != 0 {
            if spins < SPINS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut st = s.state.lock().unwrap();
            while s.remaining.load(Ordering::Acquire) != 0 {
                st = s.done.wait(st).unwrap();
            }
        }
        s.state.lock().unwrap().0 = None;
        if s.panicked.load(Ordering::Acquire) {
            panic!("a kernel worker thread panicked; its message is above");
        }
    }
}

fn work(s: &Shared, index: usize) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0;
        while s.generation.load(Ordering::Acquire) == seen && spins < SPINS {
            spins += 1;
            std::hint::spin_loop();
        }
        let job = {
            let mut st = s.state.lock().unwrap();
            while s.generation.load(Ordering::Acquire) == seen && !st.1 {
                st = s.wake.wait(st).unwrap();
            }
            if st.1 {
                return;
            }
            seen = s.generation.load(Ordering::Acquire);
            st.0.expect("a new generation has a job")
        };
        // SAFETY: job lives until `remaining` reaches zero below.
        let f = unsafe { &*job.0 };
        if catch_unwind(AssertUnwindSafe(|| f(index))).is_err() {
            s.panicked.store(true, Ordering::Release);
        }
        if s.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _st = s.state.lock().unwrap();
            s.done.notify_all();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().1 = true;
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

thread_local! {
    static POOL: RefCell<Option<Pool>> = const { RefCell::new(None) };
}

/// Runs `f(i)` for each `i` in `0..threads` on this thread's persistent worker pool.
pub fn run(threads: usize, f: &(dyn Fn(usize) + Sync)) {
    with(threads, |p| p.run(f));
}

/// Starts `threads` persistent workers on this thread so the first call avoids thread spawn latency.
pub fn start(threads: usize) {
    with(threads, |_| {});
}

fn with(threads: usize, f: impl FnOnce(&Pool)) {
    POOL.with(|p| {
        let mut p = p
            .try_borrow_mut()
            .expect("a kernel job started a kernel: the workers of a thread run one job at a time");
        if p.as_ref().is_none_or(|p| p.workers.len() != threads) {
            *p = None;
            *p = Some(Pool::new(threads));
        }
        f(p.as_ref().unwrap());
    });
}

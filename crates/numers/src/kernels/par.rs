//! Threads for long loops. The results are those of one thread, to the bit.

use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{OnceLock, PoisonError, RwLock};

use crate::err_state::FpFlags;

/// The pool: `NUMERS_NUM_THREADS` threads, or one per logical processor. None for one thread, and
/// in a child process after `fork`, which has none of the threads of its parent.
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<(rayon::ThreadPool, u32)>> = OnceLock::new();
    let (pool, pid) = POOL
        .get_or_init(|| {
            // Elsewhere the floating point errors of other threads could not be collected.
            if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
                return None;
            }
            let n = match std::env::var("NUMERS_NUM_THREADS") {
                Ok(n) => n.trim().parse().ok()?,
                Err(_) => std::thread::available_parallelism().map_or(1, |n| n.get()),
            };
            if n < 2 {
                return None;
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("numers-{i}"))
                .build()
                .ok()?;
            Some((pool, std::process::id()))
        })
        .as_ref()?;
    (*pid == std::process::id()).then_some(pool)
}

/// The floating point errors this thread has raised, which it forgets: the low bits of MXCSR on
/// x86-64 and of FPSR on ARM, where the C library's `fetestexcept` finds them too.
#[inline]
fn take_errors() -> u32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only the sticky error bits of this thread's MXCSR change.
    unsafe {
        let mut csr = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        let clear = csr & !0x3f;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &clear, options(nostack, preserves_flags));
        csr & 0x3f
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: only the sticky error bits of this thread's FPSR change.
    unsafe {
        let fpsr: u64;
        std::arch::asm!("mrs {}, fpsr", out(reg) fpsr, options(nostack, preserves_flags));
        std::arch::asm!("msr fpsr, {}", in(reg) fpsr & !0x9f, options(nostack, preserves_flags));
        (fpsr & 0x9f) as u32
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    0
}

/// Raises errors that [`take_errors`] gave, in this thread.
#[inline]
fn raise(errors: u32) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only sets sticky error bits.
    unsafe {
        let mut csr = 0u32;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack, preserves_flags));
        let set = csr | errors;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &set, options(nostack, preserves_flags));
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: only sets sticky error bits.
    unsafe {
        let fpsr: u64;
        std::arch::asm!("mrs {}, fpsr", out(reg) fpsr, options(nostack, preserves_flags));
        let set = fpsr | errors as u64;
        std::arch::asm!("msr fpsr, {}", in(reg) set, options(nostack, preserves_flags));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = errors;
}

/// `f()`, and the overflow and invalid errors its arithmetic raised on any thread of the pool.
pub(crate) fn errors_of<R>(f: impl FnOnce() -> R) -> (R, FpFlags) {
    let before = take_errors();
    let out = black_box(f());
    let errors = take_errors();
    raise(before | errors);
    // Invalid is bit 0 of MXCSR and of FPSR; overflow is bit 3 of the one and bit 2 of the other.
    let over = if cfg!(target_arch = "aarch64") {
        0x04
    } else {
        0x08
    };
    let mut flags = FpFlags::NONE;
    if errors & 0x01 != 0 {
        flags.insert(FpFlags::INVALID);
    }
    if errors & over != 0 {
        flags.insert(FpFlags::OVER);
    }
    (out, flags)
}

/// Runs a job on a pool thread and returns the errors it raised. Those the thread already held
/// belong to a [`faer`] call under way, which collects them later: they stay.
#[inline]
fn errors_apart<R>(f: impl FnOnce() -> R) -> (R, u32) {
    let before = take_errors();
    let out = f();
    let errors = take_errors();
    raise(before);
    (out, errors)
}

/// Lets a value cross threads that the compiler cannot see are safe to cross.
pub(crate) struct Shared<T>(pub(crate) T);
// SAFETY: see the callers.
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> {
    // A method, so that closures take the whole `Shared` and not its field.
    fn get(&self) -> &T {
        &self.0
    }
}

/// Calls `run(from, to)` for pieces of `0..n` that cover it, of at least `grain` each, on
/// several threads when there is more than one piece. Errors they raise are raised here.
///
/// # Safety
/// `run` may be called from several threads at once, for different pieces.
pub(crate) unsafe fn pieces(n: usize, grain: usize, run: impl Fn(usize, usize)) {
    // The cheap test first: `pool()` costs a system call.
    let pool = match (n >= 2 * grain).then(pool).flatten() {
        Some(pool) => pool,
        None => return run(0, n),
    };
    let count = (n / grain).min(pool.current_num_threads());
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    let run = Shared(&run);
    pool.scope(|s| {
        for i in 0..count {
            let (run, errors) = (&run, &errors);
            s.spawn(move |_| {
                let job = || (run.get())(n * i / count, n * (i + 1) / count);
                errors.fetch_or(errors_apart(job).1, Ordering::Relaxed);
            });
        }
    });
    raise(mine | errors.into_inner());
}

/// `f(from, to)` for pieces of `0..n` cut as [`pieces`] cuts them, on several threads when there
/// is more than one piece, and their results in the order of the pieces. Errors they raise are
/// raised here.
pub(crate) fn map_pieces<R: Send>(
    n: usize,
    grain: usize,
    f: impl Fn(usize, usize) -> R + Sync,
) -> Vec<R> {
    let pool = match (n >= 2 * grain).then(pool).flatten() {
        Some(pool) => pool,
        None => return vec![f(0, n)],
    };
    let count = (n / grain).min(pool.current_num_threads());
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    let mut out: Vec<Option<R>> = (0..count).map(|_| None).collect();
    pool.scope(|s| {
        for (i, slot) in out.iter_mut().enumerate() {
            let (f, errors) = (&f, &errors);
            s.spawn(move |_| {
                let (r, raised) = errors_apart(|| f(n * i / count, n * (i + 1) / count));
                *slot = Some(r);
                errors.fetch_or(raised, Ordering::Relaxed);
            });
        }
    });
    raise(mine | errors.into_inner());
    out.into_iter()
        .map(|r| r.expect("every piece ran"))
        .collect()
}

/// `f(first, part)` for consecutive parts of `data`, each a whole number of `unit`s and starting
/// at unit `first`, on threads when `threads` and there are at least `2 * grain` units.
pub(crate) fn chunks<T: Send>(
    data: &mut [T],
    unit: usize,
    grain: usize,
    threads: bool,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let n = data.len() / unit;
    let pool = match (threads && n >= 2 * grain).then(pool).flatten() {
        Some(pool) => pool,
        None => return f(0, data),
    };
    let count = (n / grain).min(pool.current_num_threads());
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    pool.scope(|s| {
        let mut rest = data;
        for i in 0..count {
            let (from, to) = (n * i / count, n * (i + 1) / count);
            let (part, tail) = std::mem::take(&mut rest).split_at_mut((to - from) * unit);
            rest = tail;
            let (f, errors) = (&f, &errors);
            s.spawn(move |_| {
                errors.fetch_or(errors_apart(|| f(from, part)).1, Ordering::Relaxed);
            });
        }
    });
    raise(mine | errors.into_inner());
}

/// `f(i, part)` for the consecutive parts of `data` that `sizes` give, which add up to its
/// length, each on a thread of its own when there are several.
pub(crate) fn parts<T: Send>(data: &mut [T], sizes: &[usize], f: impl Fn(usize, &mut [T]) + Sync) {
    let pool = match (sizes.len() > 1).then(pool).flatten() {
        Some(pool) => pool,
        _ => {
            let mut rest = data;
            for (i, &n) in sizes.iter().enumerate() {
                let (part, tail) = std::mem::take(&mut rest).split_at_mut(n);
                rest = tail;
                f(i, part);
            }
            return;
        }
    };
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    pool.scope(|s| {
        let mut rest = data;
        for (i, &n) in sizes.iter().enumerate() {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            let (f, errors) = (&f, &errors);
            s.spawn(move |_| {
                errors.fetch_or(errors_apart(|| f(i, part)).1, Ordering::Relaxed);
            });
        }
    });
    raise(mine | errors.into_inner());
}

/// `f(i, item)` for every item, each on a thread of the pool when there are several, and their
/// results in the order of the items.
pub(crate) fn each<T: Send, R: Send>(items: Vec<T>, f: impl Fn(usize, T) -> R + Sync) -> Vec<R> {
    let pool = match (items.len() > 1).then(pool).flatten() {
        Some(pool) => pool,
        None => {
            return items
                .into_iter()
                .enumerate()
                .map(|(i, x)| f(i, x))
                .collect();
        }
    };
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    let mut out: Vec<Option<R>> = items.iter().map(|_| None).collect();
    pool.scope(|s| {
        for ((i, x), slot) in items.into_iter().enumerate().zip(&mut out) {
            let (f, errors) = (&f, &errors);
            s.spawn(move |_| {
                let (r, raised) = errors_apart(|| f(i, x));
                *slot = Some(r);
                errors.fetch_or(raised, Ordering::Relaxed);
            });
        }
    });
    raise(mine | errors.into_inner());
    out.into_iter()
        .map(|r| r.expect("every item ran"))
        .collect()
}

/// Multiplications in a matrix product from which threads pay off: some 810 x 810 x 810. Below,
/// waking every thread of the pool (see `faer`) can cost a time slice of the system's scheduler
/// on a busy machine, more than the work saves, the more so with NumPy's BLAS threads beside,
/// which wait awake after each call: measured on 4 cores with NumPy called in between, threads
/// made 256 to 700 slower and 1000 two to three times faster.
// ponytail: the broadcast in `faer` sets this floor; collect the errors without it to go lower.
pub(crate) const GEMM_THREADS: usize = 1 << 29;

/// `f()` on the pool, with faer's parallelism set to it, or on one thread where there is none
/// or the work is too small to share. Errors raised on any thread of the pool meanwhile are
/// raised here.
pub(crate) fn faer<R: Send>(threads: bool, f: impl FnOnce() -> R + Send) -> R {
    faer_on(threads, f)
}

fn faer_on<R: Send>(threads: bool, f: impl FnOnce() -> R + Send) -> R {
    let Some(pool) = pool() else {
        // Not faer's own default: that would start rayon's global pool.
        faer::set_global_parallelism(faer::Par::Seq);
        return f();
    };
    if pool.current_thread_index().is_some() || IN_FAER.get() {
        return f(); // inside an outer call, which has set faer up and collects the errors
    }
    let _inside = Inside::new();
    if !threads {
        // Shared: every holder sets the same value.
        let _one = FAER.read().unwrap_or_else(PoisonError::into_inner);
        faer::set_global_parallelism(faer::Par::Seq);
        return f();
    }
    let _alone = FAER.write().unwrap_or_else(PoisonError::into_inner);
    faer::set_global_parallelism(faer::Par::rayon(pool.current_num_threads()));
    let mine = take_errors();
    let r = pool.install(move || {
        take_errors();
        let r = black_box(f());
        (r, take_errors())
    });
    let others = pool
        .broadcast(|_| take_errors())
        .into_iter()
        .fold(0, |a, b| a | b);
    let (r, errors) = r;
    raise(mine | errors | others);
    r
}

/// faer's parallelism is one setting for the whole process. A call holds this from setting it
/// until it is done: shared by calls on one thread, alone by a call on the pool.
static FAER: RwLock<()> = RwLock::new(());

thread_local! {
    /// Whether this thread holds [`FAER`], which it must not take twice.
    static IN_FAER: Cell<bool> = const { Cell::new(false) };
}

struct Inside;

impl Inside {
    fn new() -> Self {
        IN_FAER.set(true);
        Inside
    }
}

impl Drop for Inside {
    fn drop(&mut self) {
        IN_FAER.set(false);
    }
}

#[cfg(test)]
mod tests {
    /// Errors raised on other threads reach this one; the work is all done.
    #[test]
    fn errors_come_back() {
        let n = 1 << 20;
        let out: Vec<_> = (0..n)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect();
        super::take_errors();
        // SAFETY: atomics.
        unsafe {
            super::pieces(n, 1000, |from, to| {
                for x in &out[from..to] {
                    x.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if to == n {
                    std::hint::black_box(std::hint::black_box(1e308f64) * 10.0); // overflow
                }
            })
        };
        assert!(
            out.iter()
                .all(|x| x.load(std::sync::atomic::Ordering::Relaxed) == 1)
        );
        let errors = super::take_errors();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(errors & 0x08, 0x08);
        #[cfg(target_arch = "aarch64")]
        assert_eq!(errors & 0x04, 0x04);
        let _ = errors;
    }

    /// A job on a pool thread must not clear the bits a `faer` call left on it.
    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn a_job_keeps_the_errors_of_its_thread() {
        let over = if cfg!(target_arch = "aarch64") {
            0x04
        } else {
            0x08
        };
        super::take_errors();
        super::raise(over);
        let ((), raised) = super::errors_apart(|| ());
        assert_eq!(raised, 0);
        assert_eq!(super::take_errors() & over, over);
    }
}

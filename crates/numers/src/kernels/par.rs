//! Threads for long loops. The results are those of one thread, to the bit.

use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError, TryLockError};

use crate::err_state::FpFlags;

/// The pool: `NUMERS_NUM_THREADS` threads, or one per logical processor. None for one thread, and
/// in a child process after `fork`, which has none of the threads of its parent.
fn pool() -> Option<&'static rayon::ThreadPool> {
    pool_and_cores().map(|(pool, _)| pool)
}

/// The pool, and how many of its threads can have a core to themselves: all of them where
/// `NUMERS_NUM_THREADS` gave their number.
fn pool_and_cores() -> Option<(&'static rayon::ThreadPool, usize)> {
    static POOL: OnceLock<Option<(rayon::ThreadPool, usize, u32)>> = OnceLock::new();
    let (pool, cores, pid) = POOL
        .get_or_init(|| {
            // Elsewhere the floating point errors of other threads could not be collected.
            if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
                return None;
            }
            let (n, cores) = match std::env::var("NUMERS_NUM_THREADS") {
                Ok(n) => n.trim().parse().map(|n: usize| (n, n)).ok()?,
                Err(_) => {
                    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
                    (n, super::cores::physical(n))
                }
            };
            if n < 2 {
                return None;
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("numers-{i}"))
                .build()
                .ok()?;
            Some((pool, cores, std::process::id()))
        })
        .as_ref()?;
    (*pid == std::process::id()).then_some((pool, *cores))
}

thread_local! {
    /// Whether a [`OnCores`] of this thread is alive.
    static ON_CORES: Cell<bool> = const { Cell::new(false) };
}

/// While it lives, the loops that its thread shares take one thread for each core.
///
/// The two threads of a core share its arithmetic units and its caches. A loop that waits for
/// memory or for one result to make the next leaves them idle at times, and gains from the second
/// thread; a product of matrices keeps them busy, and is slower with it.
pub(crate) struct OnCores(bool);

impl OnCores {
    #[must_use]
    pub(crate) fn only() -> OnCores {
        OnCores(ON_CORES.replace(true))
    }
}

impl Drop for OnCores {
    fn drop(&mut self) {
        ON_CORES.set(self.0);
    }
}

/// The pool, and the number of its threads that a job of this thread may take now.
fn pool_and_threads() -> Option<(&'static rayon::ThreadPool, usize)> {
    let (pool, cores) = pool_and_cores()?;
    let n = pool.current_num_threads();
    Some((pool, if ON_CORES.get() { cores.min(n) } else { n }))
}

/// Runs `f` on numers' pool of threads and returns its result, so that a library with parallel
/// work of its own does not start a second pool: rayon's `join`, `scope` and parallel iterators
/// inside `f` share numers' threads (`NUMERS_NUM_THREADS` of them). Where there is no pool (one
/// thread, or a child process after `fork`), `f` runs on the calling thread.
///
/// Thread-local state is that of the thread that runs `f`: set an [`ErrState`](crate::ErrState),
/// print options or [`capture_events`](crate::capture_events) inside `f`, not around this call.
/// As with any rayon pool, `f` should not wait for other threads. Matrix products and
/// decompositions of [`linalg`](crate::linalg) called inside `f` take one thread each.
///
/// ```
/// let (a, b) = numers::threads::install(|| rayon::join(|| 6 * 7, || "done"));
/// assert_eq!((a, b), (42, "done"));
/// ```
pub fn install<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match pool() {
        Some(pool) => pool.install(f),
        None => f(),
    }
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
    let count = match threads_for(n, grain) {
        Some(count) => count,
        None => return run(0, n),
    };
    let run = Shared(&run);
    spread(count, &|i| (run.get())(n * i / count, n * (i + 1) / count));
}

/// `f(from, to)` for pieces of `0..n` cut as [`pieces`] cuts them, on several threads when there
/// is more than one piece, and their results in the order of the pieces. Errors they raise are
/// raised here.
pub(crate) fn map_pieces<R: Send>(
    n: usize,
    grain: usize,
    f: impl Fn(usize, usize) -> R + Sync,
) -> Vec<R> {
    let count = match threads_for(n, grain) {
        Some(count) => count,
        None => return vec![f(0, n)],
    };
    let mut out: Vec<Option<R>> = (0..count).map(|_| None).collect();
    let slots = Shared(out.as_mut_ptr());
    // SAFETY: each index is run once, and writes its own slot.
    spread(count, &|i| unsafe {
        *slots.get().add(i) = Some(f(n * i / count, n * (i + 1) / count));
    });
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
    let count = match threads.then(|| threads_for(n, grain)).flatten() {
        Some(count) => count,
        None => return f(0, data),
    };
    let (base, len) = (Shared(data.as_mut_ptr()), data.len());
    spread(count, &|i| {
        let (from, to) = (n * i / count, n * (i + 1) / count);
        let end = if i + 1 == count { len } else { to * unit };
        // SAFETY: the parts do not overlap, and each index is run once.
        let part = unsafe {
            std::slice::from_raw_parts_mut(base.get().add(from * unit), end - from * unit)
        };
        f(from, part);
    });
}

/// `f(i, part)` for the consecutive parts of `data` that `sizes` give, which add up to its
/// length, each on a thread of its own when there are several.
pub(crate) fn parts<T: Send>(data: &mut [T], sizes: &[usize], f: impl Fn(usize, &mut [T]) + Sync) {
    if sizes.len() < 2 || pool().is_none() {
        let mut rest = data;
        for (i, &n) in sizes.iter().enumerate() {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(n);
            rest = tail;
            f(i, part);
        }
        return;
    }
    let starts: Vec<usize> = sizes
        .iter()
        .scan(0, |at, &n| {
            *at += n;
            Some(*at - n)
        })
        .collect();
    assert!(starts.last().map_or(0, |s| s + sizes[sizes.len() - 1]) <= data.len());
    let base = Shared(data.as_mut_ptr());
    spread(sizes.len(), &|i| {
        // SAFETY: the parts do not overlap and lie in `data`; each index is run once.
        let part = unsafe { std::slice::from_raw_parts_mut(base.get().add(starts[i]), sizes[i]) };
        f(i, part);
    });
}

/// `f(i, item)` for every item, each on a thread of the pool when there are several, and their
/// results in the order of the items.
pub(crate) fn each<T: Send, R: Send>(items: Vec<T>, f: impl Fn(usize, T) -> R + Sync) -> Vec<R> {
    if items.len() < 2 || pool().is_none() {
        return items
            .into_iter()
            .enumerate()
            .map(|(i, x)| f(i, x))
            .collect();
    }
    let count = items.len();
    let mut items: Vec<Option<T>> = items.into_iter().map(Some).collect();
    let mut out: Vec<Option<R>> = (0..count).map(|_| None).collect();
    let (ins, slots) = (Shared(items.as_mut_ptr()), Shared(out.as_mut_ptr()));
    // SAFETY: each index is run once, and takes its own item and writes its own slot.
    spread(count, &|i| unsafe {
        let x = (*ins.get().add(i)).take().expect("every item once");
        *slots.get().add(i) = Some(f(i, x));
    });
    out.into_iter()
        .map(|r| r.expect("every item ran"))
        .collect()
}

/// How many pieces of at least `grain` to cut `0..n` into, one for each thread at most; None
/// for one, which runs on the caller's thread.
#[inline]
fn threads_for(n: usize, grain: usize) -> Option<usize> {
    // The cheap test first: `pool()` costs a system call.
    let (_, cores) = (n >= 2 * grain).then(pool_and_cores).flatten()?;
    let (_, threads) = pool_and_threads()?;
    let count = match n / grain.max(1) {
        // Too few for every thread: more pieces than cores would leave two of them on one core,
        // and the others waiting for those.
        few if few < threads => few.min(cores),
        _ => threads,
    };
    (count > 1).then_some(count)
}

/// The number of pieces that [`threads_for`] cuts `0..n` into: 1 for one thread.
#[inline]
pub(crate) fn count_for(n: usize, grain: usize) -> usize {
    threads_for(n, grain).unwrap_or(1)
}

/// Multiplications of a matrix product for each thread, at least: some 60 x 60 x 60 in all.
/// The threads of the team, which are still awake after a loop or a product shortly before, start
/// within 2 microseconds, and one that sleeps costs nothing, as its piece is done by another.
pub(crate) const GEMM_GRAIN: usize = 1 << 17;

/// `job(i)` for every `i < count`, shared among the threads, with the errors they raise raised
/// here and a panic of any of them resumed here once all have finished.
fn spread(count: usize, job: &(dyn Fn(usize) + Sync)) {
    if team::IN_TEAM.get() {
        // Inside a piece already: the other threads are busy.
        return (0..count).for_each(job);
    }
    let mine = take_errors();
    let errors = AtomicU32::new(0);
    let failed: std::sync::Mutex<Option<Box<dyn std::any::Any + Send>>> = Default::default();
    let piece = |i: usize| {
        let (done, raised) =
            errors_apart(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(i))));
        if let Err(e) = done {
            failed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert(e);
        }
        errors.fetch_or(raised, Ordering::Relaxed);
    };
    match team::get() {
        Some((team, _turn)) => {
            let threads = pool_and_threads().map_or(1, |(_, threads)| threads);
            team.run(count, threads, &piece);
        }
        None => {
            let pool = pool().expect("a pool, as `threads_for` found");
            pool.scope(|s| {
                for i in 0..count {
                    let piece = &piece;
                    s.spawn(move |_| piece(i));
                }
            });
        }
    }
    raise(mine | errors.into_inner());
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        std::panic::resume_unwind(e);
    }
}

/// Threads that wait awake for a while after each job, as OpenBLAS's do, and the caller, which
/// takes pieces too: waking a sleeping thread costs tens of microseconds, and on a virtual
/// machine up to a hundred, more than a loop over 100 000 elements takes. Pieces are taken in
/// turn by whichever thread is free, so a thread that is still waking costs nothing.
mod team {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use std::thread::Thread;
    use std::time::{Duration, Instant};

    /// How long a thread waits awake for the next job before it sleeps.
    const AWAKE: Duration = Duration::from_millis(1);

    /// The low half of [`Team::next`] once a job is over: more than any count.
    const CLOSED: u64 = u32::MAX as u64;

    thread_local! {
        /// Whether this thread is running pieces of a job.
        pub(super) static IN_TEAM: Cell<bool> = const { Cell::new(false) };
    }

    type Job<'a> = &'a (dyn Fn(usize) + Sync + 'a);

    pub(super) struct Team {
        /// Callers take turns; one that finds the team busy uses rayon's pool.
        lock: Mutex<()>,
        /// The number of the current job: odd while it is being set up.
        generation: AtomicU64,
        /// The current job, the address of a [`Job`] on its caller's stack, and its number of
        /// pieces.
        job: AtomicUsize,
        count: AtomicUsize,
        /// How many threads may take pieces of it: the caller and the first ones of the team.
        limit: AtomicUsize,
        /// The job's number in the high half, and the next piece to take in the low half.
        next: AtomicU64,
        /// Pieces finished.
        done: AtomicUsize,
        /// Whether each thread sleeps, and the threads, to wake them.
        asleep: Vec<AtomicBool>,
        threads: OnceLock<Vec<Thread>>,
    }

    /// The team, with one thread fewer than the pool: the caller is the last. None where there
    /// is no pool, in a child process after `fork`, and while another caller has it.
    pub(super) fn get() -> Option<(&'static Team, MutexGuard<'static, ()>)> {
        let team = team()?;
        Some((team, team.lock.try_lock().ok()?))
    }

    fn team() -> Option<&'static Team> {
        static TEAM: OnceLock<Option<(&'static Team, u32)>> = OnceLock::new();
        let (team, pid) = TEAM
            .get_or_init(|| {
                let n = super::pool()?.current_num_threads();
                let team: &'static Team = Box::leak(Box::new(Team {
                    lock: Mutex::new(()),
                    generation: AtomicU64::new(0),
                    job: AtomicUsize::new(0),
                    count: AtomicUsize::new(0),
                    limit: AtomicUsize::new(0),
                    next: AtomicU64::new(CLOSED),
                    done: AtomicUsize::new(0),
                    asleep: (1..n).map(|_| AtomicBool::new(false)).collect(),
                    threads: OnceLock::new(),
                }));
                let mut threads = Vec::new();
                for i in 1..n {
                    let handle = std::thread::Builder::new()
                        .name(format!("numers-team-{i}"))
                        .spawn(move || work(team, i - 1))
                        .ok()?;
                    threads.push(handle.thread().clone());
                }
                team.threads.set(threads).ok()?;
                Some((team, std::process::id()))
            })
            .as_ref()?;
        (*pid == std::process::id()).then_some(*team)
    }

    /// Takes a piece of job `generation` that is left, piece `me` first: thread `me` of the
    /// team (the caller is 0) takes the same part of the data each time it is free to, which
    /// its cache may still hold. Up to 32 pieces, the low half of [`Team::next`] holds a bit for
    /// each piece taken; beyond, the number of pieces taken.
    fn take(team: &Team, generation: u64, count: usize, me: usize) -> Option<usize> {
        let mut next = team.next.load(Acquire);
        loop {
            if next >> 32 != generation & 0xffff_ffff {
                return None;
            }
            let low = next & CLOSED;
            let (i, then) = if count <= 32 {
                let free = !low & ((1 << count) - 1);
                if free == 0 {
                    return None;
                }
                let i = if free >> me & 1 == 1 {
                    me
                } else {
                    free.trailing_zeros() as usize
                };
                (i, next | 1 << i)
            } else if (low as usize) < count {
                (low as usize, next + 1)
            } else {
                return None;
            };
            match team.next.compare_exchange_weak(next, then, AcqRel, Acquire) {
                Ok(_) => return Some(i),
                Err(now) => next = now,
            }
        }
    }

    fn work(team: &'static Team, me: usize) {
        IN_TEAM.set(true);
        let mut seen = 0;
        let mut awake = AWAKE;
        loop {
            let generation = wait(team, me, seen, awake);
            seen = generation;
            if me + 1 >= team.limit.load(Acquire) {
                // Asleep at once: awake, it would take time from the thread on its core.
                awake = Duration::ZERO;
                continue;
            }
            awake = AWAKE;
            let count = team.count.load(Acquire);
            let job = team.job.load(Acquire);
            while let Some(i) = take(team, generation, count, me + 1) {
                // SAFETY: a piece of job `generation` was taken, so `job` and `count` are that
                // job's (they are set after the one before is closed, and read after it), and
                // its caller waits for the piece to finish before it returns.
                let job = unsafe { *(job as *const Job) };
                job(i);
                team.done.fetch_add(1, Release);
            }
        }
    }

    /// Waits for a job other than `seen`: awake for the time `awake`, then asleep.
    fn wait(team: &Team, me: usize, seen: u64, awake: Duration) -> u64 {
        let ready = || {
            let g = team.generation.load(Acquire);
            (g != seen && g.is_multiple_of(2)).then_some(g)
        };
        let start = Instant::now();
        loop {
            for _ in 0..64 {
                if let Some(g) = ready() {
                    return g;
                }
                std::hint::spin_loop();
            }
            if start.elapsed() > awake {
                break;
            }
        }
        let asleep = &team.asleep[me];
        loop {
            asleep.store(true, SeqCst);
            if let Some(g) = ready() {
                asleep.store(false, Relaxed);
                return g;
            }
            std::thread::park();
        }
    }

    impl Team {
        pub(super) fn run(&self, count: usize, limit: usize, piece: &(dyn Fn(usize) + Sync)) {
            let generation = self.generation.load(Relaxed) + 2;
            // Read by the threads only for the pieces they take, which this call waits for.
            let job: Job = piece;
            self.generation.store(generation - 1, SeqCst);
            self.job.store(&raw const job as usize, Release);
            self.count.store(count, Release);
            self.limit.store(limit, Release);
            self.done.store(0, Relaxed);
            self.next.store((generation & 0xffff_ffff) << 32, Release);
            self.generation.store(generation, SeqCst);
            let threads = self.threads.get().map_or(&[][..], Vec::as_slice);
            for (thread, asleep) in threads.iter().zip(&self.asleep).take(count.min(limit) - 1) {
                if asleep.swap(false, SeqCst) {
                    thread.unpark();
                }
            }
            IN_TEAM.set(true);
            let mut mine = 0;
            while let Some(i) = take(self, generation, count, 0) {
                piece(i);
                mine += 1;
            }
            IN_TEAM.set(false);
            while self.done.load(Acquire) + mine < count {
                std::hint::spin_loop();
            }
            self.next
                .store((generation & 0xffff_ffff) << 32 | CLOSED, Release);
        }
    }
}

/// `f(par)`, with `par` numers' pool for faer to use, or one thread where there is none, the work
/// is too small to share or the caller is itself on one of numers' threads. With a pool, `f` runs on it, and
/// errors raised on any of its threads meanwhile are raised here. faer's own process-wide setting
/// is neither read nor changed.
pub(crate) fn faer<R: Send>(threads: bool, f: impl FnOnce(faer::Par) -> R + Send) -> R {
    // On a pool thread (inside `install`), and in a piece of a loop (whose caller may be a pool
    // thread that spins until the piece is done), one thread: waiting for `FAER` or for the pool
    // there could deadlock, and the errors stay on this thread.
    // One for each core: faer's work is products of matrices.
    let _cores = OnCores::only();
    let Some((pool, threads)) =
        threads
            .then(pool_and_threads)
            .flatten()
            .filter(|&(pool, threads)| {
                threads > 1 && pool.current_thread_index().is_none() && !team::IN_TEAM.get()
            })
    else {
        return f(faer::Par::Seq);
    };
    let par = faer::Par::rayon(threads);
    // One call at a time: the threads of two would take each other's errors. A rayon worker does
    // not wait for its turn: while it waits for numers' pool it runs other jobs of its own, and one
    // of those may come here while the same thread holds the lock.
    let _alone = if rayon::current_thread_index().is_some() {
        match FAER.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return f(faer::Par::Seq),
        }
    } else {
        FAER.lock().unwrap_or_else(PoisonError::into_inner)
    };
    let mine = take_errors();
    // Code run by `install` may have left errors on the threads, which are not this call's.
    // ponytail: such code running during this call still adds to its errors.
    pool.broadcast(|_| take_errors());
    let r = pool.install(move || {
        take_errors();
        let r = black_box(f(par));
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

/// Held by the call of [`faer`] that is on the pool.
static FAER: Mutex<()> = Mutex::new(());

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

    /// A job with a limit is done whole, by no more threads than that.
    #[test]
    fn a_job_takes_no_more_threads_than_its_limit() {
        let Some((team, _turn)) = super::team::get() else {
            return;
        };
        let threads = std::sync::Mutex::new(std::collections::HashSet::new());
        for limit in [1, 2] {
            threads.lock().unwrap().clear();
            let done: Vec<_> = (0..100)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect();
            team.run(done.len(), limit, &|i| {
                std::thread::sleep(std::time::Duration::from_micros(50));
                threads.lock().unwrap().insert(std::thread::current().id());
                done[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            });
            assert!(done.into_iter().all(|x| x.into_inner() == 1));
            assert!(threads.lock().unwrap().len() <= limit);
        }
    }

    /// The limit ends with the scope that set it, and holds for the calls inside.
    #[test]
    fn heavy_work_takes_a_thread_for_each_core() {
        let threads = || super::pool_and_threads().map(|(_, threads)| threads);
        let all = threads();
        {
            let _outer = super::OnCores::only();
            let cores = threads();
            assert!(cores <= all);
            drop(super::OnCores::only());
            assert_eq!(threads(), cores);
        }
        assert_eq!(threads(), all);
    }

    /// A rayon worker that waits for numers' pool runs other jobs of its own pool meanwhile; one
    /// of those calling `faer` too must not wait for the lock that its own thread holds.
    #[test]
    fn faer_from_the_workers_of_another_pool_does_not_deadlock() {
        use rayon::prelude::*;
        let other = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let nap = || std::thread::sleep(std::time::Duration::from_millis(1));
        other.install(|| {
            (0..64)
                .into_par_iter()
                .for_each(|_| super::faer(true, |_| nap()));
        });
    }

    /// Waiting for the pool from one of these threads could deadlock.
    #[test]
    fn faer_takes_one_thread_on_numers_threads() {
        let one = || super::faer(true, |par| matches!(par, faer::Par::Seq));
        assert!(super::install(one));
        // SAFETY: the closure shares nothing.
        unsafe { super::pieces(2, 1, |_, _| assert!(one())) };
    }

    /// Errors that `install`ed code left on the threads are not a later `faer` call's.
    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn installed_code_leaves_no_errors_to_faer() {
        super::install(|| rayon::broadcast(|_| super::raise(0x01)));
        super::take_errors();
        super::faer(true, |_| ());
        assert_eq!(super::take_errors() & 0x01, 0);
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

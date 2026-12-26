//! Memory that arrays share: aligned, counted, and never reachable outside its bounds.
//!
//! The bytes are only ever touched through raw pointers, never through references, so many
//! arrays may read and write the same storage without breaking Rust's rules on aliasing. As in
//! NumPy, writing the same bytes from two threads at once is the caller's mistake: every way to
//! write through a shared storage is `unsafe` and says so.

use std::alloc::{self, Layout};
use std::any::Any;
use std::cell::RefCell;
use std::fmt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use memmap2::MmapRaw;

use crate::array::Array;
use crate::error::Result;
use crate::memory::out_of_memory;
use crate::structured::Field;
use crate::vstring::Heap;

/// Alignment of the storage that numers allocates: a cache line, enough for every SIMD load.
pub const ALIGN: usize = 64;

/// Bytes from which zeroed storage comes from `calloc` (see [`Storage::calloc`]).
#[cfg(all(unix, not(miri)))]
const CALLOC: usize = 1 << 16;

/// Asks Linux for huge pages under a fresh allocation of `len` bytes at `ptr`, as NumPy does from
/// 4 MiB: the first write to each page of 4 KiB costs a trip to the kernel, which for a simple
/// loop over new memory is more than the loop itself. Only a hint: a system without huge pages,
/// or told not to use them, ignores it.
pub(crate) fn advise_huge(ptr: *mut u8, len: usize) {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        const FROM: usize = 1 << 22;
        const PAGE: usize = 1 << 12;
        const MADV_HUGEPAGE: std::ffi::c_int = 14;
        // SAFETY: the signature of madvise in Linux's C libraries, where size_t is usize.
        unsafe extern "C" {
            fn madvise(
                addr: *mut std::ffi::c_void,
                len: usize,
                advice: std::ffi::c_int,
            ) -> std::ffi::c_int;
        }
        if len >= FROM {
            let skip = ptr.addr().wrapping_neg() % PAGE;
            // SAFETY: the range lies in the allocation of `len` bytes at `ptr`, and the advice
            // changes neither its contents nor what may be done with it. An error is no matter.
            unsafe { madvise(ptr.wrapping_add(skip).cast(), len - skip, MADV_HUGEPAGE) };
        }
    }
    #[cfg(not(all(target_os = "linux", not(miri))))]
    let _ = (ptr, len);
}

fn layout(len: usize) -> Result<Layout> {
    Layout::from_size_align(len, ALIGN).map_err(|_| out_of_memory(len))
}

/// A block of bytes that arrays point into.
pub struct Storage {
    ptr: NonNull<u8>,
    len: usize,
    owner: Owner,
    exports: AtomicUsize,
    /// The strings of `StringDType` elements; see [`crate::vstring`].
    heap: OnceLock<Box<Heap>>,
    /// Of a copy of a field, the records it stands for; see [`crate::structured::linked_field`].
    home: OnceLock<Box<Home>>,
}

/// Where writes to the copy of a field belong.
pub(crate) struct Home {
    pub records: Array,
    pub field: Field,
}

thread_local! {
    /// Copies of fields that this thread wrote to since [`crate::structured::settle`].
    static WRITTEN: RefCell<Vec<Arc<Storage>>> = const { RefCell::new(Vec::new()) };
}

enum Owner {
    /// Allocated here with `Layout::from_size_align(len, ALIGN)`, unless `len` is 0.
    Own,
    /// As `Own`, by the system's allocator whatever the program's own is.
    #[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
    System,
    /// Allocated here by `calloc`, which starts at this address, `ALIGN` bytes more than `len`.
    #[cfg(all(unix, not(miri)))]
    Calloc(NonNull<u8>),
    /// Someone else's memory, kept alive by whatever is in the box: a NumPy array, a `Vec`.
    Foreign(#[allow(dead_code)] Box<dyn Any + Send + Sync>),
    /// A memory-mapped file.
    #[cfg_attr(not(feature = "io"), allow(dead_code))] // only `memmap` makes one
    Mapped(MmapRaw, MapAccess),
}

/// What a memory map allows, and whether writes reach the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapAccess {
    /// Writing to the pages is an access violation.
    ReadOnly,
    /// Writes go to the file.
    Shared,
    /// Writes stay in this process.
    Private,
}

// SAFETY: the storage owns its bytes or keeps their owner alive, and `Owner::Foreign` is
// `Send + Sync`. Concurrent writes can only happen through `unsafe` APIs, whose callers promise
// there are none.
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

impl Storage {
    /// `len` zero bytes. Freshly allocated pages cost nothing until they are touched.
    ///
    /// # Panics
    /// If there is no memory for it; [`Storage::try_zeroed`] reports that instead.
    pub fn zeroed(len: usize) -> Self {
        Self::try_zeroed(len).unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Storage::zeroed`], or [`Error::Memory`] if there is no memory for it.
    pub fn try_zeroed(len: usize) -> Result<Self> {
        #[cfg(all(unix, not(miri)))]
        if len >= CALLOC {
            return Self::calloc(len);
        }
        let ptr = if len == 0 {
            // Nothing is ever read here, but views check the alignment of the address.
            NonNull::new(std::ptr::without_provenance_mut(ALIGN)).expect("not null")
        } else {
            let layout = layout(len)?;
            // SAFETY: the size is not 0.
            let ptr = unsafe { alloc::alloc_zeroed(layout) };
            NonNull::new(ptr).ok_or_else(|| out_of_memory(len))?
        };
        Ok(Storage {
            ptr,
            len,
            owner: Owner::Own,
            exports: AtomicUsize::new(0),
            heap: OnceLock::new(),
            home: OnceLock::new(),
        })
    }

    /// `len` bytes that hold nothing yet, for a result that is about to be written in full: unlike
    /// [`Storage::zeroed`], the memory is not cleared first, which for a large array is a third
    /// of the time of a simple ufunc.
    ///
    /// # Safety
    /// Every byte must be written before any is read, and before the storage is shared.
    pub(crate) unsafe fn uninit(len: usize) -> Result<Self> {
        if len == 0 {
            return Self::try_zeroed(0);
        }
        let layout = layout(len)?;
        // SAFETY: the size is not 0; the caller writes the bytes before reading them.
        let ptr = unsafe { alloc::alloc(layout) };
        let ptr = NonNull::new(ptr).ok_or_else(|| out_of_memory(len))?;
        advise_huge(ptr.as_ptr(), len);
        Ok(Storage {
            ptr,
            len,
            owner: Owner::Own,
            exports: AtomicUsize::new(0),
            heap: OnceLock::new(),
            home: OnceLock::new(),
        })
    }

    /// `len` bytes of whatever the memory held before, which reading is free to find: what
    /// `numpy.empty` gives. Zeros where that cannot be had.
    ///
    /// To Rust, new memory has no contents at all, and reading it is undefined behavior. So its
    /// address goes through a block of assembly that may, for all the compiler knows, have
    /// written every byte. Two things make that true of the machine as well:
    ///
    /// - The memory is the system allocator's, not that of a program's own `#[global_allocator]`.
    /// - A page that an allocator has offered back to the kernel (`MADV_FREE`) may turn into zeros
    ///   between two reads, until it is written. The allocators of glibc and Windows never hand
    ///   out such pages; under others, a byte of every page is written first.
    pub(crate) fn unzeroed(len: usize) -> Result<Self> {
        #[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
        if len > 0 {
            use std::alloc::GlobalAlloc;

            let layout = layout(len)?;
            // SAFETY: the size is not 0.
            let ptr = unsafe { alloc::System.alloc(layout) };
            let ptr = NonNull::new(ptr).ok_or_else(|| out_of_memory(len))?;
            advise_huge(ptr.as_ptr(), len);
            if !cfg!(any(all(target_os = "linux", target_env = "gnu"), windows)) {
                const PAGE: usize = 1 << 12;
                for at in (0..len).step_by(PAGE).chain([len - 1]) {
                    // SAFETY: `at` is below `len`. The write is volatile, as nothing here reads it.
                    unsafe { ptr.add(at).write_volatile(0) };
                }
            }
            // SAFETY: the block does nothing, and may say that it wrote the `len` bytes at `ptr`,
            // which are ours: their values are those the memory holds, and stay so (see above).
            unsafe {
                std::arch::asm!("/* {} */", in(reg) ptr.as_ptr(), options(nostack, preserves_flags));
            }
            return Ok(Storage {
                ptr,
                len,
                owner: Owner::System,
                exports: AtomicUsize::new(0),
                heap: OnceLock::new(),
                home: OnceLock::new(),
            });
        }
        Self::try_zeroed(len)
    }

    /// Large zeroed storage from `calloc`, which hands out fresh pages that the system has already
    /// zeroed. Rust's allocator zeroes memory aligned beyond 16 bytes by writing it, which
    /// touches every page once before the array is filled: twice the work of NumPy.
    #[cfg(all(unix, not(miri)))]
    fn calloc(len: usize) -> Result<Self> {
        unsafe extern "C" {
            fn calloc(count: usize, size: usize) -> *mut std::ffi::c_void;
        }
        let size = len.checked_add(ALIGN).ok_or_else(|| out_of_memory(len))?;
        // SAFETY: plain call; the result is checked for null and freed with `free` in `drop`.
        let base = unsafe { calloc(size, 1) }.cast::<u8>();
        let base = NonNull::new(base).ok_or_else(|| out_of_memory(len))?;
        advise_huge(base.as_ptr(), size);
        let skip = base.as_ptr().align_offset(ALIGN);
        assert!(
            skip < ALIGN,
            "calloc returned an address that cannot be aligned"
        );
        Ok(Storage {
            // `skip + len <= size`, so the whole range lies inside the allocation.
            ptr: NonNull::new(base.as_ptr().wrapping_add(skip)).expect("not null"),
            len,
            owner: Owner::Calloc(base),
            exports: AtomicUsize::new(0),
            heap: OnceLock::new(),
            home: OnceLock::new(),
        })
    }

    /// The memory of `v`, without copying it.
    pub fn from_vec<T: Copy + Send + Sync + 'static>(mut v: Vec<T>) -> Self {
        let len = std::mem::size_of_val(v.as_slice());
        let ptr = NonNull::new(v.as_mut_ptr().cast::<u8>()).expect("a Vec is never null");
        Storage {
            ptr,
            len,
            owner: Owner::Foreign(Box::new(v)),
            exports: AtomicUsize::new(0),
            heap: OnceLock::new(),
            home: OnceLock::new(),
        }
    }

    /// Someone else's `len` bytes at `ptr`, kept alive by `owner`.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len` bytes (and for writes, if arrays on it are
    /// writeable) for as long as `owner` lives, and the bytes must be initialized.
    pub unsafe fn foreign(ptr: NonNull<u8>, len: usize, owner: Box<dyn Any + Send + Sync>) -> Self {
        Storage {
            ptr,
            len,
            owner: Owner::Foreign(owner),
            exports: AtomicUsize::new(0),
            heap: OnceLock::new(),
            home: OnceLock::new(),
        }
    }

    /// The bytes of a memory-mapped file.
    ///
    /// # Safety
    /// `access` must be how `map` was made, and nothing may shrink the file while the storage lives.
    #[cfg_attr(not(feature = "io"), allow(dead_code))]
    pub(crate) unsafe fn mapped(map: MmapRaw, access: MapAccess) -> Self {
        Storage {
            ptr: NonNull::new(map.as_mut_ptr()).expect("a map is never null"),
            len: map.len(),
            owner: Owner::Mapped(map, access),
            exports: AtomicUsize::new(0),
            heap: OnceLock::new(),
            home: OnceLock::new(),
        }
    }

    /// Whether the bytes are those of a memory-mapped file.
    pub fn is_mapped(&self) -> bool {
        matches!(self.owner, Owner::Mapped(..))
    }

    /// Whether the memory itself refuses writes: a file mapped read-only.
    pub fn is_read_only(&self) -> bool {
        matches!(self.owner, Owner::Mapped(_, MapAccess::ReadOnly))
    }

    /// Writes the changes in a file mapped for writing to the disk; nothing for other storage.
    pub fn flush(&self) -> Result<()> {
        match &self.owner {
            Owner::Mapped(map, MapAccess::Shared) => map.flush().map_err(crate::io_binary::io_err),
            _ => Ok(()),
        }
    }

    /// Whether this is an aligned copy of a field of records, whose writes only this library
    /// brings back to them.
    pub fn is_linked(&self) -> bool {
        self.home.get().is_some()
    }

    pub(crate) fn home(&self) -> Option<&Home> {
        self.home.get().map(Box::as_ref)
    }

    pub(crate) fn set_home(&self, home: Home) {
        let _ = self.home.set(Box::new(home));
    }

    /// Says that someone is about to write here.
    #[inline]
    pub(crate) fn note_write(self: &Arc<Self>) {
        if self.home.get().is_some() {
            WRITTEN.with_borrow_mut(|all| {
                if !all.iter().any(|s| Arc::ptr_eq(s, self)) {
                    all.push(self.clone());
                }
            });
        }
    }

    /// One of the copies of fields written to, which is then no longer among them.
    pub(crate) fn take_written() -> Option<Arc<Storage>> {
        WRITTEN.with_borrow_mut(Vec::pop)
    }

    pub(crate) fn heap(&self) -> &Heap {
        self.heap.get_or_init(Box::default)
    }

    pub(crate) fn heap_if_any(&self) -> Option<&Heap> {
        self.heap.get().map(Box::as_ref)
    }

    pub(crate) fn with_heap(mut self, heap: Heap) -> Self {
        self.heap = OnceLock::from(Box::new(heap));
        self
    }

    /// The first byte.
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// The size in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How many exports (a buffer given to Python, a DLPack capsule) are alive.
    pub fn exports(&self) -> usize {
        self.exports.load(Ordering::Acquire)
    }

    /// Counts an export until the guard is dropped. While any is alive, the bytes must stay
    /// where they are.
    pub fn export(&self) -> Export<'_> {
        self.exports.fetch_add(1, Ordering::AcqRel);
        Export(self)
    }

    /// Counts an export with no guard, for exports that outlive any borrow (a Python buffer).
    /// Each call must be matched by one [`Storage::release`].
    pub fn retain_export(&self) {
        self.exports.fetch_add(1, Ordering::AcqRel);
    }

    /// Ends an export counted by [`Storage::retain_export`].
    pub fn release(&self) {
        let before = self.exports.fetch_sub(1, Ordering::AcqRel);
        assert!(before > 0, "released an export that was never counted");
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if matches!(self.owner, Owner::Own) && self.len > 0 {
            let layout = Layout::from_size_align(self.len, ALIGN).expect("checked on allocation");
            // SAFETY: allocated in `zeroed` or `uninit` with this layout.
            unsafe { alloc::dealloc(self.ptr.as_ptr(), layout) };
        }
        #[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
        if matches!(self.owner, Owner::System) {
            use std::alloc::GlobalAlloc;

            let layout = Layout::from_size_align(self.len, ALIGN).expect("checked on allocation");
            // SAFETY: allocated in `unzeroed` by this allocator with this layout.
            unsafe { alloc::System.dealloc(self.ptr.as_ptr(), layout) };
        }
        #[cfg(all(unix, not(miri)))]
        if let Owner::Calloc(base) = self.owner {
            unsafe extern "C" {
                fn free(ptr: *mut std::ffi::c_void);
            }
            // SAFETY: `base` came from `calloc` in `Storage::calloc` and is freed only here.
            unsafe { free(base.as_ptr().cast()) };
        }
    }
}

impl fmt::Debug for Storage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let owner = match self.owner {
            Owner::Own => "own",
            #[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
            Owner::System => "own",
            #[cfg(all(unix, not(miri)))]
            Owner::Calloc(_) => "own",
            Owner::Foreign(_) => "foreign",
            Owner::Mapped(..) => "mapped",
        };
        write!(
            f,
            "Storage({} bytes, {owner}, {} exports)",
            self.len,
            self.exports()
        )
    }
}

/// An export of a [`Storage`], counted until dropped.
pub struct Export<'a>(&'a Storage);

impl Drop for Export<'_> {
    fn drop(&mut self) {
        self.0.release();
    }
}

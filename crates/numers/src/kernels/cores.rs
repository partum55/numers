//! How many cores the processor has, when each may run two threads at once.

/// The physical cores that `logical` threads of this process can have to themselves: `logical`
/// where the system does not tell.
pub(super) fn physical(logical: usize) -> usize {
    if cfg!(miri) {
        return logical; // Miri has no files and no system calls to ask.
    }
    system(logical).unwrap_or(logical).clamp(1, logical)
}

/// The cores of the processors that this process may run on: each core is counted once, however
/// many of its threads are among them.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn system(_: usize) -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let allowed = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let mut cores = std::collections::HashSet::new();
    for cpu in cpu_list(allowed)? {
        // The file has the same text for every thread of a core.
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        cores.insert(std::fs::read_to_string(path).ok()?);
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// The numbers in a list as Linux writes it: `0-3,8,10-11`.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        cpus.extend(first.parse::<usize>().ok()?..=last.parse().ok()?);
    }
    Some(cpus)
}

#[cfg(target_os = "macos")]
fn system(_: usize) -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    let mut cores: c_int = 0;
    let mut len = size_of::<c_int>();
    // SAFETY: the name ends in a zero byte, `cores` has room for the `len` bytes that may be
    // written, and no new value is passed.
    let failed = unsafe {
        sysctlbyname(
            c"hw.physicalcpu".as_ptr(),
            (&raw mut cores).cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (failed == 0 && cores > 0).then_some(cores as usize)
}

#[cfg(windows)]
fn system(logical: usize) -> Option<usize> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(kind: u32, buffer: *mut u8, len: *mut u32) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0;
    // SAFETY: with no buffer, only the length that one needs is written.
    unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            std::ptr::null_mut(),
            &raw mut len,
        )
    };
    // u64s, for the alignment of the records.
    let mut buffer = vec![0u64; (len as usize).div_ceil(8)];
    // SAFETY: the buffer has room for `len` bytes.
    let done = unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            buffer.as_mut_ptr().cast(),
            &raw mut len,
        )
    };
    if done == 0 {
        return None;
    }
    let bytes: Vec<u8> = buffer.iter().flat_map(|x| x.to_ne_bytes()).collect();
    let (cores, threads) = core_records(bytes.get(..len as usize)?)?;
    // `logical` counts one group of at most 64 processors, and the records all groups.
    Some((logical * cores).div_ceil(threads))
}

/// The cores, and the threads they have, of Windows' `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`
/// records, one for each core: its size in bytes is at 4, and the mask of its threads at 32.
#[cfg(any(windows, test))]
fn core_records(mut records: &[u8]) -> Option<(usize, usize)> {
    let (mut cores, mut threads) = (0, 0);
    while !records.is_empty() {
        let size = u32::from_ne_bytes(records.get(4..8)?.try_into().ok()?) as usize;
        let mask = records.get(32..32 + size_of::<usize>())?;
        threads += usize::from_ne_bytes(mask.try_into().ok()?).count_ones() as usize;
        cores += 1;
        records = records.get(size.max(1)..)?;
    }
    (threads > 0).then_some((cores, threads))
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
fn system(_: usize) -> Option<usize> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_cores_are_at_most_the_logical_ones() {
        for logical in [1, 2, 1000] {
            assert!((1..=logical).contains(&physical(logical)));
        }
    }

    #[test]
    fn lists_of_processors() {
        assert_eq!(
            cpu_list("\t0-3,8,10-11\n"),
            Some(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(cpu_list("5"), Some(vec![5]));
        assert_eq!(cpu_list(""), None);
    }

    /// Two cores with two threads and one with one, as a processor with small cores has.
    #[test]
    fn records_of_cores() {
        let mut records = Vec::new();
        for mask in [0b11usize, 0b1100, 0b10000] {
            let mut record = [0u8; 48];
            record[4..8].copy_from_slice(&48u32.to_ne_bytes());
            record[32..32 + size_of::<usize>()].copy_from_slice(&mask.to_ne_bytes());
            records.extend(record);
        }
        assert_eq!(core_records(&records), Some((3, 5)));
        assert_eq!(core_records(&records[..90]), None);
        assert_eq!(core_records(&[]), None);
    }
}

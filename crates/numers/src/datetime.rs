//! Datetimes and timedeltas (`M8[s]`, `m8[ms]`): their units, the proleptic Gregorian calendar,
//! ISO 8601 text, and NumPy's rules for joining units.
//!
//! The functions at the end are where the rest of the library hands over arrays of these dtypes
//! (see [`crate::element`]).

#![forbid(unsafe_code)]

use std::fmt;

use crate::array::ArrayMut;
use crate::dtype::{Casting, DType};
use crate::element::Element;
use crate::err_state::{FpFlags, report};
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::print::PrintOptions;
use crate::reduce::{ReduceOptions, Reduction};
use crate::sort::UniqueResult;
use crate::ufunc::{Input, Ufunc};
use crate::{Array, Scalar};

/// "Not a time", the NaN of both dtypes.
pub const NAT: i64 = i64::MIN;

static LOCAL_OFFSET: std::sync::OnceLock<fn() -> i64> = std::sync::OnceLock::new();

/// Sets what gives the seconds that local time is ahead of UTC, for the text `today`: Rust's
/// standard library knows no time zones, and without this the date is that in UTC. The first call
/// counts.
pub fn set_local_offset(offset: fn() -> i64) {
    let _ = LOCAL_OFFSET.set(offset);
}

/// What datetimes count, from years to attoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TimeBase {
    Year,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Milli,
    Micro,
    Nano,
    Pico,
    Femto,
    Atto,
    /// No unit yet: it takes that of whatever it meets.
    Generic,
}

use TimeBase::*;

const BASES: [(TimeBase, &str); 14] = [
    (Year, "Y"),
    (Month, "M"),
    (Week, "W"),
    (Day, "D"),
    (Hour, "h"),
    (Minute, "m"),
    (Second, "s"),
    (Milli, "ms"),
    (Micro, "us"),
    (Nano, "ns"),
    (Pico, "ps"),
    (Femto, "fs"),
    (Atto, "as"),
    (Generic, "generic"),
];

/// A unit of time with a multiple: `[25s]`.
///
/// ```
/// use numers::{TimeBase, TimeUnit};
///
/// let unit = TimeUnit::new(TimeBase::Second, 25)?;
/// assert_eq!(unit.to_string(), "[25s]");
/// assert_eq!(TimeUnit::parse("25s")?, unit);
/// # Ok::<(), numers::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimeUnit {
    base: TimeBase,
    count: u32,
}

/// The unit as dtypes write it: `[ns]`, `[25s]`, and nothing for the generic one.
impl fmt::Display for TimeUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.base, self.count) {
            (Generic, _) => Ok(()),
            (b, 1) => write!(f, "[{}]", b.symbol()),
            (b, n) => write!(f, "[{n}{}]", b.symbol()),
        }
    }
}

impl TimeBase {
    /// NumPy's code: `Y`, `M`, ..., `as`, `generic`.
    pub fn symbol(self) -> &'static str {
        BASES[self as usize].1
    }

    /// How many of the next finer unit make one of these; months have no fixed length.
    const fn step(self) -> u64 {
        match self {
            Week => 7,
            Day => 24,
            Hour | Minute => 60,
            Second | Milli | Micro | Nano | Pico | Femto => 1000,
            Year | Month | Atto | Generic => 1,
        }
    }

    fn finer(self, steps: usize) -> Option<TimeBase> {
        BASES[..Generic as usize]
            .get(self as usize + steps)
            .map(|b| b.0)
    }
}

/// How many `fine` make one `coarse`; `None` where NumPy gives up, past 2**56.
fn factor(coarse: TimeBase, fine: TimeBase) -> Option<u64> {
    let mut n = 1u64;
    for (base, _) in &BASES[coarse as usize..fine as usize] {
        n *= base.step();
        if n >> 56 != 0 {
            return None;
        }
    }
    Some(n)
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl TimeUnit {
    /// No unit: `datetime64` without one, which takes the unit of whatever it meets.
    pub const GENERIC: TimeUnit = TimeUnit {
        base: Generic,
        count: 1,
    };

    /// `count` times `base`, as in `datetime64[10ms]`; an error if `count` is 0 or too large.
    pub fn new(base: TimeBase, count: u32) -> Result<Self> {
        if count == 0 || count > i32::MAX as u32 {
            return Err(Error::Value(format!(
                "invalid multiple {count} of a time unit"
            )));
        }
        Ok(match base {
            Generic => Self::GENERIC,
            _ => TimeUnit { base, count },
        })
    }

    /// The unit that is counted.
    pub const fn base(self) -> TimeBase {
        self.base
    }

    /// How many of the base unit make one step.
    pub const fn count(self) -> u32 {
        self.count
    }

    /// The same step in the coarsest of the decimal units, `ns` for `1000ps`. As in NumPy, a dtype
    /// is equal to those of the same step in them, but `60s` stays apart from `m`.
    #[must_use]
    pub fn canonical(self) -> Self {
        let TimeUnit { base, count } = self;
        let coarser = BASES
            .iter()
            .map(|b| b.0)
            .find(|b| b.step() == 1000 && b.finer(1) == Some(base));
        match coarser {
            Some(base) if count % 1000 == 0 => {
                let count = count / 1000;
                TimeUnit { base, count }.canonical()
            }
            _ => self,
        }
    }

    /// Whether this is [`TimeUnit::GENERIC`].
    pub fn is_generic(self) -> bool {
        self.base == Generic
    }

    /// Reads what stands between the brackets of `M8[...]`: `ns`, `25s`, `s/10` (100 ms).
    pub fn parse(text: &str) -> Result<Self> {
        let whole =
            |at: &str| Error::Type(format!("Invalid datetime metadata string \"[{text}]\"{at}"));
        let trimmed = text.trim_start();
        let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
        let len = digits.bytes().take_while(u8::is_ascii_digit).count();
        let (count, rest) = if len == 0 {
            (1, text)
        } else {
            match digits[..len].parse::<i32>() {
                Ok(n) => (i64::from(n), &digits[len..]),
                Err(_) => return Err(whole(" at position 1")),
            }
        };
        if rest.is_empty() {
            return Err(whole(""));
        }
        let (name, den) = match rest.split_once('/') {
            Some((name, den)) => (name, Some(den)),
            None => (rest, None),
        };
        let base = match name {
            "\u{3bc}s" => Micro,
            _ => BASES
                .iter()
                .find(|b| b.1 == name)
                .map(|b| b.0)
                .ok_or_else(|| {
                    Error::Type(format!(
                        "Invalid datetime unit in metadata string \"[{text}]\""
                    ))
                })?,
        };
        let Some(den) = den else {
            return Self::checked(base, count);
        };
        let den: i64 = match den.parse::<i32>() {
            Ok(d) if d > 0 => d.into(),
            _ => return Err(whole("")),
        };
        if den == 1 {
            return Self::checked(base, count);
        }
        // The first finer unit that the divisor divides evenly.
        let finer: &[(i64, TimeBase)] = match base {
            Year => &[(12, Month), (52, Week), (365, Day)],
            Month => &[(4, Week), (30, Day), (720, Hour)],
            Week => &[(7, Day), (168, Hour), (10080, Minute)],
            Day => &[(24, Hour), (1440, Minute), (86400, Second)],
            Hour => &[(60, Minute), (3600, Second)],
            Minute => &[(60, Second), (60000, Milli)],
            Second => &[(1000, Milli), (1_000_000, Micro)],
            Milli => &[(1000, Micro), (1_000_000, Nano)],
            Micro => &[(1000, Nano), (1_000_000, Pico)],
            Nano => &[(1000, Pico), (1_000_000, Femto)],
            Pico => &[(1000, Femto), (1_000_000, Atto)],
            Femto => &[(1000, Atto)],
            Atto | Generic => &[],
        };
        match finer.iter().find(|(n, _)| n % den == 0) {
            Some(&(n, base)) => Self::checked(base, count * (n / den)),
            None => Err(Error::Value(format!(
                "divisor ({den}) is not a multiple of a lower-unit in datetime metadata \"[{text}]\""
            ))),
        }
    }

    fn checked(base: TimeBase, count: i64) -> Result<Self> {
        Self::new(base, u32::try_from(count).map_err(|_| Error::Overflow)?)
    }
}

/// `M8`, `m8[25s]`, `datetime64[ns]`, `timedelta64`; `None` if `s` is no such dtype.
pub(crate) fn parse_dtype(s: &str) -> Result<Option<DType>> {
    let swapped = if cfg!(target_endian = "little") {
        '>'
    } else {
        '<'
    };
    let body = s.strip_prefix(['<', '>', '=', '|']);
    let code = body.unwrap_or(s);
    let long = |name: &str| code.strip_prefix(name);
    let (make, unit): (fn(TimeUnit) -> DType, &str) =
        if let Some(u) = code.strip_prefix("M8").or_else(|| long("datetime64")) {
            (DType::Datetime, u)
        } else if let Some(u) = code.strip_prefix("m8").or_else(|| long("timedelta64")) {
            (DType::Timedelta, u)
        } else if code == "M" {
            (DType::Datetime, "")
        } else if code == "m" {
            (DType::Timedelta, "")
        } else {
            return Ok(None);
        };
    let foreign = body.is_some() && s.starts_with(swapped);
    let make = |unit| {
        let d = make(unit);
        if foreign { d.swapped() } else { d }
    };
    if unit.is_empty() {
        return Ok(Some(make(TimeUnit::GENERIC)));
    }
    let Some(unit) = unit.strip_prefix('[') else {
        return Err(Error::Type(format!("data type '{s}' not understood")));
    };
    match unit.strip_suffix(']') {
        Some(unit) if !unit.contains([']', '[']) => Ok(Some(make(TimeUnit::parse(unit)?))),
        _ => Err(Error::Type(format!(
            "Invalid datetime metadata string \"[{unit}\""
        ))),
    }
}

/// Days from 1970-01-01 to a date of the proleptic Gregorian calendar.
fn days_from_civil(year: i128, month: u32, day: u32) -> i128 {
    // Years from March on, so that the leap day comes last; 400 of them have 146097 days.
    let y = if month <= 2 { year - 1 } else { year };
    let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400));
    let doy = i128::from((153 * ((month + 9) % 12) + 2) / 5 + day - 1);
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// The inverse of [`days_from_civil`].
fn civil_from_days(days: i128) -> (i128, u32, u32) {
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i128::from(month <= 2);
    (year, month, (doy - (153 * mp + 2) / 5 + 1) as u32)
}

const DAY: i128 = 86_400;
const ATTOS: i128 = 1_000_000_000_000_000_000;

/// A moment: seconds from 1970 and the attoseconds after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Moment {
    seconds: i128,
    attos: i128,
}

impl Moment {
    /// The start of the `value`-th unit; `unit` is not generic and `value` not NaT.
    fn new(value: i64, unit: TimeUnit) -> Moment {
        let n = i128::from(value) * i128::from(unit.count);
        let days = |d: i128| Moment {
            seconds: d * DAY,
            attos: 0,
        };
        let sub = |per_second: i128| Moment {
            seconds: n.div_euclid(per_second),
            attos: n.rem_euclid(per_second) * (ATTOS / per_second),
        };
        match unit.base {
            Year => days(days_from_civil(1970 + n, 1, 1)),
            Month => days(days_from_civil(
                1970 + n.div_euclid(12),
                n.rem_euclid(12) as u32 + 1,
                1,
            )),
            Week => days(7 * n),
            Day => days(n),
            Hour => Moment {
                seconds: n * 3600,
                attos: 0,
            },
            Minute => Moment {
                seconds: n * 60,
                attos: 0,
            },
            Second | Generic => Moment {
                seconds: n,
                attos: 0,
            },
            base => sub(i128::from(factor(Second, base).unwrap_or(ATTOS as u64))),
        }
    }

    fn date(self) -> (i128, u32, u32) {
        civil_from_days(self.seconds.div_euclid(DAY))
    }

    /// The unit that this moment lies in, as a count from 1970.
    fn count(self, unit: TimeUnit) -> Result<i64> {
        let n = match unit.base {
            Year => self.date().0 - 1970,
            Month => {
                let (y, m, _) = self.date();
                (y - 1970) * 12 + i128::from(m) - 1
            }
            Week => self.seconds.div_euclid(7 * DAY),
            Day => self.seconds.div_euclid(DAY),
            Hour => self.seconds.div_euclid(3600),
            Minute => self.seconds.div_euclid(60),
            Second | Generic => self.seconds,
            base => {
                let per_second = i128::from(factor(Second, base).unwrap_or(ATTOS as u64));
                self.seconds
                    .checked_mul(per_second)
                    .and_then(|s| s.checked_add(self.attos / (ATTOS / per_second)))
                    .ok_or(Error::Overflow)?
            }
        };
        fits(n.div_euclid(unit.count.into()))
    }
}

/// A moment in the fields of Python's `datetime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Civil {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
    pub microsecond: u32,
}

/// The start of a datetime's unit; `None` for NaT and for datetimes without a unit.
pub fn civil(value: i64, unit: TimeUnit) -> Option<Civil> {
    if value == NAT || unit.is_generic() {
        return None;
    }
    let m = Moment::new(value, unit);
    let (year, month, day) = m.date();
    let second = m.seconds.rem_euclid(DAY) as u32;
    Some(Civil {
        year: i64::try_from(year).ok()?,
        month,
        day,
        hour: second / 3600,
        minute: second / 60 % 60,
        second: second % 60,
        microsecond: (m.attos / (ATTOS / 1_000_000)) as u32,
    })
}

/// A count as a stored value: `i64::MIN` is taken by NaT.
fn fits(n: i128) -> Result<i64> {
    i64::try_from(n)
        .ok()
        .filter(|&n| n != NAT)
        .ok_or(Error::Overflow)
}

/// A datetime of `from` units in `to` units, rounded down.
pub fn convert_datetime(value: i64, from: TimeUnit, to: TimeUnit) -> Result<i64> {
    if value == NAT || from == to {
        return Ok(value);
    }
    if from.is_generic() || to.is_generic() {
        return Err(Error::Value(
            "Cannot convert a NumPy datetime value other than NaT with generic units".into(),
        ));
    }
    Moment::new(value, from).count(to)
}

/// A timedelta of `from` units in `to` units, rounded down. Years and months have no fixed
/// length in days.
pub fn convert_timedelta(value: i64, from: TimeUnit, to: TimeUnit) -> Result<i64> {
    if value == NAT || from == to || from.is_generic() {
        return Ok(value);
    }
    let calendar = |u: TimeUnit| matches!(u.base, Year | Month);
    if !to.is_generic() && calendar(from) != calendar(to) {
        return nonlinear(value, from, to);
    }
    if to.is_generic() {
        return Err(Error::Type(format!(
            "Cannot cast NumPy timedelta64 scalar from metadata {from} to {} according to the rule \
             'same_kind'",
            if to.is_generic() {
                "[generic]".into()
            } else {
                to.to_string()
            }
        )));
    }
    let n = i128::from(value) * i128::from(from.count);
    let per = |coarse, fine| match (coarse, fine) {
        (Year, Month) => Ok(12),
        (c, f) => {
            let steps = &BASES[c as usize..f as usize];
            steps
                .iter()
                .try_fold(1i128, |n, (b, _)| n.checked_mul(b.step().into()))
                .ok_or(Error::Overflow)
        }
    };
    if from.base <= to.base {
        let n = n
            .checked_mul(per(from.base, to.base)?)
            .ok_or(Error::Overflow)?;
        fits(n.div_euclid(to.count.into()))
    } else {
        let d = per(to.base, from.base)?
            .checked_mul(to.count.into())
            .ok_or(Error::Overflow)?;
        fits(n.div_euclid(d))
    }
}

/// A timedelta between years or months and the other units, which NumPy allows only as an unsafe
/// cast: a year is 365.2425 days, a month a twelfth of that. Rounded down.
fn nonlinear(value: i64, from: TimeUnit, to: TimeUnit) -> Result<i64> {
    // A unit as a fraction of a day.
    let days = |b: TimeBase| -> (i128, i128) {
        match b {
            Year => (146_097, 400),
            Month => (146_097, 4800),
            Week => (7, 1),
            b => (
                1,
                BASES[Day as usize..b as usize]
                    .iter()
                    .map(|f| i128::from(f.0.step()))
                    .product(),
            ),
        }
    };
    let ((p, q), (r, s)) = (days(from.base), days(to.base));
    let num = p * s * i128::from(from.count);
    let den = q * r * i128::from(to.count);
    let (mut g, mut h) = (num, den);
    while h != 0 {
        (g, h) = (h, g % h);
    }
    let n = i128::from(value)
        .checked_mul(num / g)
        .ok_or(Error::Overflow)?;
    fits(n.div_euclid(den / g))
}

/// The finest unit that both `a` and `b` are multiples of. Joining years or months with days is
/// an error for timedeltas (`strict`), which have no calendar.
pub(crate) fn common_unit(a: TimeUnit, b: TimeUnit, strict: bool) -> Result<TimeUnit> {
    if a.is_generic() || b.is_generic() {
        return Ok(if a.is_generic() { b } else { a });
    }
    let (a, b) = if a.base <= b.base { (a, b) } else { (b, a) };
    let overflow = || Error::Overflow;
    let (mut n, m) = (u64::from(a.count), u64::from(b.count));
    match (a.base, b.base) {
        (Year, Month) => n *= 12,
        (Year | Month, y) if strict && y > Month => {
            return Err(Error::Type(format!(
                "Cannot get a common metadata divisor for Numpy timedelta64 metadata {a} and {b} \
                 because they have incompatible nonlinear base time units."
            )));
        }
        // A year or month is no whole number of weeks; NumPy counts it as one.
        (x, y) => {
            n = factor(x, y)
                .and_then(|f| n.checked_mul(f))
                .ok_or_else(overflow)?
        }
    }
    let count = u32::try_from(gcd(n, m)).map_err(|_| overflow())?;
    TimeUnit::new(b.base, count)
}

/// The least strict rule under which `from` casts to `to`.
fn unit_safety(from: TimeUnit, to: TimeUnit, timedelta: bool) -> Casting {
    if from == to {
        return Casting::No;
    }
    if from.is_generic() {
        return Casting::Safe;
    }
    let calendar = |u: TimeUnit| matches!(u.base, Year | Month);
    if to.is_generic() || timedelta && calendar(from) != calendar(to) {
        return Casting::Unsafe;
    }
    let (n, m) = (u64::from(from.count), u64::from(to.count));
    let divides = match (from.base, to.base) {
        (x, y) if x > y => false,
        (x, y) if x == y => n % m == 0,
        (Year, Month) => (12 * n) % m == 0,
        (Year | Month, _) => true,
        (x, y) => factor(x, y)
            .and_then(|f| f.checked_mul(n))
            .is_some_and(|n| n % m == 0),
    };
    // The same length in two decimal units of a second (`[7000ms]` and `[7s]`) casts both ways.
    let same = from.base > to.base
        && to.base >= Second
        && factor(to.base, from.base).and_then(|f| f.checked_mul(m)) == Some(n);
    if divides || same {
        Casting::Safe
    } else {
        Casting::SameKind
    }
}

/// `text` as NumPy's messages show it: 100 characters of it at most.
fn shown(text: &str) -> &str {
    text.char_indices()
        .nth(100)
        .map_or(text, |(end, _)| &text[..end])
}

fn bad_text(text: &str, at: usize) -> Error {
    let text = shown(text);
    Error::Value(format!(
        "Error parsing datetime string \"{text}\" at position {at}"
    ))
}

/// Reads ISO 8601 text (`2020`, `2020-01-02`, `2020-01-02T03:04:05.678`, `NaT`): the value in
/// `unit`, or in the unit that the text itself has (`None`, or a generic one).
///
/// ```
/// use numers::{TimeUnit, datetime::parse_iso};
///
/// let (value, unit) = parse_iso("1970-01-02", None)?;
/// assert_eq!((value, unit), (1, TimeUnit::parse("D")?));
/// assert_eq!(parse_iso("1970-01-02", Some(TimeUnit::parse("h")?))?.0, 24);
/// # Ok::<(), numers::Error>(())
/// ```
// ponytail: no time zones; they raise.
pub fn parse_iso(text: &str, unit: Option<TimeUnit>) -> Result<(i64, TimeUnit)> {
    let unit = unit.filter(|u| !u.is_generic());
    let s = text.trim_matches(|c: char| c.is_ascii_whitespace());
    if s.is_empty() || s.eq_ignore_ascii_case("nat") {
        return Ok((NAT, unit.unwrap_or(TimeUnit::GENERIC)));
    }
    let now = s.eq_ignore_ascii_case("now");
    if now || s.eq_ignore_ascii_case("today") {
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let seconds = since.map_or(0, |d| i128::from(d.as_secs()));
        let (moment, base) = if now {
            (Moment { seconds, attos: 0 }, Second)
        } else {
            let seconds = seconds + LOCAL_OFFSET.get().map_or(0, |f| i128::from(f()));
            let seconds = seconds - seconds.rem_euclid(DAY);
            (Moment { seconds, attos: 0 }, Day)
        };
        let unit = unit.unwrap_or(TimeUnit { base, count: 1 });
        return Ok((moment.count(unit)?, unit));
    }
    let b = s.as_bytes();
    let mut at = 0;
    let bad = |at: usize| bad_text(text, at);
    // `n` digits at `at`.
    let number = |at: &mut usize, n: usize| -> Result<u32> {
        let part = b
            .get(*at..*at + n)
            .filter(|p| p.iter().all(u8::is_ascii_digit));
        let part = part.ok_or_else(|| bad(*at))?;
        *at += n;
        Ok(part.iter().fold(0, |v, d| 10 * v + u32::from(d - b'0')))
    };
    let negative = b[0] == b'-';
    at += usize::from(negative || b[0] == b'+');
    let len = b[at..].iter().take_while(|c| c.is_ascii_digit()).count();
    if !(4..=19).contains(&len) {
        return Err(bad(at + len.min(4)));
    }
    let year: i128 = s[at..at + len].parse().map_err(|_| bad(at))?;
    let year = if negative { -year } else { year };
    at += len;
    let (mut month, mut day, mut base) = (1, 1, Year);
    if at < b.len() {
        if b[at] != b'-' {
            return Err(bad(at));
        }
        at += 1;
        let start = at;
        month = number(&mut at, 2)?;
        if !(1..=12).contains(&month) {
            return Err(Error::Value(format!(
                "Month out of range in datetime string \"{text}\" at position {start}",
                text = shown(text)
            )));
        }
        base = Month;
    }
    if at < b.len() {
        if b[at] != b'-' {
            return Err(bad(at));
        }
        at += 1;
        let start = at;
        day = number(&mut at, 2)?;
        let next = if month == 12 {
            (year + 1, 1)
        } else {
            (year, month + 1)
        };
        let days = days_from_civil(next.0, next.1, 1) - days_from_civil(year, month, 1);
        if day == 0 || i128::from(day) > days {
            return Err(Error::Value(format!(
                "Day out of range in datetime string \"{text}\" at position {start}",
                text = shown(text)
            )));
        }
        base = Day;
    }
    let (mut seconds, mut attos) = (0i128, 0i128);
    if at < b.len() {
        if !matches!(b[at], b'T' | b' ') {
            return Err(bad(at));
        }
        at += 1;
        for (part, limit, name) in [
            (Hour, 24, "Hours"),
            (Minute, 60, "Minutes"),
            (Second, 60, "Seconds"),
        ] {
            if part != Hour {
                match b.get(at) {
                    None => break,
                    Some(b':') => at += 1,
                    Some(b'Z' | b'+' | b'-') => {
                        return Err(Error::NotImplemented("time zones in datetime strings"));
                    }
                    Some(_) => return Err(bad(at)),
                }
            }
            let start = at;
            let v = number(&mut at, 2)?;
            if v >= limit {
                return Err(Error::Value(format!(
                    "{name} out of range in datetime string \"{text}\" at position {start}",
                    text = shown(text)
                )));
            }
            seconds += i128::from(v) * i128::from(factor(part, Second).expect("small"));
            base = part;
        }
        if base == Second && b.get(at) == Some(&b'.') {
            at += 1;
            let digits = b[at..].iter().take_while(|c| c.is_ascii_digit()).count();
            for k in 0..18 {
                attos = 10 * attos
                    + if k < digits {
                        i128::from(b[at + k] - b'0')
                    } else {
                        0
                    };
            }
            // Digits past the attoseconds are read and dropped, as in NumPy.
            at += digits;
            base = Second
                .finer(digits.div_ceil(3).clamp(1, 6))
                .expect("at most attoseconds");
        }
        if matches!(b.get(at), Some(b'Z' | b'+' | b'-')) {
            return Err(Error::NotImplemented("time zones in datetime strings"));
        }
        if at < b.len() {
            return Err(bad(at));
        }
    }
    let moment = Moment {
        seconds: days_from_civil(year, month, day) * DAY + seconds,
        attos,
    };
    let unit = unit.unwrap_or(TimeUnit { base, count: 1 });
    Ok((moment.count(unit)?, unit))
}

/// A datetime as ISO 8601 text with the precision of its unit (`numpy.datetime_as_string`).
pub fn format_iso(value: i64, unit: TimeUnit) -> String {
    if value == NAT {
        return "NaT".into();
    }
    if unit.is_generic() {
        // NumPy raises here; printing checks for it first (`printable`).
        return format!("<{value} generic units>");
    }
    moment_text(Moment::new(value, unit), unit)
}

/// `m` as [`format_iso`] writes it, down to `unit`.
fn moment_text(m: Moment, unit: TimeUnit) -> String {
    let (y, mo, d) = m.date();
    let mut s = format!("{y:04}");
    if unit.base >= Month {
        s += &format!("-{mo:02}");
    }
    if unit.base >= Week {
        s += &format!("-{d:02}");
    }
    let sec = m.seconds.rem_euclid(DAY);
    if unit.base >= Hour {
        s += &format!("T{:02}", sec / 3600);
    }
    if unit.base >= Minute {
        s += &format!(":{:02}", sec / 60 % 60);
    }
    if unit.base >= Second {
        s += &format!(":{:02}", sec % 60);
    }
    if unit.base > Second {
        let digits = 3 * (unit.base as usize - Second as usize);
        s += &format!(".{}", &format!("{:018}", m.attos)[..digits]);
    }
    s
}

/// `str()` of a timedelta: `5 days`, `2 generic time units`.
pub fn timedelta_text(value: i64, unit: TimeUnit) -> String {
    if value == NAT {
        return "NaT".into();
    }
    let name = match unit.base {
        Year => "years",
        Month => "months",
        Week => "weeks",
        Day => "days",
        Hour => "hours",
        Minute => "minutes",
        Second => "seconds",
        Milli => "milliseconds",
        Micro => "microseconds",
        Nano => "nanoseconds",
        Pico => "picoseconds",
        Femto => "femtoseconds",
        Atto => "attoseconds",
        Generic => "generic time units",
    };
    format!("{} {name}", i128::from(value) * i128::from(unit.count))
}

/// Whether two values of these dtypes are the same time; NaT is not equal to itself.
pub(crate) fn same_time(a: Scalar, b: Scalar) -> bool {
    match (a, b) {
        (Scalar::Datetime(x, u), Scalar::Datetime(y, v)) => {
            x != NAT
                && y != NAT
                && if u.is_generic() || v.is_generic() {
                    x == y && u == v
                } else {
                    Moment::new(x, u) == Moment::new(y, v)
                }
        }
        (Scalar::Timedelta(x, u), Scalar::Timedelta(y, v)) => {
            let Ok(both) = common_unit(u, v, true) else {
                return x == 0 && y == 0;
            };
            let (x, y) = (convert_timedelta(x, u, both), convert_timedelta(y, v, both));
            matches!((x, y), (Ok(x), Ok(y)) if x != NAT && x == y)
        }
        _ => false,
    }
}

/// Equal times hash alike whatever their units.
pub(crate) fn hash_bits(value: i64, unit: TimeUnit, datetime: bool) -> u64 {
    if value == NAT || unit.is_generic() {
        return value as u64;
    }
    if !datetime && matches!(unit.base, Year | Month) {
        // These never equal a timedelta of days, except 0.
        let months = if unit.base == Year { 12 } else { 1 };
        return (i128::from(value) * i128::from(unit.count) * months) as u64;
    }
    let m = Moment::new(value, unit);
    (m.seconds as u64) ^ (m.attos as u64).rotate_left(19)
}

/// `e` as a value of `to`, a datetime or timedelta dtype.
pub(crate) fn from_element(e: &Element, to: DType) -> Result<i64> {
    let kind = if matches!(to, DType::Datetime(_)) {
        "datetime"
    } else {
        "timedelta"
    };
    let refuse = || {
        Err(Error::Value(format!(
            "Could not convert object to NumPy {kind}"
        )))
    };
    let text = |t: &str| match to {
        DType::Datetime(u) => parse_iso(t, Some(u)).map(|r| r.0),
        _ if t.trim().is_empty() || t.trim().eq_ignore_ascii_case("nat") => Ok(NAT),
        _ => t.trim().parse::<i64>().or_else(|_| refuse()),
    };
    match (e, to) {
        (Element::Str(t), _) => text(t),
        (Element::Bytes(b), _) => text(std::str::from_utf8(b).or(refuse().map(|_: i64| ""))?),
        (Element::Scalar(Scalar::Datetime(v, u)), DType::Datetime(unit)) => {
            convert_datetime(*v, *u, unit)
        }
        (Element::Scalar(Scalar::Timedelta(v, u)), DType::Timedelta(unit)) => {
            convert_timedelta(*v, *u, unit)
        }
        (Element::Scalar(s), DType::Datetime(unit)) if s.dtype().is_integer() => {
            if unit.is_generic() {
                return Err(Error::value(
                    "Converting an integer to a NumPy datetime requires a specified unit",
                ));
            }
            s.to_i64().ok_or(Error::Overflow)
        }
        (Element::Scalar(s), DType::Timedelta(_))
            if s.dtype().is_integer() || s.dtype().is_bool() =>
        {
            s.to_i64().ok_or(Error::Overflow)
        }
        _ => refuse(),
    }
}

// What the rest of the library asks of this family; see `crate::element`.

/// Every cast to or from these dtypes except those with strings and records. Numbers are counts of
/// the unit (NaN is NaT); as numbers, NaT is the least `i64` and `bool` true.
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    if from == to {
        return Ok(src.clone());
    }
    if !from.is_time() {
        let v: Vec<i64> = if from.is_float() || from.is_complex() {
            let f: Vec<f64> = src
                .astype(DType::F64)?
                .to_vec()
                .ok_or(Error::InvalidValue)?;
            f.into_iter().map(time_of).collect()
        } else {
            src.astype(DType::I64)?
                .to_vec()
                .ok_or(Error::InvalidValue)?
        };
        return Array::from_vec(v, src.shape())?.view_as(to);
    }
    let convert = match (from, to) {
        (DType::Timedelta(_), DType::Timedelta(_)) => convert_timedelta,
        (DType::Datetime(_), DType::Datetime(_)) => convert_datetime,
        // Between datetimes and timedeltas NumPy keeps the counts, whatever the units.
        (_, DType::Datetime(_) | DType::Timedelta(_)) => {
            return src
                .view_as(DType::I64)?
                .try_copy(crate::Order::C)?
                .view_as(to);
        }
        _ => return src.view_as(DType::I64)?.astype(to),
    };
    let (u, v) = (unit_of(from), unit_of(to));
    let ints = src.view_as(DType::I64)?;
    if let Some(r) = rescaled(&ints, u, v, matches!(from, DType::Datetime(_)))? {
        return r.view_as(to);
    }
    let mut out = Vec::with_capacity(src.len());
    for x in ints.values::<i64>()? {
        out.push(convert(x, u, v)?);
    }
    Array::from_vec(out, src.shape())?.view_as(to)
}

/// The counts `x` of `from` in units of `to`, rounded down, where one unit is a whole number of the
/// others; `None` for other units and for counts that may not fit.
fn rescaled(x: &Array, from: TimeUnit, to: TimeUnit, dated: bool) -> Result<Option<Array>> {
    // Weeks of datetimes are left to the calendar, like months.
    let first = if dated { Day } else { Week };
    let plain = |u: TimeUnit| u.base >= first && u.base < Generic;
    if !plain(from) || !plain(to) {
        return Ok(None);
    }
    let Some(steps) = factor(from.base.min(to.base), from.base.max(to.base)) else {
        return Ok(None);
    };
    let (up, down) = match from.base <= to.base {
        true => (steps, 1),
        false => (1, steps),
    };
    let up = up.checked_mul(from.count.into());
    let down = down.checked_mul(to.count.into());
    let (Some(up), Some(down)) = (up, down) else {
        return Ok(None);
    };
    let g = gcd(up, down);
    let (Ok(up), Ok(down)) = (i64::try_from(up / g), i64::try_from(down / g)) else {
        return Ok(None);
    };
    let nat = |v: i64, r: i64| if v == NAT { NAT } else { r };
    if down == 1 {
        let most = i64::MAX / up;
        return x.map_binary_checked(
            &Array::from_scalar(Scalar::I64(up))?,
            |v, up| nat(v, v.wrapping_mul(up)),
            |v, _, _| (v == NAT) | (v <= most) & (v >= -most),
        );
    }
    if up != 1 {
        return Ok(None);
    }
    // Floats divide several at a time. The quotient of whole numbers below 2**52 does not round
    // up to the next whole number, as it is at least one part in 2**52 below that.
    const EXACT: i64 = 1 << 52;
    let down = Array::from_scalar(Scalar::I64(down))?;
    let quick = x.map_binary_checked(
        &down,
        |v: i64, down: i64| nat(v, (v as f64 / down as f64).floor() as i64),
        |v, _, _| (v == NAT) | (v < EXACT) & (v > -EXACT),
    )?;
    match quick {
        Some(r) => Ok(Some(r)),
        None => x
            .map_binary(&down, |v: i64, down: i64| nat(v, v.div_euclid(down)))
            .map(Some),
    }
}

/// How long NumPy makes the text of a datetime in `base`, without a time zone.
fn iso_len(base: TimeBase) -> u32 {
    let parts: u32 = match base {
        Generic => return 4,
        Year => 0,
        Month | Week | Day => 3 * (base.min(Week) as u32),
        b => 3 * (b as u32 - 1) + u32::from(b >= Milli),
    };
    21 + parts + u32::from(base >= Hour) + 1
}

/// Casts between these dtypes and strings: ISO 8601 text, and `5 seconds` for timedeltas.
pub(crate) fn cast_text(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    if from.is_time() {
        printable(src)?;
        let width = match from {
            DType::Datetime(u) => iso_len(u.base),
            _ => 21,
        };
        let to = match to {
            DType::Str(0) => DType::Str(width),
            DType::Bytes(0) => DType::Bytes(width),
            t => t,
        };
        let mut texts: Vec<String> = Vec::with_capacity(src.len());
        src.for_each_scalar(|_, s| {
            texts.push(match s {
                Scalar::Datetime(v, u) => format_iso(v, u),
                Scalar::Timedelta(v, u) => timedelta_text(v, u),
                s => s.to_string(),
            })
        })?;
        // Timedeltas are cut to fit, datetimes are not.
        let room = match to {
            DType::Str(n) | DType::Bytes(n) => n as usize,
            _ => usize::MAX,
        };
        if matches!(from, DType::Datetime(_)) && texts.iter().any(|t| t.len() > room) {
            return Err(Error::Runtime(format!(
                "The string provided for NumPy ISO datetime formatting was too short, with length \
                 {room}"
            )));
        }
        let mut bytes = Vec::with_capacity(src.len() * to.size());
        for t in texts {
            crate::strings::write(&Element::Str(t), to, &mut bytes)?;
        }
        return Array::from_bytes(to, src.shape(), &bytes);
    }
    let texts = src
        .try_element_bytes()?
        .into_iter()
        .map(|b| match from {
            DType::Str(_) => crate::strings::decode(b),
            // NumPy parses the bytes: one that is no ASCII is a parsing error where it stands.
            _ if matches!(to, DType::Datetime(_)) => {
                Ok(String::from_utf8_lossy(crate::strings::trimmed(b)).into_owned())
            }
            _ => crate::strings::ascii(crate::strings::trimmed(b)),
        })
        .collect::<Result<Vec<_>>>()?;
    let to = match to {
        // The finest unit of the texts.
        DType::Datetime(u) if u.is_generic() => {
            let mut unit = u;
            for t in &texts {
                unit = common_unit(unit, parse_iso(t, None)?.1, false)?;
            }
            DType::Datetime(unit)
        }
        t => t,
    };
    let mut v = Vec::with_capacity(texts.len());
    for t in texts {
        v.push(from_element(&Element::Str(t), to)?);
    }
    Array::from_vec(v, src.shape())?.view_as(to)
}

/// The dtype that `a` and `b`, at least one of them of this family and none a string or record,
/// promote to.
pub(crate) fn promote(a: DType, b: DType) -> Result<Option<DType>> {
    Ok(Some(match (a, b) {
        (DType::Timedelta(u), DType::Timedelta(v)) => DType::Timedelta(common_unit(u, v, true)?),
        (DType::Datetime(u), DType::Datetime(v) | DType::Timedelta(v))
        | (DType::Timedelta(u), DType::Datetime(v)) => DType::Datetime(common_unit(u, v, false)?),
        (t @ DType::Timedelta(_), n) | (n, t @ DType::Timedelta(_))
            if n.is_bool() || n.is_integer() && n != DType::U64 =>
        {
            t
        }
        _ => return Ok(None),
    }))
}

/// Refuses to join `arrays` as `common`, their promoted dtype, where one does not cast to it by
/// `casting`: datetimes and timedeltas promote to datetimes, but do not cast to them `same_kind`.
pub(crate) fn join_check(arrays: &[&Array], common: DType, casting: Casting) -> Result<()> {
    if !common.is_time() {
        return Ok(());
    }
    let bad = arrays
        .iter()
        .find(|a| !crate::can_cast(a.dtype(), common, casting));
    match bad {
        Some(a) => Err(Error::Type(format!(
            "Cannot cast array data from dtype('{}') to dtype('{}') according to the rule '{}'",
            a.dtype().typestr(),
            common.typestr(),
            casting.name()
        ))),
        None => Ok(()),
    }
}

/// The least strict rule that allows the cast.
pub(crate) fn cast_safety(from: DType, to: DType) -> Casting {
    match (from, to) {
        (DType::Datetime(u), DType::Datetime(v)) => unit_safety(u, v, false),
        (DType::Timedelta(u), DType::Timedelta(v)) => unit_safety(u, v, true),
        (DType::U64, DType::Timedelta(_)) => Casting::SameKind,
        (n, DType::Timedelta(_)) if n.is_bool() || n.is_integer() => Casting::Safe,
        _ => Casting::Unsafe,
    }
}

/// What an operand of a ufunc on times is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Date(TimeUnit),
    Delta(TimeUnit),
    /// Integers and `bool`.
    Int,
    Float,
}

fn kind_of(d: DType) -> Option<Kind> {
    Some(match d {
        DType::Datetime(u) => Kind::Date(u),
        DType::Timedelta(u) => Kind::Delta(u),
        d if d.is_bool() || d.is_integer() => Kind::Int,
        d if d.is_float() => Kind::Float,
        _ => return None,
    })
}

fn operand(i: &Input) -> Result<Array> {
    match *i {
        Input::Array(a) => Ok(a.clone()),
        Input::Scalar(s) => Array::from_scalar(s),
        Input::Int(v) => Array::from_scalar(Scalar::I64(v)),
        Input::Float(v) => Array::from_scalar(Scalar::F64(v)),
        Input::Complex(v) => Array::from_scalar(Scalar::C128(v)),
    }
}

/// The values of `a` as `i64`: times in the unit of `to`, numbers as they are.
fn counts(a: &Array, to: Option<DType>) -> Result<Array> {
    match to {
        Some(t) => cast(a, t)?.view_as(DType::I64),
        None => a.astype(DType::I64),
    }
}

/// [`counts`] broadcast to `shape`, in C order.
fn ints(a: &Array, to: Option<DType>, shape: &[usize]) -> Result<Vec<i64>> {
    spread(&counts(a, to)?, shape)
}

/// The values of `a`, an `i64` array, broadcast to `shape`, in C order.
fn spread(a: &Array, shape: &[usize]) -> Result<Vec<i64>> {
    a.broadcast_to(shape)?.to_vec().ok_or(Error::InvalidValue)
}

fn floats(a: &Array, shape: &[usize]) -> Result<Vec<f64>> {
    let a = a.astype(DType::F64)?;
    a.broadcast_to(shape)?.to_vec().ok_or(Error::InvalidValue)
}

/// A number as a count of time: NaN and the infinities are NaT, the rest is cut toward zero.
fn time_of(f: f64) -> i64 {
    // 2**63 is the first float past `i64::MAX`; -2**63 is NaT itself.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if f > -LIMIT && f < LIMIT {
        f as i64
    } else {
        NAT
    }
}

fn floor_div(x: i64, y: i64) -> i64 {
    let q = x.wrapping_div(y);
    if x.wrapping_rem(y) != 0 && (x < 0) != (y < 0) {
        q - 1
    } else {
        q
    }
}

fn floor_mod(x: i64, y: i64) -> i64 {
    let r = x.wrapping_rem(y);
    if r != 0 && (r < 0) != (y < 0) {
        r + y
    } else {
        r
    }
}

fn no_loop(op: Ufunc, arrays: &[Array]) -> Error {
    let types: Vec<String> = arrays
        .iter()
        .map(|a| format!("dtype('{}')", a.dtype().typestr()))
        .collect();
    Error::Type(format!(
        "ufunc '{}' cannot use operands with types {}",
        op.name().to_str().unwrap_or("?"),
        types.join(" and ")
    ))
}

/// `f` on pairs of values, with NaT in where either is NaT.
fn pairs(x: &Array, y: &Array, f: impl Fn(i64, i64) -> i64 + Sync) -> Result<Array> {
    x.map_binary(y, |a, b| {
        let v = f(a, b);
        if (a == NAT) | (b == NAT) { NAT } else { v }
    })
}

/// `f` on pairs of values as [`pairs`] does; a result that `fits` says is too big, or that lands
/// on NaT, is NumPy's `OverflowError`.
fn checked_pairs(
    x: &Array,
    y: &Array,
    f: impl Fn(i64, i64) -> i64 + Sync,
    fits: impl Fn(i64, i64, i64) -> bool + Sync,
) -> Result<Array> {
    let nat = |a, b| (a == NAT) | (b == NAT);
    let r = x.map_binary_checked(
        y,
        |a, b| {
            let v = f(a, b);
            if nat(a, b) { NAT } else { v }
        },
        |a, b, v| nat(a, b) | (fits(a, b, v) & (v != NAT)),
    )?;
    r.ok_or(Error::Overflow)
}

/// `op` on operands of which at least one is of this family and none a string or record;
/// `dtype` is the `dtype=` of the call. Returns a new array of the broadcast shape.
///
/// The units are joined as NumPy does: `M8[D] + m8[h]` is `M8[h]`, `m8[Y] + m8[D]` an error.
/// NaT gives NaT, and compares unequal to everything.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], dtype: Option<DType>) -> Result<Array> {
    use Kind::*;
    if dtype.is_some() {
        return Err(Error::Type(
            "The `dtype` and `signature` arguments to ufuncs only select the general DType and \
             not details such as the byte order or time unit."
                .into(),
        ));
    }
    let arrays = args.iter().map(operand).collect::<Result<Vec<_>>>()?;
    let shapes: Vec<&[usize]> = arrays.iter().map(Array::shape).collect();
    let shape = crate::layout::broadcast_many(&shapes)?.to_vec();
    let kinds: Vec<Option<Kind>> = arrays.iter().map(|a| kind_of(a.dtype())).collect();
    let refuse = || no_loop(op, &arrays);
    let done = |v: Vec<i64>, to: DType| Array::from_vec(v, &shape)?.view_as(to);
    let truth = |v: Vec<bool>| {
        let v: Vec<RawBool> = v.into_iter().map(RawBool::from).collect();
        Array::from_vec(v, &shape)
    };
    if let [a] = arrays.as_slice() {
        let delta = matches!(kinds[0], Some(Delta(_)));
        let own = counts(a, Some(a.dtype()))?;
        match op {
            Ufunc::Isnan => return own.map_unary(|v: i64| RawBool::from(v == NAT)),
            Ufunc::Isfinite => return own.map_unary(|v: i64| RawBool::from(v != NAT)),
            _ => {}
        }
        let x = spread(&own, &shape)?;
        return match op {
            Ufunc::Isinf => truth(vec![false; x.len()]),
            Ufunc::Negative if delta => {
                done(x.iter().map(|v| v.wrapping_neg()).collect(), a.dtype())
            }
            Ufunc::Positive if delta => done(x, a.dtype()),
            Ufunc::Absolute if delta => {
                done(x.iter().map(|v| v.wrapping_abs()).collect(), a.dtype())
            }
            Ufunc::Sign if delta => {
                let sign = |&v: &i64| {
                    if v == NAT {
                        f64::NAN
                    } else {
                        v.signum() as f64
                    }
                };
                Array::from_vec(x.iter().map(sign).collect(), &shape)
            }
            _ => Err(refuse()),
        };
    }
    let [a, b] = arrays.as_slice() else {
        return Err(Error::InvalidValue);
    };
    let (Some(ka), Some(kb)) = (kinds[0], kinds[1]) else {
        return Err(refuse());
    };
    let both = |u: TimeUnit, v: TimeUnit, strict: bool| common_unit(u, v, strict);
    // The two operands as counts of one unit, which the result has unless said otherwise.
    let joined = |w: TimeUnit| -> Result<(Array, Array)> {
        let to = |k: Kind| match k {
            Date(_) => Some(DType::Datetime(w)),
            Delta(_) => Some(DType::Timedelta(w)),
            _ => None,
        };
        Ok((counts(a, to(ka))?, counts(b, to(kb))?))
    };
    let spread_out = |(x, y): (Array, Array)| -> Result<(Vec<i64>, Vec<i64>)> {
        Ok((spread(&x, &shape)?, spread(&y, &shape)?))
    };
    // Which pairs of kinds `op` takes, and in which unit.
    let unit = match (ka, kb) {
        (Date(u), Date(v)) => Some((both(u, v, false)?, true, true)),
        (Date(u), Delta(v)) | (Delta(v), Date(u)) => Some((both(u, v, false)?, true, false)),
        (Delta(u), Delta(v)) => Some((both(u, v, true)?, false, false)),
        (Date(u), Int) | (Int, Date(u)) => Some((u, true, false)),
        (Delta(u), Int) | (Int, Delta(u)) => Some((u, false, false)),
        _ => None,
    };
    let date_and_date = matches!((ka, kb), (Date(_), Date(_)));
    let date_and_int = matches!((ka, kb), (Date(_), Int) | (Int, Date(_)));
    let date_and_delta = matches!((ka, kb), (Date(_), Delta(_)) | (Delta(_), Date(_)));
    if op.compares() {
        let Some((w, _, _)) = unit.filter(|_| !date_and_delta && !date_and_int) else {
            return Err(refuse());
        };
        let (x, y) = joined(w)?;
        // NaT is the least integer, so that the operand which isn't greater tells of both.
        return match op {
            Ufunc::Equal => x.map_binary(&y, |p: i64, q| RawBool::from((p == q) & (p != NAT))),
            Ufunc::NotEqual => x.map_binary(&y, |p: i64, q| RawBool::from((p != q) | (p == NAT))),
            Ufunc::Less => x.map_binary(&y, |p: i64, q| RawBool::from((p < q) & (p != NAT))),
            Ufunc::LessEqual => x.map_binary(&y, |p: i64, q| RawBool::from((p <= q) & (p != NAT))),
            Ufunc::Greater => x.map_binary(&y, |p: i64, q| RawBool::from((p > q) & (q != NAT))),
            _ => x.map_binary(&y, |p: i64, q| RawBool::from((p >= q) & (q != NAT))),
        };
    }
    match op {
        Ufunc::LogicalAnd | Ufunc::LogicalOr | Ufunc::LogicalXor
            if !matches!(ka, Date(_)) && !matches!(kb, Date(_)) =>
        {
            let truthy = |a: &Array| -> Result<Vec<f64>> {
                let a = if a.dtype().is_time() {
                    a.view_as(DType::I64)?
                } else {
                    a.clone()
                };
                floats(&a, &shape)
            };
            let (x, y) = (truthy(a)?, truthy(b)?);
            let f: fn(bool, bool) -> bool = match op {
                Ufunc::LogicalAnd => |p, q| p && q,
                Ufunc::LogicalOr => |p, q| p || q,
                _ => |p, q| p != q,
            };
            truth(
                x.iter()
                    .zip(&y)
                    .map(|(p, q)| f(*p != 0.0, *q != 0.0))
                    .collect(),
            )
        }
        Ufunc::Add
        | Ufunc::Subtract
        | Ufunc::Maximum
        | Ufunc::Minimum
        | Ufunc::Fmax
        | Ufunc::Fmin => {
            let Some((w, dated, _)) = unit else {
                return Err(refuse());
            };
            let sub = op == Ufunc::Subtract;
            let ok = match op {
                Ufunc::Add => !date_and_date,
                // `int - M8` and `m8 - M8` have no meaning.
                Ufunc::Subtract => !matches!(kb, Date(_)) || date_and_date,
                _ => !date_and_delta && !date_and_int,
            };
            if !ok {
                return Err(refuse());
            }
            let (x, y) = joined(w)?;
            let to = if dated && !(sub && date_and_date) {
                DType::Datetime(w)
            } else {
                DType::Timedelta(w)
            };
            match op {
                // The sum has the sign of an operand unless it overflowed.
                Ufunc::Add => {
                    checked_pairs(&x, &y, i64::wrapping_add, |p, q, v| (p ^ v) & (q ^ v) >= 0)
                }
                Ufunc::Subtract => {
                    checked_pairs(&x, &y, i64::wrapping_sub, |p, q, v| (p ^ q) & (p ^ v) >= 0)
                }
                Ufunc::Maximum => pairs(&x, &y, i64::max),
                Ufunc::Minimum => pairs(&x, &y, i64::min),
                // NaT is the least of all.
                Ufunc::Fmax => x.map_binary(&y, i64::max),
                _ => x.map_binary(&y, |p: i64, q: i64| {
                    let least = p.min(q);
                    if least == NAT { p.max(q) } else { least }
                }),
            }?
            .view_as(to)
        }
        Ufunc::Multiply => match (ka, kb) {
            (Delta(u), Int) | (Int, Delta(u)) => {
                let (x, y) = joined(u)?;
                let (t, n) = if ka == Int { (y, x) } else { (x, y) };
                // The smallest integer is no NaT here.
                let r = t.map_binary_checked(
                    &n,
                    |p: i64, q: i64| if p == NAT { NAT } else { p.wrapping_mul(q) },
                    |p, q, v| p == NAT || (p.checked_mul(q).is_some() && v != NAT),
                )?;
                r.ok_or(Error::Overflow)?.view_as(DType::Timedelta(u))
            }
            (Delta(u), Float) | (Float, Delta(u)) => {
                let (t, f) = if matches!(ka, Delta(_)) {
                    (a, b)
                } else {
                    (b, a)
                };
                let x = ints(t, Some(t.dtype()), &shape)?;
                let y = floats(f, &shape)?;
                let mut lost = false;
                let v = x.iter().zip(&y);
                let v = v.map(|(&p, &q)| {
                    let r = p as f64 * q;
                    let t = if p == NAT { NAT } else { time_of(r) };
                    lost |= t == NAT && p != NAT && r.is_finite();
                    t
                });
                let v = v.collect();
                if lost {
                    report(FpFlags::INVALID, "multiply")?;
                }
                done(v, DType::Timedelta(u))
            }
            _ => Err(refuse()),
        },
        Ufunc::Divide | Ufunc::TrueDivide | Ufunc::FloorDivide | Ufunc::Remainder => {
            let floor = op == Ufunc::FloorDivide;
            match (ka, kb) {
                (Delta(u), Delta(v)) => {
                    let (x, y) = spread_out(joined(both(u, v, true)?)?)?;
                    let w = both(u, v, true)?;
                    let nat = |p: i64, q: i64| p == NAT || q == NAT;
                    let it = x.iter().zip(&y);
                    let mut flags = 0u8;
                    for (&p, &q) in it.clone() {
                        flags |= match op {
                            Ufunc::FloorDivide if q == 0 => FpFlags::DIVIDE.bits(),
                            Ufunc::FloorDivide if nat(p, q) => FpFlags::INVALID.bits(),
                            Ufunc::Remainder if q == 0 && p != NAT => FpFlags::DIVIDE.bits(),
                            Ufunc::Divide | Ufunc::TrueDivide if q == 0 && p == 0 => {
                                FpFlags::INVALID.bits()
                            }
                            Ufunc::Divide | Ufunc::TrueDivide if q == 0 && p != NAT => {
                                FpFlags::DIVIDE.bits()
                            }
                            _ => 0,
                        };
                    }
                    report(FpFlags::from_bits(flags), "divide")?;
                    match op {
                        Ufunc::FloorDivide => {
                            let f = |(&p, &q)| {
                                if nat(p, q) || q == 0 {
                                    0
                                } else {
                                    floor_div(p, q)
                                }
                            };
                            Array::from_vec(it.map(f).collect::<Vec<i64>>(), &shape)
                        }
                        Ufunc::Remainder => {
                            let f = |(&p, &q)| {
                                if nat(p, q) || q == 0 {
                                    NAT
                                } else {
                                    floor_mod(p, q)
                                }
                            };
                            done(it.map(f).collect(), DType::Timedelta(w))
                        }
                        _ => {
                            let f = |(&p, &q)| {
                                if nat(p, q) {
                                    f64::NAN
                                } else {
                                    p as f64 / q as f64
                                }
                            };
                            Array::from_vec(it.map(f).collect::<Vec<f64>>(), &shape)
                        }
                    }
                }
                (Delta(u), Int) if op != Ufunc::Remainder => {
                    let (x, y) = spread_out(joined(u)?)?;
                    // `False` is no such error in NumPy, which only gives NaT for it.
                    if y.contains(&0) && !b.dtype().is_bool() {
                        report(FpFlags::DIVIDE, "divide")?;
                    }
                    let f = |(&p, &q): (&i64, &i64)| {
                        if p == NAT || q == 0 {
                            NAT
                        } else {
                            p.wrapping_div(q)
                        }
                    };
                    done(x.iter().zip(&y).map(f).collect(), DType::Timedelta(u))
                }
                (Delta(u), Float) if op != Ufunc::Remainder => {
                    let x = ints(a, Some(a.dtype()), &shape)?;
                    let y = floats(b, &shape)?;
                    let mut flags = 0u8;
                    for (&p, &q) in x.iter().zip(&y) {
                        flags |= match q == 0.0 {
                            true if !floor && p == 0 => FpFlags::INVALID.bits(),
                            true if floor || p != NAT => FpFlags::DIVIDE.bits(),
                            _ => 0,
                        };
                    }
                    report(FpFlags::from_bits(flags), "divide")?;
                    let f = |(&p, &q): (&i64, &f64)| {
                        let r = p as f64 / q;
                        if p == NAT {
                            NAT
                        } else {
                            time_of(if floor { r.floor() } else { r })
                        }
                    };
                    done(x.iter().zip(&y).map(f).collect(), DType::Timedelta(u))
                }
                _ => Err(refuse()),
            }
        }
        _ => Err(refuse()),
    }
}

/// `divmod` where one of the operands is a time: `(a // b, a % b)`.
pub(crate) fn divmod(args: &[Input]) -> Result<(Array, Array)> {
    Ok((
        ufunc(Ufunc::FloorDivide, args, None)?,
        ufunc(Ufunc::Remainder, args, None)?,
    ))
}

/// The unit of an array of this family.
fn unit_of(d: DType) -> TimeUnit {
    match d {
        DType::Datetime(u) | DType::Timedelta(u) => u,
        _ => TimeUnit::GENERIC,
    }
}

/// `f` of every value of `a`, as an `i64` array of its shape.
fn mapped(a: &Array, f: impl Fn(i64) -> i64 + Sync) -> Result<Array> {
    a.view_as(DType::I64)?.map_unary(f)
}

/// `f` of the values of two `i64` arrays of one shape.
fn combined(x: &Array, y: &Array, f: impl Fn(i64, i64) -> i64) -> Result<Array> {
    let p: Vec<i64> = x.to_vec().ok_or(Error::InvalidValue)?;
    let q: Vec<i64> = y.to_vec().ok_or(Error::InvalidValue)?;
    Array::from_vec(
        p.into_iter().zip(q).map(|(p, q)| f(p, q)).collect(),
        x.shape(),
    )
}

/// The sums that `f` makes of `x`, an `i64` array (a sum or a running sum), exactly: `f` adds
/// the high and the low halves of the values apart, which cannot overflow.
fn wide_sums(x: &Array, f: impl Fn(&Array) -> Result<Array>) -> Result<(Vec<usize>, Vec<i128>)> {
    let hi = f(&mapped(x, |v| v >> 32)?)?;
    let lo = f(&mapped(x, |v| v & 0xffff_ffff)?)?;
    let p: Vec<i64> = hi.to_vec().ok_or(Error::InvalidValue)?;
    let q: Vec<i64> = lo.to_vec().ok_or(Error::InvalidValue)?;
    let wide = p.into_iter().zip(q);
    let wide = wide.map(|(p, q)| (i128::from(p) << 32) + i128::from(q));
    Ok((hi.shape().to_vec(), wide.collect()))
}

/// Whether the numbers of `x`, all of them added up as `opts` says, are neither NaT nor so big that
/// a sum may not fit.
fn few(x: &Array, opts: &ReduceOptions<'_>) -> Result<bool> {
    if x.is_empty() || opts.where_.is_some() || opts.initial.is_some() {
        return Ok(false);
    }
    let edge = |what| crate::reduce::reduce(x, what, None, false, 0)?.get_scalar(&[]);
    let (least, most) = (
        edge(Reduction::Min)?.to_i64(),
        edge(Reduction::Max)?.to_i64(),
    );
    let (Some(least), Some(most)) = (least, most) else {
        return Ok(false);
    };
    let biggest = u128::from(least.unsigned_abs().max(most.unsigned_abs()));
    Ok(least != NAT && biggest * (x.len() as u128) < i64::MAX as u128)
}

/// `what` over `axes` of an array of this family. NaT wins `min`, `max`, `sum` and `mean`, and
/// is skipped by `fmin` and `fmax`; datetimes have no sum.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    axes: Option<&[isize]>,
    opts: ReduceOptions<'_>,
) -> Result<Array> {
    use Reduction::*;
    let dtype = a.dtype();
    let unit = unit_of(dtype);
    let dated = matches!(dtype, DType::Datetime(_));
    // NumPy keeps the dtype of times whatever `dtype=` says.
    let initial = match opts.initial {
        None => None,
        Some(Scalar::Datetime(v, u)) => Some(Scalar::I64(convert_datetime(v, u, unit)?)),
        Some(Scalar::Timedelta(v, u)) => Some(Scalar::I64(convert_timedelta(v, u, unit)?)),
        Some(s) => Some(Scalar::I64(s.to_i64().ok_or(Error::InvalidValue)?)),
    };
    let num = ReduceOptions {
        dtype: None,
        out: None,
        initial,
        ..opts.dup()
    };
    let x = a.view_as(DType::I64)?;
    let run = |x: &Array, what, o| crate::reduce::reduce_with(x, what, axes, o);
    // Where a NaT was among the values reduced.
    let nat = || {
        let low = ReduceOptions {
            initial: Some(Scalar::I64(i64::MAX)),
            ..num.dup()
        };
        run(&x, Min, low)
    };
    let r = match what {
        Min | Argmin | Any | All => run(&x, what, num.dup())?,
        Fmax => run(&x, Max, num.dup())?,
        Max => combined(&run(&x, Max, num.dup())?, &nat()?, |m, n| {
            if n == NAT { NAT } else { m }
        })?,
        Fmin => {
            let m = run(
                &mapped(a, |v| if v == NAT { i64::MAX } else { v })?,
                Min,
                num,
            )?;
            mapped(&m, |v| if v == i64::MAX { NAT } else { v })?
        }
        // The first NaT, or else the first largest.
        Argmax => run(
            &mapped(a, |v| if v == NAT { NAT } else { -v })?,
            Argmin,
            num,
        )?,
        Sum | Mean if !dated && few(&x, &num)? => {
            let s = run(&x, Sum, num.dup())?;
            match (what, a.len() / s.len()) {
                (Mean, each) => mapped(&s, |s| s / each as i64)?,
                _ => s,
            }
        }
        Sum | Mean if !dated => {
            let zeroed = mapped(a, |v| if v == NAT { 0 } else { v })?;
            let plain = ReduceOptions {
                initial: None,
                ..num.dup()
            };
            let (shape, wide) = wide_sums(&zeroed, |p| run(p, Sum, plain.dup()))?;
            let first = match num.initial {
                Some(s) => i128::from(s.to_i64().ok_or(Error::InvalidValue)?),
                None => 0,
            };
            let nats: Vec<i64> = nat()?.to_vec().ok_or(Error::InvalidValue)?;
            let s = wide
                .into_iter()
                .zip(nats)
                .map(|(w, n)| fits(w + first).map(|s| if n == NAT { NAT } else { s }))
                .collect::<Result<Vec<i64>>>()?;
            let s = Array::from_vec(s, &shape)?;
            if what == Mean {
                let ones = Array::from_vec(vec![1i64; a.len()], a.shape())?;
                let count = run(
                    &ones,
                    Sum,
                    ReduceOptions {
                        initial: None,
                        ..num.dup()
                    },
                )?;
                combined(
                    &s,
                    &count,
                    |s, n| if s == NAT || n == 0 { NAT } else { s / n },
                )?
            } else {
                s
            }
        }
        _ => return crate::element::no_reduction(a, what),
    };
    let r = match what {
        Argmin | Argmax | Any | All => r,
        _ => r.view_as(dtype)?,
    };
    match opts.out() {
        Some(o) => {
            crate::manip::copyto(ArrayMut::alias(o), &r, Casting::SameKind, None)?;
            Ok(o.clone())
        }
        None => Ok(r),
    }
}

/// The running sum of an array of timedeltas; NaT from the first one on.
pub(crate) fn cumulate(a: &Array, axis: Option<isize>, opts: ReduceOptions<'_>) -> Result<Array> {
    let dtype = a.dtype();
    if matches!(dtype, DType::Datetime(_)) {
        return Err(Error::Type(format!(
            "ufunc 'add' cannot use operands with types dtype('{}') and dtype('{}')",
            dtype.typestr(),
            dtype.typestr()
        )));
    }
    let zeroed = mapped(a, |v| if v == NAT { 0 } else { v })?;
    let nats = mapped(a, |v| i64::from(v == NAT))?;
    let (shape, wide) = wide_sums(&zeroed, |p| crate::reduce::cumsum(p, axis, None, None))?;
    let n: Vec<i64> = crate::reduce::cumsum(&nats, axis, None, None)?
        .to_vec()
        .ok_or(Error::InvalidValue)?;
    let s = wide
        .into_iter()
        .zip(n)
        .map(|(w, n)| if n > 0 { Ok(NAT) } else { fits(w) })
        .collect::<Result<Vec<i64>>>()?;
    let r = Array::from_vec(s, &shape)?.view_as(dtype)?;
    match opts.out() {
        Some(o) => {
            crate::manip::copyto(ArrayMut::alias(o), &r, Casting::SameKind, None)?;
            Ok(o.clone())
        }
        None => Ok(r),
    }
}

/// For each of `arrays`, which have one dtype, an array of numbers that compare as the elements
/// do: sorting, searching and `unique` work on these. NaT comes last.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    // NaT, the least `i64`, becomes the greatest `u64`; the rest keep their order.
    let rank = |v: i64| ((v as u64) ^ (1 << 63)).wrapping_sub(1);
    arrays
        .iter()
        .map(|a| {
            let v: Vec<i64> = a.view_as(DType::I64)?.to_vec().ok_or(Error::InvalidValue)?;
            Array::from_vec(v.into_iter().map(rank).collect::<Vec<u64>>(), a.shape())
        })
        .collect()
}

/// `found`, the `unique` of the timedeltas `a` with one NaT at the end, with every NaT apart as
/// NumPy has them without `equal_nan`.
pub(crate) fn nat_apart(a: &Array, found: UniqueResult) -> Result<UniqueResult> {
    let ints = |x: &Array| -> Result<Vec<i64>> {
        x.astype(DType::I64)?.to_vec().ok_or(Error::InvalidValue)
    };
    let flat = a.ravel(crate::Order::C)?.view_as(DType::I64)?;
    let nats: Vec<i64> = (ints(&flat)?.iter().enumerate())
        .filter(|&(_, &v)| v == NAT)
        .map(|(i, _)| i as i64)
        .collect();
    if nats.len() < 2 {
        return Ok(found);
    }
    let last = found.values.len() - 1;
    // `v` without its last entry, then `more`, in the dtype and shape of `like`.
    let swap = |like: &Array, more: &[i64]| -> Result<Array> {
        let mut v = ints(like)?;
        v.truncate(last);
        v.extend_from_slice(more);
        let n = v.len();
        Array::from_vec(v, &[n])?.astype(like.dtype())
    };
    let values = swap(&found.values.view_as(DType::I64)?, &vec![NAT; nats.len()])?;
    let inverse = match found.inverse {
        Some(inv) => {
            let mut v = ints(&inv)?;
            for (j, &i) in nats.iter().enumerate() {
                v[i as usize] = (last + j) as i64;
            }
            Some(Array::from_vec(v, inv.shape())?.astype(inv.dtype())?)
        }
        None => None,
    };
    Ok(UniqueResult {
        values: values.view_as(a.dtype())?,
        indices: found.indices.map(|x| swap(&x, &nats)).transpose()?,
        counts: (found.counts)
            .map(|x| swap(&x, &vec![1; nats.len()]))
            .transpose()?,
        inverse,
    })
}

/// `a == b` or `a != b` (`op`) as NumPy's operators have it where one is a time: where the
/// ufunc has no loop (dates and numbers, text or timedeltas), everything is unequal, in the
/// broadcast shape. `None` if neither is a time or the error is another.
pub fn unlike(op: Ufunc, a: &Array, b: &Array) -> Result<Option<Array>> {
    let ne = match op {
        Ufunc::Equal => false,
        Ufunc::NotEqual => true,
        _ => return Ok(None),
    };
    if !a.dtype().is_time() && !b.dtype().is_time() {
        return Ok(None);
    }
    match ufunc(op, &[Input::Array(a), Input::Array(b)], None) {
        Err(Error::Type(_)) => {
            let shape = crate::layout::broadcast_many(&[a.shape(), b.shape()])?.to_vec();
            let n = shape.iter().product();
            Array::from_vec(vec![RawBool::from(ne); n], &shape).map(Some)
        }
        _ => Ok(None),
    }
}

/// Whether `a` and `b`, broadcast, are equal everywhere; NaT equals NaT only if `equal_nan`.
/// Dates and numbers (or anything else `equal` has no loop for) are never equal.
pub(crate) fn all_equal(a: &Array, b: &Array, equal_nan: bool) -> Result<bool> {
    let eq = match ufunc(Ufunc::Equal, &[Input::Array(a), Input::Array(b)], None) {
        Err(Error::Type(_)) => return Ok(false),
        eq => eq?,
    };
    let eq: Vec<i64> = eq.astype(DType::I64)?.to_vec().ok_or(Error::InvalidValue)?;
    if !equal_nan {
        return Ok(eq.iter().all(|&e| e != 0));
    }
    let shape = crate::layout::broadcast_many(&[a.shape(), b.shape()])?.to_vec();
    let nat = |x: &Array| -> Result<Vec<i64>> {
        let n = isnat(x)?.astype(DType::I64)?;
        n.broadcast_to(&shape)?.to_vec().ok_or(Error::InvalidValue)
    };
    let (p, q) = (nat(a)?, nat(b)?);
    Ok((0..eq.len()).all(|i| eq[i] != 0 || p[i] != 0 && q[i] != 0))
}

/// `found`, what `isin` says of the elements of `element`, with NaT in nothing.
pub(crate) fn nat_not_in(found: Array, element: &Array, invert: bool) -> Result<Array> {
    let v: Vec<i64> = element
        .view_as(DType::I64)?
        .to_vec()
        .ok_or(Error::InvalidValue)?;
    let f: Vec<i64> = found
        .astype(DType::I64)?
        .to_vec()
        .ok_or(Error::InvalidValue)?;
    let r = v
        .iter()
        .zip(f)
        .map(|(&x, f)| RawBool::from(if x == NAT { invert } else { f != 0 }));
    Array::from_vec(r.collect(), found.shape())
}

/// Whether each element of `a`, a datetime or timedelta array, is NaT (`numpy.isnat`).
pub fn isnat(a: &Array) -> Result<Array> {
    if !a.dtype().is_time() {
        return Err(Error::Type(
            "ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.".into(),
        ));
    }
    ufunc(Ufunc::Isnan, &[Input::Array(a)], None)
}

/// The finest unit that `m` needs, but at least days: what `unit='auto'` writes.
fn lossless(m: Moment) -> TimeBase {
    if m.attos != 0 {
        let mut a = m.attos;
        let mut base = Atto as usize;
        while a % 1000 == 0 {
            a /= 1000;
            base -= 1;
        }
        return BASES[base].0;
    }
    let s = m.seconds.rem_euclid(DAY);
    if s % 60 != 0 {
        Second
    } else if s != 0 {
        // NumPy writes hours with their minutes.
        Minute
    } else {
        Day
    }
}

/// What [`datetime_as_string`] writes of `a` in `unit`, `width` characters each, digit by digit:
/// `None` for units without days or finer than nanoseconds, and for years of other than four digits.
fn plain_texts(a: &Array, unit: TimeUnit, utc: bool, width: u32) -> Result<Option<Array>> {
    // NumPy writes weeks as the days they are, not the first day of their week.
    let unit = match unit.base {
        Week => TimeUnit {
            base: Day,
            count: 1,
        },
        _ => unit,
    };
    if !(Day..=Nano).contains(&unit.base) {
        return Ok(None);
    }
    let steps = |coarse| factor(coarse, unit.base).map_or(1, |n| n as i64);
    let per_day = steps(Day);
    let per_second = if unit.base > Second { steps(Second) } else { 1 };
    let seconds_each = match unit.base {
        Hour => 3600,
        Minute => 60,
        _ => 1,
    };
    let to = DType::Str(width);
    let (size, z) = (to.size(), utc && unit.base >= Hour);
    let total = a.len().saturating_mul(size);
    crate::memory::fits::<u8>(total)?;
    let Ok(values) = ints(a, Some(DType::Datetime(unit)), a.shape()) else {
        return Ok(None); // past 64 bits in `unit`
    };
    let mut bytes = vec![0u8; total];
    let two = |at: &mut [u8], n: i64| {
        at[0] = b'0' + (n / 10) as u8;
        at[1] = b'0' + (n % 10) as u8;
    };
    for (&v, out) in values.iter().zip(bytes.chunks_exact_mut(size)) {
        // The longest is `2000-01-01T00:00:00.000000000Z`.
        let mut text = [0u8; 32];
        if v == NAT {
            text[..3].copy_from_slice(b"NaT");
        } else {
            let Some(n) = v.checked_mul(unit.count.into()) else {
                return Ok(None);
            };
            // A day of the calendar as in `civil_from_days`, in 64 bits.
            let days = n.div_euclid(per_day);
            if !(-720_000..=2_940_000).contains(&days) {
                return Ok(None);
            }
            let z0 = days + 719_468;
            let (era, doe) = (z0.div_euclid(146_097), z0.rem_euclid(146_097));
            let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
            let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
            let mp = (5 * doy + 2) / 153;
            let month = if mp < 10 { mp + 3 } else { mp - 9 };
            let year = yoe + era * 400 + i64::from(month <= 2);
            if !(0..=9999).contains(&year) {
                return Ok(None);
            }
            two(&mut text[0..], year / 100);
            two(&mut text[2..], year % 100);
            text[4] = b'-';
            two(&mut text[5..], month);
            text[7] = b'-';
            two(&mut text[8..], doy - (153 * mp + 2) / 5 + 1);
            let mut end = 10;
            if unit.base >= Hour {
                let rest = n.rem_euclid(per_day);
                let (second, mut part) = (rest / per_second * seconds_each, rest % per_second);
                text[10] = b'T';
                two(&mut text[11..], second / 3600);
                end = 13;
                if unit.base >= Minute {
                    text[13] = b':';
                    two(&mut text[14..], second / 60 % 60);
                    end = 16;
                }
                if unit.base >= Second {
                    text[16] = b':';
                    two(&mut text[17..], second % 60);
                    end = 19;
                }
                if unit.base > Second {
                    text[19] = b'.';
                    end = 20 + 3 * (unit.base as usize - Second as usize);
                    for digit in text[20..end].iter_mut().rev() {
                        *digit = b'0' + (part % 10) as u8;
                        part /= 10;
                    }
                }
            }
            if z {
                text[end] = b'Z';
            }
        }
        for (code, &c) in out.as_chunks_mut::<4>().0.iter_mut().zip(&text) {
            *code = u32::from(c).to_ne_bytes();
        }
    }
    Array::from_bytes(to, a.shape(), &bytes).map(Some)
}

/// `numpy.datetime_as_string`: the datetimes of `a` as ISO 8601 text, in their own unit, in
/// `unit` (a base such as `h`, cast from theirs by `casting`) or, for `auto`, in the finest that
/// each needs. `utc` adds `Z` to times of day.
///
/// ```
/// use numers::{Array, Casting, DType, datetime::datetime_as_string};
///
/// let a = Array::from_vec(vec![90i64], &[1])?.view_as(DType::parse("M8[m]")?)?;
/// let text = datetime_as_string(&a, Some("auto"), true, Casting::SameKind)?;
/// assert_eq!(text.to_strings()?, ["1970-01-01T01:30Z"]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn datetime_as_string(
    a: &Array,
    unit: Option<&str>,
    utc: bool,
    casting: Casting,
) -> Result<Array> {
    let DType::Datetime(own) = a.dtype() else {
        return Err(Error::Type("input must have type NumPy datetime".into()));
    };
    printable(a)?;
    let auto = unit == Some("auto");
    let to = match unit.filter(|_| !auto) {
        None => None,
        Some(name) => {
            let base = BASES[..Generic as usize].iter().find(|b| b.1 == name);
            let base = base.ok_or_else(|| {
                Error::Type(format!("Invalid datetime unit \"{name}\" in metadata"))
            })?;
            let to = TimeUnit::new(base.0, 1)?;
            if unit_safety(own, to, false) > casting {
                return Err(Error::Type(format!(
                    "Cannot create a datetime string as units '{name}' from a NumPy datetime \
                     with units '{}' according to the rule '{}'",
                    own.base.symbol(),
                    casting.name()
                )));
            }
            Some(to)
        }
    };
    let width = match to {
        _ if auto => 62,
        Some(u) => iso_len(u.base),
        None => iso_len(own.base),
    };
    crate::memory::fits::<String>(a.len())?;
    if !auto && let Some(texts) = plain_texts(a, to.unwrap_or(own), utc, width)? {
        return Ok(texts);
    }
    let mut texts = Vec::with_capacity(a.len());
    a.for_each_scalar(|_, s| {
        let Scalar::Datetime(v, _) = s else { return };
        if v == NAT {
            texts.push("NaT".to_string());
            return;
        }
        let unit = match to {
            _ if auto => TimeUnit {
                base: lossless(Moment::new(v, own)),
                count: 1,
            },
            // NumPy writes weeks as the days they are, not the first day of their week.
            Some(u) if u.base == Week => TimeUnit {
                base: Day,
                count: 1,
            },
            Some(u) => u,
            None => own,
        };
        // Not through a count of `unit`, which may not fit 64 bits.
        let z = if utc && unit.base >= Hour { "Z" } else { "" };
        texts.push(moment_text(Moment::new(v, own), unit) + z);
    })?;
    let to = DType::Str(width);
    let mut bytes = Vec::with_capacity(a.len() * to.size());
    for t in texts {
        crate::strings::write(&Element::Str(t), to, &mut bytes)?;
    }
    Array::from_bytes(to, a.shape(), &bytes)
}

/// `numpy.arange` of datetimes or timedeltas: `start` and `stop` are times (or counts of the unit
/// of `dtype`), `step` a timedelta or a count. Without `start`, timedeltas start at 0; datetimes
/// need one.
pub fn arange(
    start: Option<Scalar>,
    stop: Scalar,
    step: Scalar,
    dtype: Option<DType>,
) -> Result<Array> {
    let dated = matches!(dtype, Some(DType::Datetime(_)))
        || matches!(start.unwrap_or(stop), Scalar::Datetime(..));
    let Some(start) = start else {
        if dated {
            return Err(Error::value(
                "arange requires both a start and a stop for NumPy datetime64 ranges",
            ));
        }
        return arange(Some(Scalar::I64(0)), stop, step, dtype);
    };
    let mut unit = dtype.map_or(TimeUnit::GENERIC, unit_of);
    for s in [start, stop, step] {
        if let Scalar::Datetime(_, u) | Scalar::Timedelta(_, u) = s {
            unit = common_unit(unit, u, !dated)?;
        }
    }
    let bad = |what: &str| Err(Error::Type(format!("arange: {what}")));
    if dtype.is_some_and(|d| !d.is_time()) || matches!(step, Scalar::Datetime(..)) {
        return bad("cannot mix datetimes and numbers this way");
    }
    let count = |s: Scalar, date: bool| -> Result<i64> {
        // Months and years have no length in days, so they do not step through dates.
        let calendar = |u: TimeUnit| matches!(u.base, Year | Month);
        if let Scalar::Timedelta(_, u) = s
            && dated
            && !u.is_generic()
            && !unit.is_generic()
            && calendar(u) != calendar(unit)
        {
            return Err(Error::Type(format!(
                "arange: cannot cast a timedelta64 from metadata {u} to {unit}"
            )));
        }
        let v = match s {
            Scalar::Datetime(v, u) if date => convert_datetime(v, u, unit)?,
            Scalar::Timedelta(v, u) if !date => convert_timedelta(v, u, unit)?,
            s if s.dtype().is_integer() || s.dtype().is_bool() => {
                s.to_i64().ok_or(Error::Overflow)?
            }
            _ => return Err(Error::Type(format!("arange: cannot use {s} here"))),
        };
        if v == NAT {
            return Err(Error::value(
                "arange: cannot use NaT (not-a-time) datetime values",
            ));
        }
        Ok(v)
    };
    let a = count(start, dated)?;
    // For datetimes, a `stop` that is no datetime counts from `start`, as in NumPy.
    let b = match stop {
        Scalar::Datetime(..) => count(stop, true)?,
        _ if dated => a.checked_add(count(stop, false)?).ok_or(Error::Overflow)?,
        _ => count(stop, false)?,
    };
    let step = count(step, false)?;
    if step == 0 {
        return Err(Error::value("arange: step cannot be zero"));
    }
    if dated && unit.is_generic() {
        return Err(Error::value(
            "Cannot convert a NumPy datetime value other than NaT with generic units",
        ));
    }
    let span = i128::from(b) - i128::from(a);
    let n = (span / i128::from(step) + i128::from(span % i128::from(step) != 0)).max(0);
    let n = usize::try_from(n).map_err(|_| Error::Overflow)?;
    crate::memory::fits::<i64>(n)?;
    let v: Vec<i64> = (0..n as i64).map(|i| a + i * step).collect();
    let to = if dated {
        DType::Datetime(unit)
    } else {
        DType::Timedelta(unit)
    };
    Array::from_vec(v, &[n])?.view_as(to)
}

/// One value as arrays and records print it: `'2020-01-01'`, `5`, `'NaT'`.
pub(crate) fn word(s: Scalar) -> String {
    match s {
        Scalar::Datetime(NAT, _) | Scalar::Timedelta(NAT, _) => "'NaT'".to_string(),
        Scalar::Datetime(v, u) => format!("'{}'", format_iso(v, u)),
        Scalar::Timedelta(v, _) => v.to_string(),
        s => s.to_string(),
    }
}

/// The elements of the 1-d `a` as `numpy.array2string` writes them, padded to one width.
pub(crate) fn words(a: &Array, _o: &PrintOptions) -> Result<Vec<String>> {
    let mut v = Vec::with_capacity(a.len());
    a.for_each_scalar(|_, s| v.push(word(s)))?;
    let width = v.iter().map(String::len).max().unwrap_or(0);
    Ok(v.into_iter().map(|w| format!("{w:>width$}")).collect())
}

/// NumPy cannot print a datetime that has no unit, unless it is NaT.
pub(crate) fn printable(a: &Array) -> Result<()> {
    let mut bad = false;
    if matches!(a.dtype(), DType::Datetime(u) if u.is_generic()) {
        a.for_each_scalar(|_, s| bad |= !matches!(s, Scalar::Datetime(NAT, _)))?;
    }
    if bad {
        return Err(Error::value(
            "Cannot convert a NumPy datetime value other than NaT with generic units",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(s: &str) -> TimeUnit {
        TimeUnit::parse(s).unwrap()
    }

    #[test]
    fn calendar_round_trips() {
        for days in (-800_000..800_000)
            .step_by(97)
            .chain([-719_468, 0, 11_016, 18_321])
        {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(18_321), (2020, 2, 29));
        assert_eq!(
            days_from_civil(1600, 3, 1) - days_from_civil(1600, 2, 1),
            29
        );
        assert_eq!(
            days_from_civil(1900, 3, 1) - days_from_civil(1900, 2, 1),
            28
        );
    }

    #[test]
    fn text_round_trips() {
        for s in [
            "2020",
            "1969-12",
            "0001-02-03",
            "2020-02-29T23",
            "1969-12-31T23:59",
            "2020-01-02T03:04:05",
            "1969-12-31T23:59:59.999",
            "2020-01-02T03:04:05.678901",
            "1970-01-01T00:00:00.000000000000000001",
        ] {
            let (v, u) = parse_iso(s, None).unwrap();
            assert_eq!(format_iso(v, u), s);
        }
        for s in [
            "2020-13",
            "2019-02-29",
            "2020-1",
            "2020-01-02T24",
            "x",
            "20",
            "2020-01-02T03:04:05.5x",
        ] {
            assert!(parse_iso(s, None).is_err(), "{s}");
        }
        assert_eq!(parse_iso("NaT", None).unwrap().0, NAT);
    }

    #[test]
    fn conversions_round_down() {
        assert_eq!(convert_datetime(-1, unit("s"), unit("D")).unwrap(), -1);
        assert_eq!(convert_datetime(50, unit("Y"), unit("D")).unwrap(), 18_262);
        assert_eq!(
            convert_datetime(18_262 + 31, unit("D"), unit("M")).unwrap(),
            601
        );
        assert_eq!(
            convert_datetime(i64::MAX, unit("Y"), unit("D")),
            Err(Error::Overflow)
        );
        assert_eq!(convert_datetime(7, unit("D"), unit("2W")).unwrap(), 0);
        assert_eq!(convert_timedelta(-90, unit("s"), unit("m")).unwrap(), -2);
        assert_eq!(convert_timedelta(3, unit("Y"), unit("M")).unwrap(), 36);
        assert_eq!(convert_timedelta(3, unit("Y"), unit("D")).unwrap(), 1095);
        assert_eq!(convert_timedelta(-1, unit("Y"), unit("D")).unwrap(), -366);
        assert_eq!(
            convert_timedelta(1, unit("M"), unit("s")).unwrap(),
            2_629_746
        );
        assert_eq!(convert_timedelta(-1, unit("D"), unit("M")).unwrap(), -1);
        assert_eq!(convert_timedelta(NAT, unit("Y"), unit("D")).unwrap(), NAT);
    }

    #[test]
    fn dates_and_numbers_are_unequal() {
        let d = Array::from_vec(vec![0i64, 1], &[2]).unwrap();
        let d = d.view_as(DType::Datetime(unit("D"))).unwrap();
        let n = Array::from_vec(vec![0i64], &[1]).unwrap();
        let eq = [Input::Array(&d), Input::Array(&n)];
        assert!(ufunc(Ufunc::Equal, &eq, None).is_err());
        let ne = unlike(Ufunc::NotEqual, &d, &n).unwrap().unwrap();
        let ne: Vec<i64> = ne.astype(DType::I64).unwrap().to_vec().unwrap();
        assert_eq!(ne, [1, 1]);
        assert!(unlike(Ufunc::Less, &d, &n).unwrap().is_none());
        assert!(!all_equal(&d, &n, false).unwrap());
    }

    #[test]
    fn arange_and_auto_text() {
        let days = DType::Datetime(unit("D"));
        let a = arange(
            Some(Scalar::I64(5)),
            Scalar::I64(3),
            Scalar::I64(1),
            Some(days),
        )
        .unwrap();
        assert!(arange(None, Scalar::I64(3), Scalar::I64(1), Some(days)).is_err());
        let zero = arange(
            Some(Scalar::I64(5)),
            Scalar::I64(3),
            Scalar::I64(0),
            Some(days),
        );
        assert!(matches!(zero, Err(Error::Value(_))));
        assert_eq!(
            a.view_as(DType::I64).unwrap().to_vec::<i64>().unwrap(),
            [5, 6, 7]
        );
        let start = Scalar::Datetime(10, unit("D"));
        let a = arange(
            Some(start),
            Scalar::Timedelta(36, unit("h")),
            Scalar::Timedelta(12, unit("h")),
            None,
        );
        let a = a.unwrap();
        assert_eq!(a.dtype(), DType::Datetime(unit("h")));
        assert_eq!(
            a.view_as(DType::I64).unwrap().to_vec::<i64>().unwrap(),
            [240, 252, 264]
        );
        assert_eq!(lossless(Moment::new(5, unit("h"))), Minute);
        assert_eq!(lossless(Moment::new(5, unit("D"))), Day);
        assert_eq!(lossless(Moment::new(1500, unit("ms"))), Milli);
    }

    #[test]
    fn ufuncs_keep_nat_and_join_units() {
        let t = |v: Vec<i64>, u: &str| {
            Array::from_vec(v, &[2])
                .unwrap()
                .view_as(DType::Timedelta(unit(u)))
                .unwrap()
        };
        let (a, b) = (t(vec![-7, NAT], "s"), t(vec![500, 1], "ms"));
        let s = ufunc(Ufunc::Add, &[Input::Array(&a), Input::Array(&b)], None).unwrap();
        assert_eq!(s.dtype(), DType::Timedelta(unit("ms")));
        assert_eq!(
            s.view_as(DType::I64).unwrap().to_vec::<i64>().unwrap(),
            [-6500, NAT]
        );
        let r = ufunc(
            Ufunc::Remainder,
            &[Input::Array(&a), Input::Array(&b)],
            None,
        )
        .unwrap();
        assert_eq!(
            r.view_as(DType::I64).unwrap().to_vec::<i64>().unwrap(),
            [0, NAT]
        );
        let q = ufunc(
            Ufunc::FloorDivide,
            &[Input::Array(&a), Input::Array(&t(vec![3000, 1], "ms"))],
            None,
        );
        assert_eq!(q.unwrap().to_vec::<i64>().unwrap(), [-3, 0]);
        assert!(
            ufunc(
                Ufunc::Add,
                &[Input::Array(&t(vec![1, 1], "Y")), Input::Array(&a)],
                None
            )
            .is_err()
        );
        let nat = isnat(&a)
            .unwrap()
            .astype(DType::I64)
            .unwrap()
            .to_vec::<i64>()
            .unwrap();
        assert_eq!(nat, [0, 1]);
    }
}

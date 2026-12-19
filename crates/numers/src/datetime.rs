//! Datetimes and timedeltas (`M8[s]`, `m8[ms]`): their units, the proleptic Gregorian calendar,
//! ISO 8601 text, and NumPy's rules for joining units.
//!
//! The functions at the end are where the rest of the library hands over arrays of these dtypes
//! (see [`crate::element`]).

#![forbid(unsafe_code)]

use std::fmt;

use crate::dtype::{Casting, DType};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::print::PrintOptions;
use crate::reduce::{ReduceOptions, Reduction};
use crate::ufunc::{Input, Ufunc};
use crate::{Array, Scalar};

/// "Not a time", the NaN of both dtypes.
pub const NAT: i64 = i64::MIN;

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
    if body.is_some() && s.starts_with(swapped) {
        return Err(Error::NotImplemented("dtypes in non-native byte order"));
    }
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
    if to.is_generic() || calendar(from) != calendar(to) {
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
    if divides {
        Casting::Safe
    } else {
        Casting::SameKind
    }
}

fn bad_text(text: &str, at: usize) -> Error {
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
// ponytail: no "now"/"today" and no time zones; both raise.
pub fn parse_iso(text: &str, unit: Option<TimeUnit>) -> Result<(i64, TimeUnit)> {
    let unit = unit.filter(|u| !u.is_generic());
    let s = text.trim_matches(|c: char| c.is_ascii_whitespace());
    if s.is_empty() || s.eq_ignore_ascii_case("nat") {
        return Ok((NAT, unit.unwrap_or(TimeUnit::GENERIC)));
    }
    if s.eq_ignore_ascii_case("now") || s.eq_ignore_ascii_case("today") {
        return Err(Error::NotImplemented("datetimes of the current time"));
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
    if !(4..=18).contains(&len) || (len > 4 && at == 0 && b.len() == len) {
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
                "Month out of range in datetime string \"{text}\" at position {start}"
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
                "Day out of range in datetime string \"{text}\" at position {start}"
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
                    "{name} out of range in datetime string \"{text}\" at position {start}"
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
    let m = Moment::new(value, unit);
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

/// Every cast to or from these dtypes except those with strings and records.
/// Here: between units of one dtype. The datetime work adds numbers and `bool` (NaT is true).
pub(crate) fn cast(src: &Array, to: DType) -> Result<Array> {
    let from = src.dtype();
    let convert = match (from, to) {
        (DType::Datetime(_), DType::Datetime(_)) => convert_datetime,
        (DType::Timedelta(_), DType::Timedelta(_)) => convert_timedelta,
        _ => {
            return Err(Error::NotImplemented(
                "casts between datetimes or timedeltas and numbers",
            ));
        }
    };
    let (DType::Datetime(u) | DType::Timedelta(u)) = from else {
        unreachable!("matched above");
    };
    let (DType::Datetime(v) | DType::Timedelta(v)) = to else {
        unreachable!("matched above");
    };
    let ints = src.view_as(DType::I64)?;
    let mut out = Vec::with_capacity(src.len());
    for x in ints.to_vec::<i64>().ok_or(Error::InvalidValue)? {
        out.push(convert(x, u, v)?);
    }
    Array::from_vec(out, src.shape())?.view_as(to)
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

/// `op` on operands of which at least one is of this family and none a string or record;
/// `dtype` is the `dtype=` of the call. Returns a new array of the broadcast shape.
pub(crate) fn ufunc(op: Ufunc, args: &[Input], _dtype: Option<DType>) -> Result<Array> {
    crate::element::no_ufunc(op, args)
}

/// `what` over `axes` of an array of this family.
pub(crate) fn reduce(
    a: &Array,
    what: Reduction,
    _axes: Option<&[isize]>,
    _opts: ReduceOptions<'_>,
) -> Result<Array> {
    crate::element::no_reduction(a, what)
}

/// The running sum or product of an array of this family.
pub(crate) fn cumulate(a: &Array, _axis: Option<isize>, _opts: ReduceOptions<'_>) -> Result<Array> {
    Err(Error::NotYet {
        op: "cumulative sums",
        dtype: a.dtype(),
    })
}

/// For each of `arrays`, which have one dtype, an array of numbers that compare as the elements
/// do: sorting, searching and `unique` work on these.
pub(crate) fn ranks(arrays: &[&Array]) -> Result<Vec<Array>> {
    Err(Error::NotYet {
        op: "sorting and searching",
        dtype: arrays[0].dtype(),
    })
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
        assert!(convert_timedelta(3, unit("Y"), unit("D")).is_err());
        assert_eq!(convert_timedelta(NAT, unit("Y"), unit("D")).unwrap(), NAT);
    }
}

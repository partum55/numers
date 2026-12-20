//! Business days (`numpy.busday_offset`, `busday_count`, `is_busday`, `busdaycalendar`): which
//! days of the week count, and the holidays that do not.

#![forbid(unsafe_code)]

use crate::Array;
use crate::datetime::{NAT, TimeUnit, cast_text};
use crate::dtype::{Casting, DType};
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::layout::broadcast_many;

/// The day of the week of a day from 1970, Monday 0: 1970-01-01 was a Thursday.
fn weekday(day: i64) -> usize {
    (day + 3).rem_euclid(7) as usize
}

/// What `roll=` does with a date that is no business day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roll {
    Raise,
    Nat,
    Forward,
    Backward,
    ModifiedFollowing,
    ModifiedPreceding,
}

impl Roll {
    /// NumPy's names: `raise`, `nat`, `forward` (`following`), `backward` (`preceding`),
    /// `modifiedfollowing`, `modifiedpreceding`.
    pub fn parse(name: &str) -> Result<Roll> {
        Ok(match name {
            "raise" => Roll::Raise,
            "nat" => Roll::Nat,
            "forward" | "following" => Roll::Forward,
            "backward" | "preceding" => Roll::Backward,
            "modifiedfollowing" => Roll::ModifiedFollowing,
            "modifiedpreceding" => Roll::ModifiedPreceding,
            _ => {
                return Err(Error::Value(format!(
                    "Invalid business day roll parameter \"{name}\""
                )));
            }
        })
    }
}

/// The days of the week that count, and the holidays: `numpy.busdaycalendar`.
///
/// ```
/// use numers::busday::BusdayCalendar;
///
/// let cal = BusdayCalendar::new(BusdayCalendar::parse_weekmask("Mon Tue Wed Thu Fri")?, &[])?;
/// // 2020-01-01 is a Wednesday, 18262 days from 1970.
/// assert!(cal.is_busday(18_262) && !cal.is_busday(18_265));
/// assert_eq!(cal.count(18_262, 18_262 + 31)?, 23);
/// # Ok::<(), numers::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusdayCalendar {
    weekmask: [bool; 7],
    /// Sorted, without NaT, repeats and days that the weekmask leaves out.
    holidays: Vec<i64>,
}

impl BusdayCalendar {
    /// The calendar of these weekdays (Monday first) and holidays, which come in any order.
    pub fn new(weekmask: [bool; 7], holidays: &[i64]) -> Result<Self> {
        if !weekmask.contains(&true) {
            return Err(Error::value(
                "Cannot construct a numpy.busdaycal with a weekmask of all zeros",
            ));
        }
        let mut days: Vec<i64> = holidays
            .iter()
            .copied()
            .filter(|&d| d != NAT && weekmask[weekday(d)])
            .collect();
        days.sort_unstable();
        days.dedup();
        Ok(BusdayCalendar {
            weekmask,
            holidays: days,
        })
    }

    /// Reads `1111100` or `Mon Tue Wed Thu Fri` (spaces optional).
    pub fn parse_weekmask(text: &str) -> Result<[bool; 7]> {
        let bad = || Error::Value(format!("Invalid business day weekmask string \"{text}\""));
        let mut mask = [false; 7];
        if text.len() == 7 && text.bytes().all(|c| c == b'0' || c == b'1') {
            for (m, c) in mask.iter_mut().zip(text.bytes()) {
                *m = c == b'1';
            }
            return Ok(mask);
        }
        const NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
        let mut rest = text.trim_start();
        while !rest.is_empty() {
            let day = NAMES
                .iter()
                .position(|n| rest.starts_with(n))
                .ok_or_else(bad)?;
            mask[day] = true;
            rest = rest[3..].trim_start();
        }
        Ok(mask)
    }

    /// The days of the week that count, Monday first.
    pub fn weekmask(&self) -> [bool; 7] {
        self.weekmask
    }

    /// The holidays that fall on days of the weekmask, in order, as days from 1970.
    pub fn holidays(&self) -> &[i64] {
        &self.holidays
    }

    fn holiday(&self, day: i64) -> bool {
        self.holidays.binary_search(&day).is_ok()
    }

    /// Whether `day` (from 1970) is a business day; NaT is not.
    pub fn is_busday(&self, day: i64) -> bool {
        day != NAT && self.weekmask[weekday(day)] && !self.holiday(day)
    }

    /// Business days in `[begin, end)`; when `end` comes first, minus those in `[end + 1, begin + 1)`.
    pub fn count(&self, begin: i64, end: i64) -> Result<i64> {
        if begin == NAT || end == NAT {
            return Err(Error::value(
                "Cannot compute a business day count with a NaT (not-a-time) date",
            ));
        }
        let (from, to, sign) = if begin > end {
            (end + 1, begin + 1, -1)
        } else {
            (begin, end, 1)
        };
        let per_week = self.weekmask.iter().filter(|&&b| b).count() as i64;
        let weeks = (to - from) / 7;
        let mut n = weeks * per_week;
        let mut day = from + weeks * 7;
        while day < to {
            n += i64::from(self.weekmask[weekday(day)]);
            day += 1;
        }
        let first = self.holidays.partition_point(|&h| h < from);
        let last = self.holidays.partition_point(|&h| h < to);
        Ok(sign * (n - (last - first) as i64))
    }

    /// `date` rolled to a business day by `roll`, then moved by `offset` business days.
    pub fn offset(&self, date: i64, offset: i64, roll: Roll) -> Result<i64> {
        if date == NAT {
            return match roll {
                Roll::Raise => Err(Error::value("NaT input in busday_offset")),
                _ => Ok(NAT),
            };
        }
        let mut date = date;
        if !self.is_busday(date) {
            let step = |mut d: i64, by: i64| {
                loop {
                    d += by;
                    if self.is_busday(d) {
                        return d;
                    }
                }
            };
            let month = |d: i64| crate::datetime::convert_datetime(d, day_unit(), month_unit());
            date = match roll {
                Roll::Raise => return Err(Error::value("Non-business day date in busday_offset")),
                Roll::Nat => return Ok(NAT),
                Roll::Forward => step(date, 1),
                Roll::Backward => step(date, -1),
                Roll::ModifiedFollowing => {
                    let d = step(date, 1);
                    if month(d)? == month(date)? {
                        d
                    } else {
                        step(date, -1)
                    }
                }
                Roll::ModifiedPreceding => {
                    let d = step(date, -1);
                    if month(d)? == month(date)? {
                        d
                    } else {
                        step(date, 1)
                    }
                }
            };
        }
        let per_week = self.weekmask.iter().filter(|&&b| b).count() as i64;
        let h = &self.holidays;
        let mut offset = offset;
        if offset > 0 {
            let begin = h.partition_point(|&x| x < date);
            date += offset / per_week * 7;
            offset %= per_week;
            // Holidays jumped over are made up for.
            let end = h.partition_point(|&x| x <= date);
            offset += (end - begin) as i64;
            while offset > 0 {
                date += 1;
                if self.is_busday(date) {
                    offset -= 1;
                }
            }
        } else if offset < 0 {
            let end = h.partition_point(|&x| x <= date);
            date += offset / per_week * 7;
            offset %= per_week;
            let begin = h.partition_point(|&x| x < date);
            offset -= (end - begin) as i64;
            while offset < 0 {
                date -= 1;
                if self.is_busday(date) {
                    offset += 1;
                }
            }
        }
        Ok(date)
    }
}

fn day_unit() -> TimeUnit {
    TimeUnit::new(crate::TimeBase::Day, 1).expect("valid")
}

fn month_unit() -> TimeUnit {
    TimeUnit::new(crate::TimeBase::Month, 1).expect("valid")
}

/// `dates` as days from 1970: strings are read, and datetimes must cast safely to `M8[D]`.
pub fn days(dates: &Array) -> Result<Array> {
    let to = DType::Datetime(day_unit());
    let dates = if dates.dtype().is_text() {
        cast_text(dates, DType::Datetime(TimeUnit::GENERIC))?
    } else {
        dates.clone()
    };
    let from = dates.dtype();
    let safe = crate::element::cast_safety(from, to).is_some_and(|c| c <= Casting::Safe);
    if !safe {
        return Err(Error::Type(format!(
            "Iterator operand 0 dtype could not be cast from dtype('{}') to dtype('{}') \
             according to the rule 'safe'",
            from.typestr(),
            to.typestr()
        )));
    }
    dates.astype(to)
}

fn day_values(dates: &Array, shape: &[usize]) -> Result<Vec<i64>> {
    let d = days(dates)?.view_as(DType::I64)?;
    d.broadcast_to(shape)?.to_vec().ok_or(Error::InvalidValue)
}

/// `numpy.busday_offset`: each of `dates` rolled, then moved by `offsets` (cut to integers).
pub fn busday_offset(
    dates: &Array,
    offsets: &Array,
    roll: Roll,
    cal: &BusdayCalendar,
) -> Result<Array> {
    let shape = broadcast_many(&[dates.shape(), offsets.shape()])?.to_vec();
    let d = day_values(dates, &shape)?;
    let o: Vec<i64> = offsets
        .astype(DType::I64)?
        .broadcast_to(&shape)?
        .to_vec()
        .ok_or(Error::InvalidValue)?;
    let v = d
        .into_iter()
        .zip(o)
        .map(|(d, o)| cal.offset(d, o, roll))
        .collect::<Result<Vec<_>>>()?;
    Array::from_vec(v, &shape)?.view_as(DType::Datetime(day_unit()))
}

/// `numpy.busday_count`: business days from each of `begin` up to `end`.
pub fn busday_count(begin: &Array, end: &Array, cal: &BusdayCalendar) -> Result<Array> {
    let shape = broadcast_many(&[begin.shape(), end.shape()])?.to_vec();
    let (b, e) = (day_values(begin, &shape)?, day_values(end, &shape)?);
    let v = b
        .into_iter()
        .zip(e)
        .map(|(b, e)| cal.count(b, e))
        .collect::<Result<Vec<_>>>()?;
    Array::from_vec(v, &shape)
}

/// `numpy.is_busday`: whether each of `dates` is a business day.
pub fn is_busday(dates: &Array, cal: &BusdayCalendar) -> Result<Array> {
    let d = day_values(dates, dates.shape())?;
    let v: Vec<RawBool> = d
        .into_iter()
        .map(|d| RawBool::from(cal.is_busday(d)))
        .collect();
    Array::from_vec(v, dates.shape())
}

#[cfg(test)]
mod tests {
    use super::*;

    const JAN1: i64 = 18_262; // 2020-01-01, a Wednesday

    #[test]
    fn counts_and_offsets_as_numpy() {
        let week =
            BusdayCalendar::new(BusdayCalendar::parse_weekmask("1111100").unwrap(), &[]).unwrap();
        assert_eq!(week.count(JAN1, JAN1 + 31).unwrap(), 23);
        assert_eq!(week.count(JAN1 + 31, JAN1).unwrap(), -22);
        assert_eq!(week.offset(JAN1 + 3, 0, Roll::Forward).unwrap(), JAN1 + 5);
        assert_eq!(week.offset(JAN1 + 3, -1, Roll::Backward).unwrap(), JAN1 + 1);
        assert!(week.offset(JAN1 + 3, 1, Roll::Raise).is_err());
        assert_eq!(week.offset(JAN1, -5, Roll::Raise).unwrap(), JAN1 - 7);
        // 2020-02-29 is a Saturday; the next business day is in March.
        assert_eq!(
            week.offset(JAN1 + 59, 0, Roll::ModifiedFollowing).unwrap(),
            JAN1 + 58
        );
        let holidays =
            BusdayCalendar::new(week.weekmask(), &[JAN1 + 2, JAN1 + 1, NAT, JAN1 + 3]).unwrap();
        assert_eq!(holidays.holidays(), [JAN1 + 1, JAN1 + 2]);
        assert_eq!(holidays.offset(JAN1, 1, Roll::Raise).unwrap(), JAN1 + 5);
        assert_eq!(holidays.offset(JAN1 + 5, -1, Roll::Raise).unwrap(), JAN1);
        assert!(BusdayCalendar::new([false; 7], &[]).is_err());
        assert_eq!(
            BusdayCalendar::parse_weekmask("MonTue Wed").unwrap(),
            [true, true, true, false, false, false, false]
        );
    }
}

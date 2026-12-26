//! Business days (`numpy.busday_offset`, `busday_count`, `is_busday`, `busdaycalendar`): which
//! days of the week count, and the holidays that do not.

#![forbid(unsafe_code)]

use crate::Array;
use crate::array::ArrayMut;
use crate::datetime::{NAT, TimeUnit};
use crate::dtype::{Casting, DType};
use crate::error::{Error, Result};
use crate::kernels::element::RawBool;
use crate::layout::broadcast_many;

/// The day of the week of a day from 1970, Monday 0: 1970-01-01 was a Thursday.
fn weekday(day: i64) -> usize {
    (day + 3).rem_euclid(7) as usize
}

/// A weekmask as NumPy takes it: text such as `1111100` or `Mon Tue`, or 7 values that are true
/// for the days that count.
#[derive(Clone, Copy, Debug)]
pub enum Weekmask<'a> {
    Text(&'a str),
    Array(&'a Array),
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

    /// `numpy.busdaycalendar(weekmask, holidays)`: the weekmask as text or 7 truth values
    /// (Monday first, `1111100` if `None`), the holidays as dates that cast safely to days.
    pub fn from_args(weekmask: Option<Weekmask<'_>>, holidays: Option<&Array>) -> Result<Self> {
        let mask = match weekmask {
            None => [true, true, true, true, true, false, false],
            Some(Weekmask::Text(t)) => Self::parse_weekmask(t)?,
            Some(Weekmask::Array(a)) => {
                if a.ndim() != 1 || a.len() != 7 {
                    return Err(Error::value(
                        "A business day weekmask array must have length 7",
                    ));
                }
                let v: Vec<RawBool> = a.astype(DType::Bool)?.to_vec().ok_or(Error::InvalidValue)?;
                std::array::from_fn(|i| bool::from(v[i]))
            }
        };
        let days = match holidays {
            None => Vec::new(),
            Some(h) => {
                let to = DType::Datetime(day_unit());
                if !crate::can_cast(h.dtype(), to, Casting::Safe) {
                    return Err(Error::value(
                        "Cannot safely convert provided holidays input into an array of dates",
                    ));
                }
                h.astype(to)?
                    .view_as(DType::I64)?
                    .to_vec()
                    .ok_or(Error::InvalidValue)?
            }
        };
        Self::new(mask, &days)
    }

    /// The calendar of a business day function named `func`: `busdaycal`, or else the one of
    /// `weekmask` and `holidays`; not both.
    pub fn choose(
        weekmask: Option<Weekmask<'_>>,
        holidays: Option<&Array>,
        busdaycal: Option<&BusdayCalendar>,
        func: &str,
    ) -> Result<Self> {
        match busdaycal {
            None => Self::from_args(weekmask, holidays),
            Some(_) if weekmask.is_some() || holidays.is_some() => Err(Error::Value(format!(
                "Cannot supply both the weekmask/holidays and the busdaycal parameters to {func}()"
            ))),
            Some(c) => Ok(c.clone()),
        }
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

    /// How many days [`BusdayCalendar::offset`] moves a date of each day of the week, where that is
    /// all that counts: without holidays, and rolled one way.
    fn moves(&self, offset: i64, roll: Roll) -> Result<Option<[i64; 7]>> {
        let one_way = matches!(roll, Roll::Forward | Roll::Backward);
        if !self.holidays.is_empty() || !one_way || offset.unsigned_abs() > 1 << 40 {
            return Ok(None);
        }
        let mut moves = [0; 7];
        for day in 0..7 {
            moves[weekday(day)] = self.offset(day, offset, roll)? - day;
        }
        Ok(Some(moves))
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

/// `dates`, operand `at` of the call, as days from 1970: they must cast safely to `M8[D]`.
pub fn days(dates: &Array, at: usize) -> Result<Array> {
    let to = DType::Datetime(day_unit());
    let from = dates.dtype();
    if !crate::can_cast(from, to, Casting::Safe) {
        return Err(Error::Type(format!(
            "Iterator operand {at} dtype could not be cast from dtype('{}') to dtype('{}') \
             according to the rule 'safe'",
            from.typestr(),
            to.typestr()
        )));
    }
    dates.astype(to)
}

fn day_values(dates: &Array, at: usize, shape: &[usize]) -> Result<Vec<i64>> {
    let d = days(dates, at)?.view_as(DType::I64)?;
    d.broadcast_to(shape)?.to_vec().ok_or(Error::InvalidValue)
}

/// The broadcast shape of `inputs` and of `out`, operand `at`, which must hold it and take the
/// result dtype `dtype` by the `safe` rule, as NumPy's iterator has it.
fn out_shape(
    inputs: &[&[usize]],
    out: Option<&Array>,
    at: usize,
    dtype: DType,
) -> Result<Vec<usize>> {
    let Some(o) = out else {
        return Ok(broadcast_many(inputs)?.to_vec());
    };
    if !crate::can_cast(dtype, o.dtype(), Casting::Safe) {
        return Err(Error::Type(format!(
            "Iterator requested dtype could not be cast from dtype({}) to dtype({}), the \
             operand {at} dtype, according to the rule 'safe'",
            dtype.repr_text(),
            o.dtype().repr_text()
        )));
    }
    let mut all = inputs.to_vec();
    all.push(o.shape());
    if broadcast_many(&all)?.to_vec() != o.shape() {
        return Err(Error::ShapeMismatch);
    }
    Ok(o.shape().to_vec())
}

/// `r` written to `out`, if given.
fn stored(r: Array, out: Option<&Array>) -> Result<Array> {
    match out {
        Some(o) => {
            crate::manip::copyto(ArrayMut::alias(o), &r, Casting::Safe, None)?;
            Ok(o.clone())
        }
        None => Ok(r),
    }
}

/// `numpy.busday_offset`: each of `dates` rolled, then moved by `offsets` (integers, or numbers
/// that cast safely to them), into `out` if given.
pub fn busday_offset(
    dates: &Array,
    offsets: &Array,
    roll: Roll,
    cal: &BusdayCalendar,
    out: Option<ArrayMut<'_>>,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    if !crate::can_cast(offsets.dtype(), DType::I64, Casting::Safe) {
        return Err(Error::Type(format!(
            "Cannot cast array data from dtype({}) to dtype('int64') according to the rule \
             'safe'",
            offsets.dtype().repr_text()
        )));
    }
    let to = DType::Datetime(day_unit());
    let shape = out_shape(&[dates.shape(), offsets.shape()], out, 2, to)?;
    if offsets.len() == 1
        && let Some(by) = offsets.item_flat(0)?.to_i64()
        && let Some(moves) = cal.moves(by, roll)?
    {
        let d = days(dates, 0)?.view_as(DType::I64)?.broadcast_to(&shape)?;
        // Far from where the calendar overflows; other dates go through the checks below.
        const FAR: i64 = 1 << 50;
        let moved = d.map_binary_checked(
            &Array::from_scalar(crate::Scalar::I64(FAR))?,
            |d: i64, _: i64| match d {
                NAT => NAT,
                d => d.wrapping_add(moves[weekday(d)]),
            },
            |d, far, _| (d == NAT) | (d < far) & (d > -far),
        )?;
        if let Some(moved) = moved {
            return stored(moved.view_as(to)?, out);
        }
    }
    let d = day_values(dates, 0, &shape)?;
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
    stored(Array::from_vec(v, &shape)?.view_as(to)?, out)
}

/// `numpy.busday_count`: business days from each of `begin` up to `end`, into `out` if given.
pub fn busday_count(
    begin: &Array,
    end: &Array,
    cal: &BusdayCalendar,
    out: Option<ArrayMut<'_>>,
) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    let shape = out_shape(&[begin.shape(), end.shape()], out, 2, DType::I64)?;
    let (b, e) = (day_values(begin, 0, &shape)?, day_values(end, 1, &shape)?);
    let v = b
        .into_iter()
        .zip(e)
        .map(|(b, e)| cal.count(b, e))
        .collect::<Result<Vec<_>>>()?;
    stored(Array::from_vec(v, &shape)?, out)
}

/// `numpy.is_busday`: whether each of `dates` is a business day, into `out` if given.
pub fn is_busday(dates: &Array, cal: &BusdayCalendar, out: Option<ArrayMut<'_>>) -> Result<Array> {
    let out = out.map(ArrayMut::get);
    let shape = out_shape(&[dates.shape()], out, 1, DType::Bool)?;
    let d = day_values(dates, 0, &shape)?;
    let v: Vec<RawBool> = d
        .into_iter()
        .map(|d| RawBool::from(cal.is_busday(d)))
        .collect();
    stored(Array::from_vec(v, &shape)?, out)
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
        // Any true value counts, as NumPy casts the weekmask to bool.
        let mask = Array::from_vec(vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5], &[7]).unwrap();
        let cal = BusdayCalendar::from_args(Some(Weekmask::Array(&mask)), None).unwrap();
        assert_eq!(cal.weekmask(), [true, true, true, true, true, false, true]);
        let both = BusdayCalendar::choose(None, Some(&mask), Some(&cal), "busday_count");
        assert!(both.is_err());
        let hours = Array::from_vec(vec![1i64], &[1])
            .unwrap()
            .view_as(DType::parse("M8[h]").unwrap())
            .unwrap();
        assert!(BusdayCalendar::from_args(None, Some(&hours)).is_err());
        let mut small = Array::zeros(DType::I32, &[], crate::Order::C).unwrap();
        let day = Array::from_vec(vec![JAN1], &[]).unwrap();
        let day = day.view_as(DType::parse("M8[D]").unwrap()).unwrap();
        assert!(busday_count(&day, &day, &cal, Some(small.writer().unwrap())).is_err());
        assert_eq!(
            BusdayCalendar::parse_weekmask("MonTue Wed").unwrap(),
            [true, true, true, false, false, false, false]
        );
    }
}

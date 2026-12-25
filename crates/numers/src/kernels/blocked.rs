//! Matrix decompositions in blocks of columns on numers' own threads.
//!
//! faer's decompositions on several threads hand out many small jobs, one after another, to
//! rayon's pool, whose threads fall asleep in between: on 4 cores they were no faster than on one
//! thread. Here each step is a single round of [`par::each`]: every thread updates a block of the
//! columns that are left, and one of them goes on to factor the next block of columns, which the
//! following step needs (LAPACK users know this as lookahead). The arithmetic within a block is
//! faer's, on one thread. The blocks do not depend on the number of threads, nor does the result.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::lu::partial_pivoting as plu;
use faer::linalg::qr::no_pivoting as qr_np;
use faer::linalg::{cholesky::llt, evd, householder, matmul, triangular_solve as tri};
use faer::traits::ComplexField;
use faer::traits::math_utils::{one, zero};
use faer::{Accum, Conj, Mat, MatMut, MatRef, Par, Side};

use super::columns;
use super::par::{self, OnCores};

/// Columns that are factored at once.
const BLOCK: usize = 48;

/// Columns of a piece of the update that follows.
const WIDTH: usize = 64;

/// Side from which a matrix is worth more than one thread.
pub(crate) const FROM: usize = 192;

/// Whether a matrix of `n` columns should be decomposed here: it is large and there are threads.
pub(crate) fn pays_off(n: usize) -> bool {
    let _cores = OnCores::only();
    n >= FROM && par::count_for(2, 1) > 1
}

fn scratch(req: StackReq) -> MemBuffer {
    MemBuffer::new(req)
}

/// `m` cut into blocks of `width` columns, each with the number of its first.
fn blocks_of<T>(m: MatMut<'_, T>, width: usize) -> Vec<(usize, MatMut<'_, T>)> {
    let mut out = Vec::with_capacity(m.ncols().div_ceil(width));
    let (mut rest, mut at) = (m, 0);
    while rest.ncols() > 0 {
        let n = width.min(rest.ncols());
        let (part, tail) = rest.split_at_col_mut(n);
        out.push((at, part));
        rest = tail;
        at += n;
    }
    out
}

/// The `m` by `n` matrix whose rows follow each other in `s`.
pub(crate) fn from_rows<T: ComplexField + Copy>(s: &[T], m: usize, n: usize) -> Mat<T> {
    assert!(s.len() == m * n);
    let rows = MatRef::from_row_major_slice(s, m, n);
    if m * n < COPY {
        return rows.to_owned();
    }
    let mut out = Mat::<T>::zeros(m, n);
    crate::storage::advise_huge(out.as_ptr_mut().cast(), n * size_of_val(&out[(0, 0)]) * m);
    par::each(blocks_of(out.as_mut(), WIDTH), |_, (first, mut part)| {
        part.copy_from(rows.subcols(first, part.ncols()));
    });
    out
}

/// Writes the elements of `m` to `out`, row after row.
pub(crate) fn to_rows<T: ComplexField + Copy>(out: &mut [T], m: MatRef<'_, T>) {
    let n = m.ncols();
    assert!(out.len() == m.nrows() * n);
    if n == 0 {
        return;
    }
    let threads = out.len() >= COPY;
    par::chunks(out, n, 1, threads, |first, part| {
        let rows = part.len() / n;
        MatMut::from_row_major_slice_mut(part, rows, n).copy_from(m.subrows(first, rows));
    });
}

/// Elements from which [`from_rows`] and [`to_rows`] take threads.
const COPY: usize = 1 << 17;

/// What a round of threads leaves for the next: the rows that a block of columns swapped.
type Moves = Vec<(usize, usize)>;

/// `L` and `U` of the block of columns `a`, in place, and which rows (from the second of each
/// pair) its pivots brought where.
fn lu_block<T: ComplexField>(a: MatMut<'_, T>) -> Moves {
    let (m, n) = (a.nrows(), a.ncols());
    let (mut to, mut from) = (vec![0usize; m], vec![0usize; m]);
    let req = plu::factor::lu_in_place_scratch::<usize, T>(m, n, Par::Seq, Default::default());
    plu::factor::lu_in_place(
        a,
        &mut to,
        &mut from,
        Par::Seq,
        MemStack::new(&mut scratch(req)),
        Default::default(),
    );
    to.into_iter()
        .enumerate()
        .filter(|&(i, row)| i != row)
        .collect()
}

fn move_rows<T: ComplexField>(mut a: MatMut<'_, T>, moves: &Moves, held: &mut Vec<T>) {
    for j in 0..a.ncols() {
        let mut col = a.as_mut().col_mut(j);
        held.clear();
        held.extend(moves.iter().map(|&(_, from)| col[from].clone()));
        for (&(to, _), x) in moves.iter().zip(held.drain(..)) {
            col[to] = x;
        }
    }
}

/// `L` and `U` of a square matrix with partial pivoting, in place. Row `i` of `L @ U` is row
/// `forward[i]` of the matrix.
pub(crate) fn lu<T: ComplexField>(mut a: MatMut<'_, T>, forward: &mut [usize]) {
    let _cores = OnCores::only();
    let n = a.nrows();
    let mut steps: Vec<Moves> = Vec::with_capacity(n.div_ceil(BLOCK));
    steps.push(lu_block(a.as_mut().subcols_mut(0, BLOCK.min(n))));
    let mut k = 0;
    while k + BLOCK < n {
        // Columns `k..next` are factored, and their moves are the last of `steps`.
        let next = k + BLOCK;
        let moves = &steps[steps.len() - 1];
        let (left, right) = a.as_mut().subrows_mut(k, n - k).split_at_col_mut(next);
        let done = left.as_ref().subcols(k, BLOCK);
        let (l11, l21) = done.split_at_row(BLOCK);
        let update = |mut part: MatMut<'_, T>| {
            move_rows(part.as_mut(), moves, &mut Vec::new());
            let (mut u12, a22) = part.split_at_row_mut(BLOCK);
            tri::solve_unit_lower_triangular_in_place(l11, u12.as_mut(), Par::Seq);
            let minus = -one::<T>();
            matmul::matmul(a22, Accum::Add, l21, u12.as_ref(), minus, Par::Seq);
        };
        let (ahead, rest) = right.split_at_col_mut(BLOCK.min(n - next));
        let mut pieces = vec![(0, ahead)];
        pieces.extend(blocks_of(rest, WIDTH));
        let mut found = par::each(pieces, |i, (_, mut part)| {
            update(part.as_mut());
            (i == 0).then(|| lu_block(part.split_at_row_mut(BLOCK).1))
        });
        steps.push(found.swap_remove(0).unwrap_or_default());
        k = next;
    }
    // The rows of the finished blocks still lie as they did when those were factored.
    par::each(blocks_of(a, BLOCK), |i, (_, part)| {
        let mut part = part;
        let mut held = Vec::new();
        for (step, moves) in steps.iter().enumerate().skip(i + 1) {
            let top = step * BLOCK;
            move_rows(part.as_mut().subrows_mut(top, n - top), moves, &mut held);
        }
    });
    for (i, row) in forward.iter_mut().enumerate() {
        *row = i;
    }
    let mut held = Vec::new();
    for (step, moves) in steps.iter().enumerate() {
        let part = &mut forward[step * BLOCK..];
        held.clear();
        held.extend(moves.iter().map(|&(_, from)| part[from]));
        for (&(to, _), &row) in moves.iter().zip(&held) {
            part[to] = row;
        }
    }
}

/// Replaces `b` by the solution of `A @ x = b`, where [`lu`] made `lu` and `forward` of `A`.
pub(crate) fn lu_solve<T: ComplexField>(lu: MatRef<'_, T>, forward: &[usize], b: MatMut<'_, T>) {
    let _cores = OnCores::only();
    par::each(blocks_of(b, WIDTH), |_, (_, mut part)| {
        let mut held = Vec::with_capacity(forward.len());
        for j in 0..part.ncols() {
            let col = part.as_mut().col_mut(j);
            held.clear();
            held.extend(forward.iter().map(|&row| col[row].clone()));
            for (x, value) in col.iter_mut().zip(held.drain(..)) {
                *x = value;
            }
        }
        tri::solve_unit_lower_triangular_in_place(lu, part.as_mut(), Par::Seq);
        tri::solve_upper_triangular_in_place(lu, part, Par::Seq);
    });
}

/// The inverse of the matrix whose [`lu`] this is; its row `i` became row `backward[i]`.
pub(crate) fn lu_inverse<T: ComplexField>(lu: MatRef<'_, T>, backward: &[usize]) -> Mat<T> {
    let _cores = OnCores::only();
    let n = lu.nrows();
    // `inverse(L)` for the columns of the identity in their own order: above its diagonal it is
    // zero, so that column `j` starts at row `j`. The columns then go where the pivots put them.
    let mut out = Mat::<T>::zeros(n, n);
    par::each(blocks_of(out.as_mut(), WIDTH), |_, (first, mut part)| {
        for j in 0..part.ncols() {
            part[(first + j, j)] = one::<T>();
        }
        let below = lu.submatrix(first, first, n - first, n - first);
        let mut low = part.as_mut().subrows_mut(first, n - first);
        tri::solve_unit_lower_triangular_in_place(below, low.as_mut(), Par::Seq);
        tri::solve_upper_triangular_in_place(lu, part, Par::Seq);
    });
    let mut sorted = Mat::<T>::zeros(n, n);
    par::each(blocks_of(sorted.as_mut(), WIDTH), |_, (first, mut part)| {
        for j in 0..part.ncols() {
            part.as_mut()
                .col_mut(j)
                .copy_from(out.col(backward[first + j]));
        }
    });
    sorted
}

/// The lower factor of the Hermitian matrix whose lower triangle is that of `a`, in place; what is
/// above the diagonal has no meaning afterwards. False if the matrix is not positive definite.
pub(crate) fn cholesky<T: ComplexField>(mut a: MatMut<'_, T>) -> bool {
    let _cores = OnCores::only();
    let n = a.nrows();
    let block = |mut a: MatMut<'_, T>| -> bool {
        let k = a.ncols();
        let req = llt::factor::cholesky_in_place_scratch::<T>(k, Par::Seq, Default::default());
        let (mut top, below) = a.as_mut().split_at_row_mut(k);
        let ok = llt::factor::cholesky_in_place(
            top.as_mut(),
            Default::default(),
            Par::Seq,
            MemStack::new(&mut scratch(req)),
            Default::default(),
        )
        .is_ok();
        if ok {
            // L21 @ L11^H = A21, transposed.
            let u = top.as_ref().conjugate();
            tri::solve_lower_triangular_in_place(u, below.transpose_mut(), Par::Seq);
        }
        ok
    };
    let mut ok = block(a.as_mut().subcols_mut(0, BLOCK.min(n)));
    let mut k = 0;
    while ok && k + BLOCK < n {
        let next = k + BLOCK;
        let (left, right) = a
            .as_mut()
            .subrows_mut(next, n - next)
            .split_at_col_mut(next);
        let l21 = left.as_ref().subcols(k, BLOCK);
        let (ahead, rest) = right.split_at_col_mut(BLOCK.min(n - next));
        let mut pieces = vec![(0, ahead)];
        pieces.extend(
            blocks_of(rest, WIDTH)
                .into_iter()
                .map(|(at, m)| (at + BLOCK, m)),
        );
        let fine = par::each(pieces, |i, (first, part)| {
            let mut part = part.subrows_mut(first, n - next - first);
            let l = l21.subrows(first, part.nrows());
            let across = l21.subrows(first, part.ncols()).adjoint();
            let minus = -one::<T>();
            matmul::matmul(part.as_mut(), Accum::Add, l, across, minus, Par::Seq);
            i > 0 || block(part)
        });
        ok = fine[0];
        k = next;
    }
    ok
}

/// `a = Q @ R` in place, as [`qr_np::factor::qr_in_place`] leaves it, with `coefficients` of
/// [`BLOCK`] rows. None where a block of columns has not full rank.
pub(crate) fn qr<T: ComplexField>(mut a: MatMut<'_, T>) -> Option<Mat<T>> {
    let _cores = OnCores::only();
    let (m, n) = (a.nrows(), a.ncols());
    let size = m.min(n);
    let block = |a: MatMut<'_, T>| -> (Mat<T>, bool) {
        let k = a.nrows().min(a.ncols());
        let mut h = Mat::<T>::zeros(k, k);
        let req =
            qr_np::factor::qr_in_place_scratch::<T>(a.nrows(), k, k, Par::Seq, Default::default());
        let stack = &mut scratch(req);
        let stack = MemStack::new(stack);
        let info = qr_np::factor::qr_in_place(a, h.as_mut(), Par::Seq, stack, Default::default());
        (h, info.rank == k)
    };
    let mut coefficients = Mat::<T>::zeros(BLOCK, size);
    let mut keep = |k: usize, h: &Mat<T>| {
        let to = coefficients
            .as_mut()
            .submatrix_mut(0, k, h.nrows(), h.ncols());
        let mut to = to;
        to.copy_from(h);
    };
    let (mut h, mut full) = block(a.as_mut().subcols_mut(0, BLOCK.min(size)));
    keep(0, &h);
    let mut k = 0;
    while full && k + h.ncols() < n {
        let width = h.ncols();
        let next = k + width;
        let (left, right) = a.as_mut().subrows_mut(k, m - k).split_at_col_mut(next);
        let v = left.as_ref().subcols(k, width);
        let more = BLOCK.min(size - next);
        let (ahead, rest) = right.split_at_col_mut(more);
        let mut pieces = vec![(0, ahead)];
        pieces.extend(blocks_of(rest, WIDTH));
        let mut found = par::each(pieces, |i, (_, mut part)| {
            if part.ncols() > 0 {
                let req =
                    householder::apply_block_householder_transpose_on_the_left_in_place_scratch::<T>(
                        m - k,
                        width,
                        part.ncols(),
                    );
                householder::apply_block_householder_transpose_on_the_left_in_place_with_conj(
                    v,
                    h.as_ref(),
                    Conj::Yes,
                    part.as_mut(),
                    Par::Seq,
                    MemStack::new(&mut scratch(req)),
                );
            }
            (i == 0 && more > 0).then(|| block(part.split_at_row_mut(width).1))
        });
        let Some((then, fine)) = found.swap_remove(0) else {
            break;
        };
        (h, full) = (then, fine);
        keep(next, &h);
        k = next;
    }
    full.then_some(coefficients)
}

/// The first `cols` columns of the `Q` of [`qr`].
pub(crate) fn qr_q<T: ComplexField>(
    factors: MatRef<'_, T>,
    coefficients: MatRef<'_, T>,
    cols: usize,
) -> Mat<T> {
    let _cores = OnCores::only();
    let m = factors.nrows();
    let mut q = Mat::<T>::zeros(m, cols);
    // Whole blocks of reflections, so that those which start below a column leave it alone.
    par::each(blocks_of(q.as_mut(), BLOCK), |_, (first, mut part)| {
        for j in 0..part.ncols() {
            part[(first + j, j)] = one::<T>();
        }
        let used = coefficients.ncols().min((first / BLOCK + 1) * BLOCK);
        let req = householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
            m,
            BLOCK,
            part.ncols(),
        );
        householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            factors.subcols(0, used),
            coefficients.subcols(0, used),
            Conj::No,
            part,
            Par::Seq,
            MemStack::new(&mut scratch(req)),
        );
    });
    q
}

/// Sets what lies on the `side` of the diagonal to zero.
pub(crate) fn clear<T: ComplexField>(mut a: MatMut<'_, T>, side: Side) {
    let m = a.nrows();
    for j in 0..a.ncols() {
        let rows = match side {
            Side::Upper => 0..j.min(m),
            Side::Lower => (j + 1).min(m)..m,
        };
        a.as_mut()
            .col_mut(j)
            .subrows_mut(rows.start, rows.len())
            .fill(zero::<T>());
    }
}

/// Columns that [`tridiagonal`] reduces before it updates the matrix that is left.
const REDUCED: usize = 32;

/// Elements of the matrix for each piece of [`symmetric_times`], at least.
const TIMES: usize = 1 << 15;

/// Column `j` of `m`, whose columns are contiguous.
fn column(m: &Mat<f64>, j: usize) -> &[f64] {
    let col = m.col(j).try_as_col_major();
    col.expect("the columns of a `Mat` are contiguous")
        .as_slice()
}

fn column_mut(m: &mut Mat<f64>, j: usize) -> &mut [f64] {
    let col = m.col_mut(j).try_as_col_major_mut();
    col.expect("the columns of a `Mat` are contiguous")
        .as_slice_mut()
}

/// Four columns from `rows` on, where they start; `None` past the last one.
fn four<'a>(cols: &[&'a [f64]], rows: std::ops::Range<usize>) -> [&'a [f64]; 4] {
    std::array::from_fn(|k| cols.get(k).map_or(&[][..], |c| &c[rows.clone()]))
}

/// `y += cols @ w` for the elements `from..` of the columns and of `y`.
fn add_columns(cols: &[&[f64]], w: &[f64], y: &mut [f64], from: usize) {
    let n = y.len();
    for (c, &w) in cols.as_chunks::<4>().0.iter().zip(w.as_chunks::<4>().0) {
        let c = four(c, from..n).map(<[f64]>::as_ptr);
        // SAFETY: each address is that of `n - from` elements; `y` is borrowed apart from them.
        unsafe { columns::add(c, w, y[from..].as_mut_ptr(), n - from) };
    }
    let rest = cols.len() / 4 * 4;
    for (c, &w) in cols[rest..].iter().zip(&w[rest..]) {
        for (y, &x) in y[from..].iter_mut().zip(&c[from..]) {
            *y += x * w;
        }
    }
}

/// `cols.T @ v` for the elements `from..` of the columns and of `v`, in `out`.
fn dot_columns(cols: &[&[f64]], v: &[f64], from: usize, out: &mut Vec<f64>) {
    let n = v.len();
    out.clear();
    for c in cols.chunks(4) {
        if c.len() == 4 {
            let c = four(c, from..n).map(<[f64]>::as_ptr);
            // SAFETY: each address is that of `n - from` elements.
            out.extend(unsafe { columns::dots(c, v[from..].as_ptr(), n - from) });
        } else {
            out.extend(c.iter().map(|c| super::reduce::dot(&c[from..], &v[from..])));
        }
    }
}

/// `y = a @ v` for the symmetric matrix with the lower triangle of `a[from.., from..]`, and the
/// elements `from..` of `v` and `y`. `sums` is room for the pieces: a column for each. Reads each
/// element of `a` once, for both of its places.
fn symmetric_times(a: &[&[f64]], from: usize, v: &[f64], y: &mut [f64], sums: &mut Mat<f64>) {
    let n = v.len();
    let left = n - from;
    // Pieces of about the same area, the number of which depends on `left` alone: so does the
    // result.
    let count = (left * left / 2 / TIMES).clamp(1, PIECES);
    if count == 1 {
        return lower_times(a, v, y, from, n);
    }
    // The columns from `j` on hold `(n - j)^2 / 2` elements.
    let start = |i: usize| {
        let share = ((count - i) as f64 / count as f64).sqrt();
        n - (share * left as f64) as usize
    };
    let mut parts: Vec<&mut [f64]> = Vec::with_capacity(count);
    let mut rest = sums.as_mut();
    for _ in 0..count {
        let (col, tail) = rest.split_at_col_mut(1);
        let col = col.col_mut(0).try_as_col_major_mut();
        parts.push(
            col.expect("the columns of a `Mat` are contiguous")
                .as_slice_mut(),
        );
        rest = tail;
    }
    par::each(parts, |i, out| {
        lower_times(a, v, out, start(i), start(i + 1))
    });
    y[from..].copy_from_slice(&column(sums, 0)[from..]);
    for i in 1..count {
        let from = start(i);
        for (y, x) in y[from..].iter_mut().zip(&column(sums, i)[from..]) {
            *y += x;
        }
    }
}

/// The most pieces of [`symmetric_times`].
const PIECES: usize = 8;

/// What the columns `from..to` of the lower triangle of `a` add to `a @ v`, in `y`.
fn lower_times(a: &[&[f64]], v: &[f64], y: &mut [f64], from: usize, to: usize) {
    let n = v.len();
    y[from..].fill(0.0);
    let mut j = from;
    while j < to {
        // The triangle on the diagonal, then what is below it, four columns at once.
        let next = (j + 4).min(to);
        for c in j..next {
            y[c] += a[c][c] * v[c];
            for r in c + 1..next {
                y[r] += a[c][r] * v[c];
                y[c] += a[c][r] * v[r];
            }
        }
        if next - j == 4 {
            let c = four(&a[j..next], next..n).map(<[f64]>::as_ptr);
            let w = [v[j], v[j + 1], v[j + 2], v[j + 3]];
            // SAFETY: each address is that of `n - next` elements; `y` is borrowed apart.
            let ahead = match a.get(next) {
                Some(after) => (after.as_ptr().addr() - a[j].as_ptr().addr()) / size_of::<f64>(),
                None => 0,
            };
            let dots = unsafe {
                columns::both(
                    c,
                    ahead,
                    w,
                    v[next..].as_ptr(),
                    y[next..].as_mut_ptr(),
                    n - next,
                )
            };
            for (y, dot) in y[j..].iter_mut().zip(dots) {
                *y += dot;
            }
        } else {
            for c in j..next {
                let mut dot = 0.0;
                for (r, &x) in a[c].iter().enumerate().skip(next) {
                    y[r] += x * v[c];
                    dot += x * v[r];
                }
                y[c] += dot;
            }
        }
        j = next;
    }
}

/// Reduces the symmetric matrix whose lower triangle is that of `a` to a tridiagonal one, as
/// [`faer::linalg::evd::tridiag::tridiag_in_place`]: its diagonal and what is below it, with the
/// reflections below that in `a` and their `tau` in `taus`. That function updates the whole matrix
/// for each column; here only every [`REDUCED`] columns, by a matrix product, and the products with
/// a vector in between only read it.
pub(crate) fn tridiagonal(a: &mut Mat<f64>, taus: &mut Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let _cores = OnCores::only();
    let n = a.nrows();
    let (mut diagonal, mut below) = (Vec::with_capacity(n), Vec::with_capacity(n));
    taus.clear();
    // The reflections `v` of the block and the `w` with which the matrix that is left becomes
    // `a - v @ w.T - w @ v.T`; `last` and `next` are the ones being made.
    let mut vs = Mat::<f64>::zeros(n, REDUCED);
    let mut ws = Mat::<f64>::zeros(n, REDUCED);
    let mut new = Mat::<f64>::zeros(n, 2);
    let mut sums = Mat::<f64>::zeros(n, PIECES);
    let (mut by_v, mut by_w) = (Vec::new(), Vec::new());
    let minus = |s: &mut Vec<f64>| s.iter_mut().for_each(|x| *x = -*x);
    let mut k = 0;
    while k < n {
        let width = REDUCED.min(n - k);
        for i in 0..width {
            let j = k + i;
            let v_cols: Vec<&[f64]> = (0..i).map(|p| column(&vs, p)).collect();
            let w_cols: Vec<&[f64]> = (0..i).map(|p| column(&ws, p)).collect();
            // Column `j`, with the block's reflections so far.
            let col = column_mut(a, j);
            by_w.clear();
            by_w.extend(w_cols.iter().map(|w| -w[j]));
            by_v.clear();
            by_v.extend(v_cols.iter().map(|v| -v[j]));
            add_columns(&v_cols, &by_w, col, j);
            add_columns(&w_cols, &by_v, col, j);
            diagonal.push(col[j]);
            if j + 1 == n {
                break;
            }
            let (head, tail) = col[j + 1..].split_first_mut().expect("not the last row");
            let tail = faer::ColMut::from_slice_mut(tail);
            let tau = householder::make_householder_in_place(head, tail).tau;
            below.push(*head);
            taus.push(tau);
            let scale = tau.recip();
            let (v, w) = new.as_mut().split_at_col_mut(1);
            let whole = "the columns of a `Mat` are contiguous";
            let v = v
                .col_mut(0)
                .try_as_col_major_mut()
                .expect(whole)
                .as_slice_mut();
            let w = w
                .col_mut(0)
                .try_as_col_major_mut()
                .expect(whole)
                .as_slice_mut();
            v[j + 1] = 1.0;
            v[j + 2..].copy_from_slice(&col[j + 2..]);
            let a_cols: Vec<&[f64]> = (0..n)
                .map(|c| if c > j { column(a, c) } else { &[][..] })
                .collect();
            // The product with the matrix as it was before the block, then with what the block
            // changes in it.
            symmetric_times(&a_cols, j + 1, v, w, &mut sums);
            dot_columns(&w_cols, v, j + 1, &mut by_w);
            dot_columns(&v_cols, v, j + 1, &mut by_v);
            minus(&mut by_w);
            minus(&mut by_v);
            add_columns(&v_cols, &by_w, w, j + 1);
            add_columns(&w_cols, &by_v, w, j + 1);
            let dot = super::reduce::dot(&v[j + 1..], &w[j + 1..]);
            let half = 0.5 * scale * scale * dot;
            for (w, &v) in w[j + 1..].iter_mut().zip(&v[j + 1..]) {
                *w = *w * scale - half * v;
            }
            // Row `j` is that of the 1 of the reflection before; here it takes no part.
            v[j] = 0.0;
            w[j] = 0.0;
            column_mut(&mut vs, i)[j..].copy_from_slice(&v[j..]);
            column_mut(&mut ws, i)[j..].copy_from_slice(&w[j..]);
        }
        let next = k + width;
        if next < n {
            let v = vs.as_ref().submatrix(next, 0, n - next, width);
            let w = ws.as_ref().submatrix(next, 0, n - next, width);
            let rest = a.as_mut().submatrix_mut(next, next, n - next, n - next);
            par::each(blocks_of(rest, WIDTH), |_, (first, part)| {
                let mut part = part.subrows_mut(first, n - next - first);
                let (rows, cols) = (part.nrows(), part.ncols());
                for (left, right) in [(v, w), (w, v)] {
                    let (left, right) = (left.subrows(first, rows), right.subrows(first, cols));
                    let across = right.transpose();
                    matmul::matmul(part.as_mut(), Accum::Add, left, across, -1.0, Par::Seq);
                }
            });
        }
        k = next;
    }
    (diagonal, below)
}

/// The eigenvalues, smallest first, of the symmetric tridiagonal matrix with this diagonal and
/// these elements below it, by the QL iteration of Pal, Walker and Kahan, which works on squares
/// and needs no rotations (LAPACK's `sterf`). None if it does not converge.
pub(crate) fn tridiagonal_values(mut d: Vec<f64>, mut e: Vec<f64>) -> Option<Vec<f64>> {
    const EPS: f64 = f64::EPSILON / 2.0;
    let n = d.len();
    let mut sweeps = 30 * n;
    let mut from = 0;
    while from < n {
        // The next part that no element below the diagonal ties to the rest.
        let small = |i: usize| e[i].abs() <= d[i].abs().sqrt() * d[i + 1].abs().sqrt() * EPS;
        let end = (from..n - 1).find(|&i| small(i)).unwrap_or(n - 1);
        let (d, e) = (&mut d[from..=end], &mut e[from..end]);
        from = end + 1;
        let size = d.iter().chain(e.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
        if e.is_empty() || size == 0.0 {
            continue;
        }
        // Squares must neither overflow nor vanish. A power of two, so that nothing is rounded.
        let exponent = (size.to_bits() >> 52) as i32 - 1023;
        let shift = if exponent.abs() > 200 { exponent } else { 0 };
        let scale = |x: f64, by: i32| x * 2f64.powi(by / 2) * 2f64.powi(by - by / 2);
        if shift != 0 {
            d.iter_mut()
                .chain(e.iter_mut())
                .for_each(|x| *x = scale(*x, -shift));
        }
        // Begin at the end with the smaller elements.
        if d[d.len() - 1].abs() < d[0].abs() {
            d.reverse();
            e.reverse();
        }
        if !squares_ql(d, e, &mut sweeps) {
            return None;
        }
        if shift != 0 {
            d.iter_mut().for_each(|x| *x = scale(*x, shift));
        }
    }
    d.sort_by(f64::total_cmp);
    Some(d)
}

/// [`tridiagonal_values`] of one part, in `d`. False once `sweeps` are used up.
fn squares_ql(d: &mut [f64], e: &mut [f64], sweeps: &mut usize) -> bool {
    const EPS2: f64 = f64::EPSILON * f64::EPSILON / 4.0;
    let end = d.len() - 1;
    e.iter_mut().for_each(|x| *x *= *x);
    let mut l = 0;
    while l <= end {
        let small = |i: usize| e[i] <= EPS2 * (d[i] * d[i + 1]).abs();
        let m = (l..end).find(|&i| small(i)).unwrap_or(end);
        if m < end {
            e[m] = 0.0;
        }
        if m == l {
            l += 1;
            continue;
        }
        if m == l + 1 {
            (d[l], d[l + 1]) = two_by_two(d[l], e[l].sqrt(), d[l + 1]);
            e[l] = 0.0;
            l += 2;
            continue;
        }
        if *sweeps == 0 {
            return false;
        }
        *sweeps -= 1;
        let root = e[l].sqrt();
        let half = (d[l + 1] - d[l]) / (2.0 * root);
        let sigma = d[l] - root / (half + half.hypot(1.0).copysign(half));
        let (mut c, mut s) = (1.0, 0.0);
        let mut gamma = d[m] - sigma;
        let mut p = gamma * gamma;
        for i in (l..m).rev() {
            let bb = e[i];
            let r = p + bb;
            if i + 1 != m {
                e[i + 1] = s * r;
            }
            let (old_c, old_gamma, alpha) = (c, gamma, d[i]);
            c = p / r;
            s = bb / r;
            gamma = c * (alpha - sigma) - s * old_gamma;
            d[i + 1] = old_gamma + (alpha - gamma);
            p = if c != 0.0 {
                gamma * gamma / c
            } else {
                old_c * bb
            };
        }
        e[l] = s * p;
        d[l] = sigma + gamma;
    }
    true
}

/// The eigenvalues of `[[a, b], [b, c]]`, the larger in absolute value first.
fn two_by_two(a: f64, b: f64, c: f64) -> (f64, f64) {
    let (sum, twice) = (a + c, (b + b).abs());
    let gap = (a - c).abs();
    let root = gap.hypot(twice);
    let (large, small) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    if sum == 0.0 {
        return (0.5 * root, -0.5 * root);
    }
    let first = 0.5 * (sum + root.copysign(sum));
    (first, large / first * small - b / first * b)
}

/// The eigenvalues, smallest first, of the symmetric matrix with the lower triangle of `a`, and
/// its eigenvectors as columns when `vectors`. None if an iteration does not converge.
pub(crate) fn symmetric_eigen(
    mut a: Mat<f64>,
    vectors: bool,
) -> Option<(Vec<f64>, Option<Mat<f64>>)> {
    let _cores = OnCores::only();
    let n = a.nrows();
    let mut taus = Vec::new();
    let (diagonal, below) = tridiagonal(&mut a, &mut taus);
    if !vectors {
        return Some((tridiagonal_values(diagonal, below)?, None));
    }
    // Of the tridiagonal matrix first: many small products, for which rayon's threads do.
    let mut vectors = Mat::<f64>::zeros(n, n);
    crate::storage::advise_huge(vectors.as_ptr_mut().cast(), n * n * size_of::<f64>());
    let mut values = faer::diag::Diag::<f64>::zeros(n);
    let mut sides = [
        faer::diag::Diag::<f64>::zeros(n),
        faer::diag::Diag::<f64>::zeros(n),
    ];
    for (side, from) in sides.iter_mut().zip([&diagonal, &below]) {
        for (i, &x) in from.iter().enumerate() {
            side[i] = x;
        }
    }
    let out = vectors.as_mut();
    par::faer(n >= FROM, |par| {
        let yes = evd::ComputeEigenvectors::Yes;
        let req = evd::self_adjoint_evd_scratch::<f64>(n, yes, par, Default::default());
        evd::tridiagonal_self_adjoint_evd(
            sides[0].as_ref(),
            sides[1].as_ref(),
            values.as_mut(),
            Some(out),
            par,
            MemStack::new(&mut scratch(req)),
            Default::default(),
        )
    })
    .ok()?;
    // Then turned back by the reflections, which are those of a QR decomposition one row down.
    let basis = a.as_ref().submatrix(1, 0, n - 1, n - 1);
    let mut factors = Mat::<f64>::zeros(BLOCK, n - 1);
    par::each(blocks_of(factors.as_mut(), BLOCK), |_, (first, part)| {
        let k = part.ncols();
        let mut part = part.subrows_mut(0, k);
        for i in 0..k {
            part[(i, i)] = taus[first + i];
        }
        let basis = basis.submatrix(first, first, n - 1 - first, k);
        householder::upgrade_householder_factor(part, basis, k, 1, Par::Seq);
    });
    par::each(blocks_of(vectors.as_mut(), WIDTH), |_, (_, part)| {
        let req = householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
            n - 1,
            BLOCK,
            part.ncols(),
        );
        householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            basis,
            factors.as_ref(),
            Conj::No,
            part.subrows_mut(1, n - 1),
            Par::Seq,
            MemStack::new(&mut scratch(req)),
        );
    });
    let values = values.column_vector().iter().copied().collect();
    Some((values, Some(vectors)))
}

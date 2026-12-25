//! faer's decompositions and products with the parallelism as an argument. Its high-level methods
//! read a setting of the whole process, which belongs to the program and not to this library.

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt;
use faer::linalg::lu::partial_pivoting as plu;
use faer::linalg::qr::no_pivoting as qr_np;
use faer::linalg::{evd, householder, matmul, svd};
use faer::perm::PermRef;
use faer::traits::math_utils::one;
use faer::traits::{ComplexField, Conjugate};
use faer::{Accum, Conj, Mat, MatMut, MatRef, Par, Side, c64};

use super::blocked;
use crate::error::{Error, Result};

fn scratch(req: StackReq) -> MemBuffer {
    MemBuffer::new(req)
}

fn converged<T, E>(r: std::result::Result<T, E>) -> Result<T> {
    r.map_err(|_| Error::NoConvergence)
}

/// `a @ b`; either may be an adjoint.
pub(crate) fn mul<T, A, B>(a: MatRef<'_, A>, b: MatRef<'_, B>, par: Par) -> Mat<T>
where
    T: ComplexField,
    A: Conjugate<Canonical = T>,
    B: Conjugate<Canonical = T>,
{
    let mut out = Mat::<T>::zeros(a.nrows(), b.ncols());
    matmul::matmul(out.as_mut(), Accum::Replace, a, b, one::<T>(), par);
    out
}

/// `A[rows] = L @ U` of a square matrix, both factors in one.
pub(crate) struct Lu<T> {
    pub factors: Mat<T>,
    /// Row `i` of `L @ U` is row `forward[i]` of `A`.
    pub forward: Vec<usize>,
    backward: Vec<usize>,
}

impl<T: ComplexField> Lu<T> {
    pub fn new(a: Mat<T>, par: Par) -> Self {
        let n = a.nrows();
        let mut factors = a;
        let mut forward = vec![0usize; n];
        let mut backward = vec![0usize; n];
        if blocked::pays_off(n) {
            blocked::lu(factors.as_mut(), &mut forward);
            for (i, &row) in forward.iter().enumerate() {
                backward[row] = i;
            }
            return Lu {
                factors,
                forward,
                backward,
            };
        }
        let req = plu::factor::lu_in_place_scratch::<usize, T>(n, n, par, Default::default());
        plu::factor::lu_in_place(
            factors.as_mut(),
            &mut forward,
            &mut backward,
            par,
            MemStack::new(&mut scratch(req)),
            Default::default(),
        );
        Lu {
            factors,
            forward,
            backward,
        }
    }

    fn rows(&self) -> PermRef<'_, usize> {
        PermRef::new_checked(&self.forward, &self.backward, self.forward.len())
    }

    /// Replaces `b` by the solution of `A @ x = b`.
    pub fn solve(&self, b: MatMut<'_, T>, par: Par) {
        let lu = self.factors.as_ref();
        if blocked::pays_off(lu.nrows()) {
            return blocked::lu_solve(lu, &self.forward, b);
        }
        let req = plu::solve::solve_in_place_scratch::<usize, T>(lu.nrows(), b.ncols(), par);
        plu::solve::solve_in_place_with_conj(
            lu,
            lu,
            self.rows(),
            Conj::No,
            b,
            par,
            MemStack::new(&mut scratch(req)),
        );
    }

    pub fn inverse(&self, par: Par) -> Mat<T> {
        let lu = self.factors.as_ref();
        let n = lu.nrows();
        if blocked::pays_off(n) {
            return blocked::lu_inverse(lu, &self.backward);
        }
        let mut out = Mat::<T>::zeros(n, n);
        let req = plu::inverse::inverse_scratch::<usize, T>(n, par);
        plu::inverse::inverse(
            out.as_mut(),
            lu,
            lu,
            self.rows(),
            par,
            MemStack::new(&mut scratch(req)),
        );
        out
    }
}

/// The lower factor `L` of `a = L @ L^H`, reading the `side` of `a`.
pub(crate) fn cholesky<T: ComplexField>(a: MatRef<'_, T>, side: Side, par: Par) -> Result<Mat<T>> {
    let n = a.nrows();
    let mut l = Mat::<T>::zeros(n, n);
    match side {
        Side::Lower => l.copy_from_triangular_lower(a),
        Side::Upper => l.copy_from_triangular_lower(a.adjoint()),
    }
    if blocked::pays_off(n) {
        if !blocked::cholesky(l.as_mut()) {
            return Err(Error::NotPositiveDefinite);
        }
    } else {
        let req = llt::factor::cholesky_in_place_scratch::<T>(n, par, Default::default());
        llt::factor::cholesky_in_place(
            l.as_mut(),
            Default::default(),
            par,
            MemStack::new(&mut scratch(req)),
            Default::default(),
        )
        .map_err(|_| Error::NotPositiveDefinite)?;
    }
    blocked::clear(l.as_mut(), Side::Upper);
    Ok(l)
}

/// `a = Q @ R`: the Householder vectors of `Q` below the diagonal and `R` on and above it.
pub(crate) struct Qr<T> {
    factors: Mat<T>,
    coefficients: Mat<T>,
    /// Whether [`blocked::qr`] made them.
    blocked: bool,
}

impl<T: ComplexField> Qr<T> {
    pub fn new(a: Mat<T>, par: Par) -> Self {
        let (m, n) = (a.nrows(), a.ncols());
        if blocked::pays_off(m.min(n)) {
            let mut factors = a.clone();
            if let Some(coefficients) = blocked::qr(factors.as_mut()) {
                return Qr {
                    factors,
                    coefficients,
                    blocked: true,
                };
            }
        }
        let block = qr_np::factor::recommended_block_size::<T>(m, n);
        let mut factors = a;
        let mut coefficients = Mat::<T>::zeros(block, m.min(n));
        let req = qr_np::factor::qr_in_place_scratch::<T>(m, n, block, par, Default::default());
        qr_np::factor::qr_in_place(
            factors.as_mut(),
            coefficients.as_mut(),
            par,
            MemStack::new(&mut scratch(req)),
            Default::default(),
        );
        Qr {
            factors,
            coefficients,
            blocked: false,
        }
    }

    /// The first `cols` columns of `Q`.
    pub fn q(&self, cols: usize, par: Par) -> Mat<T> {
        let m = self.factors.nrows();
        if self.blocked {
            return blocked::qr_q(self.factors.as_ref(), self.coefficients.as_ref(), cols);
        }
        let mut q = Mat::<T>::identity(m, cols);
        let req = householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
            m,
            self.coefficients.nrows(),
            cols,
        );
        householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            self.factors.as_ref().get(.., ..self.coefficients.ncols()),
            self.coefficients.as_ref(),
            Conj::No,
            q.as_mut(),
            par,
            MemStack::new(&mut scratch(req)),
        );
        q
    }

    /// The first `rows` rows of `R`.
    pub fn r(&self, rows: usize) -> Mat<T> {
        let mut r = Mat::<T>::zeros(rows, self.factors.ncols());
        let held = rows.min(self.factors.nrows());
        r.as_mut()
            .subrows_mut(0, held)
            .copy_from(self.factors.as_ref().subrows(0, held));
        blocked::clear(r.as_mut(), Side::Lower);
        r
    }
}

/// Which singular vectors to compute.
#[derive(Clone, Copy)]
pub(crate) enum Vectors {
    Thin,
    Full,
}

/// `a = U @ diag(s) @ V^H`.
pub(crate) struct Svd<T> {
    pub u: Mat<T>,
    pub s: Vec<T>,
    pub v: Mat<T>,
}

pub(crate) fn svd<T: ComplexField>(a: MatRef<'_, T>, vectors: Vectors, par: Par) -> Result<Svd<T>> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let (u_cols, v_cols, compute) = match vectors {
        Vectors::Thin => (k, k, svd::ComputeSvdVectors::Thin),
        Vectors::Full => (m, n, svd::ComputeSvdVectors::Full),
    };
    let mut u = Mat::<T>::zeros(m, u_cols);
    let mut v = Mat::<T>::zeros(n, v_cols);
    let mut s = faer::diag::Diag::<T>::zeros(k);
    let req = svd::svd_scratch::<T>(m, n, compute, compute, par, Default::default());
    converged(svd::svd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        Some(v.as_mut()),
        par,
        MemStack::new(&mut scratch(req)),
        Default::default(),
    ))?;
    let s = s.column_vector().iter().cloned().collect();
    Ok(Svd { u, s, v })
}

/// The singular values alone, largest first.
pub(crate) fn singular_values<T: ComplexField>(a: MatRef<'_, T>, par: Par) -> Result<Vec<T>> {
    let (m, n) = (a.nrows(), a.ncols());
    let mut s = faer::diag::Diag::<T>::zeros(m.min(n));
    let none = svd::ComputeSvdVectors::No;
    let req = svd::svd_scratch::<T>(m, n, none, none, par, Default::default());
    converged(svd::svd(
        a,
        s.as_mut(),
        None,
        None,
        par,
        MemStack::new(&mut scratch(req)),
        Default::default(),
    ))?;
    Ok(s.column_vector().iter().cloned().collect())
}

/// The eigenvalues, smallest first, of the Hermitian matrix whose lower triangle is that of `a`,
/// and the eigenvectors into `u`, when there is one.
pub(crate) fn self_adjoint_eigen<T: ComplexField>(
    a: MatRef<'_, T>,
    u: Option<MatMut<'_, T>>,
    par: Par,
) -> Result<Vec<T>> {
    let n = a.nrows();
    let mut s = faer::diag::Diag::<T>::zeros(n);
    let vectors = match u {
        Some(_) => evd::ComputeEigenvectors::Yes,
        None => evd::ComputeEigenvectors::No,
    };
    let req = evd::self_adjoint_evd_scratch::<T>(n, vectors, par, Default::default());
    converged(evd::self_adjoint_evd(
        a,
        s.as_mut(),
        u,
        par,
        MemStack::new(&mut scratch(req)),
        Default::default(),
    ))?;
    Ok(s.column_vector().iter().cloned().collect())
}

/// The eigenvalues of a real matrix, and its right eigenvectors when `vectors` is set.
pub(crate) fn eigen_real(
    a: MatRef<'_, f64>,
    vectors: bool,
    par: Par,
) -> Result<(Vec<c64>, Option<Mat<c64>>)> {
    let n = a.nrows();
    let mut re = faer::diag::Diag::<f64>::zeros(n);
    let mut im = faer::diag::Diag::<f64>::zeros(n);
    let mut u = vectors.then(|| Mat::<f64>::zeros(n, n));
    let right = match vectors {
        true => evd::ComputeEigenvectors::Yes,
        false => evd::ComputeEigenvectors::No,
    };
    let no = evd::ComputeEigenvectors::No;
    let req = evd::evd_scratch::<f64>(n, no, right, par, Default::default());
    converged(evd::evd_real(
        a,
        re.as_mut(),
        im.as_mut(),
        None,
        u.as_mut().map(Mat::as_mut),
        par,
        MemStack::new(&mut scratch(req)),
        Default::default(),
    ))?;
    let re = re.column_vector();
    let im = im.column_vector();
    let mut values: Vec<c64> = (0..n).map(|j| c64::new(re[j], im[j])).collect();
    let u = u.map(|u| {
        // A pair of conjugate eigenvalues shares two real columns: the real and imaginary parts.
        let mut out = Mat::<c64>::zeros(n, n);
        let mut j = 0;
        while j < n {
            if im[j] == 0.0 {
                for i in 0..n {
                    out[(i, j)] = c64::new(u[(i, j)], 0.0);
                }
                j += 1;
            } else {
                // As faer's own: the second of the pair is the conjugate of the first, to the bit.
                values[j + 1] = c64::new(re[j], -im[j]);
                for i in 0..n {
                    out[(i, j)] = c64::new(u[(i, j)], u[(i, j + 1)]);
                    out[(i, j + 1)] = c64::new(u[(i, j)], -u[(i, j + 1)]);
                }
                j += 2;
            }
        }
        out
    });
    Ok((values, u))
}

/// The eigenvalues of a complex matrix, and its right eigenvectors when `vectors` is set.
pub(crate) fn eigen_complex(
    a: MatRef<'_, c64>,
    vectors: bool,
    par: Par,
) -> Result<(Vec<c64>, Option<Mat<c64>>)> {
    let n = a.nrows();
    let mut s = faer::diag::Diag::<c64>::zeros(n);
    let mut u = vectors.then(|| Mat::<c64>::zeros(n, n));
    let right = match vectors {
        true => evd::ComputeEigenvectors::Yes,
        false => evd::ComputeEigenvectors::No,
    };
    let no = evd::ComputeEigenvectors::No;
    let req = evd::evd_scratch::<c64>(n, no, right, par, Default::default());
    converged(evd::evd_cplx(
        a,
        s.as_mut(),
        None,
        u.as_mut().map(Mat::as_mut),
        par,
        MemStack::new(&mut scratch(req)),
        Default::default(),
    ))?;
    Ok((s.column_vector().iter().copied().collect(), u))
}

// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Independent-axis Gaussian blur with a colour space: mapping user-space standard deviations through a
//! transform, and the prepared blur that renderers execute.

use crate::filter::gaussian_blur::GaussianBlur;
use crate::filter_effects::{EdgeMode, Filter};
use crate::kurbo::Affine;
#[cfg(not(feature = "std"))]
use peniko::kurbo::common::FloatFuncs as _;

/// Why a covariance cannot be mapped exactly onto two axis passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaussianXYError {
    /// A standard deviation is negative or not finite.
    InvalidSigma,
    /// The transform rotates or skews the covariance off the axes, so two axis passes cannot represent it.
    UnsupportedTransform,
}

impl core::fmt::Display for GaussianXYError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Maps a diagonal covariance through `transform` when the transformed covariance stays diagonal, so two axis
/// passes represent it exactly: scales, translations and quarter turns, and any transform whose correlation term
/// vanishes (a rotated isotropic blur, a skew of a one-axis blur). The axes are never averaged.
pub fn transform_sigma(sigma: [f32; 2], transform: &Affine) -> Result<[f32; 2], GaussianXYError> {
    if sigma.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(GaussianXYError::InvalidSigma);
    }
    let [a, b, c, d, e, f] = transform.as_coeffs();
    if ![a, b, c, d, e, f].iter().all(|v| v.is_finite()) {
        return Err(GaussianXYError::UnsupportedTransform);
    }
    // `eps` bounds both the quarter-turn zero coefficients and, in the covariance branch, the dropped correlation.
    let eps = 1e-6;
    let result = if b.abs() < eps && c.abs() < eps && a != 0.0 && d != 0.0 {
        [f64::from(sigma[0]) * a.abs(), f64::from(sigma[1]) * d.abs()]
    } else if a.abs() < eps && d.abs() < eps && b != 0.0 && c != 0.0 {
        [f64::from(sigma[1]) * c.abs(), f64::from(sigma[0]) * b.abs()]
    } else {
        // Where the coefficient branches do not fit (#1524): map the full covariance and accept it only when it
        // stays diagonal, so the two axis passes are still exact. For M = [[a, c], [b, d]] and the user-space
        // diagonal Σ = diag(σx², σy²), Σ′ = M·Σ·Mᵀ has off-diagonal Σ′xy = ab·σx² + cd·σy². A singular M (det 0)
        // collapses an axis and stays refused.
        if a * d - b * c == 0.0 {
            return Err(GaussianXYError::UnsupportedTransform);
        }
        let (sx2, sy2) = (f64::from(sigma[0]).powi(2), f64::from(sigma[1]).powi(2));
        let sxx = a * a * sx2 + c * c * sy2;
        let syy = b * b * sx2 + d * d * sy2;
        let sxy = a * b * sx2 + c * d * sy2;
        // `sxx.sqrt() * syy.sqrt()`, not `(sxx * syy).sqrt()`: the product overflows to infinity once both
        // diagonals pass ~1e154, which would admit any correlation.
        if sxy.abs() <= eps * (sxx.sqrt() * syy.sqrt()) {
            [sxx.sqrt(), syy.sqrt()]
        } else {
            return Err(GaussianXYError::UnsupportedTransform);
        }
    };
    if result.iter().any(|v| !v.is_finite()) {
        return Err(GaussianXYError::InvalidSigma);
    }
    Ok([result[0] as f32, result[1] as f32])
}

/// The axis standard deviations of the transformed covariance. Where [`transform_sigma`] succeeds they are the
/// same; under a rotation or skew the correlation term is dropped, giving the closest axis-aligned Gaussian (as
/// the uniform blur approximates a non-uniform scale). A negative or non-finite input blurs nothing on its axis.
pub fn transform_sigma_axis_aligned(sigma: [f32; 2], transform: &Affine) -> [f32; 2] {
    if let Ok(exact) = transform_sigma(sigma, transform) {
        return exact;
    }
    let s = sigma.map(|v| {
        if v.is_finite() && v > 0.0 {
            f64::from(v)
        } else {
            0.0
        }
    });
    let [a, b, c, d, _, _] = transform.as_coeffs();
    let sx = ((a * s[0]) * (a * s[0]) + (c * s[1]) * (c * s[1])).sqrt();
    let sy = ((b * s[0]) * (b * s[0]) + (d * s[1]) * (d * s[1])).sqrt();
    [sx, sy].map(|v| if v.is_finite() { v as f32 } else { 0.0 })
}

/// A prepared independent-axis Gaussian blur in device space.
#[derive(Debug)]
pub struct PreparedGaussianXY {
    /// The blur, with its decimation plan and kernel per axis.
    pub blur: GaussianBlur,
    /// Blur in linear-light premultiplied colour instead of encoded sRGB.
    pub linear_rgb: bool,
}

impl PreparedGaussianXY {
    /// Prepares the blur for user-space standard deviations drawn under `transform`.
    pub fn new(sigma: [f32; 2], linear_rgb: bool, transform: &Affine) -> Self {
        let device = transform_sigma_axis_aligned(sigma, transform);
        Self {
            blur: GaussianBlur::new(device[0], device[1], EdgeMode::None),
            linear_rgb,
        }
    }

    /// The prepared blur when `filter` is a single independent-axis Gaussian, the one filter kind a renderer must
    /// take from here rather than from [`PreparedFilter`](crate::filter::PreparedFilter). Always `None` without
    /// the `ahcut` feature, which defines that kind.
    pub fn from_filter(filter: &Filter, transform: &Affine) -> Option<Self> {
        let (sigma, linear_rgb) = filter.single_gaussian_xy()?;
        Some(Self::new(sigma, linear_rgb, transform))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_scale_quarter_turn_and_rotation() {
        assert_eq!(
            transform_sigma([2.0, 3.0], &Affine::scale_non_uniform(2.0, 4.0)),
            Ok([4.0, 12.0])
        );
        let quarter =
            transform_sigma([2.0, 0.0], &Affine::rotate(core::f64::consts::FRAC_PI_2)).unwrap();
        assert!(quarter[0].abs() < 1e-5 && (quarter[1] - 2.0).abs() < 1e-5);
        assert_eq!(
            transform_sigma([2.0, 0.0], &Affine::rotate(0.3)),
            Err(GaussianXYError::UnsupportedTransform)
        );
        assert_eq!(
            transform_sigma([-1.0, 0.0], &Affine::IDENTITY),
            Err(GaussianXYError::InvalidSigma)
        );
    }

    #[test]
    fn covariance_branch_admits_diagonal_results_exactly_and_refuses_the_rest() {
        // #1524. A rotated isotropic blur maps exactly: a diagonal covariance with equal axes is invariant
        // under rotation, so the transformed covariance stays diagonal and the two axis passes are exact.
        let iso = transform_sigma([2.0, 2.0], &Affine::rotate(0.3)).unwrap();
        assert!((iso[0] - 2.0).abs() < 1e-5 && (iso[1] - 2.0).abs() < 1e-5);
        // tan(15 degrees). A skewX of a one-axis blur keeps the covariance diagonal (off-diagonal 0), exact.
        let t = 0.267_949_192_431_122_7;
        assert_eq!(
            transform_sigma([12.0, 0.0], &Affine::new([1.0, 0.0, t, 1.0, 0.0, 0.0])),
            Ok([12.0, 0.0])
        );
        // A skewY of the same one-axis blur tilts the covariance off the axes, so it is refused.
        assert_eq!(
            transform_sigma([12.0, 0.0], &Affine::new([1.0, t, 0.0, 1.0, 0.0, 0.0])),
            Err(GaussianXYError::UnsupportedTransform)
        );
        // A singular transform (det 0) collapses an axis and stays refused.
        assert_eq!(
            transform_sigma([12.0, 12.0], &Affine::new([1.0, 2.0, 2.0, 4.0, 0.0, 0.0])),
            Err(GaussianXYError::UnsupportedTransform)
        );
        // The collage starter's anisotropic blur under its 10-degree fly rotation stays refused (#1521).
        assert_eq!(
            transform_sigma([34.0, 3.4], &Affine::rotate(core::f64::consts::PI / 18.0)),
            Err(GaussianXYError::UnsupportedTransform)
        );
        // #1524 F-1: huge diagonals must not overflow the tolerance to infinity and admit a tilted covariance.
        assert_eq!(
            transform_sigma([2.0, 1.0], &(Affine::scale(1e100) * Affine::rotate(0.3))),
            Err(GaussianXYError::UnsupportedTransform)
        );
    }

    #[test]
    fn axis_aligned_fallback_keeps_exact_cases_and_bounds_rotations() {
        let scale = Affine::scale_non_uniform(2.0, 4.0);
        assert_eq!(
            transform_sigma_axis_aligned([2.0, 3.0], &scale),
            [4.0, 12.0]
        );
        let eighth =
            transform_sigma_axis_aligned([4.0, 0.0], &Affine::rotate(core::f64::consts::FRAC_PI_4));
        let expected = 4.0 / 2.0_f32.sqrt();
        assert!((eighth[0] - expected).abs() < 1e-4 && (eighth[1] - expected).abs() < 1e-4);
        assert_eq!(
            transform_sigma_axis_aligned([f32::NAN, -1.0], &Affine::rotate(0.3)),
            [0.0, 0.0]
        );
    }
}

//! Smooth periodic contour maps with explicit orientation.
use crate::{ComplexScalar, ContourMap, RuleError};
use num_traits::{Float, FromPrimitive};

/// A smooth ellipse, counterclockwise by default, on the unit parameter interval.
#[derive(Clone, Copy, Debug)]
pub struct Ellipse<F: ComplexScalar> {
    center: F::Complex,
    a: F,
    b: F,
    rotation: F,
    direction: F,
}
impl<F: ComplexScalar + FromPrimitive> Ellipse<F> {
    /// Construct an ellipse with positive semiaxes and rotation in radians.
    pub fn new(center: F::Complex, a: F, b: F, rotation: F) -> Result<Self, RuleError> {
        use nalgebra::ComplexField;
        if !Float::is_finite(center.real())
            || !Float::is_finite(center.imaginary())
            || !a.is_finite()
            || !b.is_finite()
            || a <= F::zero()
            || b <= F::zero()
            || !rotation.is_finite()
        {
            return Err(RuleError::InvalidPeriodicMap);
        }
        Ok(Self {
            center,
            a,
            b,
            rotation,
            direction: F::one(),
        })
    }
    /// Reverse traversal without changing the geometric path.
    pub fn reversed(mut self) -> Self {
        self.direction = -self.direction;
        self
    }
}
impl<F: ComplexScalar + FromPrimitive> ContourMap for Ellipse<F> {
    type Input = F::Complex;
    type Float = F;
    fn point(&self, t: F) -> Self::Input {
        let theta = self.direction * F::from_f64(std::f64::consts::TAU).unwrap() * t;
        let (s, c) = theta.sin_cos();
        let (sr, cr) = self.rotation.sin_cos();
        self.center
            + F::complex(
                self.a * c * cr - self.b * s * sr,
                self.a * c * sr + self.b * s * cr,
            )
    }
    fn derivative(&self, t: F) -> Self::Input {
        let rate = self.direction * F::from_f64(std::f64::consts::TAU).unwrap();
        let (s, c) = (rate * t).sin_cos();
        let (sr, cr) = self.rotation.sin_cos();
        F::complex(
            rate * (-self.a * s * cr - self.b * c * sr),
            rate * (-self.a * s * sr + self.b * c * cr),
        )
    }
}
/// A smooth circle, counterclockwise by default.
#[derive(Clone, Copy, Debug)]
pub struct Circle<F: ComplexScalar> {
    ellipse: Ellipse<F>,
}
impl<F: ComplexScalar + FromPrimitive> Circle<F> {
    /// Construct a circle with a finite centre and positive finite radius.
    pub fn new(center: F::Complex, radius: F) -> Result<Self, RuleError> {
        Ok(Self {
            ellipse: Ellipse::new(center, radius, radius, F::zero())?,
        })
    }
    /// Reverse traversal without changing the geometric path.
    pub fn reversed(mut self) -> Self {
        self.ellipse = self.ellipse.reversed();
        self
    }
}
impl<F: ComplexScalar + FromPrimitive> ContourMap for Circle<F> {
    type Input = F::Complex;
    type Float = F;
    fn point(&self, t: F) -> Self::Input {
        self.ellipse.point(t)
    }
    fn derivative(&self, t: F) -> Self::Input {
        self.ellipse.derivative(t)
    }
}

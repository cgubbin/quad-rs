use nalgebra::SVector;
use ndarray::Array1;
use num_complex::Complex as Z;
use quad_rs::{Integrable, IntegrationOutput, IntegratorConfig, integrate_real};
use std::{cell::Cell, hint::black_box, time::Instant};
#[cfg(feature = "count")]
mod allocations {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    pub static COUNT: AtomicUsize = AtomicUsize::new(0);
    pub static BYTES: AtomicUsize = AtomicUsize::new(0);
    struct A;
    #[global_allocator]
    static ALLOC: A = A;
    unsafe impl GlobalAlloc for A {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            COUNT.fetch_add(1, Relaxed);
            BYTES.fetch_add(l.size(), Relaxed);
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            COUNT.fetch_add(1, Relaxed);
            BYTES.fetch_add(n, Relaxed);
            unsafe { System.realloc(p, l, n) }
        }
    }
    pub fn reset() {
        COUNT.store(0, Relaxed);
        BYTES.store(0, Relaxed);
    }
    pub fn read() -> (usize, usize) {
        (COUNT.load(Relaxed), BYTES.load(Relaxed))
    }
}
trait Values {
    fn values(&self) -> Vec<f64>;
}
impl Values for f64 {
    fn values(&self) -> Vec<f64> {
        vec![*self]
    }
}
impl Values for Z<f64> {
    fn values(&self) -> Vec<f64> {
        vec![self.re, self.im]
    }
}
#[derive(Clone, Default)]
struct Fixed(SVector<Z<f64>, 4>);
impl Values for Fixed {
    fn values(&self) -> Vec<f64> {
        self.0.iter().flat_map(|z| [z.re, z.im]).collect()
    }
}
impl IntegrationOutput<f64> for Fixed {
    type Float = f64;
    fn add(&self, b: &Self) -> Self {
        Self(self.0 + b.0)
    }
    fn sub(&self, b: &Self) -> Self {
        Self(self.0 - b.0)
    }
    fn mul_scalar(&self, s: &f64) -> Self {
        Self(self.0.map(|v| v * s))
    }
    fn modulus(&self) -> f64 {
        self.0.norm()
    }
    fn is_finite(&self) -> bool {
        self.0.iter().all(|v| v.re.is_finite() && v.im.is_finite())
    }
    fn max_component(&self) -> f64 {
        self.0.iter().map(|v| v.norm()).fold(0., f64::max)
    }
    fn mean_component(&self) -> f64 {
        self.0.iter().map(|v| v.norm()).sum::<f64>() / 4.
    }
}
impl Values for Array1<Z<f64>> {
    fn values(&self) -> Vec<f64> {
        self.iter().flat_map(|z| [z.re, z.im]).collect()
    }
}
struct P<F> {
    f: F,
    calls: Cell<usize>,
}
impl<F, O> Integrable for &P<F>
where
    F: Fn(f64) -> O,
    O: IntegrationOutput<f64, Float = f64>,
{
    type Float = f64;
    type Input = f64;
    type Output = O;
    fn integrand(&self, x: &f64) -> O {
        self.calls.set(self.calls.get() + 1);
        (self.f)(*x)
    }
}
fn run<F, O>(
    label: &str,
    name: &str,
    f: F,
    expected: O,
    panels: usize,
    record: bool,
    expensive: bool,
) where
    F: Fn(f64) -> O,
    O: IntegrationOutput<f64, Float = f64> + Values,
{
    let problem = P {
        f,
        calls: Cell::new(0),
    };
    let iterations = if cfg!(feature = "count") {
        1
    } else if expensive {
        100
    } else {
        1000
    };
    for sample in 0..5 {
        let start = Instant::now();
        let mut last = None;
        for _ in 0..iterations {
            let mut c = IntegratorConfig::default()
                .with_relative_tolerance(0.)
                .with_absolute_tolerance(1e-10)
                .with_tolerance_window(1)
                .with_max_function_evalutions(20000);
            if label.ends_with("-mean") {
                c = c.with_error_norm(quad_rs::ErrorNorm::Mean);
            }
            if record {
                c = c.store_segment_data();
            }
            let points = (0..=panels).map(|i| i as f64 / panels as f64).collect();
            problem.calls.set(0);
            #[cfg(feature = "count")]
            allocations::reset();
            let r = integrate_real(black_box(&problem), points, c).unwrap();
            assert_eq!(r.evaluations, problem.calls.get());
            last = Some(r);
        }
        let ns = start.elapsed().as_nanos() as f64 / iterations as f64;
        #[cfg(feature = "count")]
        let (allocs, bytes) = allocations::read();
        #[cfg(not(feature = "count"))]
        let (allocs, bytes) = (0, 0);
        let r = last.unwrap();
        let values = r.integral.values();
        let e = expected.values();
        assert_eq!(values.len(), e.len());
        for (a, b) in values.iter().zip(e) {
            assert!((a - b).abs() < 1e-9);
        }
        let bits: Vec<u64> = values.iter().map(|x| x.to_bits()).collect();
        println!(
            "OUTPUT {{\"variant\":\"{label}\",\"case\":\"{name}\",\"panels\":{panels},\"samples\":{record},\"sample\":{sample},\"counting\":{},\"ns\":{ns},\"allocs\":{allocs},\"requested_bytes\":{bytes},\"callbacks\":{},\"refinements\":{},\"error_bits\":{},\"value_bits\":{bits:?},\"termination\":\"{:?}\"}}",
            cfg!(feature = "count"),
            r.evaluations,
            r.refinements,
            r.error.to_bits(),
            r.termination
        );
    }
}
fn main() {
    let label = std::env::args().nth(1).unwrap();
    for panels in [1, 32] {
        for record in [false, true] {
            run(&label, "scalar", |x| x * x, 1. / 3., panels, record, false);
            run(
                &label,
                "complex",
                |x| Z::new(x * x, 0.3 * x * x),
                Z::new(1. / 3., 0.1),
                panels,
                record,
                false,
            );
            run(
                &label,
                "fixed4",
                |x| {
                    Fixed(SVector::<Z<f64>, 4>::from_fn(|i, _| {
                        Z::new((i + 1) as f64 * x * x, 0.2 * x * x)
                    }))
                },
                Fixed(SVector::<Z<f64>, 4>::from_fn(|i, _| {
                    Z::new((i + 1) as f64 / 3., 0.2 / 3.)
                })),
                panels,
                record,
                false,
            );
            run(
                &label,
                "array16",
                |x| Array1::from_iter((0..16).map(|i| Z::new((i + 1) as f64 * x * x, 0.2 * x * x))),
                Array1::from_iter((0..16).map(|i| Z::new((i + 1) as f64 / 3., 0.2 / 3.))),
                panels,
                record,
                false,
            );
        }
    }
    for record in [false, true] {
        run(
            &label,
            "expensive_scalar",
            |x| {
                let mut v = x;
                for _ in 0..200 {
                    v = black_box(v.sin() + 0.3);
                }
                black_box(v);
                x * x
            },
            1. / 3.,
            1,
            record,
            true,
        );
    }
}

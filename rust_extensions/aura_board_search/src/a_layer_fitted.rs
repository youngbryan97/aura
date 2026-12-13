//! One hidden layer fitted to what a glance misses of a slower judgement: the fit of
//! core/cognition/a_quick_judgement_from_slow_ones.py, compiled. A thing is the numbers of its parts present; nothing
//! here knows what the parts are. A thing has tens of parts of the thousands there can be, so only the rows of weights
//! of the parts present are read and only theirs are changed by it.
//!
//! A thing may be seen from its other side too: a position by each of its players. Where the number each part has from
//! there is given, its parts go through the same rows of weights a second time under those numbers, into hidden units
//! of the other side's own, and the output weighs each side's units apart.
//!
//! And a thing may have an image, of which what is judged of it holds as well: a position in a mirror, where the rules
//! are the same in one. Where the number each part has in the image is given, a thing numbered past the last is the
//! image of the one that many before it, so that fitting on both takes no more room than one.
//!
//! The things of one step are shared among threads. Each adds up what its own things ask of the weights; then each
//! takes a share of the weights, sums what every thread asked of it, and moves it.

use std::sync::Barrier;

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The moments' decay and the smallest divisor of the steps' sizing (Adam, with its usual values).
const FIRST_DECAY: f32 = 0.9;
const SECOND_DECAY: f32 = 0.999;
const SMALLEST: f32 = 1e-8;

/// What the parts may be numbered in: the smaller holds most things in half the room.
trait Number: Copy + Sync + Element {
    fn part(self) -> i32;
}

impl Number for i16 {
    fn part(self) -> i32 {
        self as i32
    }
}

impl Number for i32 {
    fn part(self) -> i32 {
        self
    }
}

struct Things<'a, P: Number> {
    parts: &'a [P],
    /// Numbers of parts a thing.
    width: usize,
    /// The number each part has as the other side sees it; none where a thing is seen from one side.
    across: &'a [i32],
    sides: usize,
    /// The number each part has in the thing's image, and what the glance says of each image; none where things have
    /// none.
    image: &'a [i32],
    glance_of_image: &'a [f32],
    glance: &'a [f32],
    target: &'a [f32],
    scale: f32,
    unit: f32,
    inputs: usize,
    hidden: usize,
}

impl<P: Number> Things<'_, P> {
    /// How many weights: a row of ``hidden`` for each part there can be, the layer's bias, its output's weights for
    /// each side, and its output's bias.
    fn weights(&self) -> usize {
        (self.inputs + 1 + self.sides) * self.hidden + 1
    }

    /// The parts of thing ``n`` as ``side`` sees them.
    fn seen(&self, n: usize, side: usize) -> impl Iterator<Item = usize> + '_ {
        let (n, imaged) = if n < self.glance.len() { (n, false) } else { (n - self.glance.len(), true) };
        let here = self.parts[n * self.width..(n + 1) * self.width].iter().map(|p| p.part()).filter(|&p| p >= 0);
        here.map(move |p| {
            let p = if imaged { self.image[p as usize] as usize } else { p as usize };
            if side == 0 { p } else { self.across[p] as usize }
        })
    }

    /// What the glance says of thing ``n``, and the chance the slower judgement implies.
    fn told(&self, n: usize) -> (f32, f32) {
        let things = self.glance.len();
        if n < things { (self.glance[n], self.target[n]) } else { (self.glance_of_image[n - things], self.target[n - things]) }
    }

    /// The hidden units of thing ``n`` before they are cut at nought, each side's after the last's, and the chance read
    /// off the glance and them.
    fn read(&self, w: &[f32], n: usize, inner: &mut [f32]) -> f32 {
        let h = self.hidden;
        let bias = &w[self.inputs * h..(self.inputs + 1) * h];
        let mut added = w[self.weights() - 1];
        for side in 0..self.sides {
            let units = &mut inner[side * h..(side + 1) * h];
            units.copy_from_slice(bias);
            for p in self.seen(n, side) {
                for (x, r) in units.iter_mut().zip(&w[p * h..(p + 1) * h]) {
                    *x += r;
                }
            }
            let at = (self.inputs + 1 + side) * h;
            for (x, o) in units.iter().zip(&w[at..at + h]) {
                added += x.max(0.0) * o;
            }
        }
        1.0 / (1.0 + (-(self.told(n).0 + added * self.unit) / self.scale).exp())
    }

    /// What thing ``n`` asks of the weights, added to ``grad``, in a step of ``things`` things.
    fn asks(&self, w: &[f32], n: usize, things: usize, inner: &mut [f32], back: &mut [f32], grad: &mut [f32]) {
        let h = self.hidden;
        let p = self.read(w, n, inner);
        let g = 2.0 * (p - self.told(n).1) * p * (1.0 - p) / self.scale * self.unit / things as f32;
        grad[self.weights() - 1] += g;
        for side in 0..self.sides {
            let units = &inner[side * h..(side + 1) * h];
            let at = (self.inputs + 1 + side) * h;
            let out = &w[at..at + h];
            for j in 0..h {
                back[j] = if units[j] > 0.0 { g * out[j] } else { 0.0 };
            }
            for (a, x) in grad[at..at + h].iter_mut().zip(units) {
                *a += x.max(0.0) * g;
            }
            for (a, b) in grad[self.inputs * h..(self.inputs + 1) * h].iter_mut().zip(back.iter()) {
                *a += b;
            }
            for p in self.seen(n, side) {
                for (a, b) in grad[p * h..(p + 1) * h].iter_mut().zip(back.iter()) {
                    *a += b;
                }
            }
        }
    }

    /// The mean square of the chance's error over the things of ``index``, shared among ``threads``.
    fn loss(&self, w: &[f32], index: &[i32], threads: usize) -> f64 {
        let each = index.len().div_ceil(threads.max(1)).max(1);
        let total: f64 = std::thread::scope(|scope| {
            let shares: Vec<_> = index
                .chunks(each)
                .map(|share| {
                    scope.spawn(move || {
                        let mut inner = vec![0f32; self.sides * self.hidden];
                        let mut sum = 0f64;
                        for &n in share {
                            let e = (self.read(w, n as usize, &mut inner) - self.told(n as usize).1) as f64;
                            sum += e * e;
                        }
                        sum
                    })
                })
                .collect();
            shares.into_iter().map(|s| s.join().expect("a share of the loss")).sum()
        });
        total / index.len().max(1) as f64
    }
}

/// The weights and their moments, written by the threads of a step, each its own share between two barriers.
#[derive(Clone, Copy)]
struct Shared(*mut f32, usize);
// SAFETY: a step's threads read the whole only while none writes, and write disjoint shares; the barriers part the two.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// SAFETY: no thread may be writing while this is read.
    unsafe fn read(&self) -> &[f32] {
        std::slice::from_raw_parts(self.0, self.1)
    }

    /// SAFETY: no other thread may be reading or writing ``from..to``.
    #[allow(clippy::mut_from_ref)]
    unsafe fn share(&self, from: usize, to: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(from), to - from)
    }
}

struct Fit {
    weights: Vec<f32>,
    first: Vec<f32>,
    second: Vec<f32>,
    asked: Vec<Vec<f32>>,
    steps: i32,
}

impl Fit {
    /// One pass over ``order``, ``batch`` things a step, each step of size ``rate``.
    fn pass<P: Number>(&mut self, things: &Things<'_, P>, order: &[i32], batch: usize, rate: f32, pull: f32) {
        let threads = self.asked.len();
        let count = self.weights.len();
        let each = count.div_ceil(threads);
        let together = Barrier::new(threads);
        let (w, m, v) = (Shared(self.weights.as_mut_ptr(), count), Shared(self.first.as_mut_ptr(), count),
                         Shared(self.second.as_mut_ptr(), count));
        let asked: Vec<Shared> = self.asked.iter_mut().map(|a| Shared(a.as_mut_ptr(), count)).collect();
        let before = self.steps;
        std::thread::scope(|scope| {
            for t in 0..threads {
                let (together, asked) = (&together, &asked);
                scope.spawn(move || {
                    let (mut inner, mut back) = (vec![0f32; things.sides * things.hidden], vec![0f32; things.hidden]);
                    let (from, to) = ((t * each).min(count), ((t + 1) * each).min(count));
                    for (n, step) in order.chunks(batch).enumerate() {
                        let mine = step.len().div_ceil(threads);
                        // SAFETY: the weights are only read until the barrier, and each thread adds to its own sums.
                        {
                            let weights = unsafe { w.read() };
                            let sums = unsafe { asked[t].share(0, count) };
                            for &i in step.iter().skip(t * mine).take(mine) {
                                things.asks(weights, i as usize, step.len(), &mut inner, &mut back, sums);
                            }
                        }
                        together.wait();
                        // SAFETY: every thread writes only its own share of the weights, the moments and the sums.
                        let (w, m, v) = unsafe { (w.share(from, to), m.share(from, to), v.share(from, to)) };
                        let at = (before + n as i32 + 1).min(1 << 20);
                        let (a, b) = (1.0 - FIRST_DECAY.powi(at), 1.0 - SECOND_DECAY.powi(at));
                        let (first, rest) = asked.split_first().expect("at least one thread");
                        let sum = unsafe { first.share(from, to) };
                        for other in rest {
                            let other = unsafe { other.share(from, to) };
                            for (s, o) in sum.iter_mut().zip(other.iter_mut()) {
                                *s += *o;
                                *o = 0.0;
                            }
                        }
                        for k in 0..sum.len() {
                            let g = sum[k] + pull * w[k];
                            sum[k] = 0.0;
                            m[k] = FIRST_DECAY * m[k] + (1.0 - FIRST_DECAY) * g;
                            v[k] = SECOND_DECAY * v[k] + (1.0 - SECOND_DECAY) * g * g;
                            w[k] -= rate * (m[k] / a) / ((v[k] / b).sqrt() + SMALLEST);
                        }
                        together.wait();
                    }
                });
            }
        });
        self.steps = before.saturating_add(order.len().div_ceil(batch) as i32);
    }
}

/// A small generator of its own (splitmix64), so that a fit asked for twice comes out the same.
struct Drawn(u64);

impl Drawn {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn even(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// One draw from a normal of spread one.
    fn normal(&mut self) -> f32 {
        ((-2.0 * self.even().ln()).sqrt() * (std::f64::consts::TAU * self.even()).cos()) as f32
    }
}

/// The numbers an array holds, read where they are.
fn numbers<'a, T: Element>(py: Python<'a>, held: &'a PyBuffer<T>, what: &str) -> PyResult<&'a [T]> {
    let cells = held.as_slice(py).ok_or_else(|| PyValueError::new_err(format!("{what}: not one run of numbers")))?;
    // SAFETY: a cell is laid out as the number in it, and whoever asks for a fit leaves the arrays as they are until it
    // is done; the buffers are held until then.
    Ok(unsafe { std::slice::from_raw_parts(cells.as_ptr() as *const T, cells.len()) })
}

fn as_bytes<'py>(py: Python<'py>, x: &[f32]) -> Bound<'py, PyBytes> {
    // SAFETY: the numbers are read as the bytes they are held in.
    PyBytes::new_bound(py, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) })
}

/// How a layer is fitted: the steps, when it stops, and how many threads share them.
struct How {
    batch: usize,
    rate: f32,
    pull: f32,
    passes: usize,
    patience: usize,
    smaller: f32,
    times: usize,
    seed: u64,
    threads: usize,
}

/// The held things' loss by the glance alone and with the best layer, that layer's weights, and the loss after each
/// pass.
fn fitted<P: Number>(seen: &Things<'_, P>, fitted_on: &[i32], held: &[i32], how: &How) -> (f64, f64, Vec<f32>, Vec<f64>) {
    let (hidden, inputs) = (seen.hidden, seen.inputs);
    let mut drawn = Drawn(how.seed);
    let count = seen.weights();
    let mut weights: Vec<f32> = vec![0.0; count];
    for k in (0..inputs * hidden).chain((inputs + 1) * hidden..(inputs + 1 + seen.sides) * hidden) {
        weights[k] = 0.05 * drawn.normal();
    }
    let glance_alone: f64 = held.iter().map(|&n| {
        let (glance, target) = seen.told(n as usize);
        let p = 1.0 / (1.0 + (-glance / seen.scale).exp());
        ((p - target) as f64).powi(2)
    }).sum::<f64>() / held.len().max(1) as f64;
    let mut best = seen.loss(&weights, held, how.threads);
    let mut kept = weights.clone();
    let mut fit = Fit { weights, first: vec![0.0; count], second: vec![0.0; count],
                        asked: (0..how.threads).map(|_| vec![0.0; count]).collect(), steps: 0 };
    let mut order = fitted_on.to_vec();
    let (mut waited, mut made_smaller, mut rate, mut came) = (0, 0, how.rate, Vec::new());
    for _ in 0..how.passes {
        for i in (1..order.len()).rev() {
            order.swap(i, (drawn.next() % (i as u64 + 1)) as usize);
        }
        fit.pass(seen, &order, how.batch, rate, how.pull);
        let now = seen.loss(&fit.weights, held, how.threads);
        came.push(now);
        if now < best {
            best = now;
            kept.copy_from_slice(&fit.weights);
            waited = 0;
            continue;
        }
        waited += 1;
        if waited < how.patience {
            continue;
        }
        if made_smaller >= how.times {
            break;
        }
        made_smaller += 1;
        rate /= how.smaller.max(1.0);
        waited = 0;
        fit.weights.copy_from_slice(&kept);
    }
    (glance_alone, best, kept, came)
}

/// One layer fitted: ``parts`` holds each thing's parts present, ``width`` numbers a thing padded with -1 (int16 or
/// int32), and ``across``, where given, the number each part has as the thing's other side sees it (int32);
/// ``image`` and ``glance_of_image``, given together, the number each part has in the thing's image (int32) and what the
/// glance says of each thing's image (float32): ``fitted_on`` and ``held`` then name the image of thing ``n`` as ``n``
/// and as many more as there are things;
/// ``glance`` and ``target`` (float32) what the glance said and the chance the slower judgement implies; ``fitted_on``
/// and ``held`` (int32) which things it is fitted on and judged by. Each pass foretelling the held things no better
/// than the best so far is one waited; after ``patience`` of them the steps are made ``smaller`` times smaller from the
/// best weights, ``times`` times, and then the fit stops. The held things' loss before and after, the weights (inputs
/// rows, the layer's bias, its output's weights for each side, the output's bias), and the loss after each pass.
#[pyfunction]
#[pyo3(signature = (parts, width, glance, target, fitted_on, held, *, inputs, hidden, scale, unit, batch, rate, pull,
                    passes, patience, seed, across=None, threads=1, smaller=1.0, times=0, image=None,
                    glance_of_image=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn a_layer_fitted<'py>(
    py: Python<'py>, parts: &Bound<'py, PyAny>, width: usize, glance: PyBuffer<f32>, target: PyBuffer<f32>,
    fitted_on: PyBuffer<i32>, held: PyBuffer<i32>, inputs: usize, hidden: usize, scale: f32, unit: f32, batch: usize,
    rate: f32, pull: f32, passes: usize, patience: usize, seed: u64, across: Option<PyBuffer<i32>>, threads: usize,
    smaller: f32, times: usize, image: Option<PyBuffer<i32>>, glance_of_image: Option<PyBuffer<f32>>,
) -> PyResult<(f64, f64, Bound<'py, PyBytes>, Vec<f64>)> {
    let how = How { batch, rate, pull, passes, patience, smaller, times, seed, threads: threads.clamp(1, 64) };
    let (glance, target) = (numbers(py, &glance, "glance")?, numbers(py, &target, "target")?);
    let (fitted_on, held) = (numbers(py, &fitted_on, "fitted_on")?, numbers(py, &held, "held")?);
    let across: &[i32] = match &across {
        Some(numbered) => numbers(py, numbered, "across")?,
        None => &[],
    };
    let image: &[i32] = match &image {
        Some(numbered) => numbers(py, numbered, "image")?,
        None => &[],
    };
    let glance_of_image: &[f32] = match &glance_of_image {
        Some(said) => numbers(py, said, "glance_of_image")?,
        None => &[],
    };
    if image.is_empty() != glance_of_image.is_empty()
        || (!image.is_empty() && (image.len() != inputs || image.iter().any(|&p| p < 0 || p >= inputs as i32)
                                  || glance_of_image.len() != glance.len()))
    {
        return Err(PyValueError::new_err("the image's numbers are not one for each part, or its glances one for each thing"));
    }
    let sides = if across.is_empty() { 1 } else { 2 };
    if sides == 2 && (across.len() != inputs || across.iter().any(|&p| p < 0 || p >= inputs as i32)) {
        return Err(PyValueError::new_err("the other side's numbers are not one for each part"));
    }

    fn checked<P: Number>(py: Python<'_>, seen: Things<'_, P>, fitted_on: &[i32], held: &[i32], how: &How)
                          -> PyResult<(f64, f64, Vec<f32>, Vec<f64>)> {
        let things = seen.glance.len();
        if seen.width == 0 || seen.hidden == 0 || how.batch == 0 || seen.parts.len() != things * seen.width
            || seen.target.len() != things
        {
            return Err(PyValueError::new_err("the things, their parts and their judgements are not as many"));
        }
        if seen.parts.iter().any(|p| p.part() >= seen.inputs as i32)
            || fitted_on.iter().chain(held).any(|&i| i < 0 || i >= (things + seen.glance_of_image.len()) as i32)
        {
            return Err(PyValueError::new_err("a part or a thing is numbered past how many there are"));
        }
        Ok(py.allow_threads(|| fitted(&seen, fitted_on, held, how)))
    }

    let (before, best, weights, came) = if let Ok(parts) = parts.extract::<PyBuffer<i16>>() {
        let parts = numbers(py, &parts, "parts")?;
        checked(py, Things { parts, width, across, sides, image, glance_of_image, glance, target, scale, unit, inputs,
                             hidden }, fitted_on, held,
                &how)?
    } else {
        let parts: PyBuffer<i32> = parts.extract()?;
        let parts = numbers(py, &parts, "parts")?;
        checked(py, Things { parts, width, across, sides, image, glance_of_image, glance, target, scale, unit, inputs,
                             hidden }, fitted_on, held,
                &how)?
    };
    Ok((before, best, as_bytes(py, &weights), came))
}

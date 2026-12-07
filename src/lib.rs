// Copyright (c) 2021 Steven Atkinson
//
// Rust port of the MADGRAD update in madgrad/core.py.
// Licensed under the MIT License; the full notice is in LICENSE.

#![forbid(unsafe_code)]

//! MADGRAD optimizer (Defazio and Jelassi, arXiv:2101.11075).
//!
//! This crate ports the update rule from Steven Atkinson's JAX implementation
//! (`madgrad/core.py`), including its constructor defaults. One step is
//!
//! ```text
//! λ = step_size(i) * sqrt(i + 1)
//! s = s + λ g
//! ν = ν + λ g²
//! z = x0 - s / (ν^(1/3) + ε)
//! x = (1 - momentum(i)) x + momentum(i) z
//! ```
//!
//! If `ν^(1/3) + ε` is zero and `s` is zero, the quotient is treated as zero
//! so a zero accumulator cannot write NaN into the parameters. A nonzero `s`
//! with a zero denominator still follows IEEE division.
//!
//! `i` is the zero-based step the caller passes to [`Madgrad::update`]. `x0`
//! is the parameter vector from [`Madgrad::init`] and does not move. `momentum`
//! is the paper's mixing weight on `z` (Algorithm 1's `c`), which is how
//! `madgrad/core.py` applies the argument. It is not the β argument of the
//! Facebook Research PyTorch package, where the weight on `z` is `1 - β`.
//!
//! [`Schedule`] matches JAX `make_schedule`: an `f64` is constant, and a
//! `Fn(u64) -> f64` is evaluated at the step index.

/// Scalar hyperparameter, constant or indexed by the zero-based step.
pub trait Schedule {
    /// Value of this hyperparameter at `step`.
    fn at(&self, step: u64) -> f64;
}

impl Schedule for f64 {
    fn at(&self, _step: u64) -> f64 {
        *self
    }
}

impl<F> Schedule for F
where
    F: Fn(u64) -> f64,
{
    fn at(&self, step: u64) -> f64 {
        self(step)
    }
}

/// Failure of [`Madgrad::update`] when the gradient length disagrees with the state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateError {
    /// Length of the parameter vector stored in the state.
    pub params: usize,
    /// Length of the gradient passed to the update.
    pub grad: usize,
}

impl std::fmt::Display for UpdateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MADGRAD gradient length {} does not match parameter length {}",
            self.grad, self.params
        )
    }
}

impl std::error::Error for UpdateError {}

/// Parameters and MADGRAD accumulators.
///
/// [`State::params`] is the JAX `get_params` projection.
#[derive(Debug, Clone, PartialEq)]
#[must_use = "MADGRAD state holds the parameters and accumulators"]
pub struct State {
    params: Vec<f64>,
    s: Vec<f64>,
    nu: Vec<f64>,
    x0: Vec<f64>,
}

impl State {
    /// Current parameters.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// Accumulated weighted gradient `s`.
    pub fn s(&self) -> &[f64] {
        &self.s
    }

    /// Accumulated weighted squared gradient `ν`.
    pub fn nu(&self) -> &[f64] {
        &self.nu
    }

    /// Anchor parameters captured by [`Madgrad::init`].
    pub fn x0(&self) -> &[f64] {
        &self.x0
    }
}

/// MADGRAD hyperparameters and the update rule.
///
/// `S` and `M` are the step-size and momentum schedules. Both default to a
/// constant [`f64`].
#[derive(Debug, Clone, PartialEq)]
pub struct Madgrad<S = f64, M = f64> {
    step_size: S,
    momentum: M,
    epsilon: f64,
}

impl Default for Madgrad<f64, f64> {
    /// JAX constructor defaults: step size `0.01`, momentum `0.9`, epsilon `1e-6`.
    fn default() -> Self {
        Self::new(0.01, 0.9, 1.0e-6)
    }
}

impl<S: Schedule, M: Schedule> Madgrad<S, M> {
    /// Optimizer with the given schedules and denominator epsilon.
    ///
    /// `step_size` and `momentum` may be an [`f64`] or any `Fn(u64) -> f64`.
    pub fn new(step_size: S, momentum: M, epsilon: f64) -> Self {
        Self {
            step_size,
            momentum,
            epsilon,
        }
    }

    /// Step-size schedule.
    pub fn step_size(&self) -> &S {
        &self.step_size
    }

    /// Momentum schedule. This is the weight on `z`, matching `madgrad/core.py`.
    pub fn momentum(&self) -> &M {
        &self.momentum
    }

    /// Denominator epsilon.
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Initialize accumulators at `params`.
    ///
    /// `s` and `ν` start at zero. The anchor `x0` is a copy of `params`.
    pub fn init(&self, params: &[f64]) -> State {
        let n = params.len();
        State {
            params: params.to_vec(),
            s: vec![0.0; n],
            nu: vec![0.0; n],
            x0: params.to_vec(),
        }
    }

    /// One MADGRAD step at zero-based index `step`.
    ///
    /// Returns a new state. The anchor `x0` is copied through unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`UpdateError`] when `grad.len()` differs from the parameter length.
    ///
    /// # Examples
    ///
    /// ```
    /// use madgrad::Madgrad;
    ///
    /// let opt = Madgrad::new(1.0, 0.5, 0.0);
    /// let state = opt.init(&[2.0, 0.0, -1.0]);
    /// let state = opt.update(0, &[1.0, 8.0, 1.0], &state).unwrap();
    /// assert_eq!(state.params(), &[1.5, -1.0, -1.5]);
    /// ```
    pub fn update(&self, step: u64, grad: &[f64], state: &State) -> Result<State, UpdateError> {
        if grad.len() != state.params.len() {
            return Err(UpdateError {
                params: state.params.len(),
                grad: grad.len(),
            });
        }
        debug_assert_eq!(state.s.len(), state.params.len());
        debug_assert_eq!(state.nu.len(), state.params.len());
        debug_assert_eq!(state.x0.len(), state.params.len());

        let step_size = self.step_size.at(step);
        let momentum = self.momentum.at(step);
        let lambda = step_size * (step as f64 + 1.0).sqrt();
        let keep = 1.0 - momentum;
        let n = grad.len();
        let mut params = Vec::with_capacity(n);
        let mut s = Vec::with_capacity(n);
        let mut nu = Vec::with_capacity(n);

        let rows = state
            .params
            .iter()
            .copied()
            .zip(state.s.iter().copied())
            .zip(state.nu.iter().copied())
            .zip(state.x0.iter().copied())
            .zip(grad.iter().copied());
        for ((((x, s_prev), nu_prev), x0), g) in rows {
            let s_i = s_prev + lambda * g;
            let nu_i = nu_prev + lambda * g * g;
            let denom = nu_i.cbrt() + self.epsilon;
            // 0/0 is NaN in IEEE, and a zero momentum weight does not cancel it
            // because 0 * NaN is NaN. The update's limit is a zero contribution.
            let z = if denom == 0.0 && s_i == 0.0 {
                x0
            } else {
                x0 - s_i / denom
            };
            params.push(keep * x + momentum * z);
            s.push(s_i);
            nu.push(nu_i);
        }

        Ok(State {
            params,
            s,
            nu,
            x0: state.x0.clone(),
        })
    }
}

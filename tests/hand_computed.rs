// Copyright (c) 2021 Steven Atkinson
//
// Numerical checks for the Rust MADGRAD port. MIT License; see LICENSE.

use madgrad::{Madgrad, UpdateError};

/// Hand-computed vector.
///
/// `step_size = 1`, `momentum = 0.5` (weight on `z`), `epsilon = 0`, `i = 0`.
/// `λ = 1 * sqrt(1) = 1`.
///
/// ```text
/// x0 = [2, 0, -1]
/// g  = [1, 8, 1]
/// s  = [1, 8, 1]
/// ν  = [1, 64, 1]
/// ν^(1/3) = [1, 4, 1]
/// s / ν^(1/3) = [1, 2, 1]
/// z = [1, -2, -2]
/// x = 0.5 * x0 + 0.5 * z = [1.5, -1, -1.5]
/// ```
///
/// Later steps use `g = 0`, so `s`, `ν`, and `z` stay put and only the mix
/// toward `z` moves. That fails if the anchor is replaced by the current `x`.
#[test]
fn hand_computed_cube_root_vector_and_later_steps() {
    let opt = Madgrad::new(1.0, 0.5, 0.0);
    let x0 = [2.0, 0.0, -1.0];
    let state = opt.init(&x0);

    let state = opt.update(0, &[1.0, 8.0, 1.0], &state).unwrap();
    assert_eq!(state.params(), &[1.5, -1.0, -1.5]);
    assert_eq!(state.s(), &[1.0, 8.0, 1.0]);
    assert_eq!(state.nu(), &[1.0, 64.0, 1.0]);
    assert_eq!(state.x0(), &x0);

    // i = 1, g = 0: x = 0.5 * [1.5, -1, -1.5] + 0.5 * [1, -2, -2]
    let state = opt.update(1, &[0.0, 0.0, 0.0], &state).unwrap();
    assert_eq!(state.params(), &[1.25, -1.5, -1.75]);
    assert_eq!(state.s(), &[1.0, 8.0, 1.0]);
    assert_eq!(state.nu(), &[1.0, 64.0, 1.0]);
    assert_eq!(state.x0(), &x0);

    // i = 2, g = 0: x = 0.5 * [1.25, -1.5, -1.75] + 0.5 * [1, -2, -2]
    let state = opt.update(2, &[0.0, 0.0, 0.0], &state).unwrap();
    assert_eq!(state.params(), &[1.125, -1.75, -1.875]);
    assert_eq!(state.x0(), &x0);
}

/// Epsilon enters the denominator, and momentum is not one half, so a swapped
/// mix `(momentum * x + (1 - momentum) * z)` cannot pass.
///
/// ```text
/// λ = 1, g = [1, 1, 1], ε = 1, c = 0.25
/// s = ν = [1, 1, 1], ν^(1/3) = [1, 1, 1]
/// s / (ν^(1/3) + ε) = [0.5, 0.5, 0.5]
/// z = [4, -2, 1] - [0.5, 0.5, 0.5] = [3.5, -2.5, 0.5]
/// x = 0.75 * x0 + 0.25 * z = [3.875, -2.125, 0.875]
/// ```
#[test]
fn hand_computed_epsilon_and_asymmetric_momentum() {
    let opt = Madgrad::new(1.0, 0.25, 1.0);
    let state = opt.init(&[4.0, -2.0, 1.0]);
    let state = opt.update(0, &[1.0, 1.0, 1.0], &state).unwrap();
    assert_eq!(state.params(), &[3.875, -2.125, 0.875]);
    assert_eq!(state.s(), &[1.0, 1.0, 1.0]);
    assert_eq!(state.nu(), &[1.0, 1.0, 1.0]);
}

/// `i = 3` makes `sqrt(i + 1) = 2`. With step size 4, `λ = 8`.
///
/// ```text
/// s = ν = [8, 8, 8], ν^(1/3) = [2, 2, 2]
/// s / ν^(1/3) = [4, 4, 4]
/// z = [10, 0, -4] - [4, 4, 4] = [6, -4, -8]
/// x = 0.5 * x0 + 0.5 * z = [8, -2, -6]
/// ```
#[test]
fn hand_computed_step_index_scales_lambda() {
    let opt = Madgrad::new(4.0, 0.5, 0.0);
    let state = opt.init(&[10.0, 0.0, -4.0]);
    let state = opt.update(3, &[1.0, 1.0, 1.0], &state).unwrap();
    assert_eq!(state.params(), &[8.0, -2.0, -6.0]);
    assert_eq!(state.s(), &[8.0, 8.0, 8.0]);
    assert_eq!(state.nu(), &[8.0, 8.0, 8.0]);
}

/// A negative gradient must be squared inside `ν` and kept signed inside `s`.
///
/// ```text
/// g = [-1, -1, -1], λ = 1, ε = 0, c = 0.5
/// s = [-1, -1, -1], ν = [1, 1, 1]
/// z = [4, 0, -2] - [-1, -1, -1] = [5, 1, -1]
/// x = 0.5 * x0 + 0.5 * z = [4.5, 0.5, -1.5]
/// ```
#[test]
fn hand_computed_negative_gradient_squares_in_nu() {
    let opt = Madgrad::new(1.0, 0.5, 0.0);
    let state = opt.init(&[4.0, 0.0, -2.0]);
    let state = opt.update(0, &[-1.0, -1.0, -1.0], &state).unwrap();
    assert_eq!(state.params(), &[4.5, 0.5, -1.5]);
    assert_eq!(state.s(), &[-1.0, -1.0, -1.0]);
    assert_eq!(state.nu(), &[1.0, 1.0, 1.0]);
}

/// `momentum = 0` leaves `x` at `x0` while still accumulating `s` and `ν`.
/// `momentum = 1` replaces `x` with `z`.
#[test]
fn hand_computed_momentum_zero_and_one() {
    let x0 = [3.0, 4.0];
    let grad = [1.0, 1.0];

    let frozen = Madgrad::new(1.0, 0.0, 0.0);
    let state = frozen.update(0, &grad, &frozen.init(&x0)).unwrap();
    assert_eq!(state.params(), &x0);
    assert_eq!(state.s(), &grad);
    assert_eq!(state.nu(), &[1.0, 1.0]);

    let replaced = Madgrad::new(1.0, 1.0, 0.0);
    let state = replaced.update(0, &grad, &replaced.init(&x0)).unwrap();
    // z = [3, 4] - [1, 1] = [2, 3]
    assert_eq!(state.params(), &[2.0, 3.0]);
}

/// JAX defaults on a short vector. `s` and `ν` below are exact products;
/// the parameter vector is the f64 value of the same closed form (libm cube root).
///
/// ```text
/// λ = 0.01, g = [0.5, -1, 2], ε = 1e-6, c = 0.9, x0 = [1, -2, 0.5]
/// s = [0.005, -0.01, 0.02]
/// ν = [0.0025, 0.01, 0.04]
/// x = 0.1 * x0 + 0.9 * (x0 - s / (ν^(1/3) + ε))
/// ```
#[test]
fn default_hyperparameters_numeric_vector() {
    let opt = Madgrad::default();
    assert_eq!(*opt.step_size(), 0.01);
    assert_eq!(*opt.momentum(), 0.9);
    assert_eq!(opt.epsilon(), 1.0e-6);

    let state = opt.init(&[1.0, -2.0, 0.5]);
    let state = opt.update(0, &[0.5, -1.0, 2.0], &state).unwrap();
    let expected = [
        0.966_843_960_808_022,
        -1.958_225_894_395_707,
        0.447_367_834_609_553_6,
    ];
    assert_eq!(state.params().len(), expected.len());
    for (got, want) in state.params().iter().zip(expected) {
        assert!((got - want).abs() <= 1e-15, "got {got:.17} want {want:.17}");
    }
}

#[test]
fn schedule_is_read_at_the_given_step() {
    let opt = Madgrad::new(
        |step| if step == 3 { 4.0 } else { 0.0 },
        |step| if step == 3 { 0.5 } else { 1.0 },
        0.0,
    );
    let state = opt.init(&[10.0, 0.0, -4.0]);
    let state = opt.update(3, &[1.0, 1.0, 1.0], &state).unwrap();
    assert_eq!(state.params(), &[8.0, -2.0, -6.0]);
}

#[test]
fn init_copies_params_and_zeros_accumulators() {
    let opt = Madgrad::new(0.01, 0.9, 1.0e-6);
    let mut params = vec![1.0, -2.0];
    let state = opt.init(&params);
    params[0] = 9.0;
    assert_eq!(state.params(), &[1.0, -2.0]);
    assert_eq!(state.x0(), &[1.0, -2.0]);
    assert_eq!(state.s(), &[0.0, 0.0]);
    assert_eq!(state.nu(), &[0.0, 0.0]);
}

#[test]
fn rejects_gradient_length_mismatch() {
    let opt = Madgrad::default();
    let state = opt.init(&[1.0, 2.0, 3.0]);
    let err = opt.update(0, &[1.0], &state).unwrap_err();
    assert_eq!(err, UpdateError { params: 3, grad: 1 });
    let rendered = err.to_string();
    assert!(rendered.contains('3') && rendered.contains('1'));
    assert_eq!(state.params(), &[1.0, 2.0, 3.0]);
}

/// `ε = 0` and `g = 0` make `s = 0` and `ν^(1/3) + ε = 0`. The quotient's
/// limit is 0, so `z = x0` and `x` stays at `x0` instead of becoming NaN.
#[test]
fn zero_epsilon_and_zero_gradient_stays_finite() {
    let opt = Madgrad::new(0.01, 0.9, 0.0);
    let x0 = [1.25, -3.5];
    let state = opt.update(0, &[0.0, 0.0], &opt.init(&x0)).unwrap();
    assert_eq!(state.params(), &x0);
    assert!(state.params().iter().all(|v| v.is_finite()));
    assert_eq!(state.s(), &[0.0, 0.0]);
    assert_eq!(state.nu(), &[0.0, 0.0]);
}

/// A zero coordinate must not change the hand update of its neighbor.
///
/// ```text
/// λ = 1, c = 1, ε = 0, x0 = [4, 4], g = [0, 1]
/// s = [0, 1], ν = [0, 1]
/// z = [4, 4 - 1] = [4, 3]
/// x = z
/// ```
#[test]
fn zero_denominator_coordinate_does_not_poison_its_neighbor() {
    let opt = Madgrad::new(1.0, 1.0, 0.0);
    let state = opt.update(0, &[0.0, 1.0], &opt.init(&[4.0, 4.0])).unwrap();
    assert_eq!(state.params(), &[4.0, 3.0]);
    assert_eq!(state.s(), &[0.0, 1.0]);
    assert_eq!(state.nu(), &[0.0, 1.0]);
}

#[test]
fn empty_parameter_vector() {
    let opt = Madgrad::default();
    let state = opt.init(&[]);
    let state = opt.update(0, &[], &state).unwrap();
    assert!(state.params().is_empty());
    assert!(state.s().is_empty());
    assert!(state.nu().is_empty());
    assert!(state.x0().is_empty());
}

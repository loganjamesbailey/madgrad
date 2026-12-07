# REVIEW

Review of the Rust MADGRAD port on `rust-port`. Lines refer to that tree. Findings are ordered critical, high, medium, low.

## Critical

None open.

A zero denominator used to be able to write NaN into the parameters: IEEE `0/0` is NaN, and `0 * NaN` is NaN, so even a zero weight on `z` does not drop it. That path is fixed at `src/lib.rs:220`. If `s` is `0` and `ν^(1/3) + ε` is `0`, `z` stays at the anchor. A nonzero numerator with a zero denominator is still an IEEE infinity. VERIFIED by `tests/hand_computed.rs:192` and `tests/hand_computed.rs:211`.

## High

1. `src/lib.rs:18` and `src/lib.rs:225` apply `momentum` as the weight on `z`: `x = (1 - momentum) x + momentum z`. The default at `src/lib.rs:123` is `0.9`, copied from `madgrad/core.py:10` and `madgrad/core.py:29`. In the paper's Algorithm 1 that weight is `c`, and the text says `c = 0.1` corresponds to the usual β of `0.9`. The Facebook Research implementation sets `ck = 1 - momentum` and then mixes with `ck` on `z`, so its default momentum `0.9` puts weight `0.1` on `z`. Calling this crate with those published defaults puts weight `0.9` on `z` instead. The crate docs state this at `src/lib.rs:26`. It was not changed: the port target is `madgrad/core.py`, and `tests/hand_computed.rs:61` locks the source weighting. VERIFIED against `madgrad/core.py`, the paper's Algorithm 1, and `facebookresearch/madgrad` `madgrad.py`.

## Medium

1. `src/lib.rs:158` takes one `&[f64]` vector. There is no `f32` path, no shape metadata, and no pytree. The JAX `@optimizer` wrapper maps the same elementwise step over leaves, so a flattened vector matches the arithmetic and drops the tree structure. JAX was not executed. UNVERIFIED against JAX numeric output.
2. `src/lib.rs:214` is the whole coordinate update. Weight decay, sparse gradients, decoupled decay, and float16 are absent. They are absent from `madgrad/core.py` and present in the Facebook Research `step`. VERIFIED by reading both.
3. `src/lib.rs:202` allocates new `params`, `s`, and `ν` on every call, and `src/lib.rs:234` clones the anchor. The JAX update also returns a new state. The anchor does not change, so the clone is pure traffic. Cost is linear in the parameter count.
4. `src/lib.rs:217` uses `f64::cbrt`, not `pow(ν, 1/3)`. VERIFIED here: `cbrt(64)` is `4` and `powf(64, 1/3)` is not. Hand tests need the exact root. Bitwise agreement with JAX `jnp.power` is UNVERIFIED.
5. `.github/workflows/python-package.yml:39` still runs `pytest tests` only. `cargo test` is not in CI. `examples/basic.py:37` is still the JAX training demo. `README.md:1` still describes only the JAX package.

## Low

1. `src/lib.rs:132` accepts any finite or non-finite step size, momentum, and epsilon. The Facebook Research constructor rejects momentum outside `[0, 1)`, a negative learning rate, and a negative epsilon. `madgrad/core.py` does not. Momentum `0` leaves `x` unchanged (`tests/hand_computed.rs:109`), which matches `c = 0` in the paper and does not match that package's `momentum == 0` branch (that branch sets the parameters to `z`).
2. `src/lib.rs:186` does not store the step counter. The caller passes `i`, as in the JAX `update(i, g, state)`. Skipping or repeating an index changes `λ` at `src/lib.rs:199`.
3. `src/lib.rs:199` converts the step with `step as f64`. Integers above `2^53` are not exact in `f64`, so `sqrt(i + 1)` drifts for those indexes.
4. A negative `ν` (negative step size can produce one) uses the real cube root at `src/lib.rs:217`. JAX `power` of a negative non-integer is NaN. The algorithm's `ν` stays non-negative when the step size is non-negative.
5. `tests/hand_computed.rs` sits next to the pytest files. Pytest's default collection is `test_*.py` and `*_test.py`, so the Rust file should be ignored. UNVERIFIED: pytest was not run.

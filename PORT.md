# PORT

Rust port of the MADGRAD update rule from `madgrad/core.py`, on branch `rust-port`. `main` is not modified. The MIT license and the Copyright (c) 2021 Steven Atkinson notice in `LICENSE` are unchanged.

## Status

The update rule, its constructor defaults, and JAX-style constant or step-indexed schedules are in the `madgrad` crate (`src/lib.rs`). `cargo test` is the check for that rule.

Group: AI/ML tooling. Original language: Python (JAX). This Origin repo is a third-party fork. Visibility was private before this port and was not changed.

## Update rule

VERIFIED by reading `madgrad/core.py:23-30` and `src/lib.rs:197-225`. One zero-based step `i` does:

```text
λ = step_size(i) * sqrt(i + 1)
s = s + λ g
ν = ν + λ g²
z = x0 - s / (ν^(1/3) + ε)
x = (1 - momentum(i)) x + momentum(i) z
```

`x0` is the vector passed to `Madgrad::init` and is not updated. `momentum` is the weight on `z`. That is Algorithm 1's `c` in Defazio and Jelassi, arXiv:2101.11075, and it is how `madgrad/core.py:29` uses the argument. It is not the β argument of the Facebook Research PyTorch package.

Defaults match `madgrad/core.py:10`: step size `0.01`, momentum `0.9`, epsilon `1e-6` (`src/lib.rs:123`).

Cube roots use `f64::cbrt` (`src/lib.rs:217`). VERIFIED in this environment: `64f64.cbrt()` is `4`, while `64f64.powf(1.0/3.0)` is not. The hand-computed tests need the exact root. Bitwise equality with JAX `jnp.power` was not run. UNVERIFIED against JAX.

When `ν^(1/3) + ε` is `0` and `s` is `0`, the quotient is treated as `0` so the parameters stay finite (`src/lib.rs:220`). Raw IEEE division of that case is NaN, including in the JAX expression. A nonzero `s` with a zero denominator still follows IEEE division. VERIFIED by `tests/hand_computed.rs:192` and `tests/hand_computed.rs:211`.

## Tests

VERIFIED: `cargo test --offline` and `cargo test --offline --release` both passed on rustc 1.83.0. Result: 12 integration tests, 0 library tests, 1 doctest, 0 failures.

The hand-computed vector is `tests/hand_computed.rs:26`.

```text
x0 = [2, 0, -1], g = [1, 8, 1], step size 1, momentum 0.5, epsilon 0, i = 0
λ = 1
s = [1, 8, 1], ν = [1, 64, 1], ν^(1/3) = [1, 4, 1]
z = [1, -2, -2]
x = [1.5, -1, -1.5]
```

Two later zero-gradient steps keep that anchor and yield `[1.25, -1.5, -1.75]`, then `[1.125, -1.75, -1.875]`. Further exact cases cover epsilon, an asymmetric momentum weight, `sqrt(i + 1)` at `i = 3`, a negative gradient, and momentum `0` and `1`.

Run `cargo test` from the repository root.

## Left

- The linear-regression demo (`examples/basic.py`), pytest install check (`tests/test_install.py:8`), packaging, and the Python workflow (`.github/workflows/python-package.yml:39`) are unchanged. `pytest` was not run here. UNVERIFIED.
- No `f32`, ndarray, or pytree type. A JAX pytree is updated elementwise with one shared step index, so a flattened `f64` vector matches that arithmetic. Shapes are not stored. JAX itself was not executed. UNVERIFIED against JAX outputs.
- Weight decay, sparse gradients, decoupled decay, and float16 are not in `madgrad/core.py`. They are not in this crate. The Facebook Research implementation has them. VERIFIED by reading that package's `step` and by reading `madgrad/core.py`.
- That package also uses `lr + eps` inside `λ` when `lr != 0`, and it treats its momentum argument as β with weight `1 - β` on `z`. Neither change is in the paper's Algorithm 1 or in `madgrad/core.py`. They were not ported.
- The paper writes the mix with `c_{k+1}`. `madgrad/core.py` evaluates `momentum(i)` at the current index. For a constant momentum those are the same value. A custom schedule follows the JAX index. VERIFIED by reading Algorithm 1 and `madgrad/core.py:29`.
- README still describes only the JAX package (`README.md:1`).
- No Rust job was added to GitHub Actions. This port does not push to GitHub.
- `Cargo.toml` sets `publish = false` so this crate is not published from this tree.

## Mirror detach

Inbound mirror detach was attempted before any push and failed. The mirror was not removed.

Command: `origin repo mirror detach -R nebulaaudio/madgrad -y --json org,name,detached`

Exit code: 1

Error: `Your Origin token is not scoped for nebulaaudio/madgrad. This is a limit on the token, not on your account's access to the repository.`

The same command without `-R`, from this clone, returned the same error and exit code.

VERIFIED after that failure, and before the branch push: Origin still reported `mirror.status = inbound`, `mirror.source = github`, visibility `private`, default branch `main`.

`git push -u origin rust-port` was then accepted by Origin. The server printed a GitHub URL for opening a pull request. No pull request was opened. VERIFIED by a read-only branch list after the push: `loganjamesbailey/madgrad` branch `rust-port` points at the same commit as Origin, and `main` there is still `d0077821a1597388132bc2b7be60eb6c410cdce4`. This agent did not run a GitHub push, delete, or rewrite. The inbound mirror was still attached, and the Origin push showed up on that GitHub fork.

## License

MIT. Copyright (c) 2021 Steven Atkinson. VERIFIED by reading `LICENSE`. The Rust sources point at that file. The license was not changed.

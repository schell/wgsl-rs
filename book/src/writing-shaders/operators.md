# Operators

wgsl-rs transpiles Rust operators to their WGSL equivalents. Most have a 1:1 mapping.

## Arithmetic

| Rust | WGSL | Description |
| --- | --- | --- |
| `a + b` | `a + b` | addition |
| `a - b` | `a - b` | subtraction |
| `a * b` | `a * b` | multiplication |
| `a / b` | `a / b` | division |
| `a % b` | `a % b` | remainder |

## Integer Overflow

On the GPU, WGSL integer `+`, `-` and `*` on `i32` and `u32` wrap modulo
2<sup>32</sup>: `u32::MAX + 1` is `0`, and `i32::MAX + 1` is `i32::MIN`. The
round-trip tests `vec_overflow_i32` and `vec_overflow_u32` check this against
real GPUs.

On the CPU, your shader code is plain Rust, so the usual Rust rules apply:

- **Vectors wrap.** The wgsl-rs vector types (`Vec2i`, `Vec3u` and the rest)
  use wrapping arithmetic internally, so they match the GPU in every build
  profile.
- **Scalars follow your build profile.** A debug build panics on `i32` or
  `u32` overflow; a release build wraps. Scalars do not wrap on their own.

If shared code relies on scalars wrapping, run its CPU-side tests in release
mode, or set `overflow-checks = false` for the profile you test with:

```toml
[profile.test]
overflow-checks = false
```

### Division

`x / 0` and `x % 0` panic on the CPU in every build profile, for scalars and
vectors alike. `i32::MIN / -1` and `i32::MIN % -1` also panic for scalars;
the wgsl-rs vector types wrap `/` like `+ - *` above, but `%` still panics.
WGSL gives no useful result for any of these, so guard the divisor in code
that runs in both worlds:

```rust
pub fn safe_div(a: u32, b: u32) -> u32 {
    // `select` evaluates both arguments, so divide by a divisor that is never 0.
    let divisor = select(b, 1u32, b == 0u32);
    select(a / divisor, 0u32, b == 0u32)
}
```

### Numeric functions

Method-call syntax is for swizzles only. Numeric operations are free
functions, as in WGSL: write `abs(x)`, `min(a, b)`, `max(a, b)` and
`select(f, t, cond)`, not `x.abs()` or `a.min(b)`.

## Comparison

| Rust | WGSL |
| --- | --- |
| `a == b` | `a == b` |
| `a != b` | `a != b` |
| `a < b` | `a < b` |
| `a <= b` | `a <= b` |
| `a > b` | `a > b` |
| `a >= b` | `a >= b` |

## Logical

| Rust | WGSL |
| --- | --- |
| `a && b` | `a && b` |
| `a \|\| b` | `a \|\| b` |
| `!a` | `!a` |

## Bitwise

| Rust | WGSL | Description |
| --- | --- | --- |
| `a & b` | `a & b` | bitwise and |
| `a \| b` | `a \| b` | bitwise or |
| `a ^ b` | `a ^ b` | bitwise xor |
| `a << n` | `a << n` | shift left |
| `a >> n` | `a >> n` | shift right |

`&`, `|`, and `^` work on the integer types — `i32`, `u32`, and their
vectors (`Vec2i`/`Vec3i`/`Vec4i` and the `u` equivalents) — with vector
operands applying the operator componentwise. Floating-point and boolean
vectors do not support them. The shifts are currently scalar-only: `<<`
and `>>` do not compile on vectors in wgsl-rs, even though the WGSL spec
permits them.

## Precedence & Parentheses

Rust and WGSL disagree about the relative precedence of the bitwise and
shift operators versus the comparisons. Rust binds `&`, `^`, `|`, `<<`
and `>>` tighter than `==`, `!=`, `<`, `<=`, `>` and `>=`; WGSL binds the
comparisons tighter. In Rust, `x & mask == flags` means
`(x & mask) == flags` — while the same text in WGSL would mean
`x & (mask == flags)`, which does not even type-check.

To keep the two languages from disagreeing, wgsl-rs emits every binary
expression parenthesized, so the generated WGSL always evaluates exactly
like the Rust you wrote:

```rust
pub fn hit(x: u32) -> bool {
    x & 3 == 3
}
```

```wgsl
fn hit(x: u32) -> bool {
    return ((x & 3) == 3);
}
```

Explicit grouping is preserved — for integer operands, `!(a & b)` renders as `~(a & b)`, while the parentheses remain around `a & b`. For boolean expressions, `!` remains WGSL's logical-not operator.

Generated WGSL may contain visually redundant parentheses (`(a + b)` where `a + b` would do). That is harmless: it guarantees your expression structure survives WGSL's precedence rules exactly as you wrote it in Rust. See
[issue #159](https://github.com/schell/wgsl-rs/issues/159) for the
original report.

## Compound Assignment

`+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=` all transpile directly:

```rust
pub fn bump(x: ptr!(function, f32)) {
    *x += 1.0;
    *x *= 2.0;
}
```

> Mutable references in function signatures must use the [`ptr!`](../examples/ptr.md) macro — bare `&mut T` parameters are not supported in `#[wgsl]` modules.

## `select`

`select(false_val, true_val, condition)` maps to the WGSL `select` builtin. Argument order matches WGSL:

```rust
pub fn abs_or(x: f32, sign: bool) -> f32 {
    select(-x, x, sign)
}
```

```wgsl
fn abs_or(x: f32, sign: bool) -> f32 {
  return select(-x, x, sign);
}
```

## Unary

| Rust | WGSL | Description |
| --- | --- | --- |
| `-a` | `-a` | negation |
| `!a` | `!a` | logical/bitwise not |
| `*p` | `*p` | dereference (for `ptr!`) |

## `as` Casts

`as` casts are transpiled when meaningful in WGSL. The common case is `as usize` for array indexing — this is stripped in WGSL, which uses the index directly:

```rust
pub fn at(arr: Vec4f, i: u32) -> f32 {
    arr[i as usize]
}
```

```wgsl
fn at(arr: vec4<f32>, i: u32) -> f32 {
  return arr[i];
}
```
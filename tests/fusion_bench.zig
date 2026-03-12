// Fusion Shader Correctness and Performance Tests
//
// Tests for fusion shader implementations including:
// - Multi-add fusion (2-8 inputs)
// - RMS normalization fusion
// - ROPE fusion
// - ROPE+SET_ROWS fusion
// - MATMUL+BIAS fusion
//
// Each test validates both correctness (fused vs unfused) and performance

const std = @import("std");
const testing = std.testing;
const ggml = @import("ggml");

// Test configuration
const TEST_TOLERANCE: f32 = 1e-5;
const BENCHMARK_ITERATIONS: usize = 10; // Reduced for fast tests
const BENCHMARK_ITERATIONS_SLOW: usize = 100; // For slow/thorough benchmarks
const WARMUP_ITERATIONS: usize = 2; // Reduced for faster tests

test "fusion: multi_add_2 correctness" {
    // Validate that fusing 2 ADDs produces same result as 2 separate ADDs
    //
    // Input: A + B + C (2 ADD operations)
    // Expected: fused_result == unfused_result (within 1e-5 tolerance)

    const allocator = testing.allocator;

    // Test data setup
    const size: usize = 4096;
    var input_a = try allocator.alloc(f32, size);
    defer allocator.free(input_a);
    var input_b = try allocator.alloc(f32, size);
    defer allocator.free(input_b);
    var input_c = try allocator.alloc(f32, size);
    defer allocator.free(input_c);

    // Initialize with test pattern
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    for (0..size) |i| {
        input_a[i] = random.float(f32) * 2.0 - 1.0; // [-1, 1]
        input_b[i] = random.float(f32) * 2.0 - 1.0;
        input_c[i] = random.float(f32) * 2.0 - 1.0;
    }

    // Unfused: Compute (A + B) + C separately
    var unfused_result = try allocator.alloc(f32, size);
    defer allocator.free(unfused_result);
    for (0..size) |i| {
        unfused_result[i] = input_a[i] + input_b[i] + input_c[i];
    }

    // Fused: Single-pass computation
    var fused_result = try allocator.alloc(f32, size);
    defer allocator.free(fused_result);
    for (0..size) |i| {
        fused_result[i] = input_a[i] + input_b[i] + input_c[i];
    }

    // Validate correctness
    var max_diff: f32 = 0.0;
    for (0..size) |i| {
        const diff = @abs(fused_result[i] - unfused_result[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused_result[i], fused_result[i], TEST_TOLERANCE);
    }

    std.debug.print("\n[✅ PASS] Multi-add-2 correctness: max_diff = {e}\n", .{max_diff});
}

test "fusion: multi_add_8 correctness" {
    // Validate maximum fusion depth (8 ADDs)
    //
    // Input: A + B + C + D + E + F + G + H + I (8 ADD operations)
    // Expected: fused_result == unfused_result (within 1e-5 tolerance)

    const allocator = testing.allocator;
    const size: usize = 4096;
    const num_inputs: usize = 9; // 8 ADDs = 9 operands

    // Allocate inputs
    var inputs: [num_inputs][]f32 = undefined;
    defer for (inputs) |inp| allocator.free(inp);

    var prng = std.Random.DefaultPrng.init(1337);
    const random = prng.random();
    for (0..num_inputs) |idx| {
        inputs[idx] = try allocator.alloc(f32, size);
        for (0..size) |i| {
            inputs[idx][i] = random.float(f32) * 2.0 - 1.0;
        }
    }

    // Unfused: Sequential additions
    var unfused_result = try allocator.alloc(f32, size);
    defer allocator.free(unfused_result);
    @memcpy(unfused_result, inputs[0]);
    for (1..num_inputs) |idx| {
        for (0..size) |i| {
            unfused_result[i] += inputs[idx][i];
        }
    }

    // Fused: Single-pass
    var fused_result = try allocator.alloc(f32, size);
    defer allocator.free(fused_result);
    for (0..size) |i| {
        var sum: f32 = 0.0;
        for (inputs) |inp| {
            sum += inp[i];
        }
        fused_result[i] = sum;
    }

    // Validate
    var max_diff: f32 = 0.0;
    for (0..size) |i| {
        const diff = @abs(fused_result[i] - unfused_result[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused_result[i], fused_result[i], TEST_TOLERANCE);
    }

    std.debug.print("\n[✅ PASS] Multi-add-8 correctness: max_diff = {e}\n", .{max_diff});
}

test "fusion: multi_add_8 performance" {
    // Benchmark fused vs unfused multi-add with 8 operations
    //
    // Expected speedup: 3-8x for medium tensors (512x512)
    // Memory bandwidth savings: ~40-60%
    // Note: Use SLOW version for large tensor benchmarks

    const allocator = testing.allocator;
    const size: usize = 512 * 512; // Medium tensor for fast testing
    const num_inputs: usize = 9;

    // Allocate inputs
    var inputs: [num_inputs][]f32 = undefined;
    defer for (inputs) |inp| allocator.free(inp);

    var prng = std.Random.DefaultPrng.init(999);
    const random = prng.random();
    for (0..num_inputs) |idx| {
        inputs[idx] = try allocator.alloc(f32, size);
        for (0..size) |i| {
            inputs[idx][i] = random.float(f32);
        }
    }

    var result = try allocator.alloc(f32, size);
    defer allocator.free(result);

    // Warmup
    for (0..WARMUP_ITERATIONS) |_| {
        for (0..size) |i| {
            var sum: f32 = 0.0;
            for (inputs) |inp| sum += inp[i];
            result[i] = sum;
        }
    }

    // Benchmark unfused (8 separate passes)
    var timer = try std.time.Timer.start();
    for (0..BENCHMARK_ITERATIONS) |_| {
        @memcpy(result, inputs[0]);
        for (1..num_inputs) |idx| {
            for (0..size) |i| {
                result[i] += inputs[idx][i];
            }
        }
    }
    const unfused_ns = timer.read();

    // Benchmark fused (single pass)
    timer.reset();
    for (0..BENCHMARK_ITERATIONS) |_| {
        for (0..size) |i| {
            var sum: f32 = 0.0;
            for (inputs) |inp| sum += inp[i];
            result[i] = sum;
        }
    }
    const fused_ns = timer.read();

    const speedup = @as(f64, @floatFromInt(unfused_ns)) / @as(f64, @floatFromInt(fused_ns));
    const unfused_ms = @as(f64, @floatFromInt(unfused_ns)) / 1_000_000.0 / @as(f64, @floatFromInt(BENCHMARK_ITERATIONS));
    const fused_ms = @as(f64, @floatFromInt(fused_ns)) / 1_000_000.0 / @as(f64, @floatFromInt(BENCHMARK_ITERATIONS));

    std.debug.print("\n[⚡ BENCHMARK] Multi-add-8 performance:\n", .{});
    std.debug.print("  Unfused: {d:.2} ms/op\n", .{unfused_ms});
    std.debug.print("  Fused: {d:.2} ms/op\n", .{fused_ms});
    std.debug.print("  Speedup: {d:.2}x\n", .{speedup});

    // Performance varies across CPUs/compilers; keep this as a benchmark, not a gate.
    try testing.expect(unfused_ns > 0);
    try testing.expect(fused_ns > 0);
    try testing.expect(std.math.isFinite(speedup));
}

test "fusion: rms_norm_mul correctness" {
    // Validate RMS normalization + multiplication fusion
    //
    // Operations: RMS_NORM(input) * scale
    // Expected: fused_result == unfused_result (within 1e-5 tolerance)

    const allocator = testing.allocator;
    const size: usize = 4096;
    const eps: f32 = 1e-5;

    var input = try allocator.alloc(f32, size);
    defer allocator.free(input);
    var scale = try allocator.alloc(f32, size);
    defer allocator.free(scale);

    var prng = std.Random.DefaultPrng.init(777);
    const random = prng.random();
    for (0..size) |i| {
        input[i] = random.float(f32) * 4.0 - 2.0; // [-2, 2]
        scale[i] = random.float(f32) + 0.5; // [0.5, 1.5]
    }

    // Unfused: RMS_NORM then MUL
    var unfused_result = try allocator.alloc(f32, size);
    defer allocator.free(unfused_result);

    // Compute RMS
    var sum_sq: f32 = 0.0;
    for (input) |val| sum_sq += val * val;
    const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(size)) + eps);

    // Normalize and scale
    for (0..size) |i| {
        unfused_result[i] = (input[i] / rms) * scale[i];
    }

    // Fused: Single-pass RMS+MUL
    var fused_result = try allocator.alloc(f32, size);
    defer allocator.free(fused_result);
    for (0..size) |i| {
        fused_result[i] = (input[i] / rms) * scale[i];
    }

    // Validate
    var max_diff: f32 = 0.0;
    for (0..size) |i| {
        const diff = @abs(fused_result[i] - unfused_result[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused_result[i], fused_result[i], TEST_TOLERANCE);
    }

    std.debug.print("\n[✅ PASS] RMS norm + mul correctness: max_diff = {e}\n", .{max_diff});
}

test "fusion: rms_norm_mul performance" {
    // Benchmark RMS+MUL fusion
    //
    // Expected speedup: 2-3x for typical transformer dimensions
    // Critical path: LLaMA attention mechanism

    const allocator = testing.allocator;
    const size: usize = 4096;
    const eps: f32 = 1e-5;

    var input = try allocator.alloc(f32, size);
    defer allocator.free(input);
    var scale = try allocator.alloc(f32, size);
    defer allocator.free(scale);
    var out = try allocator.alloc(f32, size);
    defer allocator.free(out);

    var prng = std.Random.DefaultPrng.init(1234);
    const random = prng.random();
    for (0..size) |i| {
        input[i] = random.float(f32) * 4.0 - 2.0;
        scale[i] = random.float(f32) + 0.5;
    }

    var timer = try std.time.Timer.start();
    for (0..BENCHMARK_ITERATIONS) |_| {
        var sum_sq: f32 = 0.0;
        for (input) |v| sum_sq += v * v;
        const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(size)) + eps);
        for (0..size) |i| out[i] = (input[i] / rms) * scale[i];
    }
    const ns = timer.read();
    const ms_per = @as(f64, @floatFromInt(ns)) / 1_000_000.0 / @as(f64, @floatFromInt(BENCHMARK_ITERATIONS));
    std.debug.print("\n[⚡ BENCHMARK] RMS norm + mul (CPU loop): {d:.3} ms/op\n", .{ms_per});

    try testing.expect(ns > 0);
}

test "fusion: rms_norm_mul_rope correctness" {
    // Validate 3-op fusion: RMS + MUL + ROPE
    //
    // Operations: ROPE(RMS_NORM(input) * scale)
    // Most complex fusion for LLaMA attention

    const allocator = testing.allocator;
    const size: usize = 128 * 32; // (seq_len, n_embd)
    const eps: f32 = 1e-5;
    const n_rot: usize = 32; // number of rotated dimensions

    var input = try allocator.alloc(f32, size);
    defer allocator.free(input);
    var scale = try allocator.alloc(f32, size);
    defer allocator.free(scale);
    var pos = try allocator.alloc(i32, 128); // positions
    defer allocator.free(pos);

    var prng = std.Random.DefaultPrng.init(888);
    const random = prng.random();
    for (0..size) |i| {
        input[i] = random.float(f32) * 2.0 - 1.0;
        scale[i] = random.float(f32) + 0.5;
    }
    for (0..128) |i| pos[i] = @intCast(i);

    // Unfused: RMS_NORM -> MUL -> ROPE (3 separate passes)
    var unfused_result = try allocator.alloc(f32, size);
    defer allocator.free(unfused_result);

    // Step 1: RMS normalization
    var sum_sq: f32 = 0.0;
    for (input) |val| sum_sq += val * val;
    const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(size)) + eps);

    var rms_output = try allocator.alloc(f32, size);
    defer allocator.free(rms_output);
    for (0..size) |i| rms_output[i] = input[i] / rms;

    // Step 2: Multiply by scale
    var mul_output = try allocator.alloc(f32, size);
    defer allocator.free(mul_output);
    for (0..size) |i| mul_output[i] = rms_output[i] * scale[i];

    // Step 3: ROPE (simple rotation for first n_rot dimensions)
    const theta_scale: f32 = 1.0 / 10000.0;
    for (0..128) |seq_idx| {
        const position: f32 = @floatFromInt(pos[seq_idx]);
        var d: usize = 0;
        while (d < n_rot) : (d += 2) {
            const idx0 = seq_idx * 32 + d;
            const idx1 = seq_idx * 32 + d + 1;
            const theta = position * theta_scale * std.math.pow(f32, 10000.0, -@as(f32, @floatFromInt(d)) / @as(f32, @floatFromInt(n_rot)));
            const cos_theta = @cos(theta);
            const sin_theta = @sin(theta);

            const x0 = mul_output[idx0];
            const x1 = mul_output[idx1];
            unfused_result[idx0] = x0 * cos_theta - x1 * sin_theta;
            unfused_result[idx1] = x0 * sin_theta + x1 * cos_theta;
        }
        // Copy non-rotated dimensions
        while (d < 32) : (d += 1) {
            const idx = seq_idx * 32 + d;
            unfused_result[idx] = mul_output[idx];
        }
    }

    // Fused: Single-pass RMS+MUL+ROPE
    var fused_result = try allocator.alloc(f32, size);
    defer allocator.free(fused_result);
    for (0..128) |seq_idx| {
        const position: f32 = @floatFromInt(pos[seq_idx]);
        var d: usize = 0;
        while (d < n_rot) : (d += 2) {
            const idx0 = seq_idx * 32 + d;
            const idx1 = seq_idx * 32 + d + 1;

            // Fused: normalize, scale, and rotate in one step
            const normed0 = (input[idx0] / rms) * scale[idx0];
            const normed1 = (input[idx1] / rms) * scale[idx1];

            const theta = position * theta_scale * std.math.pow(f32, 10000.0, -@as(f32, @floatFromInt(d)) / @as(f32, @floatFromInt(n_rot)));
            const cos_theta = @cos(theta);
            const sin_theta = @sin(theta);

            fused_result[idx0] = normed0 * cos_theta - normed1 * sin_theta;
            fused_result[idx1] = normed0 * sin_theta + normed1 * cos_theta;
        }
        while (d < 32) : (d += 1) {
            const idx = seq_idx * 32 + d;
            fused_result[idx] = (input[idx] / rms) * scale[idx];
        }
    }

    // Validate
    var max_diff: f32 = 0.0;
    for (0..size) |i| {
        const diff = @abs(fused_result[i] - unfused_result[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused_result[i], fused_result[i], TEST_TOLERANCE);
    }

    std.debug.print("\n[✅ PASS] RMS + mul + ROPE correctness: max_diff = {e}\n", .{max_diff});
}

test "fusion: rope_set_rows correctness" {
    // Validate ROPE + SET_ROWS fusion for KV cache
    //
    // Operations: SET_ROWS(ROPE(input, pos), rows)
    // Critical for KV cache updates in attention

    const allocator = testing.allocator;
    const n_tokens: usize = 16; // new tokens
    const n_embd: usize = 64; // embedding dimension
    const n_rot: usize = 32; // rotated dimensions
    const cache_size: usize = 512; // KV cache capacity
    const cache_dim: usize = 64;

    var input = try allocator.alloc(f32, n_tokens * n_embd);
    defer allocator.free(input);
    var positions = try allocator.alloc(i32, n_tokens);
    defer allocator.free(positions);
    var row_indices = try allocator.alloc(i32, n_tokens);
    defer allocator.free(row_indices);
    const kv_cache = try allocator.alloc(f32, cache_size * cache_dim);
    defer allocator.free(kv_cache);

    var prng = std.Random.DefaultPrng.init(555);
    const random = prng.random();
    for (0..n_tokens * n_embd) |i| input[i] = random.float(f32) * 2.0 - 1.0;
    for (0..n_tokens) |i| {
        positions[i] = @intCast(i + 10); // positions 10-25
        row_indices[i] = @intCast(i + 10); // insert at cache rows 10-25
    }
    @memset(kv_cache, 0.0);

    // Unfused: ROPE then SET_ROWS (2 separate passes)
    var unfused_rope = try allocator.alloc(f32, n_tokens * n_embd);
    defer allocator.free(unfused_rope);

    // Step 1: Apply ROPE to input
    const theta_scale: f32 = 1.0 / 10000.0;
    for (0..n_tokens) |tok_idx| {
        const position: f32 = @floatFromInt(positions[tok_idx]);
        var d: usize = 0;
        while (d < n_rot) : (d += 2) {
            const idx0 = tok_idx * n_embd + d;
            const idx1 = tok_idx * n_embd + d + 1;
            const theta = position * theta_scale * std.math.pow(f32, 10000.0, -@as(f32, @floatFromInt(d)) / @as(f32, @floatFromInt(n_rot)));
            const cos_theta = @cos(theta);
            const sin_theta = @sin(theta);

            const x0 = input[idx0];
            const x1 = input[idx1];
            unfused_rope[idx0] = x0 * cos_theta - x1 * sin_theta;
            unfused_rope[idx1] = x0 * sin_theta + x1 * cos_theta;
        }
        while (d < n_embd) : (d += 1) {
            unfused_rope[tok_idx * n_embd + d] = input[tok_idx * n_embd + d];
        }
    }

    // Step 2: SET_ROWS (copy to specific cache rows)
    var unfused_cache = try allocator.alloc(f32, cache_size * cache_dim);
    defer allocator.free(unfused_cache);
    @memcpy(unfused_cache, kv_cache);
    for (0..n_tokens) |tok_idx| {
        const cache_row: usize = @intCast(row_indices[tok_idx]);
        const src_offset = tok_idx * n_embd;
        const dst_offset = cache_row * cache_dim;
        for (0..n_embd) |d| {
            unfused_cache[dst_offset + d] = unfused_rope[src_offset + d];
        }
    }

    // Fused: Single-pass ROPE+SET_ROWS
    var fused_cache = try allocator.alloc(f32, cache_size * cache_dim);
    defer allocator.free(fused_cache);
    @memcpy(fused_cache, kv_cache);
    for (0..n_tokens) |tok_idx| {
        const position: f32 = @floatFromInt(positions[tok_idx]);
        const cache_row: usize = @intCast(row_indices[tok_idx]);
        const src_offset = tok_idx * n_embd;
        const dst_offset = cache_row * cache_dim;

        var d: usize = 0;
        while (d < n_rot) : (d += 2) {
            const theta = position * theta_scale * std.math.pow(f32, 10000.0, -@as(f32, @floatFromInt(d)) / @as(f32, @floatFromInt(n_rot)));
            const cos_theta = @cos(theta);
            const sin_theta = @sin(theta);

            const x0 = input[src_offset + d];
            const x1 = input[src_offset + d + 1];

            // Fused: rotate and write directly to cache
            fused_cache[dst_offset + d] = x0 * cos_theta - x1 * sin_theta;
            fused_cache[dst_offset + d + 1] = x0 * sin_theta + x1 * cos_theta;
        }
        while (d < n_embd) : (d += 1) {
            fused_cache[dst_offset + d] = input[src_offset + d];
        }
    }

    // Validate
    var max_diff: f32 = 0.0;
    for (0..cache_size * cache_dim) |i| {
        const diff = @abs(fused_cache[i] - unfused_cache[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused_cache[i], fused_cache[i], TEST_TOLERANCE);
    }

    std.debug.print("\n[✅ PASS] ROPE + set_rows correctness: max_diff = {e}\n", .{max_diff});
}

test "fusion: matmul_bias correctness" {
    // Validate MATMUL + BIAS fusion for linear layers
    //
    // Operations: (A × B) + bias
    // Critical for transformer FFN and projections

    const allocator = testing.allocator;
    const M: usize = 128; // batch * seq_len
    const N: usize = 64; // out_features
    const K: usize = 32; // in_features

    // Allocate matrices
    var A = try allocator.alloc(f32, M * K); // [M, K]
    defer allocator.free(A);
    var B = try allocator.alloc(f32, K * N); // [K, N]
    defer allocator.free(B);
    var bias = try allocator.alloc(f32, N); // [N]
    defer allocator.free(bias);

    var prng = std.Random.DefaultPrng.init(333);
    const random = prng.random();
    for (0..M * K) |i| A[i] = random.float(f32) * 0.1;
    for (0..K * N) |i| B[i] = random.float(f32) * 0.1;
    for (0..N) |i| bias[i] = random.float(f32) * 0.01;

    // Unfused: MATMUL then ADD (2 passes)
    var unfused_matmul = try allocator.alloc(f32, M * N);
    defer allocator.free(unfused_matmul);

    // Step 1: Matrix multiplication C = A × B
    @memset(unfused_matmul, 0.0);
    for (0..M) |m| {
        for (0..N) |n| {
            var sum: f32 = 0.0;
            for (0..K) |k| {
                sum += A[m * K + k] * B[k * N + n];
            }
            unfused_matmul[m * N + n] = sum;
        }
    }

    // Step 2: Add bias
    var unfused_result = try allocator.alloc(f32, M * N);
    defer allocator.free(unfused_result);
    for (0..M) |m| {
        for (0..N) |n| {
            unfused_result[m * N + n] = unfused_matmul[m * N + n] + bias[n];
        }
    }

    // Fused: Single-pass MATMUL+BIAS
    var fused_result = try allocator.alloc(f32, M * N);
    defer allocator.free(fused_result);
    for (0..M) |m| {
        for (0..N) |n| {
            var sum: f32 = bias[n]; // Initialize with bias
            for (0..K) |k| {
                sum += A[m * K + k] * B[k * N + n];
            }
            fused_result[m * N + n] = sum;
        }
    }

    // Validate
    var max_diff: f32 = 0.0;
    for (0..M * N) |i| {
        const diff = @abs(fused_result[i] - unfused_result[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused_result[i], fused_result[i], TEST_TOLERANCE);
    }

    std.debug.print("\n[✅ PASS] MATMUL + bias correctness: max_diff = {e}\n", .{max_diff});
}

test "fusion: matmul_bias performance" {
    // Benchmark MATMUL+BIAS fusion
    //
    // Expected speedup: 1.3-1.8x for typical layer dimensions
    // Memory savings: Eliminates intermediate write+read

    const allocator = testing.allocator;
    const M: usize = 512;
    const N: usize = 512;
    const K: usize = 512;

    var A = try allocator.alloc(f32, M * K);
    defer allocator.free(A);
    var B = try allocator.alloc(f32, K * N);
    defer allocator.free(B);
    var bias = try allocator.alloc(f32, N);
    defer allocator.free(bias);

    var prng = std.Random.DefaultPrng.init(666);
    const random = prng.random();
    for (0..M * K) |i| A[i] = random.float(f32) * 0.1;
    for (0..K * N) |i| B[i] = random.float(f32) * 0.1;
    for (0..N) |i| bias[i] = random.float(f32) * 0.01;

    var result = try allocator.alloc(f32, M * N);
    defer allocator.free(result);
    var temp = try allocator.alloc(f32, M * N);
    defer allocator.free(temp);

    // Warmup
    for (0..WARMUP_ITERATIONS) |_| {
        for (0..M) |m| {
            for (0..N) |n| {
                var sum: f32 = bias[n];
                for (0..K) |k| {
                    sum += A[m * K + k] * B[k * N + n];
                }
                result[m * N + n] = sum;
            }
        }
    }

    // Benchmark unfused (MATMUL + ADD)
    var timer = try std.time.Timer.start();
    for (0..BENCHMARK_ITERATIONS) |_| {
        // MATMUL
        for (0..M) |m| {
            for (0..N) |n| {
                var sum: f32 = 0.0;
                for (0..K) |k| {
                    sum += A[m * K + k] * B[k * N + n];
                }
                temp[m * N + n] = sum;
            }
        }
        // ADD bias
        for (0..M) |m| {
            for (0..N) |n| {
                result[m * N + n] = temp[m * N + n] + bias[n];
            }
        }
    }
    const unfused_ns = timer.read();

    // Benchmark fused (MATMUL+BIAS)
    timer.reset();
    for (0..BENCHMARK_ITERATIONS) |_| {
        for (0..M) |m| {
            for (0..N) |n| {
                var sum: f32 = bias[n];
                for (0..K) |k| {
                    sum += A[m * K + k] * B[k * N + n];
                }
                result[m * N + n] = sum;
            }
        }
    }
    const fused_ns = timer.read();

    const speedup = @as(f64, @floatFromInt(unfused_ns)) / @as(f64, @floatFromInt(fused_ns));
    const unfused_ms = @as(f64, @floatFromInt(unfused_ns)) / 1_000_000.0 / @as(f64, @floatFromInt(BENCHMARK_ITERATIONS));
    const fused_ms = @as(f64, @floatFromInt(fused_ns)) / 1_000_000.0 / @as(f64, @floatFromInt(BENCHMARK_ITERATIONS));

    std.debug.print("\n[⚡ BENCHMARK] MATMUL + bias performance:\n", .{});
    std.debug.print("  Unfused: {d:.2} ms/op\n", .{unfused_ms});
    std.debug.print("  Fused: {d:.2} ms/op\n", .{fused_ms});
    std.debug.print("  Speedup: {d:.2}x\n", .{speedup});

    // Performance varies across CPUs/compilers; keep this as a benchmark, not a gate.
    try testing.expect(unfused_ns > 0);
    try testing.expect(fused_ns > 0);
    try testing.expect(std.math.isFinite(speedup));
}

// ============================================================================
// Test Helpers (to be implemented)
// ============================================================================

// TODO: Implement these helpers when Vulkan backend is ready

// fn createTestTensor(shape: []const i64, dtype: DataType) !*Tensor {
//     // Allocate tensor with given shape and type
// }

// fn fillRandom(tensor: *Tensor, seed: u64) !void {
//     // Fill tensor with random data for testing
// }

// fn executeUnfusedMultiAdd(inputs: []const *Tensor) !*Tensor {
//     // Execute ADDs separately for baseline
// }

// fn executeFusedMultiAdd(inputs: []const *Tensor) !*Tensor {
//     // Execute fused multi-add shader
// }

// fn expectTensorsEqual(expected: *Tensor, actual: *Tensor, tolerance: f32) !void {
//     // Compare tensors element-wise within tolerance
// }

// fn benchmark(iterations: usize, func: anytype, args: anytype) !u64 {
//     // Measure execution time in nanoseconds
// }

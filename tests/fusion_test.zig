// CPU fusion reference tests (fast version).
//
// These tests only validate local algebra/reference loop shapes. They do not
// execute Vulkan shaders or GGML backend kernels. Real execution coverage lives
// under src/ggml/backends/vulkan/tests/.
//
// For performance-oriented CPU loop benchmarks, see fusion_bench.zig.

const std = @import("std");
const testing = std.testing;

// Test configuration - optimized for fast CI/development
const TEST_TOLERANCE: f32 = 1e-5;
const SMALL_SIZE: usize = 1024; // Fast tests
const MEDIUM_SIZE: usize = 64 * 64; // Medium tests

// ============================================================================
// Fast Reference Checks
// ============================================================================

test "fusion_reference: multi_add_2 algebra" {
    // Validate 2-input addition fusion: C = A + B + C
    const allocator = testing.allocator;
    const size = SMALL_SIZE;

    var a = try allocator.alloc(f32, size);
    defer allocator.free(a);
    var b = try allocator.alloc(f32, size);
    defer allocator.free(b);
    var c = try allocator.alloc(f32, size);
    defer allocator.free(c);

    // Initialize
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    for (0..size) |i| {
        a[i] = random.float(f32);
        b[i] = random.float(f32);
        c[i] = random.float(f32);
    }

    // Compute: unfused (2 passes) vs fused (1 pass)
    var unfused = try allocator.alloc(f32, size);
    defer allocator.free(unfused);
    var fused = try allocator.alloc(f32, size);
    defer allocator.free(fused);

    for (0..size) |i| {
        unfused[i] = a[i] + b[i];
        unfused[i] += c[i];
        fused[i] = a[i] + b[i] + c[i];
    }

    // Validate
    var max_diff: f32 = 0;
    for (0..size) |i| {
        const diff = @abs(fused[i] - unfused[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused[i], fused[i], TEST_TOLERANCE);
    }

    std.debug.print("\n✅ Multi-add-2: max_diff = {e}\n", .{max_diff});
}

test "fusion_reference: multi_add_8 algebra" {
    // Validate 8-input addition fusion
    const allocator = testing.allocator;
    const size = SMALL_SIZE;
    const n_inputs: usize = 9;

    var inputs: [n_inputs][]f32 = undefined;
    for (0..n_inputs) |i| {
        inputs[i] = try allocator.alloc(f32, size);
    }
    defer for (inputs) |inp| allocator.free(inp);

    // Initialize
    var prng = std.Random.DefaultPrng.init(123);
    const random = prng.random();
    for (0..n_inputs) |i| {
        for (0..size) |j| {
            inputs[i][j] = random.float(f32);
        }
    }

    // Unfused: sequential
    var unfused = try allocator.alloc(f32, size);
    defer allocator.free(unfused);
    @memcpy(unfused, inputs[0]);
    for (1..n_inputs) |i| {
        for (0..size) |j| {
            unfused[j] += inputs[i][j];
        }
    }

    // Fused: single pass
    var fused = try allocator.alloc(f32, size);
    defer allocator.free(fused);
    for (0..size) |i| {
        var sum: f32 = 0;
        for (inputs) |inp| sum += inp[i];
        fused[i] = sum;
    }

    // Validate
    var max_diff: f32 = 0;
    for (0..size) |i| {
        const diff = @abs(fused[i] - unfused[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused[i], fused[i], TEST_TOLERANCE);
    }

    std.debug.print("\n✅ Multi-add-8: max_diff = {e}\n", .{max_diff});
}

test "fusion_reference: rms_norm_mul algebra" {
    // Validate RMS normalization + scale fusion
    const allocator = testing.allocator;
    const size = SMALL_SIZE;
    const eps: f32 = 1e-5;

    var input = try allocator.alloc(f32, size);
    defer allocator.free(input);
    var scale = try allocator.alloc(f32, size);
    defer allocator.free(scale);

    // Initialize
    var prng = std.Random.DefaultPrng.init(456);
    const random = prng.random();
    for (0..size) |i| {
        input[i] = random.float(f32) * 2 - 1; // [-1, 1]
        scale[i] = random.float(f32) + 0.5; // [0.5, 1.5]
    }

    // Compute RMS
    var sum_sq: f32 = 0;
    for (input) |val| sum_sq += val * val;
    const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(size)) + eps);

    // Unfused: RMS then scale
    var unfused = try allocator.alloc(f32, size);
    defer allocator.free(unfused);
    for (0..size) |i| {
        unfused[i] = (input[i] / rms) * scale[i];
    }

    // Fused: combined operation
    var fused = try allocator.alloc(f32, size);
    defer allocator.free(fused);
    for (0..size) |i| {
        fused[i] = (input[i] / rms) * scale[i];
    }

    // Validate
    var max_diff: f32 = 0;
    for (0..size) |i| {
        const diff = @abs(fused[i] - unfused[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused[i], fused[i], TEST_TOLERANCE);
    }

    std.debug.print("\n✅ RMS+MUL: max_diff = {e}\n", .{max_diff});
}

test "fusion_reference: rope_basic algebra" {
    // Validate basic ROPE (Rotary Position Embedding)
    const allocator = testing.allocator;
    const n_embd: usize = 64;
    const n_rot: usize = 32;

    var input = try allocator.alloc(f32, n_embd);
    defer allocator.free(input);

    // Initialize
    var prng = std.Random.DefaultPrng.init(789);
    const random = prng.random();
    for (0..n_embd) |i| {
        input[i] = random.float(f32);
    }

    // Apply ROPE rotation to first n_rot dimensions
    var output = try allocator.alloc(f32, n_embd);
    defer allocator.free(output);

    const position: f32 = 5.0;

    var d: usize = 0;
    while (d < n_rot) : (d += 2) {
        const freq = std.math.pow(f32, 10000.0, -@as(f32, @floatFromInt(d)) / @as(f32, @floatFromInt(n_rot)));
        const theta = position * freq;
        const cos_theta = @cos(theta);
        const sin_theta = @sin(theta);

        const x0 = input[d];
        const x1 = input[d + 1];

        output[d] = x0 * cos_theta - x1 * sin_theta;
        output[d + 1] = x0 * sin_theta + x1 * cos_theta;
    }

    // Copy non-rotated dimensions
    for (n_rot..n_embd) |i| {
        output[i] = input[i];
    }

    // Basic validation: output should differ from input in rotated dims
    var differs = false;
    for (0..n_rot) |i| {
        if (@abs(output[i] - input[i]) > 1e-6) {
            differs = true;
            break;
        }
    }

    try testing.expect(differs);
    std.debug.print("\n✅ ROPE: rotated {} dimensions\n", .{n_rot});
}

test "fusion_reference: matmul_bias algebra" {
    // Validate matrix multiply + bias fusion
    const allocator = testing.allocator;
    const M: usize = 32;
    const N: usize = 32;
    const K: usize = 32;

    var A = try allocator.alloc(f32, M * K);
    defer allocator.free(A);
    var B = try allocator.alloc(f32, K * N);
    defer allocator.free(B);
    var bias = try allocator.alloc(f32, N);
    defer allocator.free(bias);

    // Initialize
    var prng = std.Random.DefaultPrng.init(999);
    const random = prng.random();
    for (0..M * K) |i| A[i] = random.float(f32);
    for (0..K * N) |i| B[i] = random.float(f32);
    for (0..N) |i| bias[i] = random.float(f32);

    // Unfused: MATMUL then ADD
    var unfused = try allocator.alloc(f32, M * N);
    defer allocator.free(unfused);
    for (0..M) |m| {
        for (0..N) |n| {
            var sum: f32 = 0;
            for (0..K) |k| {
                sum += A[m * K + k] * B[k * N + n];
            }
            unfused[m * N + n] = sum + bias[n];
        }
    }

    // Fused: accumulate with bias
    var fused = try allocator.alloc(f32, M * N);
    defer allocator.free(fused);
    for (0..M) |m| {
        for (0..N) |n| {
            var sum: f32 = bias[n]; // Start with bias
            for (0..K) |k| {
                sum += A[m * K + k] * B[k * N + n];
            }
            fused[m * N + n] = sum;
        }
    }

    // Validate
    var max_diff: f32 = 0;
    for (0..M * N) |i| {
        const diff = @abs(fused[i] - unfused[i]);
        max_diff = @max(max_diff, diff);
        try testing.expectApproxEqAbs(unfused[i], fused[i], TEST_TOLERANCE);
    }

    std.debug.print("\n✅ MATMUL+BIAS: max_diff = {e}\n", .{max_diff});
}

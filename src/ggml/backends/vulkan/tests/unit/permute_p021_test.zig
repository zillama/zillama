const std = @import("std");
const ggml = @import("../../../../ggml.zig");

// Lightweight, CPU-only tests to validate permutation+cont behavior
// without initializing Vulkan or running the compute backends.

test "permute+cont_4d yields permuted-0213 layout" {
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    // Create base tensor with dims that after permute(0,2,1,3) become (128,4096,32,1)
    const base = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 32, 4096, 1);
    // permute axes (0,2,1,3) -> dims become (128,4096,32,1)
    const perm = ggml.ggml_permute(ctx, base, 0, 2, 1, 3);
    const cont = ggml.ggml_cont_4d(ctx, perm, 128, 4096, 32, 1);

    // Check strides are in bytes and satisfy nb0 <= nb2 <= nb1 <= nb3
    const nb0 = cont.*.strides[0];
    const nb1 = cont.*.strides[1];
    const nb2 = cont.*.strides[2];
    const nb3 = cont.*.strides[3];

    std.testing.expect(nb0 <= nb2);
    std.testing.expect(nb2 <= nb1);
    std.testing.expect(nb1 <= nb3);
    std.testing.expect(cont.is_contiguous());
}

test "contiguous without permute does not satisfy p021 predicate" {
    const allocator = std.testing.allocator;
    const ctx = try ggml.ggml_init(allocator, .{ .mem_size = 0, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ctx);

    const t = ggml.ggml_new_tensor_4d(ctx, ggml.ggml_type.F16, 128, 4096, 32, 1);
    // This is contiguous in natural order. The p021 predicate should be false.
    const nb0 = t.*.strides[0];
    const nb1 = t.*.strides[1];
    const nb2 = t.*.strides[2];
    const nb3 = t.*.strides[3];

    std.testing.expect(!(nb0 <= nb2 and nb2 <= nb1 and nb1 <= nb3));
}

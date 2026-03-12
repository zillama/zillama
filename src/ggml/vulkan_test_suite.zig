// Aggregated Vulkan backend tests.
//
// Refactor: build-only test entrypoint to make `src/ggml/backends/vulkan/tests/**` runnable
// via the workspace `zig build test` step with a module root anchored at `src/ggml/`.
// This avoids Zig's "import of file outside module path" sandbox when backend sources
// import siblings like `../../tensor.zig`.

const std = @import("std");

comptime {
    _ = @import("backends/vulkan/tests/unit/operation_validation_test.zig");
    _ = @import("backends/vulkan/tests/unit/layer_split_test.zig");
    _ = @import("backends/vulkan/tests/unit/timestamp_query_test.zig");
    _ = @import("backends/vulkan/tests/integration/pipeline_shader_integration_test.zig");
    _ = @import("backends/vulkan/tests/integration/test_shader_integration.zig");
    _ = @import("backends/vulkan/tests/integration/generated_shaders_vk_compile_test.zig");

    // Vulkan compute ops tests (embedded within implementation files)
    _ = @import("backends/vulkan/compute/ops/binary.zig");
    _ = @import("backends/vulkan/compute/ops/unary.zig");
    _ = @import("backends/vulkan/compute/ops/norm.zig");
    _ = @import("backends/vulkan/compute/ops/matmul.zig");
    _ = @import("backends/vulkan/compute/ops/attention.zig");
    _ = @import("backends/vulkan/compute/ops/row.zig");
}

test "vulkan_test_suite: includes imported tests" {
    // This test exists to ensure test discovery works when running
    // `zig test src/ggml/vulkan_test_suite.zig` directly.
    try std.testing.expect(true);
}

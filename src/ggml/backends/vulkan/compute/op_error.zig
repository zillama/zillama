// Operation Error Set
//
// Shared error set used across Vulkan op dispatch code.
//
// Refactor: moved `OpError` from `src/ggml/backends/vulkan/compute/op_impl.zig` -> `src/ggml/backends/vulkan/compute/op_error.zig`
// Reason: share a single error set across `ops/*` modules without duplicating types.
// Diff: no functional changes.

pub const OpError = error{
    NoDevice,
    NoPipeline,
    InvalidTensor,
    InvalidType,
    DispatchFailed,
    OutOfMemory,
    NotImplemented,
};

// Ported from vendor/llama.cpp/ggml/include/ggml-backend.h
// Purpose: provide opaque C-compatible types for registering vendor backends

const std = @import("std");

pub const ggml_backend_buffer_type = extern struct {};
pub const ggml_backend_buffer = extern struct {};
pub const ggml_backend_event = extern struct {};
pub const ggml_backend = extern struct {};
pub const ggml_backend_reg = extern struct {};
pub const ggml_backend_device = extern struct {};

pub const ggml_backend_buffer_type_t = *ggml_backend_buffer_type;
pub const ggml_backend_buffer_t = *ggml_backend_buffer;
pub const ggml_backend_event_t = *ggml_backend_event;
pub const ggml_backend_t = *ggml_backend;
pub const ggml_backend_reg_t = *ggml_backend_reg;
pub const ggml_backend_dev_t = *ggml_backend_device;

pub const ggml_backend_buffer_usage = enum(u32) {
    GGML_BACKEND_BUFFER_USAGE_ANY = 0,
    GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
    GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
};

pub const ggml_backend_dev_type = enum(u32) {
    GGML_BACKEND_DEVICE_TYPE_CPU = 0,
    GGML_BACKEND_DEVICE_TYPE_GPU = 1,
    GGML_BACKEND_DEVICE_TYPE_IGPU = 2,
    GGML_BACKEND_DEVICE_TYPE_ACCEL = 3,
};

pub const ggml_backend_dev_caps = extern struct {
    async: bool,
    host_buffer: bool,
    buffer_from_host_ptr: bool,
    events: bool,
};

pub const ggml_backend_dev_props = extern struct {
    name: [*c]const u8,
    description: [*c]const u8,
    memory_free: usize,
    memory_total: usize,
    dev_type: ggml_backend_dev_type,
    device_id: ?[*c]const u8,
    caps: ggml_backend_dev_caps,
};

pub const ggml_backend_feature = extern struct {
    name: [*c]const u8,
    value: [*c]const u8,
};

// Exported helper: alias for C string
pub const CString = ?[*c]const u8;

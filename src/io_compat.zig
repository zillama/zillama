const builtin = @import("builtin");
const std = @import("std");

var runtime_io: ?std.Io = null;

pub fn set(io: std.Io) void {
    runtime_io = io;
}

pub fn get() std.Io {
    return runtime_io orelse if (builtin.is_test)
        std.testing.io
    else
        @panic("runtime io is not initialized");
}

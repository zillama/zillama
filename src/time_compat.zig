const builtin = @import("builtin");
const std = @import("std");

pub const TimerError = error{TimerUnsupported};

pub const Timer = struct {
    start_ns: u64,

    pub fn start() TimerError!Timer {
        return .{ .start_ns = try monotonicNowNs() };
    }

    pub fn read(self: *const Timer) u64 {
        const now_ns = monotonicNowNs() catch @panic("monotonic clock unavailable after timer start");
        return now_ns - self.start_ns;
    }

    pub fn reset(self: *Timer) void {
        self.start_ns = monotonicNowNs() catch @panic("monotonic clock unavailable during timer reset");
    }
};

fn monotonicNowNs() TimerError!u64 {
    if (!@hasDecl(std.posix.system, "clock_gettime")) return error.TimerUnsupported;

    const clock_id = monotonicClockId();
    var timespec: std.posix.timespec = undefined;
    switch (std.posix.errno(std.posix.system.clock_gettime(clock_id, &timespec))) {
        .SUCCESS => return @intCast(@as(i128, timespec.sec) * std.time.ns_per_s + timespec.nsec),
        else => return error.TimerUnsupported,
    }
}

fn monotonicClockId() std.posix.clockid_t {
    return switch (builtin.os.tag) {
        .driverkit, .ios, .maccatalyst, .macos, .tvos, .visionos, .watchos => std.posix.CLOCK.UPTIME_RAW,
        else => std.posix.CLOCK.MONOTONIC,
    };
}

//! Simple (non-server) test runner for `zig build test`.
//
//! This avoids `std.zig.Server` ("--listen=-") mode, which can be fragile in
//! some environments and can lead to opaque "failed command" errors.
//!
//! Based on Zig's default test runner terminal-mode behavior.

const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;

pub const std_options: std.Options = .{ .logFn = log };

var log_err_count: usize = 0;

pub fn main() void {
    if (builtin.cpu.arch.isSpirV()) return;
    if (builtin.fuzz) @panic("fuzz tests require the default server test runner");

    // Accept (and ignore) `--seed=` if passed.
    const args = std.process.argsAlloc(std.heap.page_allocator) catch @panic("unable to parse args");
    defer std.process.argsFree(std.heap.page_allocator, args);

    var test_filter: ?[]const u8 = null;

    var arg_idx: usize = 1;
    while (arg_idx < args.len) : (arg_idx += 1) {
        const arg = args[arg_idx];
        if (std.mem.startsWith(u8, arg, "--seed=")) {
            testing.random_seed = std.fmt.parseUnsigned(u32, arg["--seed=".len..], 0) catch
                @panic("unable to parse --seed");
        } else if (std.mem.eql(u8, arg, "--test-filter")) {
            arg_idx += 1;
            if (arg_idx < args.len) {
                test_filter = args[arg_idx];
            }
        }
    }

    const test_fns = builtin.test_functions;
    var ok_count: usize = 0;
    var skip_count: usize = 0;
    var fail_count: usize = 0;
    var fuzz_count: usize = 0;
    var leaks: usize = 0;

    const have_tty = std.fs.File.stderr().isTty();

    for (test_fns, 0..) |test_fn, i| {
        const test_name: []const u8 = test_fn.name;
        if (test_filter) |filter| {
            if (std.mem.indexOf(u8, test_name, filter) == null) continue;
        }

        testing.allocator_instance = .{};
        testing.io_instance = .init(testing.allocator);
        defer {
            testing.io_instance.deinit();
            if (testing.allocator_instance.deinit() == .leak) leaks += 1;
        }
        testing.log_level = .warn;

        if (!have_tty) {
            std.debug.print("{d}/{d} {s}...", .{ i + 1, test_fns.len, test_name });
        }

        if (test_fn.func()) |_| {
            ok_count += 1;
            if (!have_tty) std.debug.print("OK\n", .{});
        } else |err| switch (err) {
            error.SkipZigTest => {
                skip_count += 1;
                if (have_tty) {
                    std.debug.print("{d}/{d} {s}...SKIP\n", .{ i + 1, test_fns.len, test_name });
                } else {
                    std.debug.print("SKIP\n", .{});
                }
            },
            else => {
                fail_count += 1;
                if (have_tty) {
                    std.debug.print("{d}/{d} {s}...FAIL ({t})\n", .{ i + 1, test_fns.len, test_name, err });
                } else {
                    std.debug.print("FAIL ({t})\n", .{err});
                }
                if (@errorReturnTrace()) |trace| {
                    std.debug.dumpStackTrace(trace);
                }
            },
        }

        fuzz_count += @intFromBool(is_fuzz_test);
    }

    if (ok_count == test_fns.len) {
        std.debug.print("All {d} tests passed.\n", .{ok_count});
    } else {
        std.debug.print("{d} passed; {d} skipped; {d} failed.\n", .{ ok_count, skip_count, fail_count });
    }

    if (log_err_count != 0) {
        std.debug.print("{d} errors were logged.\n", .{log_err_count});
    }
    if (leaks != 0) {
        std.debug.print("{d} tests leaked memory.\n", .{leaks});
    }
    if (fuzz_count != 0) {
        std.debug.print("{d} fuzz tests found.\n", .{fuzz_count});
    }

    if (leaks != 0 or log_err_count != 0 or fail_count != 0) {
        std.process.exit(1);
    }
}

var is_fuzz_test: bool = false;

pub fn log(
    comptime message_level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    if (@intFromEnum(message_level) <= @intFromEnum(std.log.Level.err)) {
        log_err_count +|= 1;
    }
    if (@intFromEnum(message_level) <= @intFromEnum(testing.log_level)) {
        std.debug.print(
            "[" ++ @tagName(scope) ++ "] (" ++ @tagName(message_level) ++ "): " ++ format ++ "\n",
            args,
        );
    }
}

const std = @import("std");

pub fn getenv(name: []const u8) ?[]const u8 {
    var name_z: [256:0]u8 = undefined;
    if (name.len >= name_z.len) @panic("environment variable name too long");

    @memcpy(name_z[0..name.len], name);
    name_z[name.len] = 0;

    const value = std.c.getenv(name_z[0..name.len :0].ptr) orelse return null;
    return std.mem.span(value);
}

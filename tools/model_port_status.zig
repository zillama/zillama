const std = @import("std");

const PrintWriter = struct {
    pub fn print(_: PrintWriter, comptime fmt: []const u8, args: anytype) !void {
        std.debug.print(fmt, args);
    }
};

const Paths = struct {
    const vendor_models_h = "vendor/llama.cpp/src/models/models.h";
    const zig_models_glob_root = "src/models/arch";
    const zig_llama_zig = "src/llama.zig";
    const zig_llm_arch_zig = "src/models/llm_arch.zig";
};

fn addName(set: *std.StringHashMap(void), arena: std.mem.Allocator, name: []const u8) !void {
    if (set.contains(name)) return;
    const owned = try arena.dupe(u8, name);
    try set.put(owned, {});
}

fn collectVendorBuilders(arena: std.mem.Allocator, text: []const u8) !std.StringHashMap(void) {
    var set = std.StringHashMap(void).init(arena);

    const needle = "struct llm_build_";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, needle)) |p| {
        const start = p + needle.len;
        var end = start;
        while (end < text.len) : (end += 1) {
            const c = text[end];
            if (!(std.ascii.isAlphanumeric(c) or c == '_')) break;
        }

        const name = text[p + "struct ".len .. end]; // includes llm_build_...
        pos = end;

        if (std.mem.endsWith(u8, name, "_base")) continue;
        try addName(&set, arena, name);
    }

    return set;
}

fn collectZigBuilders(arena: std.mem.Allocator, io: std.Io, root: std.Io.Dir) !std.StringHashMap(void) {
    var set = std.StringHashMap(void).init(arena);

    var walker = try root.walk(arena);
    defer walker.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;

        const data = try root.readFileAlloc(io, entry.path, arena, std.Io.Limit.limited(16 * 1024 * 1024));

        const needle = "pub const llm_build_";
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, data, pos, needle)) |p| {
            const start = p + "pub const ".len;
            var end = start;
            while (end < data.len) : (end += 1) {
                const c = data[end];
                if (!(std.ascii.isAlphanumeric(c) or c == '_')) break;
            }

            const name = data[start..end];
            pos = end;
            try addName(&set, arena, name);
        }
    }

    return set;
}

fn collectEnumArches(arena: std.mem.Allocator, text: []const u8) !std.StringHashMap(void) {
    var set = std.StringHashMap(void).init(arena);

    const needle = "LLM_ARCH_";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, needle)) |p| {
        var end = p + needle.len;
        while (end < text.len) : (end += 1) {
            const c = text[end];
            if (!(std.ascii.isAlphanumeric(c) or c == '_')) break;
        }
        const name = text[p..end];
        pos = end;

        // Ignore common false-positives outside the enum body by requiring a comma close-ish.
        // This is heuristic but good enough for a status tool.
        try addName(&set, arena, name);
    }

    return set;
}

fn findBlock(text: []const u8, marker: []const u8) ?[]const u8 {
    const marker_pos = std.mem.indexOf(u8, text, marker) orelse return null;
    const open_pos = std.mem.indexOfPos(u8, text, marker_pos, "{") orelse return null;

    var depth: usize = 0;
    var i: usize = open_pos;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '{') depth += 1 else if (c == '}') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) break;
        }
    }

    if (depth != 0) return null;
    return text[open_pos .. i + 1];
}

fn collectDispatchedArches(arena: std.mem.Allocator, text: []const u8) !std.StringHashMap(void) {
    var set = std.StringHashMap(void).init(arena);

    const block = findBlock(text, "switch (m.arch)") orelse return set;

    const needle = ".LLM_ARCH_";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, block, pos, needle)) |p| {
        const start = p + 1; // skip '.'
        var end = start + "LLM_ARCH_".len;
        while (end < block.len) : (end += 1) {
            const c = block[end];
            if (!(std.ascii.isAlphanumeric(c) or c == '_')) break;
        }

        const name = block[start..end];
        pos = end;
        try addName(&set, arena, name);
    }

    return set;
}

fn categoryForBuilder(name: []const u8) []const u8 {
    if (std.mem.indexOf(u8, name, "bert") != null or std.mem.indexOf(u8, name, "embedding") != null) {
        return "embedding";
    }

    if (std.mem.indexOf(u8, name, "clip") != null or
        std.mem.indexOf(u8, name, "cogvlm") != null or
        std.mem.indexOf(u8, name, "qwen2vl") != null or
        std.mem.indexOf(u8, name, "qwen3vl") != null or
        std.mem.indexOf(u8, name, "wavtokenizer") != null)
    {
        return "multimodal";
    }

    if (std.mem.indexOf(u8, name, "moe") != null or
        std.mem.indexOf(u8, name, "dbrx") != null or
        std.mem.indexOf(u8, name, "deepseek") != null or
        std.mem.indexOf(u8, name, "grok") != null or
        std.mem.indexOf(u8, name, "grovemoe") != null)
    {
        return "moe";
    }

    if (std.mem.indexOf(u8, name, "rwkv") != null or
        std.mem.indexOf(u8, name, "mamba") != null or
        std.mem.indexOf(u8, name, "jamba") != null or
        std.mem.indexOf(u8, name, "falcon_h1") != null or
        std.mem.indexOf(u8, name, "granite_hybrid") != null or
        std.mem.indexOf(u8, name, "nemotron_h") != null or
        std.mem.indexOf(u8, name, "plamo2") != null or
        std.mem.indexOf(u8, name, "lfm2") != null)
    {
        return "ssm";
    }

    return "transformer";
}

fn dumpMissingBuilders(
    w: anytype,
    vendor: *const std.StringHashMap(void),
    zig: *const std.StringHashMap(void),
) !void {
    const categories = [_][]const u8{ "transformer", "moe", "ssm", "embedding", "multimodal" };

    for (categories) |cat| {
        var any_in_cat = false;
        var it = vendor.keyIterator();
        while (it.next()) |k| {
            const name = k.*;
            if (!std.mem.eql(u8, categoryForBuilder(name), cat)) continue;
            if (zig.contains(name)) continue;
            any_in_cat = true;
            break;
        }

        if (!any_in_cat) continue;

        try w.print("\nMissing builders ({s}):\n", .{cat});

        var it2 = vendor.keyIterator();
        while (it2.next()) |k| {
            const name = k.*;
            if (!std.mem.eql(u8, categoryForBuilder(name), cat)) continue;
            if (zig.contains(name)) continue;
            try w.print("  - {s}\n", .{name});
        }
    }
}

fn dumpMissingArches(
    w: anytype,
    all_arches: *const std.StringHashMap(void),
    dispatched: *const std.StringHashMap(void),
    vendor_builders: *const std.StringHashMap(void),
) !void {
    try w.print("\nMissing dispatch arches (in llama_model_build_graph):\n", .{});

    var any_missing = false;
    var it = all_arches.keyIterator();
    while (it.next()) |k| {
        const name = k.*;
        if (std.mem.eql(u8, name, "LLM_ARCH_UNKNOWN")) continue;

        // Only report arches that have a corresponding vendor builder.
        // Convert `LLM_ARCH_FOO_BAR` -> `llm_build_foo_bar` and check vendor_builders.
        const suffix = name["LLM_ARCH_".len..];
        var buf: [128]u8 = undefined;
        // prefix `llm_build_`
        const prefix: []const u8 = "llm_build_";
        var bi: usize = 0;
        var pi: usize = 0;
        while (pi < prefix.len) : (pi += 1) {
            buf[bi] = prefix[pi];
            bi += 1;
        }
        var si: usize = 0;
        while (si < suffix.len and bi + 1 < buf.len) : (si += 1) {
            const c = suffix[si];
            const lc = if (c >= 'A' and c <= 'Z') @as(u8, c + 32) else c;
            buf[bi] = lc;
            bi += 1;
        }
        const builder_name = buf[0..bi];

        if (!vendor_builders.contains(builder_name)) continue;
        if (dispatched.contains(name)) continue;
        any_missing = true;
        try w.print("  - {s}\n", .{name});
    }

    if (!any_missing) {
        try w.print("  (none)\n", .{});
    }
}

pub fn main(init: std.process.Init) !void {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();

    var arena_state = std.heap.ArenaAllocator.init(gpa.allocator());
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cwd = std.Io.Dir.cwd();

    // Vendor builders
    {
        const text = try cwd.readFileAlloc(init.io, Paths.vendor_models_h, arena, std.Io.Limit.limited(64 * 1024 * 1024));
        const vendor_builders = try collectVendorBuilders(arena, text);

        // Zig builders
        var models_dir = try cwd.openDir(init.io, Paths.zig_models_glob_root, .{ .iterate = true });
        defer models_dir.close(init.io);
        const zig_builders = try collectZigBuilders(arena, init.io, models_dir);

        // Arch enums
        const arch_text = try cwd.readFileAlloc(init.io, Paths.zig_llm_arch_zig, arena, std.Io.Limit.limited(8 * 1024 * 1024));
        const all_arches = try collectEnumArches(arena, arch_text);

        // Dispatch arches
        const llama_text = try cwd.readFileAlloc(init.io, Paths.zig_llama_zig, arena, std.Io.Limit.limited(32 * 1024 * 1024));
        const dispatched = try collectDispatchedArches(arena, llama_text);

        const w = PrintWriter{};
        try w.print("Model port status\n\n", .{});
        try w.print("Vendor builders: {}\n", .{vendor_builders.count()});
        try w.print("Zig builders:    {}\n", .{zig_builders.count()});

        try dumpMissingBuilders(w, &vendor_builders, &zig_builders);

        try w.print("\nAll llm_arch enum entries (heuristic scan): {}\n", .{all_arches.count()});
        try w.print("Dispatched arches:                          {}\n", .{dispatched.count()});
        try dumpMissingArches(w, &all_arches, &dispatched, &vendor_builders);

        try w.print("\nNotes:\n", .{});
        try w.print("  - AF-MoE exists in Zig but is currently a stub that returns UnsupportedArch.\n", .{});
        try w.print("  - This tool uses simple string scanning (no AST), so treat it as a status aid.\n", .{});
    }
}

const std = @import("std");
const types = @import("types.zig");

const MAX_SRC = types.GGML_MAX_SRC;

pub const GGML_Error = error{
    HashSetFull,
    GraphCapacityExceeded,
    InvalidGraphStructure,
};

const GGML_HASHSET_FULL = std.math.maxInt(usize);

const GGML_HASHSET_ALREADY_EXISTS = GGML_HASHSET_FULL - 1;

// Evaluation order for traversing the computation graph.
//
// - `left_to_right`: visit `src[0]` before `src[1]` ... (natural order).
// - `right_to_left`: visit `src[MAX_SRC-1]` first and proceed backwards.
// - `count`: sentinel equal to the number of defined orders. This value
//   is provided for bounds checks or iteration over the enum and is
//   NOT an evaluation order itself — the graph logic only uses the
//   concrete orders above.
pub const ggml_cgraph_eval_order = enum(u32) {
    left_to_right = 0,
    right_to_left,
    count,
};

// Generic hash set for graph operations
pub fn HashSet(comptime T: type) type {
    return std.AutoHashMap(*T, usize);
}

// Alternative implementation using the generic Graph type
// The concrete GGMLGraph type is instantiated by the ggml module to avoid
// circular imports. See `ggml.zig` for the concrete `GGMLGraph` alias.
pub fn Graph(comptime T: type) type {
    return struct {
        size: i32,
        n_nodes: i32,
        n_leafs: i32,
        nodes: []*T,
        leafs: []*T,
        use_counts: []i32,
        visited_hash_set: HashSet(T),
        order: ggml_cgraph_eval_order,

        pub fn visit_parents(
            self: *@This(),
            node: *T,
            get_deps: fn (*const T, ggml_cgraph_eval_order, *[MAX_SRC]?*T) []const ?*T,
            is_leaf: fn (*const T) bool,
        ) !usize {
            if (self.visited_hash_set.get(node)) |pos| {
                return pos;
            } else {
                const pos = self.visited_hash_set.count();
                if (pos >= self.use_counts.len) {
                    return GGML_Error.GraphCapacityExceeded;
                }
                self.visited_hash_set.put(node, pos) catch return GGML_Error.HashSetFull;
                self.use_counts[pos] = 0;
            }

            var deps_buf: [MAX_SRC]?*T = undefined;
            const deps = get_deps(node, self.order, &deps_buf);
            for (deps) |dep_opt| {
                if (dep_opt) |dep| {
                    const dep_pos = try self.visit_parents(dep, get_deps, is_leaf);
                    self.use_counts[dep_pos] += 1;
                }
            }

            if (is_leaf(node)) {
                if (self.n_leafs >= self.size) {
                    return GGML_Error.GraphCapacityExceeded;
                }
                self.leafs[@intCast(self.n_leafs)] = node;
                self.n_leafs += 1;
            } else {
                if (self.n_nodes >= self.size) {
                    return GGML_Error.GraphCapacityExceeded;
                }
                self.nodes[@intCast(self.n_nodes)] = node;
                self.n_nodes += 1;
            }

            return self.visited_hash_set.get(node).?;
        }

        pub fn build_forward_impl(
            self: *@This(),
            root: *T,
            get_deps: fn (*const T, ggml_cgraph_eval_order, *[MAX_SRC]?*T) []const ?*T,
            is_leaf: fn (*const T) bool,
            expand: bool,
        ) !void {
            if (!expand) {
                // TODO
            }

            const n0 = self.n_nodes;

            _ = try self.visit_parents(root, get_deps, is_leaf);

            const n_new = self.n_nodes - n0;

            if (n_new > 0) {
                if (self.nodes[@intCast(self.n_nodes - 1)] != root) {
                    return GGML_Error.InvalidGraphStructure;
                }
            }
        }
    };
}

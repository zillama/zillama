pub const ErrorContext = struct {
    err: anyerror,
    context: []const u8, // Or a more structured type

    pub fn create(err: anyerror, context: []const u8) ErrorContext {
        return .{ .err = err, .context = context };
    }
};

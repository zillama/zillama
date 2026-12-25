// Refactor: moved `llm_build_gpt2` from `src/models/gpt2.zig` -> `src/models/arch/legacy/transformer/gpt2.zig`
// Reason: keep older/less common architectures grouped under legacy while preserving full support.
// Diff: moved file + updated import paths only.
// GPT-2 model graph builder for inference.

const std = @import("std");
const llama = @import("../../../../llama.zig");
const ggml = llama.ggml;
const graph = llama.graph;

// Re-export types from llama for convenience
const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;
const llm_graph_result = llama.llm_graph_result;

/// GPT-2 model builder struct.
pub const llm_build_gpt2 = struct {
    base: llm_graph_context,

    pub const InitError = error{
        InvalidArgument,
        InitFailed,
        MissingTensor,
    };

    /// Initialize the GPT-2 graph builder.
    /// Returns error if model or required tensors are missing.
    pub fn init(model: ?*llama_model_repr, params: llm_graph_params) InitError!llm_build_gpt2 {
        // Validate model pointer
        const m = model orelse return InitError.InvalidArgument;

        // Initialize graph context from params
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        // Validate required model tensors
        if (m.tok_embd == null) return InitError.MissingTensor;
        if (m.pos_embd == null) return InitError.MissingTensor;
        if (m.layers == null) return InitError.MissingTensor;

        return llm_build_gpt2{
            .base = base,
        };
    }

    /// Build the forward computation graph for GPT-2.
    /// This mirrors the vendor constructor which builds the entire graph.
    pub fn build(self: *llm_build_gpt2, model: *llama_model_repr) !void {
        const ctx0 = self.base.ctx0;
        const hparams = self.base.hparams;
        const n_layer = self.base.n_layer;

        const n_embd_head: i64 = @intCast(hparams.n_embd_head_v);
        const n_embd_gqa: i64 = @as(i64, @intCast(hparams.n_embd_head_v)) * @as(i64, @intCast(hparams.n_head_kv_arr[0]));

        // Validate dimensions
        std.debug.assert(n_embd_head == @as(i64, @intCast(hparams.n_embd_head_k)));

        var cur: *ggml.ggml_tensor = undefined;
        var inpL: *ggml.ggml_tensor = undefined;

        // Build input embeddings
        inpL = graph.build_inp_embd_impl(&self.base, model.tok_embd.?);

        // Build position embeddings input
        const inp_pos = graph.build_inp_pos_impl(&self.base);

        // Get position embeddings
        const pos = ggml.ggml_get_rows(ctx0, model.pos_embd.?, inp_pos);
        self.base.cb(pos, "pos_embd", -1);

        // Add position embeddings to token embeddings
        inpL = ggml.ggml_add(ctx0, inpL, pos);
        self.base.cb(inpL, "inpL", -1);

        // Build output ids tensor
        const inp_out_ids = graph.build_inp_out_ids_impl(&self.base);

        // Process each layer
        var il: i64 = 0;
        while (il < n_layer) : (il += 1) {
            const layer = &model.layers.?[@intCast(il)];
            const il_int: i32 = @intCast(il);

            // Attention normalization
            cur = graph.build_norm_impl(
                ctx0,
                inpL,
                layer.attn_norm,
                layer.attn_norm_b,
                0, // LLM_NORM
                il_int,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            self.base.cb(cur, "attn_norm", il_int);

            // Self-attention block
            {
                // Compute Q, K, V via combined wqkv projection
                cur = ggml.ggml_mul_mat(ctx0, layer.wqkv.?, cur);
                self.base.cb(cur, "wqkv", il_int);

                if (layer.bqkv) |bqkv| {
                    cur = ggml.ggml_add(ctx0, cur, bqkv);
                    self.base.cb(cur, "bqkv", il_int);
                }

                // Extract Q, K, V from combined tensor via views
                // Q: [n_embd_head, n_head, n_tokens]
                const Qcur = ctx0.view_3d(
                    cur,
                    n_embd_head,
                    self.base.n_head,
                    self.base.n_tokens,
                    @as(usize, @intCast(n_embd_head)) * @sizeOf(f32),
                    cur.*.strides[1],
                    0,
                ) catch |err| {
                    std.log.warn("gpt2 Qcur view_3d failed (layer {}): {}", .{ il_int, err });
                    return error.InitFailed;
                };
                self.base.cb(Qcur, "Qcur", il_int);

                // K: [n_embd_head, n_head_kv, n_tokens]
                const Kcur = ctx0.view_3d(
                    cur,
                    n_embd_head,
                    self.base.n_head_kv,
                    self.base.n_tokens,
                    @as(usize, @intCast(n_embd_head)) * @sizeOf(f32),
                    cur.*.strides[1],
                    @as(usize, @intCast(self.base.n_embd)) * @sizeOf(f32),
                ) catch |err| {
                    std.log.warn("gpt2 Kcur view_3d failed (layer {}): {}", .{ il_int, err });
                    return error.InitFailed;
                };
                self.base.cb(Kcur, "Kcur", il_int);

                // V: [n_embd_head, n_head_kv, n_tokens]
                const Vcur = ctx0.view_3d(
                    cur,
                    n_embd_head,
                    self.base.n_head_kv,
                    self.base.n_tokens,
                    @as(usize, @intCast(n_embd_head)) * @sizeOf(f32),
                    cur.*.strides[1],
                    @as(usize, @intCast(self.base.n_embd + n_embd_gqa)) * @sizeOf(f32),
                ) catch |err| {
                    std.log.warn("gpt2 Vcur view_3d failed (layer {}): {}", .{ il_int, err });
                    return error.InitFailed;
                };
                self.base.cb(Vcur, "Vcur", il_int);

                // Build attention
                cur = graph.build_attn_impl(
                    &self.base,
                    null, // inp_attn (KV cache input, not used in simple case)
                    layer.wo,
                    layer.bo,
                    Qcur,
                    Kcur,
                    Vcur,
                    null, // kq_b
                    null, // sinks
                    null, // v_mla
                    1.0 / @sqrt(@as(f32, @floatFromInt(n_embd_head))),
                    il_int,
                );
            }

            // Apply output ids selection at last layer
            if (il == n_layer - 1) {
                if (inp_out_ids) |out_ids| {
                    cur = ggml.ggml_get_rows(ctx0, cur, out_ids);
                    inpL = ggml.ggml_get_rows(ctx0, inpL, out_ids);
                }
            }

            // Residual connection
            const ffn_inp = ggml.ggml_add(ctx0, cur, inpL);
            self.base.cb(ffn_inp, "ffn_inp", il_int);

            // Feed-forward network
            {
                cur = graph.build_norm_impl(
                    ctx0,
                    ffn_inp,
                    layer.ffn_norm,
                    layer.ffn_norm_b,
                    0, // LLM_NORM
                    il_int,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                self.base.cb(cur, "ffn_norm", il_int);

                cur = graph.build_ffn_impl(
                    &self.base,
                    cur,
                    layer.ffn_up,
                    layer.ffn_up_b,
                    null, // up_s
                    null, // gate
                    null, // gate_b
                    null, // gate_s
                    layer.ffn_down,
                    layer.ffn_down_b,
                    null, // down_s
                    null, // act_scales
                    1, // LLM_FFN_GELU
                    0, // LLM_FFN_SEQ
                    il_int,
                );
                self.base.cb(cur, "ffn_out", il_int);
            }

            // Residual connection
            cur = ggml.ggml_add(ctx0, cur, ffn_inp);

            // Apply control vector
            cur = graph.build_cvec_impl(&self.base, cur, il_int);
            self.base.cb(cur, "l_out", il_int);

            // Input for next layer
            inpL = cur;
        }

        // Final normalization
        cur = graph.build_norm_impl(
            ctx0,
            inpL,
            model.output_norm,
            model.output_norm_b,
            0, // LLM_NORM
            -1,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );
        self.base.cb(cur, "result_norm", -1);
        self.base.res.t_embd = cur;

        // Output projection (lm_head)
        cur = ggml.ggml_mul_mat(ctx0, model.output.?, cur);
        self.base.cb(cur, "result_output", -1);
        self.base.res.t_logits = cur;

        // Expand forward graph
        // Note: ggml_build_forward_expand would need to be called here
        // but we don't have direct access to gf in this context
    }
};

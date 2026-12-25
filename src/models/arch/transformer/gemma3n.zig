// Refactor: moved `llm_build_gemma3n_iswa` from `src/models/gemma3n.zig` -> `src/models/arch/transformer/gemma3n.zig`
// Reason: group graph builders by architecture type (transformer/moe/ssm).
// Diff: updated import paths only.
//
// Notes:
// - This is a direct port of the vendor graph-builder structure (ALTUP + laurel).
// - KV-cache / attention masking inputs are not yet wired in the shared Zig attention helper.

const std = @import("std");
const llama = @import("../../../llama.zig");

const ggml = llama.ggml;
const graph = llama.graph;

const llama_model = llama.llama_model;
const llama_model_repr = llama.llama_model_repr;
const llm_graph_context = llama.llm_graph_context;
const llm_graph_params = llama.llm_graph_params;

pub const BuildError = error{ InvalidArgument, InitFailed, MissingTensor } || ggml.Error;

pub const llm_build_gemma3n_iswa = struct {
    base: llm_graph_context,

    // Non-owning pointer.
    model: *llama_model_repr,

    n_embd_head: i64,
    n_embd_altup: i64,
    n_altup: i64,
    i_altup_act: i32,

    // Ported constants from vendor/llama.cpp/src/models/gemma3n.cpp: `llama_model_gemma3n::graph`
    n_layer_sparsity: i32 = 10,
    f_sparsity_std_mul: f32 = 1.6448533535003662,

    pub const InitError = BuildError;

    fn calc_magnitude(self: *llm_build_gemma3n_iswa, x: *ggml.ggml_tensor) *ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;
        return ggml.ggml_sqrt(ctx0, ggml.ggml_sum_rows(ctx0, ggml.ggml_sqr(ctx0, x)));
    }

    // get 2D slice view from a 3D tensor, the idx corresponds to the 3rd dim
    fn view_2d_slice(self: *llm_build_gemma3n_iswa, x: *ggml.ggml_tensor, idx: i32) *ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;
        std.debug.assert(idx < @as(i32, @intCast(x.*.dims[2])));
        const ne0: i64 = x.*.dims[0];
        const ne1: i64 = x.*.dims[1];
        const offset: usize = @as(usize, @intCast(idx)) * @as(usize, @intCast(ne0)) * @as(usize, @intCast(ne1)) * x.*.strides[0];
        return ggml.ggml_view_2d(ctx0, x, ne0, ne1, x.*.strides[1], offset);
    }

    // output shape: [n_embd_altup, n_layer, n_tokens]
    fn get_per_layer_inputs(self: *llm_build_gemma3n_iswa) BuildError!*ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;

        if (self.base.ubatch.token == null) {
            return BuildError.InvalidArgument;
        }

        if (self.model.tok_embd_per_layer == null) return BuildError.MissingTensor;

        const t_tokens = self.base.res.*.t_tokens orelse return BuildError.InvalidArgument;

        var inp_per_layer = ggml.ggml_get_rows(ctx0, self.model.tok_embd_per_layer.?, t_tokens);
        inp_per_layer = ggml.ggml_reshape_3d(ctx0, inp_per_layer, self.n_embd_altup, self.base.n_layer, self.base.n_tokens);
        inp_per_layer = ggml.ggml_scale(ctx0, inp_per_layer, @sqrt(@as(f32, @floatFromInt(self.n_embd_altup))));
        self.base.cb(inp_per_layer, "inp_per_layer_selected", -1);

        return inp_per_layer;
    }

    // output shape: [n_embd_altup, n_tokens, n_layer]
    fn project_per_layer_inputs(self: *llm_build_gemma3n_iswa, inputs_embeds: *ggml.ggml_tensor, inp_per_layer: *ggml.ggml_tensor) BuildError!*ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;

        if (self.model.per_layer_model_proj == null) return BuildError.MissingTensor;
        if (self.model.per_layer_proj_norm == null) return BuildError.MissingTensor;

        const per_layer_projection_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.base.n_embd)));
        const per_layer_input_scale: f32 = 1.0 / @sqrt(2.0);

        var per_layer_proj = ggml.ggml_mul_mat(ctx0, self.model.per_layer_model_proj.?, inputs_embeds);
        per_layer_proj = ggml.ggml_scale(ctx0, per_layer_proj, per_layer_projection_scale);
        per_layer_proj = ggml.ggml_reshape_3d(ctx0, per_layer_proj, self.n_embd_altup, self.base.n_layer, self.base.n_tokens);
        per_layer_proj = graph.build_norm_impl(
            ctx0,
            per_layer_proj,
            self.model.per_layer_proj_norm.?,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            -1,
            self.base.hparams.n_norm_groups,
            self.base.hparams.f_norm_group_eps,
            self.base.hparams.f_norm_eps,
            self.base.hparams.f_norm_rms_eps,
        );
        self.base.cb(per_layer_proj, "per_layer_proj", -1);

        var out = ggml.ggml_add(ctx0, inp_per_layer, per_layer_proj);
        out = ggml.ggml_scale(ctx0, out, per_layer_input_scale);
        self.base.cb(out, "inp_per_layer", -1);

        // permute to shape: [n_embd_altup, n_tokens, n_layer]
        out = ggml.ggml_cont(ctx0, ggml.ggml_permute(ctx0, out, 0, 2, 1, 3));
        return out;
    }

    // input cur shape: [n_embd, n_tokens]
    fn laurel(self: *llm_build_gemma3n_iswa, cur: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;
        const layer = &self.model.layers.?[@intCast(il)];

        var tmp = cur;
        tmp = try ctx0.build_lora_mm(layer.laurel_l, tmp);
        tmp = try ctx0.build_lora_mm(layer.laurel_r, tmp);
        tmp = graph.build_norm_impl(
            ctx0,
            tmp,
            layer.laurel_post_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            il,
            self.base.hparams.n_norm_groups,
            self.base.hparams.f_norm_group_eps,
            self.base.hparams.f_norm_eps,
            self.base.hparams.f_norm_rms_eps,
        );
        tmp = ggml.ggml_add(ctx0, tmp, cur);
        self.base.cb(tmp, "laurel_out", il);
        return tmp;
    }

    // input x shape: [*, n_tokens]
    fn gaussian_topk(self: *llm_build_gemma3n_iswa, x: *ggml.ggml_tensor) *ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;

        const mean = ggml.ggml_mean(ctx0, x);
        const x_minus_mean = ggml.ggml_sub(ctx0, x, mean);
        const var_sum = ggml.ggml_sum_rows(ctx0, ggml.ggml_sqr(ctx0, x_minus_mean));
        const denom: f32 = 1.0 / @as(f32, @floatFromInt(x.*.dims[0] - 1));
        const stddev = ggml.ggml_sqrt(ctx0, ggml.ggml_scale(ctx0, var_sum, denom));
        const cutoff_x = ggml.ggml_add(ctx0, mean, ggml.ggml_scale(ctx0, stddev, self.f_sparsity_std_mul));
        return ggml.ggml_relu(ctx0, ggml.ggml_sub(ctx0, x, cutoff_x));
    }

    // input x shape: [n_embd,  n_tokens]
    // output shape:   [n_altup, n_tokens]
    fn altup_compute_router_modalities(self: *llm_build_gemma3n_iswa, x: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;
        const layer = &self.model.layers.?[@intCast(il)];

        var router_inputs = graph.build_norm_impl(
            ctx0,
            x,
            layer.altup_router_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            il,
            self.base.hparams.n_norm_groups,
            self.base.hparams.f_norm_group_eps,
            self.base.hparams.f_norm_eps,
            self.base.hparams.f_norm_rms_eps,
        );

        router_inputs = ggml.ggml_scale(ctx0, router_inputs, 1.0 / @as(f32, @floatFromInt(self.base.n_embd)));

        const out = ggml.ggml_mul_mat(ctx0, layer.altup_router.?, router_inputs);
        return ggml.ggml_tanh(ctx0, out);
    }

    // input cur shape: [n_embd, n_tokens, n_altup]
    fn altup_predict(self: *llm_build_gemma3n_iswa, cur: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;
        const layer = &self.model.layers.?[@intCast(il)];

        const activated = self.view_2d_slice(cur, self.i_altup_act); // [n_embd, n_tokens]
        const modalities = try self.altup_compute_router_modalities(activated, il); // [n_altup, n_tokens]
        self.base.cb(modalities, "modalities", il);

        var all_coefs = try ctx0.build_lora_mm(layer.altup_predict_coef, modalities);
        self.base.cb(all_coefs, "all_coefs", il);

        all_coefs = ggml.ggml_reshape_3d(ctx0, all_coefs, self.n_altup, self.n_altup, self.base.n_tokens);

        // Permute so dim0 matches `all_coefs` (n_altup) for ggml_mul_mat.
        // cur: [n_embd, n_tokens, n_altup] -> [n_altup, n_embd, n_tokens]
        const cur_permuted = ggml.ggml_cont(ctx0, ggml.ggml_permute(ctx0, cur, 1, 2, 0, 3));
        var predictions = ggml.ggml_mul_mat(ctx0, cur_permuted, all_coefs); // [n_embd, n_altup, n_tokens]

        predictions = ggml.ggml_cont(ctx0, ggml.ggml_permute(ctx0, predictions, 0, 2, 1, 3));
        predictions = ggml.ggml_add(ctx0, predictions, cur);
        self.base.cb(predictions, "predictions", il);

        return predictions;
    }

    // input predictions shape: [n_embd, n_tokens, n_altup]
    // input activated    shape: [n_embd, n_tokens]
    fn altup_correct(self: *llm_build_gemma3n_iswa, predictions: *ggml.ggml_tensor, activated: *ggml.ggml_tensor, il: c_int) BuildError!*ggml.ggml_tensor {
        const ctx0 = self.base.ctx0;
        const layer = &self.model.layers.?[@intCast(il)];

        const modalities = try self.altup_compute_router_modalities(activated, il);
        self.base.cb(modalities, "modalities", il);

        const active_prediction = self.view_2d_slice(predictions, self.i_altup_act);
        const innovation = ggml.ggml_sub(ctx0, activated, active_prediction);
        self.base.cb(innovation, "innovation", il);

        var all_coefs = try ctx0.build_lora_mm(layer.altup_correct_coef, modalities); // [n_altup, n_tokens]

        // ggml_scale_bias(..., 1, 1) => add 1.0
        all_coefs = ggml.ggml_add(ctx0, all_coefs, ggml.ggml_fill(ctx0, all_coefs, 1.0));

        self.base.cb(all_coefs, "all_coefs", il);

        all_coefs = ggml.ggml_transpose(ctx0, all_coefs); // [n_tokens, n_altup]
        all_coefs = ggml.ggml_cont(ctx0, all_coefs);
        all_coefs = ggml.ggml_reshape_3d(ctx0, all_coefs, 1, self.base.n_tokens, self.n_altup); // [1, n_tokens, n_altup]

        const innovation_rep = ggml.ggml_repeat_4d(ctx0, innovation, self.base.n_embd, self.base.n_tokens, self.n_altup, 1);

        var corrected = ggml.ggml_mul(ctx0, innovation_rep, all_coefs);
        corrected = ggml.ggml_add(ctx0, corrected, predictions);
        self.base.cb(corrected, "corrected", il);

        return corrected;
    }

    fn build(self: *llm_build_gemma3n_iswa) BuildError!void {
        const ctx0 = self.base.ctx0;
        const hparams = self.base.hparams;

        if (self.model.tok_embd == null) return BuildError.MissingTensor;
        if (self.model.layers == null) return BuildError.MissingTensor;
        if (self.model.output_norm == null) return BuildError.MissingTensor;
        if (self.model.output == null) return BuildError.MissingTensor;
        if (self.model.altup_proj == null) return BuildError.MissingTensor;
        if (self.model.altup_unembd_proj == null) return BuildError.MissingTensor;

        var inpL = graph.build_inp_embd_impl(&self.base, self.model.tok_embd.?);

        if (self.base.ubatch.token != null) {
            inpL = ggml.ggml_scale(ctx0, inpL, @sqrt(@as(f32, @floatFromInt(self.base.n_embd))));
            self.base.cb(inpL, "inp_scaled", -1);
        }

        const inp_pos = graph.build_inp_pos_impl(&self.base);

        // ISWA attention KV input (ignored by build_attn_impl currently).
        const inp_attn: ?*anyopaque = null;

        // inp_per_layer shape: [n_embd_altup, n_tokens, n_layer]
        var inp_per_layer = try self.get_per_layer_inputs();
        inp_per_layer = try self.project_per_layer_inputs(inpL, inp_per_layer);

        // inpL now has only 1 altup, project it to the rest of the altups
        {
            const target_magnitude = self.calc_magnitude(inpL);
            const inp_repeated = ggml.ggml_repeat_4d(ctx0, inpL, self.base.n_embd, self.base.n_tokens, self.n_altup - 1, 1);
            var altup_added = ggml.ggml_mul_mat(ctx0, self.model.altup_proj.?, inp_repeated);
            const new_magnitude = self.calc_magnitude(altup_added);
            altup_added = ggml.ggml_div(ctx0, ggml.ggml_mul(ctx0, altup_added, target_magnitude), new_magnitude);
            inpL = ggml.ggml_concat(ctx0, inpL, altup_added, 2);
            self.base.cb(inpL, "inp_stacked", -1);
        }

        var il: i64 = 0;
        while (il < self.base.n_layer) : (il += 1) {
            const il_i: c_int = @intCast(il);
            const layer = &self.model.layers.?[@intCast(il)];

            const freq_base_l = self.model.get_rope_freq_base(&hparams, &self.base.cparams, il_i);
            const freq_scale_l = self.model.get_rope_freq_scale(&hparams, &self.base.cparams, il_i);

            var cur = inpL; // [n_embd, n_tokens, n_altup]
            const predictions = try self.altup_predict(cur, il_i);

            const active_prediction = self.view_2d_slice(predictions, self.i_altup_act); // [n_embd, n_tokens]
            cur = active_prediction;
            self.base.cb(cur, "active_prediction", il_i);

            cur = graph.build_norm_impl(
                ctx0,
                cur,
                layer.attn_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            self.base.cb(cur, "attn_norm", il_i);

            const laurel_out = try self.laurel(cur, il_i);

            // self-attention
            if (hparams.has_kv(@intCast(il))) {
                var Qcur = try ctx0.build_lora_mm(layer.wq, cur);
                var Kcur = try ctx0.build_lora_mm(layer.wk, cur);
                var Vcur = try ctx0.build_lora_mm(layer.wv, cur);

                Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, self.n_embd_head, self.base.n_head, self.base.n_tokens);
                Kcur = ggml.ggml_reshape_3d(ctx0, Kcur, self.n_embd_head, self.base.n_head_kv, self.base.n_tokens);
                Vcur = ggml.ggml_reshape_3d(ctx0, Vcur, self.n_embd_head, self.base.n_head_kv, self.base.n_tokens);

                Qcur = graph.build_norm_impl(
                    ctx0,
                    Qcur,
                    layer.attn_q_norm,
                    null,
                    @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                Kcur = graph.build_norm_impl(
                    ctx0,
                    Kcur,
                    layer.attn_k_norm,
                    null,
                    @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                Vcur = try ctx0.rms_norm(Vcur, hparams.f_norm_rms_eps);

                self.base.cb(Qcur, "Qcur_normed", il_i);
                self.base.cb(Kcur, "Kcur_normed", il_i);
                self.base.cb(Vcur, "Vcur_normed", il_i);

                Qcur = try ctx0.rope_ext(
                    Qcur,
                    inp_pos,
                    null,
                    @intCast(self.base.n_rot),
                    @intFromEnum(self.base.rope_type),
                    self.base.n_ctx_orig,
                    freq_base_l,
                    freq_scale_l,
                    self.base.ext_factor,
                    self.base.attn_factor,
                    self.base.beta_fast,
                    self.base.beta_slow,
                );

                Kcur = try ctx0.rope_ext(
                    Kcur,
                    inp_pos,
                    null,
                    @intCast(self.base.n_rot),
                    @intFromEnum(self.base.rope_type),
                    self.base.n_ctx_orig,
                    freq_base_l,
                    freq_scale_l,
                    self.base.ext_factor,
                    self.base.attn_factor,
                    self.base.beta_fast,
                    self.base.beta_slow,
                );

                self.base.cb(Qcur, "Qcur_pos", il_i);
                self.base.cb(Kcur, "Kcur_pos", il_i);

                cur = graph.build_attn_impl(
                    &self.base,
                    inp_attn,
                    layer.wo,
                    null,
                    Qcur,
                    Kcur,
                    Vcur,
                    null,
                    null,
                    null,
                    hparams.f_attention_scale,
                    il_i,
                );
            } else {
                // reuse KV cache of earlier layers (placeholder)
                var Qcur = try ctx0.build_lora_mm(layer.wq, cur);
                self.base.cb(Qcur, "Qcur", il_i);
                Qcur = ggml.ggml_reshape_3d(ctx0, Qcur, self.n_embd_head, self.base.n_head, self.base.n_tokens);

                Qcur = graph.build_norm_impl(
                    ctx0,
                    Qcur,
                    layer.attn_q_norm,
                    null,
                    @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                    il_i,
                    hparams.n_norm_groups,
                    hparams.f_norm_group_eps,
                    hparams.f_norm_eps,
                    hparams.f_norm_rms_eps,
                );
                self.base.cb(Qcur, "Qcur_normed", il_i);

                Qcur = try ctx0.rope_ext(
                    Qcur,
                    inp_pos,
                    null,
                    @intCast(self.base.n_rot),
                    @intFromEnum(self.base.rope_type),
                    self.base.n_ctx_orig,
                    freq_base_l,
                    freq_scale_l,
                    self.base.ext_factor,
                    self.base.attn_factor,
                    self.base.beta_fast,
                    self.base.beta_slow,
                );
                self.base.cb(Qcur, "Qcur_pos", il_i);

                // NOTE: build_attn_impl currently does not support reusing cached KV.
                // Keep K/V as Q for now so shapes are valid.
                cur = graph.build_attn_impl(
                    &self.base,
                    inp_attn,
                    layer.wo,
                    null,
                    Qcur,
                    Qcur,
                    Qcur,
                    null,
                    null,
                    null,
                    hparams.f_attention_scale,
                    il_i,
                );
            }

            cur = graph.build_norm_impl(
                ctx0,
                cur,
                layer.attn_post_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            self.base.cb(cur, "attn_post_norm", il_i);

            cur = ggml.ggml_add(ctx0, cur, active_prediction);
            self.base.cb(cur, "attn_gated", il_i);

            const attn_laurel = ggml.ggml_scale(ctx0, ggml.ggml_add(ctx0, cur, laurel_out), 1.0 / @sqrt(2.0));
            self.base.cb(attn_laurel, "attn_laurel", il_i);

            cur = graph.build_norm_impl(
                ctx0,
                attn_laurel,
                layer.ffn_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            self.base.cb(cur, "ffn_norm", il_i);

            // feed-forward network (explicit variant)
            {
                const up_proj = try ctx0.build_lora_mm(layer.ffn_up, cur);
                var gate_proj = try ctx0.build_lora_mm(layer.ffn_gate, cur);

                if (il_i < self.n_layer_sparsity) {
                    gate_proj = self.gaussian_topk(gate_proj);
                }

                gate_proj = ggml.ggml_gelu(ctx0, gate_proj);

                cur = ggml.ggml_mul(ctx0, up_proj, gate_proj);
                cur = try ctx0.build_lora_mm(layer.ffn_down, cur);
                self.base.cb(cur, "ffn_out", il_i);
            }

            cur = graph.build_norm_impl(
                ctx0,
                cur,
                layer.ffn_post_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                -1,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            self.base.cb(cur, "ffn_post_norm", il_i);

            const attn_ffw_laurel_gated = ggml.ggml_add(ctx0, cur, attn_laurel);
            self.base.cb(attn_ffw_laurel_gated, "attn_ffw_laurel_gated", il_i);

            var corrected = try self.altup_correct(predictions, attn_ffw_laurel_gated, il_i);

            // first_prediction block
            var first_prediction = self.view_2d_slice(corrected, self.i_altup_act);
            first_prediction = ggml.ggml_mul(ctx0, first_prediction, layer.altup_correct_scale.?);
            first_prediction = try ctx0.build_lora_mm(layer.per_layer_inp_gate, first_prediction);
            first_prediction = ggml.ggml_gelu(ctx0, first_prediction);
            self.base.cb(first_prediction, "first_prediction_gated", il_i);

            const inp_this_layer = self.view_2d_slice(inp_per_layer, @intCast(il));
            first_prediction = ggml.ggml_mul(ctx0, first_prediction, inp_this_layer);
            self.base.cb(first_prediction, "first_prediction_scaled", il_i);

            first_prediction = try ctx0.build_lora_mm(layer.per_layer_proj, first_prediction);
            first_prediction = graph.build_norm_impl(
                ctx0,
                first_prediction,
                layer.per_layer_post_norm,
                null,
                @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
                il_i,
                hparams.n_norm_groups,
                hparams.f_norm_group_eps,
                hparams.f_norm_eps,
                hparams.f_norm_rms_eps,
            );
            self.base.cb(first_prediction, "first_prediction_out", il_i);

            // corrected_predictions[1:] += first_prediction
            {
                const slice_first = self.view_2d_slice(corrected, 0);
                const offset_skip: usize = @as(usize, @intCast(self.base.n_embd)) * @as(usize, @intCast(self.base.n_tokens)) * corrected.*.strides[0];
                const slice_rest = ggml.ggml_view_3d(
                    ctx0,
                    corrected,
                    self.base.n_embd,
                    self.base.n_tokens,
                    self.n_altup - 1,
                    corrected.*.strides[1],
                    corrected.*.strides[2],
                    offset_skip,
                );
                const tmp = ggml.ggml_add(ctx0, slice_rest, first_prediction);
                corrected = ggml.ggml_concat(ctx0, slice_first, tmp, 2);
            }

            cur = corrected;
            cur = graph.build_cvec_impl(&self.base, cur, il_i);
            self.base.cb(cur, "l_out", il_i);

            inpL = cur;
        }

        var cur = inpL; // [n_embd, n_tokens, n_altup]

        // merge altups back to 1
        {
            const target_magnitude = self.calc_magnitude(self.view_2d_slice(cur, self.i_altup_act));
            const offset_skip: usize = @as(usize, @intCast(self.base.n_embd)) * @as(usize, @intCast(self.base.n_tokens)) * cur.*.strides[0];
            const alt_slice = ggml.ggml_view_3d(
                ctx0,
                cur,
                self.base.n_embd,
                self.base.n_tokens,
                self.n_altup - 1,
                cur.*.strides[1],
                cur.*.strides[2],
                offset_skip,
            );

            var altup_unembd = ggml.ggml_mul_mat(ctx0, self.model.altup_unembd_proj.?, alt_slice);
            const new_magnitude = self.calc_magnitude(altup_unembd);
            altup_unembd = ggml.ggml_div(ctx0, ggml.ggml_mul(ctx0, altup_unembd, target_magnitude), new_magnitude);
            self.base.cb(altup_unembd, "altup_unembd", -1);

            var merged = self.view_2d_slice(cur, 0);
            var i: i64 = 0;
            while (i < self.n_altup - 1) : (i += 1) {
                merged = ggml.ggml_add(ctx0, merged, self.view_2d_slice(altup_unembd, @intCast(i)));
            }
            merged = ggml.ggml_scale(ctx0, merged, 1.0 / @as(f32, @floatFromInt(self.n_altup)));
            self.base.cb(merged, "unembd_merged", -1);
            cur = merged;
        }

        // skip computing output for unused tokens (vendor assumes out-ids exist)
        const out_ids = graph.build_inp_out_ids_impl(&self.base);
        if (out_ids != null) {
            cur = ggml.ggml_get_rows(ctx0, cur, out_ids.?);
        }

        cur = graph.build_norm_impl(
            ctx0,
            cur,
            self.model.output_norm,
            null,
            @intFromEnum(llama.llm_norm_type.LLM_NORM_RMS),
            -1,
            hparams.n_norm_groups,
            hparams.f_norm_group_eps,
            hparams.f_norm_eps,
            hparams.f_norm_rms_eps,
        );

        self.base.cb(cur, "result_norm", -1);
        self.base.res.*.t_embd = cur;

        cur = try ctx0.build_lora_mm(self.model.output, cur);

        if (hparams.f_final_logit_softcapping != 0.0) {
            cur = ggml.ggml_scale(ctx0, cur, 1.0 / hparams.f_final_logit_softcapping);
            cur = ggml.ggml_tanh(ctx0, cur);
            cur = ggml.ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
        }

        self.base.cb(cur, "result_output", -1);
        self.base.res.*.t_logits = cur;

        self.base.gf.build_forward_expand(cur) catch |err| {
            std.log.warn("gemma3n build_forward_expand failed: {}", .{err});
            return BuildError.InitFailed;
        };
    }

    pub fn init(model: llama_model, params: llm_graph_params) !llm_build_gemma3n_iswa {
        const m = model orelse return InitError.InvalidArgument;
        const base = llama.llm_graph_context_init(params) orelse return InitError.InitFailed;

        const n_embd_head: i64 = @intCast(params.hparams.n_embd_head_k);
        const n_embd_altup: i64 = @intCast(params.hparams.n_embd_altup);
        const n_altup: i64 = @intCast(params.hparams.n_altup);
        const i_altup_act: i32 = @intCast(params.hparams.i_altup_act);

        var self = llm_build_gemma3n_iswa{
            .base = base,
            .model = m,
            .n_embd_head = n_embd_head,
            .n_embd_altup = n_embd_altup,
            .n_altup = n_altup,
            .i_altup_act = i_altup_act,
        };

        try self.build();
        return self;
    }
};

test "gemma3n iswa builder: builds tiny graph" {
    var gpa: std.heap.DebugAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const ggml_ctx = try ggml.ggml_init(allocator, .{ .mem_size = 64 * 1024 * 1024, .no_alloc = false, .pool_allocator = null });
    defer ggml.ggml_free(ggml_ctx);

    var cgraph = try ggml.ggml_cgraph.init(allocator, 4096);
    defer cgraph.deinit(allocator);

    var res = llama.llm_graph_result{
        .t_tokens = null,
        .t_logits = null,
        .t_embd = null,
        .t_embd_pooled = null,
        .t_attn_scale = null,
        .gf = &cgraph,
        .ctx = ggml_ctx,
        .inputs = null,
        .max_nodes = 4096,
    };

    var hparams = std.mem.zeroes(llama.llama_hparams);
    hparams.n_embd = 8;
    hparams.n_layer = 1;
    hparams.n_rot = 4;
    hparams.n_embd_head_k = 4;
    hparams.n_head_arr[0] = 2;
    hparams.n_head_kv_arr[0] = 2;
    hparams.f_norm_rms_eps = 1e-6;
    hparams.f_norm_eps = 1e-5;
    hparams.f_attention_scale = 1.0;
    hparams.f_final_logit_softcapping = 1.0;
    hparams.n_altup = 2;
    hparams.i_altup_act = 0;
    hparams.n_embd_altup = 4;
    hparams.n_layer_kv_from_start = -1;

    var dummy_cb_user_data: ggml.ggml_cb_user_data_struct = undefined;

    const cparams = llama.llama_cparams{
        .n_ctx = 16,
        .n_ctx_seq = 16,
        .n_batch = 0,
        .n_ubatch = 0,
        .n_seq_max = 0,
        .n_threads = 0,
        .n_threads_batch = 0,
        .rope_freq_base = 10000.0,
        .rope_freq_scale = 1.0,
        .n_ctx_orig_yarn = 0,
        .yarn_ext_factor = 0.0,
        .yarn_attn_factor = 0.0,
        .yarn_beta_fast = 0.0,
        .yarn_beta_slow = 0.0,
        .embeddings = false,
        .causal_attn = true,
        .offload_kqv = false,
        .flash_attn = false,
        .no_perf = false,
        .warmup = false,
        .op_offload = false,
        .kv_unified = false,
        .pooling_type = .LLAMA_POOLING_TYPE_NONE,
        .cb_eval = null,
        .cb_eval_user_data = &dummy_cb_user_data,
    };

    var tokens = [_]i32{ 1, 2 };
    var ubatch = std.mem.zeroes(llama.llama_ubatch);
    ubatch.n_tokens = 2;
    ubatch.token = &tokens[0];

    const vocab: i64 = 8;
    const n_embd: i64 = @intCast(hparams.n_embd);

    const tok_embd = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const tok_embd_per_layer = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd_altup * hparams.n_layer), vocab);

    const output = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, vocab);
    const out_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const altup_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const altup_unembd_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const per_layer_model_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @intCast(hparams.n_embd_altup * hparams.n_layer));
    const per_layer_proj_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_altup));

    // Layer tensors
    const attn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const attn_q_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_k_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, @intCast(hparams.n_embd_head_k));
    const attn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const wq = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wk = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wv = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const wo = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);

    const ffn_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);
    const ffn_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const ff: i64 = 16;
    const ffn_up = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, ff);
    const ffn_down = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, ff, n_embd);

    const laurel_l = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const laurel_r = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, n_embd);
    const laurel_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const altup_router = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @intCast(hparams.n_altup));
    const altup_router_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const altup_predict_coef = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_altup), @intCast(hparams.n_altup * hparams.n_altup));
    const altup_correct_coef = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_altup), @intCast(hparams.n_altup));
    const altup_correct_scale = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    const per_layer_inp_gate = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, n_embd, @intCast(hparams.n_embd_altup));
    const per_layer_proj = ggml.ggml_new_tensor_2d(ggml_ctx, .F32, @intCast(hparams.n_embd_altup), n_embd);
    const per_layer_post_norm = ggml.ggml_new_tensor_1d(ggml_ctx, .F32, n_embd);

    var layer = std.mem.zeroes(llama.llama_layer_struct);
    layer.attn_norm = attn_norm;
    layer.attn_q_norm = attn_q_norm;
    layer.attn_k_norm = attn_k_norm;
    layer.attn_post_norm = attn_post_norm;
    layer.wq = wq;
    layer.wk = wk;
    layer.wv = wv;
    layer.wo = wo;
    layer.ffn_norm = ffn_norm;
    layer.ffn_post_norm = ffn_post_norm;
    layer.ffn_up = ffn_up;
    layer.ffn_gate = ffn_gate;
    layer.ffn_down = ffn_down;
    layer.laurel_l = laurel_l;
    layer.laurel_r = laurel_r;
    layer.laurel_post_norm = laurel_post_norm;
    layer.altup_router = altup_router;
    layer.altup_router_norm = altup_router_norm;
    layer.altup_predict_coef = altup_predict_coef;
    layer.altup_correct_coef = altup_correct_coef;
    layer.altup_correct_scale = altup_correct_scale;
    layer.per_layer_inp_gate = per_layer_inp_gate;
    layer.per_layer_proj = per_layer_proj;
    layer.per_layer_post_norm = per_layer_post_norm;

    var layers = [_]llama.llama_layer_struct{layer};

    var model: llama_model_repr = undefined;
    model.arch = .LLM_ARCH_GEMMA3N;
    model.type = 0;
    model.name = null;
    model.tok_embd = tok_embd;
    model.tok_embd_per_layer = tok_embd_per_layer;
    model.altup_proj = altup_proj;
    model.altup_unembd_proj = altup_unembd_proj;
    model.per_layer_model_proj = per_layer_model_proj;
    model.per_layer_proj_norm = per_layer_proj_norm;
    model.type_embd = null;
    model.pos_embd = null;
    model.tok_norm = null;
    model.tok_norm_b = null;
    model.output_norm = out_norm;
    model.output_norm_b = null;
    model.layers = layers[0..];
    model.output_b = null;
    model.output_norm_enc = null;
    model.output = output;

    var dummy_sched_storage: ggml.ggml_backend_sched_struct = undefined;
    const dummy_sched: ggml.ggml_backend_sched_t = &dummy_sched_storage;

    var dummy_backend_storage: ggml.ggml_backend_struct = undefined;
    const dummy_backend: ggml.ggml_backend_t = &dummy_backend_storage;

    var dummy_mctx_storage: llama.llama_memory_context_i_struct = .{};
    const dummy_mctx: llama.llama_memory_context_i = &dummy_mctx_storage;

    var dummy_cross_storage: llama.llama_cross_struct = undefined;
    const dummy_cross: llama.llama_cross = &dummy_cross_storage;

    var alloc_copy = allocator;
    var cvec = llama.llama_adapter_cvec_init(&alloc_copy, 0, 0);
    defer llama.llama_adapter_cvec_deinit(&cvec);

    var loras = llama.llama_adapter_loras.init(allocator);
    defer loras.deinit();

    const params = llama.llm_graph_params{
        .arch = .LLM_ARCH_GEMMA3N,
        .hparams = hparams,
        .cparams = cparams,
        .ubatch = ubatch,
        .gtype = .LLM_GRAPH_TYPE_DEFAULT,
        .sched = dummy_sched,
        .backend_cpu = dummy_backend,
        .cvec = &cvec,
        .loras = &loras,
        .mctx = dummy_mctx,
        .cross = dummy_cross,
        .n_outputs = 0,
        .cb = null,
        .res = &res,
    };

    try llama.llama_model_build_graph(&model, params);
    try std.testing.expect(res.t_logits != null);
}

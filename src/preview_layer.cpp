// SPDX-License-Identifier: Apache-2.0
#include "preview_layer.h"
#include "weights.h"

#include <algorithm>
#include <allocator.h>
#include <cstdio>
#include <platform.h>

namespace magi2
{
int PreviewKernels::create(const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
{
    if (mhc.create(gpu, opt) || linear.create(gpu, opt, true) || ops.create(gpu, opt) || attention.create(gpu, opt)
        || router.create(gpu, opt) || experts.create(gpu, opt))
        return -1;
    return 0;
}

static int load_blob(WeightFile& file, const char* name, int words, int rows,
    std::map<std::string, std::vector<ncnn::VkMat> >& loaded, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    const WeightInfo* info = file.find(name);
    if (!info || info->length != size_t(words) * rows * 4 || info->element_bytes != 4)
        return -1;
    loaded[name].resize(1);
    return file.upload(name, words, 0, rows, loaded[name][0], cmd, opt);
}

static int load_matrix(WeightFile& file, const char* name, int in, int out, int count,
    std::map<std::string, std::vector<ncnn::VkMat> >& loaded, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    const WeightInfo* info = file.find(name);
    if (!info || info->element_bytes != 2 || info->dimensions != 2 || info->shape[1] != in
        || info->shape[0] != out * count)
        return -1;
    std::vector<ncnn::VkMat>& w = loaded[name];
    w.resize(count);
    for (int g = 0; g < count; g++)
        if (file.upload(name, in / 2, g * out, out, w[g], cmd, opt))
            return -1;
    return 0;
}

int PreviewLayer::load(
    const std::string& dir, int index, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt, int head_slots)
{
    if (index < 0 || index >= 40 || (head_slots != 1 && head_slots != 2 && head_slots != 12))
        return -1;
    const bool moe = index >= 2 && index <= 37;
    int groups = moe ? 1 : 3;
    const std::string model = dir + "/transformer-core.ncnn.bin";
    char section[16];
    snprintf(section, sizeof(section), "layer-%02d", index);
    WeightFile file;
    if (file.open(model, section))
        return -1;
    std::map<std::string, Weights> loaded;
    ncnn::VkCompute cmd(gpu);
    if (load_blob(file, "mhc_norm.weight", 12288 * groups, 1, loaded, cmd, opt)
        || load_blob(file, "mhc_phi_fused_attn", 24, 12288, loaded, cmd, opt)
        || load_blob(file, "mhc_phi_fused_mlp", 24, 12288, loaded, cmd, opt)
        || load_blob(file, "mhc_params_attn", 27, 1, loaded, cmd, opt)
        || load_blob(file, "mhc_params_mlp", 27, 1, loaded, cmd, opt)
        || load_blob(file, "attention.pre_norm.weight", 3072 * groups, 1, loaded, cmd, opt)
        || load_blob(file, "attention.q_norm.weight", 128 * groups, 1, loaded, cmd, opt)
        || load_blob(file, "attention.k_norm.weight", 128 * groups, 1, loaded, cmd, opt)
        || load_blob(file, "attention.sinks", 24, 1, loaded, cmd, opt)
        || load_matrix(file, "attention.linear_qkv.weight", 3072, 9216, groups, loaded, cmd, opt)
        || load_matrix(file, "attention.linear_g.weight", 3072, 24, groups, loaded, cmd, opt)
        || load_matrix(file, "attention.linear_proj.weight", 3072, 3072, groups, loaded, cmd, opt)
        || load_blob(file, "mlp.pre_norm.weight", 9216, 1, loaded, cmd, opt))
        return -1;

    std::vector<ExpertHead> heads;
    if (moe)
    {
        if (load_matrix(file, "mlp.split_linear.weight", 3072, 3072, 1, loaded, cmd, opt)
            || load_matrix(file, "mlp.merge_linear.weight", 3072, 3072, 1, loaded, cmd, opt)
            || load_matrix(file, "mlp.shared_expert_fc1.weight", 3072, 2560, 1, loaded, cmd, opt)
            || load_matrix(file, "mlp.shared_expert_fc2.weight", 1280, 3072, 1, loaded, cmd, opt)
            || load_matrix(file, "mlp.modality_specific_shared_expert_fc1.weight", 3072, 2560, 3, loaded, cmd, opt)
            || load_matrix(file, "mlp.modality_specific_shared_expert_fc2.weight", 1280, 3072, 3, loaded, cmd, opt))
            return -1;
        snprintf(section, sizeof(section), "router-%02d", index);
        if (file.open(model, section) || load_blob(file, "gate", 256, 12 * 256, loaded, cmd, opt)
            || load_blob(file, "bias", 256, 12, loaded, cmd, opt))
            return -1;
        ExpertBank bank;
        if (bank.open(model, index))
            return -1;
        const int group = std::min(128, ExpertBank::max_group_size(gpu));
        if (head_slots == 12)
        {
            heads.resize(12);
            for (int h = 0; h < 12; h++)
                if (bank.upload_head(h, group, gpu, opt, heads[h]))
                    return -1;
        }
    }
    else if (load_matrix(file, "mlp.up_gate_proj.weight", 3072, 16384, 3, loaded, cmd, opt)
        || load_matrix(file, "mlp.down_proj.weight", 8192, 3072, 3, loaded, cmd, opt))
        return -1;
    if (cmd.submit_and_wait())
        return -1;
    weight.swap(loaded);
    routed.swap(heads);
    bank_layer = moe ? index : -1;
    bank_path = moe ? model : std::string();
    slots = head_slots;
    device = gpu;
    return 0;
}

const ncnn::VkMat& PreviewLayer::get(const char* name) const
{
    return weight.find(name)->second[0];
}

int PreviewLayer::project(const char* name, const ncnn::VkMat& x, const PreviewLayout& layout,
    const PreviewKernels& kernels, ncnn::VkCompute& cmd, ncnn::VkMat& y, ncnn::VkAllocator* allocator,
    int row_batch) const
{
    std::vector<ncnn::VkMat> const& matrices = weight.find(name)->second;
    if (matrices.size() == 1)
        return kernels.linear.record(cmd, x, matrices[0], y);
    y.create(matrices[0].h / 2, x.h, 4u, allocator);
    if (y.empty())
        return -100;
    int first = 0;
    for (int g = 0; g < 3; g++)
    {
        int n = layout.modality_rows[g];
        if (!n)
            continue;
        for (int i = 0; i < n;)
        {
            int count = row_batch > 0 ? std::min(n - i, row_batch) : n;
            ncnn::VkMat in(x.w, count, 4u, allocator), out;
            if (in.empty()
                || kernels.ops.rows(cmd, PreviewOps::Copy, x, ncnn::VkMat(), ncnn::VkMat(), first + i, 0, count, in)
                || kernels.linear.record(cmd, in, matrices[g], out)
                || kernels.ops.rows(cmd, PreviewOps::Copy, out, ncnn::VkMat(), ncnn::VkMat(), 0, first + i, count, y))
                return -1;
            i += count;
        }
        first += n;
    }
    return 0;
}

int PreviewLayer::tiled_mlp(const char* up, const char* down, const ncnn::VkMat& input, const PreviewLayout& layout,
    const PreviewKernels& kernels, ncnn::VkCompute& cmd, ncnn::VkMat& output, ncnn::VkAllocator* allocator,
    int batch_rows) const
{
    const Weights& w1 = weight.find(up)->second;
    const Weights& w2 = weight.find(down)->second;
    output.create(w2[0].h / 2, input.h, 4u, allocator);
    if (output.empty() || w1.size() != w2.size() || batch_rows < 1)
        return -1;
    int first = 0;
    for (size_t g = 0; g < w1.size(); g++)
    {
        const int end = first + (w1.size() == 1 ? input.h : layout.modality_rows[g]);
        while (first < end)
        {
            int rows = std::min(end - first, batch_rows);
            ncnn::VkMat x(input.w, rows, 4u, allocator), wide, act(w1[g].h / 4, rows, 4u, allocator), y;
            if (x.empty() || act.empty()
                || kernels.ops.rows(cmd, PreviewOps::Copy, input, ncnn::VkMat(), ncnn::VkMat(), first, 0, rows, x)
                || kernels.linear.record(cmd, x, w1[g], wide)
                || kernels.ops.rows(cmd, PreviewOps::SwiGLU, wide, ncnn::VkMat(), ncnn::VkMat(), 0, 0, rows, act)
                || kernels.linear.record(cmd, act, w2[g], y)
                || kernels.ops.rows(cmd, PreviewOps::Copy, y, ncnn::VkMat(), ncnn::VkMat(), 0, first, rows, output))
                return -1;
            first += rows;
        }
    }
    return first == input.h ? 0 : -1;
}

struct Slot
{
    explicit Slot(const ncnn::VulkanDevice* gpu)
        : weights(gpu)
        , staging(gpu)
    {
        opt.blob_vkallocator = opt.workspace_vkallocator = &weights;
        opt.staging_vkallocator = &staging;
    }
    ncnn::VkBlobAllocator weights;
    ncnn::VkStagingAllocator staging;
    ncnn::Option opt;
    int upload(int head_index, int group, const ncnn::VulkanDevice* device)
    {
        return bank.upload_head(head_index, group, device, opt, head);
    }
    ExpertBank bank;
    ExpertHead head;
};

struct ExpertUpload
{
    Slot* slot;
    int index, group, status;
    const ncnn::VulkanDevice* gpu;
    static void* run(void* arg)
    {
        ExpertUpload* u = static_cast<ExpertUpload*>(arg);
        u->status = u->slot->upload(u->index, u->group, u->gpu);
        return 0;
    }
};
int PreviewLayer::apply_experts(const MoeExperts& experts, ncnn::VkCompute& cmd, const ncnn::VkMat& tokens,
    const ncnn::VkMat& ids, const ncnn::VkMat& probabilities, ncnn::VkMat& output, ExpertWorkspace& workspace,
    int batch_rows) const
{
    if (slots == 12)
    {
        int queued = 0;
        for (int h = 0; h < 12; h++)
            if (predict_expert_head(
                    experts, cmd, routed[h], h, tokens, ids, probabilities, output, workspace, batch_rows, &queued))
                return -1;
        return 0;
    }

    // Each slot owns its transfer allocator and is reused only after its compute fence.
    ScopedPtr<Slot> transfer[2];
    for (int i = 0; i < slots; i++)
    {
        transfer[i].reset(new Slot(device));
        if (transfer[i]->bank.open(bank_path, bank_layer))
            return -1;
    }
    if (cmd.submit_and_wait() || cmd.reset())
        return -1;
    const int group = std::min(128, ExpertBank::max_group_size(device));
    if (transfer[0]->upload(0, group, device))
        return -1;
    for (int h = 0; h < 12; h++)
    {
        const bool prefetch = slots == 2 && h + 1 < 12;
        ExpertUpload upload = { transfer[(h + 1) % slots].get(), h + 1, group, 0, device };
        ScopedPtr<ncnn::Thread> worker;
        if (prefetch)
        {
#if NCNN_THREADS
            worker.reset(new ncnn::Thread(ExpertUpload::run, &upload));
#else
            ExpertUpload::run(&upload);
#endif
        }
        Slot& slot = *transfer[h % slots];
        int result = predict_expert_head(
            experts, cmd, slot.head, h, tokens, ids, probabilities, output, workspace, batch_rows);
        if (!result)
            result = cmd.submit_and_wait();
        if (!result)
            result = cmd.reset();
        if (worker)
            worker->join();
        slot.head = ExpertHead();
        if (result || upload.status)
            return -1;
        if (slots == 1 && h + 1 < 12 && transfer[0]->upload(h + 1, group, device))
            return -1;
    }
    return 0;
}

static int pointwise(const PreviewOps& ops, ncnn::VkCompute& cmd, const PreviewLayout& layout, ncnn::VkAllocator* alloc,
    PreviewOps::Operation op, const ncnn::VkMat& a, const ncnn::VkMat& b, int width, ncnn::VkMat& output)
{
    output.create(width, a.h, 4u, alloc);
    if (output.empty())
        return -100;
    return ops.rows(cmd, op, a, b, layout.permutation, 0, 0, a.h, output);
}

int PreviewLayer::mlp(const char* up, const char* down, const ncnn::VkMat& input, const PreviewLayout& layout,
    const PreviewKernels& kernels, ncnn::VkCompute& cmd, ncnn::VkMat& output, ncnn::VkAllocator* alloc,
    int batch_rows) const
{
    if (batch_rows)
        return tiled_mlp(up, down, input, layout, kernels, cmd, output, alloc, batch_rows);

    ncnn::VkMat wide, activated;
    if (project(up, input, layout, kernels, cmd, wide, alloc)
        || pointwise(kernels.ops, cmd, layout, alloc, PreviewOps::SwiGLU, wide, ncnn::VkMat(), wide.w / 2, activated))
        return -1;
    return project(down, activated, layout, kernels, cmd, output, alloc);
}

int PreviewLayer::record(const PreviewKernels& kernels, ncnn::VkCompute& cmd, const ncnn::VkMat& x,
    const PreviewLayout& layout, ncnn::VkMat& output, ExpertWorkspace& workspace, int batch_rows,
    ncnn::VkAllocator* alloc, bool compact) const
{
    const int video = layout.modality_rows[0], audio = layout.modality_rows[1], rows = x.h;
    if (video < 0 || audio < 0 || layout.modality_rows[2] < 0 || video + audio + layout.modality_rows[2] != rows
        || weight.empty())
        return -1;
    const int projection_batch = compact ? batch_rows : 0;
    ncnn::VkMat residual;
    {
        ncnn::VkMat coeff, pre, norm, prj, gate, q, k, v, attn, gated, branch;
        if (kernels.mhc.record_pre(cmd, x, get("mhc_norm.weight"), get("mhc_phi_fused_attn"), get("mhc_params_attn"),
                video, audio, coeff, pre, alloc)
            || kernels.ops.normalize(cmd, pre, get("attention.pre_norm.weight"), video, audio, norm, alloc)
            || project("attention.linear_g.weight", norm, layout, kernels, cmd, gate, alloc, projection_batch)
            || project("attention.linear_qkv.weight", norm, layout, kernels, cmd, prj, alloc, projection_batch))
            return -1;
        if (compact)
        {
            if (cmd.submit_and_wait() || cmd.reset())
                return -1;
            norm.release();
            pre.release();
        }
        if (kernels.ops.qkv(cmd, prj, get("attention.q_norm.weight"), get("attention.k_norm.weight"), layout.rope,
                layout.permutation, video, audio, q, k, v, alloc)
            || kernels.attention.record(cmd, q, k, v, get("attention.sinks"), layout.conditional_rows, attn, alloc))
            return -1;
        if (compact)
        {
            if (cmd.submit_and_wait() || cmd.reset())
                return -1;
            v.release();
            k.release();
            q.release();
            prj.release();
        }
        if (pointwise(kernels.ops, cmd, layout, alloc, PreviewOps::Gate, attn, gate, attn.w, gated)
            || project("attention.linear_proj.weight", gated, layout, kernels, cmd, branch, alloc, projection_batch)
            || kernels.mhc.record_post(cmd, x, branch, coeff, residual, alloc))
            return -1;
    }
    if (compact && (cmd.submit_and_wait() || cmd.reset()))
        return -1;
    ncnn::VkMat mlp_coeff, mlp_pre, mlp_norm, mlp_out;
    if (kernels.mhc.record_pre(cmd, residual, get("mhc_norm.weight"), get("mhc_phi_fused_mlp"), get("mhc_params_mlp"),
            video, audio, mlp_coeff, mlp_pre, alloc)
        || kernels.ops.normalize(cmd, mlp_pre, get("mlp.pre_norm.weight"), video, audio, mlp_norm, alloc))
        return -1;
    if (bank_layer < 0)
    {
        if (mlp("mlp.up_gate_proj.weight", "mlp.down_proj.weight", mlp_norm, layout, kernels, cmd, mlp_out, alloc,
                projection_batch))
            return -1;
    }
    else
    {
        ncnn::VkMat split, tokens, ids, prob, combined(3072, rows, 4u, alloc), packed, merged, shared, specific, both;
        if (combined.empty() || project("mlp.split_linear.weight", mlp_norm, layout, kernels, cmd, split, alloc)
            || pointwise(kernels.ops, cmd, layout, alloc, PreviewOps::ToFloat, split, ncnn::VkMat(), 3072, tokens)
            || kernels.router.record(cmd, tokens, get("gate"), get("bias"), ids, prob, alloc))
            return -1;
        if (apply_experts(kernels.experts, cmd, tokens, ids, prob, combined, workspace, batch_rows))
            return -1;
        if (compact)
        {
            if (cmd.submit_and_wait() || cmd.reset())
                return -1;
            prob.release();
            ids.release();
            tokens.release();
            split.release();
            mlp_pre.release();
        }
        if (pointwise(kernels.ops, cmd, layout, alloc, PreviewOps::ToBfloat, combined, ncnn::VkMat(), 1536, packed)
            || project("mlp.merge_linear.weight", packed, layout, kernels, cmd, merged, alloc))
            return -1;
        if (compact)
        {
            if (cmd.submit_and_wait() || cmd.reset())
                return -1;
            packed.release();
            combined.release();
        }
        if (mlp("mlp.shared_expert_fc1.weight", "mlp.shared_expert_fc2.weight", mlp_norm, layout, kernels, cmd, shared,
                alloc, projection_batch)
            || mlp("mlp.modality_specific_shared_expert_fc1.weight", "mlp.modality_specific_shared_expert_fc2.weight",
                mlp_norm, layout, kernels, cmd, specific, alloc, projection_batch)
            || pointwise(kernels.ops, cmd, layout, alloc, PreviewOps::Add, shared, specific, 1536, both)
            || pointwise(kernels.ops, cmd, layout, alloc, PreviewOps::Add, merged, both, 1536, mlp_out))
            return -1;
    }
    return kernels.mhc.record_post(cmd, residual, mlp_out, mlp_coeff, output, alloc);
}
}

// SPDX-License-Identifier: Apache-2.0
#include "text_encoder.h"
#include "linear.h"
#include "preview_ops.h"
#include "text_memory.h"
#include "text_ops.h"
#include "weights.h"
#include <inttypes.h>

#include <algorithm>
#include <allocator.h>
#include <cstdio>
#include <cstring>
#include <datareader.h>
#include <layer.h>
#include <net.h>

namespace magi2
{
namespace
{
float round_bfloat16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

int load_matrix(WeightFile& file, const std::string& name, int in, int out, ncnn::VkMat& weight,
    ncnn::VkCompute& upload, const ncnn::Option& opt)
{
    const WeightInfo* info = file.find(name);
    if (!info || info->dimensions != 2 || info->shape[0] != out || info->shape[1] != in || info->element_bytes != 2)
        return -1;
    return file.upload(name, in / 2, 0, out, weight, upload, opt);
}

int load_values(WeightFile& file, const std::string& name, int count, ncnn::VkMat& weight, ncnn::VkCompute& upload,
    const ncnn::Option& opt)
{
    const WeightInfo* info = file.find(name);
    if (!info || info->length != size_t(count) * info->element_bytes)
        return -1;
    ncnn::Mat raw, values;
    if (info->element_bytes == 4)
    {
        // The upstream text encoder converts its FP32 checkpoint parameters to BF16 on load.
        if (file.read(name, count, 0, 1, values))
            return -1;
        for (int i = 0; i < count; i++)
            values[i] = round_bfloat16(values[i]);
    }
    else
    {
        values.create(count);
        if (values.empty() || file.read(name, count / 2, 0, 1, raw))
            return -1;
        const uint16_t* src = (const uint16_t*)raw.data;
        for (int i = 0; i < count; i++)
        {
            uint32_t bits = uint32_t(src[i]) << 16;
            memcpy((float*)values.data + i, &bits, 4);
        }
    }
    upload.record_clone(values, weight, opt);
    return weight.empty() ? -100 : 0;
}
struct TextLayer
{
    ncnn::VkMat pre, post, gate, up, down;
    ncnn::VkMat qkv, a, b, z, conv, log_a, dt, norm, proj;
    ncnn::VkMat query, key, value, qnorm, knorm;
    bool full;

    int load(const std::string& directory, int index, const ncnn::VulkanDevice* gpu, const ncnn::Option& opt)
    {
        char name[32];
        snprintf(name, sizeof(name), "layer-%02d", index);
        WeightFile file;
        if (file.open(directory + "/text_encoder.ncnn.bin", name))
            return -1;
        ncnn::VkCompute cmd(gpu);
        if (load_values(file, "input_layernorm.weight", 5120, pre, cmd, opt)
            || load_values(file, "post_attention_layernorm.weight", 5120, post, cmd, opt)
            || load_matrix(file, "mlp.gate_proj.weight", 5120, 17408, gate, cmd, opt)
            || load_matrix(file, "mlp.up_proj.weight", 5120, 17408, up, cmd, opt)
            || load_matrix(file, "mlp.down_proj.weight", 17408, 5120, down, cmd, opt))
            return -1;
        full = index % 4 == 3;
        if (full)
        {
            if (load_matrix(file, "self_attn.q_proj.weight", 5120, 12288, query, cmd, opt)
                || load_matrix(file, "self_attn.k_proj.weight", 5120, 1024, key, cmd, opt)
                || load_matrix(file, "self_attn.v_proj.weight", 5120, 1024, value, cmd, opt)
                || load_matrix(file, "self_attn.o_proj.weight", 6144, 5120, proj, cmd, opt)
                || load_values(file, "self_attn.q_norm.weight", 256, qnorm, cmd, opt)
                || load_values(file, "self_attn.k_norm.weight", 256, knorm, cmd, opt))
                return -1;
        }
        else
        {
            if (load_matrix(file, "linear_attn.in_proj_qkv.weight", 5120, 10240, qkv, cmd, opt)
                || load_matrix(file, "linear_attn.in_proj_z.weight", 5120, 6144, z, cmd, opt)
                || load_matrix(file, "linear_attn.in_proj_a.weight", 5120, 48, a, cmd, opt)
                || load_matrix(file, "linear_attn.in_proj_b.weight", 5120, 48, b, cmd, opt)
                || load_matrix(file, "linear_attn.out_proj.weight", 6144, 5120, proj, cmd, opt)
                || load_values(file, "linear_attn.conv1d.weight", 40960, conv, cmd, opt)
                || load_values(file, "linear_attn.A_log", 48, log_a, cmd, opt)
                || load_values(file, "linear_attn.dt_bias", 48, dt, cmd, opt)
                || load_values(file, "linear_attn.norm.weight", 128, norm, cmd, opt))
                return -1;
        }
        return cmd.submit_and_wait();
    }

    int forward(const Linear& gemm, const TextOps& ops, const PreviewOps& common, ncnn::VkCompute& cmd,
        ncnn::VkAllocator* alloc, ncnn::VkMat& x) const
    {
        ncnn::VkMat in, q, k, v, mod, av, bv, mixed, out;
        if (common.normalize(cmd, x, pre, 0, 0, in, alloc))
            return -1;
        if (full)
        {
            if (gemm.record(cmd, in, query, q) || gemm.record(cmd, in, key, k) || gemm.record(cmd, in, value, v)
                || ops.attention(cmd, q, k, v, qnorm, knorm, mixed, alloc))
                return -1;
        }
        else
        {
            if (gemm.record(cmd, in, qkv, q) || gemm.record(cmd, in, z, mod) || gemm.record(cmd, in, a, av)
                || gemm.record(cmd, in, b, bv) || ops.delta(cmd, q, av, bv, mod, conv, log_a, dt, norm, mixed, alloc))
                return -1;
        }
        if (gemm.record(cmd, mixed, proj, out))
            return -1;
        ncnn::VkMat residual(x.w, x.h, 4u, alloc), normalized, g, u, activated, branch, next(x.w, x.h, 4u, alloc);
        if (residual.empty() || next.empty()
            || common.rows(cmd, PreviewOps::Add, x, out, ncnn::VkMat(), 0, 0, x.h, residual)
            || common.normalize(cmd, residual, post, 0, 0, normalized, alloc) || gemm.record(cmd, normalized, gate, g)
            || gemm.record(cmd, normalized, up, u) || ops.mlp(cmd, g, u, activated, alloc)
            || gemm.record(cmd, activated, down, branch)
            || common.rows(cmd, PreviewOps::Add, residual, branch, ncnn::VkMat(), 0, 0, x.h, next)
            || cmd.submit_and_wait())
            return -1;
        x = next;
        return cmd.reset();
    }
};

struct TextExecution
{
    const std::string& directory;
    const ncnn::VulkanDevice* gpu;
    const ncnn::Option& upload;
    const Linear& gemm;
    const TextOps& ops;
    const PreviewOps& common;
};

class TextBlock : public ncnn::Layer
{
public:
    explicit TextBlock(const TextExecution& execution)
        : exec(execution)
        , index(-1)
    {
        support_vulkan = true;
    }
    int load_param(const ncnn::ParamDict& pd)
    {
        index = pd.get(0, -1);
        return index >= 0 && index < 62 ? 0 : -1;
    }
    int forward(const std::vector<ncnn::VkMat>& inputs, std::vector<ncnn::VkMat>& outputs, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const
    {
        if (inputs.size() != 2 || outputs.size() != 2)
            return -1;
        TextLayer layer;
        if (layer.load(exec.directory, index, exec.gpu, exec.upload))
            return -1;
        for (int b = 0; b < 2; b++)
        {
            if (inputs[b].dims != 2 || inputs[b].w != 2560 || inputs[b].elempack != 1 || inputs[b].elemsize != 4u)
                return -1;
            outputs[b] = inputs[b];
            if (layer.forward(exec.gemm, exec.ops, exec.common, cmd, opt.blob_vkallocator, outputs[b]))
                return -1;
        }
        return 0;
    }
    int index;

private:
    const TextExecution& exec;
};
ncnn::Layer* create_text_block(void* data)
{
    return new TextBlock(*static_cast<const TextExecution*>(data));
}
int encode_blocks(TextExecution& exec, const ncnn::Option& opt, Array<ncnn::VkMat, 2>& state)
{
    ncnn::Net net;
    net.opt = opt;
    net.opt.use_packing_layout = false;
    net.set_vulkan_device(exec.gpu);
    if (net.register_custom_layer("Magi2DeltaNetBlock", create_text_block, 0, &exec)
        || net.register_custom_layer("Magi2TextAttentionBlock", create_text_block, 0, &exec)
        || net.load_param((exec.directory + "/text_encoder.ncnn.param").c_str()))
        return -1;
    const std::vector<ncnn::Layer*>& layers = net.layers();
    if (layers.size() != 64 || net.blobs().size() != 126)
        return -1;
    for (int i = 0; i < 2; i++)
        if (!layers[i] || layers[i]->type != "Input" || layers[i]->tops.size() != 1 || layers[i]->tops[0] != i)
            return -1;
    for (int i = 0; i < 62; i++)
    {
        const ncnn::Layer* node = layers[i + 2];
        const char* kind = i % 4 == 3 ? "Magi2TextAttentionBlock" : "Magi2DeltaNetBlock";
        if (!node || node->type != kind || node->bottoms.size() != 2 || node->tops.size() != 2
            || node->bottoms[0] != 2 * i || node->bottoms[1] != 2 * i + 1 || node->tops[0] != 2 * i + 2
            || node->tops[1] != 2 * i + 3 || static_cast<const TextBlock*>(node)->index != i)
            return -1;
    }
    ncnn::DataReader empty;
    if (net.load_model(empty))
        return -1;
    ncnn::Extractor ex = net.create_extractor();
    ex.set_blob_vkallocator(opt.blob_vkallocator);
    ex.set_workspace_vkallocator(opt.workspace_vkallocator);
    ex.set_staging_vkallocator(opt.staging_vkallocator);
    for (int b = 0; b < 2; b++)
    {
        if (ex.input(b, state[b]))
            return -1;
        state[b].release();
    }
    ncnn::VkCompute cmd(exec.gpu);
    return ex.extract("positive_out", state[0], cmd) || ex.extract("negative_out", state[1], cmd) ? -1 : 0;
}

int pool_figure(const std::string& text, const std::vector<Token>& ids, const ncnn::Mat& all, ncnn::Mat& figure)
{
    const char marker[] = "<Figure 1>";
    size_t p = text.find(marker);
    if (p == std::string::npos)
        return -1;
    int start = 0;
    for (size_t i = 0; i < p; i++)
        start += (uint8_t(text[i]) & 0xc0) != 0x80;
    int end = start + sizeof(marker) - 1;
    figure.create(5120);
    if (figure.empty())
        return -100;
    figure.fill(0.f);
    int rows = 0;
    for (int i = 0; i < all.h; i++)
    {
        if (ids[i].end <= start || ids[i].begin >= end)
            continue;
        rows++;
        const float* row = all.row(i);
        for (int c = 0; c < 5120; c++)
            ((float*)figure.data)[c] += row[c];
    }
    if (rows)
        for (int c = 0; c < 5120; c++)
            figure[c] = round_bfloat16(figure[c] / rows);
    return 0;
}
}

int encode_text(const std::string& model_dir, const ncnn::VulkanDevice* gpu, uint64_t ram_budget, uint64_t vram_budget,
    const std::string& prompt, const Array<std::vector<Token>, 2>& ids, Array<ncnn::Mat, 2>& embeddings,
    ncnn::Mat* figure)
{
    const std::string directory = model_dir + "/text_encoder";
    ncnn::VkBlobAllocator activations(gpu), weights(gpu);
    ncnn::VkStagingAllocator staging(gpu);
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
    opt.use_bf16_storage = opt.use_bf16_packed = false;
    opt.workspace_vkallocator = opt.blob_vkallocator = &activations;
    opt.staging_vkallocator = &staging;
    ncnn::Option upload_opt = opt;
    upload_opt.workspace_vkallocator = upload_opt.blob_vkallocator = &weights;
    Linear gemm;
    PreviewOps common;
    TextOps ops;
    if (gemm.create(gpu, opt, true) || common.create(gpu, opt) || ops.create(gpu, opt))
        return -1;
    TextMemory memory;
    const Array<int, 2> lengths = { { int(ids[0].size()), int(ids[1].size()) } };
    if (estimate_text_memory(gpu, lengths, 62, memory))
        return -1;
    const uint64_t vram = available_device_memory(gpu);
    if (memory.vram > vram || (vram_budget && memory.vram > vram_budget) || (ram_budget && memory.ram > ram_budget))
    {
        fprintf(stderr, "text encoder requires %" PRIu64 " MiB RAM and %" PRIu64 " MiB VRAM for %zu and %zu tokens\n",
            (uint64_t)((memory.ram + 1048575) >> 20), (uint64_t)((memory.vram + 1048575) >> 20), ids[0].size(),
            ids[1].size());
        return -100;
    }
    Array<ncnn::VkMat, 2> x;
    WeightFile file;
    if (file.open(directory + "/text_encoder.ncnn.bin", "embedding"))
        return -1;
    const WeightInfo* table = file.find("embedding");
    if (!table || table->dimensions != 2 || table->element_bytes != 2 || table->shape[0] < 248070
        || table->shape[1] != 5120)
        return -1;
    for (int branch = 0; branch < 2; branch++)
    {
        ncnn::Mat input(2560, int(ids[branch].size()));
        if (input.empty())
            return -100;
        for (int t = 0; t < input.h; t++)
        {
            ncnn::Mat row;
            if (file.read("embedding", 2560, ids[branch][t].id, 1, row))
                return -1;
            memcpy(input.row(t), row.data, 10240);
        }
        ncnn::VkCompute cmd(gpu);
        cmd.record_clone(input, x[branch], opt);
        if (cmd.submit_and_wait())
            return -1;
    }
    TextExecution execution = { directory, gpu, upload_opt, gemm, ops, common };
    if (encode_blocks(execution, opt, x))
        return -1;
    for (int branch = 0; branch < 2; branch++)
    {
        ncnn::Mat bits;
        ncnn::VkCompute cmd(gpu);
        cmd.record_clone(x[branch], bits, opt);
        if (cmd.submit_and_wait())
            return -1;
        ncnn::Mat values(5120, bits.h);
        if (values.empty())
            return -100;
        const uint16_t* raw = (const uint16_t*)bits.data;
        for (size_t j = 0; j < size_t(values.w) * values.h; j++)
        {
            uint32_t word = uint32_t(raw[j]) << 16;
            memcpy((float*)values.data + j, &word, 4);
        }
        embeddings[branch] = values;
    }
    return figure ? pool_figure(prompt, ids[0], embeddings[0], *figure) : 0;
}
}

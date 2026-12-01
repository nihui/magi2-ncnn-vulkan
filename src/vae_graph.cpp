// SPDX-License-Identifier: Apache-2.0
#include "vae_graph.h"

#include "file_path.h"
#include "parse_number.h"
#include <algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>

namespace magi2
{
int VaeGraph::load(
    const std::string& graph, const std::string& input, const std::string& result, const std::string& flag)
{
    std::ifstream in(native_path(graph).c_str());
    int magic, layers, blobs;
    if (!(in >> magic >> layers >> blobs) || magic != 7767517 || layers < 1 || layers > 1024 || blobs < 1
        || blobs > 4096)
        return -1;
    std::vector<Op> nodes;
    std::vector<int> producers;
    std::map<std::string, int> ids;
    std::string line;
    std::getline(in, line);
    const std::pair<std::string, Kind> pairs[] = { std::make_pair(std::string("Input"), Input),
        std::make_pair(std::string("Split"), Split), std::make_pair(std::string("Padding"), Pad),
        std::make_pair(std::string("Convolution3D"), Conv), std::make_pair(std::string("MagiVideoNorm"), Norm),
        std::make_pair(std::string("BinaryOp"), Add), std::make_pair(std::string("MagiVideoRearrange"), Rearrange),
        std::make_pair(std::string("Convolution"), Conv2), std::make_pair(std::string("Deconvolution"), Deconv),
        std::make_pair(std::string("ConvolutionDepthWise"), Depthwise),
        std::make_pair(std::string("Normalize"), Normalize), std::make_pair(std::string("Swish"), Swish),
        std::make_pair(std::string("MagiImageAttention"), Attention), std::make_pair(std::string("Scale"), Scale),
        std::make_pair(std::string("Snake"), Snake) };
    const std::map<std::string, Kind> kinds(pairs, pairs + sizeof(pairs) / sizeof(pairs[0]));
    for (int i = 0; i < layers; i++)
    {
        if (!std::getline(in, line))
            return -1;
        std::istringstream s(line);
        std::string type, name, key;
        int nb, nt;
        if (!(s >> type >> name >> nb >> nt) || nb < 0 || nb > 2 || nt < 1 || nt > 8 || !kinds.count(type))
            return -1;
        Op op;
        op.kind = kinds.at(type);
        for (int j = 0; j < nb; j++)
        {
            if (!(s >> key) || !ids.count(key))
                return -1;
            op.bottom.push_back(ids[key]);
        }
        for (int j = 0; j < nt; j++)
        {
            if (!(s >> key) || ids.count(key))
                return -1;
            int id = int(producers.size());
            ids[key] = id;
            producers.push_back(i);
            op.top.push_back(id);
        }
        while (s >> key)
        {
            size_t at = key.find('=');
            if (at == std::string::npos)
                return -1;
            int k = 0, v = 0;
            if (!parse_number(key.data(), key.data() + at, k) || k < 0 || k >= 25)
                return -1;
            if (op.kind == Norm || (op.kind == Normalize && k == 2))
                continue;
            if (!parse_number(key.data() + at + 1, key.data() + key.size(), v))
                return -1;
            op.args[k] = v;
            op.present |= 1u << k;
        }
        if ((op.kind == Input && nb != 0) || (op.kind != Input && nb < 1) || (op.kind == Add && nb != 2)
            || (op.kind != Split && nt != 1))
            return -1;
        nodes.push_back(op);
    }
    if (int(producers.size()) != blobs || !ids.count(input) || (!flag.empty() && !ids.count(flag))
        || !ids.count(result))
        return -1;
    ops.swap(nodes);
    producer.swap(producers);
    latent = ids[input];
    marker = flag.empty() ? -1 : ids[flag];
    output = ids[result];
    return 0;
}

}

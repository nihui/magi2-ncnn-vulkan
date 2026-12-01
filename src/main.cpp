// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"

#include "parse_number.h"
#include <cstdio>
#include <cstring>
#include <limits>

namespace
{
void usage()
{
    fprintf(stderr,
        "Usage: magi2-ncnn-vulkan -p prompt -o output [options]\n"
        "  -p prompt        text prompt\n"
        "  -i image         PNG, JPEG or WebP first frame\n"
        "  -o output        output WebM (VP9/Opus) or lossless MKV (VP9/PCM)\n"
        "  -s width,height  output size, 448,256, 896,512 or 1920,1080\n"
        "  -l steps         Preview inference steps (default 100)\n"
        "  -r seed          random seed (default 42)\n"
        "  -g device        Vulkan device index\n"
        "  -m directory     model directory (default models/magi2-preview)\n"
        "  --ram-budget MiB   host memory budget (0 = automatic)\n"
        "  --vram-budget MiB  device memory budget (0 = automatic)\n");
}
int invalid_value(const char* option, const char* value)
{
    fprintf(stderr, "invalid value for %s: %s\n", option, value);
    return 1;
}
}
int main(int argc, char** argv)
{
    magi2::RuntimeConfig config;
    magi2::GenerateRequest p;
    for (int i = 1; i < argc; i++)
    {
        const char* opt = argv[i];
        if (!strcmp(opt, "-h"))
        {
            usage();
            return 0;
        }
        if (++i == argc)
        {
            usage();
            return 1;
        }
        const char *arg = argv[i], *end = arg + strlen(arg);
        if (!strcmp(opt, "-p"))
            p.prompt = arg;
        else if (!strcmp(opt, "-i"))
            p.first_frame = arg;
        else if (!strcmp(opt, "-o"))
            p.output = arg;
        else if (!strcmp(opt, "-m"))
            config.model_dir = arg;
        else if (!strcmp(opt, "--ram-budget") || !strcmp(opt, "--vram-budget"))
        {
            uint64_t mib = 0;
            if (!magi2::parse_number(arg, end, mib) || mib > (std::numeric_limits<uint64_t>::max() >> 20))
                return invalid_value(opt, arg);
            (!strcmp(opt, "--ram-budget") ? config.ram_budget : config.vram_budget) = mib << 20;
        }
        else if (!strcmp(opt, "-s"))
        {
            const char* sep = strchr(arg, ',');
            if (!sep || !magi2::parse_number(arg, sep, p.width) || !magi2::parse_number(sep + 1, end, p.height))
                return invalid_value(opt, arg);
        }
        else if (!strcmp(opt, "-r"))
        {
            if (!magi2::parse_number(arg, end, p.seed))
                return invalid_value(opt, arg);
        }
        else if (!strcmp(opt, "-g"))
        {
            if (!magi2::parse_number(arg, end, config.gpu_index) || config.gpu_index < 0)
                return invalid_value(opt, arg);
        }
        else if (!strcmp(opt, "-l"))
        {
            if (!magi2::parse_number(arg, end, p.steps) || p.steps < 1 || p.steps > 1000)
                return invalid_value(opt, arg);
        }
        else
        {
            usage();
            return 1;
        }
    }
    if (p.prompt.empty() || p.output.empty())
    {
        usage();
        return 1;
    }
    return magi2::generate(config, p) ? 1 : 0;
}

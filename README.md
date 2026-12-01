# MAGI-2 Preview ncnn Vulkan

ncnn implementation of MAGI-2 Preview for generating a 10-second video and its stereo soundtrack from an English prompt or a prompt and a first frame. [MAGI-2 Preview](https://github.com/SandAI-org/MAGI-2-preview) · [ncnn](https://github.com/Tencent/ncnn)

## Features

- Run the text encoder, diffusion transformers and autoencoders on a Vulkan GPU.
- Generate audio and video together with Preview. The optional 1080p Refiner improves the video and preserves the Preview soundtrack.
- Stream mixture-of-experts weights and tile the video decoder to fit the specified RAM and VRAM budgets.
- Write WebM with VP9 and Opus, or lossless MKV with VP9 RGB and 44.1 kHz stereo PCM. The executable includes the media codecs.

## Getting started

Place the converted weights under `models/`. [Download the ncnn model](https://huggingface.co/nihui-szyl/magi2-ncnn)

```sh
hf download nihui-szyl/magi2-ncnn --include 'magi2-preview/*' --local-dir models
```

Run the commands from the directory containing `models/`, or use `-m` to point directly to the `magi2-preview/` model directory. On Linux and macOS, prefix the program name with `./` when running it from the current directory.

```text
models/
    magi2-preview/
        processor/
            added_tokens.txt
            merges.txt
            negative.txt
            vocab.txt
        text_encoder/
        transformer/
        vae/
        audio_vae/
        refiner/
```

Each graph has a matching `.ncnn.param` and `.ncnn.bin`. The shared `processor/` directory holds the tokenizer vocabulary, merge rules, added tokens and default negative prompt. Preview reads individual layers and routed experts directly from `transformer/transformer-core.ncnn.bin`.

Choose the files for the output you want. The model package includes SHA-256 lists for each selection.

| Output | Files | Disk space |
|---|---|---:|
| Text to video, 448×256 or 896×512 | `processor/`, `text_encoder/`, `transformer/`, `audio_vae/` and the `vae/decoder.ncnn.*` pair | 259.3 GiB |
| Image to video, 448×256 or 896×512 | Add `vae/encoder.ncnn.param` and `vae/encoder.ncnn.bin` | 259.5 GiB |
| Text to video, 1920×1080 | Text-to-video Preview files and `refiner/` | 271.8 GiB |
| Image to video, 1920×1080 | All model and processor files | 272.0 GiB |

## Usage

| Output size | Video frames | Frame rate | Default sampling |
|---|---:|---:|---|
| 448×256 or 896×512 | 125 | 12.5 fps | 100 Preview steps |
| 1920×1080 | 249 | 25 fps | 100 Preview steps at 896×512 and 5 Refiner steps |

### Example commands

Generate a 10-second video and stereo soundtrack from a text prompt.

```sh
magi2-ncnn-vulkan -p "A single unbroken shot of a drummer in a quiet rehearsal room. She strikes a brass cymbal once with a wooden drumstick. We see the stick make contact as the bright metallic crash rings out, then fades into quiet room tone." -s 448,256 -r 42 -o cymbal.mkv
```

Use a PNG, JPEG or WebP image with `-i` to guide the first frame. The reader applies the image’s EXIF orientation before resizing it. Supply your own reference image as `input.png`.

```sh
magi2-ncnn-vulkan -i input.png -p 'The small robot turns toward the camera, lifts one hand, and says "Hello!" in a cheerful voice. The camera stays still, with soft room ambience behind the voice.' -s 448,256 -r 42 -o robot.webm
```

Use `-s 896,512` for a larger Preview or `-s 1920,1080` to apply the five-step Refiner. The `-l` option changes the Preview step count.

### Command-line options

```text
Usage: magi2-ncnn-vulkan -p prompt -o output [options]
  -p prompt        text prompt
  -i image         PNG, JPEG or WebP first frame
  -o output        output WebM (VP9/Opus) or lossless MKV (VP9/PCM)
  -s width,height  output size, 448,256, 896,512 or 1920,1080
  -l steps         Preview inference steps (default 100)
  -r seed          random seed (default 42)
  -g device        Vulkan device index
  -m directory     model directory (default models/magi2-preview)
  --ram-budget MiB   host memory budget (0 = automatic)
  --vram-budget MiB  device memory budget (0 = automatic)
```

### Memory requirements

`--ram-budget` and `--vram-budget` set limits in MiB. The defaults use available host and device memory. While streaming expert weights, the operating system can use additional RAM for its file cache and reclaim those pages under memory pressure. The program selects how many expert weights to keep on the GPU, how many rows to process together, how to run the two guidance branches, and how to tile the video decoder.

With no resident expert layers, Preview reads about 212 GiB of weights per step when it processes the two guidance branches together. When it processes the branches separately and streams the expert heads, that rises to about 415 GiB per step. Pages already in the file cache can satisfy part of these reads.

These **estimated budgets** use the example prompts, image and 100 Preview steps on a discrete Vulkan GPU. Each row uses the smallest VRAM budget that fits within 14 GiB of host memory, followed by the smallest RAM budget at that VRAM setting. Allow additional physical memory for the driver and other applications.

| Output resolution | Input | Video frames | RAM budget (MiB) | VRAM budget (MiB) |
|---|---|---:|---:|---:|
| 448×256 | Text | 125 | 1,756 | 3,608 |
| 448×256 | Image + text | 125 | 1,758 | 3,718 |
| 896×512 | Text | 125 | 1,817 | 9,304 |
| 896×512 | Image + text | 125 | 1,821 | 9,682 |
| 1920×1080 | Text | 249 | 9,471 | 9,304 |
| 1920×1080 | Image + text | 249 | 9,471 | 9,682 |

At 1080p the Refiner keeps residuals in host memory at these VRAM budgets. The Preview transformer determines the VRAM requirement. The video decoder can process tiles. Prompt length, reference image dimensions and device allocation limits affect the plan.

### Performance with a 10 GiB VRAM budget

Both GPUs generated the 448×256 text-to-video example with seed 42, 125 frames and 100 Preview steps. Each run used a 14 GiB RAM limit with swap disabled and a 10 GiB VRAM budget. The step average covers steps 2–100 and includes both guidance passes.

| GPU | Second step (s) | Average step (s) | Total (min) |
|---|---:|---:|---:|
| Radeon RX 9060 XT | 210.83 | 212.04 | 354.2 |
| GeForce RTX 3060 | 220.68 | 221.79 | 370.5 |

The GeForce measurement includes storage contention from a concurrent job.

## Build from Source

Initialize the dependencies, then build and install with CMake.

```sh
git submodule update --init --recursive
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_BINDIR=.
cmake --build build --config Release --parallel
cmake --install build --config Release --prefix install
```

The application uses C++03. Building the bundled dependencies requires a compiler with C++14 support for glslang. To build against precompiled dependencies, pass `-DUSE_SYSTEM_NCNN=ON` and `-DMAGI2_MEDIA_PREFIX=/path/to/static-codecs`.

The bundled build includes ncnn, the image decoders and the audio and video codecs. The tokenizer uses built-in Unicode 18.0 tables, and audio resampling uses a built-in real FFT. C++ RTTI and exceptions are disabled by default. Use `-DUSE_SYSTEM_NCNN=ON` to link an installed Vulkan-enabled ncnn.

## License

The project source is licensed under Apache-2.0. The executable package includes the third-party license notices. [Project license](LICENSE)

The model package includes component licenses and source information. The stereo decoder is derived from Stable Audio Open 1.0. **Powered by Stability AI.** [MAGI-2 Preview model](https://huggingface.co/sand-ai/MAGI-2-preview) · [Stable Audio Open license](https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/main/LICENSE.md)

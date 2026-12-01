// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "vpx_video.h"

// libwebm 1.0.0.31 and later spell three integral class constants with constexpr.
#if __cplusplus < 201103L && !defined(_MSVC_LANG)
#define constexpr const
#include <mkvmuxer/mkvmuxer.h>
#undef constexpr
#else
#include <mkvmuxer/mkvmuxer.h>
#endif
#include <opus/opus.h>

#include "array.h"
#include "file_path.h"
#include "scoped_ptr.h"
#include <fstream>
#include <vector>

namespace magi2
{
class WebmVideoWriter
{
public:
    WebmVideoWriter()
        : opus_(0)
        , video_track_(0)
        , audio_track_(0)
        , audio_pos_(0)
        , fps_divisor_(0)
        , opus_delay_(0)
        , rate_(0)
        , frames_(0)
        , written_(0)
        , lossless_(false)
    {
    }

    ~WebmVideoWriter();

    int open(const std::string& path, bool lossless, int width, int height, int frames, int fps_divisor);
    int set_audio(const Array<ncnn::Mat, 2>& audio);
    int write_video(const ncnn::Mat& rgb);
    int finish();

private:
    class OutputFile : public mkvmuxer::IMkvWriter
    {
    public:
        OutputFile()
            : position(0)
        {
        }

        mkvmuxer::int32 Write(const void* data, mkvmuxer::uint32 size);
        mkvmuxer::int64 Position() const;
        mkvmuxer::int32 Position(mkvmuxer::int64 offset);
        bool Seekable() const
        {
            return true;
        }
        void ElementStartNotify(mkvmuxer::uint64, mkvmuxer::int64) { }

        std::ofstream stream;
        mkvmuxer::int64 position;
    };

    static int write_packet(void*, const uint8_t*, size_t, bool);
    int open_audio(mkvmuxer::AudioTrack& track);
    int write_pcm(size_t length);
    int write_opus(size_t length);
    int write_audio(uint64_t stop);

    std::string path_;
    std::string temporary_;
    OutputFile file_;
    mkvmuxer::Segment mux_;
    VpxVideoEncoder encoder_;
    OpusEncoder* opus_;
    Array<ncnn::Mat, 2> audio_;
    uint64_t video_track_;
    uint64_t audio_track_;
    size_t audio_pos_;
    int fps_divisor_;
    int opus_delay_;
    int rate_;
    int frames_;
    int written_;
    bool lossless_;
};
}

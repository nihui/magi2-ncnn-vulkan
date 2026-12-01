// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>

#include "array.h"
#include "scoped_ptr.h"
#include <stdint.h>
#include <string>
#include <vector>

namespace magi2
{
enum VideoFormat
{
    VideoUnknown,
    VideoWebM,
    VideoMatroska
};

enum VideoStatus
{
    VideoOk = 0,
    VideoUnsupportedFormat = -1,
    VideoInvalidDimensions = -2,
    VideoInvalidAudio = -3,
    VideoInvalidFrame = -4,
    VideoClosed = -5,
    VideoIncomplete = -6,
    VideoAllocationFailed = -7,
    VideoFileError = -8,
    VideoEncodingFailed = -9,
    VideoAudioEncodingFailed = -10,
    VideoMuxingFailed = -11
};

VideoFormat video_output_format(const std::string& path);
const char* video_error_message(int status);
int media_memory(int width, int height, VideoFormat format, uint64_t& setup, uint64_t& frames);

class WebmVideoWriter;

class MediaWriter
{
public:
    MediaWriter();
    ~MediaWriter();

    int open(const std::string& path, int width, int height, int frames, int fps_divisor);
    int set_audio(const Array<ncnn::Mat, 2>& audio);
    int write_video(const ncnn::Mat& rgb);
    int finish();

private:
    ScopedPtr<WebmVideoWriter> writer_;
};
}

// SPDX-License-Identifier: Apache-2.0
#include "video_io.h"
#include "webm_video.h"
#include <cctype>

namespace magi2
{
VideoFormat video_output_format(const std::string& path)
{
    const size_t dot = path.find_last_of('.');
#ifdef _WIN32
    const size_t sep = path.find_last_of("/\\");
#else
    const size_t sep = path.rfind('/');
#endif
    const size_t first = sep == std::string::npos ? 0 : sep + 1;
    std::string ext = (dot == std::string::npos || dot <= first) ? std::string() : path.substr(dot);

    for (size_t c_index = 0; c_index < ext.size(); ++c_index)
    {
        char& c = ext[c_index];
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    if (ext == ".webm")
        return VideoWebM;
    if (ext == ".mkv")
        return VideoMatroska;
    return VideoUnknown;
}

const char* video_error_message(int status)
{
    switch (status)
    {
    case VideoOk:
        return "success";
    case VideoUnsupportedFormat:
        return "output must end in .webm for lossy or .mkv for lossless video";
    case VideoInvalidDimensions:
        return "invalid video output dimensions or frame count";
    case VideoInvalidAudio:
        return "expected a finite stereo FP32 waveform";
    case VideoInvalidFrame:
        return "unexpected RGB frame size or count";
    case VideoClosed:
        return "video output is closed";
    case VideoIncomplete:
        return "incomplete video from VAE";
    case VideoAllocationFailed:
        return "cannot allocate video output buffers";
    case VideoFileError:
        return "cannot create, write or publish the video file";
    case VideoEncodingFailed:
        return "VP9 encoding failed";
    case VideoAudioEncodingFailed:
        return "Opus encoding failed";
    case VideoMuxingFailed:
        return "cannot write the video container";
    default:
        return "video output failed";
    }
}

MediaWriter::MediaWriter() { }
MediaWriter::~MediaWriter() { }

int MediaWriter::open(const std::string& path, int width, int height, int frames, int fps_divisor)
{
    const VideoFormat format = video_output_format(path);
    if (format == VideoUnknown)
        return VideoUnsupportedFormat;
    ScopedPtr<WebmVideoWriter> writer(new (std::nothrow) WebmVideoWriter);
    if (!writer)
        return VideoAllocationFailed;
    const int status = writer->open(path, format == VideoMatroska, width, height, frames, fps_divisor);
    if (status == VideoOk)
        writer_.reset(writer.release());
    return status;
}

int MediaWriter::set_audio(const Array<ncnn::Mat, 2>& audio)
{
    return writer_ ? writer_->set_audio(audio) : VideoClosed;
}

int MediaWriter::write_video(const ncnn::Mat& rgb)
{
    if (!writer_)
        return VideoClosed;
    const int status = writer_->write_video(rgb);
    if (status != VideoOk && status != VideoInvalidFrame)
        writer_.reset();
    return status;
}

int MediaWriter::finish()
{
    if (!writer_)
        return VideoClosed;
    const int status = writer_->finish();
    if (status != VideoIncomplete)
        writer_.reset();
    return status;
}
}

// SPDX-License-Identifier: Apache-2.0
#include "webm_video.h"
#include "math_utils.h"
#include "resample.h"
#include <inttypes.h>

#include "timer.h"
#include <algorithm>
#include <cstring>
#include <limits>

namespace magi2
{
namespace
{
const int kAudioSampleRate = 44100;
const int kOpusRate = 48000;
const int64_t kNanoseconds = 1000000000;
uint64_t media_ns(uint64_t index, int rate)
{
    return index / rate * kNanoseconds + index % rate * kNanoseconds / rate;
}
void write_le(uint8_t* bytes, uint32_t v, int count)
{
    for (int i = 0; i < count; i++)
        bytes[i] = uint8_t(v >> (i * 8));
}
}
int media_memory(int width, int height, VideoFormat format, uint64_t& setup, uint64_t& frames)
{
    // Peak live libvpx allocations measured over 125 or 249 frames with the shipped
    // four-thread VP9 configuration, including keyframes and the encoder image.
    struct Profile
    {
        int w, h;
        uint64_t webm, mkv;
    };
    const Profile profiles[]
        = { { 448, 256, 19567204, 26718820 }, { 896, 512, 52887448, 70124936 }, { 1920, 1080, 190761740, 247127828 } };
    const Profile* profile = profiles;
    const Profile* end = profiles + sizeof(profiles) / sizeof(profiles[0]);
    while (profile != end && (profile->w != width || profile->h != height))
        ++profile;
    if (format == VideoUnknown || profile == end)
        return -1;
    const bool lossless = format == VideoMatroska;
    const uint64_t opus = lossless ? 0 : opus_encoder_get_size(2);
    const uint64_t codec = (lossless ? profile->mkv : profile->webm) + opus;
    const int samples = lossless ? 441000 : 480000;
    const uint64_t audio = uint64_t(samples) * 2 * 4;
    setup = codec + audio + 441000 * 2 * 4 + (lossless ? 0 : resample_workspace(441000, samples));
    const uint64_t pixels = uint64_t(width) * height;
    // One VP9 packet copied by the muxer. Audio is interleaved before the next video frame.
    const uint64_t packet = std::max<uint64_t>(8192, pixels * (lossless ? 6 : 3));
    const uint64_t audio_packets = 5 * uint64_t(lossless ? 44100 / 50 * 8 : 4000);
    uint64_t rgb = pixels * 3;
    // Both packed RGB frames are live during the 1088 to 1080 bilinear resize.
    if (height == 1080)
        rgb += uint64_t(width) * 1088 * 3;
    frames = codec + audio + rgb + packet + audio_packets;
    return 0;
}

mkvmuxer::int32 WebmVideoWriter::OutputFile::Write(const void* data, mkvmuxer::uint32 size)
{
    stream.write(static_cast<const char*>(data), size);
    position += stream ? size : 0;
    return stream ? 0 : -1;
}

mkvmuxer::int64 WebmVideoWriter::OutputFile::Position() const
{
    return stream ? position : -1;
}

mkvmuxer::int32 WebmVideoWriter::OutputFile::Position(mkvmuxer::int64 offset)
{
    stream.seekp(offset);
    if (stream)
        position = offset;
    return stream ? 0 : -1;
}

WebmVideoWriter::~WebmVideoWriter()
{
    if (opus_)
        opus_encoder_destroy(opus_);
    if (file_.stream.is_open())
        file_.stream.close();
    if (!temporary_.empty())
    {

        remove_path(temporary_ + "/video", false);
        remove_path(temporary_, true);
    }
}

int WebmVideoWriter::open(const std::string& path, bool lossless, int width, int height, int frames, int fps_divisor)
{
    if (width <= 0 || height <= 0 || width % 2 || height % 2 || frames <= 0 || (fps_divisor != 1 && fps_divisor != 2))
        return VideoInvalidDimensions;
    path_ = path;
    lossless_ = lossless;
    frames_ = frames;
    fps_divisor_ = fps_divisor;
    rate_ = lossless ? kAudioSampleRate : kOpusRate;

    if (!make_directories(parent_path(path_)))
        return VideoFileError;
    const uint64_t nonce = static_cast<uint64_t>(monotonic_ms() * 1000.);
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        char suffix[64];
        snprintf(suffix, sizeof(suffix), ".tmp.%" PRIu64 ".%d", (uint64_t)nonce, attempt);
        const std::string directory = path_ + suffix;
        if (make_directory(directory))
        {
            temporary_ = directory;
            break;
        }
    }
    if (temporary_.empty())
        return VideoFileError;
    file_.stream.open(native_path(temporary_ + "/video").c_str(), std::ios::binary | std::ios::trunc);
    if (!file_.stream)
        return VideoFileError;

    const int status = encoder_.open(width, height, lossless_, fps_divisor_);
    if (status != VideoOk)
        return status;
    if (!mux_.Init(&file_))
        return VideoMuxingFailed;
    mux_.set_mode(mkvmuxer::Segment::kFile);
    mux_.OutputCues(true);
    const unsigned int scale = lossless_ ? 125000u : 1000000u;
    mux_.GetSegmentInfo()->set_timecode_scale(scale);
    mux_.GetSegmentInfo()->set_writing_app("magi2-ncnn-vulkan");
    video_track_ = mux_.AddVideoTrack(width, height, 0);
    audio_track_ = mux_.AddAudioTrack(rate_, 2, 0);
    if (!video_track_ || !audio_track_)
        return VideoMuxingFailed;
    mux_.GetTrackByNumber(video_track_)->set_codec_id("V_VP9");
    mux_.GetTrackByNumber(video_track_)->set_default_duration(media_ns(fps_divisor_, 25));
    mkvmuxer::AudioTrack& track = *static_cast<mkvmuxer::AudioTrack*>(mux_.GetTrackByNumber(audio_track_));
    return open_audio(track);
}

int WebmVideoWriter::open_audio(mkvmuxer::AudioTrack& track)
{
    if (lossless_)
    {
        track.set_codec_id("A_PCM/FLOAT/IEEE");
        track.set_bit_depth(32);
        return VideoOk;
    }

    int result = 0;
    opus_ = opus_encoder_create(kOpusRate, 2, OPUS_APPLICATION_AUDIO, &result);
    if (result != OPUS_OK || !opus_)
        return VideoAudioEncodingFailed;
    if (opus_encoder_ctl(opus_, OPUS_SET_BITRATE(128000)) != OPUS_OK
        || opus_encoder_ctl(opus_, OPUS_GET_LOOKAHEAD(&opus_delay_)) != OPUS_OK)
        return VideoAudioEncodingFailed;
    uint8_t head[19] = { 'O', 'p', 'u', 's', 'H', 'e', 'a', 'd', 1, 2 };
    write_le(head + 10, opus_delay_, 2);
    write_le(head + 12, kOpusRate, 4);
    track.set_codec_id("A_OPUS");
    if (!track.SetCodecPrivate(head, sizeof(head)))
        return VideoMuxingFailed;
    track.set_codec_delay(media_ns(opus_delay_, kOpusRate));
    track.set_seek_pre_roll(80000000);
    return VideoOk;
}

int WebmVideoWriter::set_audio(const Array<ncnn::Mat, 2>& pcm)
{
    if (!audio_[0].empty() || written_ != 0 || pcm[0].w != pcm[1].w)
        return VideoInvalidAudio;
    Array<ncnn::Mat, 2> collected;
    for (int c = 0; c < 2; c++)
    {
        const ncnn::Mat& channel = pcm[c];
        if (channel.empty() || channel.dims != 1 || channel.elemsize != 4u || channel.elempack != 1)
            return VideoInvalidAudio;
        const float* begin = channel;
        for (int i = 0; i < channel.w; i++)
            if (!finite_value(begin[i]))
                return VideoInvalidAudio;
        if (lossless_)
            collected[c] = channel.clone();
        else
        {
            const int64_t size = int64_t(channel.w) * kOpusRate / kAudioSampleRate;
            if (size <= 0 || size > std::numeric_limits<int>::max() || resample_audio(channel, int(size), collected[c]))
                return VideoInvalidAudio;
        }
        if (collected[c].empty())
            return VideoAllocationFailed;
    }
    audio_ = collected;
    const uint64_t duration = std::max(media_ns(uint64_t(frames_) * fps_divisor_, 25), media_ns(audio_[0].w, rate_));
    mux_.set_duration(double(duration) / mux_.GetSegmentInfo()->timecode_scale());
    return VideoOk;
}

int WebmVideoWriter::write_pcm(size_t length)
{
    unsigned long const count = std::min<size_t>(rate_ / 50, length - audio_pos_);
    Array<uint8_t, kAudioSampleRate / 50 * 8> packet;
    for (size_t i = 0; i < count; i++)
        for (int c = 0; c < 2; c++)
        {
            uint32_t bits;
            std::memcpy(&bits, &audio_[c][audio_pos_ + i], sizeof(bits));
            write_le(packet.data() + i * 8 + c * 4, bits, 4);
        }
    if (!mux_.AddFrame(packet.data(), count * 8, audio_track_, media_ns(audio_pos_, rate_), true))
        return VideoMuxingFailed;
    audio_pos_ += count;
    return VideoOk;
}

int WebmVideoWriter::write_opus(size_t length)
{
    const int samples_per_packet = kOpusRate / 50;
    Array<float, samples_per_packet * 2> pcm = { { 0 } };
    for (size_t i = 0; i < samples_per_packet && audio_pos_ + i < static_cast<size_t>(audio_[0].w); i++)
        for (int c = 0; c < 2; c++)
            pcm[i * 2 + c] = audio_[c][audio_pos_ + i];
    Array<uint8_t, 4000> packet;
    const int bytes = opus_encode_float(opus_, pcm.data(), samples_per_packet, packet.data(), packet.size());
    if (bytes <= 0)
        return VideoAudioEncodingFailed;
    const uint64_t timestamp = media_ns(audio_pos_, rate_);
    audio_pos_ += samples_per_packet;
    const bool saved = audio_pos_ > length ? mux_.AddFrameWithDiscardPadding(packet.data(), bytes,
                                                 media_ns(audio_pos_ - length, rate_), audio_track_, timestamp, true)
                                           : mux_.AddFrame(packet.data(), bytes, audio_track_, timestamp, true);
    return saved ? VideoOk : VideoMuxingFailed;
}

int WebmVideoWriter::write_audio(uint64_t stop)
{
    const size_t end = static_cast<size_t>(audio_[0].w);
    const size_t length = end + opus_delay_;
    while (audio_pos_ < length && media_ns(audio_pos_, rate_) < stop)
    {
        const int status = lossless_ ? write_pcm(length) : write_opus(length);
        if (status != VideoOk)
            return status;
    }
    return VideoOk;
}

int WebmVideoWriter::write_packet(void* context, const uint8_t* bytes, size_t size, bool key)
{
    WebmVideoWriter& writer = *static_cast<WebmVideoWriter*>(context);
    return writer.mux_.AddFrame(
               bytes, size, writer.video_track_, media_ns(uint64_t(writer.written_) * writer.fps_divisor_, 25), key)
        ? VideoOk
        : VideoMuxingFailed;
}
int WebmVideoWriter::write_video(const ncnn::Mat& rgb)
{
    if (written_ >= frames_ || audio_[0].empty())
        return VideoInvalidFrame;
    const int status = encoder_.encode(rgb, written_, this, write_packet);
    if (status != VideoOk)
        return status;
    return write_audio(media_ns(uint64_t(++written_) * fps_divisor_, 25));
}

int WebmVideoWriter::finish()
{
    if (written_ != frames_)
        return VideoIncomplete;
    const int status = write_audio(std::numeric_limits<uint64_t>::max());
    if (status != VideoOk)
        return status;
    if (!mux_.Finalize())
        return VideoMuxingFailed;
    file_.stream.close();
    if (!file_.stream)
        return VideoFileError;
    return !move_file(temporary_ + "/video", path_) ? VideoFileError : VideoOk;
}
}

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace light_asr {

struct EngineSpec {
    int n_mels = 80;
    int chunk_frames_in = 27;     // 3 left_overlap + 16 stride + 8 lookahead
    int stride_frames_out = 4;    // 4 frames @ 25Hz (160ms)
    int vocab_size = 256;
    int state_channels = 2624;
    int state_width = 25;
};

class INpuEngine {
public:
    virtual ~INpuEngine() = default;
    virtual bool init(const std::string& model_path) = 0;
    virtual void reset_state() = 0;

    // Run 1 streaming chunk: mel_chunk [80 * 27] -> logits_out [4 * vocab_size] (time-major [T, V]).
    // Internally manages Ping-Pong state_A / state_B with zero memcpy between chunks.
    virtual bool run_chunk(const float* mel_chunk, std::vector<float>& logits_out) = 0;
    virtual const EngineSpec& spec() const = 0;
};

std::unique_ptr<INpuEngine> create_npu_engine(const EngineSpec& spec = EngineSpec());

}  // namespace light_asr

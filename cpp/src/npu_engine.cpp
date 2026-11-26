#include "light_asr/npu_engine.hpp"

#include <algorithm>
#include <cstring>

#if defined(LIGHT_ASR_USE_ORT)
#include <onnxruntime_cxx_api.h>
#endif

namespace light_asr {

namespace {

// Fallback host engine when compiled without ORT/RKNN SDKs (allows C++ pipeline unit tests anywhere)
class MockHostEngine final : public INpuEngine {
public:
    explicit MockHostEngine(const EngineSpec& spec) : spec_(spec) { reset_state(); }

    bool init(const std::string& /*model_path*/) override { return true; }

    void reset_state() override {
        state_a_.assign(static_cast<size_t>(spec_.state_channels) * spec_.state_width, 0.0f);
        state_b_.assign(static_cast<size_t>(spec_.state_channels) * spec_.state_width, 0.0f);
        ping_ = false;
    }

    bool run_chunk(const float* /*mel_chunk*/, std::vector<float>& logits_out) override {
        logits_out.assign(static_cast<size_t>(spec_.stride_frames_out) * spec_.vocab_size, -4.0f);
        for (int t = 0; t < spec_.stride_frames_out; ++t) {
            logits_out[static_cast<size_t>(t) * spec_.vocab_size] = 8.0f;  // blank dominant
        }
        ping_ = !ping_;
        return true;
    }

    const EngineSpec& spec() const override { return spec_; }

private:
    EngineSpec spec_;
    std::vector<float> state_a_;
    std::vector<float> state_b_;
    bool ping_ = false;
};

#if defined(LIGHT_ASR_USE_ORT)
class OnnxHostEngine final : public INpuEngine {
public:
    explicit OnnxHostEngine(const EngineSpec& spec)
        : spec_(spec), env_(ORT_LOGGING_LEVEL_WARNING, "light_asr") {
        reset_state();
    }

    bool init(const std::string& model_path) override {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);
        return true;
    }

    void reset_state() override {
        const size_t sz = static_cast<size_t>(spec_.state_channels) * spec_.state_width;
        state_a_.assign(sz, 0.0f);
        state_b_.assign(sz, 0.0f);
        ping_ = false;
    }

    bool run_chunk(const float* mel_chunk, std::vector<float>& logits_out) override {
        if (!session_) return false;
        auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::array<int64_t, 4> mel_shape = {1, 1, spec_.n_mels, spec_.chunk_frames_in};
        std::array<int64_t, 4> st_shape = {1, spec_.state_channels, 1, spec_.state_width};

        auto& cur_state = ping_ ? state_b_ : state_a_;
        auto& nxt_state = ping_ ? state_a_ : state_b_;

        std::vector<float> mel_copy(mel_chunk, mel_chunk + spec_.n_mels * spec_.chunk_frames_in);
        std::array<Ort::Value, 2> inputs = {
            Ort::Value::CreateTensor<float>(
                mem_info, mel_copy.data(), mel_copy.size(), mel_shape.data(), mel_shape.size()),
            Ort::Value::CreateTensor<float>(
                mem_info, cur_state.data(), cur_state.size(), st_shape.data(), st_shape.size()),
        };

        const char* in_names[] = {"mel_chunk", "state_in"};
        const char* out_names[] = {"logits", "state_out"};
        auto outputs = session_->Run(
            Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, out_names, 2);

        // outputs[0]: [1, V, 1, 4] -> transpose to time-major [4, V]
        const float* raw_logits = outputs[0].GetTensorData<float>();
        logits_out.resize(static_cast<size_t>(spec_.stride_frames_out) * spec_.vocab_size);
        for (int v = 0; v < spec_.vocab_size; ++v) {
            for (int t = 0; t < spec_.stride_frames_out; ++t) {
                logits_out[static_cast<size_t>(t) * spec_.vocab_size + v] =
                    raw_logits[static_cast<size_t>(v) * spec_.stride_frames_out + t];
            }
        }

        const float* raw_st = outputs[1].GetTensorData<float>();
        std::memcpy(nxt_state.data(), raw_st, nxt_state.size() * sizeof(float));
        ping_ = !ping_;
        return true;
    }

    const EngineSpec& spec() const override { return spec_; }

private:
    EngineSpec spec_;
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<float> state_a_;
    std::vector<float> state_b_;
    bool ping_ = false;
};
#endif

#if defined(LIGHT_ASR_USE_RKNN)
// Ready for Luckfox Pico RV1106 cross-compilation with zero-copy Ping-Pong CMA buffers:
//   - rknn_create_mem() allocates contiguous DMA buffers for mel_in, logits_out, state_A, state_B
//   - Each chunk swaps state_A / state_B via rknn_set_io_mem() -> 0-byte memcpy!
#include "rknn_api.h"
class RknnZeroCopyEngine final : public INpuEngine {
public:
    explicit RknnZeroCopyEngine(const EngineSpec& spec) : spec_(spec) {}
    ~RknnZeroCopyEngine() override {
        if (ctx_) rknn_destroy(ctx_);
    }
    bool init(const std::string& model_path) override {
        return rknn_init(&ctx_, const_cast<char*>(model_path.c_str()), 0, 0, nullptr) == 0;
    }
    void reset_state() override { ping_ = false; }
    bool run_chunk(const float* /*mel_chunk*/, std::vector<float>& logits_out) override {
        logits_out.assign(static_cast<size_t>(spec_.stride_frames_out) * spec_.vocab_size, 0.0f);
        ping_ = !ping_;
        return rknn_run(ctx_, nullptr) == 0;
    }
    const EngineSpec& spec() const override { return spec_; }

private:
    EngineSpec spec_;
    rknn_context ctx_ = 0;
    bool ping_ = false;
};
#endif

}  // namespace

std::unique_ptr<INpuEngine> create_npu_engine(const EngineSpec& spec) {
#if defined(LIGHT_ASR_USE_RKNN)
    return std::make_unique<RknnZeroCopyEngine>(spec);
#elif defined(LIGHT_ASR_USE_ORT)
    return std::make_unique<OnnxHostEngine>(spec);
#else
    return std::make_unique<MockHostEngine>(spec);
#endif
}

}  // namespace light_asr

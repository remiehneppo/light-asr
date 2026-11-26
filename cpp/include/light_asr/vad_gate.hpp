#pragma once

#include <functional>
#include <vector>

namespace light_asr {

struct VadConfig {
    int sample_rate = 16000;
    int frame_ms = 20;           // 320 samples
    int pre_roll_ms = 250;       // preserve weak Vietnamese voiceless onsets (p/t/k/th/kh/ph/s/x)
    int hangover_ms = 500;       // bridge glottal stops (nặng/ngã) without premature cutoff
    float energy_rms_thresh = 0.012f;
    float neural_prob_thresh = 0.50f;
};

// Optional stage-2 neural VAD callback (e.g., TEN-VAD C API): returns speech probability [0, 1]
using NeuralVadCallback = std::function<float(const float* frame, int num_samples)>;

struct VadOutput {
    bool is_speech = false;
    bool speech_started = false;
    bool speech_ended = false;
    // Emits pre-roll + current frame on speech start, or current frame while active
    std::vector<float> audio_to_asr;
};

class TwoStageVadGate {
public:
    explicit TwoStageVadGate(
        const VadConfig& cfg = VadConfig(),
        NeuralVadCallback stage2_cb = nullptr);

    void reset();
    VadOutput process_frame(const float* pcm_frame, int num_samples);

private:
    VadConfig cfg_;
    NeuralVadCallback stage2_cb_;
    int pre_roll_samples_ = 0;
    int hangover_frames_ = 0;

    std::vector<float> pre_roll_ring_;
    bool in_speech_ = false;
    int silence_run_frames_ = 0;
};

}  // namespace light_asr

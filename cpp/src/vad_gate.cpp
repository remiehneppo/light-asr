#include "light_asr/vad_gate.hpp"

#include <algorithm>
#include <cmath>

namespace light_asr {

TwoStageVadGate::TwoStageVadGate(const VadConfig& cfg, NeuralVadCallback stage2_cb)
    : cfg_(cfg), stage2_cb_(std::move(stage2_cb)) {
    pre_roll_samples_ = (cfg_.sample_rate * cfg_.pre_roll_ms) / 1000;
    hangover_frames_ = std::max(1, cfg_.hangover_ms / std::max(1, cfg_.frame_ms));
    reset();
}

void TwoStageVadGate::reset() {
    pre_roll_ring_.clear();
    in_speech_ = false;
    silence_run_frames_ = 0;
}

VadOutput TwoStageVadGate::process_frame(const float* pcm_frame, int num_samples) {
    VadOutput out;
    if (num_samples <= 0) return out;

    // Stage 1: ultra-low-cost RMS Energy Gate
    double sum_sq = 0.0;
    for (int i = 0; i < num_samples; ++i) {
        sum_sq += static_cast<double>(pcm_frame[i]) * pcm_frame[i];
    }
    float rms = static_cast<float>(std::sqrt(sum_sq / num_samples));
    bool raw_speech = (rms >= cfg_.energy_rms_thresh);

    // Stage 2: optional neural VAD (e.g., TEN-VAD) runs only when energy gate passes or already active
    if ((raw_speech || in_speech_) && stage2_cb_) {
        float prob = stage2_cb_(pcm_frame, num_samples);
        raw_speech = (prob >= cfg_.neural_prob_thresh);
    }

    if (!in_speech_) {
        if (raw_speech) {
            in_speech_ = true;
            silence_run_frames_ = 0;
            out.is_speech = true;
            out.speech_started = true;
            // Flush 250ms pre-roll ring buffer BEFORE current frame so weak onsets are never clipped!
            out.audio_to_asr.reserve(pre_roll_ring_.size() + num_samples);
            out.audio_to_asr.insert(
                out.audio_to_asr.end(), pre_roll_ring_.begin(), pre_roll_ring_.end());
            out.audio_to_asr.insert(out.audio_to_asr.end(), pcm_frame, pcm_frame + num_samples);
            pre_roll_ring_.clear();
        } else {
            // Keep rolling pre_roll_samples_ of past silence/onset audio
            pre_roll_ring_.insert(pre_roll_ring_.end(), pcm_frame, pcm_frame + num_samples);
            if (static_cast<int>(pre_roll_ring_.size()) > pre_roll_samples_) {
                size_t excess = pre_roll_ring_.size() - pre_roll_samples_;
                pre_roll_ring_.erase(pre_roll_ring_.begin(), pre_roll_ring_.begin() + excess);
            }
        }
    } else {
        out.audio_to_asr.assign(pcm_frame, pcm_frame + num_samples);
        if (raw_speech) {
            silence_run_frames_ = 0;
            out.is_speech = true;
        } else {
            silence_run_frames_++;
            if (silence_run_frames_ >= hangover_frames_) {
                in_speech_ = false;
                silence_run_frames_ = 0;
                out.is_speech = false;
                out.speech_ended = true;
            } else {
                // Inside hangover window (bridge glottal stops) -> stay active!
                out.is_speech = true;
            }
        }
    }
    return out;
}

}  // namespace light_asr

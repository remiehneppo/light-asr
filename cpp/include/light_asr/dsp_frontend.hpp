#pragma once

#include <cstdint>
#include <vector>

namespace light_asr {

struct FrontendConfig {
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;   // 25ms
    int hop_length = 160;   // 10ms
    int n_mels = 80;
    float f_min = 40.0f;
    float f_max = 7600.0f;
    float log_eps = 1e-6f;
    bool enable_dsp = true;
    bool use_pcen = false;
    // PCEN params
    float pcen_s = 0.025f;
    float pcen_alpha = 0.98f;
    float pcen_delta = 2.0f;
    float pcen_r = 0.5f;
    float pcen_eps = 1e-6f;
};

class IncrementalMelFrontend {
public:
    explicit IncrementalMelFrontend(const FrontendConfig& cfg = FrontendConfig());

    void set_cmvn(const std::vector<float>& mean, const std::vector<float>& std_dev);
    void reset();

    // Push new float32 PCM samples [-1, 1]; returns newly completed frames laid out as [n_mels * T_new]
    // (row-major: mel bin m, frame t -> out[m * T_new + t]).
    int push_pcm(const float* pcm, int num_samples, std::vector<float>& out_mel_m_by_t);

    // Quantize [80, 27] float Mel directly into INT8 CMA buffer (fusing scale & zero_point)
    static void quantize_to_int8(
        const float* src, int count, float scale, int zero_point, int8_t* dst);

    const std::vector<float>& mel_filterbank() const { return mel_fb_; }
    const FrontendConfig& config() const { return cfg_; }

private:
    void init_window();
    void init_mel_filterbank();
    void init_hpf_60hz();
    void rfft_power_512(const float* frame, float* out_power) const;

    FrontendConfig cfg_;
    std::vector<float> window_;
    std::vector<float> mel_fb_;  // [n_mels * (n_fft/2 + 1)]
    std::vector<float> cmvn_mean_;
    std::vector<float> cmvn_inv_std_;

    // 2nd-order Butterworth HPF @ 60Hz (16kHz) Direct-Form-II transposed state
    double b0_ = 1.0, b1_ = 0.0, b2_ = 0.0;
    double a1_ = 0.0, a2_ = 0.0;
    double z1_ = 0.0, z2_ = 0.0;

    std::vector<float> pcm_buf_;
    std::vector<float> pcen_state_;
    bool pcen_initialized_ = false;
};

}  // namespace light_asr

#include "light_asr/dsp_frontend.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>

namespace light_asr {
namespace {

constexpr double kPi = 3.14159265358979323846;

inline float hz_to_mel(double hz) {
    return static_cast<float>(2595.0 * std::log10(1.0 + hz / 700.0));
}

inline double mel_to_hz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

inline float soft_limit(float x, float knee = 0.90f) {
    float ax = std::fabs(x);
    if (ax <= knee) return x;
    float sign = (x >= 0.0f) ? 1.0f : -1.0f;
    float excess = (ax - knee) / (1.0f - knee);
    return sign * (knee + (1.0f - knee) * std::tanh(excess));
}

// In-place iterative Cooley-Tukey Radix-2 FFT for N = power of 2 (512)
void fft_radix2(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * kPi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

}  // namespace

IncrementalMelFrontend::IncrementalMelFrontend(const FrontendConfig& cfg) : cfg_(cfg) {
    cmvn_mean_.assign(cfg_.n_mels, 0.0f);
    cmvn_inv_std_.assign(cfg_.n_mels, 1.0f);
    init_window();
    init_mel_filterbank();
    init_hpf_60hz();
    reset();
}

void IncrementalMelFrontend::set_cmvn(
    const std::vector<float>& mean, const std::vector<float>& std_dev) {
    if (static_cast<int>(mean.size()) != cfg_.n_mels ||
        static_cast<int>(std_dev.size()) != cfg_.n_mels) {
        return;
    }
    cmvn_mean_ = mean;
    cmvn_inv_std_.resize(cfg_.n_mels);
    for (int i = 0; i < cfg_.n_mels; ++i) {
        cmvn_inv_std_[i] = 1.0f / std::max(std_dev[i], 1e-5f);
    }
}

void IncrementalMelFrontend::reset() {
    z1_ = 0.0;
    z2_ = 0.0;
    pcm_buf_.clear();
    pcen_state_.assign(cfg_.n_mels, 0.0f);
    pcen_initialized_ = false;
}

void IncrementalMelFrontend::init_window() {
    // Periodic Hann window matching np.hanning(win_length + 1)[:-1]
    window_.resize(cfg_.win_length);
    for (int n = 0; n < cfg_.win_length; ++n) {
        window_[n] = static_cast<float>(
            0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / cfg_.win_length)));
    }
}

void IncrementalMelFrontend::init_hpf_60hz() {
    // 2nd-order Butterworth high-pass filter @ 60Hz (bilinear transform)
    const double fc = 60.0;
    const double fs = static_cast<double>(cfg_.sample_rate);
    const double k = std::tan(kPi * fc / fs);
    const double norm = 1.0 / (1.0 + std::sqrt(2.0) * k + k * k);
    b0_ = norm;
    b1_ = -2.0 * norm;
    b2_ = norm;
    a1_ = 2.0 * (k * k - 1.0) * norm;
    a2_ = (1.0 - std::sqrt(2.0) * k + k * k) * norm;
}

void IncrementalMelFrontend::init_mel_filterbank() {
    const int n_bins = cfg_.n_fft / 2 + 1;
    mel_fb_.assign(cfg_.n_mels * n_bins, 0.0f);

    std::vector<double> fft_freqs(n_bins);
    for (int k = 0; k < n_bins; ++k) {
        fft_freqs[k] = (static_cast<double>(cfg_.sample_rate) / cfg_.n_fft) * k;
    }

    const double mel_min = hz_to_mel(cfg_.f_min);
    const double mel_max = hz_to_mel(cfg_.f_max);
    std::vector<double> hz_pts(cfg_.n_mels + 2);
    for (int m = 0; m < cfg_.n_mels + 2; ++m) {
        double mel = mel_min + (mel_max - mel_min) * m / (cfg_.n_mels + 1);
        hz_pts[m] = mel_to_hz(mel);
    }

    for (int m = 0; m < cfg_.n_mels; ++m) {
        double fl = hz_pts[m], fc = hz_pts[m + 1], fr = hz_pts[m + 2];
        double sum_w = 0.0;
        for (int k = 0; k < n_bins; ++k) {
            double f = fft_freqs[k];
            double w = 0.0;
            if (f > fl && f <= fc && fc > fl) {
                w = (f - fl) / (fc - fl);
            } else if (f > fc && f < fr && fr > fc) {
                w = (fr - f) / (fr - fc);
            }
            mel_fb_[m * n_bins + k] = static_cast<float>(w);
            sum_w += w;
        }
        if (sum_w <= 0.0) {
            int nearest = 0;
            double best = 1e30;
            for (int k = 0; k < n_bins; ++k) {
                double d = std::fabs(fft_freqs[k] - fc);
                if (d < best) {
                    best = d;
                    nearest = k;
                }
            }
            mel_fb_[m * n_bins + nearest] = 1.0f;
        }
        float enorm = static_cast<float>(2.0 / std::max(fr - fl, 1e-6));
        for (int k = 0; k < n_bins; ++k) {
            mel_fb_[m * n_bins + k] *= enorm;
        }
    }
}

void IncrementalMelFrontend::rfft_power_512(const float* frame, float* out_power) const {
    const int n = cfg_.n_fft;
    std::vector<std::complex<double>> buf(n, std::complex<double>(0.0, 0.0));
    for (int i = 0; i < cfg_.win_length; ++i) {
        buf[i] = std::complex<double>(static_cast<double>(frame[i]) * window_[i], 0.0);
    }
    fft_radix2(buf);
    const int n_bins = n / 2 + 1;
    for (int k = 0; k < n_bins; ++k) {
        double re = buf[k].real();
        double im = buf[k].imag();
        out_power[k] = static_cast<float>(re * re + im * im);
    }
}

int IncrementalMelFrontend::push_pcm(
    const float* pcm, int num_samples, std::vector<float>& out_mel_m_by_t) {
    out_mel_m_by_t.clear();
    if (num_samples <= 0) return 0;

    // 1. Causal DSP: 60Hz HPF (removes DC + 50Hz mains hum) + Soft Peak Limiter
    const size_t old_sz = pcm_buf_.size();
    pcm_buf_.resize(old_sz + num_samples);
    if (cfg_.enable_dsp) {
        for (int i = 0; i < num_samples; ++i) {
            double x = static_cast<double>(pcm[i]);
            double y = b0_ * x + z1_;
            z1_ = b1_ * x - a1_ * y + z2_;
            z2_ = b2_ * x - a2_ * y;
            pcm_buf_[old_sz + i] = soft_limit(static_cast<float>(y));
        }
    } else {
        std::memcpy(pcm_buf_.data() + old_sz, pcm, num_samples * sizeof(float));
    }

    if (static_cast<int>(pcm_buf_.size()) < cfg_.win_length) return 0;

    const int n_frames = 1 + (static_cast<int>(pcm_buf_.size()) - cfg_.win_length) / cfg_.hop_length;
    const int n_bins = cfg_.n_fft / 2 + 1;
    out_mel_m_by_t.resize(static_cast<size_t>(cfg_.n_mels) * n_frames);

    std::vector<float> power(n_bins);
    const float delta_r = std::pow(cfg_.pcen_delta, cfg_.pcen_r);

    for (int t = 0; t < n_frames; ++t) {
        const float* frame_ptr = pcm_buf_.data() + t * cfg_.hop_length;
        rfft_power_512(frame_ptr, power.data());

        for (int m = 0; m < cfg_.n_mels; ++m) {
            const float* fb_row = mel_fb_.data() + m * n_bins;
            float e = 0.0f;
            for (int k = 0; k < n_bins; ++k) e += fb_row[k] * power[k];
            if (e < 0.0f) e = 0.0f;

            float val = 0.0f;
            if (cfg_.use_pcen) {
                if (!pcen_initialized_) {
                    pcen_state_[m] = e;
                }
                pcen_state_[m] = (1.0f - cfg_.pcen_s) * pcen_state_[m] + cfg_.pcen_s * e;
                float agc = e / std::pow(cfg_.pcen_eps + pcen_state_[m], cfg_.pcen_alpha);
                val = std::pow(agc + cfg_.pcen_delta, cfg_.pcen_r) - delta_r;
            } else {
                float lm = std::log(e + cfg_.log_eps);
                val = (lm - cmvn_mean_[m]) * cmvn_inv_std_[m];
            }
            out_mel_m_by_t[static_cast<size_t>(m) * n_frames + t] = val;
        }
        pcen_initialized_ = true;
    }

    const size_t consumed = static_cast<size_t>(n_frames) * cfg_.hop_length;
    pcm_buf_.erase(pcm_buf_.begin(), pcm_buf_.begin() + consumed);
    return n_frames;
}

void IncrementalMelFrontend::quantize_to_int8(
    const float* src, int count, float scale, int zero_point, int8_t* dst) {
    const float inv_scale = 1.0f / std::max(scale, 1e-8f);
    for (int i = 0; i < count; ++i) {
        int q = static_cast<int>(std::lrint(src[i] * inv_scale)) + zero_point;
        q = std::max(-128, std::min(127, q));
        dst[i] = static_cast<int8_t>(q);
    }
}

}  // namespace light_asr

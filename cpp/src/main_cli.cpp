#include "light_asr/ctc_decoder.hpp"
#include "light_asr/dsp_frontend.hpp"
#include "light_asr/itn_vi.hpp"
#include "light_asr/npu_engine.hpp"
#include "light_asr/vad_gate.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool read_wav_pcm16(const std::string& path, std::vector<float>& out_pcm) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    // Skip standard 44-byte WAV header
    ifs.seekg(44, std::ios::beg);
    std::vector<int16_t> raw;
    int16_t sample = 0;
    while (ifs.read(reinterpret_cast<char*>(&sample), sizeof(int16_t))) {
        raw.push_back(sample);
    }
    out_pcm.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        out_pcm[i] = static_cast<float>(raw[i]) / 32768.0f;
    }
    return !out_pcm.empty();
}

std::vector<std::string> load_vocab(const std::string& path) {
    std::vector<std::string> vocab;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        auto tab = line.find('\t');
        if (tab != std::string::npos) vocab.push_back(line.substr(tab + 1));
    }
    return vocab;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: light_asr_cli <model.onnx|.rknn> <vocab.txt> <audio_16k_mono.wav>\n";
        return 1;
    }
    const std::string model_path = argv[1];
    const std::string vocab_path = argv[2];
    const std::string wav_path = argv[3];

    auto vocab = load_vocab(vocab_path);
    std::vector<float> pcm;
    if (vocab.empty() || !read_wav_pcm16(wav_path, pcm)) {
        std::cerr << "Failed to load vocab or WAV file.\n";
        return 1;
    }

    auto engine = light_asr::create_npu_engine();
    if (!engine->init(model_path)) {
        std::cerr << "Failed to initialize inference engine.\n";
        return 1;
    }

    light_asr::IncrementalMelFrontend frontend;
    light_asr::TwoStageVadGate vad;
    light_asr::StreamingCtcDecoder decoder(vocab);

    const auto& spec = engine->spec();
    // Ring buffer storing Mel frames [80, T_buf], initialized with 3 zero left-overlap frames
    std::vector<std::vector<float>> mel_cols(3, std::vector<float>(spec.n_mels, 0.0f));
    std::vector<float> mel_flat;
    std::vector<float> mel_chunk(static_cast<size_t>(spec.n_mels) * spec.chunk_frames_in, 0.0f);
    std::vector<float> logits;

    auto t0 = std::chrono::steady_clock::now();
    const int step_samples = 320;  // 20ms VAD frames
    for (size_t pos = 0; pos + step_samples <= pcm.size(); pos += step_samples) {
        auto vout = vad.process_frame(pcm.data() + pos, step_samples);
        if (vout.audio_to_asr.empty()) continue;

        int nf = frontend.push_pcm(
            vout.audio_to_asr.data(), static_cast<int>(vout.audio_to_asr.size()), mel_flat);
        for (int t = 0; t < nf; ++t) {
            std::vector<float> col(spec.n_mels);
            for (int m = 0; m < spec.n_mels; ++m) col[m] = mel_flat[static_cast<size_t>(m) * nf + t];
            mel_cols.push_back(std::move(col));
        }

        while (static_cast<int>(mel_cols.size()) >= spec.chunk_frames_in) {
            for (int m = 0; m < spec.n_mels; ++m) {
                for (int t = 0; t < spec.chunk_frames_in; ++t) {
                    mel_chunk[static_cast<size_t>(m) * spec.chunk_frames_in + t] = mel_cols[t][m];
                }
            }
            engine->run_chunk(mel_chunk.data(), logits);
            decoder.decode_chunk(logits.data(), spec.stride_frames_out, vout.is_speech);
            mel_cols.erase(mel_cols.begin(), mel_cols.begin() + 16);  // advance 160ms stride
        }
    }

    std::string raw_text = decoder.finalize();
    std::string final_text = light_asr::apply_vietnamese_itn(raw_text);
    double elapsed_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double audio_sec = static_cast<double>(pcm.size()) / 16000.0;

    std::cout << "Raw:   " << raw_text << "\n";
    std::cout << "Final: " << final_text << "\n";
    std::cout << "Audio: " << audio_sec << "s | Proc: " << elapsed_sec * 1000.0
              << "ms | RTF: " << (elapsed_sec / std::max(1e-6, audio_sec)) << "\n";
    return 0;
}

#include "light_asr/ctc_decoder.hpp"
#include "light_asr/dsp_frontend.hpp"
#include "light_asr/itn_vi.hpp"
#include "light_asr/npu_engine.hpp"
#include "light_asr/vad_gate.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

void test_frontend_zero_empty_filters_and_incremental_parity() {
    light_asr::IncrementalMelFrontend fe_off;
    const auto& fb = fe_off.mel_filterbank();
    const int n_bins = 257;
    for (int m = 0; m < 80; ++m) {
        float s = 0.0f;
        for (int k = 0; k < n_bins; ++k) s += fb[m * n_bins + k];
        assert(s > 0.0f && "Found empty Mel filter!");
    }

    // Generate deterministic 2-second test waveform
    std::vector<float> wav(32000);
    for (size_t i = 0; i < wav.size(); ++i) {
        wav[i] = 0.25f * std::sin(2.0f * 3.1415926f * 220.0f * i / 16000.0f) +
                 0.10f * std::sin(2.0f * 3.1415926f * 1400.0f * i / 16000.0f);
    }

    std::vector<float> off_mel;
    int off_frames = fe_off.push_pcm(wav.data(), static_cast<int>(wav.size()), off_mel);

    light_asr::IncrementalMelFrontend fe_inc;
    std::vector<float> inc_cols(80 * off_frames, 0.0f);
    int written = 0;
    for (size_t pos = 0; pos < wav.size(); pos += 1600) {
        std::vector<float> chunk;
        int nf = fe_inc.push_pcm(wav.data() + pos, 1600, chunk);
        for (int m = 0; m < 80; ++m) {
            for (int t = 0; t < nf; ++t) {
                inc_cols[m * off_frames + (written + t)] = chunk[m * nf + t];
            }
        }
        written += nf;
    }
    assert(written == off_frames);
    float max_diff = 0.0f;
    for (size_t i = 0; i < off_mel.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(off_mel[i] - inc_cols[i]));
    }
    assert(max_diff < 1e-4f);
    std::cout << "[PASS] test_frontend_zero_empty_filters_and_incremental_parity (diff="
              << max_diff << ")\n";
}

void test_vad_preroll_and_hangover() {
    light_asr::VadConfig cfg;
    cfg.pre_roll_ms = 240;
    cfg.hangover_ms = 400;
    light_asr::TwoStageVadGate vad(cfg);

    std::vector<float> silence(320, 0.0f);
    std::vector<float> speech(320, 0.1f);

    // Push 300ms silence -> populates pre-roll ring buffer
    for (int i = 0; i < 15; ++i) {
        auto o = vad.process_frame(silence.data(), 320);
        assert(!o.is_speech && o.audio_to_asr.empty());
    }
    // Speech onset -> must emit 240ms pre-roll (3840) + 20ms current (320) = 4160 samples!
    auto start_out = vad.process_frame(speech.data(), 320);
    assert(start_out.speech_started && start_out.is_speech);
    assert(start_out.audio_to_asr.size() == 3840 + 320);

    // 100ms glottal stop silence (5 frames < 20 hangover frames) -> must stay active!
    for (int i = 0; i < 5; ++i) {
        auto o = vad.process_frame(silence.data(), 320);
        assert(o.is_speech && !o.speech_ended);
    }
    std::cout << "[PASS] test_vad_preroll_and_hangover\n";
}

void test_decoder_saw_blank_context_graph_and_soft_trie() {
    // 1. Soft Trie preserves loanwords & gives finite penalty to OOV
    light_asr::SoftLexiconTrie trie(true);
    trie.insert("mở");
    assert(trie.word_penalty("wifi") == 0.0f);
    assert(trie.word_penalty("zalo") == 0.0f);
    assert(trie.word_penalty("kevin", -2.5f) == -2.5f);

    // 2. ContextGraph failure rollback
    light_asr::ContextGraph cg(3.0f);
    cg.build({{"bật đèn phòng khách", 4.0f}});
    auto [d1, s1] = cg.forward_one_step(0, "bật");
    auto [d2, s2] = cg.forward_one_step(s1, "đèn");
    auto [d3, s3] = cg.forward_one_step(s2, "pin");
    assert(std::fabs(d1 + d2 + d3) < 1e-5f);

    int st = 0;
    float sum = 0.0f;
    for (const char* w : {"bật", "đèn", "phòng", "khách"}) {
        auto [d, ns] = cg.forward_one_step(st, w);
        sum += d;
        st = ns;
    }
    assert(std::fabs(sum - 4.0f) < 1e-5f);

    // 3. INT8 Blank Skipping preserving saw_blank for repeated tokens
    std::vector<std::string> vocab = {"<blank>", "<unk>", "\xE2\x96\x81""a", "a", "\xE2\x96\x81""b"};
    light_asr::CtcDecoderConfig dcfg;
    dcfg.beam_width = 6;
    dcfg.blank_skip_prob = 0.95f;
    dcfg.blank_bias = 0.0f;
    light_asr::StreamingCtcDecoder dec(vocab, dcfg);

    auto make_int8 = [](int hi_idx) {
        std::vector<int8_t> v(5, -40);
        v[hi_idx] = 120;
        return v;
    };
    auto tok_a = make_int8(2);
    auto tok_blk = make_int8(0);
    dec.decode_frame_int8(tok_a.data(), 0.1f, 0, true);
    dec.decode_frame_int8(tok_blk.data(), 0.1f, 0, true);
    dec.decode_frame_int8(tok_blk.data(), 0.1f, 0, true);
    dec.decode_frame_int8(tok_a.data(), 0.1f, 0, true);
    assert(dec.finalize() == "a a");
    std::cout << "[PASS] test_decoder_saw_blank_context_graph_and_soft_trie\n";
}

void test_vietnamese_itn_cpp() {
    assert(light_asr::apply_vietnamese_itn(
               "ngày mười sáu tháng mười một năm hai nghìn không trăm hai mươi sáu") ==
           "ngày 16/11/2026");
    assert(light_asr::apply_vietnamese_itn(
               "ngày năm tháng năm năm hai nghìn không trăm hai mươi sáu") ==
           "ngày 05/05/2026");
    assert(light_asr::apply_vietnamese_itn("bảy giờ kém mười lăm") == "6:45");
    assert(light_asr::apply_vietnamese_itn("tám giờ rưỡi") == "8:30");
    assert(light_asr::apply_vietnamese_itn("đặt điều hoà hai mươi lăm độ xê") ==
           "đặt điều hoà 25°C");
    assert(light_asr::apply_vietnamese_itn("độ sáng năm mươi phần trăm") == "độ sáng 50%");
    assert(light_asr::apply_vietnamese_itn("số không chín tám bảy sáu năm bốn ba hai một") ==
           "số 0987654321");
    assert(light_asr::apply_vietnamese_itn("mua một cái bàn vào thứ hai") ==
           "mua một cái bàn vào thứ hai");
    std::cout << "[PASS] test_vietnamese_itn_cpp\n";
}

}  // namespace

int main() {
    test_frontend_zero_empty_filters_and_incremental_parity();
    test_vad_preroll_and_hangover();
    test_decoder_saw_blank_context_graph_and_soft_trie();
    test_vietnamese_itn_cpp();
    std::cout << "ALL C++17 PIPELINE TESTS PASSED!\n";
    return 0;
}

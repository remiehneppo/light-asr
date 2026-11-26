#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace light_asr {

class SoftLexiconTrie {
public:
    explicit SoftLexiconTrie(bool include_default_loanwords = true);
    void insert(const std::string& word);
    bool load_file(const std::string& path);
    bool is_valid_word(const std::string& word) const;
    float word_penalty(const std::string& word, float oov_penalty = -2.5f) const;

private:
    std::unordered_set<std::string> vocab_;
};

class ContextGraph {
public:
    struct Node {
        int id = 0;
        std::unordered_map<std::string, int> children;
        int fail = 0;
        float node_score = 0.0f;
        float output_score = 0.0f;
        bool is_end = false;
    };

    explicit ContextGraph(float default_score = 2.0f) : default_score_(default_score) {}
    void build(const std::vector<std::pair<std::string, float>>& phrases);

    // Advances automaton by one syllable; returns {score_delta, next_state_id}
    // Automatically returns negative delta rolling back uncompleted partial bonus on failure link.
    std::pair<float, int> forward_one_step(int state_id, const std::string& syllable) const;
    float finalize(int state_id) const;

private:
    float default_score_ = 2.0f;
    std::vector<Node> nodes_;
    bool built_ = false;
};

struct CtcDecoderConfig {
    int beam_width = 14;
    int top_m_tokens = 8;
    float beam_threshold = 7.0f;
    int blank_id = 0;
    float blank_skip_prob = 0.98f;
    float blank_bias = 0.0f;
    float word_insertion_bonus = 0.0f;
    float oov_penalty = -0.8f;
    int local_agreement_n = 2;
    // Hybrid 3-rule endpointing
    float rule1_silence_sec = 1.3f;
    float rule2_silence_sec = 0.55f;
    int rule2_blank_frames = 15;
    float rule3_max_utterance_sec = 18.0f;
    float frame_shift_sec = 0.04f;
};

struct DecodeResult {
    std::string committed_text;
    std::string partial_text;
    std::string full_text;
    bool endpoint = false;
};

class StreamingCtcDecoder {
public:
    StreamingCtcDecoder(
        std::vector<std::string> id_to_piece,
        const CtcDecoderConfig& cfg = CtcDecoderConfig(),
        const SoftLexiconTrie* trie = nullptr,
        const ContextGraph* ctx_graph = nullptr);

    void reset();
    void decode_frame_int8(
        const int8_t* logits_int8, float scale, int zero_point, bool vad_is_speech = true);
    void decode_frame(const float* logits, bool vad_is_speech = true);
    DecodeResult decode_chunk(const float* logits_t_by_v, int num_frames, bool vad_is_speech = true);
    std::string finalize();

private:
    struct BeamEntry {
        std::vector<int> prefix;
        double pb = -1e30;
        double pnb = -1e30;
        double lm_score = 0.0;
        int ctx_state = 0;
        int scored_words = 0;
        double acoustic_total() const;
        double total_score() const { return acoustic_total() + lm_score; }
    };

    void flush_pending_blank();
    std::string prefix_to_text(const std::vector<int>& prefix) const;
    std::pair<double, int> score_word(int ctx_state, const std::string& word) const;
    bool check_endpoint() const;

    std::vector<std::string> id_to_piece_;
    int vocab_size_ = 0;
    CtcDecoderConfig cfg_;
    const SoftLexiconTrie* trie_ = nullptr;
    const ContextGraph* ctx_graph_ = nullptr;
    double blank_skip_margin_ = 3.89;

    std::vector<BeamEntry> beams_;
    bool pending_blank_ = false;
    std::vector<std::string> prev_words_;
    std::vector<int> stable_runs_;
    std::vector<std::string> committed_words_;

    float utterance_sec_ = 0.0f;
    float trailing_vad_sil_sec_ = 0.0f;
    int trailing_blank_frames_ = 0;
    bool has_text_ = false;
};

}  // namespace light_asr

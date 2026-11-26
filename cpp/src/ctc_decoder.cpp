#include "light_asr/ctc_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <queue>
#include <sstream>

namespace light_asr {
namespace {

constexpr double kNegInf = -1e30;

inline double log_add(double a, double b) {
    if (a <= kNegInf / 2.0) return b;
    if (b <= kNegInf / 2.0) return a;
    return (a > b) ? (a + std::log1p(std::exp(b - a))) : (b + std::log1p(std::exp(a - b)));
}

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string w;
    while (iss >> w) out.push_back(w);
    return out;
}

std::string join_ws(const std::vector<std::string>& words, size_t start = 0) {
    std::string res;
    for (size_t i = start; i < words.size(); ++i) {
        if (i > start) res.push_back(' ');
        res += words[i];
    }
    return res;
}

}  // namespace

// --- SoftLexiconTrie ---

SoftLexiconTrie::SoftLexiconTrie(bool include_default_loanwords) {
    if (include_default_loanwords) {
        static const char* kLoanwords[] = {
            "wifi", "zalo", "facebook", "youtube", "bluetooth", "google", "app", "ok",
            "zoom", "tiktok", "shopee", "grab", "gmail", "camera", "sensor", "led", "tv",
            "smart", "home", "auto", "start", "stop", "reset", "otp", "pin", "gps", "ai",
        };
        for (const char* w : kLoanwords) vocab_.insert(w);
    }
}

void SoftLexiconTrie::insert(const std::string& word) {
    if (!word.empty()) vocab_.insert(word);
}

bool SoftLexiconTrie::load_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        auto toks = split_ws(line);
        if (!toks.empty()) vocab_.insert(toks[0]);
    }
    return true;
}

bool SoftLexiconTrie::is_valid_word(const std::string& word) const {
    return vocab_.find(word) != vocab_.end();
}

float SoftLexiconTrie::word_penalty(const std::string& word, float oov_penalty) const {
    if (vocab_.empty()) return 0.0f;
    return is_valid_word(word) ? 0.0f : oov_penalty;
}

// --- ContextGraph (Aho-Corasick with Failure Rollback) ---

void ContextGraph::build(const std::vector<std::pair<std::string, float>>& phrases) {
    nodes_.clear();
    Node root;
    root.id = 0;
    nodes_.push_back(std::move(root));  // root = 0

    for (const auto& kv : phrases) {
        auto toks = split_ws(kv.first);
        if (toks.empty()) continue;
        float score = (kv.second > 0.0f) ? kv.second : default_score_;
        float step = score / static_cast<float>(toks.size());
        int cur = 0;
        float acc = 0.0f;
        for (const auto& tok : toks) {
            acc += step;
            auto it = nodes_[cur].children.find(tok);
            if (it == nodes_[cur].children.end()) {
                int nid = static_cast<int>(nodes_.size());
                Node nd;
                nd.id = nid;
                nd.node_score = acc;
                nodes_.push_back(std::move(nd));
                nodes_[cur].children[tok] = nid;
                cur = nid;
            } else {
                cur = it->second;
                nodes_[cur].node_score = std::max(nodes_[cur].node_score, acc);
            }
        }
        nodes_[cur].is_end = true;
        nodes_[cur].output_score = std::max(nodes_[cur].output_score, score);
    }

    // BFS failure links
    std::queue<int> q;
    nodes_[0].fail = 0;
    for (const auto& kv : nodes_[0].children) {
        nodes_[kv.second].fail = 0;
        q.push(kv.second);
    }
    while (!q.empty()) {
        int cur = q.front();
        q.pop();
        for (const auto& kv : nodes_[cur].children) {
            const std::string& tok = kv.first;
            int nxt = kv.second;
            int f = nodes_[cur].fail;
            while (f != 0 && nodes_[f].children.find(tok) == nodes_[f].children.end()) {
                f = nodes_[f].fail;
            }
            auto it = nodes_[f].children.find(tok);
            int fail_target = (it != nodes_[f].children.end()) ? it->second : 0;
            nodes_[nxt].fail = fail_target;
            if (nodes_[fail_target].is_end) {
                nodes_[nxt].is_end = true;
                nodes_[nxt].output_score =
                    std::max(nodes_[nxt].output_score, nodes_[fail_target].output_score);
            }
            q.push(nxt);
        }
    }
    built_ = true;
}

std::pair<float, int> ContextGraph::forward_one_step(
    int state_id, const std::string& syllable) const {
    if (!built_ || nodes_.empty()) return {0.0f, 0};
    const float prev_score = nodes_[state_id].node_score;

    int cur = state_id;
    while (cur != 0 && nodes_[cur].children.find(syllable) == nodes_[cur].children.end()) {
        cur = nodes_[cur].fail;
    }
    auto it = nodes_[cur].children.find(syllable);
    int nxt = (it != nodes_[cur].children.end()) ? it->second : 0;

    if (nodes_[nxt].is_end) {
        float delta = nodes_[nxt].output_score - prev_score;
        int next_st = nodes_[nxt].children.empty() ? 0 : nxt;
        return {delta, next_st};
    }
    // Partial match or failure-link rollback (negative delta cancels partial bonus!)
    return {nodes_[nxt].node_score - prev_score, nxt};
}

float ContextGraph::finalize(int state_id) const {
    if (!built_ || nodes_.empty() || nodes_[state_id].is_end) return 0.0f;
    return -nodes_[state_id].node_score;
}

// --- StreamingCtcDecoder ---

double StreamingCtcDecoder::BeamEntry::acoustic_total() const {
    return log_add(pb, pnb);
}

StreamingCtcDecoder::StreamingCtcDecoder(
    std::vector<std::string> id_to_piece,
    const CtcDecoderConfig& cfg,
    const SoftLexiconTrie* trie,
    const ContextGraph* ctx_graph)
    : id_to_piece_(std::move(id_to_piece)),
      vocab_size_(static_cast<int>(id_to_piece_.size())),
      cfg_(cfg),
      trie_(trie),
      ctx_graph_(ctx_graph) {
    double p = std::min(0.9999, std::max(0.5, static_cast<double>(cfg_.blank_skip_prob)));
    blank_skip_margin_ = std::log(p / (1.0 - p));
    reset();
}

void StreamingCtcDecoder::reset() {
    beams_.clear();
    BeamEntry root;
    root.pb = 0.0;
    root.pnb = kNegInf;
    beams_.push_back(std::move(root));
    pending_blank_ = false;
    prev_words_.clear();
    stable_runs_.clear();
    committed_words_.clear();
    utterance_sec_ = 0.0f;
    trailing_vad_sil_sec_ = 0.0f;
    trailing_blank_frames_ = 0;
    has_text_ = false;
}

void StreamingCtcDecoder::flush_pending_blank() {
    if (!pending_blank_) return;
    for (auto& b : beams_) {
        b.pb = log_add(b.pb, b.pnb);
        b.pnb = kNegInf;
    }
    pending_blank_ = false;
}

std::string StreamingCtcDecoder::prefix_to_text(const std::vector<int>& prefix) const {
    std::string raw;
    for (int id : prefix) raw += id_to_piece_[id];
    // Replace UTF-8 SentencePiece marker U+2581 ("\xE2\x96\x81") with space
    std::string out;
    const std::string sp = "\xE2\x96\x81";
    for (size_t i = 0; i < raw.size();) {
        if (i + 3 <= raw.size() && raw.compare(i, 3, sp) == 0) {
            if (!out.empty() && out.back() != ' ') out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i++]);
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::pair<double, int> StreamingCtcDecoder::score_word(
    int ctx_state, const std::string& word) const {
    double delta = cfg_.word_insertion_bonus;
    if (trie_) delta += trie_->word_penalty(word, cfg_.oov_penalty);
    int nxt_ctx = ctx_state;
    if (ctx_graph_) {
        auto res = ctx_graph_->forward_one_step(ctx_state, word);
        delta += res.first;
        nxt_ctx = res.second;
    }
    return {delta, nxt_ctx};
}

void StreamingCtcDecoder::decode_frame_int8(
    const int8_t* logits_int8, float scale, int zero_point, bool vad_is_speech) {
    const int b_id = cfg_.blank_id;
    int z_blank = static_cast<int>(logits_int8[b_id]);
    int z_max_nb = -128;
    for (int i = 0; i < vocab_size_; ++i) {
        if (i != b_id && logits_int8[i] > z_max_nb) z_max_nb = logits_int8[i];
    }

    double margin = (z_blank - z_max_nb) * static_cast<double>(scale) + cfg_.blank_bias -
                    std::log(std::max(1, vocab_size_ - 1));
    if (margin > blank_skip_margin_) {
        pending_blank_ = true;
        utterance_sec_ += cfg_.frame_shift_sec;
        trailing_blank_frames_++;
        trailing_vad_sil_sec_ = vad_is_speech ? 0.0f : (trailing_vad_sil_sec_ + cfg_.frame_shift_sec);
        return;
    }

    std::vector<float> fp32(vocab_size_);
    for (int i = 0; i < vocab_size_; ++i) {
        fp32[i] = (static_cast<float>(logits_int8[i]) - zero_point) * scale;
    }
    decode_frame(fp32.data(), vad_is_speech);
}

void StreamingCtcDecoder::decode_frame(const float* logits, bool vad_is_speech) {
    utterance_sec_ += cfg_.frame_shift_sec;
    trailing_vad_sil_sec_ = vad_is_speech ? 0.0f : (trailing_vad_sil_sec_ + cfg_.frame_shift_sec);

    std::vector<double> adj(vocab_size_);
    double max_v = kNegInf;
    for (int i = 0; i < vocab_size_; ++i) {
        adj[i] = static_cast<double>(logits[i]) + (i == cfg_.blank_id ? cfg_.blank_bias : 0.0);
        if (adj[i] > max_v) max_v = adj[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size_; ++i) sum_exp += std::exp(adj[i] - max_v);
    const double lse = max_v + std::log(sum_exp);
    std::vector<double> lp(vocab_size_);
    for (int i = 0; i < vocab_size_; ++i) lp[i] = adj[i] - lse;

    if (std::exp(lp[cfg_.blank_id]) >= cfg_.blank_skip_prob) {
        pending_blank_ = true;
        trailing_blank_frames_++;
        return;
    }

    trailing_blank_frames_ = 0;
    flush_pending_blank();

    // Top-M candidate tokens
    std::vector<int> order(vocab_size_);
    std::iota(order.begin(), order.end(), 0);
    int top_m = std::min(cfg_.top_m_tokens, vocab_size_);
    std::partial_sort(order.begin(), order.begin() + top_m, order.end(),
                      [&](int a, int b) { return lp[a] > lp[b]; });

    std::vector<int> cand;
    for (int i = 0; i < top_m; ++i) {
        if (order[i] != cfg_.blank_id) cand.push_back(order[i]);
    }

    // Map prefix -> index in next_beams
    std::vector<BeamEntry> next_beams;
    auto find_or_add = [&](const std::vector<int>& pref, double lm, int ctx_st, int sw) -> BeamEntry& {
        for (auto& nb : next_beams) {
            if (nb.prefix == pref) return nb;
        }
        BeamEntry e;
        e.prefix = pref;
        e.lm_score = lm;
        e.ctx_state = ctx_st;
        e.scored_words = sw;
        next_beams.push_back(std::move(e));
        return next_beams.back();
    };

    const double lp_blank = lp[cfg_.blank_id];
    const std::string sp = "\xE2\x96\x81";

    for (const auto& b : beams_) {
        auto& eb = find_or_add(b.prefix, b.lm_score, b.ctx_state, b.scored_words);
        eb.pb = log_add(eb.pb, b.acoustic_total() + lp_blank);

        int last_tok = b.prefix.empty() ? -1 : b.prefix.back();
        for (int tok : cand) {
            double p_tok = lp[tok];
            auto extend_with = [&](double src_lp) {
                std::vector<int> np = b.prefix;
                np.push_back(tok);
                double lm = b.lm_score;
                int ctx_st = b.ctx_state;
                int sw = b.scored_words;
                const auto& piece = id_to_piece_[tok];
                if (piece.size() >= 3 && piece.compare(0, 3, sp) == 0 && !b.prefix.empty()) {
                    auto old_words = split_ws(prefix_to_text(b.prefix));
                    if (static_cast<int>(old_words.size()) > sw) {
                        auto sc = score_word(ctx_st, old_words.back());
                        lm += sc.first;
                        ctx_st = sc.second;
                        sw = static_cast<int>(old_words.size());
                    }
                }
                auto& en = find_or_add(np, lm, ctx_st, sw);
                en.pnb = log_add(en.pnb, src_lp + p_tok);
            };

            if (tok == last_tok) {
                auto& es = find_or_add(b.prefix, b.lm_score, b.ctx_state, b.scored_words);
                es.pnb = log_add(es.pnb, b.pnb + p_tok);
                if (b.pb > kNegInf / 2.0) extend_with(b.pb);
            } else {
                extend_with(b.acoustic_total());
            }
        }
    }

    std::sort(next_beams.begin(), next_beams.end(),
              [](const BeamEntry& a, const BeamEntry& b) { return a.total_score() > b.total_score(); });
    beams_.clear();
    if (!next_beams.empty()) {
        double cutoff = next_beams[0].total_score() - cfg_.beam_threshold;
        for (size_t i = 0; i < next_beams.size() && static_cast<int>(i) < cfg_.beam_width; ++i) {
            if (next_beams[i].total_score() >= cutoff) beams_.push_back(std::move(next_beams[i]));
        }
        if (!prefix_to_text(beams_[0].prefix).empty()) has_text_ = true;
    }
}

bool StreamingCtcDecoder::check_endpoint() const {
    if (utterance_sec_ >= cfg_.rule3_max_utterance_sec) return true;
    if (!has_text_) return trailing_vad_sil_sec_ >= cfg_.rule1_silence_sec;
    return trailing_vad_sil_sec_ >= cfg_.rule2_silence_sec ||
           trailing_blank_frames_ >= cfg_.rule2_blank_frames;
}

DecodeResult StreamingCtcDecoder::decode_chunk(
    const float* logits_t_by_v, int num_frames, bool vad_is_speech) {
    for (int t = 0; t < num_frames; ++t) {
        decode_frame(logits_t_by_v + static_cast<size_t>(t) * vocab_size_, vad_is_speech);
    }

    DecodeResult res;
    if (beams_.empty()) return res;
    res.full_text = prefix_to_text(beams_[0].prefix);
    auto words = split_ws(res.full_text);

    size_t common = 0;
    while (common < prev_words_.size() && common < words.size() &&
           prev_words_[common] == words[common]) {
        common++;
    }
    std::vector<int> new_runs(words.size(), 1);
    for (size_t i = 0; i < common && i < stable_runs_.size(); ++i) {
        new_runs[i] = stable_runs_[i] + 1;
    }
    size_t max_commit = words.empty() ? 0 : (words.size() - 1);
    while (committed_words_.size() < max_commit &&
           new_runs[committed_words_.size()] >= cfg_.local_agreement_n) {
        committed_words_.push_back(words[committed_words_.size()]);
    }
    prev_words_ = words;
    stable_runs_ = std::move(new_runs);

    res.committed_text = join_ws(committed_words_);
    res.partial_text = join_ws(words, committed_words_.size());
    res.endpoint = check_endpoint();
    return res;
}

std::string StreamingCtcDecoder::finalize() {
    double best_sc = kNegInf;
    std::string best_txt;
    for (const auto& b : beams_) {
        std::string txt = prefix_to_text(b.prefix);
        auto words = split_ws(txt);
        double sc = b.total_score();
        int ctx_st = b.ctx_state;
        if (static_cast<int>(words.size()) > b.scored_words) {
            auto wd = score_word(ctx_st, words.back());
            sc += wd.first;
            ctx_st = wd.second;
        }
        if (ctx_graph_) sc += ctx_graph_->finalize(ctx_st);
        if (sc > best_sc) {
            best_sc = sc;
            best_txt = txt;
        }
    }
    return best_txt;
}

}  // namespace light_asr

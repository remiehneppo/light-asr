#include "light_asr/itn_vi.hpp"

#include <cstdio>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace light_asr {
namespace {

const std::unordered_map<std::string, int>& digit_map() {
    static const std::unordered_map<std::string, int> kMap = {
        {"không", 0}, {"linh", 0}, {"lẻ", 0},
        {"một", 1}, {"mốt", 1},
        {"hai", 2},
        {"ba", 3},
        {"bốn", 4}, {"tư", 4},
        {"năm", 5}, {"lăm", 5}, {"nhăm", 5},
        {"sáu", 6},
        {"bảy", 7}, {"bẩy", 7},
        {"tám", 8},
        {"chín", 9},
    };
    return kMap;
}

bool is_num_token(const std::string& t) {
    static const std::unordered_set<std::string> kScale = {
        "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu"
    };
    return digit_map().count(t) > 0 || kScale.count(t) > 0;
}

bool is_plain_digit(const std::string& t) {
    static const std::unordered_set<std::string> kPlain = {
        "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "bẩy", "tám", "chín"
    };
    return kPlain.count(t) > 0;
}

std::vector<std::string> split_words(const std::string& s) {
    std::vector<std::string> toks;
    std::istringstream iss(s);
    std::string w;
    while (iss >> w) toks.push_back(w);
    return toks;
}

}  // namespace

std::optional<long long> parse_vietnamese_int(const std::vector<std::string>& toks) {
    if (toks.empty()) return std::nullopt;
    for (const auto& t : toks) {
        if (!is_num_token(t)) return std::nullopt;
    }
    const auto& dm = digit_map();

    // Regional 2-word shorthand: "hai mốt" (21), "bốn lăm" (45)
    if (toks.size() == 2) {
        auto it0 = dm.find(toks[0]);
        auto it1 = dm.find(toks[1]);
        if (it0 != dm.end() && it1 != dm.end() && it0->second >= 2 &&
            toks[1] != "không" && toks[1] != "lẻ" && toks[1] != "linh" && toks[1] != "một") {
            return static_cast<long long>(it0->second) * 10 + it1->second;
        }
    }

    if (toks[0] == "mười") {
        if (toks.size() == 1) return 10;
        if (toks.size() == 2 && dm.count(toks[1])) return 10 + dm.at(toks[1]);
    }

    long long total = 0, section = 0, current = 0;
    bool has_current = false;
    for (size_t i = 0; i < toks.size(); ++i) {
        const auto& t = toks[i];
        if (t == "triệu") {
            long long val = section + (has_current ? current : (section == 0 ? 1 : 0));
            total += val * 1000000LL;
            section = 0;
            current = 0;
            has_current = false;
        } else if (t == "nghìn" || t == "ngàn") {
            long long val = section + (has_current ? current : (section == 0 ? 1 : 0));
            total += val * 1000LL;
            section = 0;
            current = 0;
            has_current = false;
        } else if (t == "trăm") {
            section += (has_current ? current : 1LL) * 100LL;
            current = 0;
            has_current = false;
        } else if (t == "mười") {
            section += 10;
            current = 0;
            has_current = false;
        } else if (t == "mươi") {
            section += (has_current ? current : 1LL) * 10LL;
            current = 0;
            has_current = false;
        } else if (t == "lẻ" || t == "linh") {
            current = 0;
            has_current = false;
        } else if (dm.count(t)) {
            int d = dm.at(t);
            if (i + 1 < toks.size() && d >= 2 &&
                (toks[i + 1] == "mốt" || toks[i + 1] == "tư" || toks[i + 1] == "lăm" ||
                 toks[i + 1] == "nhăm")) {
                section += d * 10 + dm.at(toks[i + 1]);
                has_current = false;
                i++;
            } else {
                current = d;
                has_current = true;
            }
        } else {
            return std::nullopt;
        }
    }
    return total + section + current;
}

std::string apply_vietnamese_itn(const std::string& text) {
    auto toks = split_words(text);
    if (toks.empty()) return "";

    std::vector<std::string> out;
    const auto& dm = digit_map();
    size_t i = 0;

    auto consume_num = [&](size_t start, size_t max_len, bool stop_at_year = false)
        -> std::pair<std::optional<long long>, size_t> {
        size_t end = start;
        while (end < toks.size() && (end - start) < max_len && is_num_token(toks[end])) {
            if (stop_at_year && end > start && toks[end] == "năm" &&
                end + 1 < toks.size() && is_num_token(toks[end + 1])) {
                break;
            }
            end++;
        }
        if (end == start) return {std::nullopt, start};
        std::vector<std::string> sub(toks.begin() + start, toks.begin() + end);
        return {parse_vietnamese_int(sub), end};
    };

    while (i < toks.size()) {
        // 1. Date: "ngày <D> tháng <M> [năm <Y>]"
        if (toks[i] == "ngày") {
            auto [d_val, p1] = consume_num(i + 1, 3);
            if (d_val && p1 < toks.size() && toks[p1] == "tháng") {
                auto [m_val, p2] = consume_num(p1 + 1, 3, /*stop_at_year=*/true);
                if (m_val && *d_val >= 1 && *d_val <= 31 && *m_val >= 1 && *m_val <= 12) {
                    char buf[64];
                    if (p2 < toks.size() && toks[p2] == "năm") {
                        auto [y_val, p3] = consume_num(p2 + 1, 8);
                        if (y_val) {
                            std::snprintf(buf, sizeof(buf), "%02lld/%02lld/%lld", *d_val, *m_val, *y_val);
                            out.push_back("ngày");
                            out.push_back(buf);
                            i = p3;
                            continue;
                        }
                    }
                    std::snprintf(buf, sizeof(buf), "%02lld/%02lld", *d_val, *m_val);
                    out.push_back("ngày");
                    out.push_back(buf);
                    i = p2;
                    continue;
                }
            }
        }

        // 2. Time / IoT Units starting with a number phrase
        if (is_num_token(toks[i])) {
            // Check long digit sequence (phone/OTP >= 6 single digits)
            size_t dj = i;
            while (dj < toks.size() && is_plain_digit(toks[dj])) dj++;
            if (dj - i >= 6) {
                std::string digits;
                for (size_t k = i; k < dj; ++k) digits.push_back(static_cast<char>('0' + dm.at(toks[k])));
                out.push_back(digits);
                i = dj;
                continue;
            }

            auto [v1, p1] = consume_num(i, 4);
            if (v1 && p1 < toks.size()) {
                // Time: "<H> giờ kém <M>" / "<H> giờ rưỡi" / "<H> giờ <M>"
                if (toks[p1] == "giờ" && *v1 >= 0 && *v1 <= 24) {
                    char buf[32];
                    if (p1 + 1 < toks.size() && toks[p1 + 1] == "rưỡi") {
                        std::snprintf(buf, sizeof(buf), "%lld:30", *v1);
                        out.push_back(buf);
                        i = p1 + 2;
                        continue;
                    }
                    if (p1 + 1 < toks.size() && toks[p1 + 1] == "kém") {
                        auto [mi, p2] = consume_num(p1 + 2, 3);
                        if (mi && *mi >= 1 && *mi < 60) {
                            long long nh = (*v1 - 1 + 24) % 24;
                            std::snprintf(buf, sizeof(buf), "%lld:%02lld", nh, 60 - *mi);
                            out.push_back(buf);
                            i = p2;
                            continue;
                        }
                    }
                    auto [mi, p2] = consume_num(p1 + 1, 3);
                    if (mi && *mi >= 0 && *mi < 60) {
                        std::snprintf(buf, sizeof(buf), "%lld:%02lld", *v1, *mi);
                        out.push_back(buf);
                        i = p2;
                        continue;
                    }
                }
                // Temperature: "<V> độ xê/c"
                if (toks[p1] == "độ" && p1 + 1 < toks.size() &&
                    (toks[p1 + 1] == "xê" || toks[p1 + 1] == "c" || toks[p1 + 1] == "xe")) {
                    out.push_back(std::to_string(*v1) + "°C");
                    i = p1 + 2;
                    continue;
                }
                // Percentage: "<V> phần trăm"
                if (toks[p1] == "phần" && p1 + 1 < toks.size() && toks[p1 + 1] == "trăm") {
                    out.push_back(std::to_string(*v1) + "%");
                    i = p1 + 2;
                    continue;
                }
            }
        }

        // Context-safe: preserve ordinary standalone numbers ("một cái bàn", "thứ hai")
        out.push_back(toks[i++]);
    }

    std::string res;
    for (size_t k = 0; k < out.size(); ++k) {
        if (k > 0) res.push_back(' ');
        res += out[k];
    }
    return res;
}

}  // namespace light_asr

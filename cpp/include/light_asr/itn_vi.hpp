#pragma once

#include <optional>
#include <string>
#include <vector>

namespace light_asr {

// Parse spoken Vietnamese integer phrase ("hai mốt" -> 21, "bốn lăm" -> 45, "một trăm lẻ năm" -> 105)
std::optional<long long> parse_vietnamese_int(const std::vector<std::string>& tokens);

// Context-safe Vietnamese ITN (dates, time kém/rưỡi, IoT °C/%, phone/OTP digits; preserves "một cái bàn")
std::string apply_vietnamese_itn(const std::string& text);

}  // namespace light_asr

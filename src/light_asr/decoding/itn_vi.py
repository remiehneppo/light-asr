"""Context-safe Vietnamese Inverse Text Normalization (ITN).

Handles real-world Vietnamese spoken forms safely without corrupting natural phrases:
  - Regional number shorthand: "hai mốt" -> 21, "bốn lăm" -> 45, "một trăm lẻ năm / linh năm" -> 105
  - Dates: "ngày mười sáu tháng mười một năm hai nghìn không trăm hai mươi sáu" -> "ngày 16/11/2026"
  - Time: "bảy giờ kém mười lăm" -> "6:45", "tám giờ rưỡi" -> "8:30", "ba giờ mười lăm" -> "3:15"
  - IoT units: "hai mươi lăm độ xê" -> "25°C", "năm mươi phần trăm" -> "50%"
  - Phone/OTP digit sequences (>= 6 spoken digits): "không chín tám bảy..." -> "0987..."
  - Context-safe guard: leaves standalone "một cái bàn", "thứ hai", "hai bên" untouched!
"""

from __future__ import annotations

import re

_DIGITS: dict[str, int] = {
    "không": 0, "linh": 0, "lẻ": 0,
    "một": 1, "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4, "tư": 4,
    "năm": 5, "lăm": 5, "nhăm": 5,
    "sáu": 6,
    "bảy": 7, "bẩy": 7,
    "tám": 8,
    "chín": 9,
}

_NUMBER_TOKENS = set(_DIGITS.keys()) | {"mười", "mươi", "trăm", "nghìn", "ngàn", "triệu"}


def parse_vietnamese_int(phrase: str) -> int | None:
    """Parse a Vietnamese spoken integer phrase (0 .. 999,999,999)."""
    toks = phrase.strip().lower().split()
    if not toks or not all(t in _NUMBER_TOKENS for t in toks):
        return None

    # Shorthand 2-word tens: "hai mốt" (21), "bốn lăm" (45), "hai tư" (24), "ba lăm" (35)
    if (
        len(toks) == 2
        and toks[0] in {"hai", "ba", "bốn", "năm", "sáu", "bảy", "bẩy", "tám", "chín"}
        and toks[1] in {"mốt", "tư", "lăm", "nhăm", "hai", "ba", "bốn", "sáu", "bảy", "bẩy", "tám", "chín"}
    ):
        return _DIGITS[toks[0]] * 10 + _DIGITS[toks[1]]

    # "mười" .. "mười chín"
    if toks[0] == "mười":
        if len(toks) == 1:
            return 10
        if len(toks) == 2 and toks[1] in _DIGITS:
            return 10 + _DIGITS[toks[1]]

    total = 0
    section = 0
    current = 0
    has_current = False
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "triệu":
            val = section + (current if has_current else (1 if section == 0 else 0))
            total += val * 1_000_000
            section = 0
            current = 0
            has_current = False
        elif t in {"nghìn", "ngàn"}:
            val = section + (current if has_current else (1 if section == 0 else 0))
            total += val * 1_000
            section = 0
            current = 0
            has_current = False
        elif t == "trăm":
            section += (current if has_current else 1) * 100
            current = 0
            has_current = False
        elif t == "mười":
            section += 10
            current = 0
            has_current = False
        elif t == "mươi":
            section += (current if has_current else 1) * 10
            current = 0
            has_current = False
        elif t in {"lẻ", "linh"}:
            current = 0
            has_current = False
        elif t in _DIGITS:
            d = _DIGITS[t]
            # Handle trailing shorthand like "hai nghìn hai lăm" -> 2025
            if (
                i + 1 < len(toks)
                and toks[i + 1] in {"mốt", "tư", "lăm", "nhăm"}
                and d >= 2
            ):
                section += d * 10 + _DIGITS[toks[i + 1]]
                has_current = False
                i += 1
            else:
                current = d
                has_current = True
        else:
            return None
        i += 1
    return total + section + current


_NUM_TOKEN_PAT = "(?:" + "|".join(sorted(_NUMBER_TOKENS, key=len, reverse=True)) + ")"


def _replace_dates(text: str) -> str:
    num_pat = rf"{_NUM_TOKEN_PAT}(?:\s+{_NUM_TOKEN_PAT}){{0,7}}"
    pat_full = re.compile(
        rf"\bngày\s+({num_pat}?)\s+tháng\s+({num_pat}?)\s+năm\s+({num_pat})(?=\s|$)"
    )

    def _sub_full(m: re.Match[str]) -> str:
        d = parse_vietnamese_int(m.group(1))
        mo = parse_vietnamese_int(m.group(2))
        y = parse_vietnamese_int(m.group(3))
        if d is not None and mo is not None and y is not None and 1 <= d <= 31 and 1 <= mo <= 12:
            return f"ngày {d:02d}/{mo:02d}/{y}"
        return m.group(0)

    text = pat_full.sub(_sub_full, text)

    pat_dm = re.compile(rf"\bngày\s+({num_pat}?)\s+tháng\s+({num_pat})(?=\s|$)")

    def _sub_dm(m: re.Match[str]) -> str:
        d = parse_vietnamese_int(m.group(1))
        mo = parse_vietnamese_int(m.group(2))
        if d is not None and mo is not None and 1 <= d <= 31 and 1 <= mo <= 12:
            return f"ngày {d:02d}/{mo:02d}"
        return m.group(0)

    return pat_dm.sub(_sub_dm, text)


def _replace_times(text: str) -> str:
    # "bảy giờ kém mười lăm" -> "6:45"
    num_w = rf"{_NUM_TOKEN_PAT}(?:\s+{_NUM_TOKEN_PAT}){{0,2}}"
    pat_kem = re.compile(rf"\b({num_w})\s+giờ\s+kém\s+({num_w})\b")

    def _sub_kem(m: re.Match[str]) -> str:
        h = parse_vietnamese_int(m.group(1))
        mi = parse_vietnamese_int(m.group(2))
        if h is not None and mi is not None and 0 <= h <= 24 and 1 <= mi < 60:
            nh = (h - 1) % 24
            return f"{nh}:{60 - mi:02d}"
        return m.group(0)

    text = pat_kem.sub(_sub_kem, text)

    # "tám giờ rưỡi" -> "8:30"
    pat_ruoi = re.compile(rf"\b({num_w})\s+giờ\s+rưỡi\b")

    def _sub_ruoi(m: re.Match[str]) -> str:
        h = parse_vietnamese_int(m.group(1))
        if h is not None and 0 <= h <= 24:
            return f"{h}:30"
        return m.group(0)

    text = pat_ruoi.sub(_sub_ruoi, text)

    # "ba giờ mười lăm" -> "3:15"
    pat_hm = re.compile(rf"\b({num_w})\s+giờ\s+({num_w})\b")

    def _sub_hm(m: re.Match[str]) -> str:
        h = parse_vietnamese_int(m.group(1))
        mi = parse_vietnamese_int(m.group(2))
        if h is not None and mi is not None and 0 <= h <= 24 and 0 <= mi < 60:
            return f"{h}:{mi:02d}"
        return m.group(0)

    return pat_hm.sub(_sub_hm, text)


def _replace_iot_units(text: str) -> str:
    num_w = rf"{_NUM_TOKEN_PAT}(?:\s+{_NUM_TOKEN_PAT}){{0,3}}"

    # Temperature: "hai mươi lăm độ xê" / "hai lăm độ c" -> "25°C"
    pat_temp = re.compile(rf"\b({num_w})\s+độ\s+(?:xê|c|xe)\b")

    def _sub_temp(m: re.Match[str]) -> str:
        v = parse_vietnamese_int(m.group(1))
        return f"{v}°C" if v is not None else m.group(0)

    text = pat_temp.sub(_sub_temp, text)

    # Percentage: "năm mươi phần trăm" -> "50%"
    pat_pct = re.compile(rf"\b({num_w})\s+phần\s+trăm\b")

    def _sub_pct(m: re.Match[str]) -> str:
        v = parse_vietnamese_int(m.group(1))
        return f"{v}%" if v is not None else m.group(0)

    return pat_pct.sub(_sub_pct, text)


def _replace_digit_sequences(text: str, min_digits: int = 6) -> str:
    """Convert long spoken digit runs (phone numbers / OTPs) to compact digits."""
    toks = text.split()
    out: list[str] = []
    i = 0
    single_digits = {"không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "bẩy", "tám", "chín"}
    while i < len(toks):
        if toks[i] in single_digits:
            j = i
            while j < len(toks) and toks[j] in single_digits:
                j += 1
            if (j - i) >= min_digits:
                out.append("".join(str(_DIGITS[t]) for t in toks[i:j]))
            else:
                out.extend(toks[i:j])
            i = j
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def apply_vietnamese_itn(text: str) -> str:
    """Apply context-safe Vietnamese ITN rules without corrupting ordinary phrases."""
    s = re.sub(r"\s+", " ", text).strip()
    if not s:
        return s
    s = _replace_dates(s)
    s = _replace_times(s)
    s = _replace_iot_units(s)
    s = _replace_digit_sequences(s, min_digits=6)
    return s

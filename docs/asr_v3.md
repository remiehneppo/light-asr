# ĐẶC TẢ KỸ THUẬT KIẾN TRÚC LIGHT VIETNAMESE ASR v3 (~8.0M THAM SỐ — TỐI ƯU RKNPU2 RV1106 & PHOWHISPER-LARGE KD)

> Bản cập nhật v3 hiệu đính toàn diện từ [asr_v2.md](file:///home/tieubaoca/AI/light-asr/docs/asr_v2.md): sửa lỗi toán học Dual-Band Mel (`n_fft=512`), độ trễ thuật toán streaming, tầng cổ chai `6.25Hz` suy biến, số lượng ký tự tiếng Việt NFC, Cross-Layer Equalization trên `SiLU`, Blank-Frame Dominance trong CTC-KD, và nâng cấp toàn bộ chuỗi Pre/Post-inference.

---

## 1. Mục tiêu hệ thống & Ràng buộc phần cứng đích

* **Phần cứng mục tiêu:** Rockchip RV1106 / Luckfox Pico Pro-Max (Single-core ARM Cortex-A7 @ 1.2GHz có NEON, NPU RKNPU2 4.0: **0.5 TOPS INT8** trên RV1106G2 / **1.0 TOPS INT8** trên RV1106G3, RAM 128–256MB DDR3L 16-bit).
* **Kiểm thử giai đoạn đầu:** Chạy kiểm định toàn trình trên CPU **x86_64** (`ONNX Runtime` Python & C++17) + **RKNN-Toolkit2 PC Simulator (`target='rv1106'`)**.
* **Chỉ số KPI:**
  * Tổng tham số Student: **`~8.01M`** (INT8 `.rknn` $\le 8.5\text{ MB}$).
  * Tổng RAM hệ thống (NPU CMA + KenLM `mmap` + Trie + C++ runtime): **`< 18 MB`**.
  * Độ trễ thuật toán streaming (`stride=160ms`, `lookahead=80ms`): trung bình **`160 ms`**, tối đa (chữ đầu tiên) **`240 ms`** (tổng thực tế **`< 250–270 ms`**).
  * Hiệu năng thực thi trên RV1106: **`RTF < 0.05`** trên NPU (~8ms/chunk 160ms, bị giới hạn bởi băng thông DDR3L ~1.5 GB/s thay vì TOPS), **0% CPU fallback**.

---

## 2. Kiến trúc lõi đề xuất: `2D-Stem 2-Scale Stateful Gated-Branchformer + SC-CTC` (~8.01M)

Loại bỏ hoàn toàn `Multi-Head Self-Attention` động (nguy cơ CPU fallback & outlier INT8 trên RV1106) và tầng `6.25Hz` suy biến (`T=6`), sử dụng **100% toán tử NPU-native (`Conv2d + BN folded + Add + Mul + SiLU/ReLU + Concat/Slice`)**.

### 2.1. Đầu vào âm học & 2D Time-Frequency Stem
* **Đặc trưng đầu vào:** **80 kênh Log-Mel chuẩn (`40–7600 Hz`, cửa sổ 25ms / `n_fft=512`, hop 10ms)** — phân bổ tự nhiên 16 bộ lọc dưới 500Hz khớp đúng 14.4 bin FFT độc lập (không tạo bộ lọc rỗng như Dual-Band 32 kênh ở `n_fft=512`).
* **Định dạng Tensor 4D:** **`[1, 1, 80, 27]`** (`left_overlap=3` + `stride=16` + `lookahead=8` frames @ 100Hz).
  * `Conv2d(1→32, k=3×3, s=2, pad=(1,0))` $\rightarrow$ `[1, 32, 40, 13]` *(ngay lớp đầu đã căn chỉnh `C=32` chuẩn `NC1HWC2` và giữ bất biến dịch tần số cho đường cong $F_0$ giọng nam/nữ)*.
  * `Conv2d(32→32, k=3×3, s=2, pad=(1,0))` $\rightarrow$ `[1, 32, 20, 6]` *(giảm mẫu chính xác **4x = 25Hz**, gồm `4` frames stride + `2` frames lookahead, 0 zero-padding ở biên thời gian)*.
  * `DWConv2d(32, k=3×1, s=(2,1), pad=(1,0)) + PWConv2d(32→32)` $\rightarrow$ `[1, 32, 10, 6]` $\rightarrow$ Reshape `[1, 320, 1, 6]` $\rightarrow$ `PWConv2d(320→192)` $\rightarrow$ `[1, 192, 1, 6]`.

### 2.2. Khối Stateful Gated-Branchformer (DFSMN-Conv + Causal EMA-SE)
Mỗi khối gồm 2 nhánh song song hoạt động trên tensor 4D `[B, C, 1, T]` với toàn bộ chiều ẩn chia hết cho 32:
1. **Nhánh 1 (Local Acoustic):** `PW(d→d) → Causal DW-Conv2d(1×9) → PW(d→d)` (cache `8` frames).
2. **Nhánh 2 (Long-Range Context / Gated DFSMN):** `PW(d→2d) [GLU] → Causal Dilated DW-Conv2d(1×7, dil=2) → PW(d→d)` (cache `12` frames).
3. **Hợp nhất & Điều biến ngữ cảnh:** `Concat(2d) → Causal DW-Conv2d(1×3) [cache 2×2] → PW(2d→d) → Causal EMA-SE` (tính EMA trên đoạn cố định bằng ma trận trọng số hằng số — không có vòng lặp động khi export ONNX).
4. **Feed-Forward Network:** `PW(d→3d) → SiLU → PW(3d→d)` + Residual Scaling.

### 2.3. Bảng phân bổ tham số chính xác (`V = 256` SentencePiece BPE NFC)

| Tầng (Stage) | Cấu hình khối (Conv2d + BN Folded) | Nhịp khung | Dim / FFN | Tham số |
|---|---|---|---|---|
| **0. 2D T-F Stem** | 2× `Conv2d(3×3, s=2)` + `DW(3×1, s=2,1)` + `PW(320→192)` | 25Hz | 32 $\rightarrow$ 192 | **0.07M** |
| **1. Stack 1** | 3 khối Stateful Gated-Branchformer | 25Hz | 192 / 576 | **1.51M** |
| **2. Stack 2** | Downsample 2x + 5 khối Stateful Gated-Branchformer + Upsample 2x | 12.5Hz | 256 / 768 | **4.65M** |
| **3. Stack 3** | Skip Add từ Stack 1 + 3 khối Stateful Gated-Branchformer | 25Hz | 192 / 576 | **1.51M** |
| **4. SC-CTC & Head** | 2 nhánh Self-Conditioned CTC (cuối S1, giữa S2) + Final Head | 25Hz | 192 $\rightarrow$ 256 | **0.28M** |
| **Tổng cộng** | **2-Input / 2-Output (`mel_chunk` + `state_in` 59KB INT8)** | **25Hz** | — | **8.01M** |

* **Single Packed State Tensor:** Toàn bộ bộ đệm 11 khối (`6×192 + 5×256 = 2432` kênh × `25` cột = 24 cột conv cache + 1 cột EMA state) được gộp thành **1 tensor 4D duy nhất `[1, 2432, 1, 25]` (~59.4 KB ở INT8)**.
* **Quy tắc cắt trạng thái:** `state_out` luôn cắt tại mốc kết thúc **đoạn `stride`** (frame 4 @ 25Hz, frame 2 @ 12.5Hz), không cắt sau `lookahead` $\Rightarrow$ đảm bảo tương đương toán học bit-exact (`max_abs_diff < 1e-4`) giữa chế độ streaming và offline causal!
* **Vùng cảm thụ lịch sử:** Tích lũy liên tục qua cache đạt **`> 5–7 giây`** thay vì bị cắt cụt ở 320ms.

---

## 3. Tokenizer Tiếng Việt (SentencePiece BPE-256 NFC)

* Chuẩn hóa Unicode **NFC nghiêm ngặt**, chuẩn hóa vị trí dấu thanh nhất quán, giữ đủ **89 chữ cái tiếng Việt** (`29` cơ sở + `12 × 5 = 60` nguyên âm có dấu) + **4 chữ ngoại lai (`f, j, w, z`)**.
* **SentencePiece BPE `V = 256`** (`ID 0 = <blank>`, `ID 1 = <unk>`, chia hết cho 32): loại bỏ hoàn toàn nhập nhằng tách chuỗi của bộ ký tự+vần ghép thủ công, rút ngắn độ dài chuỗi CTC ~35–45% và chỉ tiêu tốn `192 × 256 = 0.049M` tham số ở lớp Head.

---

## 4. Chiến lược Huấn luyện & Chưng cất từ `vinai/PhoWhisper-large` (800–900h Audio Thô)

Do `PhoWhisper-large` là mô hình **AED (50Hz, 51.865 tokens)** trong khi Student là **Stateful CTC (25Hz, 256 BPE)**, hệ thống sử dụng đường ống chưng cất 3 bước tối ưu cho **1 GPU RTX 5060 Ti 16GB**:

1. **Bước 1 — VAD Pre-Segmentation & Resumable Pseudo-Labeling:**
   * Cắt 800–900h audio thô thành các đoạn sạch **`1.5s–15s`** (16kHz mono) qua VAD.
   * Chạy `vinai/PhoWhisper-large` theo shard có checkpoint/resume, áp dụng **Anti-Hallucination Filter** (`compression_ratio`, `no_speech_prob`, `avg_logprob`, tốc độ âm tiết/giây) và lưu `confidence_weight`.
2. **Bước 2 — Huấn luyện CTC Bridge Head trên Frozen `PhoWhisper-large` Encoder (2–4 epochs):**
   * Đóng băng `PhoWhisper-large.encoder` (`d=1280`, 32 layers, ~1.27 GB VRAM ở BF16), bật **Dynamic Length Bucketing** để giảm 4–6x chi phí Self-Attention thay vì pad cứng 30s.
   * Gắn **CTC Bridge Adapter (~3.5M params)** hạ 50Hz $\rightarrow$ 25Hz và chiếu ra `V = 256` tokens.
3. **Bước 3 — Online Clean-Teacher / Noisy-Student KD + QAT-KD:**
   * Teacher chạy trên **audio sạch** (`BF16`, `torch.no_grad()`), Student nhận **audio nhiễu/augment** (`MUSAN + RIR + SpeedPerturb + Gain ±15dB + SpecAugment`).
   * **Hàm mất mát tổng hợp:**
     $$\mathcal{L}_{\text{Total}} = \lambda_{\text{ctc}}(\mathcal{L}_{\text{CTC}}^{\text{final}} + 0.3\mathcal{L}_{\text{CTC}}^{\text{sc1}} + 0.3\mathcal{L}_{\text{CTC}}^{\text{sc2}}) + \lambda_{\text{feat}}\mathcal{L}_{\text{Cosine-Feat}} + \lambda_{\text{kl}}\mathcal{L}_{\text{BlankAware-ShiftKL}}$$
     * `Cosine-Feat`: căn chỉnh hướng biểu diễn tầng ẩn Student (`H_s2, H_s3`) với tầng 16 & 32 của `PhoWhisper-large` Encoder (kháng bão hòa INT8).
     * `BlankAware-ShiftKL`: giảm trọng số frame blank xuống `0.1x` (non-blank `1.0x`) + chấp nhận lệch pha phát xung $\tau \in \{0, +1, +2\}$ frames giữa Teacher non-causal và Student causal+80ms.
   * **QAT-KD (20% epochs cuối):** BN Folding $\rightarrow$ **LSQ+/FakeQuantize** (Per-Channel Symmetric INT8 Weights, Per-Tensor Asymmetric INT8 Activations; **bỏ CLE** vì `SiLU` không đồng nhất tỷ lệ dương); hỗ trợ tùy chọn `cached_topk` (~1.8GB cho 850h) để tăng tốc QAT 3–4x.

---

## 5. Pipeline Inference Toàn trình (Pre-Inference & Post-Inference)

### 5.1. Pre-Inference (CPU)
1. **DSP Front-end:** DC Offset Removal $\rightarrow$ IIR High-Pass Filter 60Hz (lọc nhiễu điện lưới 50Hz VN & tiếng gió) $\rightarrow$ Soft Peak Limiter (chống clipping méo $F_0$).
2. **2-Stage VAD Gate:** `Energy Gate` $\rightarrow$ **`TEN-VAD`** (~306KB) kèm **Pre-roll Ring Buffer 250ms** (không cắt cụt phụ âm bật hơi vô thanh *p, t, k, th, kh, ph, s, x*) và **Hangover Timer 500ms** (không ngắt nhầm khi nghẽn thanh môn thanh *nặng/ngã*).
3. **Incremental 80-Mel + Streaming Norm:** Chỉ tính FFT/Mel cho **16 frames mới (160ms)** mỗi bước; dùng **Global Static CMVN** (gộp thẳng vào bước lượng tử hóa INT8 đầu vào) hoặc **PCEN** cho môi trường far-field/nhiễu nặng.
4. **Zero-Copy Ping-Pong CMA:** Ghi thẳng `mel_chunk [1,1,80,27]` vào bộ nhớ CMA và tráo 2 con trỏ `state_A`/`state_B` (~59KB, `0 byte memcpy`).

### 5.2. Post-Inference (CPU)
1. **INT8 Blank Skipping (bảo toàn `saw_blank`) + Blank Bias:** Kiểm tra ngưỡng blank ngay trên số nguyên trước Dequantize/Softmax; **luôn giữ cờ `saw_blank`** để không gộp nhầm 2 token giống nhau liên tiếp; bù `blank_bias` (`-0.2..-0.5`) giảm lỗi xóa từ ngắn sau INT8.
2. **CTC Prefix Beam Search (`K = 12–16`) + Top-M Pruning (`M = 6–8`):** Đủ không gian cho 6 thanh điệu tiếng Việt trước khi chạm mốc KenLM.
3. **Soft Lexicon Trie + `mmap` Syllable 3-gram KenLM:** ~6.800 âm tiết VN + ~1.000 từ vay mượn phổ biến (*wifi, zalo, bluetooth...*) + nhánh thoát OOV có phạt (`oov_penalty`), nạp KenLM lượng tử hóa 8-bit (`< 3MB`) qua `mmap` Read-Only.
4. **ContextGraph Aho-Corasick (Failure Rollback):** Cộng thưởng hotword theo từng bước và **trừ trả toàn bộ điểm thưởng tiền tố khi rẽ sang `failure_link`** để chống false-trigger.
5. **Local Agreement + Hybrid Endpointing (3 luật) + Context-Safe Vietnamese ITN:** Chống nhấp nháy dấu ở partial text; chốt câu kết hợp VAD silence + CTC blank frames; chuyển đổi số/ngày/giờ/SĐT/đơn vị đo an toàn ngữ cảnh và chuẩn hóa dấu thanh nhất quán.

# Light Vietnamese ASR (~8.08M) — Rockchip RV1106 & x86 CPU

Hệ thống nhận dạng giọng nói tiếng Việt streaming thời gian thực cỡ nhỏ (**`8.084M` tham số**, `2D-Stem 2-Scale Stateful Gated-Branchformer + Self-Conditioned CTC`, `V = 256` SentencePiece BPE NFC), chưng cất tri thức 3 tầng từ **`vinai/PhoWhisper-large` (BF16)**, lượng tử hóa QAT-KD và triển khai C++17 toàn trình.

* **Kiến trúc 100% NPU-native:** Chỉ dùng `Conv2d (BN-folded) + Add + Mul + SiLU` — **0** `MatMul`, `Attention`, `LayerNorm`, `Pad`, `Identity`.
* **Streaming độ trễ thấp:** Input tĩnh `mel_chunk [1, 1, 80, 27]` + `state_in [1, 2624, 1, 25]` (~64.1 KB INT8) $\rightarrow$ `logits [1, 256, 1, 4]` (`160 ms` stride + `80 ms` lookahead).
* **Gọn nhẹ & nhanh:** ONNX INT8 **`8.2 MB`**, tốc độ x86 CPU **RTF ~`0.037–0.044`** (nhanh hơn thời gian thực ~23–27x).
* **GPU Batch Frontend (`torchaudio` + FFT CUDA):** Toàn bộ HPF 60Hz, Speed Perturb, Noise/RIR/Gain, SpecAugment và Dual Log-Mel chạy dạng batch trên GPU (nhanh hơn `6x` so với CPU DataLoader, giữ CPU nhẹ).

Xem đặc tả kiến trúc chi tiết tại [docs/asr_v3.md](docs/asr_v3.md).

---

## 1. Yêu cầu hệ thống & Cài đặt môi trường

* **Huấn luyện:** Linux + GPU NVIDIA hỗ trợ BF16 (khuyến nghị `>= 12–16 GB VRAM`, đã kiểm chứng trên **RTX 5060 Ti 16GB** dùng tối đa ~`3.5–7 GB VRAM`), RAM `>= 16 GB`.
* **Python:** `3.12` quản lý bằng `uv`.

```bash
# 1. Cài môi trường chính (PyTorch CUDA 12.8 + ONNX Runtime + Transformers + Dev + KenLM)
uv sync --extra dev --extra kenlm --python /usr/bin/python3

# 2. (Tùy chọn) Môi trường riêng cho RKNN-Toolkit2 Simulator (target=rv1106)
uv venv .venv-rknn --python /usr/bin/python3
uv pip install --python .venv-rknn/bin/python "rknn-toolkit2>=2.3.0" pyyaml numpy
```

### Biến môi trường khuyến nghị khi huấn luyện dài (chống tràn RAM & CPU)
Trước khi chạy các lệnh ở Mục 3, nên thiết lập 4 biến môi trường sau trong shell:

```bash
export MALLOC_ARENA_MAX=2        # Tránh glibc phình RAM trên tiến trình chạy nhiều giờ
export OMP_NUM_THREADS=1         # Không để mỗi worker DataLoader mở 12+ luồng CPU
export OPENBLAS_NUM_THREADS=1
export HF_HUB_DISABLE_XET=1      # Tránh lỗi treo khi tải weight PhoWhisper-large từ HuggingFace
```

---

## 2. Chuẩn bị dữ liệu & Định dạng Manifest

Hệ thống đọc danh sách audio theo định dạng **JSONL** (mỗi dòng 1 JSON object):

```json
{"audio_path": "/abs/path/to/clip_0001.wav", "duration": 6.42, "text": "", "split": "train"}
```

* Hỗ trợ cả khóa `audio_path` lẫn `audio_filepath` (đường dẫn tuyệt đối hoặc tương đối kết hợp cờ `--audio-root`).
* Yêu cầu âm thanh: **16 kHz, mono, PCM16** (`.wav` / `.flac`), độ dài khuyến nghị **`1.5s – 20.0s`**.
* **Tùy chọn tăng sức bền môi trường thực tế:** Nếu dữ liệu gốc quá sạch (kiểu tách vocal phòng thu), nên chuẩn bị thêm 2 thư mục âm thanh nền (`.wav`/`.flac`):
  * `--noise-dir`: tập nhiễu nền (ví dụ **MUSAN** `noise` + `babble`).
  * `--rir-dir`: tập đáp ứng xung phòng vang (ví dụ **OpenSLR28 RIR**).

---

## 3. Quy trình Huấn luyện đầy đủ (End-to-End)

### Bước 1 — VAD Pre-Segmentation *(bỏ qua nếu dữ liệu đã cắt sẵn thành clip `1.5s–20s`)*
Cắt các file audio dài (podcast, radio, video...) thành các đoạn nói ngắn 16kHz mono kèm `manifest.jsonl`:

```bash
uv run python scripts/02a_segment_audio.py \
  --input-dir /path/to/raw_audio \
  --output-dir data/segments_16k \
  --manifest data/raw_manifest.jsonl \
  --min-sec 1.5 \
  --max-sec 15.0
```

---

### Bước 2 — Gắn nhãn giả (Pseudo-Labeling) bằng `vinai/PhoWhisper-large` (BF16)
Script tự động chạy theo shard (`2,000` clip/shard), lưu tiến độ để **resume ngay nếu bị ngắt**, và lọc chống ảo giác Whisper (lọc `compression_ratio`, `avg_logprob`, tốc độ âm tiết và lặp 1/2/3-gram).

> **Mẹo an toàn RAM cho bộ 100h–900h:** Dùng `--max-shards-per-run 2` trong vòng lặp `while` để tiến trình thoát sạch sau mỗi 2 shard giúp HĐH thu hồi 100% RAM.

```bash
# 2A. Gắn nhãn tập train (chạy vòng lặp an toàn RAM, tự dừng khi đủ shard)
while true; do
  uv run python scripts/03_pseudo_label.py \
    --input-manifest data/raw_manifest.jsonl \
    --output-manifest data/train_labeled.jsonl \
    --shard-dir data/pseudo_shards_train \
    --split train \
    --batch-size 8 \
    --max-shards-per-run 2
  # Kiểm tra đã xuất xong file output cuối cùng chưa
  [ -f data/train_labeled.jsonl ] && break
done

# 2B. Gắn nhãn tập val & test (có thể lấy mẫu đều 2,000 câu bằng --max-samples + --uniform-sample)
uv run python scripts/03_pseudo_label.py \
  --input-manifest data/raw_manifest.jsonl \
  --output-manifest data/val_labeled.jsonl \
  --shard-dir data/pseudo_shards_val \
  --split val \
  --max-samples 2000 --uniform-sample

uv run python scripts/03_pseudo_label.py \
  --input-manifest data/raw_manifest.jsonl \
  --output-manifest data/test_labeled.jsonl \
  --shard-dir data/pseudo_shards_test \
  --split test \
  --max-samples 2000 --uniform-sample
```

*(Nếu `raw_manifest.jsonl` dùng đường dẫn tương đối, thêm cờ `--audio-root /path/to/audio_root`.)*

---

### Bước 3 — Tạo Tokenizer BPE-256 NFC, Soft Lexicon Trie & Global CMVN
Sinh bộ từ vựng SentencePiece `V=256` chuẩn hóa NFC tiếng Việt, từ điển `soft_lexicon_vi.txt` (tự lọc phụ âm đơn vô nghĩa) và thống kê `cmvn.npz`:

```bash
uv run python scripts/02b_prepare_tokenizer.py \
  --manifest data/train_labeled.jsonl \
  --out-dir assets/exp_900h \
  --vocab-size 256 \
  --cmvn-utts 4000
```

Đầu ra tại `assets/exp_900h/`: `vi_bpe_256.model`, `vi_bpe_256.vocab.txt`, `soft_lexicon_vi.txt`, `cmvn.npz`.

---

### Bước 4 — Huấn luyện CTC Bridge Head (~3.5M) trên Frozen `PhoWhisper-large` Encoder
Khóa hoàn toàn `PhoWhisper-large.encoder` (BF16) và chỉ train đầu nối CTC (~3.5M tham số) hạ `50Hz → 25Hz` để xuất teacher logits BPE-256 cho bước chưng cất:

```bash
uv run python scripts/04_train_bridge.py \
  --train-manifest data/train_labeled.jsonl \
  --val-manifest data/val_labeled.jsonl \
  --tokenizer assets/exp_900h/vi_bpe_256.model \
  --config configs/distill_phowhisper.yaml \
  --out-ckpt checkpoints/exp_900h/phowhisper_large_ctc_bridge.pt \
  --epochs 4 \
  --batch-max-seconds 280 \
  --num-workers 2
```

* **Peak VRAM:** ~`2–3 GB` (RTX 5060 Ti). Tự động lưu checkpoint có `val_greedy_WER` tốt nhất.

---

### Bước 5 — Huấn luyện Student `8.08M` bằng Online 3-Level KD (Clean-Teacher / Noisy-Student)
Chưng cất đồng thời 3 tầng: **SC-CTC** + **Cosine Feature KD** (tầng 16 & 32 của PhoWhisper) + **Blank-Aware Shift-Tolerant Delayed-KD KL** ($\tau \in \{0, 1, 2\}$). Toàn bộ Augmentation & Log-Mel chạy trên GPU.

```bash
uv run python scripts/05_train_student_kd.py \
  --train-manifest data/train_labeled.jsonl \
  --val-manifest data/val_labeled.jsonl \
  --tokenizer assets/exp_900h/vi_bpe_256.model \
  --cmvn assets/exp_900h/cmvn.npz \
  --bridge-ckpt checkpoints/exp_900h/phowhisper_large_ctc_bridge.pt \
  --model-config configs/model_branchformer_8m.yaml \
  --distill-config configs/distill_phowhisper.yaml \
  --out-dir checkpoints/exp_900h/student_fp32_kd \
  --epochs 30 \
  --batch-max-seconds 280 \
  --num-workers 2
# Tùy chọn thêm nhiễu thực tế & phòng vang (khuyến nghị mạnh cho mic nhúng):
#   --noise-dir /path/to/musan/noise \
#   --rir-dir /path/to/RIRS_NOISES/simulated_rirs
```

* **Tiếp tục train nếu bị gián đoạn (Resume):** Thêm `--resume checkpoints/exp_900h/student_fp32_kd/latest.pt` (khôi phục đầy đủ `model`, `ema`, `criterion`, `optimizer`, `scheduler`, `epoch`).
* **Checkpoints được lưu:** `best.pt` (theo `val_ema_WER`), `latest.pt`, và snapshot mỗi 5 epoch (`student_kd_ep05.pt`, ...).

---

### Bước 6 — Lượng tử hóa QAT-KD & Xuất Streaming ONNX (`31 MB` FP32 & `8.2 MB` INT8)
Thực hiện **BatchNorm Folding** + **FakeQuantize khớp RKNPU2** (Per-Channel Symmetric INT8 Weights, Per-Tensor Asymmetric INT8 Activations), fine-tune dưới sự dẫn dắt của Teacher rồi tự động xuất đồ thị ONNX tĩnh 2-in/2-out:

```bash
uv run python scripts/06_train_qat_kd.py \
  --train-manifest data/train_labeled.jsonl \
  --val-manifest data/val_labeled.jsonl \
  --tokenizer assets/exp_900h/vi_bpe_256.model \
  --cmvn assets/exp_900h/cmvn.npz \
  --student-ckpt checkpoints/exp_900h/student_fp32_kd/best.pt \
  --bridge-ckpt checkpoints/exp_900h/phowhisper_large_ctc_bridge.pt \
  --out-dir checkpoints/exp_900h/student_qat_kd \
  --epochs 6 \
  --batch-max-seconds 280 \
  --num-workers 2
```

Đầu ra tại `checkpoints/exp_900h/student_qat_kd/`:
* `student_qat_best.pt`: Trọng số PyTorch QAT tốt nhất.
* `student_qat_streaming.onnx` (`~31 MB`): ONNX FP32 tĩnh (dùng làm đầu vào biên dịch RKNN RV1106).
* `student_qat_streaming_int8_x86.onnx` (`~8.2 MB`): ONNX INT8 chạy trực tiếp trên x86 CPU.

---

### Bước 7 — Đánh giá Streaming WER / CER / RTF (Greedy, Soft Trie & KenLM 3-gram)

```bash
# 7A. Streaming Greedy (nhanh nhất, không dùng LM)
uv run python scripts/07_eval_streaming.py \
  --manifest data/test_labeled.jsonl \
  --onnx checkpoints/exp_900h/student_qat_kd/student_qat_streaming_int8_x86.onnx \
  --tokenizer assets/exp_900h/vi_bpe_256.model \
  --cmvn assets/exp_900h/cmvn.npz \
  --mode greedy \
  --threads 4

# 7B. Streaming Beam Search K=14 + KenLM 3-gram (khuyến nghị, giảm mạnh WER/CER)
uv run python scripts/07_eval_streaming.py \
  --manifest data/test_labeled.jsonl \
  --onnx checkpoints/exp_900h/student_qat_kd/student_qat_streaming_int8_x86.onnx \
  --tokenizer assets/exp_900h/vi_bpe_256.model \
  --cmvn assets/exp_900h/cmvn.npz \
  --kenlm /path/to/vietnamese_3gram.bin \
  --mode beam \
  --beam-width 14 \
  --lm-weight 0.45 \
  --word-bonus 2.8 \
  --threads 4
# Tùy chọn: --lexicon assets/exp_900h/soft_lexicon_vi.txt --apply-itn --hotwords "bật đèn" "tắt điều hoà"
```

---

## 4. Tùy chỉnh cấu hình & Gợi ý cho tập 800–900 giờ

Toàn bộ hyperparameter được gom tập trung trong 3 file YAML:
* [configs/model_branchformer_8m.yaml](configs/model_branchformer_8m.yaml): cấu trúc 3 stage, số kênh, kernel size, `vocab_size=256`.
* [configs/distill_phowhisper.yaml](configs/distill_phowhisper.yaml): thông số Pseudo-Label, Bridge (`batch_max_seconds: 280`), Student KD (`epochs: 30`, `batch_max_seconds: 280`, `lr: 8e-4`, trọng số loss `ctc/feat/kl`), QAT (`epochs: 6`, `lr: 8e-5`) và Augmentation.
* [configs/export_rv1106.yaml](configs/export_rv1106.yaml): cấu hình biên dịch RKNN `target=rv1106`.

| Giai đoạn (ước tính cho 900h trên RTX 5060 Ti 16GB) | `--batch-max-seconds` | Epochs khuyến nghị | Peak VRAM | Thời gian ước tính |
|---|---:|---:|---:|---:|
| Pseudo-labeling (`PhoWhisper-large` BF16) | `batch_size=8` | 1 lượt | ~`5 GB` | ~14–18 giờ |
| CTC Bridge Head | `280` | `4` | ~`2.5 GB` | ~1.5–2 giờ |
| Student 8.08M Online KD (GPU Frontend) | `280–320` | `25–35` | ~`4–6 GB` | ~8–12 giờ |
| QAT-KD + ONNX Export | `280` | `4–6` | ~`4–6 GB` | ~1–1.5 giờ |

> Nếu chạy trên GPU ít VRAM hơn (8–12 GB), chỉ cần hạ `--batch-max-seconds` xuống `140–180`.

---

## 5. Biên dịch RKNN (RV1106) & Runtime C++17

### Chuyển đổi ONNX $\rightarrow$ RKNN cho Rockchip RV1106
```bash
.venv-rknn/bin/python -m light_asr.export.convert_rknn \
  --onnx checkpoints/exp_900h/student_qat_kd/student_qat_streaming.onnx \
  --rknn checkpoints/exp_900h/student_qat_kd/student_8m_rv1106.rknn \
  --config configs/export_rv1106.yaml
```
*(Khi triển khai KenLM trên RV1106 RAM 128–256 MB, hãy prune file 3-gram xuống ~`3–5 MB` bằng `lmplz --prune 0 2 5` + `build_binary -q 8 -b 8 trie`.)*

### Build & Test Runtime C++17
```bash
# Build & chạy CTest trên x86_64
cmake -S cpp -B cpp/build -DLIGHT_ASR_BACKEND=ONNX_HOST -DBUILD_TESTING=ON
cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure

# Cross-compile cho Luckfox Pico RV1106:
# cmake -S cpp -B cpp/build-rv1106 -DLIGHT_ASR_BACKEND=RKNN_RV1106 \
#   -DRKNN_SDK_DIR=/path/to/rknpu2_rv1106 \
#   -DCMAKE_CXX_COMPILER=arm-rockchip830-linux-uclibcgnueabihf-g++
```

---

## 6. Kiểm thử tự động & Smoke Test

```bash
# Lint & Unit Tests (Frontend CPU/GPU parity < 1e-4, Streaming == Offline, KD Losses, Decoder/KenLM/ITN, ONNX)
uv run ruff check src/ scripts/ tests/
uv run pytest tests/ -v

# Smoke Test nhanh: kiểm tra số tham số 8.08M, BN folding, xuất ONNX tĩnh & đo RTF x86
uv run python scripts/01_smoke_test_rknn.py --config configs/model_branchformer_8m.yaml
```

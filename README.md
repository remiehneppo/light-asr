# Light Vietnamese ASR (~8.0M) — Rockchip RV1106 & x86 CPU

Hệ thống nhận dạng giọng nói tiếng Việt thời gian thực cỡ nhỏ (**~8.01M tham số**, `2D-Stem 2-Scale Stateful Gated-Branchformer + Self-Conditioned CTC`, `V = 256` SentencePiece BPE NFC), chưng cất tri thức trực tiếp từ **`vinai/PhoWhisper-large`** (Frozen Encoder Feature KD + CTC Bridge Adapter + Clean-Teacher / Noisy-Student), lượng tử hóa QAT-KD và triển khai C++17 toàn trình.

Xem đặc tả thiết kế đầy đủ tại [docs/asr_v3.md](docs/asr_v3.md).

## 1. Cài đặt môi trường (`uv`, Python 3.12)

```bash
# Môi trường chính (PyTorch CUDA 12.8 cho RTX 5060 Ti + ONNX Runtime + Transformers)
uv sync --extra dev --python /usr/bin/python3

# (Tùy chọn) Môi trường riêng cho RKNN-Toolkit2 Simulator target=rv1106
uv venv .venv-rknn --python /usr/bin/python3
uv pip install --python .venv-rknn/bin/python "rknn-toolkit2>=2.3.0" pyyaml numpy
```

## 2. Kiểm thử nhanh & Hardware Smoke Test (CPU x86)

```bash
# Chạy toàn bộ Python unit tests (Frontend, Streaming == Offline < 1e-4, PhoWhisper KD, Decoder/ITN, ONNX)
uv run pytest tests/ -v

# Pha 0 Smoke Test: đo parameter budget, BN folding, xuất ONNX tĩnh 2-in/2-out & đo x86 INT8 RTF
uv run python scripts/01_smoke_test_rknn.py --config configs/model_branchformer_8m.yaml

# Chuyển đổi & mô phỏng lượng tử hóa RV1106 trên PC Simulator (trong .venv-rknn)
.venv-rknn/bin/python -m light_asr.export.convert_rknn \
  --onnx outputs/smoke_test/student_8m_streaming_fp32.onnx \
  --rknn outputs/smoke_test/student_8m_rv1106.rknn
```

## 3. Quy trình Huấn luyện trên 800–900 giờ Audio thô với `PhoWhisper-large`

```bash
# Bước 1: VAD Pre-Segmentation (cắt audio thô thành đoạn 1.5s–15s, 16kHz mono PCM16)
uv run python scripts/02a_segment_audio.py \
  --input-dir /path/to/raw_audio_850h \
  --output-dir data/segments_16k \
  --manifest data/segments_manifest.jsonl

# Bước 2: Tạo Pseudo-Label bằng vinai/PhoWhisper-large (resumable theo shard + lọc chống ảo giác)
uv run python scripts/03_pseudo_label.py \
  --input-manifest data/segments_manifest.jsonl \
  --output-manifest data/train_labeled.jsonl \
  --shard-dir data/pseudo_shards

# Bước 3: Train SentencePiece BPE-256 NFC & Soft Lexicon Trie
uv run python scripts/02b_prepare_tokenizer.py \
  --manifest data/train_labeled.jsonl \
  --out-dir assets/tokenizer

# Bước 4: Train CTC Bridge Head (~3.5M) trên Frozen PhoWhisper-large Encoder (2–4 epochs, BF16)
uv run python scripts/04_train_bridge.py \
  --train-manifest data/train_labeled.jsonl \
  --tokenizer assets/tokenizer/vi_bpe_256.model \
  --out-ckpt checkpoints/phowhisper_large_ctc_bridge.pt

# Bước 5: Train Student 8.01M (Online Clean-Teacher PhoWhisper-large / Noisy-Student KD)
uv run python scripts/05_train_student_kd.py \
  --train-manifest data/train_labeled.jsonl \
  --tokenizer assets/tokenizer/vi_bpe_256.model \
  --bridge-ckpt checkpoints/phowhisper_large_ctc_bridge.pt

# Bước 6: BN Folding + QAT-KD Fine-tuning -> xuất ONNX FP32 & INT8 x86
uv run python scripts/06_train_qat_kd.py \
  --train-manifest data/train_labeled.jsonl \
  --tokenizer assets/tokenizer/vi_bpe_256.model \
  --student-ckpt checkpoints/student_fp32_kd/student_kd_ep30.pt \
  --bridge-ckpt checkpoints/phowhisper_large_ctc_bridge.pt
```

## 4. Build & Test Runtime C++17 (x86 Host & Cross-compile RV1106)

```bash
# Build & chạy CTest trên CPU x86_64
cmake -S cpp -B cpp/build -DLIGHT_ASR_BACKEND=ONNX_HOST -DBUILD_TESTING=ON
cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure

# Khi sẵn sàng biên dịch chéo cho Luckfox Pico RV1106:
# cmake -S cpp -B cpp/build-rv1106 -DLIGHT_ASR_BACKEND=RKNN_RV1106 \
#   -DRKNN_SDK_DIR=/path/to/rknpu2_rv1106 \
#   -DCMAKE_CXX_COMPILER=arm-rockchip830-linux-uclibcgnueabihf-g++
```

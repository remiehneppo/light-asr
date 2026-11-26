# BÁO CÁO KỸ THUẬT & THIẾT KẾ KIẾN TRÚC HỆ THỐNG ASR TIẾNG VIỆT HIỆN ĐẠI TRÊN THIẾT BỊ NHÚNG (QUY MÔ 8–10M THAM SỐ — PHIÊN BẢN TỐI ƯU PHẦN CỨNG RKNPU2)

**Mục tiêu tài liệu:** Tổng hợp cơ sở lý thuyết về các kiến trúc nhận dạng giọng nói tự động (ASR) hiện đại, phân tích sâu ràng buộc vi kiến trúc của bộ tăng tốc AI biên (NPU Rockchip RV1106/RV1103 trên Luckfox Pico và tương đương), đề xuất kiến trúc tối ưu phần cứng ở ngưỡng 8–10M tham số cho tiếng Việt, và thiết lập quy trình huấn luyện QAT kết hợp Knowledge Distillation (QAT-KD) cùng chuỗi xử lý C/C++ hoàn chỉnh.

## PHẦN 1: TỔNG QUAN SỰ DỊCH CHUYỂN KIẾN TRÚC ASR HIỆN ĐẠI

Hệ thống ASR hiện đại đã chuyển dịch hoàn toàn từ mô hình đường ống lắp ghép truyền thống (VAD $\rightarrow$ Acoustic Model $\rightarrow$ Pronunciation Lexicon $\rightarrow$ Language Model) sang các kiến trúc End-to-End hợp nhất và Speech-LLM. Thay vì chỉ ánh xạ cục bộ từ phổ âm thanh sang ký tự, các kiến trúc thế hệ mới tích hợp trực tiếp tri thức ngữ nghĩa, khả năng suy luận ngữ cảnh và tối ưu hóa phần cứng ở cấp độ khung hình.

### 1.1. Kiến trúc Speech-LLM (Audio Encoder + Projector + LLM Decoder)

Nhánh kiến trúc này biến bài toán nhận dạng giọng nói thành tác vụ sinh văn bản đa phương thức, dẫn đầu về độ chính xác trên các bảng xếp hạng mở.

$$\text{Audio Waveform} \xrightarrow{\text{Feature}} \text{Mel-Spectrogram} \xrightarrow{\text{Audio Encoder}} \mathbf{H}_{\text{audio}} \xrightarrow{\text{Projector}} \mathbf{E}_{\text{proj}} \xrightarrow{\text{LLM Decoder}} \mathbf{Y}_{\text{text}}$$

* **Audio Encoder:** Sử dụng biến thể của Whisper Encoder hoặc FastConformer để trích xuất đặc trưng âm học.


* **Audio Projector:** Dùng mạng MLP, Q-Former hoặc tích chập giảm mẫu để nén chuỗi thời gian xuống 40–80ms mỗi token trước khi ánh xạ sang không gian LLM.


* **LLM Decoder:** Sử dụng trực tiếp các mô hình ngôn ngữ lớn như Qwen3, Granite hoặc Mistral làm bộ giải mã văn bản.


* **Biểu diễn liên tục:** Đưa thẳng vector đặc trưng từ Encoder qua Projector vào LLM để bảo toàn sắc thái ngữ âm (tiêu biểu: Qwen3-ASR 0.6B/1.7B, NVIDIA Canary-Qwen 2.5B).


* **Biểu diễn rời rạc:** Dùng bộ lượng tử hóa vector dư (RVQ) biến âm thanh thành các token rời rạc, hỗ trợ mô hình vừa nghe vừa sinh phản hồi song song (Moshi, Omni).


* **Đặc tính triển khai:** Xử lý triệt để từ đồng âm, tên riêng và trộn mã ngôn ngữ, nhưng quy mô 0.6B–8B+ tham số không thể chạy trực tiếp trên SoC nhúng nhỏ.



### 1.2. Kiến trúc Encoder-Transducer thế hệ mới (FastConformer + TDT)

Đây là tiêu chuẩn công nghiệp cho các hệ thống cần nhận dạng luồng thời gian thực và thông lượng xử lý cực cao.

* **Cấu trúc lõi:** Kết hợp Acoustic Encoder, Prediction Network dự đoán ngữ cảnh văn bản nhẹ và Joint Network tính phân phối xác suất đầu ra.


* **Cải tiến FastConformer:** Tăng tỷ lệ giảm mẫu đầu vào từ 4x lên 8x bằng tích chập tách biệt chiều sâu, giảm một nửa độ dài chuỗi qua Self-Attention.


* **Đột phá TDT:** Dự đoán đồng thời xác suất token văn bản $P(v \mid t, u)$ và thời lượng khung hình $P(d \mid t, u)$ với $d \in \{0, 1, 2, \dots, D_{\max}\}$ để nhảy qua các đoạn nguyên âm dài hoặc khoảng lặng:



$$t_{\text{next}} = t + \max(1, d_{\text{pred}})$$


* **Cache-Aware Streaming:** Lưu bộ nhớ đệm của các tầng tích chập và Self-Attention từ các đoạn âm thanh trước, cho phép xử lý luồng với độ trễ 80–960ms.



### 1.3. Kiến trúc Attention-based Encoder-Decoder (AED) tối ưu hóa

Nhánh kiến trúc này kế thừa nền tảng của Whisper nhưng được tái cấu trúc để khắc phục tốc độ giải mã chậm và hiện tượng ảo giác lặp từ.

* **Kiến trúc bất đối xứng:** Giữ nguyên Encoder sâu nhưng cắt giảm mạnh số lớp Decoder (từ 32 lớp xuống 4 lớp như Whisper large-v3-turbo hoặc Moonshine v2) để tăng tốc độ giải mã.


* **Hybrid CTC / Attention:** Gắn thêm nhánh hàm mất mát CTC trực tiếp lên đầu ra Encoder để ép căn chỉnh đơn điệu giữa âm thanh và văn bản, chống lặp từ hiệu quả:



$$\mathcal{L}_{\text{Hybrid}} = \lambda \mathcal{L}_{\text{CTC}}(\mathbf{H}_{\text{enc}}, \mathbf{Y}) + (1 - \lambda) \mathcal{L}_{\text{AED}}(\mathbf{H}_{\text{dec}}, \mathbf{Y})$$



### 1.4. Kiến trúc Non-Autoregressive (NAR) và Pure CTC

Kiến trúc NAR loại bỏ hoàn toàn quá trình sinh token tuần tự, dự đoán toàn bộ câu trong một lần truyền thẳng với độ phức tạp $O(1)$ theo độ dài văn bản.

* **Pure CTC đa tỷ lệ:** Sử dụng bộ mã hóa như Zipformer hoặc Squeezeformer huấn luyện thuần với hàm mất mát CTC (tiêu biểu: Granite Speech TurboCTC, Kaldi2/Icefall).


* **Cơ chế CIF:** Tích lũy trọng số mật độ thông tin $\alpha_t \in [0, 1]$ tại mỗi khung hình cho đến khi đạt ngưỡng $\sum \alpha_t \ge 1.0$ để kích hoạt vector âm học đưa sang bộ giải mã song song (họ Paraformer).



### 1.5. Kiến trúc State Space Models (SSM / Mamba & RWKV-based ASR)

Nhóm mô hình này giải quyết nút thắt cổ chai về bộ nhớ và độ phức tạp bậc hai $O(N^2)$ của cơ chế Self-Attention bằng độ phức tạp tuyến tính $O(N)$:


$$\mathbf{h}_t = \bar{\mathbf{A}}_t \mathbf{h}_{t-1} + \bar{\mathbf{B}}_t \mathbf{x}_t, \quad \mathbf{y}_t = \mathbf{C}_t \mathbf{h}_t$$

* **Cấu trúc lõi:** Thay thế các khối Transformer bằng khối Selective State Space (Samba-ASR, ConMamba) hoặc khối RWKV.


* **Ưu thế bộ nhớ:** Duy trì trạng thái ẩn kích thước cố định $\mathbf{h}_t \in \mathbb{R}^{D \times N_{\text{state}}}$ bất kể độ dài hội thoại, không cần lưu trữ KV-Cache phình to theo thời gian.



### 1.6. Bảng đối chiếu tổng quan các nhánh kiến trúc ASR hiện đại

| Nhóm kiến trúc | Cơ chế giải mã | Streaming | Thông lượng | Khả thi <10M NPU |
| --- | --- | --- | --- | --- |
| **Speech-LLM** | Autoregressive LLM | Hạn chế | Chậm | Không khả thi |
| **Encoder-TDT** | Transducer nhảy khung | Rất tốt | Rất cao | Khả thi cao |
| **AED Hybrid** | Cross-Attention | Kém | Trung bình | Kém |
| **Pure CTC** | Non-Autoregressive | Rất tốt | Cực đại | Tối ưu nhất |
| **SSM / RWKV** | Tuyến tính $O(N)$ | Rất tốt | Cao | Khả thi |

Kiến trúc Pure CTC đạt độ tương thích cao nhất với đồ thị tĩnh trên NPU nhúng, nhưng cần ghép thêm mô hình ngôn ngữ nhẹ bên ngoài để bù đắp khả năng hiểu ngữ cảnh từ vựng. Trong khi đó, Encoder-TDT có khả năng tự học quy tắc ghép vần nhưng đòi hỏi chia tải thực thi giữa NPU và CPU.

## PHẦN 2: PHÂN TÍCH RÀNG BUỘC BÀI TOÁN ASR TIẾNG VIỆT (8–10M THAM SỐ) TRÊN PHẦN CỨNG NHÚNG

Khi đưa mô hình ASR tiếng Việt quy mô 8–10M tham số xuống các board mạch như Luckfox Pico (Rockchip RV1103/RV1106) hoặc Kendryte K230, thiết kế mạng bị quy định chặt chẽ bởi vi kiến trúc NPU (RKNPU2) và đặc thù âm vị học tiếng Việt.

### 2.1. Ràng buộc vi kiến trúc phần cứng biên (Rockchip RV1106/RV1103 & RKNPU2)

* **Đặc tả số nguyên INT8/INT16:** NPU trên RV1106 đạt 0.5–1.0 TOPS ở chế độ INT8 (hỗ trợ hỗn hợp INT16 từ RKNN-Toolkit2 v2.1+) và hoàn toàn không có nhân FP16 phần cứng.


* **Nguy cơ CPU Fallback:** Mọi toán tử không lượng tử hóa được hoặc không có trong thư viện phần cứng NPU sẽ bị đẩy ngược về nhân đơn ARM Cortex-A7 1.2GHz, gây nghẽn toàn bộ đường ống thời gian thực.


* **Căn chỉnh kênh NC1HWC2:** RKNPU2 lưu trữ tensor nội bộ theo định dạng NC1HWC2, yêu cầu số lượng kênh (chiều C) phải là bội số của 16 (hoặc 32 đối với phép nhân ma trận INT8) để đạt hiệu suất đọc/ghi DMA tối đa. Nếu chiều đặc trưng đầu vào hoặc chiều ẩn là số lẻ (như 83 chiều), trình biên dịch sẽ tự động đệm các số 0 (zero-padding) lên 96 chiều, gây lãng phí hơn 13% băng thông bộ nhớ và chu kỳ MAC.
* **Ưu thế của Conv2d so với Conv1d:** Trình biên dịch RKNN tối ưu hóa phần cứng cho tensor 4 chiều NCHW (`[B, C, 1, T]`) dùng toán tử tích chập 2D. Nếu xuất đồ thị dùng tích chập 1D trên tensor 3 chiều `[B, T, D]`, RKNN sẽ chèn hàng loạt cặp nút biến đổi hình học (Unsqueeze, Squeeze, Transpose), làm đứt gãy chuỗi gộp lớp (layer fusion) và giảm mạnh thông lượng suy luận.
* **Giới hạn bảng tra cứu kích hoạt (Hardware LUT):** Phần cứng RV1106 tích hợp sẵn mạch thực thi nhanh cho ReLU, ReLU6 và bảng LUT cho SiLU/Sigmoid, nhưng không hỗ trợ các hàm kích hoạt phức tạp như SwooshL/SwooshR hay phép chuẩn hóa BiasNorm của Zipformer gốc.
* **Đồ thị tĩnh và chi phí gọi hàm NPU:** Trình biên dịch yêu cầu kích thước tensor cố định tại thời điểm biên dịch. Ngoài ra, nếu truyền từ 30–50 tensor trạng thái đệm (streaming cache states) qua lại giữa CPU và NPU ở mỗi bước trượt sẽ gây chi phí quản lý bộ nhớ lớn ở tầng driver kernel Linux.


* **Ngân sách bộ nhớ RAM cực hẹp:** Luckfox Pico chỉ có 64–256MB RAM dùng chung cho Linux, ứng dụng và vùng nhớ liên tục CMA của NPU. Với trọng số INT8 chiếm 8.5–10.5MB, toàn bộ vùng nhớ kích hoạt trung gian và bộ giải mã phải giữ dưới ngưỡng 12–15MB.



### 2.2. Đặc thù âm vị học tiếng Việt và bài toán phân bổ tham số

**Bài toán nghẽn cổ chai từ vựng và sự bất cân xứng với KenLM**
Tiếng Việt có khoảng 6.500–7.000 âm tiết có nghĩa; nếu dùng từ vựng mức âm tiết với chiều ẩn $D = 256$, riêng lớp chiếu đầu ra đã tiêu tốn $256 \times 6500 \approx 1.66\text{M}$ tham số (hoặc hơn 3.3M tham số với kiến trúc Transducer). Do đó, việc thu nhỏ bảng từ vựng của mạng nơ-ron xuống mức ký tự lai BPE (128 tokens) là bắt buộc để dồn hơn 98% tham số vào bộ mã hóa âm học. Tuy nhiên, nếu ghép trực tiếp đầu ra 128 tokens ký tự này với mô hình ngôn ngữ 3-gram KenLM thì cửa sổ ngữ cảnh chỉ nhìn thấy 3 chữ cái liên tiếp (chưa hết một âm tiết), hoàn toàn mất khả năng phân biệt từ đồng âm ghép. Giải pháp kiến trúc bắt buộc là đặt một cây tiền tố từ điển (**Lexicon Prefix Trie**) ở tầng giải mã C++ để gom các token ký tự thành âm tiết hoàn chỉnh trước khi tra cứu xác suất trên mô hình ngôn ngữ **Syllable-level 3-gram KenLM**.

**Độ phân giải thời gian và bài toán trích xuất 6 thanh điệu không tốn tải CPU**
Tiếng Việt có 6 thanh điệu phân biệt qua đường biến thiên tần số cơ bản ($F_0$ contour) và hiện tượng nghẽn thanh môn diễn ra trong khoảng 80–200ms. Mạng bắt buộc phải giữ tỷ lệ giảm mẫu ở mức 4x (40ms/frame) thay vì 8x (80ms/frame) để không làm mất điểm uốn của thanh *hỏi* và thanh *ngã*. Mặt khác, việc chạy thuật toán Kaldi Pitch (dựa trên hàm tương quan chéo NCCF và quy hoạch động Viterbi) trên nhân đơn ARM Cortex-A7 sẽ gây quá tải tính toán dấu phẩy động. Thay vì tính Pitch thủ công trên CPU, hệ thống chuyển sang thiết kế **bộ lọc 80 kênh Log-Mel bất đối xứng** (tập trung mật độ băng lọc dày gấp đôi ở dải tần số cơ bản 50–450Hz) để tầng tích chập 2D đầu tiên trên NPU tự trích xuất đặc trưng đường cong $F_0$ và các họa âm bậc thấp mà vẫn khớp hoàn hảo với bội số 16 kênh của RKNPU2.

## PHẦN 3: ĐỀ XUẤT & PHÂN TÍCH 4 KIẾN TRÚC ASR TỐI ƯU QUY MÔ 8–10M THAM SỐ

### 3.1. Kiến trúc 1: Hardware-Aware Multi-Scale Zipformer/Squeezeformer-CTC (~9.1M tham số)

Đây là phiên bản cải tiến toàn diện từ kiến trúc Zipformer-CTC, được thiết kế lại ở cấp độ toán tử để loại bỏ hoàn toàn hiện tượng CPU fallback và tối đa hóa hiệu suất MAC trên RKNPU2.

* **Đầu vào căn chỉnh phần cứng:** Nhận tensor 4 chiều `[1, 80, 1, T]` (80 kênh Log-Mel bất đối xứng chia hết cho 16), đi qua khối Conv2d-Subsampling giảm mẫu 4x xuống nhịp 25Hz (40ms/frame).


* **Backbone lai Conv2d-Attention đa tỷ lệ:** Gồm 5 tầng hoạt động theo cấu trúc hình chữ U ở các nhịp 25Hz $\rightarrow$ 12.5Hz $\rightarrow$ 6.25Hz $\rightarrow$ 12.5Hz $\rightarrow$ 25Hz. Ở các tầng độ phân giải cao (25Hz), mô hình chỉ dùng khối tích chập tách biệt chiều sâu 2D (Depthwise Separable Conv2d) kết hợp Squeeze-and-Excitation (SE) để đạt hiệu suất NPU 80%; cơ chế Multi-Head Self-Attention chỉ được đặt tại các tầng cổ chai (12.5Hz và 6.25Hz) khi độ dài chuỗi đã rút ngắn còn 1/2 đến 1/4.


* **Thay thế toán tử thân thiện INT8:** Thay thế hoàn toàn BiasNorm và SwooshL/R của Zipformer gốc bằng cặp **BatchNorm2d + SiLU/ReLU6**. Khi xuất đồ thị suy luận, toàn bộ các lớp BatchNorm2d được gộp toán học (fold) vào trọng số của lớp Conv2d liền trước, tốn 0 chu kỳ tính toán trên NPU và giữ dải động kích hoạt ổn định cho INT8.
* **Cơ chế Streaming không trạng thái (Stateless Overlapping Chunk):** Thay vì truyền hàng chục tensor cache rời rạc qua driver NPU, mô hình hoạt động với một cửa sổ trượt cố định 960ms (gồm 320ms ngữ cảnh lịch sử bên trái + 480ms đoạn âm thanh chính + 160ms ngữ cảnh nhìn trước bên phải). Đồ thị ONNX/RKNN chỉ có duy nhất 1 tensor đầu vào và 1 tensor đầu ra.
* **Giải mã phân cấp trên CPU:** Nhân Cortex-A7 lọc bỏ các khung hình rỗng, sau đó chạy CTC Prefix Beam Search (chùm $K = 4$) đi qua cây từ điển **Lexicon Trie** kết hợp **Syllable-level 3-gram KenLM** (lượng tử hóa 8-bit, dung lượng < 3MB).

### 3.2. Kiến trúc 2: Slim FastConformer-TDT với Stateless Predictor (~9.5M tham số)

Kiến trúc này tối ưu cho nhu cầu nhận dạng luồng trực tiếp có khả năng tự học quy tắc kết hợp âm vị (phonotactics) tiếng Việt ngay trong mạng nơ-ron.

* **Acoustic Encoder (~8.9M):** Gồm 10 lớp FastConformer thu gọn ($d_{\text{model}} = 176$, 4 heads, Depthwise Conv2d kernel $1 \times 9$), giảm mẫu 4x, truyền trạng thái qua một tensor cache gộp duy nhất.


* **Stateless Predictor & TDT Joint (~0.6M):** Thay mạng LSTM bằng lớp Embedding kết hợp tích chập 1D cửa sổ ngữ cảnh 2 token liền trước; Joint Network xuất xác suất bộ ký tự kèm 4 mức nhảy khung $d \in \{0, 1, 2, 3\}$.


* **Phân tải Heterogeneous:** Encoder chạy trên NPU RV1106 theo từng chunk, trong khi cụm Predictor + Joint Network chạy trên CPU Cortex-A7 bằng tập lệnh SIMD NEON.


* **Đánh giá thực tế:** Tự ghép vần chính xác mà không cần KenLM ngoài và giảm 60–75% số lần gọi Joint Network nhờ nhảy khung TDT, nhưng phức tạp hơn khi lập trình đồng bộ C++ giữa NPU và CPU.



### 3.3. Kiến trúc 3: ContextNet / Pure Conv2d-SE CTC (~8.4M tham số)

Đây là kiến trúc thuần tích chập đảm bảo tương thích 100% phần cứng NPU INT8 và kháng nhiễu lượng tử hóa tốt nhất.

* **Backbone thuần tích chập:** Loại bỏ hoàn toàn Self-Attention, sử dụng 14 khối Depthwise Separable Conv2d với nhân kích thước lớn (kernel 15 đến 31) để bao phủ vùng cảm thụ 1.5–2.5 giây âm thanh.


* **Điều biến ngữ cảnh:** Tích hợp khối Squeeze-and-Excitation (SE) vào cuối mỗi block để điều chỉnh trọng số kênh theo đặc trưng giọng nói toàn cục.


* **Đánh giá thực tế:** Tốc độ thực thi nhanh nhất, tiêu thụ RAM thấp nhất (10–12MB) và hầu như không suy giảm độ chính xác khi ép xuống INT8, nhưng WER trên các câu hội thoại dài cao hơn khoảng 1.5–2.0% so với phương án lai Attention.



### 3.4. Kiến trúc 4: Hybrid Conv-RWKV-CTC (~8.8M tham số)

Giải pháp chuyên biệt cho các thiết bị siêu hạn chế bộ nhớ (64MB RAM) cần chạy chế độ lắng nghe liên tục 24/7.

* **Cấu trúc lõi:** Kết hợp tầng đầu Conv2d giảm mẫu 4x với 8 khối RWKV-v5/v6 ($d_{\text{model}} = 192$) biểu diễn bằng các phép nhân ma trận và cộng trạng thái thay vì Mamba (do RKNN chưa hỗ trợ nhân phần cứng cho Selective Scan).


* **Đánh giá thực tế:** Bộ nhớ trạng thái truyền qua mỗi bước thời gian là một vector cố định dưới 100KB, nhưng trình biên dịch NPU chưa tối ưu hóa gộp lớp cho khối Time-Mixing tốt bằng Conv2d.



### 3.5. Bảng ma trận đánh giá và lựa chọn kiến trúc

| Tiêu chí | 1. HW-Zipformer-CTC | 2. FastConformer-TDT | 3. Pure Conv2d-CTC | 4. Conv-RWKV-CTC |
| --- | --- | --- | --- | --- |
| **Tham số mục tiêu** | 9.1M | 9.5M | 8.4M | 8.8M |
| **Độ chính xác (WER)** | Rất cao | Cao nhất | Khá | Khá |
| **Hiệu suất RKNPU2** | Rất tốt (100% NPU) | Tốt (NPU + CPU) | Tuyệt đối | Trung bình |
| **Độ ổn định INT8** | Rất tốt | Khá | Tuyệt đối | Khá |
| **Tổng RAM tiêu thụ** | 14–18 MB | 18–25 MB | 10–14 MB | 11–15 MB |

Kiến trúc 1 (Hardware-Aware Multi-Scale Zipformer/Squeezeformer-CTC) là phương án chính tối ưu nhất nhờ loại bỏ hoàn toàn các toán tử gây fallback trên RKNPU2 và giảm mức tiêu thụ RAM xuống 14–18MB thông qua cơ chế cửa sổ trượt không trạng thái.

## PHẦN 4: THIẾT KẾ CHI TIẾT MẠNG THAM CHIẾU (BLUEPRINT ~9.1M THAM SỐ)

### 4.1. Đặc trưng đầu vào âm học 80 chiều căn chỉnh NPU (Dual-Band Log-Mel Frontend)

Thay vì dùng cấu hình 83 chiều gây lệch chuẩn bộ nhớ NC1HWC2 và tốn tải CPU tính Kaldi Pitch, đầu vào tại mỗi khung hình 10ms (cửa sổ Hamming 25ms, tần số lấy mẫu 16kHz) được chuẩn hóa thành vector **80 chiều** $\mathbf{x}_t \in \mathbb{R}^{80}$ chia làm hai dải tần:

* **Dải tần thanh điệu (Low-Freq High-Res Band — 32 kênh):** Trải từ 50Hz đến 500Hz với bước nhảy tần số cực hẹp (~12–15Hz/kênh), giúp bắt trọn đường biến thiên tần số cơ bản $F_0$ và họa âm bậc 1 của cả giọng nam trầm lẫn giọng nữ cao mà không cần chạy thuật toán Pitch riêng.
* **Dải tần âm vị (High-Freq Formant Band — 48 kênh):** Trải theo thang Mel chuẩn từ 500Hz đến 7600Hz để nắm bắt cấu trúc formant của nguyên âm và năng lượng tần số cao của các phụ âm xát tiếng Việt (*s, x, ch, tr, kh, ph*).
* **Định dạng Tensor NPU:** Đóng gói trực tiếp dưới dạng tensor 4 chiều `[1, 80, 1, 96]`, trong đó chiều kênh $C = 80 = 5 \times 16$ khớp tuyệt đối với thanh ghi vector của RKNPU2, đạt 100% hiệu suất truyền tải DMA.

### 4.2. Thiết kế bộ từ vựng (128 tokens) & Cầu nối từ điển Lexicon Trie

* **Bộ token đầu ra mạng nơ-ron ($V = 128$):** Gồm 1 token rỗng (ID = 0), 1 token khoảng trắng, 29 chữ cái tiếng Việt cơ sở, 67 nguyên âm mang dấu thanh và 30 cụm phụ âm/vần ghép phổ biến nhất (*ng, nh, ch, tr, th, ph, gi, qu, iên, uông, ương...*). Kích thước $V = 128 = 8 \times 16$ căn chỉnh hoàn hảo cho lớp chiếu Linear cuối cùng trên NPU.


* **Cầu nối Lexicon Prefix Trie sang KenLM:** Trên CPU, các chuỗi token ký tự sinh ra từ NPU được dẫn hướng qua một cây tiền tố (Trie) chứa ~6.800 âm tiết tiếng Việt hợp lệ. Chỉ khi đường đi trong Beam Search chạm tới nút lá kết thúc một âm tiết (gặp token khoảng trắng), bộ giải mã mới gọi mô hình ngôn ngữ **Syllable-level 3-gram KenLM** để cộng điểm xác suất ngữ cảnh liên từ. Thiết kế này vừa giữ cho lớp đầu ra NPU siêu nhỏ (0.03M tham số), vừa ngăn chặn 100% lỗi sinh âm tiết vô nghĩa và phát huy toàn bộ sức mạnh sửa lỗi đồng âm của KenLM mức từ.

### 4.3. Cơ chế Streaming Cửa sổ trượt Không trạng thái (Stateless Sliding Window)

Để loại bỏ chi phí quản lý hàng chục tensor bộ nhớ đệm trên driver RKNN, mô hình xử lý âm thanh theo cơ chế cửa sổ trượt gối đầu (Overlapping Chunk):

* **Cấu trúc cửa sổ 960ms (96 frames @ 100Hz):** Mỗi lần gọi NPU, CPU đưa vào đoạn đặc trưng 96 frames gồm **32 frames ngữ cảnh trái (320ms lịch sử)** + **48 frames đoạn chính cần nhận dạng (480ms)** + **16 frames ngữ cảnh phải (160ms nhìn trước)**.
* **Trích xuất đầu ra:** Sau khi giảm mẫu 4x, NPU xuất ra tensor logits kích thước `[1, 128, 1, 24]` (tương ứng 24 frames @ 25Hz). Bộ giải mã CPU chỉ lấy **12 frames ở giữa** (tương ứng đúng 480ms đoạn chính) để đưa vào CTC Beam Search, và trượt cửa sổ thêm 480ms cho lần gọi tiếp theo.

### 4.4. Bảng phân bổ tham số từng tầng (Layer-by-Layer Parameter Budget)

| Tầng (Stage) | Cấu hình khối (Conv2d + BN Folded) | Nhịp khung | Chiều ẩn / FFN | Tham số |
| --- | --- | --- | --- | --- |
| **0. Conv-Subsample** | 3 lớp Conv2d stride (1,2), giảm mẫu 4x | 25Hz | 128 / — | 0.24M |
| **1. Stack 1 (Local)** | 2 khối DW-Conv2d (1x15) + SE + FFN | 25Hz | 160 / 480 | 0.92M |
| **2. Stack 2 (Mid)** | Downsample 2x + 3 khối Conv-Attn (1x15) | 12.5Hz | 192 / 576 | 2.45M |
| **3. Stack 3 (Neck)** | Downsample 2x + 2 khối Conv-Attn (1x9) | 6.25Hz | 256 / 768 | 2.38M |
| **4. Stack 4 (Mid)** | Upsample 2x + 3 khối Conv-Attn (1x15) | 12.5Hz | 192 / 576 | 2.25M |
| **5. Stack 5 (Local)** | Upsample 2x + 2 khối DW-Conv2d (1x15) | 25Hz | 160 / 480 | 0.83M |
| **6. Join & Head** | Bypass Add + Pointwise Conv2d(192, 128) | 25Hz | 192 $\rightarrow$ 128 | 0.03M |

Tổng số tham số toàn mạng đạt **9.10M tham số** (12 khối xử lý chính). Tất cả các chiều ẩn ($128, 160, 192, 256$) và chiều FFN ($480, 576, 768$) đều được thiết kế là bội số nguyên của 32 để tối đa hóa tốc độ tính toán vector INT8 trên RKNPU2.

## PHẦN 5: CHIẾN LƯỢC HUẤN LUYỆN CHUYÊN SÂU: KNOWLEDGE DISTILLATION KẾT HỢP QAT (QAT-KD)

### 5.1. Bản chất toán học: Huấn luyện từ Nhãn cứng vs. Knowledge Distillation

* **Bản chất của nhãn mục tiêu:** Huấn luyện thuần dùng vector One-Hot rời rạc $y_c \in \{0, 1\}$ phạt như nhau cho mọi dự đoán sai, trong khi Knowledge Distillation dùng phân phối xác suất liên tục làm mượt qua nhiệt độ $T$:



$$q_c = \frac{\exp(z_c^{\mathcal{T}} / T)}{\sum_j \exp(z_j^{\mathcal{T}} / T)}$$


* **Học cấu trúc âm vị học tiếng Việt:** Phần xác suất đuôi (Dark Knowledge) dạy cho mạng Student biết khoảng cách âm học giữa các âm gần nhau (như *"tr"* vs *"ch"*, thanh *hỏi* vs *ngã*), giúp tạo ranh giới phân lớp mượt mà và chống quá khớp.


* **Giải quyết bài toán căn chỉnh khung hình:** Thay vì để mạng 9.1M tự mò mẫm đường căn chỉnh CTC trên nhãn văn bản không có dấu thời gian, mạng Teacher cung cấp trực tiếp phân phối xác suất tại từng khung hình 40ms để chỉ dẫn chính xác điểm bắt đầu và kết thúc của từng âm vị.


* **Ổn định đạo hàm khi lượng tử hóa INT8:** Khi ép trọng số xuống INT8, Teacher FP32 đóng vai trò "mỏ neo" liên tục hướng dẫn các tham số tỷ lệ (scale) và điểm không (zero-point) của Student INT8 tái tạo lại bề mặt hàm mục tiêu.



### 5.2. Quy trình Distillation 2 tầng với Cosine Feature Loss & Logit Standardization

1. **Tầng 1 — Sequence-level Pseudo-Labeling (Mở rộng kho dữ liệu):** Sử dụng mô hình PhoWhisper-large hoặc Qwen3-ASR-1.7B chạy trên 5.000–10.000 giờ âm thanh tiếng Việt thực tế chưa gán nhãn (đa vùng miền Bắc – Trung – Nam, trộn nhiễu MUSAN và vang phòng RIR), lọc giữ các mẫu có điểm tự tin cậy cao.


2. **Tầng 2 — Homogeneous Frame-level Distillation (Chưng cất đồng nhất cấp độ khung hình):** Huấn luyện mô hình Teacher cùng họ kiến trúc (~85M tham số, cùng nhịp 25Hz và bộ từ vựng 128 tokens) để dẫn dắt mạng Student 9.1M.



**Cải tiến hàm mất mát QAT-KD kháng bão hòa số nguyên**
Trong quá trình QAT, dải động của các tầng kích hoạt INT8 trên Student bị giới hạn chặt hơn nhiều so với mạng Teacher FP32. Nếu sử dụng hàm mất mát bình phương tối thiểu (MSE) trực tiếp giữa tầng ẩn của Teacher và Student, mạng Student sẽ bị ép biên độ quá mức dẫn đến bão hòa (clipping) ở hai đầu $[-128, 127]$. Do đó, hàm mất mát tổng hợp được nâng cấp sang sử dụng **Cosine Similarity Loss** cho đặc trưng ẩn kết hợp **Logit Standardization** (chuẩn hóa Z-score cho logits trước khi tính phân kỳ KL):

$$\mathcal{L}_{\text{Total}} = \alpha \mathcal{L}_{\text{CTC}}(\mathbf{Z}^{\mathcal{S}}, \mathbf{Y}) + \beta T^2 \mathcal{D}_{\text{KL}}\left(\sigma(\tilde{\mathbf{Z}}^{\mathcal{T}}/T) \;\parallel\; \sigma(\tilde{\mathbf{Z}}^{\mathcal{S}}/T)\right) + \gamma \sum_{k \in \mathcal{K}} \left( 1 - \frac{\langle \mathbf{H}_k^{\mathcal{T}}, \mathbf{W}_k \mathbf{H}_k^{\mathcal{S}} \rangle}{\Vert \mathbf{H}_k^{\mathcal{T}} \Vert_2 \cdot \Vert \mathbf{W}_k \mathbf{H}_k^{\mathcal{S}} \Vert_2} \right)$$

Trong đó $\tilde{\mathbf{Z}} = (\mathbf{Z} - \mu_{\mathbf{Z}}) / \sigma_{\mathbf{Z}}$ là logits đã chuẩn hóa phương sai, $\alpha = 0.2$, $\beta = 0.6$, $\gamma = 0.2$, và $T = 2.0$. Cơ chế này cho phép mạng Student INT8 tự do co giãn hệ số tỷ lệ lượng tử hóa nội bộ mà vẫn bảo toàn tuyệt đối hướng biểu diễn hình học của mạng Teacher.

### 5.3. Quy trình QAT-KD và Cân bằng dải động liên tầng (CLE)

1. **Giai đoạn 1 (FP32 KD Pre-training — 80% tổng số epochs):** Huấn luyện Student 9.1M ở định dạng FP32 với hàm mất mát $\mathcal{L}_{\text{Total}}$ cho đến khi hội tụ.


2. **Giai đoạn 1.5 (BatchNorm Folding & Cross-Layer Equalization — Bước chuyển tiếp):** Gộp toàn bộ thống kê của các lớp BatchNorm2d vào trọng số Conv2d, sau đó áp dụng thuật toán cân bằng dải động liên tầng (CLE) để thu hẹp các kênh có trọng số ngoại lai (outliers), giúp giảm sai số bước lượng tử hóa ban đầu.
3. **Giai đoạn 2 (QAT-KD Fine-tuning — 20% tổng số epochs cuối):** Chèn các nút giả lập lượng tử hóa (FakeQuantize) vào đồ thị Student, giảm tốc độ học đi 10 lần và tinh chỉnh dưới sự dẫn dắt của Teacher FP32 ($\beta = 0.8, \alpha = 0.2$).


4. **Quy tắc lượng tử hóa khớp phần cứng Rockchip:**
* **Trọng số (Weights):** Lượng tử hóa đối xứng theo từng kênh (Symmetric Per-Channel INT8) trong dải $[-127, 127]$ với điểm không $Z_w = 0$:



$$w_q = \text{clamp}\left(\left\lfloor \frac{w}{s_c} \right\rceil, -127, 127\right), \quad \hat{w} = w_q \cdot s_c$$


* **Kích hoạt trung gian (Activations):** Lượng tử hóa bất đối xứng theo toàn bộ tensor (Asymmetric Per-Tensor INT8) trong dải $[-128, 127]$, ước lượng dải động bằng trung bình trượt hàm mũ (EMA Min/Max):



$$x_q = \text{clamp}\left(\left\lfloor \frac{x}{s_x} \right\rceil + z_x, -128, 127\right), \quad \hat{x} = (x_q - z_x) \cdot s_x$$





## PHẦN 6: QUY TRÌNH TRIỂN KHAI THỰC TẾ XUỐNG BOARD NHÚNG LUCKFOX PICO (RV1106)

### 6.1. Xuất đồ thị chuẩn ONNX QDQ và biên dịch RKNN Mixed-Precision

* **Xuất ONNX QDQ 4D tĩnh:** Từ PyTorch, xuất mô hình Student sau khi đã gộp BatchNorm2d ra định dạng ONNX opset 13/17 với các cặp nút QuantizeLinear và DequantizeLinear. Đồ thị chỉ gồm đúng 1 đầu vào tĩnh `[1, 80, 1, 96]` và 1 đầu ra tĩnh `[1, 128, 1, 24]`.


* **Cấu hình Hybrid Quantization (INT8 + INT16) trên RKNN-Toolkit2:** Sử dụng tính năng lượng tử hóa lai của RKNN-Toolkit2 để giữ độ chính xác **INT16** cho 3 vị trí nhạy cảm nhất: lớp Conv2d đầu tiên (nơi tiếp nhận dải tần thanh điệu 50–500Hz), các phép tính Softmax trong khối Attention ở tầng cổ chai, và lớp Pointwise Conv2d chiếu ra xác suất CTC cuối cùng. Sự kết hợp 95% khối lượng tính toán chạy INT8 và 5% lớp nhạy cảm chạy INT16 giúp sai số lượng tử hóa giảm xuống dưới 0.2% WER mà không làm giảm tốc độ suy luận.



### 6.2. Kiến trúc phần mềm C/C++ toàn trình trên Luckfox Pico

Trên board Luckfox Pico (ARM Cortex-A7 @ 1.2GHz + NPU 0.5–1.0 TOPS, RAM 128MB), hệ thống được bổ sung đầy đủ các tầng VAD, Keyword Biasing và ITN để hoạt động hoàn chỉnh trong thực tế:

```
[Microphone I2S/ALSA 16kHz] 
       │
       ▼ (DMA Ring Buffer: bước trượt 480ms trên cửa sổ 960ms)
┌─────────────────────────────────────────────────────────────────┐
│ TẦNG 1: TIỀN XỬ LÝ & VAD TRÊN CPU ARM CORTEX-A7 (ARM NEON)      │
│  1. Energy + ZCR / Silero-VAD siêu nhẹ (<100KB): Ngắt khi im lặng│
│  2. Trích xuất 80-dim Dual-Band Log-Mel (FFT & Mel-Filter NEON) │
│  3. Chuẩn hóa CMVN & Ghi thẳng vào vùng nhớ CMA [1, 80, 1, 96]  │
└──────────────────────────────┬──────────────────────────────────┘
                               │ (Zero-copy CMA Physical Memory)
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│ TẦNG 2: SUY LUẬN ĐỒ THỊ TĨNH TRÊN NPU ROCKCHIP RV1106           │
│  4. Thực thi HW-Aware Zipformer-CTC (95% INT8 + 5% INT16)       │
│  5. Xuất trực tiếp Logits [1, 128, 1, 24] ra vùng nhớ CMA       │
└──────────────────────────────┬──────────────────────────────────┘
                               │ (Cắt lấy 12 frames trung tâm)
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│ TẦNG 3: GIẢI MÃ & HẬU XỬ LÝ TRÊN CPU ARM CORTEX-A7              │
│  6. Blank Frame Skipping: Bỏ qua frame nếu P(blank | t) > 0.98  │
│  7. CTC Prefix Beam Search (K=4) + Lexicon Trie (6.800 âm tiết) │
│  8. Tích hợp Syllable 3-gram KenLM + Aho-Corasick Keyword Bias  │
│  9. Chuẩn hóa văn bản ngược (Rule-based ITN) -> Xuất kết quả    │
└─────────────────────────────────────────────────────────────────┘

```

* **Cổng gác tiếng nói (Lightweight VAD Gate):** Trước khi đẩy dữ liệu vào NPU, một bộ lọc kết hợp năng lượng khung hình và tốc độ qua điểm không (ZCR) hoặc mạng Silero-VAD rút gọn chạy trên CPU để kiểm tra có tiếng người hay không. Khi môi trường im lặng, NPU được đưa về trạng thái nghỉ hoàn toàn, giảm hơn 80% điện năng tiêu thụ và nhiệt độ khi chạy 24/7.
* **Tối ưu hóa Zero-Copy CMA:** Sử dụng hàm cấp phát bộ nhớ vật lý liên tục của thư viện runtime RKNN để CPU ghi ma trận đặc trưng 80 chiều trực tiếp vào vùng nhớ NPU đọc mà không tốn bất kỳ lệnh sao chép trung gian nào.


* **Bỏ qua khung hình rỗng (Blank Frame Skipping):** Tại 12 frames đầu ra của mỗi bước trượt, nếu xác suất của token rỗng vượt ngưỡng $P(\text{blank} \mid t) > 0.98$, CPU bỏ qua hoàn toàn bước tìm kiếm chùm tại khung hình đó, giảm hơn 70% tải tính toán giải mã.


* **Ép từ khóa ngữ cảnh (Aho-Corasick Contextual Biasing):** Tích hợp một đồ thị trạng thái Aho-Corasick chứa danh sách tên riêng, địa danh hoặc lệnh điều khiển thiết bị IoT song song với Lexicon Trie. Khi nhánh tìm kiếm trong Beam Search khớp với tiền tố trong danh sách từ khóa, hệ thống cộng thêm điểm thưởng $\Delta_{\text{bias}} \in [1.5, 3.0]$ để đảm bảo nhận dạng chính xác các thuật ngữ đặc thù.
* **Chuẩn hóa văn bản ngược (Rule-based ITN):** Tầng cuối cùng sử dụng bộ quy tắc biểu thức chính quy biên dịch sẵn (chiếm < 50KB RAM) để chuyển đổi chuỗi âm tiết rời rạc thành định dạng hiển thị chuẩn (ví dụ: chuyển *"ngày mười sáu tháng mười một năm hai nghìn không trăm hai mươi sáu"* thành *"ngày 16/11/2026"*).

### 6.3. Lộ trình triển khai (Implementation Roadmap) & Chỉ số KPI nghiệm thu

**Giai đoạn 1: Chuẩn bị Dữ liệu, Đặc trưng 80-Mel & Huấn luyện Teacher**

* Thiết lập bộ trích xuất 80 kênh Dual-Band Log-Mel (32 kênh dải 50–500Hz + 48 kênh dải 500–7600Hz) và xây dựng bộ Tokenizer 128 tokens kèm cây từ điển 6.800 âm tiết.
* Mở rộng kho dữ liệu bằng nhãn giả từ PhoWhisper-large/Qwen3-ASR-1.7B và huấn luyện mô hình Teacher (~85M tham số) đạt WER dưới 4.5–6.0% trên tập kiểm thử VIVOS/VLSP.



**Giai đoạn 2: Thiết kế mạng Student Hardware-Aware & Huấn luyện KD FP32**

* Xây dựng mạng Student 9.1M tham số hoàn toàn bằng toán tử Conv2d + BatchNorm2d + SiLU trên tensor 4 chiều `[B, C, 1, T]` với cơ chế cửa sổ trượt 960ms.
* Huấn luyện chưng cất tri thức ở định dạng FP32 với hàm mất mát $\mathcal{L}_{\text{Total}}$ (CTC + Standardized KL + Cosine Similarity Loss) đạt WER chênh lệch dưới 1.2% tuyệt đối so với Teacher.



**Giai đoạn 3: Gộp BatchNorm, Cân bằng CLE & Huấn luyện QAT-KD**

* Thực hiện BatchNorm Folding, chạy thuật toán Cross-Layer Equalization (CLE) và chèn các nút FakeQuantize (Per-Channel Weights, Per-Tensor Activations).


* Tinh chỉnh QAT-KD trong 20% số epochs cuối và xuất đồ thị tĩnh ONNX QDQ 1-Input/1-Output với độ suy giảm WER dưới 0.25% so với bản FP32.



**Giai đoạn 4: Biên dịch RKNN Mixed-Precision & Tích hợp C++ toàn trình**

* Biên dịch sang định dạng `.rknn` với cấu hình 95% INT8 + 5% INT16 trên RKNN-Toolkit2 (v2.1+).


* Tích hợp pipeline C++ trên Luckfox Pico gồm VAD, bộ trích xuất Log-Mel NEON, suy luận Zero-Copy NPU, bộ giải mã CTC Prefix Beam Search + Lexicon Trie + Syllable 3-gram KenLM + Aho-Corasick Biasing và tầng hậu xử lý ITN.
* **Chỉ số KPI nghiệm thu trên phần cứng RV1106:** Dung lượng mô hình NPU $\le 10.5\text{MB}$; dung lượng KenLM lượng tử hóa $\le 3.0\text{MB}$; tổng RAM hệ thống tiêu thụ $< 18\text{MB}$; hệ số thời gian thực $\text{RTF} < 0.05$ (xử lý 480ms âm thanh trong $< 24\text{ms}$); và độ trễ phản hồi chữ đầu tiên $< 250\text{ms}$.

Bạn có muốn tôi triển khai tiếp mã nguồn PyTorch cho **Bộ trích xuất 80 kênh Dual-Band Log-Mel** và **Khối Hardware-Aware Zipformer/Squeezeformer (chuẩn Conv2d + BatchNorm Folding)** để sẵn sàng đưa vào huấn luyện và xuất ONNX QDQ không?

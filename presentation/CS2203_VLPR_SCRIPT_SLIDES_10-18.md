# CS2203-VLPR — Script thuyết trình slide 10–18

**Người nói:** B (slide 10–18), tổng **9:45** (trong đó 8:00 thuyết trình + 1:45 demo trực tiếp ở slide 17).
**Nguồn:** `CS2203_VLPR_HANDOFF_PRESENTERS_V2.md` và nội dung thực tế trên slide `Phát hiện Biển số xe Việt Nam với YOLO26.pdf` (trang 10–18).
**Cách dùng:**
- Phần **Nói** đã được viết theo **văn nói tự nhiên**, chia câu ngắn theo nhịp thở, in đậm các từ khóa neo để bạn chỉ cần **nhớ 3 ý chính mỗi slide** là nói trôi chảy mà không sợ quên chữ.
- Phần **Chuyển** là câu nối mượt sang slide kế.
- Phần **Lưu ý** là các ranh giới kỹ thuật để tránh nói quá hoặc bị bắt bẻ khi hỏi đáp.

| # | Slide | Thời lượng | Mốc kết thúc |
|---|---|---:|---:|
| 10 | Kiến trúc mô hình (YOLO26) | 0:45 | 8:30 |
| 11 | Cấu hình huấn luyện | 1:15 | 9:45 |
| 12 | Quy trình đánh giá & Độ đo | 1:00 | 10:45 |
| 13 | Lựa chọn ngưỡng tin cậy | 1:00 | 11:45 |
| 14 | So sánh mô hình (YOLO26n vs YOLO26s) | 1:00 | 12:45 |
| 15 | Kết quả mô hình cuối cùng | 0:45 | 13:30 |
| 16 | Phát hiện vật thể nhỏ & Phân tích lỗi | 1:30 | 15:00 |
| 17 | Tích hợp mô hình & Demo trực tiếp | 1:45 | 16:45 |
| 18 | Kết luận & Hướng phát triển | 0:45 | 17:30 |

---

## 10 — Kiến trúc mô hình (0:45)

**Trên slide:** *Huấn luyện Hai nhánh tới Suy luận Trực tiếp*: Giám sát một-nhiều (One-to-many) + Đầu dự đoán một-một (One-to-one) → Suy luận NMS-Free (Không cần bước lọc hậu xử lý IoU); *Phát hiện đầu cuối*, *ProgLoss / STAL*; bên phải: *Mô hình cơ sở YOLO26n* → *Mô hình được chọn YOLO26s (Tăng năng lực trích xuất biển số nhỏ)*.

**Nói:**
> Cảm ơn bạn Linh. Tiếp nối phần dữ liệu, em xin trình bày phần lựa chọn mô hình và thực nghiệm.
> Nhóm chọn kiến trúc **YOLO26** vì hai lợi thế rất hợp với bài toán giao thông đông xe:
> - Thứ nhất là thiết kế **hai nhánh**: khi học thì dùng nhánh *một-nhiều* để tăng tín hiệu học, còn khi chạy thực tế thì dùng nhánh *một-một*, giúp dự đoán trực tiếp mỗi biển một hộp mà **không cần bước lọc hậu xử lý NMS** truyền thống.
> - Thứ hai là kiến trúc này có sẵn các cải tiến về hàm mất mát và gán nhãn như **ProgLoss** và **STAL**, hỗ trợ tốt hơn cho các vật thể kích thước nhỏ.
> Trong quá trình làm, nhóm đi từ bản siêu nhẹ **YOLO26n** làm cơ sở, sau đó nâng lên bản **YOLO26s** trên cùng bộ dữ liệu V3 để tăng khả năng bắt các biển số nhỏ ở xa.

**Chuyển:** "Tuy nhiên, dù mô hình tốt đến đâu mà ảnh đầu vào bị thu nhỏ quá mức thì biển số cũng sẽ biến mất. Vậy nhóm đã cấu hình huấn luyện như thế nào?"

**Lưu ý:**
- Không nói nhóm tự thiết kế hay đã làm ablation riêng cho ProgLoss/STAL hay NMS-free (đây là đặc trưng có sẵn của kiến trúc YOLO26).
- Suy luận NMS-free (one-to-one) giúp bỏ bước lọc NMS theo IoU, nhưng thực tế vẫn có thể sinh ra hộp dự đoán trùng (sẽ nói ở slide 12).

---

## 11 — Cấu hình huấn luyện (1:15)

**Trên slide:** Trái — *Tỷ lệ Co giãn Cạnh 10 px Theo Kích thước Ảnh*: `imgsz 960` → `5,0 px`, `imgsz 1280` → `6,7 px`, `imgsz 1920` → `10,0 px (1:1)` (chú thích: minh họa co giãn trên khung hình gốc 1920×1080, không phải thực nghiệm ablation). Phải — Bảng tham số: Đầu vào/Batch `1920 / 16`, Epochs/Dừng sớm `100 / 20`, Scale/Lật ngang `0,3 / Tắt`, Trọng số khởi tạo `YOLO26n / YOLO26s`, Suy luận `NMS-free`; dòng chữ xanh: `YOLO26s: GPU L4 · seed 145 · dừng sớm tại epoch 34`.

**Nói:**
> Quyết định quan trọng nhất ở bước huấn luyện là giữ **độ phân giải đầu vào ở mức cao: `imgsz = 1920`**.
> Thầy và các bạn có thể nhìn hình minh họa bên trái: giả sử trên ảnh gốc Full HD có một biển số ở xa với cạnh ngắn chỉ **10 pixel**. Nếu ta thu ảnh về kích thước 960 như thông thường, cạnh này co lại chỉ còn **5 pixel** — nhỏ hơn cả bước trượt nhỏ nhất (stride 8) của mạng, khiến đặc trưng biển số gần như bị xóa nhòa. Khi giữ ở mức **1920**, kích thước 10 pixel này được bảo toàn nguyên vẹn 1:1.
> Đi kèm với đó, nhóm tinh chỉnh hai tham số tăng cường dữ liệu cho sát thực tế:
> - Một là **giảm biên độ co giãn (Scale) xuống 0,3** để ảnh không bị thu nhỏ quá đà khi đang học.
> - Hai là **tắt hoàn toàn phép lật ngang (Horizontal Flip)** để giữ đúng chiều giao thông và cấu trúc biển số.
> Mô hình được huấn luyện tối đa 100 epoch với cơ chế dừng sớm 20 epoch; bản YOLO26s hội tụ và dừng sớm ở **epoch 34** trên GPU NVIDIA L4.

**Chuyển:** "Sau khi huấn luyện xong, làm sao để đo lường công bằng và tách bạch được các loại lỗi của mô hình?"

**Lưu ý:**
- Nhấn mạnh hình bên trái là **tính toán minh họa tỷ lệ co giãn trên ảnh Full HD**, không phải 3 lần train ablation ở 3 độ phân giải.

---

## 12 — Quy trình đánh giá & Độ đo (1:00)

**Trên slide:** Sơ đồ 4 bước: `1. Huấn luyện → 2. Chọn trên Val → 3. Khóa Trọng số & τ → 4. Đánh giá Test`. Bốn khối định nghĩa: `TP (Dự đoán đúng)`, `FP* (Báo động giả trên nền)`, `FN (Bỏ sót nhãn)`, `D (Dự đoán trùng — khung dư trên biển số đã khớp)`. Công thức khớp một-một $\text{IoU} \ge 0,5$, $P^* = \frac{TP}{TP+FP}$, $R = \frac{TP}{TP+FN}$, $F_1^*$. Chú thích cuối trang về $FP^*$ tách riêng $D$ và Precision chuẩn.

**Nói:**
> Về quy trình đánh giá, nhóm tuân thủ nguyên tắc: mọi việc chọn trọng số tốt nhất và chọn ngưỡng tin cậy $\tau$ đều làm trên tập **Val**; sau đó **khóa cứng cấu hình** rồi mới đem sang đánh giá trên tập **Test**.
> Khi chấm điểm, mỗi hộp dự đoán được ghép **một-một** với nhãn thật ở ngưỡng $\text{IoU} \ge 0,5$.
> Điểm đặc biệt trong cách phân tích của nhóm là **tách riêng lỗi hộp dự đoán trùng (ký hiệu là $D$)** ra khỏi lỗi **báo động giả trên vùng nền ($FP^*$)**.
> Tại sao lại tách như vậy? Vì dù mô hình chạy NMS-free, đôi khi trên cùng một biển số thật nó vẫn sinh ra thêm một hộp dư. Việc tách riêng $D$ và $FP^*$ giúp nhóm biết chính xác: khi mô hình sai là do nó **nhìn nhầm vật thể khác ngoài đường thành biển số**, hay chỉ là **vẽ dư hộp trên một biển số đã bắt trúng**.
> Bên cạnh Precision, Recall và F1 tùy chỉnh tại ngưỡng vận hành, nhóm vẫn báo cáo đầy đủ **mAP50, mAP50–95** chuẩn của Ultralytics và tốc độ **FPS**.

**Chuyển:** "Dựa trên bộ độ đo này, bước tiếp theo là tìm ra ngưỡng tin cậy $\tau$ phù hợp nhất trên tập Val."

**Lưu ý:**
- Nếu thầy hỏi về Precision chuẩn: chỉ ngay vào dòng chú thích cuối slide — Precision chuẩn tính gộp cả $D$ vào mẫu số ($TP / (TP + FP + D)$), còn trên slide có dấu sao (`*`) là đã tách $D$ ra báo cáo riêng để dễ phân tích lỗi.

---

## 13 — Lựa chọn ngưỡng tin cậy (1:00)

**Trên slide:** Trái — Biểu đồ *F1-Confidence Curve*. Phải — Hộp xanh: *Ngưỡng được chọn $\tau = 0,1$ (Đạt đỉnh YOLO26s $F_1^* = 0,733$ trong lưới khảo sát)*; Bảng đối chiếu trên tập Val (YOLO26s) giữa `conf 0,1` và `conf 0,2`: Điểm $F_1^*$ (`0,733` vs `0,727`), FP/khung hình* (`0,610` vs `0,336`), Trùng lặp/khung hình (`0,278` vs `0,144`).

**Nói:**
> Khi đưa mô hình vào chạy thực tế, việc chọn ngưỡng tin cậy $\tau$ là bài toán đánh đổi: nếu hạ ngưỡng thấp thì bắt được nhiều biển số mờ và xa hơn, nhưng đổi lại sẽ kéo theo nhiều hộp báo sai và hộp trùng hơn.
> Nhóm đã quét khảo sát trên tập Val và thấy rằng tại ngưỡng **$\tau = 0,1$**, điểm **$F_1^*$ đạt mức cao nhất là 0,733** trên lưới khảo sát (cao hơn mức 0,727 ở ngưỡng 0,2).
> Tất nhiên, nhìn vào bảng bên phải, cái giá phải trả khi hạ từ 0,2 xuống 0,1 là số báo động giả trung bình trên mỗi khung hình tăng từ **0,336 lên 0,610**, và hộp trùng tăng từ **0,144 lên 0,278**.
> Tuy nhiên, vì ưu tiên của bài toán là hạn chế bỏ sót các biển số khó ở xa, nhóm quyết định **chốt điểm vận hành tại $\tau = 0,1$** trước khi bước sang tập Test.

**Chuyển:** "Tại điểm vận hành $\tau = 0,1$ này, việc nâng cấp từ bản Nano lên bản Small mang lại hiệu quả cụ thể ra sao?"

**Lưu ý:**
- Gọi $\tau = 0,1$ là "điểm vận hành được chọn từ khảo sát thực nghiệm trên tập Val", không gọi là ngưỡng tối ưu tuyệt đối cho mọi bài toán.

---

## 14 — So sánh mô hình: YOLO26n và YOLO26s (1:00)

**Trên slide:** Trái — Biểu đồ cột ngang *So sánh mAP (0–100%)* giữa YOLO26n (xám) và YOLO26s (xanh) trên Val và Test. Phải — Bảng *Val @ conf 0,1*: Precision* (`91,9%` vs `91,5%`), Recall (`56,0%` vs `61,2%`), F1* (`69,6%` vs `73,3%`); Hộp nhấn mạnh: *+5,2 điểm % Recall trên tập Val — Chốt chọn YOLO26s cho đánh giá cuối cùng*.

**Nói:**
> Trên cùng bộ dữ liệu V3 và cùng cấu hình huấn luyện độ phân giải 1920, biểu đồ bên trái cho thấy **YOLO26s vượt trội hơn hẳn YOLO26n ở cả hai tập Val và Test**. Cụ thể, mAP50 trên tập Val tăng từ **65,8% lên 70,1%**, và trên tập Test tăng từ **63,6% lên 69,5%**.
> Nhìn vào bảng bên phải tại ngưỡng $\tau = 0,1$: trong khi độ chính xác Precision của hai mô hình gần như ngang nhau (xấp xỉ **91,5%**), thì **Recall của bản Small tăng vọt thêm 5,2 điểm phần trăm** (từ 56,0% lên 61,2%), kéo điểm F1 tăng lên **73,3%**.
> Điều này chứng tỏ khi tăng dung lượng mô hình lên bản Small, mạng có đủ năng lực biểu diễn hơn để bắt thêm nhiều biển số khó mà không làm giảm độ chính xác. Từ kết quả này, nhóm chính thức chọn **YOLO26s** làm mô hình cuối cùng.

**Chuyển:** "Vậy khi đem mô hình YOLO26s đã khóa này sang chấm điểm trên tập kiểm thử Test, kết quả tổng thể đạt được là bao nhiêu?"

**Lưu ý:**
- Như dòng chú thích cuối slide đã ghi rõ: đây là đối chiếu từ một lần chạy cho mỗi mô hình trên hai seed khác nhau, mang tính thực nghiệm định hướng lựa chọn mô hình chứ không tuyên bố kiểm định thống kê nhiều lần chạy.

---

## 15 — Kết quả mô hình cuối cùng (0:45)

**Trên slide:** 6 thẻ chỉ số lớn của *YOLO26s · Tập Kiểm thử V3 · Ngưỡng conf 0,1*: `69,5% mAP50`, `37,9% mAP50–95`, `93,7% Precision*`, `57,0% Recall`, `70,9% F1*`, `30,2 FPS (GPU L4)`. Dòng phụ: `0,593 FP/khung hình* · 33,1 ms/ảnh · NVIDIA L4 · Batch 1`.

**Nói:**
> Đây là bảng kết quả cuối cùng của **YOLO26s trên tập Test V3** tại ngưỡng 0,1:
> - Mô hình đạt **69,5% mAP50** và **37,9% mAP50–95**.
> - Tại điểm vận hành, **Precision tùy chỉnh đạt rất cao: 93,7%**, trung bình mỗi khung hình chỉ có khoảng **0,593 báo động giả**, và điểm **F1 đạt 70,9%**.
> - Về tốc độ, thời gian suy luận trung bình là **33,1 mili-giây một ảnh**, tương đương **30,2 FPS** trên GPU L4 ở độ phân giải cao 1920 — hoàn toàn đáp ứng được tốc độ xử lý thời gian thực.
>
> Tuy nhiên, nhìn thẳng vào con số **Recall 57,0%**, chúng ta thấy rõ một thực tế: dù mô hình khoanh rất chuẩn (Precision gần 94%), nó vẫn bỏ sót một lượng đáng kể biển số trong những cảnh giao thông dày đặc. Tại sao lại như vậy? Slide tiếp theo sẽ giải thích rõ nguyên nhân.

**Chuyển:** "Để hiểu vì sao Recall tổng thể chỉ ở mức 57%, nhóm đã đi sâu phân tích khả năng phát hiện theo kích thước biển số."

**Lưu ý:**
- Không dùng con số Precision 93,7% để khen mô hình hoàn hảo; sự thẳng thắn chỉ ra Recall 57% và giải thích nó ở slide 16 chính là điểm cộng lớn nhất về tư duy học thuật.
- 30,2 FPS là tốc độ suy luận của mô hình (preprocess + inference + postprocess trên GPU L4), chưa tính thời gian đọc/ghi file từ ổ cứng.

---

## 16 — Phát hiện vật thể nhỏ & Phân tích lỗi (1:30)

**Trên slide:** Thanh tiêu đề phụ: *Cạnh ngắn $s = \min(w, h)$ tính theo pixel ảnh gốc · Recall@MinSize(k)*. Hai biểu đồ *val -- conf 0.1, IoU 0.5* và *test -- conf 0.1, IoU 0.5*: trục tung trái là *recall cộng dồn ($\ge k$ px)*, trục tung phải (cột xám) là *số GT mỗi nhóm*, trục hoành là *cạnh ngắn GT (px ảnh gốc)*. Chú thích dưới: *Bộ dữ liệu V3 (Val: 6.570 GT; Test: 8.400 GT) · Sai số vài pixel làm giảm mạnh IoU đối với biển số siêu nhỏ*.

> ⚠️ **Trước khi trình bày:** hình trên slide 16 trong file `.pptx`/`.pdf` hiện tại **vẫn là bản cũ đo theo độ rộng** (trục hoành ghi `độ rộng GT`, val bắt đầu từ 8 px). Phải thay bằng `paper/figures/recall_by_width_px.png` (bản đo theo cạnh ngắn, trục ghi `cạnh ngắn GT`) rồi xuất lại PDF — các con số trong script dưới đây khớp với **hình mới**, không khớp hình cũ.

**Nói:**
> Thay vì chỉ nhìn một con số Recall trung bình, nhóm phân tích **Recall cộng dồn theo cạnh ngắn của biển số**, tức là chiều nhỏ hơn giữa rộng và cao, tính trên ảnh gốc. Mỗi điểm trên đường xanh là Recall của tất cả các biển có cạnh ngắn **từ k pixel trở lên**.
> Nhìn vào hai biểu đồ, thầy và các bạn sẽ thấy:
> - Các **cột xám** cho thấy tập Test có **rất nhiều biển siêu nhỏ**: khoảng **một phần ba số biển** có cạnh ngắn **dưới 6 pixel**. Tập Val thì không có biển nào dưới 4 pixel.
> - Tính trên toàn bộ biển, Recall là **61,2% trên Val** và **57,0% trên Test**. Nhưng trên tập Test, chỉ cần xét các biển từ **10 pixel trở lên** là Recall đã vọt lên **92%**, và từ **20 pixel** trở lên đạt khoảng **95%**.
> - Ngược lại, nhóm biển dưới 6 pixel chỉ bắt được **khoảng 9%**. Nghĩa là gần như toàn bộ phần Recall bị hụt nằm ở nhóm biển siêu nhỏ này.
>
> Có hai nguyên nhân: một là ở quá xa, biển chỉ còn vài điểm ảnh mờ nhòe; hai là với hộp nhãn cực nhỏ, **chỉ lệch 1–2 pixel là IoU đã tụt dưới 0,5** và bị tính là bỏ sót.
> Ngoài ra, nhóm cũng ghi nhận một điểm bất thường trên Val: **nhóm biển 25 pixel** có Recall chỉ khoảng **22%**, trong khi hai nhóm kế bên đạt gần 90% — đó là lý do đường Val nhảy vọt ở mốc 26. Nguyên nhân cụ thể nhóm chưa kiểm tra sâu.

**Chuyển:** "Từ mô hình đã huấn luyện và đánh giá này, nhóm đã đóng gói và đưa vào hai ứng dụng thực tế. Em xin chuyển sang phần trình bày và demo trực tiếp."

**Lưu ý / số liệu dự phòng khi bị hỏi (theo paper, YOLO26s seed 145, $\tau = 0{,}1$):**
- **Test:** $R_{\ge k}$ = 0,570 (toàn bộ) → **0,920** tại $k=10$ → **0,948** tại $k=20$ → 0,949 tại $k=28$ rồi đi ngang. Dưới 6 px: 2.766 hộp (32,9% tập test), bắt được 261 (9,4%); dưới 4 px: 1.293 hộp, bắt được 29 (2,2%).
- **Val:** đi ngang 0,612 tới $k=4$ (không có biển < 4 px), tăng chậm tới 0,804 tại $k=20$, 0,817 tại $k=25$, nhảy lên **0,941** tại $k=26$, 0,947 tại $k=28$. Từ $k=4$ tới 25 Val thấp hơn Test; từ $k=26$ hai đường gần trùng (chênh ≤ 0,015).
- **Nhóm 25 px trên Val:** 361 hộp, Recall 0,224 (nhóm 24 px: 0,895; 26 px: 0,862); chiếm 5,5% hộp nhãn nhưng 11,0% số hộp bị sót. **Chưa rõ nguyên nhân** (cảnh quay hay sai số gán nhãn) — không suy đoán.
- **Hai thang đo khác nhau:** biểu đồ này dùng **cạnh ngắn** $\min(w,h)$; bảng 3 nhóm trong paper (< 20 / 20–27 / ≥ 28 px) dùng **chiều rộng** $w$ — mốc px của hai bảng **không so trực tiếp**. Nếu bị hỏi bảng 3 nhóm: Val 0,234 / 0,453 / 0,854; Test 0,401 / 0,907 / 0,960.
- **Vì sao Recall tổng Val ≈ Test:** hai yếu tố bù trừ — Test nhiều biển nhỏ hơn (68,2% biển < 20 px theo chiều rộng, Val 26,6%) kéo Recall xuống, nhưng Recall trong từng nhóm kích thước của Test lại cao hơn Val. Không kết luận "phân bố kích thước không ảnh hưởng".
- Không nói lại các số cũ của bản đo theo độ rộng (vd "từ 15–20 px Recall 85–90%").

---

## 17 — Tích hợp mô hình & Demo trực tiếp (1:45)

**Trên slide:** *Trọng số đã huấn luyện → Triển khai Hai ứng dụng Thực tế (Demo trực tiếp)*:
1. *Tool Rà soát Nhãn và gán nhãn* (Gợi ý AI tự động · Con người hiệu chỉnh trực tiếp).
2. *Ứng dụng Demo Gradio* (Ảnh đầu vào → Tọa độ hộp bao + Độ tin cậy + Độ trễ).

**Nói (0:25 đầu — giới thiệu trên slide trước khi bật cửa sổ app):**
> Nhóm không chỉ dừng lại ở file trọng số trên notebook mà đã tích hợp mô hình vào **hai ứng dụng thực tế**:
> - Một là **Tool Rà soát và Gán nhãn** phía bên trái: dùng mô hình để gợi ý các biển số bằng khung nét đứt, giúp người gán nhãn duyệt và chỉnh sửa trực tiếp.
> - Hai là **Ứng dụng Demo Gradio** phía bên phải: cho phép tải ảnh giao thông bất kỳ lên, chạy YOLO26s với đúng cấu hình đã khóa (`imgsz = 1920`, `conf = 0,1`, `NMS-free`), trả về ảnh đã khoanh biển, bảng tọa độ chi tiết và thời gian chạy.
> Bây giờ em xin chuyển sang màn hình ứng dụng để demo trực tiếp ạ.

**Kịch bản thao tác Live Demo (1:20):**
- **[0:30] Trên Review Tool (`localhost:8765`):**
  > "Đầu tiên là công cụ Review Tool của nhóm. Như thầy và các bạn thấy trên khung hình đông xe này, các hộp gợi ý từ AI đã được hiển thị sẵn. Người duyệt chỉ cần bấm chấp nhận các gợi ý đúng, kéo chỉnh lại khung bao nếu hơi lệch, hoặc vẽ thêm nếu sót, rồi bấm Lưu. Công cụ này chính là trợ thủ giúp nhóm hoàn thành gần 70.000 nhãn vừa qua."
- **[0:50] Trên Gradio Demo App (`localhost:7860`):**
  > "Tiếp theo là ứng dụng nhận diện trên Gradio. Em sẽ chọn một bức ảnh giao thông góc rộng có cả ô tô và nhiều xe máy ở các khoảng cách khác nhau, sau đó bấm **Nhận diện**.
  > Kết quả trả về ngay lập tức: bên phải là ảnh đã được khoanh các hộp biển số kèm điểm tin cậy; phía dưới là tổng số biển phát hiện được (ví dụ 13 biển), thời gian xử lý, và bảng tọa độ pixel chi tiết của từng hộp. Có thể thấy mô hình bắt rất tốt cả những biển xe máy đi thành cụm, và chỉ bỏ sót một vài biển ở quá xa phía chân cầu."

*(Nếu không bật được app trực tiếp hoặc hết giờ, chỉ thẳng vào 2 ảnh chụp màn hình rất rõ nét có sẵn trên Slide 17 và đọc đúng đoạn mô tả trên — mất đúng 45 giây).*

**Chuyển:** "Từ toàn bộ quá trình xây dựng dữ liệu, thực nghiệm và triển khai ứng dụng, em xin đi đến slide tổng kết cuối cùng."

---

## 18 — Kết luận & Hướng phát triển (0:45)

**Trên slide:** Trái — *Kết luận chính*:
- Tăng **+5,2 điểm % Recall** trên tập Val (YOLO26s so với YOLO26n).
- Đạt **69,5% mAP50** và **30,2 FPS** trên tập kiểm thử.
- Xác lập điểm **đánh đổi ngưỡng – sai số** rõ ràng tại $\tau = 0,1$.
Phải — *Hạn chế & Hướng phát triển*:
- **Biển số siêu nhỏ ở xa** vẫn là thách thức lớn.
- **Mở rộng dữ liệu** đa bối cảnh và kỹ thuật chia mảnh (tiling).
- Tích hợp bước **nắn thẳng & đọc ký tự OCR** (Giai đoạn 2).

**Nói:**
> Để khép lại bài báo cáo, nhóm xin đúc kết **3 kết luận chính** và **3 hướng phát triển**:
> Về kết quả đạt được:
> - Thứ nhất, trên bộ dữ liệu V3 gần 70.000 biển số do nhóm tự xây dựng và kiểm duyệt, việc nâng cấp lên **YOLO26s ở độ phân giải 1920** giúp tăng **5,2 điểm phần trăm Recall** trên tập Val so với bản Nano.
> - Thứ hai, trên tập kiểm thử Test, mô hình đạt **69,5% mAP50**, độ chính xác **Precision tùy chỉnh đạt 93,7%** với tốc độ thời gian thực **30,2 FPS** trên GPU L4.
> - Thứ ba, nhóm đã khảo sát và xác lập rõ ràng bài toán đánh đổi giữa khả năng bắt biển khó và tỷ lệ báo giả tại ngưỡng vận hành **$\tau = 0,1$**.
>
> Về hạn chế và hướng phát triển tiếp theo:
> - Thách thức lớn nhất hiện nay vẫn là nhóm **biển số siêu nhỏ ở cự ly rất xa**; trong tương lai nhóm hướng tới thử nghiệm kỹ thuật **chia mảnh khung hình (tiling)** kết hợp mở rộng thêm dữ liệu đa bối cảnh (như ban đêm, trời mưa, và bổ sung thêm ảnh nền trống vào tập đánh giá).
> - Cuối cùng là ghép nối đầu ra của bộ phát hiện này với mô-đun **nắn thẳng phối cảnh và đọc ký tự OCR** để hoàn thiện hệ thống nhận dạng biển số đầu-cuối (Giai đoạn 2).
>
> Phần trình bày của nhóm em đến đây là hết. Cảm ơn thầy và các bạn đã lắng nghe, nhóm rất mong nhận được câu hỏi và góp ý từ thầy và các bạn ạ!

---

## Công thức nhẩm nhanh "3 ý/slide" cho Người B (1 phút trước khi lên bục)

- **Slide 10 (Kiến trúc YOLO26):** Thiết kế 2 nhánh (học 1-nhiều, suy luận 1-một NMS-free) → Hỗ trợ vật thể nhỏ (ProgLoss / STAL) → Nâng từ bản cơ sở `YOLO26n` lên `YOLO26s`.
- **Slide 11 (Cấu hình Train):** Giữ độ phân giải cao `imgsz = 1920` (minh họa biển 10px không bị co về 5px) → Giảm `scale = 0,3` & tắt `lật ngang` → Hội tụ sớm ở epoch 34 trên GPU L4.
- **Slide 12 (Quy trình & Độ đo):** Quy trình khóa cấu hình trên Val rồi mới sang Test → Ghép 1-một ở $\text{IoU} \ge 0,5$ → Tách riêng **hộp dư trùng lặp ($D$)** khỏi **báo giả trên nền ($FP^*$)** để bắt đúng bệnh.
- **Slide 13 (Chọn ngưỡng $\tau$):** Đánh đổi giữa bắt biển khó và báo giả → Quét trên Val đạt đỉnh $F_1^* = 0,733$ tại **$\tau = 0,1$** → Chấp nhận FP/frame tăng nhẹ (0,610) để ưu tiên không sót biển xa.
- **Slide 14 (So sánh n vs s):** `YOLO26s` thắng `YOLO26n` trên cả Val & Test (mAP50 Val 70,1%, Test 69,5%) → Precision ngang nhau (~91,5%) nhưng **Recall Val tăng +5,2%** → Chốt chọn `YOLO26s`.
- **Slide 15 (Kết quả Test cuối):** mAP50 **69,5%**, Precision* **93,7%**, F1* **70,9%** → Tốc độ thời gian thực **30,2 FPS** (33,1 ms/ảnh trên L4) → Nhìn thẳng vào **Recall 57,0%** để dẫn sang phân tích kích thước.
- **Slide 16 (Phân tích cạnh ngắn & Lỗi):** Đo theo cạnh ngắn min(w,h); Test có ~1/3 biển < 6 px (chỉ bắt ~9%) → Recall Test từ 57% lên **92% khi ≥ 10 px**, **~95% khi ≥ 20 px** → Lý do: biển xa mờ + lệch 1–2 px là rớt IoU 0,5; Val có nhóm 25 px bất thường (~22%), chưa rõ nguyên nhân.
- **Slide 17 (Tích hợp & Demo):** Đóng gói vào 2 app thật → **Review Tool** (AI gợi ý nét đứt, người duyệt) → **Gradio Demo** (nhận ảnh, xuất hộp + bảng tọa độ + thời gian chạy).
- **Slide 18 (Kết luận & Hướng mở):** 3 kết quả (+5,2% Recall Val / 69,5% mAP50 & 30,2 FPS Test / chốt điểm đánh đổi $\tau = 0,1$) → 3 hướng mở (giải quyết biển siêu nhỏ bằng Tiling / mở rộng dữ liệu & ảnh nền / làm Giai đoạn 2: Nắn thẳng + OCR).

# Tài liệu ôn tập — Chuẩn bị vấn đáp đồ án `cs2203-vlpr` (Stage 1: Plate Detection)

**Mục đích:** Giúp nắm vững toàn bộ luồng xử lý (pipeline) và chi tiết triển khai của **Stage 1 (Phát hiện biển số xe)** để trả lời câu hỏi vấn đáp của giảng viên. Tài liệu gồm 4 phần:
1. Bản đồ thuật ngữ theo thứ tự pipeline (kèm sơ đồ & hình minh họa trực quan)
2. Bộ 38 câu hỏi vấn đáp kèm đáp án bám sát code và `SPEC.md`
3. Các điểm yếu dễ bị hỏi xoáy và cách ứng phó
4. Kế hoạch ôn tập

**Nguồn đối chiếu:** `SPEC.md`, `src/lpr/stage1_dataset.py`, `src/lpr/demo.py`, `src/lpr/config.py`, `src/lpr/device.py`, `notebooks/stage1_plate_detector_vi.ipynb` (đã đối chiếu toàn bộ cell code thực thi gồm `train_stage1`, `predict_split`, `match_image`, `score_predictions`, `sweep_validation`, `measure_speed`, `write_summary`). Các mục đánh dấu ★ là nội dung trọng tâm cần ưu tiên nắm chắc.

**Phạm vi (cập nhật 2026-11-25, theo `main` sau PR #41):** pipeline gồm Dữ liệu V3 -> Stage 1 (YOLO26n, suy luận NMS-free) -> Demo localhost chỉ detect. **Stage 2 (đọc ký tự) đã bỏ do hết thời gian** (`SPEC.md`, PR #40): nhóm chỉ giao bài toán *phát hiện biển số*, coi đây là bước trung gian quan trọng của ALPR. Demo **không crop biển, không đọc ký tự**; đừng nói với giảng viên rằng pipeline đã end-to-end.

---

## Phần 1. Bản đồ thuật ngữ theo thứ tự pipeline

### 0. Bài toán tổng thể (Stage 1 — Phát hiện biển số)
- **LPR / ALPR (Automatic License Plate Recognition):** Bài toán tự động nhận diện biển số xe từ ảnh hoặc video giao thông.
- **Trọng tâm Stage 1 (License Plate Detection):** Định vị chính xác khung hình chữ nhật (bounding box) bao quanh biển số xe trong khung hình toàn cảnh (ảnh gốc thường `1600 × 1200`, một số `1920 × 1080` / `2560 × 1440`; khi train được letterbox sao cho cạnh dài = 1920), kể cả khi xe ở xa và biển số có kích thước rất nhỏ (`< 20 px`).
- **Đầu ra của Stage 1:** Tọa độ bounding box `(x1, y1, x2, y2)` kèm độ tự tin (`confidence score`). Demo hiện vẽ box + conf lên ảnh và liệt kê toạ độ box trong bảng; không có bước crop biển hay đọc ký tự (Stage 2 đã bỏ).

#### Hình minh họa 1: Luồng tổng thể pipeline Stage 1 (Plate Detection)

```mermaid
flowchart LR
    A["Dữ liệu thô từ Video/Ảnh<br/>(nhiều độ phân giải)"] --> B["Chuẩn bị Dataset V3<br/>(Check hợp lệ, Dedup MD5+dHash,<br/>Chia 8:1:1 theo cảnh)"]
    B --> C["Huấn luyện YOLO26n<br/>(imgsz=1920, fliplr=0, scale=0.3)"]
    C --> D["Quét ngưỡng trên tập VAL<br/>(Chốt CHOSEN_CONF)"]
    D --> E["Đo tập TEST 1 lần duy nhất<br/>& Khóa vào summary.json"]
    E --> F["Demo Gradio<br/>(Vẽ box + conf, bảng toạ độ)"]
    F -.->|"đã bỏ"| G["Stage 2: crop biển -> đọc ký tự"]
```

```text
+---------------------------------------------------+
| Ảnh toàn cảnh giao thông                          |
|                                                   |
|        +-------------+                            |
|        |   Xe ô tô   |                            |
|        |  +-------+  |  ---[Stage 1: Detect]--->  Box xanh quanh biển + conf
|        |  |51F-123|  |  Toạ độ: (x1, y1, x2, y2)  (demo vẽ box và in bảng toạ độ;
|        |  +-------+  |  Độ tự tin: conf >= ngưỡng  crop + đọc ký tự là Stage 2, đã bỏ)
|        +-------------+                            |
+---------------------------------------------------+
```

---

### 1. Dữ liệu (Dataset V3 — bản train cuối)
- ★ **Số liệu V3 (dựng 2026-11-24):** 31 nguồn đã duyệt (24 video cũ, 4 video mới, 3 bộ Roboflow `cph`, `bienso`, `plate`), **6617 ảnh, 69594 box**, 1 class `plate`. Split 8/1/1 theo cảnh: train 5461 ảnh / 54624 box; val 611 / 6570 (video `v8c7e8101c8`, `v3dce772186`); test 545 / 8400 (video `v2a8d0a189d`, `mixed`). Val/test được chỉ định bằng `--val-source` / `--test-source`; mọi nguồn còn lại vào train.
- **Điểm yếu cần biết:** val chỉ có 2 cảnh (SPEC đề nghị >= 3); test lệch về biển nhỏ; Roboflow mỗi bộ được coi là 1 nhóm.
- ★ **Định dạng nhãn YOLO:** Mỗi dòng gồm `class cx cy w h` (tọa độ tâm và kích thước đã chuẩn hóa về đoạn `[0, 1]` theo chiều rộng/cao của ảnh); đi kèm file cấu hình `data.yaml` và thư mục `images/` + `labels/`.
- **AABB (Axis-Aligned Bounding Box):** Khung chữ nhật có cạnh song song với trục ảnh (phân biệt với OBB — khung xoay theo góc nghiêng, hoặc polygon 4 đỉnh).
- **Frame nền (Negative sample):** Ảnh không có biển số, đi kèm file nhãn `.txt` rỗng; dùng để đánh giá tỷ lệ báo nhầm (False Positive) của mô hình.
- ★ **IoU (Intersection over Union):** Tỷ số giữa diện tích phần giao và diện tích phần hợp của hai bounding box. Đây là nền tảng cho việc lọc nhãn trùng, thuật toán NMS và cách tính mAP.
- **Khử trùng lặp dữ liệu (Deduplication):**
  - *MD5:* Phát hiện các file ảnh giống hệt nhau từng byte.
  - ★ *Perceptual hash (dHash) + khoảng cách Hamming:* Phát hiện các ảnh gần giống nhau về mặt thị giác (ví dụ các frame liên tiếp trong video).
- ★ **Rò rỉ dữ liệu (Data leakage):** Hiện tượng các frame gần giống nhau từ cùng một đoạn video bị chia vào cả tập train và tập test, làm điểm số trên tập test cao giả tạo nhưng mô hình lại kém khi gặp bối cảnh mới.
- ★ **Chia tập dữ liệu theo cảnh (Group / Scene split):** Gom các ảnh thuộc cùng một bối cảnh/video (`group`, `video_id`, `--scene-map`) vào chung một tập, sau đó mới chia train/val/test theo tỷ lệ 8/1/1.
- **Vai trò của Train / Val / Test:** Tập `train` để học trọng số, tập `val` để chọn siêu tham số và ngưỡng quyết định, còn tập `test` chỉ chạy đúng một lần cuối cùng để báo cáo kết quả khách quan.
- **Tập kiểm thử độc lập:** Nguồn dữ liệu truyền qua `--test-source` được khóa cố định vào tập `test`.
- **Phân nhóm kích thước vật thể:** Chia theo chiều rộng (`w_px`) của box biển số trên ảnh gốc thành 3 nhóm: `< 20 px`, `20–27 px`, và `>= 28 px`.
- **Quản lý phiên bản dữ liệu (Dataset versioning):** Đảm bảo tính tái lập thông qua `dataset_version.json`, mã băm `sha256` và danh sách `manifest.csv`.

#### Hình minh họa 2: Hệ tọa độ nhãn YOLO và chỉ số IoU

```text
  (0,0) ---------------- Chiều rộng ảnh W ----------------> (1,0)
    |
    |          +<------ w ------>+
    |          +-----------------+   ^
    |          |                 |   |
  Chiều        |        *        |   h     Nhãn YOLO: class cx cy w h
  cao H        |     (cx, cy)    |   |     Trong đó:
    |          +-----------------+   v       cx = X_tâm / W   ;  cy = Y_tâm / H
    v                                        w  = Rộng_box / W;  h  = Cao_box / H
  (0,1)                                                     (1,1)


  Minh họa IoU (Intersection over Union):
  +---------------+
  | Box A         |
  |       +-------+-------+         Diện tích phần Giao (////)
  |       |///////|       |   IoU = ---------------------------  (nằm trong [0, 1])
  +-------+-------+       |         Diện tích phần Hợp (A U B)
          |         Box B |
          +---------------+

  Các mốc IoU trong dự án:
  0.0                   0.5         0.7             0.9      0.999
  |---------------------|-----------|---------------|----------|
                        mAP50   SUSPECT_IOU      BOX_IOU   SAME_PLATE_IOU
                                (cảnh báo)    (khớp dedup) (xoá box vẽ đè)
```

#### Hình minh họa 3: So sánh Chia ngẫu nhiên (Data Leakage) vs. Chia theo cảnh (Scene Split)

```text
[SAI] Chia ngẫu nhiên theo từng ảnh (Random Split) -> GÂY RÒ RỈ DỮ LIỆU (DATA LEAKAGE):
  Video Cảnh A:  [Frame 01]   [Frame 02]   [Frame 03]   [Frame 04]
                     |            |            |            |
                     v            v            v            v
                   TRAIN        TEST         TRAIN         VAL
                 (Frame 01 và Frame 02 cách nhau 0.03 giây, gần như giống hệt nhau
                  -> Mô hình học thuộc lòng ở Train và đạt điểm Test cao giả tạo!)

[ĐÚNG] Chia theo cảnh quay (Group / Scene Split - tỷ lệ 8:1:1):
  Cảnh A (400 ảnh) + Cảnh B (400 ảnh)  ===>  Tập TRAIN (80%)
  Cảnh C (100 ảnh)                     ===>  Tập VAL   (10%)
  Cảnh D (100 ảnh)                     ===>  Tập TEST  (10%)
  -> Không có bất kỳ bối cảnh hay chiếc xe nào xuất hiện ở cả Train lẫn Test.
```

#### Hình minh họa 4: Lưu đồ thuật toán khử trùng lặp (Deduplication) trong `stage1_dataset.py`

```mermaid
flowchart TD
    A["Các cặp ảnh trong cùng 1 cảnh (scene/group)"] --> B{"Ảnh có nhãn biển số<br/>hay là Frame nền rỗng?"}
    B -->|"Frame nền rỗng<br/>(Negative sample)"| C{"Trùng mã băm MD5<br/>(giống tuyệt đối từng byte)?"}
    C -->|"Có"| G["Gom vào cùng 1 cụm<br/>(Union-Find)"]
    C -->|"Không"| H["Giữ nguyên cả hai"]
    B -->|"Ảnh có biển số"| D{"Trùng MD5 HOẶC<br/>Khoảng cách dHash <= 6?"}
    D -->|"Không"| H
    D -->|"Có (Ảnh gần-trùng)"| E{"Bộ box khớp nhau?<br/>(same_boxes: IoU >= 0.9)"}
    E -->|"Không (Xe đã di chuyển)"| H
    E -->|"Có"| G
    G --> I["Trong mỗi cụm: Chỉ giữ lại 1 ảnh đại diện<br/>(ưu tiên ảnh có nhiều box nhất)"]
```

---

### 2. Stage 1 — Bộ phát hiện biển số (Detector)

**Mô hình**
- ★ **YOLO:** Họ mô hình phát hiện vật thể một giai đoạn (one-stage detector) với cấu trúc 3 phần: *Backbone* (trích xuất đặc trưng), *Neck* (trộn đặc trưng đa tỉ lệ), và *Head* (dự đoán tọa độ + phân lớp). Thiết kế anchor-free giúp mô hình suy luận nhanh và đơn giản.
- **YOLO26n:** Phiên bản *nano* — nhẹ và nhanh nhất trong họ `n / s / m / l / x`.
- ★ **Học chuyển giao (Transfer learning / Fine-tuning):** Khởi tạo từ trọng số `yolo26n.pt` đã huấn luyện sẵn trên tập COCO thay vì train từ đầu (from scratch).
- ★ **Bước nhảy đặc trưng (Stride 8 / 16 / 32) và bản đồ đặc trưng đa tỉ lệ:** Giải thích lý do vật thể nhỏ rất dễ bị mất thông tin ở các tầng sâu (stride lớn).
- **Kỹ thuật phát hiện vật thể nhỏ (Small object detection):** Tăng độ phân giải đầu vào (`imgsz`), cắt nhỏ ảnh (tiling / SAHI), điều chỉnh tăng cường dữ liệu.

#### Hình minh họa 5: Tại sao biển số nhỏ (`< 20 px`) bắt buộc phải dùng `imgsz=1920`?

```text
Giả sử biển số trên ảnh gốc Full HD (1920×1080) có kích thước thật: 16 × 16 px.
Tầng đặc trưng chi tiết nhất của YOLO có Stride = 8 (cứ 8×8 pixel ảnh đầu vào gộp thành 1 ô đặc trưng):

Trường hợp 1: Thu nhỏ ảnh về imgsz = 640 (giảm 3 lần mỗi chiều)
  -> Kích thước biển số chỉ còn: 16 / 3 ≈ 5.3 × 5.3 px
  -> Khi đi qua tầng Stride 8 (8×8 px/ô):
     +-------+-------+
     |  [.]  |       |   Biển số (5.3 px) LỌT THỎM bên trong chưa đầy 1 ô lưới (8 px)!
     | 5.3px |       |   -> Đặc trưng bị hòa lẫn hoàn toàn vào nền xung quanh.
     +-------+-------+

Trường hợp 2: Giữ nguyên imgsz = 1920 (độ phân giải gốc)
  -> Kích thước biển số giữ nguyên: 16 × 16 px
  -> Khi đi qua tầng Stride 8 (8×8 px/ô):
     +-------+-------+
     |#######|#######|   Biển số (16 px) phủ trọn 2 × 2 = 4 ô lưới trên feature map!
     +-------+-------+   -> Đủ thông tin hình học và ngữ cảnh để Head phát hiện chính xác.
     |#######|#######|
     +-------+-------+
```

**Huấn luyện**
- ★ **Các siêu tham số chính:** Độ phân giải `imgsz`, kích thước lô `batch`, số vòng lặp `epochs`, và cơ chế dừng sớm `early stopping (patience)`.
- ★ **Tăng cường dữ liệu (Data Augmentation):** Mosaic, co giãn tỉ lệ (scale), lật ảnh (flip), biến đổi màu HSV. Cần nắm rõ vì sao đồ án đặt `fliplr=0` và `scale=0.3` khác với mặc định của Ultralytics.
- **Lưu trữ & Khôi phục (Checkpoint / Resume):** `best.pt` (tốt nhất trên tập val) và `last.pt` (epoch gần nhất, rất quan trọng khi Google Colab bị ngắt kết nối giữa chừng).
- **Tính tái lập (Reproducibility):** Cố định phiên bản `ultralytics==8.4.215`, lưu cấu hình vào `config.json`, cố định `seed`.
- **Xử lý tràn bộ nhớ GPU (CUDA OOM):** Các bản cập nhật gần đây trong code đã chia nhỏ (chunk) quá trình dự đoán để tránh tràn VRAM khi chạy ở độ phân giải cao.

**Hậu xử lý và chọn ngưỡng**
- ★ **Ngưỡng tự tin (`conf`)** và ★ **NMS (Non-Maximum Suppression)**: pipeline dùng chế độ NMS-free (`nms=False`) nên chỉ chọn `conf`, không có ngưỡng `NMS IoU`. Vẫn cần hiểu NMS và IoU để giải thích vì sao YOLO cũ cần bước này.
- ★ **Nguyên tắc chọn ngưỡng:** Tìm ngưỡng tối ưu trên tập `val`, sau đó khóa cứng và chỉ đánh giá trên tập `test` đúng một lần (tránh lỗi *tuning on test*).
- **Quét lưới ngưỡng (Threshold sweep):** Thử các mức trên lưới `CONF_GRID` (8 mức, 0.1 đến 0.8).

#### Hình minh họa 6: Quy trình Huấn luyện, Chọn ngưỡng trên Val và Khóa kết quả Test

```mermaid
flowchart LR
    subgraph TrainPhase ["1. Pha Huấn luyện (state: training -> train_done)"]
        T1["Tập TRAIN"] --> T2["Fine-tune YOLO26n<br/>(imgsz=1920, fliplr=0, scale=0.3)"]
        T2 --> T3["Lưu last.pt & best.pt<br/>+ config.json"]
    end

    subgraph ValPhase ["2. Pha Chọn ngưỡng (trên tập VAL)"]
        V1["Tập VAL"] --> V2["Quét lưới Threshold Sweep<br/>(CONF_GRID)"]
        T3 --> V2
        V2 --> V3["Chốt CHOSEN_CONF"]
    end

    subgraph TestPhase ["3. Pha Đánh giá cuối & Demo (state: evaluated)"]
        V3 --> E1["Đo tập TEST đúng 1 lần duy nhất"]
        E1 --> E2["Khóa kết quả vào summary.json<br/>(Từ chối chạy lại trên cùng thư mục)"]
        E2 --> E3["Ứng dụng Demo Gradio<br/>(Đọc cứng ngưỡng từ summary.json)"]
    end
```

**Chỉ số đánh giá (Metrics) — Giải thích chi tiết cho người mới bắt đầu**

Để đánh giá xem mô hình phát hiện biển số hoạt động tốt hay kém, ta không chỉ nói cảm tính mà dựa vào hệ thống các thông số đo lường chuẩn dưới đây:

#### 1) Thế nào là một lần dự đoán "Trúng" hay "Trượt"?
Khi đưa một bức ảnh vào mô hình, có hai loại khung chữ nhật:
- **Ground Truth (GT — Nhãn thật):** Khung biển số thật do con người vẽ sẵn trong tập dữ liệu.
- **Prediction (Khung dự đoán):** Khung do mô hình tự khoanh, đi kèm một điểm số tự tin **`conf`** (từ `0.0` đến `1.0`, ví dụ `conf = 0.85` nghĩa là mô hình tự tin 85% đây là biển số).

Một khung dự đoán chỉ được giữ lại khi có `conf >= ngưỡng đã chọn (CHOSEN_CONF)`. Sau đó, ta đem so sánh khung dự đoán này với nhãn thật bằng độ chồng khớp **IoU**:

#### Hình minh họa 7a: Minh họa trực quan TP, FP, FN trên một bức ảnh giao thông

```text
+-------------------------------------------------------------------------+
| Bức ảnh kiểm thử có 3 xe (3 biển số thật GT1, GT2, GT3)                 |
|                                                                         |
|   [Xe 1]                 [Xe 2]                [Xe 3 ở xa]   [Biển báo] |
|  +---------+            +---------+            +--------+    ...........|
|  | GT1     |            | GT2     |            | GT3    |    : Pred C  :|
|  | +---------+          |         |            +--------+    : (Khoanh :|
|  +-| Pred A  |          +---------+             (Không có    :  nhầm!) :|
|    +---------+               ^                  khung dự     :.........:|
|   IoU = 0.82 >= 0.5          |                  đoán nào)         ^     |
|         |               +---------+                 |             |     |
|         |               | Pred B  |                 |             |     |
|         |               +---------+                 |             |     |
|         |              IoU = 0.20 < 0.5             |             |     |
+---------|--------------------|----------------------|-------------|-----+
          v                    v                      v             v
      [  TP  ]             [ FP + FN ]            [  FN  ]      [  FP  ]
    (Bắt trúng!)        (Pred B lệch quá xa      (Bỏ sót biển  (Báo nhầm vào
                         nên tính là 1 báo nhầm   số thật GT3)  vật không phải
                         FP, còn GT2 bị bỏ sót                  biển số)
                         nên tính thêm 1 FN)
```

#### 2) Ba con số đếm gốc: TP, FP, FN
- ★ **TP (True Positive — Bắt trúng):** Có biển số thật trên ảnh và mô hình khoanh trúng vị trí biển số đó (khung dự đoán khớp với nhãn thật với `IoU >= 0.5`).
  - *Lưu ý:* Mỗi biển số thật chỉ được ghép tối đa với **1** khung dự đoán có `conf` cao nhất. Nếu mô hình vẽ 2 khung đè lên cùng 1 biển số, chỉ khung tốt nhất được tính là **TP**, khung thừa còn lại bị phạt thành **FP** (gọi là lỗi *duplicate box*).
- ★ **FP (False Positive — Báo nhầm / Báo giả):** Mô hình khoanh một khung bảo là biển số, nhưng thực tế là **sai**. Có 3 nguyên nhân gây ra FP:
  1. Khoanh nhầm vào vật thể khác (biển quảng cáo, biển báo giao thông, đèn xe, chữ trên thùng xe).
  2. Khoanh vào đúng chiếc xe có biển số nhưng khung bị lệch quá nhiều so với biển thật (`IoU < 0.5`).
  3. Khoanh trùng 2 khung lên cùng một biển số thật.
- ★ **FN (False Negative — Bỏ sót):** Trên ảnh **có** biển số thật, nhưng mô hình không tìm thấy (không vẽ ra khung nào, hoặc vẽ ra nhưng điểm tự tin `conf` quá thấp nên bị cắt bỏ).
- *(Tại sao không có **TN — True Negative**? Vì trên một bức ảnh có vô số vùng nền trống không phải biển số, ta không thể đếm có bao nhiêu "ô không phải biển số" mà mô hình đã bỏ qua đúng).*

> **Ví dụ tính nhẩm siêu dễ nhớ:**
> Giả sử tập ảnh kiểm thử có tổng cộng **100 biển số thật (Ground Truth)**.
> Mô hình chạy xong và vẽ ra **90 khung dự đoán**, trong đó có **80 khung trúng biển thật** và **10 khung khoanh nhầm vào biển quảng cáo**.
> - Số lần bắt trúng: **`TP = 80`**
> - Số lần báo nhầm: **`FP = 10`** (10 khung khoanh nhầm)
> - Số biển bị bỏ sót: **`FN = 100 - 80 = 20`** (trong 100 biển thật, bắt được 80 nên sót 20 biển).

---

#### 3) Precision (Độ chuẩn xác), Recall (Độ phủ) và F1-score
Từ 3 con số đếm `TP`, `FP`, `FN` ở trên, ta tính ra các tỷ lệ phần trăm để biết chất lượng thực sự của mô hình:

- ★ **Precision (Độ chuẩn xác — Đo mức độ "Ít báo nhầm"):**
  $$\text{Precision} = \frac{TP}{TP + FP} = \frac{\text{Số biển bắt trúng}}{\text{Tổng số khung mà mô hình đã vẽ ra}}$$
  - *Ý nghĩa đời thường:* "Khi mô hình hô lên *'Tôi tìm thấy biển số rồi!'*, thì lời nói của nó đáng tin bao nhiêu phần trăm?"
  - *Theo ví dụ trên:* $\text{Precision} = \frac{80}{80 + 10} = \frac{80}{90} \approx 88.9\%$.
  - Muốn **Precision cao** -> Phải giảm báo nhầm (**FP nhỏ**).

- ★ **Recall (Độ phủ / Độ nhạy — Đo mức độ "Không bỏ sót"):**
  $$\text{Recall} = \frac{TP}{TP + FN} = \frac{\text{Số biển bắt trúng}}{\text{Tổng số biển số thật có trong ảnh}}$$
  - *Ý nghĩa đời thường:* "Có 100 chiếc xe chạy qua camera, mô hình tóm được bao nhiêu chiếc?"
  - *Theo ví dụ trên:* $\text{Recall} = \frac{80}{80 + 20} = \frac{80}{100} = 80.0\%$.
  - Muốn **Recall cao** -> Phải giảm bỏ sót (**FN nhỏ**).

- ★ **F1-score (Điểm cân bằng giữa Precision và Recall):**
  $$F1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
  - *Tại sao cần F1?* Vì Precision và Recall luôn **kéo ngược chiều nhau** khi ta thay đổi ngưỡng tự tin `conf`:
    - Nếu đặt `conf` thật thấp (`0.05` — dễ dãi): Hơi giống biển số là khoanh hết -> Bắt được gần như toàn bộ biển thật (**Recall rất cao ~98%**), nhưng khoanh nhầm rác khắp nơi (**Precision tụt thê thảm ~20%**).
    - Nếu đặt `conf` thật cao (`0.85` — khắt khe): Chỉ khoanh những biển cực rõ -> Hầu như không bao giờ báo nhầm (**Precision ~99%**), nhưng bỏ sót rất nhiều biển ở xa/mờ (**Recall tụt xuống ~50%**).
  - Điểm **F1-score** chỉ cao khi **cả Precision lẫn Recall đều cao**. Trong đồ án, nhóm dựa vào F1 (cùng ràng buộc về FP) trên tập `val` để chọn ra bộ ngưỡng cân bằng nhất (`CHOSEN_CONF`).

#### Hình minh họa 7b: Sự đánh đổi giữa Precision – Recall khi chỉnh ngưỡng `conf` và Đường cong PR

```text
Tác động khi thay đổi ngưỡng tự tin (conf threshold):

  Hạ ngưỡng conf thấp (Dễ dãi)                         Nâng ngưỡng conf cao (Khắt khe)
  <---------------------------------------------------|--------------------------------------------------->
  - Khoanh rất nhiều khung                            |  - Chỉ khoanh khi cực kỳ chắc chắn
  - Ít bỏ sót biển thật (FN giảm) => RECALL TĂNG CAO  |  - Ít báo nhầm (FP giảm)      => PRECISION TĂNG CAO
  - Nhưng báo nhầm nhiều (FP tăng) => Precision giảm  |  - Nhưng bỏ sót biển mờ (FN tăng) => Recall giảm


Đường cong Precision - Recall (PR Curve) khi quét ngưỡng conf từ 1.0 xuống 0.0:
  Precision ^
       1.0  |-----\  (conf cao: ít báo nhầm nhưng sót nhiều -> P cao, R thấp)
            |      \---*  <-- Điểm Ultralytics tự in kèm bảng mAP (lấy tại F1 max tự động)
            |           \
            |            \--o  <-- Điểm báo cáo của nhóm (tại CHOSEN_CONF khóa từ tập Val)
            |               :\
            |   Diện tích   : \  (conf thấp: bắt được nhiều hơn nhưng báo nhầm tăng -> R cao, P giảm)
            |   dưới đường  :  \
       0.0  +---cong = AP---+---\----> Recall
           0.0                  1.0
```

---

#### 4) AP, `mAP50` và `mAP50-95` là gì?
Khi đọc báo cáo YOLO, bạn sẽ luôn thấy 2 con số quan trọng nhất là `mAP50` và `mAP50-95`:

- **AP (Average Precision — Độ chính xác trung bình):**
  - Như ở Hình 7b, khi cho ngưỡng `conf` trượt từ `1.0` về `0.0`, ta vẽ được **Đường cong Precision–Recall (PR Curve)**.
  - **AP** chính là **diện tích nằm bên dưới đường cong PR đó** (giá trị từ `0` đến `1`, hay `0%` đến `100%`). Đường cong càng phồng cao về góc trên bên phải (vừa Precision cao, vừa Recall cao ở mọi mức ngưỡng) thì diện tích **AP càng gần 1.0**.
- **mAP (mean Average Precision):**
  - Là trung bình cộng AP của tất cả các lớp vật thể. Vì bài toán Stage 1 chỉ có đúng **1 lớp duy nhất** (`class 0: plate`), nên **`mAP` chính bằng `AP` của lớp biển số**.
- ★ **`mAP50` (viết tắt của `mAP@IoU=0.50`):**
  - Là điểm mAP khi ta quy định điều kiện "khoanh trúng" ở mức cơ bản: khung dự đoán chỉ cần chồng lên biển số thật với **`IoU >= 0.5`** (50%) là được tính làm `TP`.
  - Chỉ số này trả lời câu hỏi: *"Mô hình có tìm đúng vị trí có biển số hay không?"*
- ★ **`mAP50-95` (viết tắt của `mAP@IoU=[0.50:0.05:0.95]`):**
  - Là trung bình cộng của 10 điểm mAP ở 10 mức độ khắt khe tăng dần của IoU: `0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90` và `0.95`.
  - Ở ngưỡng `IoU = 0.90` hay `0.95`, khung dự đoán phải **ôm sát sạt từng mép của biển số thật** mới được tính là trúng.
  - Chỉ số này trả lời câu hỏi: *"Không chỉ tìm thấy biển số, mà khung hình chữ nhật do mô hình vẽ ra có ôm khít và chuẩn xác tuyệt đối vào viền biển số hay không?"* (Vì vậy `mAP50-95` luôn thấp hơn `mAP50` khá nhiều).

---

#### 5) Các thông số đo thực tế khác trong file `summary.json` của nhóm
Ngoài các chỉ số học thuật chuẩn ở trên, code của nhóm còn đo các chỉ số gắn sát với bài toán giao thông thực tế:

- **`FP/frame` (False Positives per Frame — Số báo nhầm trung bình trên mỗi bức ảnh):**
  - Công thức: $\text{FP/frame} = \frac{\text{Tổng số FP trên toàn tập}}{\text{Tổng số bức ảnh trong tập}}$.
  - *Ví dụ:* Tập test có 200 ảnh, mô hình báo nhầm tổng cộng 10 lần -> `FP/frame = 10 / 200 = 0.05` (tức trung bình cứ 20 khung hình camera mới có 1 lần báo nhầm).
- **`fp_on_empty_images` (Số báo nhầm trên frame nền rỗng):**
  - Đếm riêng xem trên những bức ảnh hoàn toàn không có xe hay biển số nào (negative samples), mô hình có bị "ảo giác" vẽ bừa ra khung biển số nào không.
- **`duplicate_boxes` (Số khung dự đoán bị trùng trên cùng 1 biển số):**
  - Đếm số lần mô hình vẽ từ 2 khung trở lên đè lên cùng một biển số thật. Với suy luận NMS-free (nhánh one-to-one) con số này kỳ vọng rất thấp; nếu cao là dấu hiệu head xuất dự đoán dư.
- ★ **`Recall` phân theo 3 nhóm kích thước (`< 20 px`, `20–27 px`, `>= 28 px`):**
  - Tính riêng công thức $\text{Recall} = \frac{TP}{TP + FN}$ cho từng nhóm biển số theo **chiều rộng** box trên ảnh gốc (`w_px`):
    - Nhóm **`< 20 px`** (xe ở rất xa, biển cực nhỏ): Recall thấp nhất, dùng để chỉ ra giới hạn vật lý của mô hình.
    - Nhóm **`20–27 px`** (xe ở cự ly trung bình) và **`>= 28 px`** (xe ở gần, biển rõ nét): Recall cao hơn hẳn.
  - **Số thật của nhóm (conf 0.2):** val `0.107 / 0.316 / 0.782`; test `0.357 / 0.790 / 0.914` (thứ tự `<20 / 20–27 / >=28`). Ở cùng nhóm kích thước, val khó hơn test nhiều.
- ★ **Recall theo từng px độ rộng và recall cộng dồn (notebook mục 6.1, `recall_by_width_px.csv`):**
  - Chia GT thành nhóm 1 px (`<1`, `1`, …, `27`, `>=28`), tính recall từng nhóm ở ngưỡng đã khóa; chạy lại trên `best.pt`, không train lại, không đổi `summary.json`.
  - **Recall cộng dồn ở mốc k** = recall của mọi biển rộng `>= k px`. Mượt hơn recall theo px (nhóm 1 px ít mẫu thì số nhảy lung tung) và trả lời thẳng câu "chỉ xét biển từ k px trở lên thì bắt được bao nhiêu %".
  - **Test:** biển `< 6 px` (1254 box, 15% test) gần như không bắt được (16/1254 = 1,3%); recall theo px đạt 0.5 ở 12 px, khoảng 0.75–0.8 từ 19–20 px. Cộng dồn: `>=10 px` 0.714, `>=20 px` 0.861, `>=28 px` 0.914.
  - **Val:** recall theo px chỉ vượt 0.5 từ 27 px; cộng dồn `>=20 px` 0.659, `>=28 px` 0.782. Hai nhóm bất thường: 11 px (396 box, recall 0.005) và 25 px (377 box, recall 0.122) -- chưa rõ nguyên nhân, cần xem ảnh lỗi val ở mục 5.3 trước khi giải thích.
- **Các thông số đo tốc độ suy luận:**
  - **`ms/ảnh` (Latency — Độ trễ tính bằng mili-giây):** Thời gian từ lúc đưa 1 bức ảnh vào mô hình đến lúc nhận được tọa độ box (đo ở `batch=1`). Ví dụ `25 ms/ảnh` (0.025 giây).
  - **`FPS` (Frames Per Second — Số khung hình/giây):** $\text{FPS} = \frac{1000}{\text{ms/ảnh}}$. Ví dụ `25 ms/ảnh` tương đương `1000 / 25 = 40 FPS` (chạy mượt hơn chuẩn video thời gian thực 30 FPS).
  - **Latency vs. Throughput:** *Latency* là thời gian chờ xử lý xong 1 bức ảnh đơn lẻ (`batch=1`); còn *Throughput* là tổng số ảnh xử lý được trong 1 giây khi gom cả lô nhiều ảnh (`batch=8` hoặc `16`) chạy song song trên GPU.
- **Lưu ý quan trọng khi đọc bảng log của Ultralytics:**
  - Khi chạy `model.val()`, Ultralytics in ra một dòng gồm `P`, `R`, `mAP50`, `mAP50-95`. Hai giá trị `P` và `R` ở dòng đó là do Ultralytics tự lấy tại điểm có F1 cao nhất trên đường cong, **không phải** là Precision/Recall tại bộ ngưỡng cố định (`CHOSEN_CONF`) mà nhóm đã khóa. Khi báo cáo kết quả tại ngưỡng đã chọn, phải đọc từ mục `val_at_chosen` và `test_at_chosen` trong `summary.json`.

---

### 2b. Kiến trúc YOLO26 (để trả lời câu hỏi "Mô hình của nhóm hoạt động như thế nào?")

> **Nguồn tham khảo:** Tổng hợp từ các bài phân tích trên arXiv ([2601.12882](https://arxiv.org/html/2601.12882v2), [2509.25164](https://arxiv.org/html/2509.25164v2)). Trước buổi vấn đáp, nên xem thêm tài liệu chính thức tại https://docs.ultralytics.com/models/yolo26/ để đối chiếu chuẩn xác nhất.

**Khung kiến trúc chung kế thừa từ họ YOLO:**
- **Backbone:** Trích xuất đặc trưng ảnh qua các tầng tích chập với độ thu nhỏ dần (stride 8, 16, 32).
- **Neck (dạng FPN/PAN):** Kết hợp đặc trưng giữa các tầng nông và sâu để cả vật thể nhỏ lẫn vật thể lớn đều có đặc trưng ngữ nghĩa tốt.
- **Head (Anchor-free):** Dự đoán trực tiếp tọa độ khung và xác suất lớp trên từng ô của bản đồ đặc trưng, không cần định nghĩa trước các khung mẫu (anchor boxes).
- *Liên hệ bài toán:* Biển số nhỏ (`< 20 px`) hầu như chỉ còn giữ được thông tin ở bản đồ đặc trưng có stride nhỏ nhất (stride 8) — đây chính là lý do phải giữ độ phân giải đầu vào cao (`imgsz=1920`).

#### Hình minh họa 8: Kiến trúc đa tỉ lệ Backbone – Neck – Head của YOLO26

```mermaid
flowchart LR
    IMG["Ảnh đầu vào<br/>1920 × 1920"] --> P3["Backbone Tầng P3<br/>Stride 8 (240 × 240)"]
    P3 --> P4["Backbone Tầng P4<br/>Stride 16 (120 × 120)"]
    P4 --> P5["Backbone Tầng P5<br/>Stride 32 (60 × 60)"]

    P3 <-->|"Neck: Trộn đặc trưng<br/>đa tỉ lệ (FPN / PAN)"| P4
    P4 <-->|"Neck: Trộn đặc trưng<br/>đa tỉ lệ (FPN / PAN)"| P5

    P3 --> H3["Head P3 (Chi tiết cao)<br/>★ Chuyên bắt biển số nhỏ (< 20 px)"]
    P4 --> H4["Head P4 (Tầm trung)<br/>Biển số vừa (20–27 px)"]
    P5 --> H5["Head P5 (Ngữ cảnh rộng)<br/>Biển số lớn (>= 28 px)"]
```

```text
So sánh cơ chế suy luận của YOLO cũ vs. YOLO26 (End-to-End NMS-free):

[YOLO truyền thống (v8 / v11)]:
  Ảnh ---> Head (One-to-Many) ---> Sinh hàng nghìn box chồng chéo ---> [ Thuật toán NMS ] ---> Box cuối
                                     (3-5 box đè lên cùng 1 biển)      (Tốn thêm độ trễ)

[YOLO26 (End-to-End NMS-free + STAL + Bỏ DFL)]:
  Ảnh ---> Head (One-to-One)  ---> Xuất trực tiếp 1 box duy nhất cho mỗi biển số ---> Box cuối
                                     (Không cần NMS hậu xử lý, dễ export ONNX/TensorRT)
```

**Bốn cải tiến nổi bật của YOLO26:**
1. ★ **Thiết kế End-to-End, không cần NMS (NMS-free):**
   - Khác với các đời YOLO cũ (sinh ra hàng nghìn dự đoán dày đặc rồi phải dùng thuật toán NMS để cắt tỉa các khung trùng nhau), Head của YOLO26 được huấn luyện để xuất trực tiếp một tập dự đoán gọn và không dư thừa. Nhờ đó quá trình suy luận đơn giản hơn và thời gian chạy ổn định hơn.
   - *Pipeline của nhóm đã chuyển sang NMS-free (`nms=False`), đối chiếu source `ultralytics==8.4.215`:*
     - Head YOLO26 có **hai nhánh**: one-to-many (như YOLO cũ, cần NMS) và one-to-one (NMS-free). Thuộc tính `end2end` chọn nhánh khi suy luận (`nn/modules/head.py`).
     - Tham số `nms` của `predict`/`val`/`train` mặc định là `None` = NMS ngoài (`cfg/default.yaml`), và khi đó nhánh one-to-many được dùng, `iou` có tác dụng. Chỉ `nms=False` mới chọn nhánh one-to-one; lúc này `non_max_suppression` chỉ lọc theo `conf` và `max_det`, **bỏ qua `iou`** (`utils/nms.py`).
     - Notebook (`NMS = False`, truyền `nms=NMS` vào train, val, predict, đo tốc độ) và demo đều dùng NMS-free. Vì vậy **không còn `NMS_IOU_GRID`, `CHOSEN_NMS_IOU`**; chỉ quét và chọn `conf`. `config.json` và `summary.json` ghi `nms: false`.
   - *Việc cần nhớ khi vấn đáp:* mAP, P, R và ms/ảnh của nhóm là số của nhánh one-to-one, nên khác số của chế độ NMS mặc định. Không so trực tiếp với benchmark của Ultralytics nếu chưa nói rõ chế độ.
   - *Đã kiểm chứng bằng chạy thật:* run `full_stage1_img1920_s26848113` (A100, `nms: false` ghi trong `config.json`/`summary.json`) chạy trọn vẹn: train dừng sớm ở epoch 47, test 19,7 ms/ảnh. Lỗi segfault khi chạy local là do conda `base` và torch cùng nạp OpenMP; gọi thẳng `.venv/bin/python` (xem `README.md`) và `scripts/demo.py` đặt `KMP_DUPLICATE_LIB_OK` để tránh. Chưa so với chế độ NMS mặc định nên chưa biết chế độ nào cho mAP/recall tốt hơn.
2. ★ **Loại bỏ DFL (Distribution Focal Loss):** Đơn giản hóa nhánh hồi quy tọa độ bounding box, giúp việc xuất mô hình (export) sang ONNX, TensorRT, CoreML hay TFLite thuận lợi hơn và ít phụ thuộc vào các toán tử đặc thù.
3. ★ **Hàm mất mát ProgLoss + Gán nhãn STAL:**
   - *ProgLoss:* Tự động điều chỉnh trọng số giữa các thành phần loss (phân lớp, tọa độ box, loss phụ trợ) theo tiến độ epoch.
   - *STAL (Small-Target-Aware Label Assignment):* Cơ chế gán nhãn trong lúc train có ưu tiên giữ lại các mẫu dương (positive samples) cho vật thể kích thước nhỏ — gắn kết trực tiếp với đặc thù dữ liệu của nhóm (46,8% biển số nhỏ hơn 20 px trên toàn bộ V3; 68% ở tập test).
4. **Bộ tối ưu MuSGD:** Sự kết hợp giữa SGD truyền thống và thuật toán Muon, giúp mô hình hội tụ nhanh và ổn định hơn.

**Các câu hỏi giảng viên có thể đặt ra ở phần này:**
- *YOLO26 có gì mới so với YOLOv8 / YOLO11?* (Nêu 4 cải tiến trên).
- *Vì sao chọn bản `n` (YOLO26n)?* (Xem mục "Vì sao dùng bản n" ngay bên dưới.)
- *Cơ chế STAL hỗ trợ gì cho bài toán của nhóm?* (Giải thích STAL và liên hệ với thống kê 46,8% biển số `< 20 px` (68% ở test)).
- *NMS-free nghĩa là gì, và tham số `iou` trong code của nhóm còn ý nghĩa không?* (Xem lưu ý ở điểm số 1 phía trên).

#### Vì sao dùng bản `n` (YOLO26n)?

> **Cảnh báo trước:** `SPEC.md`, notebook và lịch sử commit chỉ ghi *chọn* `yolo26n.pt`, **không ghi lý do** và không có thí nghiệm so sánh với `s/m/l`. Các lý do bên dưới là suy luận hợp lý từ cấu hình đã chốt, chưa phải quyết định có tài liệu. Trước khi vấn đáp, hãy tự xác nhận với nhóm (Linh, Khoa) lý do thật, và nếu lý do thật chỉ là "chọn bản nhỏ nhất cho nhanh" thì cứ nói thẳng như vậy rồi nêu các điểm dưới đây như phân tích bổ sung.

**Họ YOLO26 chia theo kích thước:** `n` (nano) < `s` < `m` < `l` < `x`. Bản càng lớn thì càng nhiều tham số, nhiều phép tính (FLOPs), thường chính xác hơn nhưng chậm hơn và tốn bộ nhớ hơn. `n` là bản nhỏ nhất, nhanh nhất.

**Các lý do có cơ sở trong repo:**
1. **Chi phí tính toán ở `imgsz=1920` rất lớn.** Chi phí xử lý ảnh tỉ lệ với số pixel: 1920² so với 640² là gấp **9 lần**. SPEC ghi rõ bước train cần "GPU nhiều bộ nhớ (vd G4)" với batch 16; bản `n` giúp train được trong giới hạn GPU Colab. Bản `m/l` ở 1920 sẽ dễ tràn VRAM hoặc phải giảm batch. (Commit `eaef698` cũng phải chia nhỏ predict để tránh CUDA OOM ngay cả với bản `n`.)
2. **Ngân sách thời gian Colab.** 100 epochs ở 1920 px đã nặng; Colab hay ngắt phiên (nên mới có resume, `last.pt`). Bản nhỏ giảm thời gian mỗi epoch và rủi ro mất phiên.
3. **Tốc độ suy luận cho demo và triển khai.** Bài toán là nhận diện biển số trên video giao thông; ms/ảnh và FPS là chỉ số được báo cáo (`speed_at_chosen`). Bản `n` có lợi thế rõ nhất ở chỉ số này, và demo chạy được trên máy cá nhân (CUDA/MPS/CPU, `device.py`).
4. **Bài toán chỉ có 1 lớp (`plate`).** Biển số có hình dạng đơn giản, lặp lại (chữ nhật, nền đồng nhất), nên không cần dung lượng mô hình lớn như bài toán 80 lớp của COCO.
5. **Đã có pretrained COCO** (`yolo26n.pt`) nên fine-tune bản nhỏ vẫn hội tụ tốt.
6. **Nhiều thí nghiệm lặp lại được:** bản nhỏ cho phép thử nhiều cấu hình (`imgsz`, `scale`, ngưỡng) trong thời gian hạn chế trước hạn nộp 27/11.

**Đánh đổi / điểm yếu cần thừa nhận (giảng viên rất dễ hỏi xoáy):**
- Bản `n` có **dung lượng thấp hơn**, thường kém `s/m` về mAP, đặc biệt ở vật thể nhỏ và khó. Với dữ liệu có 46,8% biển dưới 20 px (68% ở test), đây là nhóm model nhỏ dễ yếu nhất. Chưa có số liệu chứng minh `n` đủ tốt so với `s`.
- **Không có ablation** `n` vs `s` (hoặc `m`) trong dự án. Nếu bị hỏi "sao biết bản lớn hơn không tốt hơn?", câu trả lời trung thực là: chưa thử, đây là hạn chế và hướng mở rộng.
- Điểm nghẽn có thể là **độ phân giải/stride** (đã xử lý bằng `imgsz=1920`) hơn là dung lượng model. Số liệu recall theo px trên test ủng hộ một phần: biển `< 6 px` gần như không bắt được (1,3%) dù đã ở 1920, recall tăng đều theo độ rộng và đạt 0.5 ở 12 px. Nhưng chưa có ablation `n` vs `s` nên vẫn không tách được phần nào do stride, phần nào do dung lượng model; và val khó hơn test ở cùng kích thước, nên kích thước không phải yếu tố duy nhất.

**Cách trả lời mẫu (ngắn gọn, trung thực):**
> "Nhóm chọn bản nano vì chúng em train ở độ phân giải gốc 1920 để giữ các biển nhỏ dưới 20 px, nên chi phí tính toán và VRAM đã gấp khoảng 9 lần so với 640. Bản nano cho phép train được trong giới hạn GPU Colab, lặp lại thí nghiệm nhanh, và có tốc độ suy luận tốt cho demo. Bài toán chỉ có một lớp biển số nên không cần model quá lớn. Hạn chế là bản nano có dung lượng thấp hơn, và nhóm chưa chạy ablation với bản `s` để định lượng mức đánh đổi; đây là việc có thể làm tiếp nếu còn thời gian."

**Việc nên làm trước ngày vấn đáp (nếu còn GPU/thời gian):** train thử `yolo26s` với cùng cấu hình, so sánh mAP, recall nhóm `<20 px`, ms/ảnh với `yolo26n`. Chỉ cần một bảng nhỏ là đủ biến điểm yếu thành điểm mạnh. Nhớ chọn ngưỡng trên val và đo test một lần, như với bản `n`.

---

### 3. Ứng dụng Demo và Hạ tầng kỹ thuật
- **Giao diện Demo:** Viết bằng **Gradio** (logic ở `src/lpr/demo.py`, CLI mỏng ở `scripts/demo.py`; cài bằng `pip install -e ".[demo]"`, mở http://127.0.0.1:7860). Chỉ nhận **ảnh** (tải lên hoặc dán clipboard; không webcam/video). Nạp `best.pt` + `summary.json` từ `weights/stage1/` (đổi bằng env `LPR_STAGE1_RUN_DIR`), chạy bộ phát hiện Stage 1 với `conf`/`imgsz` đã khóa, `nms=False`; đầu ra là ảnh vẽ box kèm conf, bảng toạ độ box (x1, y1, x2, y2, w, h, conf), số biển, thời gian suy luận và device. **Không crop biển và không đọc ký tự** (Stage 2 đã bỏ). `load_run` dừng sớm nếu thiếu `best.pt`, `summary.json`, thiếu `chosen_conf`/`imgsz`, hoặc `summary.json` không ghi `nms=false` (run cũ dùng NMS ngoài).
- **Chạy local:** gọi `.venv/bin/python scripts/demo.py` (không dùng `python` trần: conda `base` gây segfault do xung đột OpenMP); script tự thêm `src/` vào `sys.path` nên chạy được từ repo root dù chưa `pip install -e` (commit `3797334`).
- **Môi trường huấn luyện:** Google Colab kết nối trực tiếp với Google Drive để bảo toàn dữ liệu và checkpoint.
- **Quản lý thiết bị & cấu hình:** Tự động chọn phần cứng `CUDA / MPS / CPU` tập trung tại `src/lpr/device.py`; quản lý biến môi trường tiền tố `LPR_*` qua `src/lpr/config.py`.
- **Công cụ phát triển:** Dùng `uv` để quản lý gói, `pyproject.toml` với nhóm phụ thuộc tùy chọn `[demo]`, `nbstripout` để xóa output của notebook trước khi commit Git, và `pytest` để chạy kiểm thử tự động.

### 4. Viết báo cáo khoa học (Paper)
- ★ **Cấu trúc chuẩn (theo mẫu IEEEtran):** Abstract -> Introduction -> Related Work -> Proposed Method -> Experiments & Results -> Conclusion.
- **Thiết kế thực nghiệm:** So sánh với cấu hình cơ sở (baseline), thực hiện nghiên cứu cắt giảm/thay đổi tham số (*ablation study*: so sánh `imgsz` 960 vs. 1280 vs. 1920; so sánh `scale` 0.5 vs. 0.3), và thảo luận các nguy cơ ảnh hưởng đến tính đúng đắn (*threats to validity*).
- **Tổng quan tài liệu (Related Work):** Điểm qua các phương pháp phát hiện biển số / hệ thống ALPR tiêu biểu và các bộ dữ liệu biển số công khai; quản lý trích dẫn bằng BibTeX.
- **Thận trọng khi diễn giải số liệu:** Nêu rõ kết quả hiện tại được đo từ một lần huấn luyện với một `seed` cố định, tránh khẳng định quá mức khi chênh lệch số liệu nhỏ.

---

## Phần 2. Bộ 38 câu hỏi vấn đáp và đáp án chi tiết

### A. Nhóm câu hỏi về Dữ liệu

**Câu 1. Tại sao nhóm lại chia train/val/test theo cảnh (scene/group) mà không chia ngẫu nhiên theo từng ảnh?**
> **Trả lời:** Vì dữ liệu của nhóm được trích xuất từ các đoạn video nên các khung hình (frame) liên tiếp nhau có bối cảnh và góc chụp gần như giống hệt nhau. Nếu chia ngẫu nhiên theo từng ảnh, các frame gần-trùng sẽ rơi vào cả tập `train` lẫn tập `test`, gây ra hiện tượng **rò rỉ dữ liệu (data leakage)**. Khi đó mô hình chỉ cần "nhớ" bối cảnh là đạt điểm test rất cao, nhưng lại hoạt động kém khi gặp cảnh mới trong thực tế. Trong code (`src/lpr/stage1_dataset.py`), nhóm dùng hàm `split_groups` để chia theo đơn vị cảnh và hàm `check_leak` để kiểm tra chéo, đảm bảo không có bất kỳ cảnh nào hoặc mã băm MD5 nào xuất hiện ở hai tập khác nhau.

**Câu 2. Quá trình khử trùng lặp (dedup) hoạt động như thế nào? Vì sao phải kết hợp cả MD5 lẫn dHash?**
> **Trả lời:**
> - **MD5** chỉ phát hiện được các file ảnh giống hệt nhau từng byte (trùng tuyệt đối).
> - Trong khi đó, các frame video liên tiếp có thể lệch nhau một vài pixel hoặc khác mức nén JPEG nên MD5 sẽ khác nhau. Vì vậy nhóm dùng thêm **dHash 256-bit** (hàm `dhash`) để đo độ tương đồng thị giác thông qua khoảng cách Hamming (`<= HASH_DIST = 6`).
> - Để tránh xóa nhầm những ảnh có nền giống nhau nhưng xe đã di chuyển sang vị trí khác, hai ảnh chỉ được gộp làm một khi **thuộc cùng một cảnh** và **bộ bounding box cũng khớp nhau** (hàm `same_boxes` với `IoU >= BOX_IOU = 0.9`).
> - Riêng với ảnh nền không có biển số (frame rỗng), nhóm chỉ gộp khi trùng tuyệt đối MD5 vì nếu không có bounding box làm neo, chỉ dựa vào dHash sẽ dễ gộp nhầm các ảnh âm tính.
> - Cuối cùng, các ảnh trùng được gom cụm bằng cấu trúc **Union-Find** và giữ lại bức ảnh chứa nhiều box biển số rõ nhất trong cụm.

**Câu 3. Chỉ số IoU xuất hiện ở những bước nào trong toàn bộ dự án?**
> **Trả lời:** IoU được sử dụng ở 4 vị trí với các ngưỡng khác nhau:
> 1. **Loại bỏ nhãn vẽ đè trùng khít** trong cùng một ảnh (`SAME_PLATE_IOU = 0.999`).
> 2. **Cảnh báo các cặp box chồng lấn nhiều bất thường** trong cùng một ảnh (`SUSPECT_IOU = 0.7`) — ở bước này code chỉ in cảnh báo để con người kiểm tra lại chứ không tự động xóa.
> 3. **Đối chiếu bộ box giữa hai ảnh** khi khử trùng lặp frame gần giống nhau (`BOX_IOU = 0.9`).
> 4. **Ghép cặp dự đoán với nhãn thật (Ground Truth)** ở `MATCH_IOU = 0.5` khi tính precision/recall (`match_image`) và mAP. Pipeline NMS-free (`nms=False`) nên **không còn bước NMS dùng IoU** để lọc khung trùng; IoU chỉ còn vai trò ghép cặp và đánh giá.

**Câu 4. Tại sao không lọc bỏ các bounding box quá nhỏ khỏi tập dữ liệu trước khi train?**
> **Trả lời:** Những biển số tuy có kích thước nhỏ (do xe ở xa camera) nhưng người gán nhãn vẫn nhìn thấy chắc chắn thì đó là nhãn thật (Ground Truth hợp lệ). Nếu xóa các nhãn này đi, vùng ảnh chứa biển số đó sẽ bị biến thành nền âm tính (background), khiến mô hình bị phạt oan khi phát hiện đúng biển số ở xa và làm sai lệch kết quả đánh giá. Thay vì xóa, nhóm giữ nguyên toàn bộ để huấn luyện và chia kích thước thành các nhóm (`size_group`: `< 20 px`, `20–27 px`, `>= 28 px`) để phân tích độ phủ (Recall) rõ ràng hơn.

**Câu 5. Việc đưa các frame nền (ảnh không có biển số) vào tập dữ liệu có tác dụng gì?**
> **Trả lời:** Giúp mô hình học cách phân biệt biển số thật với các chi tiết gây nhiễu trong bối cảnh giao thông (biển quảng cáo, biển báo, đèn xe), đồng thời dùng để đo chỉ số `fp_on_empty_images` — tức số lượng báo nhầm trên những khung hình hoàn toàn không có xe hay biển số.

**Câu 6. Pipeline kiểm tra tính hợp lệ của dữ liệu như thế nào trước khi đóng gói?**
> **Trả lời:** Hàm `check_records` kiểm tra nghiêm ngặt từng mẫu: file ảnh phải mở và giải mã được, nhãn `class` chỉ được phép là `0` (lớp biển số), chiều rộng và chiều cao `w, h > 0`, và tọa độ box phải nằm trọn trong phạm vi bức ảnh `[0, 1]` (cho phép sai số làm tròn số thực rất nhỏ `COORD_TOL`). Ngoài ra, nếu có ảnh mà thiếu file nhãn `.txt` tương ứng thì chương trình cũng dừng ngay lập tức và báo lỗi rõ ràng (nguyên tắc *fail-fast*), tuyệt đối không tự ý sửa hay bỏ qua một cách im lặng.

---

### B. Nhóm câu hỏi về Mô hình và Huấn luyện

**Câu 7. Tại sao nhóm lại đặt `imgsz=1920` thay vì mức chuẩn `640` thường thấy của YOLO?**
> **Trả lời:** Qua thống kê dữ liệu gốc (Full HD 1920x1080), có tới **46,8% biển số (68% ở tập test) có chiều rộng dưới 20 pixel**. Nếu thu nhỏ ảnh đầu vào về `640`, `960` hay `1280`, kích thước các biển số này chỉ còn khoảng `4–13 pixel` — tức là nhỏ hơn hoặc xấp xỉ bước nhảy nhỏ nhất (**stride = 8**) của mạng Backbone. Khi đó đặc trưng của biển số gần như biến mất trên feature map và mô hình không thể học tốt. Do đó nhóm giữ nguyên độ phân giải gốc `imgsz=1920`.

**Câu 8. Tại sao trong cấu hình augmentation lại đặt `fliplr=0` và `scale=0.3`?**
> **Trả lời:**
> - **`fliplr=0` (Tắt lật ảnh ngang):** Việc lật ngược ảnh theo chiều ngang sẽ làm chuỗi ký tự và bố cục trên biển số bị phản chiếu gương, tạo ra các mẫu không tồn tại trong thực tế.
> - **`scale=0.3` (Giảm biên độ thu phóng từ 0.5 xuống 0.3):** Mặc định của Ultralytics là `scale=0.5` (có thể thu nhỏ ảnh xuống còn 50%). Với các biển số vốn chỉ rộng khoảng 13 px, nếu bị thu nhỏ thêm 50% trong lúc augment thì chỉ còn ~6 px, trở thành nhiễu không thể nhận diện. Giữ `scale=0.3` giúp vừa đa dạng hóa kích thước vừa không làm biển số nhỏ bị biến mất.

**Câu 9. Tại sao lại khởi tạo từ trọng số pretrained `yolo26n.pt`?**
> **Trả lời:** Đây là kỹ thuật **học chuyển giao (Transfer Learning)**. Trọng số `yolo26n.pt` đã được huấn luyện trên tập dữ liệu lớn COCO nên các tầng Backbone đã học sẵn khả năng trích xuất các đặc trưng thị giác cơ bản như cạnh, góc, màu sắc và kết cấu. Nhờ fine-tune từ trọng số này, mô hình hội tụ nhanh hơn rất nhiều và đạt độ chính xác tốt dù tập dữ liệu biển số của nhóm có quy mô vừa phải.

**Câu 9b. Tại sao dùng bản `n` (nano) mà không dùng `s/m/l`?**
> **Trả lời:** Xem mục "Vì sao dùng bản `n`" ở Phần 1, mục 2b. Tóm tắt: train ở `imgsz=1920` tốn gấp ~9 lần tính toán so với 640 nên cần model nhẹ để vừa VRAM và thời gian Colab; bài toán chỉ 1 lớp; cần tốc độ suy luận tốt cho demo. Thừa nhận hạn chế: dung lượng thấp hơn và dự án chưa có ablation với bản `s`. Lưu ý: repo không ghi lý do gốc, hãy xác nhận với nhóm trước khi trả lời.

**Câu 10. Tại sao phải khóa cứng phiên bản thư viện `ultralytics==8.4.215`?**
> **Trả lời:** Do nhóm huấn luyện trên Google Colab, mỗi khi mở phiên làm việc mới (session) thì môi trường lại được cài đặt lại từ đầu. Giữa các bản cập nhật nhỏ `8.4.x` của Ultralytics có thể thay đổi giá trị tham số mặc định hoặc hành vi suy luận (quan trọng với YOLO26 vì cách chọn nhánh NMS-free/one-to-many phụ thuộc tham số `nms` và code của head), hoặc cấu trúc lưu trữ trong file checkpoint `.pt`. Demo cũng pin cùng bản (`pyproject.toml`, nhóm `[demo]`) để suy luận y hệt lúc train. Việc khóa cứng phiên bản `8.4.215` đảm bảo quá trình huấn luyện nối tiếp (resume) qua nhiều ngày không bị lỗi tương thích và kết quả đánh giá hoàn toàn tái lập được.

---

### C. Nhóm câu hỏi về Đánh giá (Evaluation)

**Câu 11. Tại sao phải chọn ngưỡng `conf` trên tập `val` rồi chỉ được đo trên tập `test` đúng một lần?**
> **Trả lời:** Nếu thử nhiều bộ ngưỡng trên tập `test` rồi chọn bộ ngưỡng cho kết quả cao nhất, tập `test` đã vô tình tham gia vào quá trình tinh chỉnh mô hình (*tuning on test set*), làm mất đi tính khách quan. Vì vậy, mọi bước quét lưới tìm ngưỡng (`CONF_GRID`) đều chỉ thực hiện trên tập `val`. Sau khi chốt được `CHOSEN_CONF`, code sẽ chạy đánh giá trên tập `test` một lần duy nhất và khóa kết quả vào file `summary.json`. Ở chế độ `RUN_PLAN="full"`, nếu chưa điền bộ ngưỡng đã chọn hoặc file `summary.json` đã ghi kết quả test trước đó thì hệ thống sẽ từ chối chạy lại (muốn chạy thí nghiệm mới phải đổi sang thư mục run khác).

**Câu 12. Chỉ số `mAP` khác với `Precision` / `Recall` tại ngưỡng đã chọn như thế nào?**
> **Trả lời:**
> - **`mAP` (mean Average Precision)** tích hợp diện tích dưới đường cong Precision–Recall qua **mọi ngưỡng `conf` từ thấp đến cao**, phản ánh năng lực xếp hạng tổng thể của mô hình.
> - Ngược lại, khi đưa mô hình vào ứng dụng thực tế (như Demo), ta phải cố định một ngưỡng quyết định cụ thể (`CHOSEN_CONF`).
> - Lưu ý: Hai cột `P` và `R` mà hàm `model.val()` của Ultralytics mặc định in ra bên cạnh `mAP` là giá trị lấy tại điểm có F1-score cực đại trên đường cong, chứ không phải tại bộ ngưỡng mà nhóm đã chọn. Do đó, trong báo cáo nhóm sử dụng số liệu đo trực tiếp tại ngưỡng đã khóa (`val_at_chosen` và `test_at_chosen`).

**Câu 13. Việc thống kê thêm `FP/frame`, `FN` và `Recall` theo từng nhóm kích thước có ý nghĩa gì?**
> **Trả lời:** Nếu chỉ nhìn vào con số Recall hay mAP trung bình trên toàn tập, các biển số kích thước lớn (vốn rất dễ nhận diện) sẽ kéo điểm trung bình lên cao và che khuất điểm yếu của mô hình trên các biển số ở xa. Việc tách riêng **Recall theo 3 nhóm kích thước** (`< 20 px`, `20–27 px`, `>= 28 px`) giúp chỉ ra chính xác giới hạn của bộ phát hiện ở vùng `< 20 px`, đồng thời làm rõ hiệu năng của mô hình trên nhóm biển số ở cự ly trung bình và gần (`>= 20 px` và `>= 28 px`).

**Câu 14. Tại sao khi đo tốc độ suy luận lại đo với `batch=1`?**
> **Trả lời:** Vì trong kịch bản sử dụng thực tế (camera giao thông theo thời gian thực hoặc người dùng tải từng ảnh lên ứng dụng Demo), hệ thống nhận và xử lý từng khung hình một (`batch=1`). Đo ở `batch=1` phản ánh đúng **độ trễ thực tế (latency)** trên mỗi ảnh, thay vì thông lượng (throughput) khi gom nhiều ảnh xử lý song song. Khi báo cáo tốc độ (`ms/ảnh` hoặc `FPS`), luôn phải ghi kèm loại GPU sử dụng (ví dụ Tesla T4 trên Colab) vì tốc độ phụ thuộc trực tiếp vào phần cứng.

---

### D. Nhóm câu hỏi về Triển khai phần mềm

**Câu 15. Tại sao notebook huấn luyện lại thiết kế theo cơ chế "fail-closed" (dừng ngay nếu chưa gắn Google Drive)?**
> **Trả lời:** Môi trường máy ảo của Google Colab là tạm thời; nếu Google Drive chưa được mount thành công mà code vẫn âm thầm lưu dữ liệu và checkpoint vào ổ đĩa cục bộ `/content`, toàn bộ kết quả huấn luyện nhiều giờ sẽ biến mất hoàn toàn khi Colab ngắt phiên mà người chạy không hề hay biết. Thiết kế *fail-closed* kiểm tra đường dẫn Drive ngay từ đầu và lập tức dừng chương trình kèm thông báo lỗi rõ ràng nếu chưa mount.

**Câu 16. Các file `state.json`, `config.json`, `last.pt` và `best.pt` trong thư mục run có vai trò gì?**
> **Trả lời:**
> - `last.pt`: Lưu trạng thái của epoch gần nhất để có thể huấn luyện tiếp (resume) khi Colab bị ngắt giữa chừng.
> - `best.pt`: Lưu bộ trọng số đạt kết quả tốt nhất trên tập `val`, dùng để đánh giá cuối cùng và chạy Demo.
> - `config.json`: Lưu lại toàn bộ cấu hình huấn luyện (`imgsz`, `scale`, `seed`...) của lần chạy đó, giúp ngăn chặn việc vô tình resume một checkpoint cũ bằng một bộ siêu tham số mới khác biệt.
> - `state.json`: Theo dõi tiến trình của thư mục run qua các pha (`training` -> `train_done` -> `evaluated`) để điều phối luồng chạy tự động và an toàn.

**Câu 17. Tại sao trong notebook lại chia thành hai chế độ `RUN_PLAN`: `smoke` và `full`?**
> **Trả lời:** Chế độ `smoke` chỉ chạy thử nghiệm vài epoch trên một phần nhỏ dữ liệu nhằm kiểm tra nhanh toàn bộ luồng code (từ bước đọc dữ liệu, huấn luyện, lưu checkpoint, quét ngưỡng cho tới ghi file tổng kết) xem có lỗi cú pháp hay đường dẫn nào không, trước khi bật `full` để chạy huấn luyện 100 epoch tốn nhiều giờ GPU.

**Câu 18. Tại sao giao diện Demo Gradio không cung cấp thanh trượt (slider) để người dùng tự chỉnh ngưỡng `conf`?**
> **Trả lời:** Vì ngưỡng `chosen_conf`, chế độ NMS-free (`nms: false`) cùng độ phân giải `imgsz` đã được tối ưu và khóa cứng từ tập `val` trong file `summary.json`. Việc nạp trực tiếp các thông số này từ `summary.json` và không cho chỉnh tay trên giao diện giúp đảm bảo ứng dụng Demo vận hành hoàn toàn đồng nhất với đúng cấu hình đã được kiểm chứng và báo cáo trong bài báo. (Lưu ý để khỏi bị bắt lỗi: giao diện không có slider, nhưng CLI có `--conf` để ghi đè khi chạy; `imgsz` thì không đổi được. Dùng `--conf` nghĩa là demo không còn khớp số đã báo cáo.)

**Câu 19. Tại sao các thư viện nặng như `torch`, `ultralytics`, `gradio` lại được `import` bên trong thân hàm (lazy import) thay vì ở đầu file?**
> **Trả lời:** Các thư viện học sâu như PyTorch hay Ultralytics mất khá nhiều thời gian để nạp và không phải công cụ dòng lệnh (CLI) nào trong dự án cũng cần đến chúng (ví dụ script chuẩn bị và kiểm tra dataset chỉ cần xử lý file ảnh và nhãn cơ bản). Việc đặt lệnh `import` bên trong hàm giúp các module khởi động cực nhanh và không bắt buộc môi trường phải cài đặt đủ `gradio` hay `torch` khi chỉ chạy các tác vụ nhẹ hoặc chạy unit test cơ bản.

**Câu 20. Tại sao dự án lại viết riêng hàm `get_device()` trong `src/lpr/device.py`?**
> **Trả lời:** Để gom toàn bộ logic lựa chọn phần cứng về một nơi duy nhất theo thứ tự ưu tiên: biến môi trường ghi đè `LPR_DEVICE` -> GPU NVIDIA (`cuda`) -> chip Apple Silicon (`mps` trên máy Mac) -> `cpu`. Cách này giúp code chạy mượt trên cả Google Colab (CUDA), máy cá nhân MacBook (MPS) lẫn máy chấm bài không có GPU (CPU) mà không bị lỗi do gán cứng (hardcode) `"cuda"` hay `device=0` rải rác trong code.

---

### E. Nhóm câu hỏi nâng cao & hỏi xoáy sâu sau khi trình bày (Câu 21 – 28)

*Đây là các câu hỏi giảng viên thường đặt ra khi mở trực tiếp file code `stage1_dataset.py` và notebook `stage1_plate_detector_vi.ipynb` để kiểm tra xem sinh viên có thực sự hiểu cơ chế bên dưới hay không:*

**Câu 21. ★ (Hỏi xoáy về `match_image`) Theo chuẩn COCO/YOLO thông thường, nếu mô hình vẽ 2 khung dự đoán đè lên cùng 1 biển số thật thì khung thứ 2 bị phạt thành False Positive (FP). Tại sao trong hàm `match_image` của notebook, nhóm lại tách khung thứ 2 thành `duplicates` và KHÔNG cộng vào `FP` khi tính Precision và F1?**
> **Trả lời:**
> - Trong hàm `match_image`, các khung dự đoán có `conf >= ngưỡng` được sắp xếp theo `conf` giảm dần và khớp tham lam (greedy matching) với Ground Truth ở ngưỡng `MATCH_IOU = 0.5`.
> - Nếu một khung dự đoán thứ hai cũng rơi trúng một biển số thật đã được khớp trước đó (`row.max() >= MATCH_IOU`), code ghi nhận nó vào biến `duplicates` (`dup_per_image`) thay vì gộp chung vào `false_boxes` (`FP`).
> - **Lý do thiết kế:** Khi quét lưới chọn ngưỡng trên tập `val`, có 2 loại lỗi có bản chất và cách khắc phục hoàn toàn khác nhau:
>   1. **Báo nhầm vào nền / vật thể giả (`FP` thật sự):** Cần khắc phục bằng cách nâng ngưỡng tự tin `CHOSEN_CONF`.
>   2. **Khoanh dư khung trên cùng một biển số thật (`duplicates`):** Với nhánh NMS-free số này kỳ vọng rất thấp; nếu cao là dấu hiệu head xuất dự đoán dư, cần xem lại model hoặc `conf` (không còn NMS IoU để chỉnh).
> - Nếu gộp chung `duplicates` vào `FP`, khi thấy `FP/frame` cao ta sẽ không phân biệt được là do mô hình nhận nhầm nền hay do head xuất dư khung chồng. Việc tách riêng vừa giúp chẩn đoán đúng bệnh, vừa không che giấu lỗi vì cột `dup_per_image` vẫn được in trực tiếp ngay cạnh `fp_per_image` trong bảng `val_sweep.csv`.

**Câu 22. ★ (Hỏi xoáy về YOLO26 NMS-free) YOLO26 được quảng bá là NMS-free. Pipeline của nhóm dùng chế độ nào, và vì sao không có ngưỡng NMS IoU?**
> **Trả lời:**
> - YOLO26 có hai nhánh head: one-to-many (cần NMS) và one-to-one (NMS-free). Mặc định của Ultralytics (`nms=None`) dùng nhánh one-to-many cộng NMS ngoài, trong đó `iou` có tác dụng. Nhóm đặt `nms=False` (hằng `NMS = False`) để dùng nhánh one-to-one cho validation lúc train, quét ngưỡng, đo test, đo tốc độ và demo.
> - Ở chế độ này `non_max_suppression` chỉ lọc theo `conf` và `max_det`, nên `iou` bị bỏ qua. Vì vậy nhóm chỉ quét và chọn `conf`; không có `NMS_IOU_GRID` hay `CHOSEN_NMS_IOU`.
> - Lý do: đúng tinh thần end-to-end của YOLO26, bớt một siêu tham số phải chọn trên val (ít nguy cơ overfit ngưỡng), suy luận đơn giản và export dễ hơn.
> - Đánh đổi cần thừa nhận: kết quả khác chế độ NMS mặc định; nhóm chưa so sánh hai chế độ nên chưa có số liệu nói chế độ nào cho mAP/recall tốt hơn (hướng mở rộng).

**Câu 23. (Hỏi về hiệu năng code) Trong hàm `sweep_validation`, nhóm quét 8 mức `conf`. Tại sao code chỉ gọi `model.predict` một lần?**
> **Trả lời:**
> - Nhờ `predict_split`: gọi `model.predict` trên GPU **đúng 1 lần** với ngưỡng thấp nhất của lưới là `conf = min(CONF_GRID) = 0.1`, thu về mọi box có `conf >= 0.1`. Vì NMS-free chỉ lọc theo `conf`, lọc thêm theo các mức cao hơn trên RAM cho đúng cùng kết quả như chạy lại model với từng `conf`.
> - Khi duyệt 8 mốc `conf` (`0.1` đến `0.8`), `match_image` chỉ lọc mảng NumPy bằng `keep = pred_conf >= conf`, không chạy lại mạng nơ-ron. Nhờ vậy thời gian quét giảm 8 lần.
> - Trong `predict_split`, danh sách ảnh được cắt thành lô `chunk=8`, vì ở `ultralytics==8.4.215` truyền cả danh sách hàng trăm ảnh `1920 px` vào `model.predict(paths)` sẽ gộp thành một batch lớn gây **CUDA OOM**.

**Câu 24. (Hỏi sâu về xử lý ảnh) Hàm `dhash(gray)` trong `stage1_dataset.py` tính mã băm 256-bit như thế nào? Tại sao lại resize ảnh về kích thước lẻ `(17, 16)` mà không phải `(16, 16)`? Và tại sao dHash lại tốt hơn việc so sánh trực tiếp độ sáng pixel?**
> **Trả lời:**
> - Hàm `dhash` thu nhỏ ảnh xám về kích thước **rộng 17 cột × cao 16 hàng** (`cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)`).
> - Sau đó, trên mỗi hàng, nó so sánh từng điểm ảnh bên phải với điểm ảnh đứng ngay bên trái nó: `s[:, 1:] > s[:, :-1]`.
> - Vì mỗi hàng có **17 điểm ảnh** nên khi lấy hiệu giữa các cặp liền kề sẽ tạo ra đúng **16 phép so sánh (16 bit)** trên một hàng. Nhân với 16 hàng ta thu được đúng `16 × 16 = 256 bit` (`True/1` nếu điểm bên phải sáng hơn điểm bên trái, `False/0` nếu ngược lại).
> - **Ưu điểm của việc dùng độ chênh lệch ngang (gradient):** Trong video giao thông, giữa 2 frame liên tiếp camera thường tự động điều chỉnh phơi sáng (auto-exposure) làm toàn bộ bức ảnh sáng lên hoặc tối đi một chút. Nếu so sánh giá trị độ sáng tuyệt đối thì sẽ bị lệch, nhưng tương quan *"vùng bên phải sáng hơn vùng bên trái"* thì hầu như không đổi.

**Câu 25. (Hỏi sâu về thuật toán) Trong hàm `split_groups`, mỗi cảnh (video) có số lượng ảnh và số biển số rất khác nhau. Làm sao code chia theo cảnh mà vẫn ra được tỉ lệ sát `8:1:1` cho cả số ảnh lẫn số box?**
> **Trả lời:**
> - Nếu chỉ bốc ngẫu nhiên các cảnh 1 lần theo xác suất `8:1:1`, một cảnh lớn (ví dụ 500 ảnh) rơi vào tập `val` sẽ làm tỉ lệ tập `val` bị phình to lệch hẳn khỏi mức 10%.
> - Vì vậy, hàm `split_groups` sử dụng thuật toán **tìm kiếm ngẫu nhiên có hàm mục tiêu (Monte Carlo search với 200.000 lần thử, cố định `seed`)**:
>   - Ở mỗi lần thử, gán ngẫu nhiên các cảnh tự do vào `train/val/test` theo trọng số `8:1:1`.
>   - Loại bỏ ngay các cách chia không hợp lệ (ví dụ tập `train` rỗng hoặc tập `val` có ít hơn `min_val` cảnh).
>   - Tính **hàm chi phí (cost function)** đo độ lệch bình phương so với mục tiêu 10% (`0.1`) của cả tỷ lệ số ảnh ($g_{\text{img}}$) lẫn tỷ lệ số box ($g_{\text{box}}$):
>     $$\text{cost} = \sum_{s \in \{\text{val}, \text{test}\}} \left[ (g_{\text{img}, s} - 0.1)^2 + 0.5 \times (g_{\text{box}, s} - 0.1)^2 \right]$$
>   - Giữ lại phương án có `cost` nhỏ nhất sau 200.000 lần thử. Nhờ có thành phần `0.5 * (gb - t)^2`, tập `val` và `test` không chỉ chuẩn 10% về số ảnh mà còn có đúng ~10% số lượng biển số (tránh việc bốc trúng toàn cảnh đường vắng vào tập `val`).

**Câu 26. (Hỏi về tiền xử lý YOLO) Ảnh gốc của nhóm là Full HD `1920 × 1080` (hình chữ nhật 16:9). Khi đặt `imgsz=1920`, phải chăng ảnh bị kéo giãn theo chiều dọc thành hình vuông `1920 × 1920` làm biến dạng biển số?**
> **Trả lời:**
> - **Hoàn toàn không bị kéo giãn làm méo ảnh.** YOLO sử dụng kỹ thuật **Letterbox**: co giãn ảnh sao cho **cạnh dài nhất** bằng `imgsz` và giữ nguyên tỷ lệ khung hình (aspect ratio) cho cạnh ngắn, phần thiếu sẽ được đệm bằng viền màu xám (`RGB 114, 114, 114`).
> - Cụ thể, với ảnh gốc `1920 × 1080` và `imgsz = 1920`, hệ số co giãn là $\frac{\text{imgsz}}{\max(W, H)} = \frac{1920}{\max(1920, 1080)} = 1.0$. Tức là vùng ảnh thật vẫn giữ nguyên kích thước `1920 × 1080` (tỷ lệ 1:1 đến từng pixel, không bị méo và không mất chi tiết), chỉ thêm dải đệm xám ở trên/dưới để kích thước chia hết cho stride 32 (hoặc ghép Mosaic khi train). Đó cũng là lý do trong hàm `box_table` của `stage1_dataset.py`, kích thước box sau resize được tính bằng công thức `w * W * imgsz / max(W, H)`.

**Câu 27. (Hỏi về độ tin cậy hệ thống) Nếu Google Colab bị ngắt kết nối đúng vào giây đang ghi file `state.json` hoặc đang lưu `last.pt` lên Google Drive thì file bị hỏng. Code của nhóm chống lại rủi ro này như thế nào?**
> **Trả lời:** Nhóm đã thiết kế 3 lớp bảo vệ trong notebook:
> 1. **Ghi file nguyên tử (`atomic_write_text`):** Với mọi file văn bản/JSON (`config.json`, `state.json`, `train_done.json`, `summary.json`, `val_sweep.csv`), code không bao giờ ghi đè trực tiếp vào file đích mà luôn ghi ra một file tạm `.tmp` trước, khi ghi xong 100% mới gọi `temporary_path.replace(output_path)` (thao tác đổi tên nguyên tử của hệ điều hành). Nếu Colab sập giữa chừng, chỉ có file `.tmp` bị hỏng còn file chính gần nhất vẫn nguyên vẹn.
> 2. **Checkpoint dự phòng định kỳ (`SAVE_PERIOD = 10`):** Ngoài `last.pt` được cập nhật mỗi epoch, cứ mỗi 10 epoch Ultralytics lại lưu riêng một file `epoch10.pt`, `epoch20.pt`... Nếu Colab sập đúng lúc đang ghi `last.pt` làm file này bị hỏng (`torch.load` báo lỗi), hàm `load_checkpoint` sẽ bắt lỗi và hướng dẫn người dùng đổi tên `epoch<N>.pt` mới nhất thành `last.pt` để resume, giúp chỉ mất tối đa 10 epoch thay vì mất toàn bộ.
> 3. **Phát hiện checkpoint epoch cuối (`checkpoint.get("optimizer") is None`):** Khi train xong epoch cuối cùng, Ultralytics tự động gỡ bộ `optimizer` khỏi `last.pt`. Nếu Colab ngắt ngay sau khi xong epoch 100 nhưng chưa kịp ghi `train_done.json`, lần mở lại code kiểm tra thấy `optimizer is None` sẽ tự hiểu là đã train xong và đánh dấu `mark_train_done` luôn, thay vì gọi `resume=True` rồi bị crash.

**Câu 28. (Hỏi về cách đo tốc độ) Hàm `measure_speed` trong notebook đo tốc độ suy luận như thế nào để con số `ms/ảnh` và `FPS` trung thực, không bị nhiễu bởi tốc độ ổ cứng hay thời gian khởi động GPU?**
> **Trả lời:**
> - Thứ nhất, hàm gọi `model.predict(path, ...)` trên **từng đường dẫn ảnh đơn lẻ** trong vòng lặp (tối đa 200 ảnh test) để ép mô hình chạy ở chế độ **`batch=1` thực sự** (nếu truyền cả list đường dẫn vào 1 lần, Ultralytics sẽ gom thành batch lớn làm sai lệch độ trễ).
> - Thứ hai, code **bỏ qua 10 bức ảnh đầu tiên (`warmup=10`)** vì ở những lần chạy đầu, GPU và PyTorch còn tốn thời gian khởi tạo CUDA kernels và cấp phát bộ nhớ đệm nên thời gian cao bất thường.
> - Thứ ba, thay vì đo thời gian bao gồm cả bước đọc file ảnh từ ổ đĩa, code lấy trực tiếp từ điển `.speed` nội bộ của Ultralytics gồm 3 khâu trên RAM/GPU: `ms_preprocess` (letterbox, chuẩn hóa tensor) + `ms_inference` (chạy qua mạng YOLO26n) + `ms_postprocess` (lọc ngưỡng và chuyển đổi tọa độ box), từ đó tính `ms_total` và `fps = 1000.0 / ms_total`.

---

### F. Bộ câu hỏi phản biện & hỏi xoáy theo tình huống thực tế (Câu 29 – 38)

#### Bộ 1: Hỏi xoáy sâu về Dữ liệu & Thuật toán tiền xử lý

**Câu 29. ★ (Hỏi xoáy chi tiết code) Khi chia nhóm kích thước `< 20 px`, `20–27 px`, `>= 28 px`, hàm `size_group` trong `stage1_dataset.py` (dòng 27, 241) và trong notebook (dòng 907) đang tính theo chiều rộng (`w_px`), chiều cao (`h_px`) hay diện tích của biển số? Tại sao lại chọn đại lượng đó?**
> **Trả lời:**
> - Trong cả `stage1_dataset.py` (`size_group(w * r["w"])`) lẫn notebook (`gt_boxes[:, 2] - gt_boxes[:, 0]`), nhóm tính theo **chiều rộng pixel của bounding box trên ảnh gốc (`w_px`)**.
> - **Lý do:** Biển số xe có các ký tự xếp dàn hàng ngang. Khi chiều rộng biển số trên ảnh gốc chỉ đạt `< 20 px`, mỗi chữ số trên biển chỉ rộng vỏn vẹn `1–3 pixel`, khiến các nét chữ dính liền vào nhau và rất dễ bị nhầm với nhiễu nền. Dùng chiều rộng `w_px` làm chuẩn phân nhóm vừa phản ánh trực tiếp mật độ chi tiết theo phương ngang của biển số, vừa nhất quán tuyệt đối giữa bước thống kê dataset (`boxes.csv`) và bước tính Recall (`score_predictions`).

**Câu 30. (Hỏi xoáy về biểu diễn hình học) Camera giao thông thường lắp trên cao hoặc lệch góc nhìn chéo xuống đường làm biển số bị nghiêng/xoay. Tại sao nhóm chỉ dùng khung chữ nhật đứng AABB (`cx, cy, w, h`) mà không dùng khung xoay OBB (Oriented Bounding Box) hay đa giác 4 đỉnh (Polygon)?**
> **Trả lời:**
> - Với góc lắp đặt camera giám sát giao thông thông thường, góc nghiêng (roll angle) của biển số trong mặt phẳng ảnh là khá nhỏ, nên khung chữ nhật thẳng AABB vẫn ôm sát biển số với phần diện tích nền dư ở 4 góc không đáng kể.
> - Về mặt kỹ thuật, sử dụng AABB giúp quy trình gán nhãn trên CVAT nhanh và ít sai số chủ quan hơn, đồng thời mô hình YOLO26n chỉ cần hồi quy 4 tham số tọa độ chuẩn thay vì phải học thêm tham số góc xoay $\theta$ (vốn hay gặp vấn đề bất liên tục tại biên góc xoay trong OBB), nhờ đó mô hình nhẹ hơn và hội tụ ổn định hơn cho nhiệm vụ phát hiện vùng biển số ở Stage 1.

**Câu 31. ★ (Hỏi xoáy về lỗ hổng thuật toán Union-Find) Trong hàm `dedup`, nhóm dùng cấu trúc Union-Find có tính chất bắc cầu: nếu ảnh $A$ gần giống ảnh $B$ (`dHash <= 6`), và ảnh $B$ gần giống ảnh $C$ (`dHash <= 6`), thì $A, B, C$ sẽ bị gom vào cùng 1 cụm. Vậy nếu một chiếc xe đang chạy chậm qua 50 frame liên tiếp, liệu tính bắc cầu có gom nhầm cả 50 frame đó thành 1 ảnh duy nhất không?**
> **Trả lời:**
> - **Không bị gom nhầm**, nhờ **điều kiện chặn kép** ở dòng 183 của `stage1_dataset.py`: hai ảnh $i$ và $j$ chỉ được nối với nhau trong Union-Find khi thỏa mãn **đồng thời** cả `dHash <= 6` **VÀ** `same_boxes(recs[i]["rows"], recs[j]["rows"])` với ngưỡng rất khắt khe là **`IoU >= BOX_IOU = 0.9`**.
> - Nếu xe đang di chuyển, chỉ sau 2–3 frame là tọa độ bounding box của biển số đã dịch chuyển đi một đoạn đủ để `IoU` với frame trước đó tụt xuống dưới `0.9`, lập tức cắt đứt chuỗi bắc cầu.
> - Do đó, cụm Union-Find chỉ gom những frame mà **cả bối cảnh lẫn vị trí chiếc xe gần như đứng yên tại chỗ** (ví dụ xe đang dừng chờ đèn đỏ hoặc 2 frame trích xuất quá sát nhau mà xe chưa kịp dịch chuyển).

**Câu 32. (Hỏi xoáy đọc hiểu dòng code Python) Ở dòng 188 của `stage1_dataset.py`: `keep = [max(c, key=lambda i: (len(recs[i]["rows"]), -i)) for c in clusters.values()]`. Hãy giải thích chính xác biểu thức tuple `(len(recs[i]["rows"]), -i)` làm nhiệm vụ gì?**
> **Trả lời:**
> - Khi một cụm `c` có nhiều ảnh gần-trùng nhau, hàm `max()` sẽ chọn ra đúng 1 ảnh đại diện để giữ lại theo 2 tiêu chí ưu tiên từ trái sang phải trong tuple:
>   1. **Tiêu chí 1 (`len(recs[i]["rows"])`):** Ưu tiên giữ bức ảnh có **số lượng box biển số nhiều nhất** trong cụm (để tránh trường hợp một frame trong cụm vô tình bị gán thiếu 1 box).
>   2. **Tiêu chí 2 (`-i`):** Nếu các ảnh trong cụm có cùng số lượng box (trường hợp phổ biến nhất vì `same_boxes` yêu cầu `len(a) == len(b)`), thì `-i` lớn nhất tương ứng với **chỉ số `i` nhỏ nhất** — tức là luôn giữ lại frame xuất hiện đầu tiên theo thứ tự từ điển, giúp thuật toán khử trùng lặp hoàn toàn tất định (deterministic).

---

#### Bộ 2: Hỏi xoáy về Huấn luyện, Phần cứng & Siêu tham số

**Câu 33. (Hỏi xoáy về VRAM và Batch Size) Ảnh đầu vào `imgsz=1920` có diện tích điểm ảnh lớn gấp $3 \times 3 = 9$ lần so với mức `640` chuẩn. Nhóm đặt `BATCH_SIZE = 16` ở `imgsz=1920` thì chạy trên GPU nào của Colab? Nếu máy chấm bài hoặc phiên Colab chỉ cấp GPU Tesla T4 (15GB VRAM) và bị lỗi `CUDA Out of Memory (OOM)` khi train thì xử lý thế nào?**
> **Trả lời:**
> - Để train `imgsz=1920` với `batch=16`, dù đã dùng phiên bản nhẹ nhất `YOLO26n` và cơ chế tính toán độ chính xác hỗn hợp (`AMP / FP16` tự động của Ultralytics), vẫn cần GPU có bộ nhớ VRAM lớn trên Colab (như NVIDIA L4/G4 24GB hoặc A100 40GB như đã nêu trong `SPEC.md`).
> - Nếu chạy trên GPU có VRAM nhỏ hơn (như Tesla T4 15GB) và gặp lỗi `CUDA OOM` lúc train, cách xử lý đúng là **giảm `BATCH_SIZE` xuống `8` hoặc `4`** (khi đó Ultralytics sẽ tự động điều chỉnh bước nhảy tích lũy gradient `accumulate = max(round(64 / batch), 1)` và co giãn learning rate tương ứng để giữ ổn định quá trình tối ưu). Tuyệt đối **không giảm `imgsz` xuống 640** vì sẽ làm mất khả năng học các biển số nhỏ `< 20 px`.

**Câu 34. (Hỏi xoáy về các Augmentation khác) Ngoài hai tham số nhóm đã chỉnh là `fliplr=0.0` và `scale=0.3`, còn các kỹ thuật augmentation khác như `flipud` (lật dọc), `mosaic`, `hsv` đang hoạt động như thế nào trong quá trình train?**
> **Trả lời:** Các tham số còn lại giữ theo cấu hình mặc định đã được tối ưu của Ultralytics:
> - **`flipud = 0.0`:** Mặc định đã tắt lật dọc (vì xe cộ và biển số không bao giờ lộn ngược trên đường).
> - **Biến đổi màu `hsv_h=0.015, hsv_s=0.7, hsv_v=0.4`:** Thay đổi nhẹ tông màu, độ bão hòa và độ sáng giúp mô hình thích nghi tốt với điều kiện ánh sáng thay đổi (nắng gắt, bóng râm, đèn vàng ban đêm).
> - **`mosaic = 1.0` (kèm `close_mosaic = 10`):** Ghép 4 ảnh huấn luyện thành 1 ảnh trong giai đoạn đầu để tăng số lượng biển số và đa dạng bối cảnh trong mỗi mini-batch; sau đó ở **10 epoch cuối cùng**, Ultralytics tự động tắt Mosaic để mô hình tinh chỉnh lại trên ảnh đơn tự nhiên.

**Câu 35. (Hỏi xoáy về Early Stopping) Nhóm đặt `PATIENCE = 20` để dừng sớm nếu mô hình không tốt lên. Vậy cụ thể Ultralytics dựa vào con số nào trên tập `val` sau mỗi epoch để biết mô hình "tốt hơn" mà lưu vào `best.pt`?**
> **Trả lời:**
> - Sau mỗi epoch huấn luyện, Ultralytics chạy đánh giá trên tập `val` và tính một chỉ số tổng hợp gọi là **`fitness`**.
> - Trong bài toán Object Detection của Ultralytics, `fitness` được định nghĩa dựa trên điểm `mAP` (cụ thể là `mAP50-95` hoặc tổ hợp có trọng số `0.1 * mAP50 + 0.9 * mAP50-95`).
> - Bất cứ epoch nào đạt `fitness` cao hơn kỷ lục trước đó thì bộ trọng số sẽ được ghi đè vào `weights/best.pt` và bộ đếm `patience` được đặt lại về 0. Nếu qua 20 epoch liên tiếp mà `fitness` không phá được kỷ lục cũ, quá trình train dừng lại để tránh overfitting.

---

#### Bộ 3: Hỏi xoáy về Phân tích lỗi, Chọn ngưỡng & Giới hạn thực tế

**Câu 36. ★ (Tình huống thực tế ở Mục 5.3) Khi chạy cell 5.3 (`show_error_examples`) để vẽ các bức ảnh có nhiều lỗi nhất trên tập `val`, giả sử em thấy một khung màu đỏ (bị code chấm là `FP` — báo nhầm), nhưng khi phóng to ảnh lên xem bằng mắt thường thì chỗ đó ĐÚNG LÀ có một chiếc xe ở xa có biển số thật mà lúc làm dữ liệu người gán nhãn đã bỏ sót! Em sẽ xử lý thế nào?**
> **Trả lời:**
> - Tình huống này chính là lý do nhóm phải có Mục 5.3 (*Xem ảnh lỗi trên validation*) trước khi quyết định chọn ngưỡng!
> - Nếu `FP` đó thực chất là biển số thật bị thiếu nhãn (*missing Ground Truth annotation*), nghĩa là **mô hình đã phát hiện đúng nhưng bị bộ chấm điểm phạt oan**.
> - **Cách xử lý đúng:** Tuyệt đối **không nâng ngưỡng `CHOSEN_CONF`** để ép xóa khung dự đoán đó đi (vì làm thế sẽ làm hỏng khả năng bắt biển số ở xa của mô hình). Thay vào đó, phải ghi nhận lại `sample_id` của bức ảnh, quay về bộ dữ liệu gốc bổ sung nhãn còn thiếu, chạy lại `build_stage1_dataset.py` để phát hành phiên bản dataset mới (cập nhật `dataset_version.json` và `sha256`), rồi mới đánh giá lại. Và lưu ý: quy trình rà soát lỗi này **chỉ được làm trên tập `val`**, tuyệt đối không nhìn ảnh tập `test` để sửa.

**Câu 37. (Hỏi xoáy về tiêu chí chọn `CHOSEN_CONF`) Trong bảng `val_sweep.csv` ở mục 5.2, không có dòng nào đạt điểm tuyệt đối cả: dòng có `Recall` cao thì `FP/frame` tăng, dòng có `FP/frame = 0` thì `Recall <20` giảm mạnh. Khi giảng viên hỏi *"Tại sao em lại chọn đúng con số `CHOSEN_CONF` này mà không chọn dòng ngay trên hoặc ngay dưới?"*, em lập luận thế nào?**
> **Trả lời:**
> - Nhóm khóa **`conf = 0.2`**, chọn thủ công trên `val`, theo **điểm cân bằng giữa báo nhầm và độ phủ**, **không** chọn theo F1 cực đại:
>   1. **Vì sao không chọn `0.1` (dòng ngay trên):** `0.1` có F1 cao nhất (0.696) và recall 0.560, nhưng `fp_per_image` gần gấp đôi (0.53 so với 0.27) và box trùng tăng (0.36 so với 0.23 mỗi ảnh). Đổi gần gấp đôi báo nhầm để lấy thêm khoảng 5 điểm recall là không đáng.
>   2. **Vì sao không chọn `0.3` (dòng ngay dưới):** FP chỉ giảm thêm từ 0.27 xuống 0.18 mỗi ảnh, nhưng recall giảm từ 0.512 xuống 0.476, và `recall <20` (vốn đã thấp, 0.107) còn 0.078. Từ `0.6–0.8` recall `<20` gần như về 0.
>   3. **Lưu ý trung thực:** val/test không có ảnh nền nên `fp_on_empty_images` luôn bằng 0, không dùng được làm tiêu chí. Ngưỡng được chọn trên val có 2 cảnh và khó hơn test ở cùng kích thước biển, nên đây là lựa chọn có lập luận, không phải tối ưu chắc chắn.

**Câu 38. (Hỏi phản biện về giới hạn của mô hình — Failure Cases) Hãy nêu thẳng thắn những tình huống giao thông thực tế tại Việt Nam mà mô hình Stage 1 của nhóm vẫn sẽ thất bại (bỏ sót `FN` hoặc báo nhầm `FP`) và hướng khắc phục trong tương lai?**
> **Trả lời:**
> - **3 nguyên nhân gây bỏ sót (`FN`) phổ biến nhất:**
>   1. **Biển số quá nhỏ kèm nhòe chuyển động (*Motion blur*):** Xe máy chạy nhanh ở cự ly rất xa (`w_px < 12–15 px`) khiến biển số chỉ còn là một vệt mờ không còn cấu trúc cạnh.
>   2. **Che khuất một phần (*Occlusion*):** Giờ cao điểm xe máy đi san sát nhau, đầu xe sau che mất nửa biển số của xe trước.
>   3. **Điều kiện ánh sáng cực đoan:** Ban đêm đèn pha/đèn hậu chiếu thẳng gây cháy sáng (*glare / over-exposure*) toàn bộ vùng biển số phản quang, hoặc góc khuất quá tối không có đèn đường.
> - **2 nguyên nhân gây báo nhầm (`FP`) phổ biến nhất:**
>   1. **Chữ/số sơn sau thùng xe tải hoặc decal dán trên xe:** Có nền trắng chữ đen và khung viền chữ nhật rất giống biển số khi nhìn từ xa.
>   2. **Biển số nhà, biển báo phụ hoặc hộp đèn quảng cáo nhỏ ven đường.**
> - **Hướng cải tiến nếu phát triển tiếp:** Áp dụng kỹ thuật cắt cửa sổ trượt **SAHI (Slicing Aided Hyper Inference)** khi suy luận cho các góc camera cực rộng, hoặc bổ sung thêm các mẫu negative samples (ảnh thùng xe tải, biển quảng cáo) vào tập `train` để giảm `FP`.

---

## Phần 3. Các điểm yếu dễ bị hỏi xoáy và cách chuẩn bị

1. **Nắm thuộc lòng các con số thực nghiệm:**
   - Không trả lời chung chung kiểu *"mô hình chạy khá tốt"*. Phải ghi nhớ chính xác từ file `summary.json`: giá trị `mAP50`, `mAP50-95`, bộ ngưỡng đã chọn (`CHOSEN_CONF`), `Precision`, `Recall` tổng và `Recall` của riêng từng nhóm `< 20 px`, `20–27 px`, `>= 28 px`, chỉ số `FP/frame` và tốc độ `ms/ảnh` trên GPU nào.
2. **Số lượng cảnh (scenes) trong tập Validation:**
   - Theo `SPEC.md`, tập `val` cần có ít nhất `>= 3 cảnh` khác nhau để việc chọn ngưỡng có tính tổng quát. Cần kiểm tra xem tập dữ liệu thực tế đang có bao nhiêu cảnh ở mỗi tập `train / val / test`.
3. **Giới hạn của việc chạy 1 lần với 1 seed duy nhất:**
   - Thừa nhận đây là một hạn chế về mặt thống kê (*threat to validity*) do giới hạn tài nguyên GPU trên Colab, nên tránh kết luận tuyệt đối trước các chênh lệch quá nhỏ giữa các cấu hình ablation.
4. **Stage 2 đã bỏ:**
   - Nếu giảng viên hỏi "biển số được đọc thế nào?", trả lời thẳng: do hết thời gian, nhóm bỏ Stage 2 và chỉ làm phát hiện biển số; đây là bước trung gian quan trọng của ALPR (đầu ra của nó là đầu vào cho đọc ký tự, kiểm soát ra vào, thu phí, xử phạt...). Demo chỉ detect biển. Không trình bày như đã có OCR.
5. **Khả năng tự giải thích từng dòng code:**
   - Vì code có sự hỗ trợ sinh mã từ AI, giảng viên có thể mở bất kỳ hàm nào và yêu cầu giải thích trực tiếp. Cách tốt nhất là tự chạy một lượt `smoke test` và đọc kỹ từng hàm cốt lõi để hiểu rõ luồng dữ liệu đi vào, biến đổi ra sao và trả về kết quả gì.

---

## Phần 4. Kế hoạch ôn tập đề xuất

1. **Đọc hiểu mã nguồn theo thứ tự luồng dữ liệu:**
   - `SPEC.md` -> `src/lpr/stage1_dataset.py` (tập trung vào 3 hàm `split_groups`, `dedup`, `check_leak`) -> `notebooks/stage1_plate_detector_vi.ipynb` (đọc kỹ các mục 4, 5, 6, bao gồm cả các cell code Python chứ không chỉ đọc phần chữ Markdown).
2. **Hệ thống hóa kiến thức nền tảng:**
   - Ôn theo chuỗi logic: `IoU` -> `NMS` -> `Precision / Recall / F1` -> `PR Curve & AP / mAP` -> `Stride & Bài toán vật thể nhỏ` -> `Data Leakage & Group Split`.
3. **Luyện phản xạ trả lời miệng:**
   - Tự trả lời thành tiếng toàn bộ 38 câu hỏi ở Phần 2 mà không nhìn tài liệu, tập diễn đạt ngắn gọn trong 3–4 câu cho mỗi ý.
4. **Thực hành chạy thật:**
   - Chạy thử chế độ `smoke test` ít nhất một lần để tận mắt thấy các file `state.json`, `config.json`, `summary.json` được sinh ra như thế nào.
5. **Tổng hợp bảng số liệu bỏ túi:**
   - Ghi ra một trang tóm tắt các con số kết quả thực nghiệm thật của nhóm (`mAP50`, `mAP50-95`, `P/R` tại ngưỡng chọn, `Recall` theo 3 nhóm kích thước, `FP/frame`, tốc độ suy luận).
6. **Vấn đáp giả lập:**
   - Nhờ trợ lý AI (Claude / Antigravity) đóng vai giảng viên hỏi ngẫu nhiên và hỏi xoáy sâu vào từng câu trả lời để rèn phản xạ trước buổi bảo vệ.

---

## Phần 5. Paper và trạng thái hiện tại (2026-11-25)

- **Paper** nằm ở `paper/` (IEEEtran, tiếng Việt, ~8 trang), đã merge vào `main` (PR #41). Dịch bằng `pdflatex -> bibtex -> pdflatex x2` (cần `/Library/TeX/texbin` trong PATH). `hyperref` dùng `hidelinks` để PDF không có khung màu quanh trích dẫn.
- **Kết quả V3 đã điền vào paper** (các section không còn ô `\tbd`), lấy từ `summary.json` của run `full_stage1_img1920_s26848113`.
- **Số liệu bỏ túi** (conf 0.2, NMS-free, A100):

  | | mAP50 | mAP50-95 | P | R | F1 | FP/ảnh | Recall <20 / 20–27 / >=28 |
  |---|---|---|---|---|---|---|---|
  | val | 0.658 | 0.399 | 0.953 | 0.512 | 0.667 | 0.27 | 0.107 / 0.316 / 0.782 |
  | test | 0.636 | 0.349 | 0.946 | 0.517 | 0.668 | 0.46 | 0.357 / 0.790 / 0.914 |

  Test theo cảnh: `v2a8d0a189d` R 0.623, `mixed` R 0.421. Tốc độ 19.7 ms/ảnh (50.7 FPS, batch 1). Recall cộng dồn test: `>=20 px` 0.861, `>=28 px` 0.914; biển `< 6 px` gần như không bắt được.
- **Việc còn lại:** cân nhắc đưa hình `recall_by_width_px.png` (recall cộng dồn theo độ rộng, notebook mục 6.1) vào paper; kiểm tra lại danh sách tác giả của vài tài liệu tham khảo (Du, Lubna, Laroca, Xu); nộp đủ 3 phần (code, slides, paper) trước 2026-11-27.
- **Cách nói về hạn chế:** val ít cảnh, test lệch biển nhỏ, một seed duy nhất, chỉ phát hiện (không đọc ký tự).

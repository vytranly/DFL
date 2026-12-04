# Nhận xét Chi tiết Thí nghiệm A và E

**Cấu hình chung:** 10 clients, 50 rounds, local_epochs=5, batch_size=32, lr=0.01,
topology=scale_free, eval_every=1 round, seed=42.

---

## EXP A — Non-IID Alpha Sweep (Label Skew)

**Mục tiêu:** Khảo sát ảnh hưởng của mức độ phân phối dữ liệu Non-IID lên hiệu
năng DFL. Alpha nhỏ = Non-IID mạnh (mỗi client tập trung vào ít class); alpha lớn =
gần IID.

**Cố định:** scale_free topology, FedProx (mu=0.1, mu_local=0.0, mu_agg=0.1),
default size (đều nhau).

---

### A1 — alpha=0.05 (Non-IID cực mạnh)

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.5968 | 0.4326 |
| Best F1 | 0.6078 | 0.4394 |
| Std F1 (round 50) | 0.2030 | 0.0998 |
| Std F1 (max) | 0.2104 | 0.1054 |
| Conv @0.75 | không đạt | không đạt |
| Conv @0.90 | không đạt | không đạt |
| Client F1 spread | 0.6165 | 0.3587 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 160.1s | 225.2s |

**Nhận xét:**

- **Không hội tụ** ở cả 2 dataset sau 50 rounds. MNIST đạt 0.60, CIFAR chỉ 0.43
  — cả 2 đều thấp hơn ngưỡng 0.75 đáng kể.
- Gradient từ các client kéo theo hướng ngược nhau hoàn toàn vì mỗi client chỉ
  có 1–2 class. FedProx proximal term hạn chế được drift nhưng không đủ bù khi
  dữ liệu quá lệch.
- **Variance giữa các client rất cao:** spread client F1 MNIST lên đến 0.6165
  (min=0.23, max=0.85) — có client học tốt class riêng của nó nhưng model
  tổng thể yếu. CIFAR thấp hơn (0.36) nhưng vẫn rất lớn.
- Std F1 không giảm đáng kể qua các round (round 20: 0.199, round 50: 0.203)
  — hệ thống chưa đồng nhất được knowledge giữa các client.
- F1 tăng chậm và đều đặn từng round nhưng có dấu hiệu bão hòa sớm sau round 30.
- CIFAR-10 khó hơn MNIST đáng kể (0.43 vs 0.60) do bài toán phức tạp hơn kết
  hợp Non-IID cực mạnh tạo áp lực kép.

---

### A2 — alpha=0.1 (Non-IID mạnh) — dùng kết quả D5

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9507 | 0.5818 |
| Best F1 | 0.9517 | 0.5917 |
| Std F1 (round 50) | 0.0294 | 0.1135 |
| Std F1 (max) | 0.1541 | 0.1226 |
| Conv @0.75 | round 7 | không đạt |
| Conv @0.90 | round 20 | không đạt |
| Client F1 spread | 0.0957 | 0.3721 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 242.1s | 269.5s |

**Nhận xét:**

- **Điểm uốn rõ ràng nhất** trong toàn bộ sweep: tăng alpha từ 0.05 lên 0.1 tạo
  bước nhảy lớn trên MNIST (0.60 → 0.95), nhưng CIFAR vẫn chưa vượt ngưỡng
  0.75.
- MNIST hội tụ @0.75 rất sớm (round 7), đạt 0.90 ở round 20 — phù hợp với
  đặc điểm MNIST đơn giản hơn.
- CIFAR-10: F1 tăng liên tục đến round 50 (0.018 → 0.582) nhưng không đạt
  ngưỡng. Std cao (0.1135) ở round cuối cho thấy các client vẫn còn chênh lệch.
- Với alpha=0.1 mỗi client có 2–3 class chính — đủ để model học được đặc trưng
  chung nhưng vẫn còn gradient bias.
- Variance MNIST giảm mạnh từ round đầu (std=0.154) xuống cuối (0.029) — FedProx
  dần đồng nhất được model. CIFAR giảm chậm hơn (0.123 → 0.114).

---

### A3 — alpha=1.0 (Non-IID trung bình)

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9930 | 0.8109 |
| Best F1 | 0.9934 | 0.8124 |
| Std F1 (round 50) | 0.0003 | 0.0120 |
| Std F1 (max) | 0.3375 | 0.2096 |
| Conv @0.75 | round 2 | round 19 |
| Conv @0.90 | round 2 | không đạt |
| Client F1 spread | 0.0013 | 0.0454 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 173.0s | 250.2s |

**Nhận xét:**

- **Điểm gãy quan trọng nhất**: MNIST đạt 0.75 chỉ từ round 2 — tức gần như
  ngay sau round đầu tiên có eval. CIFAR vượt 0.75 ở round 19.
- Variance MNIST cực thấp ở cuối (std=0.0003, spread=0.0013) — 10 client gần
  như đồng nhất model hoàn toàn, bất chấp dữ liệu không đồng đều.
- Round 1 MNIST có std cực cao (0.3375) — model khởi đầu ngẫu nhiên, chỉ sau
  5 rounds đã ổn định (std=0.0017 ở round 5). Tốc độ hội tụ nhanh đáng kể.
- CIFAR: std round cuối 0.012 — tốt hơn nhiều alpha=0.1 (0.114), nhưng F1 chưa
  đạt 0.90 do bài toán khó hơn, không phải do Non-IID.
- Từ alpha=1.0 trở lên, Non-IID không còn là nút thắt chính trên MNIST; với
  CIFAR thì model CNN đơn giản mới là giới hạn.

---

### A4 — alpha=50.0 (gần IID)

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9934 | 0.8509 |
| Best F1 | 0.9936 | 0.8538 |
| Std F1 (round 50) | 0.0003 | 0.0027 |
| Std F1 (max) | 0.3450 | 0.1943 |
| Conv @0.75 | round 2 | round 10 |
| Conv @0.90 | round 2 | không đạt |
| Client F1 spread | 0.0010 | 0.0088 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 200.4s | 286.1s |

**Nhận xét:**

- Hiệu năng tương đương alpha=1.0 trên MNIST (0.9934 vs 0.9930) — đã đạt trần
  thực tế của mô hình với bài toán này.
- CIFAR cải thiện rõ so với alpha=1.0: 0.8509 vs 0.8109, hội tụ sớm hơn (round
  10 vs 19). Variance giảm mạnh (spread=0.0088 vs 0.0454) — phân phối gần IID
  giúp gradient đồng nhất hơn, đặc biệt có lợi khi task khó.
- Round 1 MNIST vẫn có std cao (0.345) do khởi tạo ngẫu nhiên, nhưng sau round 5
  đã ổn định hoàn toàn (0.0006).
- Sự khác biệt với B1 (IID thật) trên CIFAR rất nhỏ (0.8509 vs 0.8531), xác nhận
  alpha=50 đã đủ gần IID để loại trừ ảnh hưởng Non-IID.

---

### B1 — alpha=100.0 (IID hoàn toàn — baseline)

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9936 | 0.8531 |
| Best F1 | 0.9939 | 0.8531 |
| Std F1 (round 50) | 0.0002 | 0.0039 |
| Std F1 (max) | 0.3038 | 0.2411 |
| Conv @0.75 | round 2 | round 10 |
| Conv @0.90 | round 2 | không đạt |
| Client F1 spread | 0.0006 | 0.0124 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 92.2s | 141.3s |

**Nhận xét:**

- **Upper bound thực tế** của hệ thống DFL với kiến trúc CNN đang dùng và
  topology scale_free.
- MNIST đạt 0.9936 — không thể cải thiện thêm đáng kể dù tăng rounds hay alpha.
  Giới hạn này đến từ CNN đơn giản và evaluation trên test set chung.
- CIFAR dừng ở 0.8531 sau 50 rounds và không tăng thêm (best = final) — đây là
  trần của kiến trúc CNN đơn giản trên CIFAR-10, không phải do federated learning.
- **Thời gian/round thấp nhất** trong toàn bộ EXP A (92s MNIST, 141s CIFAR) vì
  dữ liệu IID đồng đều → gradient nhất quán → SGD hội tụ nhanh hơn trong
  local training → ít epoch thực sự cần để update tốt.
- Variance rất thấp (spread MNIST=0.0006, CIFAR=0.0124) — xác nhận rằng với
  dữ liệu IID, DFL hoạt động gần như centralized learning.

---

### Tổng hợp EXP A

**Xu hướng F1 theo alpha:**

```
alpha       MNIST F1    CIFAR F1    MNIST Conv   CIFAR Conv
0.05        0.5968      0.4326      không         không
0.1         0.9507      0.5818      round 7       không
1.0         0.9930      0.8109      round 2       round 19
50.0        0.9934      0.8509      round 2       round 10
100 (IID)   0.9936      0.8531      round 2       round 10
```

**Phân tích:**

1. **Điểm gãy Non-IID nằm giữa alpha=0.05 và alpha=0.1 cho MNIST**, giữa
   alpha=0.1 và alpha=1.0 cho CIFAR. Đây là vùng ngưỡng quan trọng nhất để
   tối ưu khi triển khai thực tế.

2. **CIFAR khó hơn MNIST đáng kể** ở mọi mức alpha. Khoảng cách lớn nhất ở
   alpha=0.05 (0.60 vs 0.43) và alpha=0.1 (0.95 vs 0.58). Từ alpha=1.0 trở
   lên khoảng cách thu hẹp (0.99 vs 0.81) vì CIFAR bị giới hạn bởi kiến trúc
   model hơn là Non-IID.

3. **Variance (std F1) giảm đơn điệu khi alpha tăng**, đặc biệt rõ trên MNIST.
   Alpha=0.05 std cuối 0.203, alpha=1.0 std cuối 0.0003 — chênh 700x. Điều này
   cho thấy Non-IID là nguyên nhân chính của variance giữa các client, không phải
   topology hay thuật toán.

4. **FedProx với mu_local=0.0 hoạt động tốt**: proximal term chỉ ở bước aggregate
   (mu_agg=0.1) đủ để ổn định hội tụ ở alpha≥1.0, nhưng không đủ cho alpha≤0.1
   khi gradient bias quá lớn.

5. **Communication cost giống nhau ở mọi alpha** (vì cùng topology, cùng model
   size, 50 rounds) — xác nhận alpha không ảnh hưởng đến chi phí mạng, chỉ ảnh
   hưởng đến chất lượng convergence.

---

## EXP E — Algorithm Sweep

**Mục tiêu:** So sánh 3 thuật toán aggregation: Gossip (mixing matrix), FedAvg
(weighted mean by sample count), FedProx (FedAvg + proximal term closed-form)
trên cùng điều kiện.

**Cố định:** scale_free topology, alpha=0.1 (Non-IID mạnh), default size, 10 clients.

**Lưu ý quan trọng:** E3 (FedProx) dùng mu_local=0.1 (proximal cả trong local
train lẫn aggregate), khác với EXP A/B/D dùng mu_local=0.0.

---

### E1 — Gossip

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9643 | 0.5025 |
| Best F1 | 0.9655 | 0.5045 |
| Std F1 (round 50) | 0.0187 | 0.1110 |
| Std F1 (max) | 0.1349 | 0.1527 |
| Conv @0.75 | round 8 | không đạt |
| Conv @0.90 | round 17 | không đạt |
| Client F1 spread | 0.0500 | 0.3575 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 228.0s | 230.1s |

**Nhận xét:**

- Gossip aggregate theo Mixing Matrix W (degree-weighted) — Hub node nhận nhiều
  model hơn Leaf node, tạo ra thiên kiến theo topology.
- **MNIST đạt 0.9643** — tốt nhưng thấp hơn FedAvg/FedProx ở round cuối do
  không có cơ chế chống drift. Hội tụ sớm (round 8 @0.75, round 17 @0.90).
- **CIFAR không hội tụ** (0.5025), thấp hơn FedProx đáng kể (0.5025 vs 0.6666).
  Với alpha=0.1 Non-IID và topology scale_free, Gossip bị ảnh hưởng nặng bởi
  spectral gap thấp — thông tin lan chậm qua Leaf nodes.
- Variance CIFAR cuối (0.111) rất cao — client F1 spread 0.36: Hub node học tốt
  hơn hẳn Leaf node do nhận nhiều neighbor weights hơn.
- Gossip nhanh nhất về thời gian/round (228s) vì không có phép tính proximal
  term phức tạp — chỉ là weighted sum đơn giản.
- Hội tụ MNIST ổn định nhưng variance cao hơn FedAvg/FedProx (spread=0.05 vs
  0.09–0.10) — Gossip không normalize theo sample count nên client lớn hơn
  đóng góp nhiều hơn qua mixing weight.

---

### E2 — FedAvg

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9542 | 0.5690 |
| Best F1 | 0.9542 | 0.5975 |
| Std F1 (round 50) | 0.0330 | 0.1280 |
| Std F1 (max) | 0.1463 | 0.1280 |
| Conv @0.75 | round 6 | không đạt |
| Conv @0.90 | round 18 | không đạt |
| Client F1 spread | 0.1066 | 0.3913 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 364.4s | 207.4s |

**Nhận xét:**

- **Điều bất ngờ**: FedAvg có final F1 thấp hơn Gossip trên MNIST (0.9542 vs
  0.9643) dù về lý thuyết FedAvg tốt hơn vì normalize theo sample count.
- Nguyên nhân: với alpha=0.1 Non-IID, FedAvg weighted mean có thể bị kéo về
  phía client nhiều mẫu hơn → model aggregate lệch về class phổ biến → tăng
  client drift về lâu dài.
- **Variance MNIST cao nhất trong 3 thuật toán** (spread=0.1066 so với Gossip
  0.05, FedProx 0.09) — phản trực quan vì FedAvg thường được kỳ vọng ổn định
  hơn.
- CIFAR-10: best F1 đạt 0.5975 ở giữa run nhưng **giảm xuống 0.569 ở round cuối**
  — dấu hiệu oscillation nhẹ, model không ổn định sau round 40–50.
- CIFAR std ở round cuối (0.128) **không giảm** so với max (0.128) — variance
  không cải thiện qua toàn bộ 50 rounds, hệ thống không đồng nhất được.
- Thời gian/round MNIST cao nhất (364s) — do FedAvg tính weighted aggregate
  cộng thêm overhead so với Gossip, và MNIST batch nhiều iteration hơn trong
  điều kiện này.

---

### E3 — FedProx (mu=0.1, mu_local=0.1)

| Metric | MNIST | CIFAR-10 |
|--------|-------|----------|
| Final F1 | 0.9556 | 0.6666 |
| Best F1 | 0.9612 | 0.6666 |
| Std F1 (round 50) | 0.0292 | 0.0477 |
| Std F1 (max) | 0.1350 | 0.1204 |
| Conv @0.75 | round 10 | không đạt |
| Conv @0.90 | round 23 | không đạt |
| Client F1 spread | 0.0891 | 0.1487 |
| Comm cost | 2573.5 MB | 16231.7 MB |
| Avg time/round | 381.4s | 379.7s |

**Nhận xét:**

- **FedProx thắng rõ ràng trên CIFAR-10** (0.6666 vs FedAvg 0.5690 vs Gossip
  0.5025) — proximal term kéo local model về anchor làm giảm client drift hiệu
  quả khi bài toán khó.
- **Trên MNIST FedProx hội tụ chậm hơn** (round 10 @0.75 vs Gossip round 8,
  FedAvg round 6) — proximal term làm chậm local learning trong giai đoạn đầu
  (mu_local=0.1 kéo về model cũ).
- **Variance CIFAR thấp nhất** (std=0.0477, spread=0.1487 so với FedAvg 0.391,
  Gossip 0.358) — đây là ưu điểm lớn nhất của FedProx: giảm heterogeneity
  giữa các client. Mỗi client không diverge quá xa global model.
- Thời gian/round cao nhất (381s MNIST, 380s CIFAR) vì phải tính proximal term
  cả trong local train lẫn aggregate (mu_local=mu_agg=0.1).
- Best F1 MNIST (0.9612) cao hơn final (0.9556) — model tốt nhất xuất hiện ở
  giữa run rồi giảm nhẹ về cuối, đây là dấu hiệu của oscillation quanh điểm
  tối ưu do proximal term quá mạnh sau khi đã hội tụ.

---

### Tổng hợp EXP E

**Bảng so sánh:**

```
Thuật toán   MNIST F1   CIFAR F1   MNIST Conv   CIFAR Conv   Variance MNIST   Variance CIFAR
Gossip       0.9643     0.5025     round 8      không        0.0187           0.1110
FedAvg       0.9542     0.5690     round 6      không        0.0330           0.1280
FedProx      0.9556     0.6666     round 10     không        0.0292           0.0477
```

**Phân tích:**

1. **Không có thuật toán nào thắng tuyệt đối** — kết quả phụ thuộc rõ vào task:
   - MNIST (đơn giản): Gossip > FedProx > FedAvg về F1 cuối
   - CIFAR (khó): FedProx >> FedAvg > Gossip về F1 cuối

2. **FedProx vượt trội rõ ràng khi task khó** (CIFAR +0.097 so với FedAvg,
   +0.164 so với Gossip). Proximal term chống drift hiệu quả nhất khi gradient
   bias lớn (Non-IID + task phức tạp).

3. **Gossip nhanh nhất về hội tụ ban đầu trên MNIST** (round 8) nhưng variance
   cao hơn ở cuối run. Phù hợp khi cần kết quả nhanh với task đơn giản.

4. **FedAvg underperform so với kỳ vọng lý thuyết** — trên Non-IID thực tế,
   weighted mean theo sample count không đủ chống drift. FedAvg thậm chí kém
   Gossip trên MNIST về F1 cuối (0.9542 vs 0.9643).

5. **Variance là thước đo phân biệt rõ nhất** giữa 3 thuật toán trên CIFAR:
   FedProx (0.047) << Gossip (0.111) < FedAvg (0.128). Cho thấy proximal term
   quan trọng hơn weighted aggregation trong việc duy trì sự đồng nhất giữa
   các client khi dữ liệu heterogeneous.

6. **Chi phí tính toán:** FedProx chậm nhất (~380s/round) do proximal term ở cả
   2 bước. Gossip nhanh nhất (~229s/round). FedAvg nằm giữa nhưng không nhất
   quán (364s MNIST vs 207s CIFAR — phụ thuộc vào bài toán).

---

## So sánh A vs E

Cả 2 EXP A và E đều dùng alpha=0.1 trên D5 cho điểm chung. EXP A cố định
FedProx với mu_local=0.0 (chỉ proximal ở aggregate), EXP E dùng FedProx với
mu_local=0.1 (proximal cả local train). So sánh:

| Config | MNIST F1 | CIFAR F1 |
|--------|----------|----------|
| EXP A alpha=0.1 (FedProx, mu_local=0) | 0.9507 | 0.5818 |
| EXP E FedProx (mu_local=0.1) | 0.9556 | 0.6666 |
| Chênh lệch | +0.005 | +0.085 |

FedProx với proximal cả local train cải thiện đáng kể trên CIFAR (+8.5%) nhưng
ít hơn trên MNIST (+0.5%). Điều này gợi ý rằng mu_local có lợi chủ yếu khi task
khó và gradient drift mạnh.

---

*File được tạo tự động từ kết quả thí nghiệm. Ngày: 14/11/2026.*

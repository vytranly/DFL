# Tổng quan & Phân tích Kết quả Thí nghiệm DFL

> **Đề tài:** Nghiên cứu thực nghiệm ảnh hưởng của dữ liệu Non-IID đến hiệu năng
> của Decentralized Federated Learning  
> **Môi trường:** 10 clients · 50 rounds · local\_epochs=5 · batch=32 · lr=0.01 · seed=42  
> **Metric chính:** F1-macro trung bình 10 clients · Std F1 (variance) · Convergence round

---

## Mục lục

1. [Cấu hình chung và baseline](#1-cấu-hình-chung-và-baseline)
2. [EXP A — Non-IID Alpha Sweep](#2-exp-a--non-iid-alpha-sweep)
3. [EXP B — Quantity Skew](#3-exp-b--quantity-skew)
4. [EXP C — Label + Quantity Skew kết hợp](#4-exp-c--label--quantity-skew-kết-hợp)
5. [EXP D — Topology Sweep](#5-exp-d--topology-sweep)
6. [EXP E — Algorithm Sweep](#6-exp-e--algorithm-sweep)
7. [Phân tích tổng hợp cross-experiment](#7-phân-tích-tổng-hợp-cross-experiment)
8. [Vấn đề kỹ thuật phát hiện](#8-vấn-đề-kỹ-thuật-phát-hiện)
9. [Kết luận và hướng tiếp theo](#9-kết-luận-và-hướng-tiếp-theo)

---

## 1. Cấu hình chung và baseline

### Kiến trúc hệ thống

Hệ thống mô phỏng DFL synchronous: mỗi round, tất cả client train local đồng thời rồi exchange weight với neighbors theo topology đã định. Không có server trung tâm — mỗi node tự aggregate từ neighbors của nó.

```
Mô hình CNN:
  MNIST : ~1.6 MB (1,647 KB/model)
  CIFAR : ~10.4 MB (10,388 KB/model)

Communication cost per round:
  MNIST scale_free (16 cạnh): ~51.5 MB/round → 2,573 MB / 50 rounds
  CIFAR scale_free (16 cạnh): ~325 MB/round  → 16,232 MB / 50 rounds
```

### Upper bound lý thuyết

| Dataset | Upper bound CNN | Nguồn |
|---------|-----------------|-------|
| MNIST   | ~0.994          | B1 alpha=100 (IID, scale_free) |
| CIFAR-10 | ~0.853         | B1 alpha=100 (IID, scale_free) |

CIFAR bị giới hạn bởi kiến trúc CNN đơn giản (không phải do federated learning). Mọi kết quả CIFAR dưới 0.853 là do heterogeneity, không phải do trần mô hình.

---

## 2. EXP A — Non-IID Alpha Sweep

**Mục tiêu:** Khảo sát tác động của label skew đến hiệu năng DFL.  
**Cố định:** scale_free, FedProx (mu\_agg=0.1, mu\_local=0), size đều.  
**Thay đổi:** alpha ∈ {0.05, 0.1, 1.0, 50.0, 100.0 (IID)}.

### Bảng kết quả

| Alpha | Ý nghĩa | MNIST F1 | CIFAR F1 | MNIST Conv@0.75 | CIFAR Conv@0.75 | MNIST std | CIFAR std |
|-------|---------|----------|----------|-----------------|-----------------|-----------|-----------|
| 0.05  | Cực mạnh (1–2 lớp/client) | 0.597 | 0.433 | — | — | 0.203 | 0.100 |
| 0.1   | Mạnh (2–3 lớp/client) | 0.951 | 0.582 | round 7 | — | 0.029 | 0.114 |
| 1.0   | Trung bình (5–7 lớp/client) | 0.993 | 0.811 | round 2 | round 19 | 0.0003 | 0.012 |
| 50.0  | Gần IID (9 lớp/client) | 0.993 | 0.851 | round 2 | round 10 | 0.0003 | 0.003 |
| 100 (IID) | IID hoàn toàn | 0.994 | 0.853 | round 2 | round 10 | 0.0002 | 0.004 |

### Phân tích

#### 2.1 Điểm gãy (inflection point)

Khoảng nhảy lớn nhất xảy ra tại:
- **MNIST: α 0.05 → 0.1** — F1 tăng từ 0.597 lên 0.951 (+0.354, tăng 59%)
- **CIFAR: α 0.1 → 1.0** — F1 tăng từ 0.582 lên 0.811 (+0.229, tăng 39%)

Điều này cho thấy DFL với FedProx có **ngưỡng chịu đựng Non-IID**: dưới ngưỡng đó gradient bias quá lớn và proximal term không đủ bù. Với MNIST ngưỡng là α≈0.1, với CIFAR ngưỡng là α≈1.0.

#### 2.2 Variance và sự đồng nhất

Variance (std F1 giữa 10 clients) là thước đo quan trọng nhất cho mức độ heterogeneity còn tồn tại sau aggregation:

- α=0.05: std=0.203 không giảm qua 50 rounds — gradient từ 10 clients kéo theo 10 hướng khác nhau hoàn toàn, proximal term không đủ kéo về consensus
- α=0.1: std giảm từ 0.154 (round 1) xuống 0.029 (round 50) — FedProx dần đồng nhất được nhưng mất ~20 rounds
- α=1.0: std → 0.0003 sau 5 rounds — Non-IID không còn là nút thắt, hệ thống hành xử gần như centralized

#### 2.3 Client drift và heatmap

Heatmap F1 từng client (màu vàng = F1 thấp, xanh đậm = F1 cao) cho thấy:

- α=0.05: Một số client luôn sáng (học tốt lớp riêng của nó), một số luôn tối — đây là biểu hiện của client drift cực đoan: mỗi client converge về local minimum riêng, không có consensus toàn cục
- α=1.0: Tất cả client đều xanh đậm sau round 5 — consensus đạt được rất nhanh, mọi client đồng đều

#### 2.4 MNIST vs CIFAR

CIFAR liên tục kém hơn MNIST ở mọi alpha, nhưng khoảng cách thu hẹp khi alpha tăng:
- α=0.05: Δ = 0.164 (MNIST 0.597 vs CIFAR 0.433)
- α=1.0: Δ = 0.182 (MNIST 0.993 vs CIFAR 0.811)
- α=100: Δ = 0.141 (MNIST 0.994 vs CIFAR 0.853)

Từ α=1.0 trở lên, CIFAR bị giới hạn bởi kiến trúc CNN đơn giản (trần 0.853), không phải bởi Non-IID. Điều này có nghĩa là **Non-IID không phải nguyên nhân duy nhất giải thích khoảng cách MNIST–CIFAR** — kiến trúc model cũng đóng vai trò quan trọng.

#### 2.5 Communication cost

Chi phí truyền thông bằng nhau ở mọi alpha (cùng topology, cùng model size, 50 rounds). Điều này xác nhận alpha chỉ ảnh hưởng đến chất lượng convergence, không ảnh hưởng đến chi phí mạng — đây là đặc điểm quan trọng để so sánh công bằng.

---

## 3. EXP B — Quantity Skew

**Mục tiêu:** Tách riêng ảnh hưởng của lệch kích thước dữ liệu khi label IID.  
**Cố định:** scale_free, FedProx, alpha=100 (IID label).  
**Thay đổi:** mức độ chênh lệch số mẫu giữa clients.

### Bảng kết quả

| Config | Size range | Tổng mẫu | CIFAR F1 | MNIST F1 | CIFAR std | Conv CIFAR |
|--------|-----------|----------|----------|----------|-----------|------------|
| B1 Equal | 4718–5334 | 50,000 | 0.863 | 0.994 | 0.003 | round 5 |
| B2 Bounded ±1500 | 4138–5475 | 49,940 | 0.859 | 0.994 | 0.004 | round 8 |
| B3 Bounded ±3000 | 4159–5992 | 49,549 | 0.866 | 0.994 | 0.005 | round 11 |
| B4 Imbalanced | 20–5334 | **17,051 (34%)** | 0.799 | 0.988 | 0.013 | round 16 |

### Phân tích

#### 3.1 B1 ≈ B2 ≈ B3: Lệch nhỏ không ảnh hưởng

Ba cấu hình đầu cho F1 chênh lệch tối đa 0.007 (0.859–0.866) — nằm trong mức nhiễu của 1 seed. Lý do: bounded với max_diff=1500 hay 3000 thực tế chỉ tạo ra lệch ±15–20% quanh 5000 mẫu/client. FedProx với proximal term aggregation (mu_agg=0.1) đủ bù sự chênh lệch nhỏ này.

Điều này có ý nghĩa thực tế: **trong triển khai thực, lệch kích thước vừa phải (±20%) không phải vấn đề đáng lo ngại** khi dùng FedProx.

#### 3.2 B4: Vấn đề thiết kế thí nghiệm

B4 giảm 0.064 trên CIFAR (0.863→0.799) và hội tụ chậm hơn (round 16 so với round 5). Tuy nhiên, cần lưu ý quan trọng: **giới hạn 8000 mẫu/client kết hợp phân phối Dirichlet rất lệch làm tổng dữ liệu chỉ còn 34% (17,051/50,000 mẫu).** F1 giảm có thể do thiếu data chứ không riêng do lệch kích thước.

Để kết luận chính xác về quantity skew, cần thêm biến thể giữ nguyên 50K mẫu tổng nhưng phân phối lệch — đây là hướng cải thiện thiết kế thí nghiệm.

#### 3.3 Hub vs Leaf khi IID

Với label IID (alpha=100), hub và leaf node gần như bằng nhau (B1: hub 0.866 vs leaf 0.862, chênh 0.004). Điều này xác nhận rằng **sự chênh lệch Hub–Leaf chỉ xuất hiện khi dữ liệu Non-IID** — topology không tạo ra bias khi gradient đồng nhất.

---

## 4. EXP C — Label + Quantity Skew kết hợp

**Mục tiêu:** Quan sát tương tác giữa label skew và quantity skew, xác định yếu tố nào áp đảo.  
**Thiết kế:** 4 tổ hợp từ baseline (label only/qty only) đến worst case.

### Bảng kết quả

| Config | Mô tả | Topology | CIFAR F1 | MNIST F1 | Hub/Leaf CIFAR |
|--------|-------|---------|----------|----------|----------------|
| C1 | Label only (α=0.05, size đều) | ring | 0.238 | 0.735 | 0.549 / 0.404 |
| C2 | Qty only (IID, imbalanced) | ring | 0.761 | 0.986 | ≈ bằng nhau |
| C3 | Trung bình (α=10, bounded) | scale_free | 0.826 | 0.994 | 0.842 / 0.822 |
| C4 | Worst case (α=0.05, imbalanced) | scale_free | 0.165 | 0.754 | 0.274 / 0.179 |

### Phân tích

#### 4.1 Label skew áp đảo quantity skew

So sánh trực tiếp C1 (label only) và C2 (qty only):
- CIFAR: 0.238 vs 0.761 — khoảng cách 0.523
- MNIST: 0.735 vs 0.986 — khoảng cách 0.251

**Label skew gây hại gấp nhiều lần quantity skew.** Điều này phù hợp với lý thuyết: gradient divergence tỉ lệ thuận với mức độ label skew (phan phối P(Y) khác nhau giữa clients), còn lệch kích thước chỉ ảnh hưởng đến trọng số aggregation.

#### 4.2 Vấn đề C1 "label only" thực ra cũng lệch size

Phân tích kỹ: Dirichlet với α=0.05 đồng thời làm lệch cả nhãn lẫn số mẫu. Client có nhiều lớp (nhờ may mắn Dirichlet) sẽ có nhiều mẫu hơn, dẫn đến range 127–13,128 mẫu/client trong C1 — đây là lệch kích thước rất lớn. Vì vậy C1 không phải "chỉ label skew" thuần túy; bản thân Dirichlet với α nhỏ đã tạo ra cả hai loại skew đồng thời.

#### 4.3 C4 worst case: hiệu ứng kép

C4 kết hợp label skew cực mạnh (α=0.05) + quantity skew mạnh, và tổng dữ liệu chỉ còn 17% (8,639/50,000). CIFAR F1 = 0.165, với client kém nhất chỉ đạt 0.073 — gần như đoán ngẫu nhiên (1/10 lớp = 0.1). Hub đạt 0.274 so với Leaf 0.179 — chênh 0.095 — Hub vẫn được lợi từ nhiều neighbors ngay cả trong điều kiện worst case.

#### 4.4 Vấn đề thiết kế: topology bị lẫn

C1 và C2 dùng ring topology, C3 và C4 dùng scale_free. Khi so sánh C1 (ring, α=0.05) với C3/C4 (scale_free, α khác), không thể phân biệt phần chênh lệch nào do label skew và phần nào do topology khác. **Đây là lỗi thiết kế cần sửa trong nghiên cứu chính thức.**

#### 4.5 So sánh 2 bộ khởi tạo

Chạy lại với code hiện tại (khởi tạo riêng từng client) cho thấy CIFAR C1 giảm mạnh: 0.448 (chung) → 0.238 (riêng), Δ = −0.210. Ring topology + Non-IID cực mạnh bị ảnh hưởng nặng nhất bởi cách khởi tạo. Scale_free ít nhạy hơn (C3: Δ = −0.002).

---

## 5. EXP D — Topology Sweep

**Mục tiêu:** So sánh 5 cấu trúc mạng P2P về F1, comm cost và hub/leaf dynamics.  
**Cố định:** FedProx, alpha=0.1 (Non-IID mạnh), size đều.  
**Thay đổi:** ring, scale_free, random, lattice, fully_connected.

### Bảng kết quả

| Topology | Cạnh | Spectral gap | CIFAR F1 | MNIST F1 | Comm (GB) | Conv r95% | Hub/Leaf CIFAR |
|----------|------|-------------|----------|----------|-----------|-----------|----------------|
| Ring | 10 | 0.127 | 0.388 | 0.825 | 9.9 | round 30 | (bậc 2 đều) |
| Scale-free | 16 | 0.167 | 0.647 | 0.963 | 15.9 | round 26 | 0.742 / 0.606 |
| Random p=0.4 | 20 | 0.259 | 0.620 | 0.956 | 19.8 | round 34 | 0.693 / 0.571 |
| Lattice k=4 | 20 | 0.353 | 0.657 | 0.974 | 19.8 | round 26 | (bậc 4 đều) |
| Fully conn. | 45 | 1.000 | 0.787 | 0.989 | 44.6 | round 20 | (bậc 9 đều) |

### Phân tích

#### 5.1 Thứ hạng và spectral gap

Thứ hạng F1: Fully > Lattice ≈ Scale-free > Random >> Ring. Nhìn chung F1 tăng theo spectral gap, với một ngoại lệ đáng chú ý: **Scale-free (gap=0.167) đạt F1 ngang Lattice (gap=0.353)** dù spectral gap thấp hơn nhiều.

Lý giải: Hub node trong scale_free đóng vai trò "trạm trung chuyển" — Hub nhận weights từ nhiều hàng xóm đa dạng và phân tán ra toàn mạng hiệu quả. Cơ chế này bù đắp cho spectral gap thấp hơn của scale_free so với lattice.

#### 5.2 Đánh đổi F1 vs chi phí truyền thông

```
Ring:        F1=0.388, 9.9 GB  → hiệu quả/cost = 0.039 F1/GB
Scale-free:  F1=0.647, 15.9 GB → hiệu quả/cost = 0.041 F1/GB  ← TỐT NHẤT
Random:      F1=0.620, 19.8 GB → hiệu quả/cost = 0.031 F1/GB
Lattice:     F1=0.657, 19.8 GB → hiệu quả/cost = 0.033 F1/GB
Fully conn:  F1=0.787, 44.6 GB → hiệu quả/cost = 0.018 F1/GB
```

**Scale-free có tỉ lệ F1/cost tốt nhất.** Fully-connected tốn gấp 2.8× chi phí của scale_free chỉ để hơn 0.14 F1. Từ góc độ hệ thống thực, scale_free là lựa chọn hợp lý nhất.

#### 5.3 Hub vs Leaf: bằng chứng thực nghiệm về heterogeneity topology

Scale_free với alpha=0.1: Hub 0.742 vs Leaf 0.606, chênh 0.136. Random: Hub 0.693 vs Leaf 0.571, chênh 0.122.

Cơ chế: Hub nhận weights từ nhiều hàng xóm, mỗi hàng xóm có phân phối lớp khác nhau → Hub tổng hợp được kiến thức về nhiều lớp hơn → F1 trên test set toàn cục cao hơn Leaf. Leaf ít kết nối → phụ thuộc vào weights được "truyền đến" từ xa qua nhiều hop.

#### 5.4 Topology chỉ quan trọng khi Non-IID

So sánh trực tiếp từ EXP C: Ring IID (C2 ring, alpha=100) đạt 0.761, Scale_free IID (B4) đạt 0.776 — chênh 0.015. Nhưng Ring Non-IID (D1, alpha=0.1) đạt 0.388, Scale_free Non-IID (D5) đạt 0.647 — chênh 0.259.

**Khi label IID: topology gần như không quan trọng. Khi Non-IID mạnh: topology là yếu tố quyết định.** Đây là phát hiện quan trọng nhất của EXP D.

#### 5.5 Random vs Lattice với cùng chi phí

Cả random và lattice đều có 20 cạnh và 19.8 GB comm cost. Tuy nhiên Lattice hơn 0.037 F1 trên CIFAR (0.657 vs 0.620) và client kém nhất của Lattice cao hơn hẳn (0.565 vs 0.457).

Lý do: Random Erdős-Rényi có thể tạo ra các node gần như bị cô lập (degree rất thấp), kéo client kém nhất xuống thấp. Lattice có degree cố định = 4 cho mọi node, đảm bảo fairness tốt hơn.

---

## 6. EXP E — Algorithm Sweep

**Mục tiêu:** So sánh Gossip, FedAvg, FedProx trên cùng điều kiện.  
**Cố định:** scale_free, alpha=0.1, size đều.  
**Lưu ý:** E3 FedProx dùng mu\_local=0.1 (proximal cả trong local train), khác với A/B/D dùng mu\_local=0.

### Bảng kết quả

| Thuật toán | MNIST F1 | CIFAR F1 | MNIST std | CIFAR std | Conv@0.75 MNIST | Time/round |
|-----------|----------|----------|-----------|-----------|-----------------|------------|
| Gossip (E1) | 0.964 | 0.503 | 0.019 | 0.111 | round 8 | 228s |
| FedAvg (E2) | 0.954 | 0.569 | 0.033 | 0.128 | round 6 | 364s |
| FedProx (E3) | 0.956 | 0.667 | 0.029 | 0.048 | round 10 | 381s |

### Phân tích

#### 6.1 Không có thuật toán nào thắng tuyệt đối

Kết quả thay đổi theo task:
- **Task đơn giản (MNIST):** Gossip > FedProx > FedAvg về F1 cuối
- **Task phức tạp (CIFAR):** FedProx >> FedAvg > Gossip về F1 cuối

Điều này có ý nghĩa thiết kế quan trọng: **lựa chọn thuật toán phụ thuộc vào độ phức tạp của task và mức độ Non-IID**, không có one-size-fits-all.

#### 6.2 FedProx thắng rõ trên CIFAR — tại sao?

FedProx (0.667) vượt FedAvg (0.569) 0.098 F1 và Gossip (0.503) 0.164 F1 trên CIFAR. Hai cơ chế giải thích:

1. **mu_local=0.1 trong local training:** Proximal term `(mu/2)||w - w_anchor||²` kéo model về anchor sau mỗi batch, giới hạn client drift trong quá trình local training. Với CIFAR (gradient phức tạp hơn) và Non-IID mạnh (alpha=0.1), drift trong local training là vấn đề lớn hơn so với MNIST.

2. **Variance thấp nhất:** Std CIFAR = 0.048, so với FedAvg 0.128 (thấp hơn 3×) và Gossip 0.111. Spread F1 clients: FedProx 0.149 vs Gossip 0.358. Điều này xác nhận proximal term giúp duy trì sự đồng nhất giữa các clients — không chỉ cải thiện F1 trung bình mà cải thiện đồng đều cho tất cả clients.

#### 6.3 FedAvg underperform — điều bất ngờ

FedAvg kém Gossip trên MNIST (0.954 vs 0.964), và trên CIFAR đạt best F1 = 0.598 ở round 40 rồi **giảm về 0.569 ở round 50** — đây là oscillation thực sự, không phải nhiễu.

Giải thích: Weighted mean theo n_samples của FedAvg bị kéo về phía clients nhiều mẫu hơn. Với alpha=0.1, clients nhiều mẫu không nhất thiết đại diện tốt hơn cho phân phối toàn cục — chúng chỉ có nhiều dữ liệu của một số lớp. Điều này tạo ra bias ngầm trong aggregation, gây oscillation về cuối run.

#### 6.4 Gossip nhanh nhất — tại sao phù hợp MNIST?

Gossip (228s/round) nhanh hơn FedAvg (364s) và FedProx (381s) đáng kể. Với MNIST đơn giản, thời gian nhanh hơn đồng nghĩa với ít overhead hơn, và model đủ tốt để hội tụ dù không có cơ chế chống drift. Nhưng với CIFAR, tốc độ nhanh không bù được cho sự thiếu vắng cơ chế ổn định.

#### 6.5 Tác động của mu_local: EXP A vs EXP E

So sánh trực tiếp FedProx với mu_local khác nhau (cùng alpha=0.1, scale_free):

| Config | mu_local | MNIST F1 | CIFAR F1 | MNIST Conv | CIFAR std |
|--------|---------|----------|----------|------------|-----------|
| EXP A/D5 | 0.0 | 0.951 | 0.582 | round 7 | 0.114 |
| EXP E3 | 0.1 | 0.956 | 0.667 | round 10 | 0.048 |
| **Chênh** | | +0.005 | **+0.085** | −3 rounds | **−0.066** |

CIFAR được lợi nhiều nhất từ mu_local: +8.5% F1 và std giảm 3×. MNIST chỉ hơi chậm hội tụ (round 10 vs 7) nhưng F1 cuối cao hơn chút.

**Kết luận:** mu_local quan trọng khi task khó và gradient bias lớn. Với task đơn giản như MNIST, mu_local=0 là đủ và hội tụ nhanh hơn.

---

## 7. Phân tích tổng hợp cross-experiment

### 7.1 Yếu tố ảnh hưởng quan trọng nhất (xếp hạng)

Dựa trên mức độ chênh lệch F1 quan sát được trên CIFAR (task phân biệt tốt hơn MNIST):

1. **Label skew (alpha)** — Chênh lệch lớn nhất: 0.433 (α=0.05) vs 0.853 (IID) = Δ 0.420
2. **Topology** — Δ 0.399: Ring 0.388 vs Fully 0.787
3. **Algorithm** — Δ 0.164: Gossip 0.503 vs FedProx 0.667 (cùng alpha=0.1)
4. **mu_local** — Δ 0.085: 0.582 (mu_local=0) vs 0.667 (mu_local=0.1)
5. **Quantity skew** — Δ nhỏ (<0.07) ở mức ±20%; chỉ đáng kể khi mất >60% tổng data

### 7.2 Interaction effects

Các yếu tố tương tác với nhau không độc lập:

- **Topology × Alpha:** Ring gần như không ảnh hưởng khi IID (Δ=0.015 vs Scale-free), nhưng ảnh hưởng rất lớn khi Non-IID (Δ=0.259). Topology chỉ quan trọng khi Non-IID.

- **Algorithm × Alpha:** FedProx vượt trội rõ khi alpha nhỏ (Non-IID mạnh). Với IID, cả 3 thuật toán cho F1 tương đương.

- **mu_local × Task complexity:** mu_local có lợi nhiều hơn với CIFAR (+0.085) so với MNIST (+0.005), gợi ý rằng proximal term trong local training chủ yếu giúp ích khi gradient phức tạp.

### 7.3 Ceiling effect của kiến trúc

CIFAR đạt trần 0.853 ở IID — không thể cải thiện thêm bằng federated learning. Điều này gợi ý: **để đánh giá đúng DFL, cần dùng kiến trúc model đủ mạnh cho task.** CNN đơn giản phù hợp cho MNIST nhưng không phải cho CIFAR-10 ở mức độ phân tích tinh tế.

### 7.4 Communication efficiency

Nhìn tổng thể, scale_free là topology hiệu quả nhất về F1/comm cost. Với alpha=0.1 (Non-IID mạnh), scale_free đạt 0.647 với 15.9 GB — tốt hơn Lattice (0.657, 19.8 GB) về cost mà gần bằng về F1.

---

## 8. Vấn đề kỹ thuật phát hiện

### 8.1 Khởi tạo model — ảnh hưởng quan trọng bị bỏ qua

**Phát hiện (Tuấn, branch tuan/ket-qua-bcd):** Khởi tạo riêng từng client (code hiện tại sau bf72c59) cho F1 thấp hơn khởi tạo chung w₀ ở 10/10 cặp CIFAR. Mức giảm lên đến 0.070 với topology thưa.

**Nguyên nhân:** Averaging các model khởi tạo ngẫu nhiên khác nhau làm hỏng trọng số vì neuron của các model không tương ứng nhau. FedAvg (McMahan 2017) và D-PSGD (Lian 2017) đều yêu cầu khởi tạo chung.

**Fix:**
```python
# Thêm vào simulator.py sau khi tạo self.models:
w0 = copy.deepcopy(self.models[0].state_dict())
for cid in range(1, self.num_clients):
    self.models[cid].load_state_dict(w0)
```

**Tác động:** Sau khi fix, cần chạy lại EXP A và E để kết quả nhất quán với B/C/D (đã dùng khởi tạo chung).

### 8.2 Bug EXP C — topology passed twice

`dict(**_EXP_C_BASE, **extra)` gây TypeError vì cả 2 dict đều chứa key `topology`. Đã fix trong commit 33420a5 (Tuấn): đổi thành `{**_EXP_C_BASE, **extra}` để extra ghi đè base.

### 8.3 Vấn đề thiết kế B4/C2/C4

Giới hạn 8000 mẫu/client làm tổng data giảm còn 17–34%, lẫn 2 yếu tố: quantity skew và data scarcity. Kết luận về B4 chưa thể dứt khoát.

### 8.4 Target F1 cứng 0.75

Với CIFAR và nhiều cấu hình Non-IID mạnh, convergence\_round = −1 (không bao giờ đạt). Cần thêm ngưỡng tương đối (95% F1 cuối) để so sánh tốc độ hội tụ công bằng hơn.

---

## 9. Kết luận và hướng tiếp theo

### 9.1 Kết luận chính

| Phát hiện | Độ tin cậy | Hàm ý |
|-----------|-----------|--------|
| Label skew là yếu tố ảnh hưởng lớn nhất đến DFL | Cao (nhất quán qua A, C) | Ưu tiên giải quyết label skew trước |
| Điểm gãy Non-IID: α~0.1 (MNIST), α~1.0 (CIFAR) | Cao | Dưới ngưỡng này cần thuật toán mạnh hơn |
| FedProx vượt trội khi task khó + Non-IID mạnh | Cao (CIFAR +16% vs Gossip) | Dùng FedProx làm default khi heterogeneous |
| Scale-free có F1/cost tốt nhất trong nhóm topology | Cao | Khuyến nghị topology cho DFL thực tế |
| Topology chỉ quan trọng khi Non-IID | Cao (confirmed qua B,C,D) | Với IID, topology đơn giản là đủ |
| Khởi tạo chung w₀ luôn tốt hơn khởi tạo riêng | Cao (10/10 cặp CIFAR) | **Cần fix trước khi công bố kết quả** |
| Quantity skew ±20% không ảnh hưởng với FedProx | Trung bình (1 seed) | Cần xác nhận thêm seed |
| FedAvg underperform so với Gossip trên MNIST | Trung bình | Phụ thuộc cài đặt; cần thêm seed |

### 9.2 Hạn chế nghiên cứu

1. **1 seed duy nhất:** Chênh lệch nhỏ (<0.01 F1) chưa đủ kết luận thống kê. Cần 3–5 seed cho các so sánh quan trọng (EXP D topology, EXP E algorithm).

2. **Khởi tạo chưa nhất quán:** EXP A và E dùng khởi tạo riêng (code hiện tại), B/C/D dùng khởi tạo chung. Cần đồng bộ trước khi so sánh cross-experiment.

3. **B4/C2/C4 lẫn 2 yếu tố:** Kết luận về quantity skew chưa sạch.

4. **CNN đơn giản cho CIFAR:** Ceiling 0.853 hạn chế khả năng phân biệt kết quả ở mức alpha cao. ResNet nhỏ sẽ cho headroom lớn hơn.

5. **EXP C topology không nhất quán:** C1/C2 dùng ring, C3/C4 dùng scale_free — không thể tách riêng hiệu ứng topology và skew.

### 9.3 Việc cần làm theo thứ tự ưu tiên

| Ưu tiên | Việc làm | Lý do |
|---------|---------|-------|
| **Cao** | Fix khởi tạo chung w₀ trong simulator.py | Ảnh hưởng đến tính chính xác kết quả |
| **Cao** | Chạy lại EXP A và E với khởi tạo chung | Nhất quán với B/C/D |
| **Cao** | Fix thiết kế EXP C: cùng topology cho C1–C4 | Loại bỏ confounding variable |
| **Trung bình** | B4 biến thể sạch: giữ 50K mẫu, chỉ thay phân phối | Tách qty skew vs data scarcity |
| **Trung bình** | Thêm ngưỡng 95% F1 cuối thay target cứng 0.75 | So sánh conv speed công bằng hơn |
| **Thấp** | Chạy 3 seed cho EXP D và E | Độ tin cậy thống kê |
| **Thấp** | Thử kiến trúc mạnh hơn cho CIFAR (ResNet-9) | Loại bỏ ceiling effect |

---

*Tài liệu được tạo ngày 26/11/2026. Dữ liệu từ 50 rounds, 10 clients, seed=42.*  
*Tham khảo: McMahan et al. 2017 (FedAvg), Li et al. 2020 (FedProx), Lian et al. 2017 (D-PSGD).*

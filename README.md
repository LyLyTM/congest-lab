# congest-lab

Mô phỏng chính xác quy mô nhỏ cơ chế **broadcast tối ưu toàn cục trong
mô hình CONGEST** của Emdin, Guerraoui & Paramonov, *Universally Optimal
CONGEST Broadcast* ([arXiv:2612.30928v1](https://arxiv.org/abs/2612.30928v1),
nộp 18/12/2026). Đã đọc abstract + toàn văn HTML Mục 1–3 và Phụ lục B–C:
nguồn giữ k gói, mỗi vòng mỗi cạnh chở tối đa một gói mỗi chiều, nút
không biết topology; thuật toán ngẫu nhiên của bài báo xong trong
O(OPT·log³n) vòng với xác suất cao trên mọi đồ thị (Định lý 1.1, khép
lại câu hỏi của Ghaffari 2015), qua đoán mũ tham số τ của Emdin et al.,
phân cấp lồng nhau tô đỏ/xanh, và pseudoflow thư giãn luồng đường ngắn
ít tắc nghẽn giải bằng mirror-prox với regularizer Sherman. Khẳng định
tiệm cận và chứng minh Lean là của tác giả, **chưa tự tái lập** ở đây —
lab kiểm chứng cơ chế bằng số học chính xác trên đồ thị nhỏ (thư viện
chuẩn thuần, không lấy mẫu: mọi xác suất là `Fraction` liệt kê trọn vẹn
mọi cách tô màu, mọi tối ưu được chứng nhận bằng vét cạn/max-flow/LP
hữu tỉ).

Ba oracle chính xác: **OPT** bằng BFS trên trạng thái kiến thức chung
(bitmask gói từng nút, quy tắc trội "không để cạnh rỗi khi gửi được gói
mới" đối chiếu brute-force không cắt tỉa); **τ** đúng định nghĩa Phụ
lục B — T nhỏ nhất sao cho mọi nút v có lát cắt tối thiểu C_T(s,v) ≥ k
trong đồ thị mở rộng thời gian G[T], tính bằng max-flow nguyên; và
**pseudoflow** F(x) = def(x) + vol(x)/(8H) − inj(x)/2 (Mục 3.3) cực
tiểu hoá chính xác bằng simplex hữu tỉ (Bland, hai pha). Giới hạn khai
báo rõ: BFS OPT nổ trạng thái khi k ≥ 6 trên đồ thị dày (K8 k=6, Q3
k=6, lưới 3×3 k=6 đều quá 20 giây) nên bảng họ đồ thị dùng k ≤ 4, k=6
chỉ ở họ thưa đã đo; τ bằng max-flow rẻ hơn nhiều và chạy tới k lớn.

## Phát hiện chính (số chính xác, quy mô nhỏ)

- **τ gần như bằng OPT, không chỉ sai khác hằng số**: OPT = τ trên
  **728/728** đồ thị liên thông có nhãn n=5 ở cả k=2, 3, 4, và trên mọi
  họ đồ thị đo được (path/cycle/K8/star/lưới 3×3/Q3/barbell/K4,4/
  Petersen, k=2–4). Bài báo chỉ cần τ = O(OPT); ở quy mô này khe bằng 0
  gần như luôn — τ là tham số "đúng" chứ không phải chặn dưới lỏng.
- **Hai chặn cổ điển yếu đúng như bài báo nói**: max(diam/2, k/μ) thấp
  hơn τ tới **4×** (K5 k=2: chặn 1/2 so τ=2) và 8/3× ở k=3; trong khi
  phương trình (8) max{R, ⌈k/deg(s)⌉} ≤ τ ≤ R+k−1 giữ tuyệt đối trên
  728 đồ thị × k=2,3,4. Pipeline cây BFS R+k−1 đắt hơn τ tới 2× (K6
  k=5: 5 vòng so OPT=τ=2 — ví dụ đồ thị đầy đủ của bài báo).
- **Hồ sơ lát cắt C_T có hình dạng đặc trưng**: K6 nhảy 1→6 tại T=2
  (mọi gói tới cùng lúc qua relay), barbell tăng đúng 1 mỗi vòng (cầu
  chở một gói/vòng), C8 đứng yên 0 tới T=3 rồi tăng 2/vòng. τ là điểm
  hồ sơ chạm k, và độ dốc sau đó cho biết nút thắt là cầu hay khoảng
  cách.
- **Lemma B.1 chặt ở đa số đồ thị**: trên 728 đồ thị n=5 k=3, số đường
  s–v rời cạnh độ dài ≤ τ vượt ⌈k/τ⌉ với slack tệ nhất phân phối
  {0: 530, 1: 197, 2: 1} — không vi phạm, và 73% đồ thị chạm đúng
  bound.
- **Lemma 3.2 tồn tại với biên độ lớn**: tìm kiếm chính xác luôn thấy
  đa tập đường tại τ̂=τ cho mọi họ đo (k=6), và nghiệm tìm được toàn
  là **cạnh đơn** (độ dài 1 so bound 4τ=8–44, tắc nghẽn đúng bằng r
  = 1–3 so bound 4): mỗi cạnh phủ hai đầu mút nên nhu cầu r đường/nút
  thỏa ngay bằng đa đồ thị cạnh. Điều kiện lemma yếu ở quy mô nhỏ —
  phần khó của bài báo là *xây dựng phân tán*, không phải tồn tại.
- **Tô màu đỏ/xanh**: kỳ vọng chính xác trên mọi cách tô cho
  min E[đường đỏ→xanh mỗi nút] = đúng r/4 (chạm bound xác suất 1/4 của
  bài báo), và tỉ lệ nút bị loại kỳ vọng 0,359–0,393 mỗi pha — hằng số
  phân số của phân cấp lồng nhau hiện rõ ngay ở n=8–9.
- **Pseudoflow tối ưu không bao giờ "gian" bằng defect ở quy mô này**:
  trên mọi cách tô màu của lưới 3×3/Q3/C8/K3,3 (k=6, H=4τ), LP tối ưu
  có **defect = 0 tuyệt đối** — pseudoflow tối ưu là luồng thật; tiêm
  không luồng tốn +1/2 mỗi đơn vị nên không bao giờ đáng. F* ≤ −3X/8
  giữ mọi cách tô, tỉ số F*/X tệ nhất −0,492…−0,495, gần giới hạn
  −1/2 của đường ngắn, xa bound comparator −3/8. Ngưỡng độ dài đúng
  tuyệt đối: đường l đáng tiêm iff l < 4H (l=8, H=1 cho F*=0; l=3 cho
  −1/8).
- **Subgradient chậm dần theo H đúng cảnh báo (P2)**: khe tới F* sau
  2000 bước tăng đơn điệu theo H (0,039 tại H=2 → 0,210 tại H=32) —
  động lực cần mirror-prox của bài báo nhìn thấy được ngay trên đường
  thẳng 6 nút.
- **Đoán mũ**: guess đầu max{R, ⌈k/deg(s)⌉} luôn ≤ τ (phương trình
  (8)) nhưng nhân đôi luôn vượt τ ở các họ đo (k=6), tổng guess/τ =
  1,5–2,625 — chi phí đoán mũ thật, không miễn phí, đúng tinh thần
  chuỗi hình học của bài báo.
- **Tree packing**: packing nguyên chạm ⌊μ/2⌋ của Tutte–Nash-Williams
  trên K6 (3 cây), nhưng Q3 chỉ chứa 1 cây rời cạnh (12 cạnh, cây 7
  cạnh) trong khi packing phân số đạt 12/7 — khe nguyên/phân số là
  đếm cạnh thuần tuý. Giới hạn độ sâu ≤2 từ nguồn giết hẳn packing ở
  Q3/lưới/C8 (không cây bao trùm nào nông vậy) trong khi K6 vẫn giữ
  packing phân số 3 — độ sâu, không phải tắc nghẽn, là ràng buộc chịu
  lực ở họ thưa.
- **Lịch trình đường (Lemma 3.1)**: makespan greedy luôn dưới bound
  superround tắc-nghẽn×(độ dài+⌈k/S⌉) (C8 đường BFS: 27 so bound 40),
  nhưng vẫn xa τ=6 vì mỗi đích nhận bản sao riêng — relay dùng chung
  của OPT không nằm trong mô hình đường cố định.
- **Nhiều nguồn**: chia gói 1+1 trên 728 đồ thị n=5 k=2 cho tỉ lệ
  multi/single tệ nhất **3/2** (dưới hệ số 2 bài báo trích), nhưng chia
  gói *làm chậm* trong 72/2912 trường hợp — nguồn thứ hai không phải
  lúc nào cũng giúp.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test, ~22 giây
python3 benchmarks/bench_congest.py     # 15 bảng, ~39 giây
```

## English summary

Exact small-scale laboratory for universally optimal CONGEST broadcast
(arXiv:2612.30928). OPT is computed by BFS over joint packet-knowledge
states (with a dominance rule cross-checked against brute force), tau
exactly as in the paper's Appendix B via max-flow on the time-expanded
graph, and the Section 3.3 pseudoflow objective by rational simplex.
Headline finding: OPT = tau on all 728 connected labelled graphs with
n=5 (k=2,3,4) and on every measured family — tau is essentially exact
at this scale, not merely Theta(OPT). The classical bounds diam/2 and
k/mu fall short of tau by up to 4x, while equation (8) holds
exhaustively. Lemma B.1 is tight on 73% of n=5 graphs; Lemma 3.2 path
multisets exist using only single edges, congestion r=1-3 against
the bound 4. Over all
red/blue colourings the expected removed fraction per phase is
0.36-0.39 and min expected red-blue paths equals r/4 exactly. The
pseudoflow LP optimum always has zero defect (it is a true flow) and
beats the comparator bound -3X/8 with worst ratio about -0.49; the
path-length threshold l < 4H is exact. Subgradient descent's gap grows
monotonically with H, as the paper's kink analysis predicts.
Multi-source splitting is at worst 3/2 of single-source exhaustively
at n=5, k=2, but sometimes hurts.

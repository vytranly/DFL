"""
make_slides_v2.py — PowerPoint kết quả DFL với hình PNG thực tế.
Chạy: python make_slides_v2.py
Output: results/DFL_KetQua_v2.pptx
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import os

# ── Màu ──────────────────────────────────────────────────────────────
NAVY  = RGBColor(0x1A,0x1A,0x2E)
BLUE  = RGBColor(0x00,0x70,0xC0)
TEAL  = RGBColor(0x00,0x82,0x8A)
GREEN = RGBColor(0x00,0xA8,0x6B)
ORNG  = RGBColor(0xE0,0x60,0x00)
WHITE = RGBColor(0xFF,0xFF,0xFF)
LGRAY = RGBColor(0xF0,0xF4,0xFF)
DGRAY = RGBColor(0x44,0x44,0x44)
MGRAY = RGBColor(0x88,0x88,0x88)

W = Inches(13.33)
H = Inches(7.5)

RES  = os.path.join(os.path.dirname(__file__), "results")
BCD  = os.path.join(os.path.dirname(__file__), "ket_qua_bcd")
BCD_CHUNG_C = os.path.join(BCD, "khoi_tao_chung", "cifar")
BCD_CHUNG_M = os.path.join(BCD, "khoi_tao_chung", "mnist")

def p(name, base=RES):
    return os.path.join(base, name)

def bcd_c(name): return os.path.join(BCD_CHUNG_C, name)
def bcd_m(name): return os.path.join(BCD_CHUNG_M, name)

# ── Helpers ───────────────────────────────────────────────────────────
def new_prs():
    prs = Presentation()
    prs.slide_width  = W
    prs.slide_height = H
    return prs

def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])

def bg(sl, color=WHITE):
    f = sl.background.fill
    f.solid(); f.fore_color.rgb = color

def rect(sl, l,t,w,h, fill=None, line=None, lw=Pt(0)):
    s = sl.shapes.add_shape(1,l,t,w,h)
    if fill: s.fill.solid(); s.fill.fore_color.rgb = fill
    else: s.fill.background()
    if line: s.line.color.rgb = line; s.line.width = lw
    else: s.line.fill.background()
    return s

def tx(sl, text, l,t,w,h, sz=Pt(13), bold=False,
       color=NAVY, align=PP_ALIGN.LEFT, italic=False, wrap=True):
    b = sl.shapes.add_textbox(l,t,w,h)
    b.word_wrap = wrap
    tf = b.text_frame; tf.word_wrap = wrap
    p_ = tf.paragraphs[0]; p_.alignment = align
    r = p_.add_run(); r.text = text
    r.font.size=sz; r.font.bold=bold
    r.font.color.rgb=color; r.font.italic=italic
    return b

def add_img(sl, path, l,t,w,h):
    """Insert image if file exists, else draw placeholder."""
    if os.path.exists(path):
        sl.shapes.add_picture(path, l, t, w, h)
    else:
        rect(sl,l,t,w,h, fill=LGRAY, line=MGRAY, lw=Pt(1))
        tx(sl, f"[Fig not found]\n{os.path.basename(path)}",
           l+Inches(0.1),t+h/2-Inches(0.3),w-Inches(0.2),Inches(0.6),
           sz=Pt(9),color=MGRAY,align=PP_ALIGN.CENTER)

def top_bar(sl, label):
    rect(sl, 0,0,W,Inches(0.52), fill=NAVY)
    tx(sl, label, Inches(0.5),Inches(0.08),Inches(12),Pt(20),
       sz=Pt(11),bold=True,color=WHITE)

def title_block(sl, main, sub=None):
    tx(sl, main, Inches(0.5),Inches(0.72),Inches(12.3),Inches(1.0),
       sz=Pt(28),bold=True,color=NAVY)
    if sub:
        tx(sl, sub, Inches(0.5),Inches(1.65),Inches(12.3),Inches(0.38),
           sz=Pt(12),color=MGRAY)

def footer(sl, n, total):
    rect(sl,0,H-Inches(0.33),W,Inches(0.33),fill=LGRAY)
    tx(sl,"DFL — Kết quả Thí nghiệm A–E",
       Inches(0.4),H-Inches(0.3),Inches(7),Inches(0.28),sz=Pt(9),color=MGRAY)
    tx(sl,f"{n} / {total}",
       W-Inches(1.4),H-Inches(0.3),Inches(1.2),Inches(0.28),
       sz=Pt(9),color=MGRAY,align=PP_ALIGN.RIGHT)

def caption(sl, text, l,t,w):
    tx(sl,text,l,t,w,Inches(0.3),sz=Pt(9),color=MGRAY,
       align=PP_ALIGN.CENTER,italic=True)

def note_box(sl, l,t,w,h, text, icon="📌", col=LGRAY, border=BLUE):
    rect(sl,l,t,w,h, fill=col, line=border, lw=Pt(1))
    tx(sl,f"{icon}  {text}",l+Inches(0.1),t+Inches(0.08),
       w-Inches(0.18),h-Inches(0.14),sz=Pt(10.5),color=NAVY,wrap=True)

def bullet_panel(sl, l,t,w,h, title, bullets, tc=BLUE):
    rect(sl,l,t,w,h, fill=WHITE,
         line=RGBColor(0xD8,0xE4,0xF0), lw=Pt(1))
    tx(sl,title,l+Inches(0.14),t+Inches(0.1),w-Inches(0.2),Inches(0.32),
       sz=Pt(11),bold=True,color=tc)
    for i,b in enumerate(bullets):
        tx(sl,f"• {b}",
           l+Inches(0.14),t+Inches(0.46)+i*Inches(0.3),
           w-Inches(0.22),Inches(0.28),sz=Pt(10),color=DGRAY)

def add_table(sl,l,t,w,h,headers,rows,cws=None):
    nr,nc = len(rows)+1,len(headers)
    tbl = sl.shapes.add_table(nr,nc,l,t,w,h).table
    if cws:
        for i,cw in enumerate(cws): tbl.columns[i].width=cw
    for ci,hdr in enumerate(headers):
        c=tbl.cell(0,ci); c.fill.solid(); c.fill.fore_color.rgb=BLUE
        p_=c.text_frame.paragraphs[0]; p_.alignment=PP_ALIGN.CENTER
        r=p_.add_run(); r.text=hdr; r.font.size=Pt(10)
        r.font.bold=True; r.font.color.rgb=WHITE
    for ri,row in enumerate(rows):
        for ci,val in enumerate(row):
            c=tbl.cell(ri+1,ci)
            c.fill.solid()
            c.fill.fore_color.rgb=RGBColor(0xF4,0xF8,0xFF) if ri%2==0 else WHITE
            p_=c.text_frame.paragraphs[0]
            p_.alignment=PP_ALIGN.CENTER if ci>0 else PP_ALIGN.LEFT
            r=p_.add_run(); r.text=str(val)
            r.font.size=Pt(10); r.font.color.rgb=DGRAY

# ════════════════════════════════════════════════════════════════════
prs = new_prs()
TOTAL = 30   # approximate

# ───────────────────────────────────────────────────────────────────
# SLIDE 1: COVER
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl, NAVY); n=1
rect(sl,0,0,Inches(0.14),H,fill=BLUE)
rect(sl,0,H-Inches(0.08),W,Inches(0.08),fill=BLUE)
tx(sl,"ĐỒ ÁN TỐT NGHIỆP · DFL SIMULATION",
   Inches(0.6),Inches(0.9),Inches(12),Inches(0.4),
   sz=Pt(11),bold=True,color=BLUE)
tx(sl,"Kết quả Thí nghiệm",
   Inches(0.6),Inches(1.5),Inches(12),Inches(0.9),
   sz=Pt(42),bold=True,color=WHITE)
tx(sl,"A · B · C · D · E",
   Inches(0.6),Inches(2.4),Inches(10),Inches(0.65),
   sz=Pt(34),bold=True,color=BLUE)
tx(sl,"Decentralized Federated Learning — MNIST & CIFAR-10\n10 clients · 50 rounds · FedProx · Scale-free · seed 42",
   Inches(0.6),Inches(3.25),Inches(11),Inches(0.7),
   sz=Pt(14),color=RGBColor(0xAA,0xBB,0xCC))
exps=[("A","Non-IID\nAlpha Sweep"),("B","Quantity\nSkew"),
      ("C","Label+Qty\nSkew"),("D","Topology\nSweep"),("E","Algorithm\nSweep")]
for i,(e,d) in enumerate(exps):
    xl=Inches(0.6)+i*Inches(2.5)
    rect(sl,xl,Inches(4.3),Inches(2.3),Inches(1.0),
         fill=RGBColor(0x0A,0x2A,0x4A),line=BLUE,lw=Pt(1))
    tx(sl,f"EXP {e}",xl+Inches(0.1),Inches(4.36),Inches(2.1),Inches(0.3),
       sz=Pt(11),bold=True,color=BLUE,align=PP_ALIGN.CENTER)
    tx(sl,d,xl+Inches(0.1),Inches(4.66),Inches(2.1),Inches(0.5),
       sz=Pt(10),color=WHITE,align=PP_ALIGN.CENTER)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 2: EXP A — Thiết kế
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=2
top_bar(sl,"EXP A — Non-IID Alpha Sweep  |  Thiết kế thí nghiệm")
title_block(sl,"Thiết kế EXP A: Alpha Sweep (Label Skew)",
            "Khảo sát mức độ Non-IID label skew ảnh hưởng DFL — cố định topology/algorithm, thay đổi alpha")
# fixed params
rect(sl,Inches(0.4),Inches(2.15),Inches(4.2),Inches(1.95),
     fill=LGRAY,line=BLUE,lw=Pt(1))
tx(sl,"CỐ ĐỊNH",Inches(0.55),Inches(2.22),Inches(2),Inches(0.28),
   sz=Pt(10),bold=True,color=BLUE)
for i,f in enumerate(["Topology: scale_free (Barabási-Albert)",
                       "Algorithm: FedProx (mu_agg=0.1, mu_local=0)",
                       "Size: đều nhau (default)",
                       "10 clients · 50 rounds · 5 local epochs"]):
    tx(sl,f"• {f}",Inches(0.55),Inches(2.52)+i*Inches(0.36),
       Inches(4.0),Inches(0.33),sz=Pt(10.5),color=DGRAY)
# variable
rect(sl,Inches(4.8),Inches(2.15),Inches(4.2),Inches(1.95),
     fill=RGBColor(0xFF,0xF8,0xEC),line=ORNG,lw=Pt(1))
tx(sl,"THAY ĐỔI (alpha)",Inches(4.95),Inches(2.22),Inches(3),Inches(0.28),
   sz=Pt(10),bold=True,color=ORNG)
alphas=[("A1","0.05","Non-IID cực mạnh"),("A2/D5","0.1","Non-IID mạnh"),
        ("A3","1.0","Trung bình"),("A4","50.0","Gần IID"),("B1","100","IID baseline")]
for i,(lbl,val,desc) in enumerate(alphas):
    tx(sl,f"• {lbl}: α={val}  ({desc})",
       Inches(4.95),Inches(2.52)+i*Inches(0.36),
       Inches(4.0),Inches(0.33),sz=Pt(10.5),color=DGRAY)
# alpha meaning visual
tx(sl,"PHÂN PHỐI DỮ LIỆU THEO ALPHA:",
   Inches(0.4),Inches(4.2),Inches(5),Inches(0.28),
   sz=Pt(10),bold=True,color=NAVY)
meanings=[("α=0.05","1–2 lớp\n/client",ORNG),
          ("α=0.1","2–3 lớp\n/client",ORNG),
          ("α=1.0","5–7 lớp\n/client",BLUE),
          ("α=50","~9 lớp\n/client",GREEN),
          ("α=100","10 lớp đều\n(IID)",GREEN)]
for i,(lbl,desc,col) in enumerate(meanings):
    xl=Inches(0.4)+i*Inches(1.78)
    rect(sl,xl,Inches(4.52),Inches(1.65),Inches(1.0),
         fill=col,line=None)
    tx(sl,lbl,xl,Inches(4.52),Inches(1.65),Inches(0.3),
       sz=Pt(10),bold=True,color=WHITE,align=PP_ALIGN.CENTER)
    tx(sl,desc,xl,Inches(4.82),Inches(1.65),Inches(0.65),
       sz=Pt(10),color=WHITE,align=PP_ALIGN.CENTER)
rect(sl,Inches(0.4),Inches(4.5),Inches(8.9),Inches(0.04),fill=WHITE)
# goal box
note_box(sl,Inches(9.2),Inches(2.15),Inches(4.0),Inches(4.1),
         "Mục tiêu:\n• Tìm ngưỡng alpha mà DFL bắt đầu hội tụ\n• Đo tác động của label skew lên F1 và variance\n• So sánh MNIST (đơn giản) vs CIFAR-10 (khó)\n• Xác định IID upper bound của kiến trúc",
         "🎯",col=RGBColor(0xE8,0xF4,0xFF),border=BLUE)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 3: EXP A — F1 curves (combined, cả 2 dataset)
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=3
top_bar(sl,"EXP A — Non-IID Alpha Sweep  |  F1 Curves (Combined)")
title_block(sl,"F1 theo Round — 5 mức alpha (overlay)",
            "Hình từ exp_a_combined · mỗi đường = 1 giá trị alpha · 50 rounds")
# 2 big images side by side
add_img(sl, p("expa_combined_mnist_f1_curves.png"),
        Inches(0.3),Inches(2.1),Inches(6.3),Inches(4.2))
caption(sl,"MNIST — F1 curves theo round (5 alpha)",
        Inches(0.3),Inches(6.35),Inches(6.3))
add_img(sl, p("expa_combined_cifar_f1_curves.png"),
        Inches(6.8),Inches(2.1),Inches(6.3),Inches(4.2))
caption(sl,"CIFAR-10 — F1 curves theo round (5 alpha)",
        Inches(6.8),Inches(6.35),Inches(6.3))
note_box(sl,Inches(0.3),Inches(6.65),Inches(12.7),Inches(0.6),
         "Điểm gãy rõ: α 0.05→0.1 tạo bước nhảy lớn nhất trên MNIST (0.60→0.95). CIFAR vẫn chưa vượt 0.75 ở α=0.1. Từ α=1.0: cả 2 hội tụ nhanh, đường gần sát nhau.",
         "👁",col=LGRAY,border=BLUE)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 4: EXP A — Variance + Final bar
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=4
top_bar(sl,"EXP A — Non-IID Alpha Sweep  |  Variance & Final F1")
title_block(sl,"Variance giữa clients và F1 cuối (round 50)",
            "Variance cao = clients lệch nhau nhiều = Non-IID ảnh hưởng mạnh")
add_img(sl, p("expa_combined_mnist_variance.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"MNIST — Std F1 theo round",Inches(0.3),Inches(4.95),Inches(4.1))
add_img(sl, p("expa_combined_cifar_variance.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR — Std F1 theo round",Inches(4.6),Inches(4.95),Inches(4.1))
add_img(sl, p("expa_combined_mnist_final_bar.png"),
        Inches(9.0),Inches(2.1),Inches(4.0),Inches(2.8))
caption(sl,"Final F1 bar chart (MNIST)",Inches(9.0),Inches(4.95),Inches(4.0))
# observations
bullet_panel(sl,Inches(0.3),Inches(5.2),Inches(8.5),Inches(1.95),
    "Nhận xét Variance:",
    ["α=0.05 MNIST: std=0.203 cuối run, không giảm → clients diverge hoàn toàn",
     "α=0.1: std bắt đầu cao (0.154) rồi giảm dần (0.029) — FedProx dần đồng nhất",
     "α=1.0 trở lên: std → 0 sau 5 rounds — Non-IID không còn là vấn đề",
     "CIFAR std cao hơn MNIST ở mọi alpha (task khó hơn, gradient phức tạp hơn)"])
bullet_panel(sl,Inches(9.0),Inches(5.2),Inches(4.0),Inches(1.95),
    "Final F1 (round 50):",
    ["MNIST: 0.597 → 0.993 (×1.66)",
     "CIFAR: 0.433 → 0.853 (×1.97)",
     "Ceiling CIFAR: 0.853 (kiến trúc)"])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 5: EXP A — Cross-dataset + Heatmap
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=5
top_bar(sl,"EXP A — Non-IID Alpha Sweep  |  Cross-dataset & Heatmap client")
title_block(sl,"So sánh MNIST vs CIFAR-10 — Heatmap F1 từng client",
            "Heatmap: màu đậm = F1 cao · mỗi hàng = 1 round · mỗi cột = 1 client")
add_img(sl, p("expa_cross_f1_curves.png"),
        Inches(0.3),Inches(2.1),Inches(4.3),Inches(2.9))
caption(sl,"F1 curves: MNIST vs CIFAR (5 alpha)",Inches(0.3),Inches(5.05),Inches(4.3))
add_img(sl, p("exp_a1_mnist_heatmap.png"),
        Inches(4.8),Inches(2.1),Inches(3.9),Inches(2.9))
caption(sl,"Heatmap A1 MNIST (α=0.05) — clients lệch nhau lớn",
        Inches(4.8),Inches(5.05),Inches(3.9))
add_img(sl, p("exp_a3_mnist_heatmap.png"),
        Inches(8.9),Inches(2.1),Inches(4.1),Inches(2.9))
caption(sl,"Heatmap A3 MNIST (α=1.0) — clients đồng đều",
        Inches(8.9),Inches(5.05),Inches(4.1))
note_box(sl,Inches(0.3),Inches(5.3),Inches(4.3),Inches(1.9),
         "Cross-dataset:\n• CIFAR khó hơn ở mọi alpha\n• Từ α=1.0: khoảng cách thu hẹp vì CIFAR bị giới hạn bởi kiến trúc CNN\n• α=50 ≈ IID: Δ = 0.002 so với α=100",
         "📊",col=LGRAY,border=TEAL)
note_box(sl,Inches(4.8),Inches(5.3),Inches(8.2),Inches(1.9),
         "Heatmap: α=0.05 cho thấy 1 số client luôn sáng (học tốt class riêng) và 1 số luôn tối → gradient kéo ngược chiều. Với α=1.0: mọi client đều đạt F1 cao và đồng đều sau ~5 rounds.",
         "🔥",col=LGRAY,border=ORNG)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 6: EXP A — Hub/Leaf + Conv speed
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=6
top_bar(sl,"EXP A — Non-IID Alpha Sweep  |  Hub/Leaf & Convergence Speed")
title_block(sl,"Hub Node vs Leaf Node — Tốc độ Hội tụ",
            "Hub: nhiều kết nối hơn → nhận nhiều weights → học nhanh hơn Leaf khi Non-IID")
add_img(sl, p("exp_a1_mnist_hub_leaf.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"Hub vs Leaf: A1 MNIST (α=0.05)",Inches(0.3),Inches(4.95),Inches(4.1))
add_img(sl, p("exp_a3_mnist_hub_leaf.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"Hub vs Leaf: A3 MNIST (α=1.0)",Inches(4.6),Inches(4.95),Inches(4.1))
add_img(sl, p("expa_combined_mnist_conv_trend.png"),
        Inches(9.0),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"Convergence speed (round đạt threshold)",Inches(9.0),Inches(4.95),Inches(4.1))
bullet_panel(sl,Inches(0.3),Inches(5.2),Inches(8.5),Inches(2.0),
    "Hub vs Leaf — kết quả:",
    ["α=0.05: hub và leaf đều thấp (khoảng 0.5–0.6) — Non-IID quá mạnh, cả 2 đều fail",
     "α=0.1: hub bắt đầu tách khỏi leaf — hub học được nhiều class hơn từ neighbors",
     "α=1.0 trở lên: hub ≈ leaf (chênh < 0.01) — IID đủ để mọi node đồng đều",
     "Kết quả xác nhận: hub/leaf chỉ quan trọng khi Non-IID + topology thưa"])
bullet_panel(sl,Inches(9.0),Inches(5.2),Inches(4.1),Inches(2.0),
    "Convergence speed:",
    ["α=0.05: không hội tụ (−1)",
     "α=0.1 MNIST: round 7 @0.75",
     "α=1.0+: round 2 @0.75 (nhanh nhất)"])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 7: EXP B — Thiết kế + F1 curves
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=7
top_bar(sl,"EXP B — Quantity Skew  |  Thiết kế & F1 Curves")
title_block(sl,"EXP B: Quantity Skew — Label IID, thay đổi phân phối kích thước",
            "Alpha=100 (IID) · scale_free · FedProx · 4 mức độ lệch size")
# design table
add_table(sl,Inches(0.3),Inches(2.1),Inches(5.5),Inches(1.85),
    ["Sub-exp","Cấu hình","Size range","Tổng mẫu"],
    [["B1","Equal","4718–5334","50,000"],
     ["B2","Bounded ±1500","4138–5475","49,940"],
     ["B3","Bounded ±3000","4159–5992","49,549"],
     ["B4","Imbalanced","20–5334","17,051 (34%) ⚠"]],
    cws=[Inches(0.7),Inches(1.4),Inches(1.5),Inches(1.6)])
add_img(sl, bcd_m("expb_combined_mnist_f1_curves.png"),
        Inches(0.3),Inches(4.1),Inches(5.8),Inches(2.95))
caption(sl,"MNIST — F1 curves B1–B4 (overlay)",Inches(0.3),Inches(7.1),Inches(5.8))
add_img(sl, bcd_c("expb_combined_cifar_f1_curves.png"),
        Inches(6.4),Inches(2.1),Inches(6.6),Inches(5.0))
caption(sl,"CIFAR-10 — F1 curves B1–B4 (overlay)",Inches(6.4),Inches(7.1),Inches(6.6))
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 8: EXP B — Final bar + Variance
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=8
top_bar(sl,"EXP B — Quantity Skew  |  Final F1 & Variance")
title_block(sl,"So sánh Final F1 và Variance: B1–B4",
            "B1≈B2≈B3: lệch nhỏ không ảnh hưởng · B4: lẫn với thiếu data")
add_img(sl, bcd_c("expb_combined_cifar_final_bar.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR Final F1 bar: B1–B4",Inches(0.3),Inches(4.95),Inches(4.1))
add_img(sl, bcd_c("expb_combined_cifar_variance.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR Variance (std F1): B1–B4",Inches(4.6),Inches(4.95),Inches(4.1))
add_img(sl, bcd_c("expb_combined_cifar_hub_leaf_trend.png"),
        Inches(9.0),Inches(2.1),Inches(4.0),Inches(2.8))
caption(sl,"CIFAR Hub vs Leaf trend: B1–B4",Inches(9.0),Inches(4.95),Inches(4.0))
bullet_panel(sl,Inches(0.3),Inches(5.2),Inches(8.5),Inches(2.0),
    "Phát hiện chính:",
    ["B1 ≈ B2 ≈ B3: Δ ≤ 0.007 — bounded ±15–20% quá nhỏ để thấy ảnh hưởng",
     "B4 giảm 0.064 trên CIFAR (0.863→0.799) nhưng tổng data chỉ còn 34%",
     "Variance và hub/leaf gần như giống nhau ở B1–B3: nhãn IID cân bằng mọi client",
     "FedProx proximal term đủ bù heterogeneity nhỏ về kích thước"])
note_box(sl,Inches(9.0),Inches(5.2),Inches(4.0),Inches(2.0),
         "⚠ B4 không tách được:\nQty skew vs thiếu data lẫn nhau → kết luận về B4 cần biến thể sạch (giữ 50K mẫu).",
         "⚠",col=RGBColor(0xFF,0xF8,0xEC),border=ORNG)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 9: EXP C — F1 Curves
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=9
top_bar(sl,"EXP C — Label + Quantity Skew  |  F1 Curves")
title_block(sl,"EXP C: Kết hợp Label Skew + Quantity Skew — F1 theo round",
            "C1: label only · C2: qty only · C3: trung bình · C4: worst case")
add_img(sl, bcd_m("expc_combined_mnist_f1_curves.png"),
        Inches(0.3),Inches(2.1),Inches(6.3),Inches(4.2))
caption(sl,"MNIST — F1 curves C1–C4 (overlay)",Inches(0.3),Inches(6.35),Inches(6.3))
add_img(sl, bcd_c("expc_combined_cifar_f1_curves.png"),
        Inches(6.8),Inches(2.1),Inches(6.3),Inches(4.2))
caption(sl,"CIFAR-10 — F1 curves C1–C4 (overlay)",Inches(6.8),Inches(6.35),Inches(6.3))
note_box(sl,Inches(0.3),Inches(6.65),Inches(12.7),Inches(0.6),
         "C2 (qty only, ring, IID) đạt 0.761 CIFAR — cao hơn C1 (label only, ring, α=0.05) = 0.238. Chứng minh label skew áp đảo quantity skew hoàn toàn.",
         "📌",col=LGRAY,border=BLUE)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 10: EXP C — Variance + Hub/Leaf
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=10
top_bar(sl,"EXP C — Label + Quantity Skew  |  Variance & Hub/Leaf")
title_block(sl,"Variance và Hub/Leaf theo từng tổ hợp skew",
            "Non-IID label mạnh làm tăng mạnh variance và khoảng cách Hub–Leaf")
add_img(sl, bcd_c("expc_combined_cifar_variance.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR Variance: C1–C4",Inches(0.3),Inches(4.95),Inches(4.1))
add_img(sl, bcd_c("expc_combined_cifar_hub_leaf_trend.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR Hub vs Leaf trend: C1–C4",Inches(4.6),Inches(4.95),Inches(4.1))
add_img(sl, bcd_c("expc_combined_cifar_final_bar.png"),
        Inches(9.0),Inches(2.1),Inches(4.0),Inches(2.8))
caption(sl,"CIFAR Final F1 bar: C1–C4",Inches(9.0),Inches(4.95),Inches(4.0))
add_table(sl,Inches(0.3),Inches(5.2),Inches(8.5),Inches(2.0),
    ["Config","Topology","CIFAR F1","MNIST F1","Hub/Leaf CIFAR"],
    [["C1 label only","ring, α=0.05","0.238 ⚠","0.735","0.549 / 0.404"],
     ["C2 qty only","ring, IID imbal.","0.761","0.986","≈ bằng nhau"],
     ["C3 trung bình","scale_free, α=10","0.826","0.994","0.842 / 0.822"],
     ["C4 worst case","scale_free, α=0.05","0.165 ⚠","0.754","0.274 / 0.179"]],
    cws=[Inches(1.5),Inches(1.6),Inches(1.2),Inches(1.2),Inches(2.3)])
note_box(sl,Inches(9.0),Inches(5.2),Inches(4.0),Inches(2.0),
         "C4 hub/leaf: 0.274 / 0.179 — cả 2 đều thấp, nhưng hub vẫn hơn leaf 0.095. Scale-free + worst case: hub 'cứu được' chút nhờ nhiều neighbors.",
         "🔍",col=LGRAY,border=TEAL)
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 11: EXP C — So sánh 2 bộ init
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=11
top_bar(sl,"EXP C — Label + Quantity Skew  |  Khởi tạo Chung vs Riêng")
title_block(sl,"Tác động khởi tạo model lên kết quả EXP C",
            "Cùng code, cùng data split — khác cách init: chung w₀ vs riêng từng client")
add_img(sl, bcd_c("expc_combined_cifar_f1_curves.png"),
        Inches(0.3),Inches(2.1),Inches(4.3),Inches(3.2))
caption(sl,"CIFAR F1 — khởi tạo chung (Tuấn)",Inches(0.3),Inches(5.35),Inches(4.3))
# get rieng nghia image if exists
rieng_c = os.path.join(BCD,"khoi_tao_rieng_nghia","cifar","expc_combined_cifar_f1_curves.png")
add_img(sl, rieng_c,
        Inches(4.8),Inches(2.1),Inches(4.3),Inches(3.2))
caption(sl,"CIFAR F1 — khởi tạo riêng (Nghĩa)",Inches(4.8),Inches(5.35),Inches(4.3))
add_table(sl,Inches(9.3),Inches(2.1),Inches(3.8),Inches(3.2),
    ["Config","Chung","Riêng","Δ"],
    [["C1 ring α=0.05","0.448","0.238","−0.21 ⚠"],
     ["C2 ring IID","0.799","0.761","−0.038"],
     ["C3 s-free α=10","0.828","0.826","−0.002"],
     ["C4 s-free worst","0.207","0.165","−0.042"]],
    cws=[Inches(1.3),Inches(0.7),Inches(0.7),Inches(0.8)])
note_box(sl,Inches(0.3),Inches(5.6),Inches(12.7),Inches(0.6),
         "C1 chênh lớn nhất (−0.210): ring + Non-IID cực mạnh bị ảnh hưởng nặng nhất bởi init riêng. Khởi tạo chung w₀ luôn cho kết quả tốt hơn hoặc bằng.",
         "⚠",col=RGBColor(0xFF,0xF8,0xEC),border=ORNG)
bullet_panel(sl,Inches(0.3),Inches(6.3),Inches(12.7),Inches(0.95),
    "Kết luận:",
    ["Fully conn & lattice: Δ ≤ 0.007 — topology đều ít nhạy với init",
     "Ring, random, scale-free: Δ lên đến 0.070 — topology thưa rất nhạy với init"])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 12: EXP D — Thiết kế + F1 Curves
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=12
top_bar(sl,"EXP D — Topology Sweep  |  Thiết kế & F1 Curves")
title_block(sl,"EXP D: So sánh 5 Topology mạng P2P",
            "FedProx · alpha=0.1 (Non-IID mạnh) · 10 clients · size đều · 50 rounds")
# design quick info
topos=[("D1","Ring","10 cạnh","gap 0.127"),
       ("D5","Scale-free","16 cạnh","gap 0.167"),
       ("D3","Random p=0.4","20 cạnh","gap 0.259"),
       ("D4","Lattice k=4","20 cạnh","gap 0.353"),
       ("D2","Fully conn.","45 cạnh","gap 1.000")]
for i,(num,name,edges,sg) in enumerate(topos):
    xl=Inches(0.3)+i*Inches(1.76)
    rect(sl,xl,Inches(2.1),Inches(1.65),Inches(0.75),
         fill=LGRAY,line=BLUE,lw=Pt(1))
    tx(sl,f"{num}",xl+Inches(0.08),Inches(2.14),Inches(0.5),Inches(0.28),
       sz=Pt(10),bold=True,color=BLUE)
    tx(sl,name,xl+Inches(0.08),Inches(2.42),Inches(1.5),Inches(0.2),
       sz=Pt(9.5),bold=True,color=NAVY)
    tx(sl,f"{edges}  ·  {sg}",xl+Inches(0.08),Inches(2.6),Inches(1.5),Inches(0.2),
       sz=Pt(9),color=MGRAY)
add_img(sl, bcd_m("expd_combined_mnist_f1_curves.png"),
        Inches(0.3),Inches(3.0),Inches(6.2),Inches(3.9))
caption(sl,"MNIST — F1 curves D1–D5 (overlay)",Inches(0.3),Inches(6.95),Inches(6.2))
add_img(sl, bcd_c("expd_combined_cifar_f1_curves.png"),
        Inches(6.8),Inches(3.0),Inches(6.2),Inches(3.9))
caption(sl,"CIFAR-10 — F1 curves D1–D5 (overlay)",Inches(6.8),Inches(6.95),Inches(6.2))
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 13: EXP D — Final bar + Comm cost
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=13
top_bar(sl,"EXP D — Topology Sweep  |  Final F1 & Comm Cost")
title_block(sl,"F1 cuối và Chi phí Truyền thông theo Topology",
            "Đánh đổi: F1 cao hơn → nhiều cạnh hơn → comm cost cao hơn")
add_img(sl, bcd_c("expd_combined_cifar_final_bar.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.9))
caption(sl,"CIFAR Final F1 bar: D1–D5",Inches(0.3),Inches(5.05),Inches(4.1))
add_img(sl, bcd_c("expd_combined_cifar_comm_cost.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.9))
caption(sl,"CIFAR Comm cost (MB): D1–D5",Inches(4.6),Inches(5.05),Inches(4.1))
add_img(sl, bcd_m("expd_combined_mnist_final_bar.png"),
        Inches(9.0),Inches(2.1),Inches(4.0),Inches(2.9))
caption(sl,"MNIST Final F1 bar: D1–D5",Inches(9.0),Inches(5.05),Inches(4.0))
add_table(sl,Inches(0.3),Inches(5.25),Inches(12.5),Inches(2.0),
    ["Topology","Cạnh","Comm (GB)","CIFAR F1","MNIST F1","Client min","Conv r95%"],
    [["Ring","10","9.9","0.388 ⚠","0.825","0.245","r30"],
     ["Scale-free","16","15.9","0.647","0.963","0.438","r26"],
     ["Random","20","19.8","0.620","0.956","0.457","r34"],
     ["Lattice","20","19.8","0.657","0.974","0.565 ✓","r26"],
     ["Fully conn.","45","44.6","0.787 ✓","0.989","0.787 ✓","r20"]],
    cws=[Inches(1.4),Inches(0.8),Inches(1.2),Inches(1.2),Inches(1.2),Inches(1.2),Inches(1.2)])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 14: EXP D — Hub/Leaf + Variance
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=14
top_bar(sl,"EXP D — Topology Sweep  |  Hub vs Leaf & Variance")
title_block(sl,"Hub Node vs Leaf Node — Variance theo Topology",
            "Topology thưa + Non-IID → Hub vượt trội rõ · Fully connected: hub=leaf=max")
add_img(sl, bcd_c("expd_combined_cifar_hub_leaf_trend.png"),
        Inches(0.3),Inches(2.1),Inches(6.3),Inches(4.2))
caption(sl,"CIFAR Hub vs Leaf F1 trend: D1–D5",Inches(0.3),Inches(6.35),Inches(6.3))
add_img(sl, bcd_c("expd_combined_cifar_variance.png"),
        Inches(6.8),Inches(2.1),Inches(6.3),Inches(4.2))
caption(sl,"CIFAR Variance (std F1): D1–D5",Inches(6.8),Inches(6.35),Inches(6.3))
bullet_panel(sl,Inches(0.3),Inches(6.65),Inches(6.3),Inches(0.65),
    "Hub vs Leaf CIFAR:",["Scale-free: hub 0.742 / leaf 0.606 (Δ=0.136)  ·  Ring: mọi node bậc 2 nên hub=leaf"])
bullet_panel(sl,Inches(6.8),Inches(6.65),Inches(6.3),Inches(0.65),
    "Variance:",["Fully-conn: std→0 (mọi client cùng model sau mỗi round) ·  Ring: std cao nhất, không giảm"])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 15: EXP E — Thiết kế + F1 Curves
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=15
top_bar(sl,"EXP E — Algorithm Sweep  |  Thiết kế & F1 Curves")
title_block(sl,"EXP E: So sánh 3 Thuật toán Aggregation",
            "scale_free · alpha=0.1 · size đều · 10 clients · 50 rounds")
algos=[("E1","Gossip","Mixing matrix theo\nbậc node · µ=0","TEAL"),
       ("E2","FedAvg","Weighted mean theo\nn_samples · µ=0","BLUE"),
       ("E3","FedProx","FedAvg + proximal\nµ_local=µ_agg=0.1","GREEN")]
colors_=[TEAL,BLUE,GREEN]
for i,(num,name,desc,_) in enumerate(algos):
    xl=Inches(0.3)+i*Inches(1.76)
    rect(sl,xl,Inches(2.1),Inches(1.65),Inches(1.0),
         fill=LGRAY,line=colors_[i],lw=Pt(1.5))
    tx(sl,num,xl+Inches(0.08),Inches(2.14),Inches(0.6),Inches(0.3),
       sz=Pt(10),bold=True,color=colors_[i])
    tx(sl,name,xl+Inches(0.08),Inches(2.44),Inches(1.5),Inches(0.25),
       sz=Pt(10),bold=True,color=NAVY)
    tx(sl,desc,xl+Inches(0.08),Inches(2.7),Inches(1.5),Inches(0.35),
       sz=Pt(9.5),color=DGRAY)
add_img(sl, p("expe_combined_mnist_f1_curves.png"),
        Inches(0.3),Inches(3.2),Inches(6.2),Inches(3.7))
caption(sl,"MNIST — F1 curves E1–E3 (overlay)",Inches(0.3),Inches(6.95),Inches(6.2))
add_img(sl, p("expe_combined_cifar_f1_curves.png"),
        Inches(6.8),Inches(3.2),Inches(6.2),Inches(3.7))
caption(sl,"CIFAR-10 — F1 curves E1–E3 (overlay)",Inches(6.8),Inches(6.95),Inches(6.2))
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 16: EXP E — Variance + Hub/Leaf
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=16
top_bar(sl,"EXP E — Algorithm Sweep  |  Variance & Hub/Leaf")
title_block(sl,"Variance và Hub/Leaf: Gossip vs FedAvg vs FedProx",
            "FedProx std CIFAR = 0.048 — thấp 3× FedAvg (0.128) — proximal term đồng nhất clients hiệu quả")
add_img(sl, p("expe_combined_cifar_variance.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR Variance (std): E1–E3",Inches(0.3),Inches(4.95),Inches(4.1))
add_img(sl, p("expe_combined_cifar_hub_leaf_trend.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.8))
caption(sl,"CIFAR Hub vs Leaf: E1–E3",Inches(4.6),Inches(4.95),Inches(4.1))
add_img(sl, p("expe_final_f1_clean.png"),
        Inches(9.0),Inches(2.1),Inches(4.0),Inches(2.8))
caption(sl,"Final F1 comparison MNIST & CIFAR (mean ± std)",Inches(9.0),Inches(4.95),Inches(4.0))
bullet_panel(sl,Inches(0.3),Inches(5.2),Inches(5.9),Inches(2.0),
    "FedProx: Tại sao std thấp nhất?",
    ["Proximal term kéo local model về anchor → limits drift",
     "Mỗi client không diverge quá xa global → đồng nhất hơn",
     "CIFAR spread: 0.149 vs Gossip 0.358 — client yếu nhất cũng cao hơn",
     "FedProx CIFAR final = 0.667 vs FedAvg 0.569 (+0.098)"])
bullet_panel(sl,Inches(6.4),Inches(5.2),Inches(6.3),Inches(2.0),
    "Gossip vs FedAvg — điều bất ngờ:",
    ["MNIST: Gossip (0.964) > FedAvg (0.954) — Gossip đơn giản nhưng ổn hơn",
     "CIFAR: FedAvg best=0.598 ở r40 rồi GIẢM về 0.569 (oscillation!)",
     "FedAvg variance cao nhất (std 0.128) — phản trực quan",
     "Gossip nhanh nhất (228s/round) vì không có proximal overhead"])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 17: EXP E — Cross-dataset comparison
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=17
top_bar(sl,"EXP E — Algorithm Sweep  |  Cross-dataset MNIST vs CIFAR-10")
title_block(sl,"So sánh MNIST vs CIFAR-10 — 3 Thuật toán",
            "Không có thuật toán nào thắng tuyệt đối — kết quả phụ thuộc vào độ phức tạp của task")
add_img(sl, p("expe_cross_f1_curves.png"),
        Inches(0.3),Inches(2.1),Inches(4.3),Inches(3.5))
caption(sl,"Cross-dataset F1 curves: E1–E3",Inches(0.3),Inches(5.65),Inches(4.3))
add_img(sl, p("expe_cross_final_f1_bar.png"),
        Inches(4.8),Inches(2.1),Inches(4.3),Inches(3.5))
caption(sl,"Final F1 bar: MNIST vs CIFAR (3 thuật toán)",Inches(4.8),Inches(5.65),Inches(4.3))
add_img(sl, p("expe_cross_conv_speed.png"),
        Inches(9.3),Inches(2.1),Inches(3.8),Inches(3.5))
caption(sl,"Convergence speed so sánh",Inches(9.3),Inches(5.65),Inches(3.8))
add_table(sl,Inches(0.3),Inches(5.95),Inches(12.5),Inches(1.3),
    ["Thuật toán","MNIST F1","CIFAR F1","MNIST std","CIFAR std","Conv @0.75 MNIST","Time/round"],
    [["Gossip (E1)","0.964 ✓","0.503","0.019","0.111","r8","228s ✓"],
     ["FedAvg (E2)","0.954","0.569","0.033 ⚠","0.128 ⚠","r6 ✓","364s"],
     ["FedProx (E3)","0.956","0.667 ✓","0.029","0.048 ✓","r10","381s"]],
    cws=[Inches(1.5),Inches(1.0),Inches(1.0),Inches(1.0),Inches(1.0),Inches(2.1),Inches(1.1)])
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 18: EXP E — Heatmap + Conv speed
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl); n=18
top_bar(sl,"EXP E — Algorithm Sweep  |  Heatmap & Convergence Speed")
title_block(sl,"Heatmap F1 clients và Tốc độ hội tụ — 3 Thuật toán",
            "Heatmap: sự đồng nhất giữa 10 clients qua 50 rounds")
add_img(sl, p("exp_e1_mnist_heatmap.png"),
        Inches(0.3),Inches(2.1),Inches(4.1),Inches(2.6))
caption(sl,"Heatmap E1 Gossip (MNIST)",Inches(0.3),Inches(4.75),Inches(4.1))
add_img(sl, p("exp_e2_mnist_heatmap.png"),
        Inches(4.6),Inches(2.1),Inches(4.1),Inches(2.6))
caption(sl,"Heatmap E2 FedAvg (MNIST)",Inches(4.6),Inches(4.75),Inches(4.1))
add_img(sl, p("exp_e3_mnist_heatmap.png"),
        Inches(9.0),Inches(2.1),Inches(4.1),Inches(2.6))
caption(sl,"Heatmap E3 FedProx (MNIST)",Inches(9.0),Inches(4.75),Inches(4.1))
add_img(sl, p("expe_combined_mnist_conv_trend.png"),
        Inches(0.3),Inches(5.0),Inches(6.2),Inches(2.1))
caption(sl,"Convergence speed MNIST: E1–E3",Inches(0.3),Inches(7.15),Inches(6.2))
add_img(sl, p("expe_combined_cifar_conv_trend.png"),
        Inches(6.8),Inches(5.0),Inches(6.2),Inches(2.1))
caption(sl,"Convergence speed CIFAR: E1–E3",Inches(6.8),Inches(7.15),Inches(6.2))
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# SLIDE 19: Tổng kết
# ───────────────────────────────────────────────────────────────────
sl = blank(prs); bg(sl, NAVY); n=19
rect(sl,0,0,W,Inches(0.52),fill=BLUE)
tx(sl,"TỔNG KẾT — Kết quả Thí nghiệm A–E",
   Inches(0.5),Inches(0.08),Inches(12),Pt(20),
   sz=Pt(11),bold=True,color=WHITE)
tx(sl,"Những phát hiện chính",
   Inches(0.5),Inches(0.75),Inches(12),Inches(0.65),
   sz=Pt(28),bold=True,color=WHITE)
tx(sl,"5 thí nghiệm · MNIST & CIFAR-10 · 10 clients · 50 rounds",
   Inches(0.5),Inches(1.42),Inches(12),Inches(0.35),
   sz=Pt(12),color=RGBColor(0xAA,0xBB,0xCC))
findings=[
    ("EXP A\nLabel Skew","Điểm gãy α 0.05→0.1 (MNIST +0.35). Từ α=1.0: std≈0. CIFAR ceiling ≈0.853.",GREEN),
    ("EXP B\nQty Skew","±15–20% không ảnh hưởng. B4 lẫn với thiếu data. FedProx đủ bù nhỏ.",TEAL),
    ("EXP C\nCombined","Label skew áp đảo (C1=0.238 vs C2=0.761). Topology bị lẫn vào nhóm C.",BLUE),
    ("EXP D\nTopology","Full>Lattice≈Scale-free>Random>>Ring. Scale-free F1/cost tốt nhất. Hub>Leaf khi Non-IID.",TEAL),
    ("EXP E\nAlgorithm","FedProx thắng CIFAR (+0.097). Gossip nhanh nhất trên MNIST. FedAvg underperform.",GREEN),
    ("Khởi tạo\nw₀","Init chung > riêng (10/10 CIFAR). Ring bị ảnh hưởng nặng nhất (Δ=0.070).",ORNG),
]
for i,(title,body,col) in enumerate(findings):
    row,ci=divmod(i,3)
    xl=Inches(0.4)+ci*Inches(4.2)
    yl=Inches(1.95)+row*Inches(2.0)
    rect(sl,xl,yl,Inches(4.0),Inches(1.85),
         fill=RGBColor(0x0A,0x1A,0x2E),line=col,lw=Pt(2))
    rect(sl,xl,yl,Inches(4.0),Inches(0.4),fill=col)
    tx(sl,title,xl+Inches(0.1),yl+Inches(0.05),Inches(3.8),Inches(0.35),
       sz=Pt(10),bold=True,color=WHITE)
    tx(sl,body,xl+Inches(0.1),yl+Inches(0.5),Inches(3.8),Inches(1.3),
       sz=Pt(10),color=RGBColor(0xCC,0xDD,0xEE))
footer(sl,n,TOTAL)

# ───────────────────────────────────────────────────────────────────
# Save
# ───────────────────────────────────────────────────────────────────
OUT = os.path.join(RES, "DFL_KetQua_v3.pptx")
prs.save(OUT)
print(f"[OK] Saved: {OUT}")
print(f"     Slides: {len(prs.slides)}")

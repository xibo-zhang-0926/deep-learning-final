# -*- coding: utf-8 -*-
"""
绘制模型网络结构示意图（BiLSTM 与 Transformer 各一张）
用于嵌入大作业报告第 3 章「模型设计」，满足考核要求"附模型图或示意图"。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

# ---- 中文字体 ----
font_path = "C:/Windows/Fonts/msyh.ttc"
font_manager.fontManager.addfont(font_path)
prop = font_manager.FontProperties(fname=font_path)
plt.rcParams["font.family"] = prop.get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT = "output/figures"
os.makedirs(OUT, exist_ok=True)


def draw_box(ax, cx, cy, w, h, text, fc="#eef3fb", ec="#2f5da8", fs=11, bold=False,
             text_color="#1a1a1a", rounded=True):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=text_color, zorder=4,
            fontweight="bold" if bold else "normal")


def draw_arrow(ax, x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.4, color=color, zorder=2))


# ================= BiLSTM 结构图 =================
fig, ax = plt.subplots(figsize=(7.5, 7.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 11)
ax.axis("off")

# 输入
draw_box(ax, 5, 10.3, 4.6, 0.9, "输入：问句词索引序列  x  (B, L)", fc="#fdecea", ec="#c0392b", bold=True)
draw_arrow(ax, 5, 9.75, 5, 9.35)

# Embedding
draw_box(ax, 5, 8.9, 4.6, 0.9, "词嵌入层 Embedding(196, 64)\n→ 词向量 (B, L, 64)", fc="#eef3fb", ec="#2f5da8")
draw_arrow(ax, 5, 8.35, 5, 7.95)

# BiLSTM
draw_box(ax, 5, 7.3, 6.4, 1.4, "双向 LSTM 层（单层）\n前向 LSTM(64→64) ⊕ 后向 LSTM(64→64)\n输出 (B, L, 128)", fc="#e8f6ee", ec="#1e8449")
draw_arrow(ax, 5, 6.5, 5, 6.1)

# 取最后时间步拼接
draw_box(ax, 5, 5.5, 5.6, 1.2, "拼接双向最后时间步隐状态\nh = [h_前 ; h_后]  (B, 128)", fc="#fef9e7", ec="#b7950b")
draw_arrow(ax, 5, 4.8, 5, 4.4)

# Dropout
draw_box(ax, 5, 3.95, 3.6, 0.85, "Dropout(p=0.5)", fc="#f4ecf7", ec="#6c3483")
draw_arrow(ax, 5, 3.42, 5, 3.02)

# 全连接
draw_box(ax, 5, 2.55, 4.0, 0.9, "全连接层 Linear(128, 8)", fc="#eef3fb", ec="#2f5da8")
draw_arrow(ax, 5, 2.0, 5, 1.6)

# 输出
draw_box(ax, 5, 1.15, 4.0, 0.9, "输出：8 类意图 logits (B, 8)", fc="#fdecea", ec="#c0392b", bold=True)

ax.set_title("图 6　BiLSTM 意图分类模型结构示意图", fontsize=14, fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig(f"{OUT}/bilstm_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close()


# ================= Transformer 结构图 =================
fig, ax = plt.subplots(figsize=(7.5, 9.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 14.5)
ax.axis("off")

# 输入
draw_box(ax, 5, 13.9, 4.6, 0.9, "输入：问句词索引序列  x  (B, L)", fc="#fdecea", ec="#c0392b", bold=True)
draw_arrow(ax, 5, 13.35, 5, 12.95)

# Embedding + PE
draw_box(ax, 5, 12.5, 5.8, 0.9, "词嵌入 Embedding(196, 64) + 正弦位置编码", fc="#eef3fb", ec="#2f5da8")
draw_arrow(ax, 5, 11.95, 5, 11.55)

# 说明：2 层 Encoder
draw_box(ax, 5, 10.55, 7.2, 1.9,
         "Transformer 编码器（×2 层，d_model=64, 头数=2, FFN=128）\n"
         "每层：多头自注意力(2 heads) → 残差+LayerNorm\n"
         "          → 前馈网络(128) → 残差+LayerNorm",
         fc="#e8f6ee", ec="#1e8449", bold=True)
draw_arrow(ax, 5, 9.5, 5, 9.1)

# padding mask 侧注（放在编码器右侧，避免遮挡）
draw_box(ax, 9.15, 10.55, 1.7, 1.7, "padding\nmask\n屏蔽\n<PAD>", fc="#f4f6f7", ec="#7f8c8d", fs=9)
draw_arrow(ax, 8.25, 10.55, 8.62, 10.55, color="#95a5a6")

# 平均池化
draw_box(ax, 5, 8.45, 4.6, 0.9, "平均池化 Mean Pooling → 句向量 (B, 64)", fc="#fef9e7", ec="#b7950b")
draw_arrow(ax, 5, 7.9, 5, 7.5)

# Dropout
draw_box(ax, 5, 7.05, 3.6, 0.85, "Dropout(p=0.4)", fc="#f4ecf7", ec="#6c3483")
draw_arrow(ax, 5, 6.52, 5, 6.12)

# 全连接
draw_box(ax, 5, 5.65, 4.0, 0.9, "全连接层 Linear(64, 8)", fc="#eef3fb", ec="#2f5da8")
draw_arrow(ax, 5, 5.1, 5, 4.7)

# 输出
draw_box(ax, 5, 4.25, 4.0, 0.9, "输出：8 类意图 logits (B, 8)", fc="#fdecea", ec="#c0392b", bold=True)

ax.set_title("图 7　Transformer 意图分类模型结构示意图", fontsize=14, fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig(f"{OUT}/transformer_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close()

print("已生成：")
print("  ", f"{OUT}/bilstm_architecture.png")
print("  ", f"{OUT}/transformer_architecture.png")

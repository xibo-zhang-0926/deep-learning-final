# -*- coding: utf-8 -*-
"""
训练与对比实验
  - 训练 BiLSTM 与 Transformer 两种神经网络模型
  - 训练 TF-IDF 基线（sklearn）
  - 记录 loss/acc 曲线，测试集上输出 Accuracy/Macro-F1/Top3 召回
  - 绘制混淆矩阵、曲线图，输出对比表
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 配置中文字体，避免图表汉字显示为方框
for _font in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
    try:
        font_manager.fontManager.addfont(_font)
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"] + plt.rcParams["font.sans-serif"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import torch
import torch.nn as nn

import utils
from models import BiLSTMClassifier, TransformerClassifier

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)

utils.set_seed(42)
device = torch.device("cpu")
meta = utils.load_meta()
NUM_CLASSES = meta["num_classes"]
VOCAB_SIZE = meta["vocab_size"]
ID2INTENT = meta["id2intent"]

EPOCHS = 60
BATCH = 64
LR = 1e-3
PATIENCE = 8


# ---------------- 通用训练流程 ----------------
def run_nn(model, name):
    train_loader = utils.get_dataloader("train", BATCH, shuffle=True)
    val_loader = utils.get_dataloader("val", BATCH, shuffle=False)
    test_loader = utils.get_dataloader("test", BATCH, shuffle=False)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None
    patience = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = utils.train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc, _, _ = utils.evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = PATIENCE
        else:
            patience -= 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"[{name}] epoch {epoch:3d}  train_loss={tr_loss:.4f} train_acc={tr_acc:.4f}  "
                  f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

        if patience <= 0:
            print(f"[{name}] early stop at epoch {epoch}")
            break

    # 载入最优
    model.load_state_dict(best_state)
    te_loss, te_acc, pred, true = utils.evaluate(model, test_loader, criterion, device)

    # 指标
    acc = accuracy_score(true, pred)
    macro_f1 = f1_score(true, pred, average="macro")
    # top3 召回
    top3_hit = compute_topk_recall(model, test_loader, k=3)

    torch.save(best_state, os.path.join(OUT_DIR, f"{name}_best.pt"))

    # 曲线
    plot_curves(history, name)
    plot_confusion(true, pred, name)

    return {
        "model": name,
        "test_acc": acc,
        "macro_f1": macro_f1,
        "top3_recall": top3_hit,
        "best_val_acc": best_val_acc,
        "epochs": len(history["train_loss"]),
        "report": classification_report(true, pred, target_names=list(ID2INTENT.values()), digits=4),
    }


def compute_topk_recall(model, loader, k=3):
    model.eval()
    hits, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            topk = logits.topk(k, dim=1).indices
            for i in range(x.size(0)):
                if y[i].item() in topk[i].tolist():
                    hits += 1
                total += 1
    return hits / total


def plot_curves(history, name):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax[0].plot(epochs, history["train_loss"], label="train")
    ax[0].plot(epochs, history["val_loss"], label="val")
    ax[0].set_title(f"{name} - Loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(epochs, history["train_acc"], label="train")
    ax[1].plot(epochs, history["val_acc"], label="val")
    ax[1].set_title(f"{name} - Accuracy")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("acc"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "figures", f"{name}_curves.png"), dpi=130)
    plt.close()


def plot_confusion(true, pred, name):
    cm = confusion_matrix(true, pred)
    labels = list(ID2INTENT.values())
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(f"{name} - Confusion Matrix")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    plt.colorbar(im, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "figures", f"{name}_cm.png"), dpi=130)
    plt.close()


# ---------------- TF-IDF 基线 ----------------
def run_tfidf():
    import csv
    def load_questions(split):
        with open(os.path.join(utils.DATA_DIR, f"split_{split}.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        return [d["question"] for d in data], [d["label"] for d in data]

    tr_q, tr_y = load_questions("train")
    te_q, te_y = load_questions("test")

    # 用空格拼接分词结果作为特征（jieba 分词）
    import jieba
    def seg(q):
        return " ".join(jieba.cut(q))

    vec = TfidfVectorizer(tokenizer=lambda s: s.split(), lowercase=False)
    X_tr = vec.fit_transform([seg(q) for q in tr_q])
    X_te = vec.transform([seg(q) for q in te_q])

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, tr_y)
    pred = clf.predict(X_te)

    acc = accuracy_score(te_y, pred)
    macro_f1 = f1_score(te_y, pred, average="macro")
    # top3 召回用预测概率
    probs = clf.predict_proba(X_te)
    top3 = np.argsort(probs, axis=1)[:, -3:]
    top3_hit = np.mean([te_y[i] in top3[i] for i in range(len(te_y))])

    plot_confusion(te_y, pred.tolist(), "tfidf")
    return {
        "model": "TF-IDF + LR",
        "test_acc": acc,
        "macro_f1": macro_f1,
        "top3_recall": float(top3_hit),
        "best_val_acc": None,
        "epochs": None,
        "report": classification_report(te_y, pred, target_names=list(ID2INTENT.values()), digits=4),
    }


def main():
    results = []

    print("=" * 60)
    print("训练 TF-IDF 基线 ...")
    results.append(run_tfidf())

    print("=" * 60)
    print("训练 BiLSTM ...")
    bilstm = BiLSTMClassifier(VOCAB_SIZE, num_classes=NUM_CLASSES,
                              embed_dim=64, hidden_dim=64, dropout=0.5)
    results.append(run_nn(bilstm, "bilstm"))

    print("=" * 60)
    print("训练 Transformer ...")
    transformer = TransformerClassifier(VOCAB_SIZE, num_classes=NUM_CLASSES,
                                        embed_dim=64, num_heads=2, num_layers=2,
                                        dim_ff=128, dropout=0.4)
    results.append(run_nn(transformer, "transformer"))

    # 汇总
    print("\n" + "=" * 60)
    print("对比结果汇总")
    header = f"{'模型':<16}{'Test Acc':<10}{'Macro-F1':<10}{'Top3召回':<10}{'Epochs':<8}"
    print(header)
    print("-" * len(header))
    for r in results:
        ep = r["epochs"] if r["epochs"] is not None else "-"
        print(f"{r['model']:<16}{r['test_acc']:<10.4f}{r['macro_f1']:<10.4f}{r['top3_recall']:<10.4f}{str(ep):<8}")

    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n详细分类报告已写入 output/results.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
数据预处理与划分
  - 读取 data/faq.csv
  - jieba 分词 + 构建词表（含 <PAD>/<UNK>）
  - 句子 -> token 索引序列，padding 到 max_len
  - 按 7:2:1 划分 train/val/test（分层抽样，保证类别均衡）
  - 保存：data/split_{train,val,test}.json 及词表 vocab.json
"""
import json
import os
import csv
import random

import jieba
from collections import Counter

random.seed(42)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def load_faq(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({"question": r["question"], "answer": r["answer"], "intent": r["intent"]})
    return rows


def tokenize(text):
    return [w.strip() for w in jieba.cut(text) if w.strip()]


def build_vocab(all_tokens, min_freq=1):
    counter = Counter()
    for toks in all_tokens:
        counter.update(toks)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counter.most_common():
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab


def encode(tokens, vocab, max_len):
    ids = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    ids = ids[:max_len]
    ids = ids + [vocab["<PAD>"]] * (max_len - len(ids))
    return ids


def main():
    rows = load_faq(os.path.join(DATA_DIR, "faq.csv"))

    # 意图 -> 数字标签
    intents = sorted(set(r["intent"] for r in rows))
    intent2id = {i: k for k, i in enumerate(intents)}
    id2intent = {k: i for k, i in enumerate(intents)}

    all_tokens = []
    for r in rows:
        r["tokens"] = tokenize(r["question"])
        all_tokens.append(r["tokens"])

    # 统计长度分布
    lens = [len(t) for t in all_tokens]
    max_len = max(lens)
    print(f"样本数: {len(rows)}  类别数: {len(intents)}")
    print(f"分词后长度: min={min(lens)} max={max_len} avg={sum(lens)/len(lens):.1f}")
    max_len = min(max_len, 32)  # 上限截断

    vocab = build_vocab(all_tokens)
    print(f"词表大小: {len(vocab)}")

    # 分层划分 7:2:1
    by_intent = {}
    for r in rows:
        by_intent.setdefault(r["intent"], []).append(r)

    train, val, test = [], [], []
    for intent, items in by_intent.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * 0.7)
        n_val = int(n * 0.2)
        train += items[:n_train]
        val += items[n_train:n_train + n_val]
        test += items[n_train + n_val:]

    def make_split(items):
        out = []
        for r in items:
            out.append({
                "question": r["question"],
                "tokens": r["tokens"],
                "ids": encode(r["tokens"], vocab, max_len),
                "answer": r["answer"],
                "intent": r["intent"],
                "label": intent2id[r["intent"]],
            })
        return out

    splits = {
        "train": make_split(train),
        "val": make_split(val),
        "test": make_split(test),
    }
    for name, data in splits.items():
        random.shuffle(data)
        with open(os.path.join(DATA_DIR, f"split_{name}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(f"{name}: {len(data)} 条")

    meta = {
        "vocab": vocab,
        "intent2id": intent2id,
        "id2intent": id2intent,
        "max_len": max_len,
        "num_classes": len(intents),
        "vocab_size": len(vocab),
    }
    with open(os.path.join(DATA_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"已保存 vocab.json / split_{'train,val,test'}.json")


if __name__ == "__main__":
    main()

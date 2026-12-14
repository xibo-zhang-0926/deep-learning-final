# -*- coding: utf-8 -*-
"""
模型定义（三套对比方案）
  1. TF-IDF + 线性/余弦 基线（sklearn）
  2. BiLSTM 意图分类器（PyTorch）
  3. Transformer 意图分类器（PyTorch）
"""
import torch
import torch.nn as nn


# ---------------- BiLSTM ----------------
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=8,
                 num_layers=1, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        # x: (B, L)
        emb = self.embedding(x)                 # (B, L, E)
        out, (h, c) = self.lstm(emb)            # out: (B, L, 2H)
        # 双向拼接最后时间步
        last = torch.cat([h[-2], h[-1]], dim=-1)  # (B, 2H)
        last = self.dropout(last)
        logits = self.fc(last)                  # (B, C)
        return logits


# ---------------- Transformer ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=8, num_heads=4,
                 num_layers=2, dim_ff=256, dropout=0.3, pad_idx=0, max_len=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(embed_dim, max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)                 # (B, L, E)
        emb = self.pos_enc(emb)
        # 生成 padding mask
        mask = (x == 0)                          # True 表示需要屏蔽
        out = self.encoder(emb, src_key_padding_mask=mask)  # (B, L, E)
        pooled = out.mean(dim=1)                 # 平均池化
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)                 # (B, C)
        return logits

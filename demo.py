# -*- coding: utf-8 -*-
"""
电商客服 FAQ 自动问答 demo
  - 加载训练好的 Transformer 模型（output/transformer_best.pt）
  - 意图分类 -> 从知识库检索标准答案返回
  - 提供 Flask 本地服务，浏览器打开可交互问答（用于录制 demo 视频）
"""
import json
import os
import jieba
import torch
from flask import Flask, request, render_template_string

import utils
from models import TransformerClassifier

BASE = os.path.dirname(os.path.abspath(__file__))
meta = utils.load_meta()
VOCAB = meta["vocab"]
ID2INTENT = meta["id2intent"]
INTENT2ANSWER = {}

# 从知识库构建 意图 -> 标准答案 映射
with open(os.path.join(utils.DATA_DIR, "faq_raw.json"), "r", encoding="utf-8") as f:
    kb = json.load(f)["kb"]
for item in kb:
    INTENT2ANSWER[item["intent"]] = item["answer"]

MAX_LEN = meta["max_len"]

model = TransformerClassifier(meta["vocab_size"], num_classes=meta["num_classes"],
                              embed_dim=64, num_heads=2, num_layers=2,
                              dim_ff=128, dropout=0.4)
model.load_state_dict(torch.load(os.path.join(BASE, "output", "transformer_best.pt"), map_location="cpu"))
model.eval()


def predict(question):
    tokens = [w.strip() for w in jieba.cut(question) if w.strip()]
    ids = [VOCAB.get(t, VOCAB["<UNK>"]) for t in tokens][:MAX_LEN]
    ids = ids + [VOCAB["<PAD>"]] * (MAX_LEN - len(ids))
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top_idx = probs.argmax().item()
    intent = ID2INTENT[str(top_idx)]
    conf = probs[top_idx].item()
    answer = INTENT2ANSWER[intent]
    return intent, conf, answer


HTML = """
<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>电商客服 FAQ 自动问答系统</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; background: #f5f6fa; margin: 0; }
  .wrap { max-width: 640px; margin: 40px auto; padding: 24px; }
  h1 { font-size: 22px; color: #333; text-align: center; }
  .sub { text-align: center; color: #999; font-size: 13px; margin-bottom: 24px; }
  .chat { background: #fff; border-radius: 12px; padding: 20px; min-height: 300px; box-shadow: 0 2px 10px rgba(0,0,0,.05); }
  .msg { margin-bottom: 16px; clear: both; }
  .msg .bubble { display: inline-block; max-width: 80%; padding: 10px 14px; border-radius: 10px; font-size: 14px; line-height: 1.5; }
  .user { text-align: right; }
  .user .bubble { background: #4a90e2; color: #fff; border-top-right-radius: 2px; }
  .bot .bubble { background: #f0f0f0; color: #333; border-top-left-radius: 2px; }
  .bot .tag { font-size: 11px; color: #999; margin-top: 4px; }
  .input { display: flex; margin-top: 16px; gap: 8px; }
  input { flex: 1; padding: 10px 14px; border: 1px solid #ddd; border-radius: 8px; font-size: 14px; }
  button { padding: 10px 20px; background: #4a90e2; color: #fff; border: none; border-radius: 8px; cursor: pointer; font-size: 14px; }
  .quick { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 6px; }
  .quick button { background: #eef2f7; color: #555; padding: 6px 10px; font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>电商客服 FAQ 自动问答系统</h1>
  <div class="sub">基于 Transformer 意图分类模型</div>
  <div class="chat" id="chat"></div>
  <div class="input">
    <input id="q" placeholder="请输入您的问题，例如：怎么退货？" />
    <button onclick="ask()">发送</button>
  </div>
  <div class="quick">
    <button onclick="fill('怎么退货')">怎么退货</button>
    <button onclick="fill('快递到哪了')">快递到哪了</button>
    <button onclick="fill('现在有什么优惠')">有什么优惠</button>
    <button onclick="fill('能开发票吗')">能开发票吗</button>
    <button onclick="fill('怎么还没发货')">怎么还没发货</button>
  </div>
</div>
<script>
  function addMsg(text, who, tag) {
    var chat = document.getElementById('chat');
    var div = document.createElement('div');
    div.className = 'msg ' + who;
    var b = document.createElement('div');
    b.className = 'bubble';
    b.innerText = text;
    div.appendChild(b);
    if (tag) { var t = document.createElement('div'); t.className='tag'; t.innerText=tag; div.appendChild(t); }
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
  }
  function fill(s) { document.getElementById('q').value = s; ask(); }
  function ask() {
    var q = document.getElementById('q').value.trim();
    if (!q) return;
    addMsg(q, 'user');
    document.getElementById('q').value = '';
    fetch('/ask', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({q: q}) })
      .then(r => r.json())
      .then(d => { addMsg(d.answer, 'bot', '识别意图：' + d.intent + '（置信度 ' + (d.conf*100).toFixed(1) + '%）'); });
  }
  document.getElementById('q').addEventListener('keydown', function(e){ if (e.key === 'Enter') ask(); });
  addMsg('您好，我是智能客服小助手，请问有什么可以帮您？', 'bot');
</script>
</body>
</html>
"""

app = Flask(__name__)


@app.route("/")
def index():
    return HTML


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    q = data.get("q", "")
    intent, conf, answer = predict(q)
    return {"intent": intent, "conf": conf, "answer": answer}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

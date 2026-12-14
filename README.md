# 深度学习实践大作业：电商客服 FAQ 自动问答系统

> 姓名：张熙博　学号：PB24061307　选题：进阶题 4 · 简易购物自动问答系统

## 一、项目简介

本项目实现了一个简易的电商客服 FAQ 自动问答系统，采用「意图分类 + 知识库检索」两阶段架构。针对意图分类这一核心任务，对比了三种方案：

| 模型 | 测试准确率 | 宏平均 F1 | Top-3 召回率 |
|------|-----------|----------|-------------|
| TF-IDF + 逻辑回归 | 95.00% | 0.9503 | 96.67% |
| BiLSTM | 90.00% | 0.8995 | 95.00% |
| **Transformer** | **93.33%** | **0.9291** | **96.67%** |

## 二、环境要求

- Python 3.10（本项目使用 conda 环境 `dl`）
- 依赖：`torch`、`scikit-learn`、`jieba`、`flask`、`numpy`、`pandas`、`matplotlib`

```bash
pip install torch scikit-learn jieba flask numpy pandas matplotlib
```

## 三、运行步骤

### 1. 构建数据集

```bash
python data/build_dataset.py    # 生成 faq_raw.json / faq.csv（514 条问答对）
python data/prepare_data.py     # 分词、建词表、7:2:1 划分
```

### 2. 训练与对比实验

```bash
python train.py                 # 训练三个模型，输出指标与可视化图表
```

训练产物：
- `output/bilstm_best.pt` / `output/transformer_best.pt` — 最优模型权重
- `output/results.json` — 详细分类报告与指标
- `output/figures/*.png` — 训练曲线与混淆矩阵

### 3. 启动 Demo（录制演示视频用）

```bash
python demo.py                  # 启动 Flask 服务
```

浏览器访问 `http://127.0.0.1:5000`，即可在聊天界面输入问题（如"怎么退货""快递到哪了"），
系统会显示识别出的意图、置信度并返回标准答案。录制演示视频（10s~2min）时操作此页面即可。

## 四、项目结构

```
final/
├── data/
│   ├── build_dataset.py    # 数据集构建（知识库 + 程序化生成）
│   ├── prepare_data.py     # 预处理与 7:2:1 划分
│   ├── faq_raw.json        # 原始知识库与问答对
│   ├── faq.csv             # 扁平化问答表
│   └── split_*.json        # 划分后的 train/val/test
├── models.py               # 模型定义（BiLSTM / Transformer）
├── utils.py                # 数据加载与训练/评估工具
├── train.py                # 训练与三模型对比实验
├── demo.py                 # Flask 交互问答 Demo
├── output/                 # 训练结果、模型权重、可视化图表、报告源文件
└── 深度学习实践大作业_电商客服FAQ自动问答系统.docx   # 大作业报告
```

## 五、提交说明

1. 大作业文档：`深度学习实践大作业_电商客服FAQ自动问答系统.docx`
2. 演示视频：需本人录制（操作 `demo.py` 的网页界面，10s~2min）
3. 代码 Git 链接：将本项目推送至 Git 仓库，在文档中附上链接
4. 命名规范：文档/视频统一命名为「学号+姓名+选题题目」，即 `PB24061307张熙博简易购物自动问答系统`
5. 截止时间：12 月 19 日前发给助教

## 六、数据集说明（摘录）

- **来源**：人工设计 8 类电商客服意图知识库 + 同义问法 + 程序化扰动生成
- **规模**：514 条问答对，8 类意图分布均衡（54~77 条/类）
- **预处理**：jieba 分词 → 词表构建（196 词）→ padding 至长度 32
- **划分**：分层抽样，训练集 355 / 验证集 99 / 测试集 60（7:2:1）

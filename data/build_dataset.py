# -*- coding: utf-8 -*-
"""
电商客服 FAQ 数据集构建脚本
说明：
  - 手工设计覆盖 8 大类意图的知识库，每类含标准答案 + 多组同义问法。
  - 程序化生成问答对（正样本），并做轻度文本扰动扩充，最终约 500+ 条。
  - 输出：
      data/faq_raw.json     原始问答对（含意图标签、标准问、同义问）
      data/faq.csv          扁平化的 (question, answer, intent) 表
  - 划分（train/val/test）在 prepare_data.py 中完成，保持 7:2:1。
"""
import json
import os
import random

random.seed(42)

# ---------------- 知识库定义 ----------------
# 每项：intent(意图名), answer(标准答案), questions(同义问法列表)
KB = [
    {
        "intent": "退货退款",
        "answer": "您好，支持7天无理由退货。请在订单页点击“申请售后”，选择“退货退款”，填写原因并提交。审核通过后，退回商品并将物流单号填入，我们会在签收后1-3个工作日原路退款。",
        "questions": [
            "怎么退货", "我想退货", "如何申请退货退款", "东西不想要了能退吗",
            "退货流程是什么", "买了能退吗", "想退款", "退货怎么操作",
            "申请售后退货", "七天无理由退货怎么弄", "商品可以退吗",
            "我要退货退款", "不想要了退货", "退款多久到账", "退货运费谁出",
            "退货地址是什么", "怎么退回商品", "已收到想退", "退货原因怎么填",
            "退款什么时候到", "能退货退款吗", "退货了钱什么时候退",
        ],
    },
    {
        "intent": "物流查询",
        "answer": "您好，您可以在订单详情页查看物流轨迹。一般下单后48小时内发货，发货后1-3天送达。若超过72小时未更新，请联系在线客服为您加急核查。",
        "questions": [
            "快递到哪了", "物流怎么查", "我的包裹什么时候到", "发货了吗",
            "多久能送到", "快递单号是什么", "物流怎么还没更新",
            "我的货发了吗", "什么时候发货", "包裹到哪里了",
            "物流信息查一下", "快递多久到", "货到哪了", "运输中多久",
            "快递没更新", "物流停滞了", "查快递", "我的订单到哪了",
            "什么时候能收到", "包裹丢了吗", "物流跟踪",
        ],
    },
    {
        "intent": "换货",
        "answer": "您好，如需换货，请在订单页申请“换货”，选择更换的尺码或颜色并提交。换货商品寄回后我们会尽快安排重新发货，运费根据实际情况承担。",
        "questions": [
            "想换货", "尺码不合适能换吗", "怎么换货", "换颜色可以吗",
            "尺码买大了能换吗", "能换个型号吗", "换货流程", "如何申请换货",
            "尺码小了换大一号", "颜色不喜欢能换吗", "换货要多久",
            "换一个别的款", "能换同等价位的吗", "换货运费谁出",
            "申请换货怎么弄", "想换个尺码",
        ],
    },
    {
        "intent": "优惠活动",
        "answer": "您好，店铺现在有满减、优惠券及限时折扣活动，具体以商品页和下单页展示为准。您可以领取优惠券后在结算时自动抵扣。",
        "questions": [
            "现在有什么优惠", "有优惠券吗", "有折扣吗", "满减活动是什么",
            "怎么领券", "有活动吗", "能不能便宜点", "优惠券哪里领",
            "双十一有活动吗", "有优惠吗", "限时折扣", "怎么享受满减",
            "优惠券怎么用", "有没有优惠码", "能打折吗", "领券入口在哪",
            "优惠活动到什么时候", "满多少减多少",
        ],
    },
    {
        "intent": "商品咨询",
        "answer": "您好，关于商品的具体参数、材质、尺码建议等，欢迎告知商品链接或名称，客服会为您详细解答。您也可以查看商品详情页的图文介绍。",
        "questions": [
            "这个商品怎么样", "材质是什么", "尺码怎么选", "有货吗",
            "这款好用吗", "商品参数", "能介绍一下吗", "这个是什么材质的",
            "有没有库存", "质量怎么样", "这个耐不耐用", "适合什么人群",
            "颜色有几种", "有没有其他颜色", "保修多久", "产地是哪",
            "重量多少", "尺寸多大", "使用方法", "适合送人吗",
        ],
    },
    {
        "intent": "发票",
        "answer": "您好，支持开具电子发票。下单时可在备注或发票信息处填写抬头，签收后可联系客服申请开具，电子发票会发送至您的邮箱。",
        "questions": [
            "能开发票吗", "发票怎么开", "要发票", "电子发票怎么弄",
            "开票流程", "发票抬头怎么填", "能开专票吗", "发票什么时候给",
            "开发票要多久", "可以开增值税发票吗", "发票寄到哪里",
            "怎么拿到发票", "发票抬头写错了能改吗", "需要发票",
        ],
    },
    {
        "intent": "售后咨询",
        "answer": "您好，关于商品质量问题或使用中的疑问，请在订单页申请售后，上传相关凭证。售后专员会在24小时内与您联系处理。",
        "questions": [
            "售后怎么联系", "东西坏了怎么办", "有质量问题", "怎么找售后",
            "维修服务", "商品有问题", "售后电话", "客服怎么联系",
            "坏了能修吗", "质量有问题怎么办", "怎么联系人工客服",
            "售后进度", "保修期内坏了", "退换政策是什么", "售后入口在哪",
        ],
    },
    {
        "intent": "催发货",
        "answer": "您好，已为您反馈加急处理，仓库会优先为您安排发货。一般情况下会在24-48小时内发出，请您耐心等待。",
        "questions": [
            "怎么还没发货", "催一下发货", "快点发货", "帮我催发货",
            "什么时候能发", "加急发货", "发货太慢了", "请尽快发货",
            "等很久了还没发", "能加急吗", "下单两天了没发货", "催单",
            "什么时候发货啊", "能不能早点发", "发货催一下",
        ],
    },
]

# 轻度扰动：加入常见语气词/后缀，用于扩充正样本多样性
PREFIXES = ["", "请问", "你好", "麻烦问下", "想问一下"]
SUFFIXES = ["", "呢", "啊", "？", "谢谢", "麻烦啦"]


def build_samples():
    samples = []  # 每条: {question, answer, intent}
    for item in KB:
        intent = item["intent"]
        answer = item["answer"]
        for q in item["questions"]:
            # 原问法
            samples.append({"question": q, "answer": answer, "intent": intent})
            # 扰动扩充：随机加前缀/后缀
            for _ in range(3):
                p = random.choice(PREFIXES)
                s = random.choice(SUFFIXES)
                q2 = (p + q + s).strip("？?")
                samples.append({"question": q2, "answer": answer, "intent": intent})

    # 去重
    seen = set()
    unique = []
    for s in samples:
        if s["question"] not in seen:
            seen.add(s["question"])
            unique.append(s)
    random.shuffle(unique)
    return unique


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    samples = build_samples()

    raw = {
        "kb": KB,
        "samples": samples,
    }
    with open(os.path.join(out_dir, "faq_raw.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)

    # 扁平 csv
    import csv
    with open(os.path.join(out_dir, "faq.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer", "intent"])
        for s in samples:
            w.writerow([s["question"], s["answer"], s["intent"]])

    # 统计
    from collections import Counter
    cnt = Counter(s["intent"] for s in samples)
    print(f"总问答对数: {len(samples)}")
    print("各类别分布:")
    for k, v in cnt.most_common():
        print(f"  {k}: {v}")
    print(f"已写出: faq_raw.json / faq.csv  -> {out_dir}")


if __name__ == "__main__":
    main()

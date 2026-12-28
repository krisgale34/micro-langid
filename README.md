# micro-langid — 零依赖超微 20 语种检测器（< 500 Bytes）

不到 **500 字节**（Python **489 Bytes / 2 行**，JavaScript **499 Bytes / 1 行**）、**零第三方依赖**、支持 **20 种语言**（覆盖 Kaggle [`basilb2s/language-detection`](https://www.kaggle.com/datasets/basilb2s/language-detection/data) 全部 17 种语言 + 中文 / 日语 / 韩语），专为 Cloudflare Workers、AWS Lambda@Edge 等包体积与冷启动敏感的边缘计算节点设计。

---

## 完整代码 / Full Code

### JavaScript（499 Bytes，单行零依赖，可直接贴进 Cloudflare Workers / V8）

```js
L=s=>(s=` ${s.toLowerCase()} `,m=k=0,"[dfy] | th|ea|th|yo/.?é|'e|ai|nt |ous|ur/.?[¿íñó]| lo|do|ien|ue|y /.?[ãêíõ]| o | um|do|eu |m |éd/che|i |no|to |zi/.?[äåö]|tt/[eow]e| z|aa|ij|k |oo/.?[üğış]|bi/.?ü|ch|ei|ich|ie |st /.?[åæø]|eg|hv|kk|og/[Ͱ-Ͽ]/[Ѐ-ӿ]/[؀-ۿ]/[ऀ-ॿ]/[஀-௿]/[ಀ-೿]/[ം-ൿ]/.{0,15}[぀-ヿ]/[一-鿿]/[가-ퟯ]".split`/`.map((g,i)=>(v=s.match(RegExp(`(?=${g})`,"gs"))?.length)>m&&(m=v,k=i*2)),"enfresptitsvnltrdedaelruarhitaknmljazhko".slice(k,k+2))
```

### Python（489 Bytes，2 行零外部依赖）

```python
from re import*
L=lambda s:"enfresptitsvnltrdedaelruarhitaknmljazhko"[max(range(20),key=lambda i:len(findall("(?s)(?="+"[dfy] | th|ea|th|yo/.?é|'e|ai|nt |ous|ur/.?[¿íñó]| lo|do|ien|ue|y /.?[ãêíõ]| o | um|do|eu |m |éd/che|i |no|to |zi/.?[äåö]|tt/[eow]e| z|aa|ij|k |oo/.?[üğış]|bi/.?ü|ch|ei|ich|ie |st /.?[åæø]|eg|hv|kk|og/[Ͱ-Ͽ]/[Ѐ-ӿ]/[؀-ۿ]/[ऀ-ॿ]/[஀-௿]/[ಀ-೿]/[ം-ൿ]/.{0,15}[぀-ヿ]/[一-鿿]/[가-ퟯ]".split("/")[i]+")",f" {s.lower()} ")))*2:][:2]
```

---

## 核心压缩原理 / How It Fits in < 500 Bytes

1. **零宽度重叠前瞻（`(?=...)` Overlapping Lookahead）**：外层统一包装一次 `(?={g})`，让所有 `n-gram` 在每个字符偏移位置允许重叠触发，同时用 `.?[diacritics]` 仅花 2 个字节即为高区分度重音字符赋予 `2×` 权重。
2. **严格 $O(N)$ 线性复杂度 Unicode 区间 + 有界前瞻中日分流**：10 种非拉丁语系通过紧凑 Unicode 码位区间直接路由；日语假名 `.{0,15}[぀-ヿ]`（`16×` 有界前瞻权重）配合中文汉字 `[一-鿿]`，在保持线性时间复杂度、彻底消除长中文文本 $O(N^2)$ 负向前瞻回溯的同时，腾出 `10 Bytes` 预算用于拉丁语种特征。
3. **多序递归正则因子化 + 多起点精确偏移置换（Multi-Start Exact-Offset Local Search）**：`train_pack.py` 在严格 80% 训练集上结合语系混淆对候选、多序最优前后缀/中缀因子化以及 `delete / 1-for-1 / 1-for-2 / 2-for-1` 预算置换，在 `< 500B` 硬上限内搜索高泛化特征组合。

---

## 实测基准 / Benchmark Results

在官方 Kaggle [`basilb2s/language-detection`](https://www.kaggle.com/datasets/basilb2s/language-detection/data)（10,337 条样本，分层 80/20 留出测试集 `random_state=42`）及中日韩留出测试集上的实测结果：

| 评测集 | 样本数 | 语种数 | 总体准确率 (Accuracy) | 宏平均 F1 (Macro-F1) | Python / V8 预测一致性 | V8 推理延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **20 语种留出测试集**（Kaggle 20% + 中/日/韩） | 2,368 | 20 | **93.83%** | **95.05%** | **100.00%** (`2368/2368`) | **8.4 µs/条** (~11.9 万条/秒) |
| **Kaggle 官方留出测试集**（20% Stratified Split） | 2,068 | 17 | **93.04%** | **94.30%** | **100.00%** (`2068/2068`) | **8.4 µs/条** |
| **Kaggle 全量数据集**（Full CSV） | 10,337 | 17 | **92.68%** | **93.86%** | **100.00%** | **8.4 µs/条** |

### 20 语种逐语言明细（Held-Out Test, `N = 2,368`）

| ISO | 语言 | 测试样本数 | 命中数 | Recall | Precision | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ru` | Russian (俄语) | 138 | 138 | 100.00% | 100.00% | **100.00%** |
| `ml` | Malayalam (马拉雅拉姆语) | 119 | 119 | 100.00% | 100.00% | **100.00%** |
| `ar` | Arabic (阿拉伯语) | 107 | 107 | 100.00% | 100.00% | **100.00%** |
| `ko` | Korean (韩语) | 100 | 100 | 100.00% | 100.00% | **100.00%** |
| `ta` | Tamil (泰米尔语) | 94 | 94 | 100.00% | 100.00% | **100.00%** |
| `kn` | Kannada (卡纳达语) | 74 | 74 | 100.00% | 100.00% | **100.00%** |
| `el` | Greek (希腊语) | 73 | 73 | 100.00% | 100.00% | **100.00%** |
| `hi` | Hindi (印地语) | 12 | 12 | 100.00% | 100.00% | **100.00%** |
| `zh` | Chinese (中文) | 100 | 100 | 100.00% | 98.04% | **99.01%** |
| `ja` | Japanese (日语) | 100 | 98 | 98.00% | 100.00% | **98.99%** |
| `nl` | Dutch (荷兰语) | 109 | 105 | 96.33% | 94.59% | **95.45%** |
| `tr` | Turkish (土耳其语) | 95 | 84 | 88.42% | 100.00% | **93.85%** |
| `pt` | Portuguese (葡萄牙语) | 148 | 132 | 89.19% | 95.65% | **92.31%** |
| `da` | Danish (丹麦语) | 86 | 73 | 84.88% | 100.00% | **91.82%** |
| `sv` | Swedish (瑞典语) | 135 | 123 | 91.11% | 92.48% | **91.79%** |
| `fr` | French (法语) | 203 | 192 | 94.58% | 88.07% | **91.21%** |
| `en` | English (英语) | 277 | 264 | 95.31% | 85.16% | **89.95%** |
| `de` | German (德语) | 94 | 75 | 79.79% | 93.75% | **86.21%** |
| `it` | Italian (意大利语) | 140 | 121 | 86.43% | 84.62% | **85.51%** |
| `es` | Spanish (西班牙语) | 164 | 138 | 84.15% | 85.71% | **84.92%** |

---

## 一键复现 / Reproduce

```bash
# 1. 运行评测脚本（校验 < 500 字节上限、Kaggle 留出集/全量集精度与 Python <-> Node.js V8 双端一致性）
python3 benchmark.py

# 2. 从头重新搜索特征与编译 < 500B 双端代码
python3 train_pack.py
```

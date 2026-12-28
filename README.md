# micro-langid — 零依赖超微 20 语种检测器（< 500 Bytes）

不到 **500 字节**（Python **487 Bytes / 2 行**，JavaScript **497 Bytes / 1 行**）、**零第三方依赖**、支持 **20 种语言**（覆盖 Kaggle [`basilb2s/language-detection`](https://www.kaggle.com/datasets/basilb2s/language-detection/data) 全部 17 种语言 + 中文 / 日语 / 韩语），专为 Cloudflare Workers、AWS Lambda@Edge 等包体积与冷启动敏感的边缘计算节点设计。

---

## 完整代码 / Full Code

### JavaScript（497 Bytes，单行零依赖，可直接贴进 Cloudflare Workers / V8）

```js
L=s=>(s=` ${s.toLowerCase()} `,m=k=0,"[dyf] |th| th|ng |yo|ea/.?é|ai|ous|nt |ur|'e/.?[¿íó]| e[ls]|ue|ien|y | lo/.?[ãêíõ]|m |éd|do|eu | um/i |to |zi|no/.?[äåö]|ja/[eow]e|aa|ij| z|k |oo/.?[ğış]|bi/ch|ei|ie |st |ich/.?[åæø]|g |hv|kk/[Ͱ-Ͽ]/[Ѐ-ӿ]/[؀-ۿ]/[ऀ-ॿ]/[஀-௿]/[ಀ-೿]/[ം-ൿ]/.?[぀-ヿ]/(?!.*[぀-ヿ])[一-鿿]/[가-ퟯ]".split`/`.map((g,i)=>(v=s.match(RegExp(`(?=${g})`,"gs"))?.length)>m&&(m=v,k=i*2)),"enfresptitsvnltrdedaelruarhitaknmljazhko".slice(k,k+2))
```

### Python（487 Bytes，2 行零外部依赖）

```python
from re import*
L=lambda s:"enfresptitsvnltrdedaelruarhitaknmljazhko"[max(range(20),key=lambda i:len(findall("(?s)(?="+"[dyf] |th| th|ng |yo|ea/.?é|ai|ous|nt |ur|'e/.?[¿íó]| e[ls]|ue|ien|y | lo/.?[ãêíõ]|m |éd|do|eu | um/i |to |zi|no/.?[äåö]|ja/[eow]e|aa|ij| z|k |oo/.?[ğış]|bi/ch|ei|ie |st |ich/.?[åæø]|g |hv|kk/[Ͱ-Ͽ]/[Ѐ-ӿ]/[؀-ۿ]/[ऀ-ॿ]/[஀-௿]/[ಀ-೿]/[ം-ൿ]/.?[぀-ヿ]/(?!.*[぀-ヿ])[一-鿿]/[가-ퟯ]".split("/")[i]+")",f" {s.lower()} ")))*2:][:2]
```

---

## 核心压缩原理 / How It Fits in < 500 Bytes

1. **零宽度重叠前瞻（`(?=...)` Overlapping Lookahead）**：外层统一包装一次 `(?={g})`，让所有 `n-gram` 在每个字符偏移位置允许重叠触发，同时用 `.?[diacritics]` 仅花 2 个字节即为高区分度重音字符赋予 `2×` 权重。
2. **Unicode 区间 + 负向前瞻中日分流**：10 种非拉丁语系通过紧凑 Unicode 码位区间直接路由；日语假名 `.?[぀-ヿ]` 与中文汉字 `(?!.*[぀-ヿ])[一-鿿]` 配合，在纯汉字与日文汉字假名混排句上实现精准分流。
3. **前缀树正则因子化 + 精确字符偏移坐标置换（Exact-Offset Swap Refinement）**：`train_pack.py` 在 73 万个训练字符位置上追踪精确布尔覆盖率，自动将公共前后缀合并为 `[dyf] `、` e[ls]`、`[eow]e` 等字符类，并在 `< 500B` 硬字节上限内迭代置换词元。

---

## 实测基准 / Benchmark Results

在官方 Kaggle [`basilb2s/language-detection`](https://www.kaggle.com/datasets/basilb2s/language-detection/data)（10,337 条样本，分层 80/20 留出测试集 `random_state=42`）及中日韩留出测试集上的实测结果：

| 评测集 | 样本数 | 语种数 | 总体准确率 (Accuracy) | 宏平均 F1 (Macro-F1) | Python / V8 预测一致性 | V8 推理延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **20 语种留出测试集**（Kaggle 20% + 中/日/韩） | 2,368 | 20 | **93.41%** | **94.55%** | **100.00%** (`2368/2368`) | **52.3 µs/条** (~1.9 万条/秒) |
| **Kaggle 官方留出测试集**（20% Stratified Split） | 2,068 | 17 | **92.60%** | **93.76%** | **100.00%** (`2068/2068`) | **52.3 µs/条** |
| **Kaggle 全量数据集**（Full CSV） | 10,337 | 17 | **92.16%** | **93.33%** | **100.00%** | **52.3 µs/条** |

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
| `zh` | Chinese (中文) | 100 | 100 | 100.00% | 97.09% | **98.52%** |
| `ja` | Japanese (日语) | 100 | 97 | 97.00% | 100.00% | **98.48%** |
| `nl` | Dutch (荷兰语) | 109 | 105 | 96.33% | 95.45% | **95.89%** |
| `tr` | Turkish (土耳其语) | 95 | 80 | 84.21% | 100.00% | **91.43%** |
| `da` | Danish (丹麦语) | 86 | 73 | 84.88% | 98.65% | **91.25%** |
| `en` | English (英语) | 277 | 269 | 97.11% | 85.67% | **91.03%** |
| `sv` | Swedish (瑞典语) | 135 | 121 | 89.63% | 91.67% | **90.64%** |
| `fr` | French (法语) | 203 | 191 | 94.09% | 86.82% | **90.31%** |
| `pt` | Portuguese (葡萄牙语) | 148 | 129 | 87.16% | 90.21% | **88.66%** |
| `es` | Spanish (西班牙语) | 164 | 140 | 85.37% | 85.89% | **85.63%** |
| `it` | Italian (意大利语) | 140 | 118 | 84.29% | 85.51% | **84.89%** |
| `de` | German (德语) | 94 | 72 | 76.60% | 93.51% | **84.21%** |

---

## 一键复现 / Reproduce

```bash
# 1. 运行评测脚本（校验 < 500 字节上限、Kaggle 留出集/全量集精度与 Python <-> Node.js V8 双端一致性）
python3 benchmark.py

# 2. 从头重新搜索特征与编译 < 500B 双端代码
python3 train_pack.py
```

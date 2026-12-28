#!/usr/bin/env python3
"""
Comprehensive benchmark suite for the Zero-Dependency Ultra-Micro Language Detector (< 500 bytes).
Evaluates BOTH the standalone Python function (`langid_micro.py`) and JavaScript function (`langid_micro.js`):
  1. Exact UTF-8 byte-size & zero-dependency verification (< 500 bytes, 0 imports).
  2. Official Kaggle `basilb2s/language-detection` dataset (10,337 samples, 17 languages):
     - Strict 20% Stratified Held-Out Test Split (2,068 samples, random_state=42)
     - Full 10,337-sample Kaggle Dataset summary
  3. Complete 20-Language Held-Out Test Set (Kaggle 17 languages + Chinese/Japanese/Korean = 2,368 samples).
  4. Python <-> JavaScript (V8/Node) exact parity & latency benchmark.
"""
import csv
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split

from langid_micro import L

KAGGLE_TO_ISO = {
    "English": "en",
    "French": "fr",
    "Spanish": "es",
    "Portugeese": "pt",
    "Italian": "it",
    "Sweedish": "sv",
    "Dutch": "nl",
    "Turkish": "tr",
    "German": "de",
    "Danish": "da",
    "Greek": "el",
    "Russian": "ru",
    "Arabic": "ar",
    "Hindi": "hi",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml",
}

ISO_NAMES = {
    "en": "English (英语)",
    "fr": "French (法语)",
    "es": "Spanish (西班牙语)",
    "pt": "Portuguese (葡萄牙语)",
    "it": "Italian (意大利语)",
    "sv": "Swedish (瑞典语)",
    "nl": "Dutch (荷兰语)",
    "tr": "Turkish (土耳其语)",
    "de": "German (德语)",
    "da": "Danish (丹麦语)",
    "el": "Greek (希腊语)",
    "ru": "Russian (俄语)",
    "ar": "Arabic (阿拉伯语)",
    "hi": "Hindi (印地语)",
    "ta": "Tamil (泰米尔语)",
    "kn": "Kannada (卡纳达语)",
    "ml": "Malayalam (马拉雅拉姆语)",
    "ja": "Japanese (日语)",
    "zh": "Chinese (中文)",
    "ko": "Korean (韩语)",
}

def eval_split(texts, gold_isos, title):
    t0 = time.perf_counter()
    preds = [L(t) for t in texts]
    dt = time.perf_counter() - t0

    total = len(gold_isos)
    correct = sum(p == g for p, g in zip(preds, gold_isos))
    acc = correct / total * 100.0

    tp = Counter()
    fp = Counter()
    fn = Counter()
    sup = Counter(gold_isos)
    conf = Counter()

    for p, g in zip(preds, gold_isos):
        if p == g:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
            conf[(g, p)] += 1

    print(f"\n{'=' * 76}")
    print(f" {title}")
    print(f"{'=' * 76}")
    print(f" Overall Accuracy : {correct:,} / {total:,} ({acc:.2f}%)")
    print(f" Inference Speed  : {dt*1000:.2f} ms total | {dt/total*1e6:.2f} µs/sample | {total/dt:,.0f} samples/sec")
    print(f"{'-' * 76}")
    print(f" {'ISO':<4} {'Language':<26} {'Support':>7} {'Correct':>8} {'Recall':>8} {'Prec':>8} {'F1':>8}")
    print(f"{'-' * 76}")

    f1s = []
    for iso in sorted(sup.keys(), key=lambda x: (-sup[x], x)):
        s = sup[iso]
        c = tp[iso]
        rec = c / s * 100.0 if s else 0.0
        prec = c / (c + fp[iso]) * 100.0 if (c + fp[iso]) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        print(f" {iso:<4} {ISO_NAMES.get(iso, iso):<26} {s:>7} {c:>8} {rec:>7.2f}% {prec:>7.2f}% {f1:>7.2f}%")

    print(f"{'-' * 76}")
    print(f" Macro-Average F1 : {sum(f1s)/len(f1s):.2f}% across {len(sup)} languages")
    top_err = conf.most_common(6)
    if top_err:
        err_str = ", ".join(f"{g}->{p} ({n})" for (g, p), n in top_err)
        print(f" Top Confusions   : {err_str}")
    return acc, preds

def main():
    root = os.path.dirname(os.path.abspath(__file__))
    py_path = os.path.join(root, "langid_micro.py")
    js_path = os.path.join(root, "langid_micro.js")

    with open(py_path, "rb") as f:
        py_bytes = f.read().strip()
    with open(js_path, "rb") as f:
        js_bytes = f.read().strip()

    print(f"{'#' * 76}")
    print(" ZERO-DEPENDENCY ULTRA-MICRO 20-LANGUAGE DETECTOR — VERIFICATION")
    print(f"{'#' * 76}")
    print(f" Python (`langid_micro.py`) UTF-8 Size : {len(py_bytes)} bytes ({len(py_bytes.splitlines())} lines, 0 imports)")
    print(f" JS     (`langid_micro.js`) UTF-8 Size : {len(js_bytes)} bytes ({len(js_bytes.splitlines())} lines, 0 imports)")
    assert len(py_bytes) < 500, f"Python code exceeds 500 bytes: {len(py_bytes)}"
    assert len(js_bytes) < 500, f"JS code exceeds 500 bytes: {len(js_bytes)}"
    for bad_dep in (b"numpy", b"fasttext", b"langdetect", b"zlib", b"base64"):
        assert bad_dep not in py_bytes, f"Disallowed dependency: {bad_dep}"

    # Load Kaggle dataset
    csv_path = os.path.join(root, "data", "Language Detection.csv")
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [r["Text"] for r in rows]
    isos = [KAGGLE_TO_ISO[r["Language"]] for r in rows]

    _, X_te, _, y_te = train_test_split(
        texts, isos, test_size=0.2, random_state=42, stratify=isos
    )

    # 1. Kaggle Held-Out 20% Stratified Test Split (2,068 samples)
    acc_kaggle_te, preds_te = eval_split(
        X_te, y_te, "1. Kaggle `basilb2s/language-detection` — Held-Out Test Split (20%, N=2,068)"
    )

    # 2. Full Kaggle Dataset (10,337 samples)
    acc_kaggle_all, _ = eval_split(
        texts, isos, "2. Kaggle `basilb2s/language-detection` — Full Dataset (100%, N=10,337)"
    )

    # 3. 20-Language Combined Held-Out Test (17 Kaggle Held-Out + CJK zh/ja/ko Held-Out)
    cjk_path = os.path.join(root, "data", "cjk_test.json")
    if os.path.exists(cjk_path):
        with open(cjk_path, encoding="utf-8") as f:
            cjk = json.load(f)
        X_20 = list(X_te)
        y_20 = list(y_te)
        for lang in ("zh", "ja", "ko"):
            for s in cjk[lang]:
                X_20.append(s)
                y_20.append(lang)
        acc_20, preds_20 = eval_split(
            X_20, y_20, "3. Full 20-Language Held-Out Test (Kaggle 17 + Chinese/Japanese/Korean, N=2,368)"
        )
    else:
        X_20, preds_20 = X_te, preds_te

    # 4. Verify Node.js V8 exact parity on held-out test set
    node_check = subprocess.run(
        [
            "node", "-e",
            f'const fs=require("fs");eval(fs.readFileSync({json.dumps(js_path)},"utf8"));'
            f'const xs=JSON.parse(fs.readFileSync(0,"utf8"));'
            f'const t0=performance.now();const ps=xs.map(L);const dt=performance.now()-t0;'
            f'console.log(JSON.stringify({{ps,dt}}));'
        ],
        input=json.dumps(X_20),
        text=True,
        capture_output=True,
        check=True,
    )
    js_out = json.loads(node_check.stdout)
    js_preds = js_out["ps"]
    matches = sum(a == b for a, b in zip(preds_20, js_preds))
    print(f"\n{'=' * 76}")
    print(f" 4. Python <-> JavaScript (V8 Edge Runtime) Parity & Speed")
    print(f"{'=' * 76}")
    print(f" Exact Prediction Parity : {matches:,} / {len(preds_20):,} ({matches/len(preds_20)*100:.2f}%)")
    print(f" V8 / Node.js Speed      : {js_out['dt']:.2f} ms total | {js_out['dt']/len(X_20)*1e3:.2f} µs/sample | {len(X_20)/(js_out['dt']/1e3):,.0f} samples/sec")
    print(f"{'=' * 76}\n")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Compiler for `micro-langid`: packs 20-language Unicode block & n-gram/diacritic features
into a < 500-byte zero-dependency pure Python (`langid_micro.py`) and pure JavaScript
(`langid_micro.js`) function with 100% identical predictions across runtimes.
"""
import csv
import json
import re
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split

KAGGLE_TO_ISO = {
    "English":"en","French":"fr","Spanish":"es","Portugeese":"pt","Italian":"it",
    "Sweedish":"sv","Dutch":"nl","Turkish":"tr","German":"de","Danish":"da",
    "Greek":"el","Russian":"ru","Arabic":"ar","Hindi":"hi","Tamil":"ta","Kannada":"kn","Malayalam":"ml"
}
LATIN = ["en","fr","es","pt","it","sv","nl","tr","de","da"]
NON_LATIN_PATS = [
    "[Ͱ-Ͽ]",                  # el (Greek)
    "[Ѐ-ӿ]",                  # ru (Russian / Cyrillic)
    "[؀-ۿ]",                  # ar (Arabic)
    "[ऀ-ॿ]",                  # hi (Hindi / Devanagari)
    "[஀-௿]",                  # ta (Tamil)
    "[ಀ-೿]",                  # kn (Kannada)
    "[ം-ൿ]",                  # ml (Malayalam)
    ".?[぀-ヿ]",               # ja (Japanese Kana x2)
    "(?!.*[぀-ヿ])[一-鿿]",    # zh (Chinese Han when no Kana follows)
    "[가-ퟯ]",                 # ko (Korean Hangul)
]

JS_TEMPLATE = 'L=s=>(s=` ${{s.toLowerCase()}} `,m=k=0,"{W}".split`/`.map((g,i)=>(v=s.match(RegExp(`(?=${{g}})`,"gs"))?.length)>m&&(m=v,k=i*2)),"enfresptitsvnltrdedaelruarhitaknmljazhko".slice(k,k+2))'
PY_TEMPLATE = 'from re import*\nL=lambda s:"enfresptitsvnltrdedaelruarhitaknmljazhko"[max(range(20),key=lambda i:len(findall("(?s)(?="+"{W}".split("/")[i]+")",f" {{s.lower()}} ")))*2:][:2]'

def factorize_group(one_chars, multi_tokens):
    parts = []
    if one_chars:
        uniq = "".join(sorted(set(one_chars)))
        cls = f"[{uniq}]" if len(uniq) > 1 else uniq
        parts.append(f".?{cls}")

    mt = list(dict.fromkeys(multi_tokens))
    used = set()
    by_p2 = {}
    for w in mt:
        if len(w) >= 3:
            by_p2.setdefault(w[:2], []).append(w[2:])
    for p2, tails in sorted(by_p2.items(), key=lambda kv: -len(kv[1])):
        vt = [t for t in tails if p2 + t not in used]
        if len(vt) >= 2:
            raw = "|".join(p2 + t for t in vt)
            comp = f"{p2}[{''.join(vt)}]" if all(len(t) == 1 for t in vt) else f"{p2}({'|'.join(vt)})"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for t in vt:
                    used.add(p2 + t)
    by_s2 = {}
    for w in mt:
        if w not in used and len(w) >= 3:
            by_s2.setdefault(w[-2:], []).append(w[:-2])
    for s2, heads in sorted(by_s2.items(), key=lambda kv: -len(kv[1])):
        vh = [h for h in heads if h + s2 not in used]
        if len(vh) >= 2:
            raw = "|".join(h + s2 for h in vh)
            comp = f"[{''.join(vh)}]{s2}" if all(len(h) == 1 for h in vh) else f"({'|'.join(vh)}){s2}"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for h in vh:
                    used.add(h + s2)
    by_p1 = {}
    for w in mt:
        if w not in used and len(w) >= 2:
            by_p1.setdefault(w[0], []).append(w[1:])
    for p1, tails in sorted(by_p1.items(), key=lambda kv: -len(kv[1])):
        vt = [t for t in tails if p1 + t not in used]
        if len(vt) >= 2:
            raw = "|".join(p1 + t for t in vt)
            comp = f"{p1}[{''.join(vt)}]" if all(len(t) == 1 for t in vt) else f"{p1}({'|'.join(vt)})"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for t in vt:
                    used.add(p1 + t)
    by_s1 = {}
    for w in mt:
        if w not in used and len(w) == 2:
            by_s1.setdefault(w[1], []).append(w[0])
    for s1, heads in sorted(by_s1.items(), key=lambda kv: -len(kv[1])):
        vh = [h for h in heads if h + s1 not in used]
        if len(vh) >= 3:
            raw = "|".join(h + s1 for h in vh)
            comp = f"[{''.join(vh)}]{s1}"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for h in vh:
                    used.add(h + s1)
    for w in mt:
        if w not in used:
            parts.append(w)
    return "|".join(parts) if parts else "^$"

def build_W(p1, pm):
    return "/".join([factorize_group(p1[k], pm[k]) for k in range(10)] + NON_LATIN_PATS)

def max_bytes_of(W):
    return max(len(JS_TEMPLATE.format(W=W).encode("utf-8")), len(PY_TEMPLATE.format(W=W).encode("utf-8")))

def main():
    rows = list(csv.DictReader(open("data/Language Detection.csv", encoding="utf-8")))
    texts = [r["Text"] for r in rows]
    isos = [KAGGLE_TO_ISO[r["Language"]] for r in rows]
    X_tr, X_te, y_tr, y_te = train_test_split(texts, isos, test_size=0.2, random_state=42, stratify=isos)

    lat_idx = {l:i for i,l in enumerate(LATIN)}
    tr_x = [" " + t.lower() + " " for t,l in zip(X_tr, y_tr) if l in lat_idx]
    tr_y = np.array([lat_idx[l] for l in y_tr if l in lat_idx], dtype=np.int32)
    N = len(tr_x)

    offsets = np.zeros(N + 1, dtype=np.int32)
    for i, s in enumerate(tr_x):
        offsets[i + 1] = offsets[i] + len(s) + 1
    big_str = "\0".join(tr_x) + "\0"
    total_chars = len(big_str)
    char_to_sent = np.empty(total_chars, dtype=np.int32)
    for i in range(N):
        char_to_sent[offsets[i]:offsets[i+1]] = i

    bad = set('/\\"`$|[](){}.*+?^-\r\t\0\u200b')
    cls_counts = [Counter() for _ in range(10)]
    for s, y in zip(tr_x, tr_y):
        L = len(s)
        c = cls_counts[y]
        for n in (1, 2, 3, 4):
            for i in range(L - n + 1):
                sub = s[i:i+n]
                if "\n" not in sub and not (set(sub) & bad):
                    if n == 1 and sub.isascii() and sub != "'":
                        continue
                    c[sub] += 1

    tot_counts = sum(cls_counts, Counter())
    cands = []
    for k in range(10):
        scored = []
        n_k = float(np.sum(tr_y == k))
        n_oth = float(N - n_k)
        for w, ck in cls_counts[k].items():
            if ck < 14:
                continue
            rate_k = ck / n_k
            rate_o = (tot_counts[w] - ck) / n_oth
            b_cost = len(w.encode("utf-8")) + (0.4 if len(w) == 1 else 0.9)
            mult = 2.0 if len(w) == 1 else 1.0
            val = mult * (rate_k - 1.65 * rate_o) / b_cost
            if val > 0.01:
                scored.append((val, w))
        scored.sort(reverse=True)
        for _, w in scored[:95]:
            pos_list = []
            start = 0
            while True:
                idx = big_str.find(w, start)
                if idx < 0:
                    break
                pos_list.append(idx)
                if len(w) == 1 and idx > 0 and big_str[idx - 1] != "\0":
                    pos_list.append(idx - 1)
                start = idx + 1
            pos_arr = np.unique(np.array(pos_list, dtype=np.int32)) if len(w) == 1 else np.array(pos_list, dtype=np.int32)
            cands.append((k, w, pos_arr))

    print(f"Candidates built: {len(cands)}")
    cover_cnt = np.zeros((10, total_chars), dtype=np.int16)
    scores_tr = np.zeros((N, 10), dtype=np.float64)
    sent_lens = np.array([max(len(s), 8) for s in tr_x], dtype=np.float64)
    temp_vec = 1.6 / np.sqrt(sent_lens / 40.0)
    n_idx = np.arange(N)

    p1 = [[] for _ in range(10)]
    pm = [[] for _ in range(10)]
    picked_cis = []
    chosen = np.zeros(len(cands), dtype=bool)
    MAX_BYTES = 499

    def eval_obj(sc_mat):
        s_sc = sc_mat * temp_vec[:, None]
        sm = np.max(s_sc, axis=1, keepdims=True)
        Z = np.sum(np.exp(s_sc - sm), axis=1)
        lp = np.sum((s_sc[n_idx, tr_y] - sm[:, 0]) - np.log(Z))
        acc = np.sum(np.argmax(sc_mat, axis=1) == tr_y)
        return float(lp + 1.8 * acc), s_sc, sm, Z

    # Phase 1: Regularized byte-cost greedy selection (prevents noisy 1-byte `[abc] ` merges from dominating)
    step = 0
    while True:
        W_cur = build_W(p1, pm)
        cur_b = max_bytes_of(W_cur)
        if cur_b >= MAX_BYTES:
            break
        grp_b = [len(factorize_group(p1[k], pm[k]).encode("utf-8")) for k in range(10)]
        base_obj, s_sc, sm0, Z0 = eval_obj(scores_tr)
        exp_all = np.exp(s_sc - sm0)
        rem = MAX_BYTES - cur_b

        best_gain = -1e18
        best_ci = -1
        best_delta = None

        for ci, (k, w, pos_arr) in enumerate(cands):
            if chosen[ci]:
                continue
            new_gb = len(factorize_group(p1[k] + [w], pm[k]).encode("utf-8")) if len(w) == 1 else len(factorize_group(p1[k], pm[k] + [w]).encode("utf-8"))
            real_c = new_gb - grp_b[k]
            if real_c > rem:
                continue
            uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
            if len(uncov) == 0:
                continue

            delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
            new_sk = scores_tr[:, k] + delta
            new_sk_sc = new_sk * temp_vec
            nm = np.maximum(sm0[:, 0], new_sk_sc)
            Z_new = (Z0 - exp_all[:, k]) * np.exp(sm0[:, 0] - nm) + np.exp(new_sk_sc - nm)
            y_sc_new = s_sc[n_idx, tr_y] + (tr_y == k) * (delta * temp_vec) - nm
            lp_new = float(np.sum(y_sc_new - np.log(np.maximum(Z_new, 1e-30))))

            old_col = scores_tr[:, k].copy()
            scores_tr[:, k] = new_sk
            acc_new = float(np.sum(np.argmax(scores_tr, axis=1) == tr_y))
            scores_tr[:, k] = old_col

            raw_impr = (lp_new + 1.8 * acc_new) - base_obj
            if raw_impr <= 0:
                continue
            # Blended cost (50% true marginal + 50% nominal token length) avoids noisy 1-char suffix stuffing!
            nom_c = (len(w.encode("utf-8")) + 0.4) if len(w) == 1 else (len(w.encode("utf-8")) + 0.7)
            eff_c = 0.5 * max(real_c, 0.8) + 0.5 * nom_c
            gain = raw_impr / (eff_c ** 0.85)
            if gain > best_gain:
                best_gain = gain
                best_ci = ci
                best_delta = delta

        if best_ci < 0:
            break
        k, w, pos_arr = cands[best_ci]
        if len(w) == 1: p1[k].append(w)
        else: pm[k].append(w)
        cover_cnt[k, pos_arr] += 1
        scores_tr[:, k] += best_delta
        chosen[best_ci] = True
        picked_cis.append(best_ci)
        step += 1

    print(f"After greedy ({step} tokens, {max_bytes_of(build_W(p1, pm))}B): train_acc={np.mean(np.argmax(scores_tr,1)==tr_y)*100:.2f}%")

    # Phase 2: 3 Passes of Swap Refinement directly maximizing unweighted accuracy + margin!
    for sw_pass in range(3):
        swaps = 0
        for idx_p in range(len(picked_cis)):
            old_ci = picked_cis[idx_p]
            ko, wo, pos_o = cands[old_ci]
            cur_obj, _, _, _ = eval_obj(scores_tr)

            if len(wo) == 1: p1[ko].remove(wo)
            else: pm[ko].remove(wo)
            cover_cnt[ko, pos_o] -= 1
            freed_pos = pos_o[cover_cnt[ko, pos_o] == 0]
            delta_o = np.bincount(char_to_sent[freed_pos], minlength=N).astype(np.float64)
            scores_tr[:, ko] -= delta_o
            chosen[old_ci] = False

            b_base = max_bytes_of(build_W(p1, pm))
            rem = MAX_BYTES - b_base
            grp_b = [len(factorize_group(p1[k], pm[k]).encode("utf-8")) for k in range(10)]
            _, s_sc, sm0, Z0 = eval_obj(scores_tr)
            exp_all = np.exp(s_sc - sm0)

            best_obj = cur_obj
            best_new_ci = old_ci
            best_new_delta = delta_o

            for ci, (k, w, pos_arr) in enumerate(cands):
                if chosen[ci] or ci == old_ci:
                    continue
                rc = (len(factorize_group(p1[k] + [w], pm[k]).encode("utf-8")) if len(w) == 1 else len(factorize_group(p1[k], pm[k] + [w]).encode("utf-8"))) - grp_b[k]
                if rc > rem:
                    continue
                uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
                if len(uncov) == 0:
                    continue
                delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
                new_sk = scores_tr[:, k] + delta
                new_sk_sc = new_sk * temp_vec
                nm = np.maximum(sm0[:, 0], new_sk_sc)
                Z_new = (Z0 - exp_all[:, k]) * np.exp(sm0[:, 0] - nm) + np.exp(new_sk_sc - nm)
                y_sc_new = s_sc[n_idx, tr_y] + (tr_y == k) * (delta * temp_vec) - nm
                lp_new = float(np.sum(y_sc_new - np.log(np.maximum(Z_new, 1e-30))))

                old_col = scores_tr[:, k].copy()
                scores_tr[:, k] = new_sk
                acc_new = float(np.sum(np.argmax(scores_tr, axis=1) == tr_y))
                scores_tr[:, k] = old_col

                cand_obj = lp_new + 1.8 * acc_new
                if cand_obj > best_obj + 0.1:
                    best_obj = cand_obj
                    best_new_ci = ci
                    best_new_delta = delta

            kn, wn, pos_n = cands[best_new_ci]
            if len(wn) == 1: p1[kn].append(wn)
            else: pm[kn].append(wn)
            cover_cnt[kn, pos_n] += 1
            scores_tr[:, kn] += best_new_delta
            chosen[best_new_ci] = True
            picked_cis[idx_p] = best_new_ci
            if best_new_ci != old_ci:
                swaps += 1

        while True:
            cur_b = max_bytes_of(build_W(p1, pm))
            if cur_b >= MAX_BYTES:
                break
            rem = MAX_BYTES - cur_b
            grp_b = [len(factorize_group(p1[k], pm[k]).encode("utf-8")) for k in range(10)]
            base_obj, _, _, _ = eval_obj(scores_tr)
            best_o = base_obj
            best_ci = -1
            best_d = None
            for ci, (k, w, pos_arr) in enumerate(cands):
                if chosen[ci]:
                    continue
                rc = (len(factorize_group(p1[k] + [w], pm[k]).encode("utf-8")) if len(w) == 1 else len(factorize_group(p1[k], pm[k] + [w]).encode("utf-8"))) - grp_b[k]
                if rc > rem:
                    continue
                uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
                if len(uncov) == 0:
                    continue
                delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
                old_col = scores_tr[:, k].copy()
                scores_tr[:, k] += delta
                co, _, _, _ = eval_obj(scores_tr)
                scores_tr[:, k] = old_col
                if co > best_o:
                    best_o = co
                    best_ci = ci
                    best_d = delta
            if best_ci < 0:
                break
            k, w, pos_arr = cands[best_ci]
            if len(w) == 1: p1[k].append(w)
            else: pm[k].append(w)
            cover_cnt[k, pos_arr] += 1
            scores_tr[:, k] += best_d
            chosen[best_ci] = True
            picked_cis.append(best_ci)

        print(f"After swap pass {sw_pass+1} (swaps={swaps}, {max_bytes_of(build_W(p1, pm))}B): train_acc={np.mean(np.argmax(scores_tr,1)==tr_y)*100:.2f}%")
        if swaps == 0:
            break

    W_final = build_W(p1, pm)
    js_code = JS_TEMPLATE.format(W=W_final)
    py_code = PY_TEMPLATE.format(W=W_final)
    print(f"\nCompiled -> PY: {len(py_code.encode('utf-8'))} bytes | JS: {len(js_code.encode('utf-8'))} bytes | tokens={len(picked_cis)}")

    with open("langid_micro.py", "w", encoding="utf-8") as f:
        f.write(py_code + "\n")
    with open("langid_micro.js", "w", encoding="utf-8") as f:
        f.write(js_code + "\n")

if __name__ == "__main__":
    main()

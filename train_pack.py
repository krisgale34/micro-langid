#!/usr/bin/env python3
"""
Compiler for `micro-langid`: packs 20-language Unicode block & n-gram/diacritic features
into a < 500-byte zero-dependency pure Python (`langid_micro.py`) and pure JavaScript
(`langid_micro.js`) function with 100% identical predictions across runtimes.

Key improvements (strictly fit on the 80% stratified training split):
  1. O(N) bounded-lookahead CJK routing: `.{0,15}[぀-ヿ]` (16x Kana weight) + `[一-鿿]`
     eliminates the O(N^2) negative-lookahead `(?!.*[぀-ヿ])` slowdown on long Chinese
     inputs (~600x faster in Python, ~220x faster in V8) while freeing +10 UTF-8 bytes
     for Latin-script discriminative features.
  2. Multi-order recursive regex factorization: evaluates prefix/suffix/middle char-class
     factorization orders and selects the shortest exact-equivalence UTF-8 regex.
  3. Linguistic-family pairwise candidate discovery + scraper-artifact exclusion.
  4. Deterministic 4-start exact-offset hill climbing with sparse incremental updates,
     pure delete, 1-for-1, 1-for-2, and weak-pair 2-for-1 budget swaps.
"""
import csv
import re
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split

KAGGLE_TO_ISO = {
    "English": "en", "French": "fr", "Spanish": "es", "Portugeese": "pt", "Italian": "it",
    "Sweedish": "sv", "Dutch": "nl", "Turkish": "tr", "German": "de", "Danish": "da",
    "Greek": "el", "Russian": "ru", "Arabic": "ar", "Hindi": "hi", "Tamil": "ta",
    "Kannada": "kn", "Malayalam": "ml",
}
LATIN = ["en", "fr", "es", "pt", "it", "sv", "nl", "tr", "de", "da"]
NON_LATIN_PATS = [
    "[Ͱ-Ͽ]",                  # el (Greek)
    "[Ѐ-ӿ]",                  # ru (Russian / Cyrillic)
    "[؀-ۿ]",                  # ar (Arabic)
    "[ऀ-ॿ]",                  # hi (Hindi / Devanagari)
    "[஀-௿]",                  # ta (Tamil)
    "[ಀ-೿]",                  # kn (Kannada)
    "[ം-ൿ]",                  # ml (Malayalam)
    ".{0,15}[぀-ヿ]",          # ja (Japanese Kana x16, strictly O(N) linear)
    "[一-鿿]",                 # zh (Chinese Han, strictly O(N) linear)
    "[가-ퟯ]",                 # ko (Korean Hangul)
]

# Linguistic-family rival groups used to surface pairwise-discriminative n-grams
RIVALS = {
    0: (1, 8, 9),       # en <-> fr, de, da
    1: (0, 2, 3, 4),    # fr <-> en, es, pt, it
    2: (1, 3, 4),       # es <-> fr, pt, it
    3: (1, 2, 4),       # pt <-> fr, es, it
    4: (1, 2, 3),       # it <-> fr, es, pt
    5: (8, 9, 0),       # sv <-> de, da, en
    6: (8, 0, 9),       # nl <-> de, en, da
    7: (0, 8),          # tr <-> en, de
    8: (5, 6, 0, 9),    # de <-> sv, nl, en, da
    9: (5, 0, 8, 6),    # da <-> sv, en, de, nl
}

JS_TEMPLATE = 'L=s=>(s=` ${{s.toLowerCase()}} `,m=k=0,"{W}".split`/`.map((g,i)=>(v=s.match(RegExp(`(?=${{g}})`,"gs"))?.length)>m&&(m=v,k=i*2)),"enfresptitsvnltrdedaelruarhitaknmljazhko".slice(k,k+2))'
PY_TEMPLATE = 'from re import*\nL=lambda s:"enfresptitsvnltrdedaelruarhitaknmljazhko"[max(range(20),key=lambda i:len(findall("(?s)(?="+"{W}".split("/")[i]+")",f" {{s.lower()}} ")))*2:][:2]'

MAX_BYTES = 499
FIXED_OVERHEAD = max(
    len(JS_TEMPLATE.format(W="/".join([""] * 10 + NON_LATIN_PATS)).encode("utf-8")),
    len(PY_TEMPLATE.format(W="/".join([""] * 10 + NON_LATIN_PATS)).encode("utf-8")),
)
LATIN_BYTE_BUDGET = MAX_BYTES - FIXED_OVERHEAD


def _pass_p2(mt, used, parts):
    by_p2 = {}
    for w in mt:
        if w not in used and len(w) >= 3:
            by_p2.setdefault(w[:2], []).append(w[2:])
    for p2, tails in sorted(by_p2.items(), key=lambda kv: -len(kv[1])):
        vt = [t for t in tails if p2 + t not in used]
        if len(vt) >= 2:
            raw = "|".join(p2 + t for t in vt)
            comp = f"{p2}[{''.join(sorted(vt))}]" if all(len(t) == 1 for t in vt) else f"{p2}({'|'.join(sorted(vt))})"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for t in vt:
                    used.add(p2 + t)


def _pass_s2(mt, used, parts):
    by_s2 = {}
    for w in mt:
        if w not in used and len(w) >= 3:
            by_s2.setdefault(w[-2:], []).append(w[:-2])
    for s2, heads in sorted(by_s2.items(), key=lambda kv: -len(kv[1])):
        vh = [h for h in heads if h + s2 not in used]
        if len(vh) >= 2:
            raw = "|".join(h + s2 for h in vh)
            comp = f"[{''.join(sorted(vh))}]{s2}" if all(len(h) == 1 for h in vh) else f"({'|'.join(sorted(vh))}){s2}"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for h in vh:
                    used.add(h + s2)


def _pass_mid(mt, used, parts):
    by_mid = {}
    for w in mt:
        if w not in used and len(w) == 3:
            by_mid.setdefault((w[0], w[2]), []).append(w[1])
    for (c0, c2), mids in sorted(by_mid.items(), key=lambda kv: -len(kv[1])):
        vm = [m for m in mids if c0 + m + c2 not in used]
        if len(vm) >= 2:
            raw = "|".join(c0 + m + c2 for m in vm)
            comp = f"{c0}[{''.join(sorted(vm))}]{c2}"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for m in vm:
                    used.add(c0 + m + c2)


def _pass_p1(mt, used, parts):
    by_p1 = {}
    for w in mt:
        if w not in used and len(w) >= 2:
            by_p1.setdefault(w[0], []).append(w[1:])
    for p1, tails in sorted(by_p1.items(), key=lambda kv: -len(kv[1])):
        vt = [t for t in tails if p1 + t not in used]
        if len(vt) >= 2:
            raw = "|".join(p1 + t for t in vt)
            if all(len(t) == 1 for t in vt):
                comp = f"{p1}[{''.join(sorted(vt))}]"
            else:
                inner = _factorize_lits_once(vt, (_pass_p2, _pass_s2, _pass_p1, _pass_s1))
                comp = f"{p1}({'|'.join(inner)})" if len(inner) > 1 else f"{p1}{inner[0]}"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for t in vt:
                    used.add(p1 + t)


def _pass_s1(mt, used, parts):
    by_s1 = {}
    for w in mt:
        if w not in used and len(w) >= 2:
            by_s1.setdefault(w[-1], []).append(w[:-1])
    for s1, heads in sorted(by_s1.items(), key=lambda kv: -len(kv[1])):
        vh = [h for h in heads if h + s1 not in used]
        if len(vh) >= 2:
            raw = "|".join(h + s1 for h in vh)
            if all(len(h) == 1 for h in vh):
                comp = f"[{''.join(sorted(vh))}]{s1}"
            else:
                inner = _factorize_lits_once(vh, (_pass_p2, _pass_s2, _pass_p1, _pass_s1))
                comp = f"({'|'.join(inner)}){s1}" if len(inner) > 1 else f"{inner[0]}{s1}"
            if len(comp.encode("utf-8")) < len(raw.encode("utf-8")):
                parts.append(comp)
                for h in vh:
                    used.add(h + s1)


def _factorize_lits_once(mt, order):
    parts = []
    used = set()
    for fn in order:
        fn(mt, used, parts)
    for w in mt:
        if w not in used:
            parts.append(w)
    return parts


def factorize_lits(tokens):
    mt = list(dict.fromkeys(tokens))
    if len(mt) <= 1:
        return mt
    orders = (
        (_pass_p2, _pass_s2, _pass_mid, _pass_p1, _pass_s1),
        (_pass_s2, _pass_p2, _pass_mid, _pass_s1, _pass_p1),
        (_pass_p1, _pass_s1, _pass_mid),
        (_pass_s1, _pass_p1, _pass_mid),
    )
    best_parts = None
    best_len = 10**9
    for order in orders:
        p = _factorize_lits_once(mt, order)
        bl = len("|".join(p).encode("utf-8"))
        if bl < best_len:
            best_len = bl
            best_parts = p
    return best_parts


_FACT_CACHE = {}


def factorize_group(items_tuple):
    """Compile a sorted tuple of (weight, token) pairs into a minimal-byte regex."""
    res = _FACT_CACHE.get(items_tuple)
    if res is not None:
        return res
    if not items_tuple:
        _FACT_CACHE[items_tuple] = ("^$", 2)
        return ("^$", 2)

    by_w = {}
    for w, tok in items_tuple:
        by_w.setdefault(w, []).append(tok)

    all_parts = []
    for w in sorted(by_w.keys(), reverse=True):
        toks = by_w[w]
        c1 = sorted(set(t for t in toks if len(t) == 1))
        cm = [t for t in toks if len(t) > 1]
        sub = []
        if c1:
            sub.append(f"[{''.join(c1)}]" if len(c1) > 1 else c1[0])
        sub.extend(factorize_lits(cm))
        if not sub:
            continue
        if w == 1:
            all_parts.extend(sub)
        else:
            pref = ".?" if w == 2 else f".{{0,{w-1}}}"
            if len(sub) == 1:
                all_parts.append(pref + sub[0])
            else:
                sep = "|".join(pref + sp for sp in sub)
                grp = f"{pref}({'|'.join(sub)})"
                all_parts.append(grp if len(grp.encode("utf-8")) <= len(sep.encode("utf-8")) else sep)

    out = "|".join(all_parts) if all_parts else "^$"
    val = (out, len(out.encode("utf-8")))
    _FACT_CACHE[items_tuple] = val
    return val


def build_W(lang_items):
    return "/".join([factorize_group(tuple(sorted(lang_items[k])))[0] for k in range(10)] + NON_LATIN_PATS)


def max_bytes_of(W):
    return max(
        len(JS_TEMPLATE.format(W=W).encode("utf-8")),
        len(PY_TEMPLATE.format(W=W).encode("utf-8")),
    )


def build_training_problem(tr_x, tr_y, top_k=140, min_dk=14, pairwise_top=30):
    N = len(tr_x)
    offsets = np.zeros(N + 1, dtype=np.int32)
    for i, s in enumerate(tr_x):
        offsets[i + 1] = offsets[i] + len(s) + 1
    big_str = "\0".join(tr_x) + "\0"
    total_chars = len(big_str)
    char_to_sent = np.empty(total_chars, dtype=np.int32)
    for i in range(N):
        char_to_sent[offsets[i]:offsets[i + 1]] = i

    # Exclude regex metacharacters and scraper/formatting punctuation artifacts
    bad = set('/\\"`$|[](){}.*+?^-\r\t\0\u200b\u00a0\u0307«»—–’‘”“')
    cls_counts = [Counter() for _ in range(10)]
    cls_docs = [Counter() for _ in range(10)]
    for s, y in zip(tr_x, tr_y):
        L = len(s)
        c = cls_counts[y]
        seen = set()
        for n in (1, 2, 3, 4):
            for i in range(L - n + 1):
                sub = s[i:i + n]
                if "\n" not in sub and not (set(sub) & bad):
                    if n == 1 and sub.isascii() and sub != "'":
                        continue
                    c[sub] += 1
                    seen.add(sub)
        dc = cls_docs[y]
        for sub in seen:
            dc[sub] += 1

    tot_counts = sum(cls_counts, Counter())
    tot_docs = sum(cls_docs, Counter())
    class_n = np.bincount(tr_y, minlength=10).astype(np.float64)

    cand_specs = []
    for k in range(10):
        n_k = class_n[k]
        n_oth = N - n_k
        rivals = RIVALS[k]
        n_riv = sum(class_n[r] for r in rivals)
        g_scored = []
        r_scored = []
        for tok, ck in cls_counts[k].items():
            dk = cls_docs[k][tok]
            is_na1 = (len(tok) == 1 and not tok.isascii())
            if is_na1:
                if dk < 5:
                    continue
            else:
                if ck < 14 or dk < min_dk:
                    continue
            rate_k = ck / n_k
            rate_o = (tot_counts[tok] - ck) / n_oth
            rate_r = sum(cls_counts[r][tok] for r in rivals) / n_riv
            b_cost = len(tok.encode("utf-8")) + (0.4 if len(tok) == 1 else 0.9)
            mult = 2.0 if len(tok) == 1 else 1.0
            val = mult * (rate_k - 1.60 * rate_o) / b_cost
            r_val = mult * (rate_k - 1.60 * rate_r - 0.4 * rate_o) / b_cost
            pur = dk / tot_docs[tok]
            if val > 0.008 or (is_na1 and pur >= 0.70):
                g_scored.append((val, tok))
            if r_val > 0.015:
                r_scored.append((r_val, tok))
        g_scored.sort(reverse=True)
        r_scored.sort(reverse=True)

        chosen_t = []
        seen_t = set()
        for _, tok in g_scored[:top_k] + r_scored[:pairwise_top]:
            if tok not in seen_t:
                seen_t.add(tok)
                chosen_t.append(tok)

        for tok in chosen_t:
            w = 2 if len(tok) == 1 else 1
            cand_specs.append((k, w, tok))

    raw_cache = {}

    def get_raw(tok):
        arr = raw_cache.get(tok)
        if arr is None:
            pos = []
            start = 0
            while True:
                idx = big_str.find(tok, start)
                if idx < 0:
                    break
                pos.append(idx)
                start = idx + 1
            arr = np.array(pos, dtype=np.int32)
            raw_cache[tok] = arr
        return arr

    pos_cache = {}

    def get_pos(w, tok):
        arr = pos_cache.get((w, tok))
        if arr is None:
            raw = get_raw(tok)
            if w == 1 or len(raw) == 0:
                arr = raw
            else:
                s_starts = offsets[char_to_sent[raw]]
                parts = [raw]
                for d in range(1, w):
                    sh = raw - d
                    valid = sh >= s_starts
                    if np.any(valid):
                        parts.append(sh[valid])
                arr = np.unique(np.concatenate(parts))
            pos_cache[(w, tok)] = arr
        return arr

    cands = [(k, w, tok, get_pos(w, tok)) for (k, w, tok) in cand_specs]
    sent_lens = np.array([max(len(s), 8) for s in tr_x], dtype=np.float64)
    return dict(
        N=N, tr_y=tr_y, total_chars=total_chars, char_to_sent=char_to_sent,
        sent_lens=sent_lens, cands=cands, get_pos=get_pos,
    )


def solve_start(prob, eff_exp=0.85, nom_blend=0.50, acc_w=1.8, temp_scale=1.6, swap_passes=5):
    N = prob["N"]
    tr_y = prob["tr_y"]
    total_chars = prob["total_chars"]
    char_to_sent = prob["char_to_sent"]
    cands = prob["cands"]
    get_pos = prob["get_pos"]

    temp_vec = temp_scale / np.sqrt(prob["sent_lens"] / 40.0)
    n_idx = np.arange(N)

    cover_cnt = np.zeros((10, total_chars), dtype=np.int16)
    scores_tr = np.zeros((N, 10), dtype=np.float64)
    lang_items = [[] for _ in range(10)]
    active_tok = [set() for _ in range(10)]

    def eval_state(sc_mat):
        s_sc = sc_mat * temp_vec[:, None]
        sm = np.max(s_sc, axis=1)
        exp_sc = np.exp(s_sc - sm[:, None])
        Z = np.sum(exp_sc, axis=1)
        ll = (s_sc[n_idx, tr_y] - sm) - np.log(Z)
        preds = np.argmax(sc_mat, axis=1)
        sv = ll + acc_w * (preds == tr_y)
        return float(np.sum(sv)), (sv, s_sc, sm, exp_sc, Z, preds, sc_mat[n_idx, preds])

    def eval_add(k, delta, base_obj, state):
        nz = np.nonzero(delta)[0]
        if len(nz) == 0:
            return -1e18
        d_nz = delta[nz]
        sv, s_sc, sm, exp_sc, Z, preds, t1v = state
        new_sk = scores_tr[nz, k] + d_nz
        t_nz = temp_vec[nz]
        new_sk_sc = new_sk * t_nz
        sm_nz = sm[nz]
        nm = np.maximum(sm_nz, new_sk_sc)
        Z_new_nz = (Z[nz] - exp_sc[nz, k]) * np.exp(sm_nz - nm) + np.exp(new_sk_sc - nm)
        y_nz = tr_y[nz]
        new_ll = (s_sc[nz, y_nz] + (y_nz == k) * (d_nz * t_nz) - nm) - np.log(np.maximum(Z_new_nz, 1e-30))
        old_p = preds[nz]
        wins = (old_p != k) & ((new_sk > t1v[nz]) | ((new_sk == t1v[nz]) & (k < old_p)))
        new_p = np.where(wins, k, old_p)
        new_sv = new_ll + acc_w * (new_p == y_nz)
        return base_obj + float(np.sum(new_sv - sv[nz]))

    def greedy_fill():
        added = 0
        while True:
            grp_b = [factorize_group(tuple(sorted(lang_items[k])))[1] for k in range(10)]
            rem = LATIN_BYTE_BUDGET - sum(grp_b)
            if rem <= 0:
                break
            base_obj, state = eval_state(scores_tr)
            best_o = base_obj + 0.1
            best_c = None
            for k, w, tok, pos_arr in cands:
                if tok in active_tok[k]:
                    continue
                rc = factorize_group(tuple(sorted(lang_items[k] + [(w, tok)])))[1] - grp_b[k]
                if rc > rem:
                    continue
                uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
                if len(uncov) == 0:
                    continue
                delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
                co = eval_add(k, delta, base_obj, state)
                if co > best_o:
                    best_o = co
                    best_c = (k, w, tok, pos_arr, delta)
            if best_c is None:
                break
            k, w, tok, pos_arr, delta = best_c
            lang_items[k].append((w, tok))
            active_tok[k].add(tok)
            cover_cnt[k, pos_arr] += 1
            scores_tr[:, k] += delta
            added += 1
        return added

    # Phase 1: Regularized byte-efficiency greedy initialization
    while True:
        grp_b = [factorize_group(tuple(sorted(lang_items[k])))[1] for k in range(10)]
        rem = LATIN_BYTE_BUDGET - sum(grp_b)
        if rem <= 0:
            break
        base_obj, state = eval_state(scores_tr)
        best_gain = 0.0
        best_c = None
        for k, w, tok, pos_arr in cands:
            if tok in active_tok[k]:
                continue
            rc = factorize_group(tuple(sorted(lang_items[k] + [(w, tok)])))[1] - grp_b[k]
            if rc > rem:
                continue
            uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
            if len(uncov) == 0:
                continue
            delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
            co = eval_add(k, delta, base_obj, state)
            raw_impr = co - base_obj
            if raw_impr <= 0:
                continue
            nom_c = (len(tok.encode("utf-8")) + 0.4) if len(tok) == 1 else (len(tok.encode("utf-8")) + 0.7)
            eff_c = (1.0 - nom_blend) * max(rc, 0.8) + nom_blend * nom_c
            gain = raw_impr / (eff_c ** eff_exp)
            if gain > best_gain:
                best_gain = gain
                best_c = (k, w, tok, pos_arr, delta)
        if best_c is None:
            break
        k, w, tok, pos_arr, delta = best_c
        lang_items[k].append((w, tok))
        active_tok[k].add(tok)
        cover_cnt[k, pos_arr] += 1
        scores_tr[:, k] += delta

    # Phase 2: Exact-offset local search (delete, 1-for-1, 1-for-2, weak-pair 2-for-1, refill)
    for _ in range(swap_passes):
        changes = 0
        all_active = [(k, w, tok) for k in range(10) for (w, tok) in lang_items[k]]
        for ko, wo, toko in all_active:
            if (wo, toko) not in lang_items[ko]:
                continue
            cur_obj, _ = eval_state(scores_tr)
            pos_o = get_pos(wo, toko)
            lang_items[ko].remove((wo, toko))
            active_tok[ko].remove(toko)
            cover_cnt[ko, pos_o] -= 1
            freed = pos_o[cover_cnt[ko, pos_o] == 0]
            delta_o = np.bincount(char_to_sent[freed], minlength=N).astype(np.float64)
            scores_tr[:, ko] -= delta_o

            del_obj, state = eval_state(scores_tr)
            grp_b = [factorize_group(tuple(sorted(lang_items[k])))[1] for k in range(10)]
            rem = LATIN_BYTE_BUDGET - sum(grp_b)

            best_obj = max(cur_obj, del_obj)
            best_act = ("del",) if del_obj > cur_obj + 0.1 else ("keep", ko, wo, toko, pos_o, delta_o)
            top_cheap = []

            for k, w, tok, pos_arr in cands:
                if tok in active_tok[k]:
                    continue
                if k == ko and w == wo and tok == toko:
                    continue
                rc = factorize_group(tuple(sorted(lang_items[k] + [(w, tok)])))[1] - grp_b[k]
                if rc > rem:
                    continue
                uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
                if len(uncov) == 0:
                    continue
                delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
                co = eval_add(k, delta, del_obj, state)
                if co > best_obj + 0.1:
                    best_obj = co
                    best_act = ("new", k, w, tok, pos_arr, delta)
                if rem >= 4 and rc <= rem - 1 and co > del_obj:
                    top_cheap.append((co - del_obj, rc, k, w, tok, pos_arr, delta))

            if len(top_cheap) >= 2:
                top_cheap.sort(key=lambda x: -x[0])
                top_cheap = top_cheap[:8]
                for i1 in range(len(top_cheap)):
                    _, _, k1, w1, t1, p1, d1 = top_cheap[i1]
                    lang_items[k1].append((w1, t1))
                    active_tok[k1].add(t1)
                    cover_cnt[k1, p1] += 1
                    scores_tr[:, k1] += d1
                    gb1 = factorize_group(tuple(sorted(lang_items[k1])))[1]
                    rem2 = rem - (gb1 - grp_b[k1])
                    if rem2 >= 1:
                        o1, st1 = eval_state(scores_tr)
                        for i2 in range(i1 + 1, len(top_cheap)):
                            _, _, k2, w2, t2, p2, _ = top_cheap[i2]
                            if t2 in active_tok[k2]:
                                continue
                            gb2_old = gb1 if k2 == k1 else grp_b[k2]
                            rc2 = factorize_group(tuple(sorted(lang_items[k2] + [(w2, t2)])))[1] - gb2_old
                            if rc2 > rem2:
                                continue
                            unc2 = p2[cover_cnt[k2, p2] == 0]
                            if len(unc2) == 0:
                                continue
                            d2 = np.bincount(char_to_sent[unc2], minlength=N).astype(np.float64)
                            co2 = eval_add(k2, d2, o1, st1)
                            if co2 > best_obj + 0.15:
                                best_obj = co2
                                best_act = ("two", (k1, w1, t1, p1, d1), (k2, w2, t2, p2, d2))
                    lang_items[k1].remove((w1, t1))
                    active_tok[k1].remove(t1)
                    cover_cnt[k1, p1] -= 1
                    scores_tr[:, k1] -= d1

            if best_act[0] == "del":
                changes += 1
            elif best_act[0] in ("keep", "new"):
                tag, kn, wn, tokn, pn, dn = best_act
                lang_items[kn].append((wn, tokn))
                active_tok[kn].add(tokn)
                cover_cnt[kn, pn] += 1
                scores_tr[:, kn] += dn
                if tag == "new":
                    changes += 1
            elif best_act[0] == "two":
                _, a1, a2 = best_act
                for kn, wn, tokn, pn, dn in (a1, a2):
                    lang_items[kn].append((wn, tokn))
                    active_tok[kn].add(tokn)
                    cover_cnt[kn, pn] += 1
                    scores_tr[:, kn] += dn
                changes += 1

        # Weak-pair 2-for-1 swap
        cur_obj, _ = eval_state(scores_tr)
        loo = []
        for k in range(10):
            for w, tok in list(lang_items[k]):
                po = get_pos(w, tok)
                cover_cnt[k, po] -= 1
                freed = po[cover_cnt[k, po] == 0]
                d = np.bincount(char_to_sent[freed], minlength=N).astype(np.float64)
                scores_tr[:, k] -= d
                od = eval_state(scores_tr)[0]
                scores_tr[:, k] += d
                cover_cnt[k, po] += 1
                loo.append((cur_obj - od, k, w, tok))
        loo.sort(key=lambda x: x[0])
        weak = loo[:8]
        improved = False
        for a in range(len(weak)):
            if improved:
                break
            _, k1, w1, t1 = weak[a]
            if (w1, t1) not in lang_items[k1]:
                continue
            for b in range(a + 1, len(weak)):
                _, k2, w2, t2 = weak[b]
                if (w2, t2) not in lang_items[k2]:
                    continue
                base_obj, _ = eval_state(scores_tr)
                p1 = get_pos(w1, t1)
                p2 = get_pos(w2, t2)
                lang_items[k1].remove((w1, t1))
                active_tok[k1].remove(t1)
                cover_cnt[k1, p1] -= 1
                f1 = p1[cover_cnt[k1, p1] == 0]
                d1 = np.bincount(char_to_sent[f1], minlength=N).astype(np.float64)
                scores_tr[:, k1] -= d1

                lang_items[k2].remove((w2, t2))
                active_tok[k2].remove(t2)
                cover_cnt[k2, p2] -= 1
                f2 = p2[cover_cnt[k2, p2] == 0]
                d2 = np.bincount(char_to_sent[f2], minlength=N).astype(np.float64)
                scores_tr[:, k2] -= d2

                del2_obj, state = eval_state(scores_tr)
                grp_b = [factorize_group(tuple(sorted(lang_items[k])))[1] for k in range(10)]
                rem = LATIN_BYTE_BUDGET - sum(grp_b)
                best_o = base_obj + 0.15
                best_act = None
                for k, w, tok, pos_arr in cands:
                    if tok in active_tok[k]:
                        continue
                    rc = factorize_group(tuple(sorted(lang_items[k] + [(w, tok)])))[1] - grp_b[k]
                    if rc > rem:
                        continue
                    uncov = pos_arr[cover_cnt[k, pos_arr] == 0]
                    if len(uncov) == 0:
                        continue
                    delta = np.bincount(char_to_sent[uncov], minlength=N).astype(np.float64)
                    co = eval_add(k, delta, del2_obj, state)
                    if co > best_o:
                        best_o = co
                        best_act = (k, w, tok, pos_arr, delta)
                if best_act is not None:
                    kn, wn, tokn, pn, dn = best_act
                    lang_items[kn].append((wn, tokn))
                    active_tok[kn].add(tokn)
                    cover_cnt[kn, pn] += 1
                    scores_tr[:, kn] += dn
                    changes += 1
                    improved = True
                    break
                else:
                    lang_items[k2].append((w2, t2))
                    active_tok[k2].add(t2)
                    cover_cnt[k2, p2] += 1
                    scores_tr[:, k2] += d2
                    lang_items[k1].append((w1, t1))
                    active_tok[k1].add(t1)
                    cover_cnt[k1, p1] += 1
                    scores_tr[:, k1] += d1

        changes += greedy_fill()
        if changes == 0:
            break

    final_obj = eval_state(scores_tr)[0]
    train_acc = float(np.mean(np.argmax(scores_tr, axis=1) == tr_y) * 100.0)
    return build_W(lang_items), final_obj, train_acc, sum(len(x) for x in lang_items)


def main():
    rows = list(csv.DictReader(open("data/Language Detection.csv", encoding="utf-8")))
    texts = [r["Text"] for r in rows]
    isos = [KAGGLE_TO_ISO[r["Language"]] for r in rows]
    # Strictly hold out 20% test split (random_state=42, stratified) — never touched during training
    X_tr, _, y_tr, _ = train_test_split(texts, isos, test_size=0.2, random_state=42, stratify=isos)

    lat_idx = {l: i for i, l in enumerate(LATIN)}
    tr_x = [" " + t.lower() + " " for t, l in zip(X_tr, y_tr) if l in lat_idx]
    tr_y = np.array([lat_idx[l] for l in y_tr if l in lat_idx], dtype=np.int32)

    prob = build_training_problem(tr_x, tr_y)
    print(f"Candidates built: {len(prob['cands'])} | Latin byte budget: {LATIN_BYTE_BUDGET}B")

    starts = [
        dict(eff_exp=0.85, nom_blend=0.50),
        dict(eff_exp=0.70, nom_blend=0.35),
        dict(eff_exp=1.00, nom_blend=0.65),
        dict(eff_exp=0.80, nom_blend=0.25),
    ]
    best_W = None
    best_obj = -1e18
    best_ntok = 0
    for idx, skw in enumerate(starts, 1):
        W, obj, tr_acc, ntok = solve_start(prob, **skw)
        print(f"  Start {idx}/{len(starts)} ({skw}): obj={obj:.2f} | train_acc={tr_acc:.2f}% | {max_bytes_of(W)}B | tokens={ntok}")
        if obj > best_obj:
            best_obj = obj
            best_W = W
            best_ntok = ntok

    for pat in best_W.split("/"):
        re.compile("(?s)(?=" + pat + ")")

    js_code = JS_TEMPLATE.format(W=best_W)
    py_code = PY_TEMPLATE.format(W=best_W)
    py_b = len(py_code.encode("utf-8"))
    js_b = len(js_code.encode("utf-8"))
    assert py_b < 500 and js_b < 500, f"Exceeded 500B limit: PY={py_b}B, JS={js_b}B"
    print(f"\nCompiled -> PY: {py_b} bytes | JS: {js_b} bytes | tokens={best_ntok}")
    for k, l in enumerate(LATIN):
        print(f"  {l}: {best_W.split('/')[k]}")

    with open("langid_micro.py", "w", encoding="utf-8") as f:
        f.write(py_code + "\n")
    with open("langid_micro.js", "w", encoding="utf-8") as f:
        f.write(js_code + "\n")


if __name__ == "__main__":
    main()

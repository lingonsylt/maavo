#!/usr/bin/env python3
"""M8.1 summary: DFlash2 acceptance tables, projections. usage: python3 -I m8_1_summary.py <results dir bench/results/m8.1/ud-iq2_xxs> [names...]
Reads gen_<name>.tsv written by `maavo-ref --dflash-study gen` (columns: p token L_<V>... Lplain_<V>... conf1..confK)."""
import csv, glob, os, sys, math

TYPES = {"chat": ["chat_1", "chat_2", "chat_3"], "code": ["code_1", "code_2", "code_3"],
         "math": ["math_1", "math_2", "math_3"], "multilingual": ["ml_de", "ml_sv", "ml_zh"]}
# plan section 7 (M3.8): measured per-pass times of the verify window on UD-IQ2_XXS, ms, N = 1..4
PASS_MEASURED = {1: 8.462, 2: 11.165, 3: 14.260, 4: 16.899}
# M5.1 report, IQ2_XXS, full head, E[accepted+1] for k = 1..4 drafts (verify window N = k+1)
MTP_E = {"chat": [1.770, 2.318, 2.689, 2.952], "code": [1.808, 2.433, 2.902, 3.262],
         "math": [1.934, 2.779, 3.534, 4.196], "multilingual": [1.824, 2.460, 2.939, 3.298]}
MTP_STEP_MS = 0.25  # M5.2: about 0.25 ms per MTP token step (plan section 7)


def pass_ms(n, curve):
    if curve == "flat":
        return PASS_MEASURED[1]
    if n in PASS_MEASURED:
        return PASS_MEASURED[n]
    return PASS_MEASURED[4] + (PASS_MEASURED[4] - PASS_MEASURED[3]) * (n - 4)  # ESTIMATE: N>4 never measured


def load(d, names):
    rows = []
    hdr = None
    for n in names:
        f = os.path.join(d, f"gen_{n}.tsv")
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            r = csv.reader(fh, delimiter="\t")
            hdr = next(r)
            for x in r:
                rows.append(dict(zip(hdr, x)))
    return rows, hdr


def E_of(Ls, N):  # E[accepted+1] for verify window N
    return 1.0 + sum(min(L, N - 1) for L in Ls) / len(Ls)


def main():
    d = sys.argv[1]
    names = sys.argv[2:]
    types = {t: [n for n in v if os.path.exists(os.path.join(d, f"gen_{n}.tsv"))] for t, v in TYPES.items()}
    if names:
        types = {"selected": names}
    data = {}
    for t, ns in types.items():
        rows, hdr = load(d, ns)
        if rows:
            data[t] = (rows, hdr, ns)
    K = None
    for t, (rows, hdr, ns) in data.items():
        K = sum(1 for h in hdr if h.startswith("conf"))
    heads = [int(h[2:]) for h in data[next(iter(data))][1] if h.startswith("L_")]
    full = max(heads)
    B = K + 1
    print(f"# DFlash2 acceptance ({d}); K={K} drafts per block (trained block {B}); positions per type:",
          ", ".join(f"{t} {len(v[0])} ({','.join(v[2])})" for t, v in data.items()))
    print("\n## E[accepted+1] by verify window N (full head, selector walk; plain argmax in brackets), vs MTP (M5.1, k=N-1)\n")
    print("| type | " + " | ".join(f"N={n}" for n in range(2, B + 1)) + " |")
    print("|---|" + "---|" * (B - 1))
    E = {}
    for t, (rows, hdr, ns) in data.items():
        Ls = [int(r[f"L_{full}"]) for r in rows]
        Lp = [int(r[f"Lplain_{full}"]) for r in rows]
        E[t] = {n: E_of(Ls, n) for n in range(2, B + 1)}
        print(f"| {t} DFlash2 | " + " | ".join(f"{E_of(Ls, n):.3f} ({E_of(Lp, n):.3f})" for n in range(2, B + 1)) + " |")
        if t in MTP_E:
            print(f"| {t} MTP (M5.1) | " + " | ".join(f"{MTP_E[t][n - 2]:.3f}" if n - 2 < 4 else "-" for n in range(2, B + 1)) + " |")
    print("\n## P(accepted = a) at the full window (a leading drafts accepted, K drafts)\n")
    print("| type | " + " | ".join(f"a={a}" for a in range(K + 1)) + " | mean accepted | ±1 s.e. (positions independent: understated) |")
    print("|---|" + "---|" * (K + 3))
    for t, (rows, hdr, ns) in data.items():
        Ls = [int(r[f"L_{full}"]) for r in rows]
        m = sum(Ls) / len(Ls)
        sd = math.sqrt(sum((x - m) ** 2 for x in Ls) / (len(Ls) - 1) / len(Ls))
        print(f"| {t} | " + " | ".join(f"{100.0 * Ls.count(a) / len(Ls):.1f}%" for a in range(K + 1)) + f" | {m:.3f} | {sd:.3f} |")
    print("\n## Reduced candidate vocabulary (the head restricted to the V most frequent tokens), E[accepted+1] at N=4 / N=8\n")
    print("| type | " + " | ".join(f"V={v if v != full else 'full'}" for v in heads) + " |")
    print("|---|" + "---|" * len(heads))
    for t, (rows, hdr, ns) in data.items():
        cells = []
        for v in heads:
            Ls = [int(r[f"L_{v}"]) for r in rows]
            cells.append(f"{E_of(Ls, 4):.3f} / {E_of(Ls, B):.3f}")
        print(f"| {t} | " + " | ".join(cells) + " |")

    # projections ------------------------------------------------------------------------
    TD = [0.0, 0.6, 1.2, 2.0]
    print("\n## Projected tok/s, UD-IQ2_XXS (plain 8.462 ms/token = %.1f tok/s). Verify-pass curve: measured N=1..4, N>4 extrapolated (ESTIMATE); draft cost per round in ms is a parameter (not measured on the GPU)\n" % (1000 / PASS_MEASURED[1]))
    for curve in ("measured", "flat"):
        label = "measured curve (N>4 extrapolated +%.3f ms/token)" % (PASS_MEASURED[4] - PASS_MEASURED[3]) if curve == "measured" else "FLAT curve (every N costs the N=1 pass: upper bound, not achievable so far)"
        print(f"### {label}\n")
        print("| type | draft ms | best fixed N | tok/s | N=2 | N=3 | N=4 | N=6 | N=8 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for t in data:
            for td in TD:
                tps = {n: E[t][n] * 1000 / (pass_ms(n, curve) + td) for n in range(2, B + 1)}
                bn = max(tps, key=tps.get)
                print(f"| {t} | {td} | {bn} | {tps[bn]:.1f} | " + " | ".join(f"{tps[n]:.1f}" for n in (2, 3, 4, 6, 8) if n <= B) + " |")
        print()
    print("### MTP with the same method (k drafts, window N=k+1, draft cost k x %.2f ms, measured curve, full head): the formula, not a measurement\n" % MTP_STEP_MS)
    print("| type | best k | tok/s | k=1 | k=2 | k=3 |")
    print("|---|---|---|---|---|---|")
    for t in data:
        if t not in MTP_E:
            continue
        tps = {k: MTP_E[t][k - 1] * 1000 / (pass_ms(k + 1, "measured") + k * MTP_STEP_MS) for k in (1, 2, 3)}
        bk = max(tps, key=tps.get)
        print(f"| {t} | {bk} | {tps[bk]:.1f} | " + " | ".join(f"{tps[k]:.1f}" for k in (1, 2, 3)) + " |")
    print("\nM5.2 measured MTP speedups over plain (V=32768 draft head, adaptive k, thinking on): chat +19.6%, code +21.5%, multilingual +22.0%, math +49.5% (118.0-118.4 tok/s plain), i.e. about 141 / 144 / 144 / 177 tok/s.\n")

    # confidence-adaptive window --------------------------------------------------------
    print("### Confidence-adaptive window (the selector's own confidence: draft only while conf >= p_min; N = drafts+1), measured curve, draft cost 1.2 ms\n")
    PM = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]
    print("| type | " + " | ".join(f"p_min {p}" for p in PM) + " |")
    print("|---|" + "---|" * len(PM))
    for t, (rows, hdr, ns) in data.items():
        cells = []
        for pm in PM:
            toks = tm = 0.0
            nd = 0.0
            for r in rows:
                L = int(r[f"L_{full}"])
                m = 0
                for j in range(1, K + 1):
                    if float(r[f"conf{j}"]) >= pm:
                        m += 1
                    else:
                        break
                toks += 1 + min(L, m)
                tm += pass_ms(m + 1, "measured") + 1.2
                nd += m
            n = len(rows)
            cells.append(f"{toks / tm * 1000:.1f} (E {toks / n:.2f}, {nd / n:.1f} drafts)")
        print(f"| {t} | " + " | ".join(cells) + " |")


    # per prompt + V=32768 projections + draft cost -------------------------------------
    print("\n## Per prompt, full head: E[accepted+1] at N=2 / 4 / 8\n")
    print("| prompt | positions | N=2 | N=4 | N=8 |")
    print("|---|---|---|---|---|")
    for t, (rows, hdr, ns) in data.items():
        for n in ns:
            rr = [r for r in load(d, [n])[0]]
            Ls = [int(r[f"L_{full}"]) for r in rr]
            print(f"| {n} | {len(Ls)} | {E_of(Ls, 2):.3f} | {E_of(Ls, 4):.3f} | {E_of(Ls, B):.3f} |")
    v32 = 32768 if 32768 in heads else None
    if v32:
        print("\n## Same projection with the reduced V=32768 candidate head (the M5.2 default draft head), measured curve, draft cost 1.2 ms\n")
        print("| type | best fixed N | tok/s | E at that N | N=2 | N=3 | N=4 | N=5 |")
        print("|---|---|---|---|---|---|---|---|")
        for t, (rows, hdr, ns) in data.items():
            Ls = [int(r[f"L_{v32}"]) for r in rows]
            tps = {n: E_of(Ls, n) * 1000 / (pass_ms(n, "measured") + 1.2) for n in range(2, B + 1)}
            bn = max(tps, key=tps.get)
            print(f"| {t} | {bn} | {tps[bn]:.1f} | {E_of(Ls, bn):.3f} | " + " | ".join(f"{tps[n]:.1f}" for n in (2, 3, 4, 5)) + " |")
    print("\n## Draft cost per round, from the files (bytes) and the model dimensions (MACs)\n")
    LAY, FC, SELH, INJ_W = 262231040, 22282240, 557056, 22282240 + 5 * 2 * 557056
    MAC_TOK = 5 * (2048 * 2048 * 2 + 2048 * 256 * 2 + 2 * 2048 * 512 + 3 * 2048 * 6144)
    print("MACs per block token (5 layers, all matrices): %.3f M; block of 8: %.3f GMAC = %.3f GFLOP; injection per accepted token: %.3f M MAC (fc + wk/wv)" % (MAC_TOK / 1e6, 8 * MAC_TOK / 1e9, 16 * MAC_TOK / 1e9, (10240 * 2048 + 5 * 2 * 2048 * 256) / 1e6))
    print("\n| head | head bytes (IQ2_XXS Q5_K 1408 B/row / IQ4_XS Q6_K 1680 B/row) | bytes per round IQ2 (layers + sel_hidden + head + injection) | ideal ms at 616 GB/s | head GFLOP (7 rows) |")
    print("|---|---|---|---|---|")
    for V in (4096, 8192, 16384, 32768, 248320):
        h2, h4 = V * 1408, V * 1680
        tot = LAY + SELH + h2 + INJ_W
        print(f"| V={V} | {h2 / 1e6:.1f} MB / {h4 / 1e6:.1f} MB | {tot / 1e6:.1f} MB | {tot / 616e9 * 1e3:.3f} | {2 * 7 * V * 2048 / 1e9:.2f} |")
    print("\nFor comparison one MTP draft step (M5.1): 47.96 MB (IQ2_XXS block) + head; k=3 at V=32768 = 3 x (47.96 + 46.1) = 282 MB in 3 dependent steps.")

if __name__ == "__main__":
    main()

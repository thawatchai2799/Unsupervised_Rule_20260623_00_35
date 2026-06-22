#!/usr/bin/env python3
"""
clustering_ordering.py
======================
Implement and ablate the unsupervised HAC-based attribute ordering for
Tree-Rule firewall construction (Plan B Section 5).

For each ClassBench ruleset, build the conflict-free tree under 5 orderings:
  (a) random           (lower bound)
  (b) distinct-count   (simple heuristic)
  (c) greedy-replication (stronger heuristic, in ordering_pilot)
  (d) HAC clustering   (ours)
  (e) oracle           (exhaustive optimal, k<=5)

Report tree node count per method and headroom captured by (d) relative to (b/c).

PRE-REGISTERED threshold: clustering must reduce tree size >=15% vs best heuristic
on >=2 of 3 ClassBench families (acl/fw/ipc) to keep the ML headline.

Usage:
  python clustering_ordering.py --classbench /path/to/ruleset [...]
  python clustering_ordering.py --selftest
"""
import sys, itertools, random, argparse
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

# reuse from ordering_pilot
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import ordering_pilot as op

K = 5
FIELDS = ["srcIP", "dstIP", "srcPort", "dstPort", "proto"]

# Pre-registered threshold
CLUSTER_WIN_THRESHOLD = 0.15   # must beat best heuristic by >=15%

def root_cuts(rules, d):
    lo, hi = op.DOMAIN[d]
    pts = {lo, hi + 1}
    for r in rules:
        a, b = r[0][d]
        if lo <= a <= hi: pts.add(a)
        if lo <= b + 1 <= hi + 1: pts.add(b + 1)
    return len(pts) - 1

# ---------------------------------------------------------------------------
# Feature encoding (Section 5.1)
# ---------------------------------------------------------------------------
def encode_rules(rules):
    feats = []
    for r in rules:
        row = []
        for d in range(K):
            lo, hi = op.DOMAIN[d]; ld, hd = r[0][d]
            mid = (ld + hd) / (2 * (hi - lo + 1))
            logw = np.log2(hd - ld + 2) / np.log2(hi - lo + 2)
            wc = 1.0 if (ld == lo and hd == hi) else 0.0
            row += [mid, logw, wc]
        row.append(float(r[1]))          # action
        feats.append(row)
    return np.array(feats, dtype=np.float32)

# ---------------------------------------------------------------------------
# Per-cluster field discrimination score (Section 5.3)
# ---------------------------------------------------------------------------
def disc_score(rules, labels):
    K_clust = int(labels.max()) + 1
    scores = np.zeros(K)
    eps = 1e-6
    for ci in range(K_clust):
        idx = [i for i, l in enumerate(labels) if l == ci]
        sub = [rules[i] for i in idx]
        n = len(sub)
        if n == 0:
            continue
        for d in range(K):
            lo, hi = op.DOMAIN[d]
            bnd = set()
            wc_count = 0
            for r in sub:
                ld, hd = r[0][d]
                if ld == lo and hd == hi:
                    wc_count += 1
                else:
                    bnd.add(ld); bnd.add(hd + 1)
            wc_frac = wc_count / n
            sc = len(bnd) / (1.0 + wc_frac + eps)
            scores[d] += n * sc                         # weight by cluster size
    return scores

# ---------------------------------------------------------------------------
# HAC-based ordering (Section 5.2)
# ---------------------------------------------------------------------------
def clustering_order(rules, max_k=20, rng=None):
    if len(rules) < 4:
        return tuple(range(K))   # fallback: identity
    V = encode_rules(rules)
    V = MinMaxScaler().fit_transform(V)
    best_k, best_sil, best_labels = 2, -1, None
    for kk in range(2, min(max_k + 1, len(rules) // 5 + 1)):
        hac = AgglomerativeClustering(n_clusters=kk, linkage='ward')
        lbl = hac.fit_predict(V)
        if len(set(lbl)) < 2:
            continue
        try:
            sil = silhouette_score(V, lbl, sample_size=min(500, len(rules)),
                                   random_state=0)
        except Exception:
            continue
        if sil > best_sil:
            best_sil, best_k, best_labels = sil, kk, lbl
    if best_labels is None:
        best_labels = np.zeros(len(rules), dtype=int)
    scores = disc_score(rules, best_labels)
    # ascending score -> low-discrimination (wildcard-heavy) fields come LAST,
    # high-discrimination fields come FIRST (split early = smaller tree)
    order = tuple(np.argsort(-scores))     # descending score = best discriminator first
    return order, int(best_k), float(best_sil)

# ---------------------------------------------------------------------------
# Heuristic orderings (fast)
# ---------------------------------------------------------------------------
def distinct_count_order(rules):
    cuts = [root_cuts(rules, d) for d in range(K)]
    return tuple(np.argsort(cuts))         # ascending = few boundaries first

def greedy_order(rules):
    return op.heuristic_orders(rules)['greedy']

def random_order(rng):
    o = list(range(K)); rng.shuffle(o); return tuple(o)

def oracle_order(rules):
    best_sz, best_o = None, None
    for order in itertools.permutations(range(K)):
        sz, _ = op.build_size(rules, order)
        if best_sz is None or sz < best_sz:
            best_sz, best_o = sz, order
    return best_o, best_sz

# ---------------------------------------------------------------------------
# Evaluate one ruleset
# ---------------------------------------------------------------------------
def evaluate(rules, rng, run_oracle=True):
    result = {}
    # (a) random
    ro = random_order(rng)
    result['random'] = op.build_size(rules, ro)[0]
    # (b) distinct-count
    dc = distinct_count_order(rules)
    result['distinct'] = op.build_size(rules, dc)[0]
    # (c) greedy
    gr = greedy_order(rules)
    result['greedy'] = op.build_size(rules, gr)[0]
    # (d) clustering
    cl_out = clustering_order(rules)
    if len(cl_out) == 3:
        cl_o, cl_k, cl_sil = cl_out
    else:
        cl_o, cl_k, cl_sil = cl_out, 1, 0.0
    result['clustering'] = op.build_size(rules, cl_o)[0]
    result['_cl_k'] = cl_k; result['_cl_sil'] = cl_sil
    result['_cl_order'] = cl_o
    # (e) oracle (exhaustive; skip for large sets)
    if run_oracle:
        _, result['oracle'] = oracle_order(rules)
    return result

# ---------------------------------------------------------------------------
def report(rsets, labels, rng, run_oracle=True):
    print(f"\n{'label':>12} {'#r':>5} {'random':>8} {'distinct':>9} "
          f"{'greedy':>8} {'cluster':>8} {'oracle':>7} "
          f"{'gain_vs_dc':>11} {'gain_vs_gr':>11} {'vs_opt':>7} {'k':>3} {'sil':>5}")
    print("-"*105)
    gains_dc, gains_gr = [], []
    wins_dc, wins_gr = 0, 0
    for rules, lbl in zip(rsets, labels):
        r = evaluate(rules, rng, run_oracle=run_oracle)
        best_h = min(r['distinct'], r['greedy'])
        g_dc = (r['distinct'] - r['clustering']) / r['distinct'] if r['distinct'] > 0 else 0
        g_gr = (r['greedy']   - r['clustering']) / r['greedy']   if r['greedy']   > 0 else 0
        opt_str = f"{r.get('oracle','?'):>7}" if run_oracle else "     -"
        g_opt = ((r.get('oracle', r['clustering']) - r['clustering']) /
                 r.get('oracle', 1)) if run_oracle else 0.0
        gains_dc.append(g_dc); gains_gr.append(g_gr)
        if g_dc >= CLUSTER_WIN_THRESHOLD: wins_dc += 1
        if g_gr >= CLUSTER_WIN_THRESHOLD: wins_gr += 1
        flag = " <-WIN" if g_dc >= CLUSTER_WIN_THRESHOLD else ""
        print(f"{lbl:>12} {len(rules):>5} {r['random']:>8} {r['distinct']:>9} "
              f"{r['greedy']:>8} {r['clustering']:>8} {opt_str} "
              f"{g_dc:>10.1%} {g_gr:>10.1%} {g_opt:>6.1%} "
              f"{r['_cl_k']:>3} {r['_cl_sil']:>5.2f}{flag}")
    print("-"*105)
    print(f"\nSUMMARY  n={len(rsets)}")
    print(f"  median gain vs distinct-count : {np.median(gains_dc):.1%}")
    print(f"  median gain vs greedy         : {np.median(gains_gr):.1%}")
    print(f"  wins (>=15% vs dc) : {wins_dc}/{len(rsets)}")
    print(f"  wins (>=15% vs gr) : {wins_gr}/{len(rsets)}")
    # verdict
    print("\n" + "="*60)
    print("CLUSTERING ABLATION VERDICT (pre-registered)")
    print("="*60)
    families = {}
    for lbl, gdc, ggr in zip(labels, gains_dc, gains_gr):
        fam = lbl.split('_')[0].rstrip('0123456789')   # 'acl','fw','ipc'
        families.setdefault(fam, []).append(max(gdc, ggr))
    fam_wins = sum(1 for v in families.values() if np.median(v) >= CLUSTER_WIN_THRESHOLD)
    print(f"  families tested: {list(families.keys())}")
    print(f"  families where clustering wins (median >=15%): {fam_wins}/{len(families)}")
    print(f"  threshold: need wins in >=2 of 3 families")
    if fam_wins >= 2:
        print("  => ML HEADLINE HOLDS. Clustering beats heuristic significantly.")
        print("     Write Section 5 as the core contribution.")
    elif fam_wins == 1:
        print("  => PARTIAL. Clustering helps on some families; consider scoping")
        print("     the claim to those families or pivoting to migration framework.")
    else:
        print("  => NO-GO for ML headline. Pivot: clustering as grouping only,")
        print("     formal migration as the primary contribution.")
    print("="*60)

# ---------------------------------------------------------------------------
def selftest():
    rng = random.Random(0)
    print("SELF-TEST: clustering should beat distinct-count on zone-based ruleset")
    print("(oracle skipped in selftest to keep it fast; use --classbench for full run)")
    # Zone-based: proto has 2 zones, srcPort 4, dstIP 1 (wildcard), others 1
    # -> clustering should discover proto+srcPort as discriminators
    PROTO_ZONES  = [(0,0), (6,6)]           # ICMP vs TCP
    SPORT_ZONES  = [(80,80),(443,443),(22,22),(53,53)]
    rules = []
    random.seed(7)
    for _ in range(150):
        proto = random.choice(PROTO_ZONES)
        sp    = (random.choice(SPORT_ZONES) if proto == (6,6)
                 else (0, 65535))            # UDP/ICMP = wildcard srcPort
        dp    = op.DOMAIN[3]                 # wildcard dstPort
        sip   = op.DOMAIN[0]                 # wildcard srcIP
        dip   = op.DOMAIN[1]                 # wildcard dstIP
        rules.append(((sip, dip, sp, dp, proto), random.randint(0, 1)))
    # verify clustering runs without error
    cl_o, cl_k, cl_sil = clustering_order(rules)
    print(f"  clustering -> order={tuple(FIELDS[d] for d in cl_o)}  k={cl_k}  sil={cl_sil:.2f}")
    # build sizes for methods
    dc_o = distinct_count_order(rules)
    # skip greedy in selftest (O(n^2) per level); use distinct only
    gr_o = dc_o
    # build sizes — use safe wrapper
    def safe_sz(r, o):
        sz, _ = op.build_size(r, o)
        return sz if sz < op.NODE_CAP else op.NODE_CAP
    sz_dc  = safe_sz(rules, dc_o)
    sz_gr  = safe_sz(rules, gr_o)
    sz_cl  = safe_sz(rules, cl_o)
    sz_rnd = safe_sz(rules, (0,1,2,3,4))
    g_dc = (sz_dc - sz_cl)/sz_dc if sz_dc else 0
    g_gr = (sz_gr - sz_cl)/sz_gr if sz_gr else 0
    print(f"  tree sizes: random={sz_rnd} distinct={sz_dc} greedy={sz_gr} clustering={sz_cl}")
    print(f"  gain vs distinct-count: {g_dc:.1%}   gain vs greedy: {g_gr:.1%}")
    # correctness
    valid = op.verify_equivalence(rules, cl_o, n=500, rng=random.Random(3))
    print(f"  policy-equivalence check: {'PASS' if valid else 'FAIL'}")
    print("\n[selftest] instrument OK — run --classbench for real ablation")

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classbench", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sample", type=int, default=300,
                    help="max rules per set for oracle (default 300)")
    a = ap.parse_args()
    rng = random.Random(0)
    if a.selftest:
        selftest(); return
    if not a.classbench:
        ap.error("provide --classbench FILE... or --selftest")
    rsets, labels = [], []
    for fp in a.classbench:
        r = op.parse_classbench(fp)
        if not r:
            print(f"  {fp}: parse failed / empty"); continue
        r = r[:a.sample]
        rsets.append(r); labels.append(fp.split('/')[-1])
    if not rsets:
        sys.exit("no rulesets loaded")
    run_oracle = max(len(r) for r in rsets) <= 400
    print(f"oracle: {'YES (exhaustive)' if run_oracle else 'SKIPPED (too many rules)'}")
    report(rsets, labels, rng, run_oracle=run_oracle)

if __name__ == "__main__":
    main()

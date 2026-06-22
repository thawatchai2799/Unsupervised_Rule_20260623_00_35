#!/usr/bin/env python3
"""
treemigrate.py
==============
TreeMigrate full pipeline — all 4 stages in one script.

Stage 1: Unsupervised HAC clustering (rule grouping by policy intent)
Stage 2: Anomaly resolution (shadowing/redundancy/correlation)
Stage 3: Local-greedy attribute ordering
Stage 4: Tree construction + policy-equivalence verification

Produces the result table for Section 6 of the IJIS paper.

Usage:
  python treemigrate.py --classbench fw1_1k [fw5_1k ...]
  python treemigrate.py --selftest
"""
import sys, argparse, random, itertools, time
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import ordering_pilot as op
import anomaly_resolver as ar
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import MinMaxScaler

K = 5
FIELDS = ["srcIP", "dstIP", "srcPort", "dstPort", "proto"]


# ---------------------------------------------------------------------------
# Real-time progress bar (updates every second, overwrites same line)
# ---------------------------------------------------------------------------
class ProgressBar:
    """
    Usage:
        pb = ProgressBar(total=n, label="S2 detecting")
        for i in range(n):
            pb.update(i)
            do_work()
        pb.done("found 42")
    """
    def __init__(self, total, label="", width=30):
        self.total = max(total, 1)
        self.label = label
        self.width = width
        self._last_print = 0.0
        self._start = time.time()
        self._done = False

    def update(self, current):
        now = time.time()
        if now - self._last_print < 1.0 and current < self.total - 1:
            return
        self._last_print = now
        pct = current / self.total
        filled = int(self.width * pct)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = now - self._start
        eta = (elapsed / pct - elapsed) if pct > 0 else 0
        print(f"\r  {self.label}: [{bar}] {pct:5.1%} "
              f"({current}/{self.total}) "
              f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
              end="", flush=True)

    def done(self, msg=""):
        if self._done:
            return
        self._done = True
        elapsed = time.time() - self._start
        bar = "█" * self.width
        print(f"\r  {self.label}: [{bar}] 100.0% "
              f"({self.total}/{self.total}) "
              f"elapsed={elapsed:.0f}s  {msg}",
              flush=True)

# ---------------------------------------------------------------------------
# Stage 1: HAC clustering for rule grouping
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
        row.append(float(r[1]))
        feats.append(row)
    return np.array(feats, dtype=np.float32)


def stage1_cluster(rules, max_k=8, verbose=False):
    """HAC clustering for rule grouping (policy-intent discovery)."""
    if len(rules) < 4:
        return np.zeros(len(rules), dtype=int), 1, 0.0
    V = encode_rules(rules)
    V = MinMaxScaler().fit_transform(V)
    from sklearn.metrics import silhouette_score
    best_k, best_sil, best_lbl = 2, -1, None
    k_range = list(range(2, min(max_k + 1, len(rules) // 5 + 1)))
    if verbose:
        pb = ProgressBar(len(k_range), label="[S1] HAC k-search")
    for ki, kk in enumerate(k_range):
        if verbose: pb.update(ki)
        hac = AgglomerativeClustering(n_clusters=kk, linkage='ward')
        lbl = hac.fit_predict(V)
        if len(set(lbl)) < 2:
            continue
        try:
            sil = silhouette_score(V, lbl,
                                   sample_size=min(300, len(rules)),
                                   random_state=0)
        except Exception:
            continue
        if sil > best_sil:
            best_sil, best_k, best_lbl = sil, kk, lbl
    if verbose:
        pb.done(f"best k={best_k} sil={best_sil:.2f}")
    if best_lbl is None:
        best_lbl = np.zeros(len(rules), dtype=int)
        best_k, best_sil = 1, 0.0
    return best_lbl, best_k, float(best_sil)


# ---------------------------------------------------------------------------
# Stage 3: Local-greedy attribute ordering
# ---------------------------------------------------------------------------
def root_cuts(rules, d):
    lo, hi = op.DOMAIN[d]; pts = {lo, hi + 1}
    for r in rules:
        a, b = r[0][d]
        if lo <= a <= hi: pts.add(a)
        if lo <= b + 1 <= hi + 1: pts.add(b + 1)
    return len(pts) - 1


def split_on(rules, d):
    lo, hi = op.DOMAIN[d]; pts = set()
    for r in rules:
        a, b = r[0][d]
        if lo <= a <= hi: pts.add(a)
        if lo <= b + 1 <= hi + 1: pts.add(b + 1)
    pts = sorted(pts | {lo, hi + 1})
    groups = []
    for i in range(len(pts) - 1):
        sl, sh = pts[i], pts[i + 1] - 1
        sub = [r for r in rules
               if not (r[0][d][0] > sh or r[0][d][1] < sl)]
        if sub:
            groups.append(sub)
    return groups


def stage3_order(rules, verbose=False):
    """
    Local-greedy ordering with progress reporting and adaptive pop-cap.
    Cap sub-populations tightly so runtime stays O(n·k²) not exponential.
    """
    remaining = list(range(K))
    order = []
    cur_pops = [rules]
    step = 0
    # adaptive cap: tighter for large rulesets to keep runtime bounded
    n = len(rules)
    pop_cap = 50 if n > 400 else (100 if n > 200 else 300)

    while remaining:
        step += 1
        n_fields = len(remaining)
        n_pops = len(cur_pops)
        if verbose:
            pb_s3 = ProgressBar(n_fields, label=f"[S3] step {step}/{K}")
        best_f, best_cost = None, None
        for fi, d in enumerate(remaining):
            if verbose: pb_s3.update(fi)
            cost = 0
            for pop in cur_pops:
                groups = split_on(pop, d)
                for g in groups:
                    for d2 in remaining:
                        if d2 != d:
                            cost += root_cuts(g, d2) * len(g)
            if best_cost is None or cost < best_cost:
                best_cost, best_f = cost, d
        new_pops = []
        for pop in cur_pops:
            new_pops.extend(split_on(pop, best_f))
        if len(new_pops) > pop_cap:
            new_pops.sort(key=len, reverse=True)
            new_pops = new_pops[:pop_cap]
        cur_pops = new_pops
        order.append(best_f)
        remaining.remove(best_f)
        if verbose:
            pb_s3.done(f"chose {FIELDS[best_f]}")
    return tuple(order)


def distinct_count_order(rules):
    cuts = [root_cuts(rules, d) for d in range(K)]
    return tuple(np.argsort(cuts))


def random_order(rng):
    o = list(range(K)); rng.shuffle(o); return tuple(o)


# ---------------------------------------------------------------------------
# Stage 4: Tree construction + verification
# ---------------------------------------------------------------------------
def stage4_build_and_verify(rules_orig, rules_resolved, order, rng, n_verify=3000):
    sz, depth = op.build_size(rules_resolved, order)
    ok = op.verify_equivalence(rules_orig, order, n=n_verify, rng=rng)
    # Note: verify_equivalence uses the ORIGINAL rules as ground truth
    # so we need a custom check against resolved rules
    ok2 = _verify_against(rules_orig, rules_resolved, order, n=n_verify, rng=rng)
    return sz, depth, ok2


def _verify_against(rules_orig, rules_resolved, order, n=3000, rng=None):
    """
    Verify that the tree built from rules_resolved gives the same
    action as first-match on rules_orig (the original policy).
    """
    rng = rng or random.Random(0)
    for _ in range(n):
        pkt = tuple(rng.randint(op.DOMAIN[d][0], op.DOMAIN[d][1])
                    for d in range(K))
        # tree classification (walk resolved tree)
        a_tree = op.classify_tree(rules_resolved, order, pkt)
        # original first-match
        region = tuple((pkt[d], pkt[d]) for d in range(K))
        a_orig = ar.first_match_action(region, rules_orig)
        if a_tree != a_orig:
            return False
    return True


# ---------------------------------------------------------------------------
# Full pipeline for one ruleset
# ---------------------------------------------------------------------------
def run_pipeline(rules, label, rng, run_oracle=False, verbose=False):
    t_total = time.time()
    n = len(rules)
    result = {'label': label, 'n_orig': n}

    # --- Stage 1: clustering ---
    if verbose:
        print(f"  [S1] Clustering {n} rules...", end=' ', flush=True)
    t0 = time.time()
    labels, k, sil = stage1_cluster(rules, verbose=verbose)
    result['k'] = k; result['sil'] = sil; result['t_s1'] = time.time() - t0
    if verbose:
        print(f"  [S1] done: k={k} sil={sil:.2f}  ({result['t_s1']:.1f}s)")

    # --- Stage 2: anomaly resolution ---
    t0 = time.time()
    n_pairs = n * (n - 1) // 2
    anomalies = {'shadowing': [], 'redundancy': [], 'correlation': []}
    if verbose:
        pb_det = ProgressBar(n, label="[S2] detect anomalies")
    for i in range(n):
        if verbose: pb_det.update(i)
        for j in range(i + 1, n):
            tp = ar.classify_pair(rules[i], rules[j])
            if tp != 'none':
                anomalies[tp].append((i, j))
    n_anom = sum(len(v) for v in anomalies.values())
    density = n_anom / n_pairs if n_pairs > 0 else 0
    if verbose:
        pb_det.done(f"found {n_anom} ({density:.0%} density)")

    # Guard: if anomaly pairs > 500, full correlation-split will explode
    # (13k pairs on fw1_1k => potentially millions of rule fragments).
    # Use lightweight shadow+redundant-only removal instead.
    ANOM_CAP = 500
    use_lightweight = (n_anom > ANOM_CAP)
    if use_lightweight:
        if verbose:
            print(f"  [S2] {n_anom} anomalies > {ANOM_CAP} cap — "
                  f"lightweight mode (shadow+redundant only, skip correlation split)")
        active = list(rules)
        changed = True
        pass_num = 0
        while changed:
            changed = False
            to_rm = set()
            pass_num += 1
            na = len(active)
            if verbose:
                pb_lw = ProgressBar(na, label=f"[S2] pass {pass_num}")
            for i in range(na):
                if verbose: pb_lw.update(i)
                if i in to_rm: continue
                for j in range(i + 1, na):
                    if j in to_rm: continue
                    tp = ar.classify_pair(active[i], active[j])
                    if tp in ('shadowing', 'redundancy'):
                        to_rm.add(j); changed = True
            if verbose:
                pb_lw.done(f"removed {len(to_rm)}, remaining {na - len(to_rm)}")
            active = [r for idx, r in enumerate(active) if idx not in to_rm]
        resolved = active
    else:
        if verbose:
            print(f"  [S2] {n_anom} anomalies — full resolution (correlation splitting)...")
        resolved = ar.resolve(rules)

    ok_equiv, _ = ar.verify_policy_equiv(rules, resolved, n=2000, rng=rng)
    af, _ = ar.verify_anomaly_free(resolved)
    result['n_anom'] = n_anom; result['n_resolved'] = len(resolved)
    result['s2_equiv'] = ok_equiv; result['s2_af'] = af
    result['s2_high_density'] = use_lightweight
    result['t_s2'] = time.time() - t0
    if verbose:
        print(f"  [S2] done: {n} -> {len(resolved)} rules  "
              f"equiv={'✓' if ok_equiv else 'FAIL'} "
              f"af={'✓' if af else 'FAIL'}  ({result['t_s2']:.1f}s)")

    # --- Stage 3: ordering ---
    if verbose:
        print(f"  [S3] Local-greedy ordering ({len(resolved)} resolved rules):")
    t0 = time.time()
    order_local = stage3_order(resolved, verbose=verbose)
    order_dc = distinct_count_order(resolved)
    order_rnd = random_order(rng)
    result['order_local'] = order_local; result['t_s3'] = time.time() - t0
    if verbose:
        print(f"  [S3] order: {'->'.join(FIELDS[d] for d in order_local)}"
              f"  ({result['t_s3']:.1f}s)")

    # --- Stage 4: build + verify ---
    if verbose:
        print(f"  [S4] Building trees...", end=' ', flush=True)
    t0 = time.time()
    sz_local, dep_local, v_local = stage4_build_and_verify(
        rules, resolved, order_local, rng)
    sz_dc, dep_dc, _ = stage4_build_and_verify(
        rules, resolved, order_dc, rng)
    sz_rnd, dep_rnd, _ = stage4_build_and_verify(
        rules, resolved, order_rnd, rng)
    result['sz_local'] = sz_local; result['sz_dc'] = sz_dc
    result['sz_rnd'] = sz_rnd; result['dep_local'] = dep_local
    result['dep_dc'] = dep_dc
    result['gain_vs_dc'] = (sz_dc - sz_local) / sz_dc if sz_dc > 0 else 0
    result['policy_ok'] = v_local; result['t_s4'] = time.time() - t0
    if verbose:
        print(f"local={sz_local} dc={sz_dc} rnd={sz_rnd}  "
              f"policy={'✓' if v_local else '✗'}  ({result['t_s4']:.1f}s)")

    # --- Oracle ---
    if run_oracle and len(resolved) <= 300:
        if verbose:
            print(f"  [Oracle] Exhaustive 120 orderings...", end=' ', flush=True)
        best_sz = min(op.build_size(resolved, o)[0]
                      for o in itertools.permutations(range(K)))
        result['sz_oracle'] = best_sz
        result['headroom'] = (sz_local - best_sz) / sz_local if sz_local > 0 else 0
        if verbose:
            print(f"optimal={best_sz}")
    elif run_oracle:
        if verbose:
            print(f"  [Oracle] Skipped (n_resolved={len(resolved)} > 300)")
        result['sz_oracle'] = None; result['headroom'] = None
    else:
        result['sz_oracle'] = None; result['headroom'] = None

    result['t_total'] = time.time() - t_total
    return result


# ---------------------------------------------------------------------------
# Result table
# ---------------------------------------------------------------------------
def print_table(results):
    print(f"\n{'='*100}")
    print("TreeMigrate — Full Pipeline Results (Table for Section 6)")
    print(f"{'='*100}")
    hdr = (f"{'file':>12} {'n_orig':>6} {'n_anom':>6} {'n_res':>6} "
           f"{'s2_ok':>5} {'k':>3} {'sil':>5} "
           f"{'sz_rnd':>8} {'sz_dc':>8} {'sz_local':>9} {'sz_opt':>7} "
           f"{'gain_dc':>8} {'policy':>7} {'t(s)':>6}")
    print(hdr)
    print("-" * 100)
    gains = []
    for r in results:
        opt_str = f"{r['sz_oracle']:>7}" if r['sz_oracle'] else "      -"
        gain = r['gain_vs_dc']
        gains.append(gain)
        ok = "✓" if r['policy_ok'] else "✗"
        s2 = "✓✓" if (r['s2_equiv'] and r['s2_af']) else "✗"
        print(f"{r['label']:>12} {r['n_orig']:>6} {r['n_anom']:>6} "
              f"{r['n_resolved']:>6} {s2:>5} {r['k']:>3} {r['sil']:>5.2f} "
              f"{r['sz_rnd']:>8} {r['sz_dc']:>8} {r['sz_local']:>9} {opt_str} "
              f"{gain:>7.1%} {ok:>7} {r['t_total']:>6.1f}")
    print("-" * 100)
    print(f"\nSUMMARY (n={len(results)} rulesets)")
    print(f"  Stage 2 (anomaly resolution): "
          f"{sum(1 for r in results if r['s2_equiv'] and r['s2_af'])}/{len(results)} "
          f"fully resolved (policy-equiv ✓ + anomaly-free ✓)")
    print(f"  Stage 4 (policy preserved):   "
          f"{sum(1 for r in results if r['policy_ok'])}/{len(results)} PASS")
    print(f"  Median gain vs distinct-count: {np.median(gains):.1%}")
    wins = sum(1 for g in gains if g >= 0.15)
    print(f"  Wins (>=15% vs distinct-count): {wins}/{len(results)}")
    print(f"\n  Column guide:")
    print(f"    n_anom  = anomaly pairs detected (shadowing+redundancy+correlation)")
    print(f"    n_res   = rules after resolution (may expand due to correlation splits)")
    print(f"    s2_ok   = Stage 2: policy-equiv ✓ AND anomaly-free ✓")
    print(f"    sz_*    = tree node count under each ordering")
    print(f"    gain_dc = (sz_dc - sz_local) / sz_dc")
    print(f"    policy  = ✓ if tree on resolved rules matches original first-match")
    print(f"{'='*100}")


# ---------------------------------------------------------------------------
def selftest():
    print("SELF-TEST: full 4-stage pipeline on synthetic zone-based rules")
    rng = random.Random(0)
    # build a small zone-based ruleset with planted anomaly
    ZONES = [
        [(0, 0x3FFFFFFF), (0x40000000, 0x7FFFFFFF), (0x80000000, 0xFFFFFFFF)],
        [(0, 0x3FFFFFFF), (0x40000000, 0x7FFFFFFF), (0x80000000, 0xFFFFFFFF)],
        [(0, 1023), (1024, 49151), (49152, 65535)],
        [(0, 1023), (1024, 49151), (49152, 65535)],
        [(0, 5), (6, 255)],
    ]
    rules = []
    random.seed(7)
    for _ in range(40):
        ranges = tuple(random.choice(ZONES[d]) for d in range(K))
        rules.append((ranges, random.randint(0, 1)))
    # plant shadowing
    big = (tuple(op.DOMAIN[d] for d in range(K)), 1)
    small = (tuple(ZONES[d][0] for d in range(K)), 0)
    rules = [big, small] + rules
    result = run_pipeline(rules, 'selftest', rng, run_oracle=True)
    print(f"  Stage 1: k={result['k']} sil={result['sil']:.2f}")
    print(f"  Stage 2: anomalies={result['n_anom']} "
          f"equiv={'✓' if result['s2_equiv'] else '✗'} "
          f"af={'✓' if result['s2_af'] else '✗'}")
    print(f"  Stage 3: order={'->'.join(FIELDS[d] for d in result['order_local'])}")
    print(f"  Stage 4: sz_local={result['sz_local']} "
          f"sz_dc={result['sz_dc']} "
          f"gain={result['gain_vs_dc']:.1%} "
          f"policy={'✓' if result['policy_ok'] else '✗'}")
    if result['sz_oracle']:
        print(f"  Oracle:  sz_oracle={result['sz_oracle']} "
              f"headroom={result['headroom']:.1%}")
    assert result['s2_equiv'], "Stage 2 policy equivalence failed"
    assert result['s2_af'], "Stage 2 anomaly-free failed"
    assert result['policy_ok'], "Stage 4 policy check failed"
    print("\n  All pipeline stages PASS ✓")
    print_table([result])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classbench", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sample", type=int, default=200,
                    help="max rules per file (default 200)")
    ap.add_argument("--oracle", action="store_true",
                    help="run exhaustive oracle (k!=120 orderings); slow for n>300")
    ap.add_argument("--verbose", action="store_true",
                    help="show per-stage progress (recommended for large --sample)")
    a = ap.parse_args()
    rng = random.Random(0)

    if a.selftest:
        selftest()
        return

    if not a.classbench:
        ap.error("provide --classbench FILE... or --selftest")

    results = []
    for fp in a.classbench:
        rules = op.parse_classbench(fp)
        if not rules:
            print(f"  {fp}: parse failed"); continue
        rules = rules[:a.sample]
        label = fp.split('/')[-1]
        print(f"\n{'='*60}")
        print(f"  {label}  ({len(rules)} rules)")
        print(f"{'='*60}")
        r = run_pipeline(rules, label, rng,
                         run_oracle=a.oracle,
                         verbose=a.verbose)
        print(f"  Total: {r['t_total']:.1f}s")
        results.append(r)

    if results:
        print_table(results)


if __name__ == "__main__":
    main()

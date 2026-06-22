#!/usr/bin/env python3
"""
ugr16_regime_pilot.py
=====================
Decisive pilot for the "online regime-aware rule reordering" contribution.

QUESTION
--------
The hybrid Tree-rule firewall (Chomsiri et al., IEEE TCC 2016) already reorders a
conflict-free listed ruleset by *cumulative* hit frequency, recomputed once per
optimal interval. An ML/clustering contribution adds value only if, WITHIN one
such interval, the optimal ordering CHANGES across sub-windows (regime shift) by
enough to matter. If not, the 2016 work already covers the space.

PRIMARY METRIC: ORACLE REORDERING GAP (+ permutation null)
----------------------------------------------------------
Per interval, expected per-packet comparison cost (sequential first-match on a
conflict-free list => cost = position of matching rule) under:
  (A) static-per-interval ordering   -> what the 2016 hybrid firewall does
  (B) oracle per-sub-window ordering  -> perfect foreknowledge, zero reorder cost
gap = (cost_A - cost_B) / cost_A.   (B) is an UPPER BOUND on what ANY regime-aware
method (incl. clustering) can capture.

A permutation NULL resamples each sub-window from the interval-pooled distribution
(destroying temporal structure, keeping marginal + sizes); its gap is pure
finite-sample overfitting. Real gap matters only if it beats the null.

  real gap >> null, and practically large  => GO (clustering worth building)
  real gap ~ null                           => NO-GO (pivot to Plan B)

This script does NOT implement clustering: we test the ceiling before building.

DATA: UGR'16 NetFlow CSVs (https://nesg.ugr.es/nesg-ugr16/), streamed in chunks.
  python ugr16_regime_pilot.py --csv f1.csv [f2.csv ...]
  python ugr16_regime_pilot.py --selftest     # validate the instrument first
Default schema (headerless): 0:te 1:td 2:sa 3:da 4:sp 5:dp 6:pr 7:flg 8:fwd
                             9:stos 10:pkt 11:byt 12:lbl
"""
import argparse, sys
from collections import defaultdict
import numpy as np
import pandas as pd

# ---- CONFIG (pre-registered; set BEFORE looking at results) ----
SUBWINDOW_SECONDS = 300
INTERVAL_SECONDS  = 3600     # SET TO YOUR OPTIMAL REORDER PERIOD
CHUNK_ROWS        = 2_000_000
ORACLE_GAP_GO     = 0.05          # practical headroom to call GO
ORACLE_GAP_DEAD   = 0.01          # below this = no headroom
COL = dict(te=0, dp=5, pr=6)
# Fine-grained well-known ports kept as their own rules (Plan B: more detail so
# that regime structure hidden inside coarse buckets can surface).
WELL_KNOWN = {
    20,21,22,23,25,42,43,53,67,68,69,79,80,88,110,111,113,119,123,135,137,138,
    139,143,161,162,179,389,443,445,465,500,514,515,520,587,631,636,873,989,990,
    993,995,1080,1194,1433,1434,1521,1701,1723,1812,1900,2049,2082,2083,3128,
    3306,3389,5060,5061,5190,5222,5353,5432,5900,6379,8000,8080,8443,8888,9090,
    9200,11211,27017,
}
# P2P / torrent-ish dynamic ports often active on a different diurnal regime than
# web ephemeral ports -> split them out instead of burying in one dynamic bucket.
P2P_PORTS = {1337,4662,4672,6346,6347,6699,6881,6882,6883,6884,6885,6886,6887,
             6888,6889,6969,51413}

def _port_bucket(dp):
    if dp in WELL_KNOWN:                 return str(dp)
    if dp in P2P_PORTS:                  return f"p2p{dp}"
    if dp <= 1023:                       return "sys-other(0-1023)"
    # split the huge registered/dynamic span into finer disjoint bands so that
    # sub-populations with different time-of-day behaviour are not averaged away
    if dp <= 2047:                       return "reg(1024-2047)"
    if dp <= 4095:                       return "reg(2048-4095)"
    if dp <= 8191:                       return "reg(4096-8191)"
    if dp <= 16383:                      return "reg(8192-16383)"
    if dp <= 32767:                      return "reg(16384-32767)"
    if dp <= 49151:                      return "reg(32768-49151)"
    if dp <= 53247:                      return "dyn(49152-53247)"
    if dp <= 57343:                      return "dyn(53248-57343)"
    if dp <= 61439:                      return "dyn(57344-61439)"
    return "dyn(61440-65535)"

def assign_rule(proto, dport):
    """Conflict-free (disjoint, total) ruleset over (proto, dport), Plan-B
    fine-grained. Still exactly one rule per flow; bands are non-overlapping and
    cover the whole port space, so order-invariance (Theorem) still holds.
    NOTE: intentionally does NOT split on dst IP -- on ISP backbone traffic that
    would explode into thousands of low-count rules and inflate the null floor."""
    p = str(proto).upper()
    if p not in ("TCP", "UDP"):
        return f"OTHER:{p}"
    try:
        dp = int(dport)
    except (ValueError, TypeError):
        return f"{p}:BADPORT"
    return f"{p}:{_port_bucket(dp)}"

def validate_config():
    """Fail loudly on a config that makes the test meaningless, instead of
    silently returning NO-GO. The whole question is 'is there a regime shift
    WITHIN an interval', which requires >= 2 sub-windows per interval."""
    if INTERVAL_SECONDS % SUBWINDOW_SECONDS != 0:
        sys.exit(f"CONFIG ERROR: INTERVAL_SECONDS ({INTERVAL_SECONDS}) must be a "
                 f"multiple of SUBWINDOW_SECONDS ({SUBWINDOW_SECONDS}).")
    ratio = INTERVAL_SECONDS // SUBWINDOW_SECONDS
    if ratio < 2:
        sys.exit(f"CONFIG ERROR: INTERVAL/SUBWINDOW ratio = {ratio}. Need >= 2 "
                 f"sub-windows per interval to detect intra-interval regime shift. "
                 f"Lower SUBWINDOW_SECONDS so it divides the reorder interval finely "
                 f"(e.g. SUBWINDOW=300, INTERVAL=3600 -> ratio 12).")

def aggregate(csv_paths):
    counts, rule_ids = defaultdict(int), set()
    n_valid = n_bad = n_total = 0
    tmin = tmax = None
    for path in csv_paths:
        print(f"[stream] {path}", file=sys.stderr)
        # NOTE: read by POSITION (usecols only, no `names`) to avoid the
        # names+usecols misalignment. usecols returns columns in file order,
        # so iloc[:,0]=te, iloc[:,1]=dp, iloc[:,2]=pr given COL below.
        reader = pd.read_csv(path, header=None,
                             usecols=[COL["te"], COL["dp"], COL["pr"]],
                             chunksize=CHUNK_ROWS, dtype=str, engine="c",
                             on_bad_lines="skip", skip_blank_lines=True)
        for chunk in reader:
            te = chunk.iloc[:, 0]
            dp = chunk.iloc[:, 1].to_numpy()
            pr = chunk.iloc[:, 2].to_numpy()
            dt = pd.to_datetime(te, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            bad = dt.isna().to_numpy()
            # resolution-independent: pandas 3.x parses to microseconds, 2.x to
            # nanoseconds. Convert to datetime64[s] first so seconds are correct
            # regardless of version (the //10**9 bug collapsed everything before).
            sec = dt.values.astype("datetime64[s]").astype("int64")  # NaT -> sentinel
            good = ~bad
            n_bad += int(bad.sum()); n_total += len(chunk)
            sec_g, dp_g, pr_g = sec[good], dp[good], pr[good]
            if sec_g.size:
                lo, hi = int(sec_g.min()), int(sec_g.max())
                tmin = lo if tmin is None else min(tmin, lo)
                tmax = hi if tmax is None else max(tmax, hi)
            for s, p, d in zip(sec_g // SUBWINDOW_SECONDS, pr_g, dp_g):
                r = assign_rule(p, d); counts[(int(s), r)] += 1; rule_ids.add(r)
            n_valid += int(good.sum())
            print(f"  rows={n_valid:,} rules={len(rule_ids)}", file=sys.stderr)

    # ---- GUARDS: fail loudly instead of returning a meaningless verdict ----
    if n_total == 0:
        sys.exit("no rows read; check the CSV path and schema (COL).")
    bad_frac = n_bad / n_total
    span_h = (tmax - tmin) / 3600 if tmin is not None else 0.0
    n_sub = len({s for (s, _) in counts})
    print(f"\n[config] SUBWINDOW={SUBWINDOW_SECONDS}s  INTERVAL={INTERVAL_SECONDS}s  "
          f"ratio={INTERVAL_SECONDS//SUBWINDOW_SECONDS}", file=sys.stderr)
    print(f"[time]   span={span_h:.1f}h  distinct sub-windows={n_sub}", file=sys.stderr)
    if bad_frac > 0.05:
        sys.exit(f"TIMESTAMP PARSE ERROR: {bad_frac:.1%} of rows unparseable. "
                 f"Check COL['te']={COL['te']} and the format string in aggregate().")
    expected = span_h * 3600 / SUBWINDOW_SECONDS
    if n_sub < 20 or n_sub < 0.5 * expected:
        sys.exit(f"SUB-WINDOW COUNT TOO LOW: got {n_sub} sub-windows for a "
                 f"{span_h:.1f}h span (expected ~{expected:.0f}). This is NOT a "
                 f"NO-GO result. Likely SUBWINDOW_SECONDS is far too large, or the "
                 f"timestamps collapsed. Check the [config]/[time] lines above.")
    return counts, sorted(rule_ids)

def build_matrix(counts, rule_ids):
    subs = sorted({s for (s,_) in counts})
    si = {s:i for i,s in enumerate(subs)}
    ri = {r:j for j,r in enumerate(rule_ids)}
    H = np.zeros((len(subs), len(rule_ids)))
    for (s,r),c in counts.items():
        H[si[s], ri[r]] = c
    return H, np.array(subs), rule_ids

def order_by(vec):                       # best-first ordering of rule indices
    return np.argsort(-vec, kind="stable")

def pos_of(ordering):                    # 1-indexed position per rule index
    pos = np.empty(len(ordering)); pos[ordering] = np.arange(1, len(ordering)+1)
    return pos

def oracle_gaps(H, subs, rng, n_null=50, interval_seconds=None):
    iv_sec = interval_seconds if interval_seconds else INTERVAL_SECONDS
    interval_of = (subs * SUBWINDOW_SECONDS) // iv_sec
    out = []
    for iv in np.unique(interval_of):
        rows = np.where(interval_of == iv)[0]
        if rows.size < 2:
            continue
        W = H[rows]; pooled = W.sum(axis=0)
        if pooled.sum() == 0:
            continue
        sp = pos_of(order_by(pooled)); sizes = W.sum(axis=1); tot = W.sum()
        cost_static = float((W * sp).sum() / tot)
        cost_oracle = float(sum((W[i]*pos_of(order_by(W[i]))).sum()
                                 for i in range(W.shape[0])) / tot)
        gap = (cost_static-cost_oracle)/cost_static if cost_static > 0 else 0.0
        centroid = pooled / pooled.sum()
        null = []
        for _ in range(n_null):
            cs_n = co_n = tot_n = 0.0
            for i in range(W.shape[0]):
                n = int(sizes[i])
                if n == 0:
                    continue
                draw = rng.multinomial(n, centroid).astype(float)
                cs_n += (draw*sp).sum()
                co_n += (draw*pos_of(order_by(draw))).sum()
                tot_n += n
            if tot_n > 0 and cs_n > 0:
                null.append((cs_n-co_n)/cs_n)
        null = np.array(null) if null else np.array([0.0])
        out.append(dict(iv=int(iv), gap=gap, null_mean=float(null.mean()),
                        null_p95=float(np.percentile(null, 95))))
    return out

def js_divergence(p, q):
    p = p/p.sum() if p.sum() else p; q = q/q.sum() if q.sum() else q
    m = 0.5*(p+q)
    def kl(a,b):
        mask = a > 0
        return float(np.sum(a[mask]*np.log2(a[mask]/b[mask])))
    return 0.5*kl(p,m) + 0.5*kl(q,m)

def drift_vs_noise(H, subs, rng):
    interval_of = (subs * SUBWINDOW_SECONDS) // INTERVAL_SECONDS
    disp = []
    for iv in np.unique(interval_of):
        rows = np.where(interval_of == iv)[0]
        if rows.size < 2:
            continue
        centroid = H[rows].sum(axis=0)
        if centroid.sum() == 0:
            continue
        for w in rows:
            if H[w].sum():
                disp.append(js_divergence(H[w], centroid))
    noise = []
    for w in range(H.shape[0]):
        s = H[w].sum()
        if s < 20:
            continue
        draws = rng.multinomial(int(s), H[w]/s)
        h1 = rng.binomial(draws, 0.5); h2 = draws - h1
        if h1.sum() and h2.sum():
            noise.append(js_divergence(h1.astype(float), h2.astype(float)))
    return np.array(disp), np.array(noise)

def co_activation(H, rule_ids, top=10):
    if H.shape[0] < 3:
        return []
    C = np.corrcoef(H.T); n = len(rule_ids); pairs = []
    for i in range(n):
        for j in range(i+1, n):
            if np.isfinite(C[i,j]):
                pairs.append((C[i,j], rule_ids[i], rule_ids[j]))
    pairs.sort(reverse=True, key=lambda x: abs(x[0]))
    return pairs[:top]

def cold_start(H):
    f = []
    for w in range(1, H.shape[0]):
        s = H[w].sum()
        if s:
            f.append(H[w][H[w-1] == 0].sum()/s)
    return np.array(f)

def verdict(gaps, disp, noise, cold):
    real = np.array([g["gap"] for g in gaps]) if gaps else np.array([0.0])
    nullp = np.array([g["null_p95"] for g in gaps]) if gaps else np.array([0.0])
    null_mean = float(np.median([g["null_mean"] for g in gaps])) if gaps else 0.0
    med_gap = float(np.median(real)); sig = float(np.mean(real > nullp)) if gaps else 0.0
    md = float(np.median(disp)) if len(disp) else 0.0
    mn = float(np.median(noise)) if len(noise) else 0.0
    mc = float(np.median(cold)) if len(cold) else 0.0
    print("\n" + "="*66)
    print("PILOT VERDICT (oracle gap primary; null = permutation overfitting)")
    print("="*66)
    print(f"  median oracle gap (real)   : {med_gap:6.2%}   (GO >= {ORACLE_GAP_GO:.0%}, DEAD < {ORACLE_GAP_DEAD:.0%})")
    print(f"  null gap (overfit floor)   : {null_mean:6.2%}")
    print(f"  intervals beating null p95 : {sig:6.0%}   (need >= 50%)")
    print(f"  [ctx] intra-interval disp  : {md:.4f}  (noise {mn:.4f})")
    print(f"  [ctx] cold-start fraction  : {mc:6.2%}")
    print("-"*66)
    if med_gap >= ORACLE_GAP_GO and sig >= 0.5:
        print("  => GO. Regime-aware reordering has real, significant headroom")
        print("     over the 2016 static-per-interval hybrid firewall.")
    elif med_gap < ORACLE_GAP_DEAD or sig < 0.2:
        print("  => NO-GO. No headroom beyond finite-sample noise. PIVOT to")
        print("     Plan B (unsupervised rule-structure cleanup / migration).")
    else:
        print("  => INVESTIGATE. Grey zone; vary ruleset/sub-window/interval.")
    print("="*66)

def report(H, subs, rule_ids, rng):
    print(f"\nmatrix: {H.shape[0]} sub-windows x {H.shape[1]} rules, {int(H.sum()):,} hits")
    gaps = oracle_gaps(H, subs, rng)
    if not gaps:
        sys.exit("ANALYSIS ERROR: no interval had >= 2 sub-windows, so the oracle "
                 "gap is undefined (NOT a NO-GO result). Check that the data spans "
                 "many intervals and that INTERVAL/SUBWINDOW ratio >= 2.")
    gv = [g["gap"] for g in gaps]; nv = [g["null_mean"] for g in gaps]
    print(f"\n[PRIMARY] oracle gap over {len(gaps)} intervals: real median="
          f"{np.median(gv):.2%} p90={np.percentile(gv,90):.2%} | null median={np.median(nv):.2%}")
    disp, noise = drift_vs_noise(H, subs, rng)
    if len(disp):
        print(f"[drift] intra-interval dispersion median={np.median(disp):.4f} | noise floor median={np.median(noise):.4f}")
    print("[co-activation] top correlated rule pairs:")
    for c,a,b in co_activation(H, rule_ids):
        print(f"    r={c:+.2f}  {a:30s} <-> {b}")
    cold = cold_start(H)
    if len(cold):
        print(f"[cold-start] median newly-active hit fraction = {np.median(cold):.2%}")
    verdict(gaps, disp, noise, cold)

def sweep(H, subs, rng, intervals):
    print(f"\nmatrix: {H.shape[0]} sub-windows x {H.shape[1]} rules, {int(H.sum()):,} hits")
    print("\n[SWEEP] gap vs interval length (one file read, fixed SUBWINDOW="
          f"{SUBWINDOW_SECONDS}s)")
    print(f"  {'interval':>10} {'ratio':>6} {'#iv':>5} {'real_med':>9} "
          f"{'real_p90':>9} {'null_med':>9} {'sig%':>5}")
    print("  " + "-"*58)
    best = (None, 0.0)
    for iv_sec in intervals:
        if iv_sec % SUBWINDOW_SECONDS != 0 or iv_sec // SUBWINDOW_SECONDS < 2:
            print(f"  {iv_sec:>10} : skipped (must be a multiple of SUBWINDOW and ratio>=2)")
            continue
        gaps = oracle_gaps(H, subs, rng, interval_seconds=iv_sec)
        if not gaps:
            print(f"  {iv_sec:>10} : no interval with >=2 sub-windows")
            continue
        real = np.array([g["gap"] for g in gaps])
        nullp = np.array([g["null_p95"] for g in gaps])
        nm = np.median([g["null_mean"] for g in gaps])
        rm, rp = np.median(real), np.percentile(real, 90)
        sig = np.mean(real > nullp)
        flag = "  <- GO" if (rm >= ORACLE_GAP_GO and sig >= 0.5) else ""
        print(f"  {iv_sec:>10} {iv_sec//SUBWINDOW_SECONDS:>6} {len(gaps):>5} "
              f"{rm:>8.2%} {rp:>8.2%} {nm:>8.2%} {sig:>4.0%}{flag}")
        if rm > best[1]:
            best = (iv_sec, rm)
    print("  " + "-"*58)
    if best[0] is not None:
        b_iv, b_gap = best
        if b_gap >= ORACLE_GAP_GO:
            print(f"  => GO. Best at interval={b_iv}s gives median gap {b_gap:.2%} "
                  f"(>= {ORACLE_GAP_GO:.0%}). Use this interval; build clustering.")
        else:
            print(f"  => still NO/INVESTIGATE. Best is interval={b_iv}s at {b_gap:.2%}, "
                  f"below the {ORACLE_GAP_GO:.0%} practical bar across ALL tested "
                  f"intervals. The effect is real but too small -> lean Plan B.")
    print("  NOTE: only intervals you would actually deploy are meaningful. A large")
    print("  gap at interval=6h is useless if your 5-factor optimal interval is 10min.")

def selftest(rng):
    n_rules = 12; spi = int(INTERVAL_SECONDS//SUBWINDOW_SECONDS); n_iv = 30
    def make(case):
        rows = []
        for _ in range(n_iv):
            for k in range(spi):
                p = np.ones(n_rules)
                if case == "regime":
                    (p.__setitem__(slice(0,3), p[0:3]+40) if k < spi/2
                     else p.__setitem__(slice(6,9), p[6:9]+40))
                else:
                    p[0:3] += 40
                rows.append(rng.multinomial(5000, p/p.sum()))
        return np.array(rows, dtype=float)
    for case in ("regime", "stationary"):
        H = make(case); subs = np.arange(H.shape[0])
        print("\n" + "#"*66)
        print(f"# SELF-TEST case = {case!r}  (expect {'large' if case=='regime' else '~0'} gap)")
        print("#"*66)
        report(H, subs, [f"rule{i}" for i in range(n_rules)], rng)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="*"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sweep", nargs="*", type=int, default=None,
                    help="interval lengths in seconds to compare, e.g. "
                         "--sweep 600 1800 3600 7200 14400 (one file read)")
    a = ap.parse_args(); rng = np.random.default_rng(0)
    if not a.sweep:
        validate_config()
    if a.selftest:
        selftest(rng); return
    if not a.csv:
        ap.error("provide --csv PATH [PATH ...] or --selftest")
    counts, rule_ids = aggregate(a.csv)
    if not counts:
        print("no rows; check schema (COL) and paths", file=sys.stderr); sys.exit(1)
    H, subs, rule_ids = build_matrix(counts, rule_ids)
    if a.sweep:
        sweep(H, subs, rng, a.sweep)
    else:
        report(H, subs, rule_ids, rng)

if __name__ == "__main__":
    main()

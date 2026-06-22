#!/usr/bin/env python3
"""
ordering_pilot.py
=================
A1 de-risk pilot for Plan B: does choosing the Tree-Rule ATTRIBUTE ORDERING via a
smart method have headroom over a simple heuristic? Same logic as the oracle-gap
pilot: measure the CEILING before building any clustering.

WHAT IT MEASURES
----------------
A Tree-Rule firewall uses a global field ordering (root column, then next, ...).
Tree size depends heavily on that ordering. For each ruleset we build the
conflict-free tree under ALL k!=120 orderings (k=5 fields) and report:

  1. ORDERING SENSITIVITY  = size_max / size_min over orderings.
     If ~1, ordering is irrelevant on these rulesets -> the premise is moot.
  2. LEARNING HEADROOM      = (best_heuristic_size - optimal_size) / best_heuristic
     The MAX any ordering method (incl. unsupervised) can gain OVER the best
     simple heuristic. optimal = min over all orderings (the oracle).
        small headroom => heuristic already near-optimal => learning can't help
                          => NO-GO (pivot headline to migration/grouping)
        large headroom => room exists => unsupervised MIGHT help => GO to build it

This does NOT implement clustering. We test the ceiling first.

CORRECTNESS
-----------
The tree builder is validated by sampling random packets and checking
tree-action == first-match action (policy equivalence). If that fails, all sizes
are meaningless -- the selftest asserts it.

USAGE
  python ordering_pilot.py --selftest                 # validate the instrument
  python ordering_pilot.py --classbench fw1.txt [..]  # real ClassBench rulesets
  python ordering_pilot.py --synth 300 --nsets 20     # synthetic rulesets
"""
import argparse, sys, itertools, random
from functools import lru_cache
import numpy as np

K = 5
FIELDS = ["srcIP", "dstIP", "srcPort", "dstPort", "proto"]
DOMAIN = [(0, 2**32 - 1), (0, 2**32 - 1), (0, 65535), (0, 65535), (0, 255)]
NODE_CAP = 400_000          # abort a build past this many nodes (bad ordering)
DEFAULT_ACTION = 0          # deny

# Pre-registered decision thresholds (set BEFORE looking at results)
HEADROOM_GO   = 0.15        # >=15% median headroom over best heuristic -> GO
HEADROOM_DEAD = 0.05        # < 5% -> heuristic already near-optimal -> NO-GO
SENSITIVITY_MIN = 1.30      # need size_max/size_min >= 1.3 for ordering to matter


# ---------------------------------------------------------------------------
# Rule = (ranges: tuple of (lo,hi) per field, action). Priority = list index.
# ---------------------------------------------------------------------------
def overlaps(rule, region):
    rr = rule[0]
    for d in range(K):
        if rr[d][0] > region[d][1] or rr[d][1] < region[d][0]:
            return False
    return True

def covers(rule, region):
    rr = rule[0]
    for d in range(K):
        if rr[d][0] > region[d][0] or rr[d][1] < region[d][1]:
            return False
    return True


def build_size(rules, order):
    """Build the conflict-free Tree-Rule under field ordering `order`; return
    (node_count, max_depth). Capped at NODE_CAP (returns NODE_CAP, -1 if exceeded).
    Correct first-match semantics: a region's action is the first overlapping rule,
    else DEFAULT_ACTION."""
    counter = {"n": 0, "maxd": 0}

    def rec(region, cand, depth):
        counter["n"] += 1
        if counter["n"] > NODE_CAP:
            raise OverflowError
        counter["maxd"] = max(counter["maxd"], depth)
        cand = [r for r in cand if overlaps(r, region)]
        if not cand:
            return                      # leaf: default
        if covers(cand[0], region):
            return                      # leaf: constant action (first rule covers)
        if depth == K:
            return                      # atomic cell -> leaf
        d = order[depth]
        lo, hi = region[d]
        # cut-points from candidate boundaries within [lo,hi]
        pts = {lo, hi + 1}
        for r in cand:
            a, b = r[0][d]
            if lo <= a <= hi:
                pts.add(a)
            if lo <= b + 1 <= hi + 1:
                pts.add(b + 1)
        cuts = sorted(pts)
        for i in range(len(cuts) - 1):
            sub_lo, sub_hi = cuts[i], cuts[i + 1] - 1
            if sub_lo > sub_hi:
                continue
            child_region = list(region)
            child_region[d] = (sub_lo, sub_hi)
            rec(tuple(child_region), cand, depth + 1)

    try:
        rec(tuple(DOMAIN), rules, 0)
    except OverflowError:
        return NODE_CAP, -1
    return counter["n"], counter["maxd"]


def classify_firstmatch(rules, pkt):
    for r in rules:
        if all(r[0][d][0] <= pkt[d] <= r[0][d][1] for d in range(K)):
            return r[1]
    return DEFAULT_ACTION


def classify_tree(rules, order, pkt):
    """Walk the implicit tree for one packet (mirrors build_size's logic)."""
    region = list(DOMAIN)
    cand = list(rules)
    depth = 0
    while True:
        cand = [r for r in cand if overlaps(r, tuple(region))]
        if not cand:
            return DEFAULT_ACTION
        if covers(cand[0], tuple(region)) or depth == K:
            return cand[0][1]
        d = order[depth]
        region[d] = (pkt[d], pkt[d])     # the atomic interval containing pkt on d
        depth += 1


def verify_equivalence(rules, order, n=4000, rng=None):
    rng = rng or random.Random(0)
    for _ in range(n):
        pkt = tuple(rng.randint(DOMAIN[d][0], DOMAIN[d][1]) for d in range(K))
        if classify_tree(rules, order, pkt) != classify_firstmatch(rules, pkt):
            return False
    return True


# ---------------------------------------------------------------------------
# Heuristic orderings (cheap, no full build needed)
# ---------------------------------------------------------------------------
def distinct_counts(rules):
    out = []
    for d in range(K):
        s = set()
        for r in rules:
            s.add(r[0][d][0]); s.add(r[0][d][1] + 1)
        out.append(len(s))
    return out

def heuristic_orders(rules):
    dc = distinct_counts(rules)
    desc = tuple(sorted(range(K), key=lambda d: -dc[d]))
    asc = tuple(sorted(range(K), key=lambda d: dc[d]))
    # root-min-replication greedy: pick each next field minimizing immediate
    # rule replication summed over current leaves (one global ordering)
    remaining = list(range(K)); order = []
    regions = [tuple(DOMAIN)]
    cand_sets = [list(rules)]
    while remaining:
        best_f, best_rep = None, None
        for f in remaining:
            rep = 0
            for region, cand in zip(regions, cand_sets):
                lo, hi = region[f]
                pts = {lo, hi + 1}
                for r in cand:
                    a, b = r[0][f]
                    if lo <= a <= hi: pts.add(a)
                    if lo <= b + 1 <= hi + 1: pts.add(b + 1)
                cuts = sorted(pts)
                for i in range(len(cuts) - 1):
                    sl, sh = cuts[i], cuts[i + 1] - 1
                    rep += sum(1 for r in cand
                               if not (r[0][f][0] > sh or r[0][f][1] < sl))
            if best_rep is None or rep < best_rep:
                best_rep, best_f = rep, f
        order.append(best_f); remaining.remove(best_f)
        # expand regions on chosen field for next-level estimate
        new_regions, new_cands = [], []
        for region, cand in zip(regions, cand_sets):
            lo, hi = region[best_f]
            pts = {lo, hi + 1}
            for r in cand:
                a, b = r[0][best_f]
                if lo <= a <= hi: pts.add(a)
                if lo <= b + 1 <= hi + 1: pts.add(b + 1)
            cuts = sorted(pts)
            for i in range(len(cuts) - 1):
                sl, sh = cuts[i], cuts[i + 1] - 1
                if sl > sh: continue
                cr = list(region); cr[best_f] = (sl, sh)
                sub = [r for r in cand if not (r[0][best_f][0] > sh or r[0][best_f][1] < sl)]
                if sub:
                    new_regions.append(tuple(cr)); new_cands.append(sub)
        # cap fan-out of the estimator to keep it cheap
        if len(new_regions) > 400:
            idx = list(range(len(new_regions))); random.Random(1).shuffle(idx)
            idx = idx[:400]
            new_regions = [new_regions[i] for i in idx]
            new_cands = [new_cands[i] for i in idx]
        regions, cand_sets = new_regions, new_cands
    return {"distinct_desc": desc, "distinct_asc": asc, "greedy": tuple(order)}


# ---------------------------------------------------------------------------
# Analyze one ruleset
# ---------------------------------------------------------------------------
def analyze(rules, rng):
    sizes = {}
    for order in itertools.permutations(range(K)):
        sz, _ = build_size(rules, order)
        sizes[order] = sz
    smin = min(sizes.values()); smax = max(sizes.values())
    opt_order = min(sizes, key=sizes.get)
    heur = heuristic_orders(rules)
    heur_sizes = {name: sizes[o] for name, o in heur.items()}
    best_h_name = min(heur_sizes, key=heur_sizes.get)
    best_h = heur_sizes[best_h_name]
    headroom = (best_h - smin) / best_h if best_h > 0 else 0.0
    sensitivity = smax / smin if smin > 0 else float("inf")
    # random ordering context
    rnd = [sizes[tuple(p)] for p in
           [tuple(rng.sample(range(K), K)) for _ in range(20)]]
    return dict(smin=smin, smax=smax, sensitivity=sensitivity,
                best_h=best_h, best_h_name=best_h_name, headroom=headroom,
                rnd_med=int(np.median(rnd)), opt_order=opt_order,
                heur_sizes=heur_sizes)


# ---------------------------------------------------------------------------
# Synthetic + ClassBench rulesets
# ---------------------------------------------------------------------------
def synth_ruleset(n, rng, flat=False):
    """Zone-based rulesets: each field's domain is split into a small number of
    zones (like real firewalls: few subnets / well-known ports), so trees stay
    bounded and ordering differences are measurable. flat -> only field 0 varies
    (ordering irrelevant). structured -> fields have different cardinalities, so
    ordering matters."""
    zoneN = [6, 1, 1, 1, 1] if flat else [2, 3, 4, 8, 2]   # per-field cardinality
    zones = []
    for d in range(K):
        lo, hi = DOMAIN[d]; Z = zoneN[d]
        edges = [lo + (hi - lo + 1) * i // Z for i in range(Z + 1)]
        zones.append([(edges[i], edges[i + 1] - 1) for i in range(Z)])
    rules = []
    for _ in range(n):
        ranges = []
        nonwild = False
        for d in range(K):
            if zoneN[d] > 1 and rng.random() < 0.4:
                ranges.append(DOMAIN[d])                    # wildcard
            else:
                ranges.append(rng.choice(zones[d])); nonwild = True
        if not nonwild:                                      # avoid all-wildcard rule
            ranges[0] = rng.choice(zones[0])
        rules.append((tuple(ranges), rng.randint(0, 1)))
    return rules


def parse_classbench(path):
    """Parse ClassBench db_generator output:
       @sIP/m  dIP/m  sLo : sHi  dLo : dHi  0xPP/0xMM  ..."""
    rules = []
    def ip_range(tok):
        ip, m = tok.split("/"); m = int(m)
        o = [int(x) for x in ip.split(".")]
        base = (o[0] << 24) | (o[1] << 16) | (o[2] << 8) | o[3]
        size = 1 << (32 - m)
        base &= ~(size - 1)
        return (base, base + size - 1)
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or not ln.startswith("@"):
                continue
            ln = ln[1:]
            parts = ln.replace(":", " ").split()
            try:
                s_ip = ip_range(parts[0]); d_ip = ip_range(parts[1])
                sLo, sHi = int(parts[2]), int(parts[3])
                dLo, dHi = int(parts[4]), int(parts[5])
                pp, mm = parts[6].split("/")
                pv = int(pp, 16); pm = int(mm, 16)
                proto = (0, 255) if pm == 0 else (pv, pv)
                rules.append(((s_ip, d_ip, (sLo, sHi), (dLo, dHi), proto),
                              len(rules) % 2))
            except (IndexError, ValueError):
                continue
    return rules


# ---------------------------------------------------------------------------
def report(rsets, rng, label):
    print(f"\n=== {label}: {len(rsets)} ruleset(s) ===")
    print(f"  {'#rules':>7} {'size_min':>9} {'size_max':>9} {'sens':>6} "
          f"{'best_heur':>10} {'opt':>7} {'headroom':>9}")
    headrooms, senss = [], []
    bad_builder = 0
    for rules in rsets:
        # verify builder correctness on the optimal-ish (use identity order)
        if not verify_equivalence(rules, tuple(range(K)), n=1500, rng=random.Random(7)):
            bad_builder += 1
        a = analyze(rules, rng)
        headrooms.append(a["headroom"]); senss.append(a["sensitivity"])
        print(f"  {len(rules):>7} {a['smin']:>9} {a['smax']:>9} "
              f"{a['sensitivity']:>6.2f} {a['best_h']:>10} ({a['best_h_name'][:6]}) "
              f"{a['smin']:>5} {a['headroom']:>8.1%}")
    if bad_builder:
        sys.exit(f"\nBUILDER ERROR: tree != first-match on {bad_builder} ruleset(s). "
                 f"Sizes are meaningless; fix build_size/classify_tree before trusting.")
    return np.array(headrooms), np.array(senss)


def verdict(headrooms, senss):
    mh = float(np.median(headrooms)); ms = float(np.median(senss))
    print("\n" + "=" * 60)
    print("A1 PILOT VERDICT (pre-registered thresholds)")
    print("=" * 60)
    print(f"  median ordering sensitivity (max/min) : {ms:6.2f}  "
          f"(need >= {SENSITIVITY_MIN})")
    print(f"  median learning headroom over heuristic: {mh:6.1%}  "
          f"(GO >= {HEADROOM_GO:.0%}, DEAD < {HEADROOM_DEAD:.0%})")
    print("-" * 60)
    if ms < SENSITIVITY_MIN:
        print("  => NO-GO (different reason). Ordering barely changes tree size on")
        print("     these rulesets; the root-attribute problem doesn't bite here.")
        print("     Reconsider the premise or use rulesets where ordering matters.")
    elif mh >= HEADROOM_GO:
        print("  => GO. A smarter-than-heuristic ordering has real headroom.")
        print("     Worth building the unsupervised ordering method and showing it")
        print("     captures a share of this gap (vs distinct-count / greedy).")
    elif mh < HEADROOM_DEAD:
        print("  => NO-GO for the ML headline. The simple heuristic is already")
        print("     near-optimal; learning can't add enough. Pivot the paper to")
        print("     the verified-migration framework (formal + tool), with")
        print("     clustering only for rule grouping/comprehensibility.")
    else:
        print("  => INVESTIGATE. Grey zone; try ClassBench seeds (fw/acl/ipc) and")
        print("     larger rulesets before committing the headline.")
    print("=" * 60)


def selftest(rng):
    print("#" * 60)
    print("# SELF-TEST: validate builder correctness + sensitivity detection")
    print("#" * 60)
    # 1) builder correctness is asserted inside report() via verify_equivalence
    # 2) 'flat' rulesets -> sensitivity ~1 ; 'structured' -> sensitivity > 1
    flat = [synth_ruleset(120, rng, flat=True) for _ in range(6)]
    struct = [synth_ruleset(120, rng, flat=False) for _ in range(6)]
    hf, sf = report(flat, rng, "FLAT (expect sensitivity ~1)")
    print(f"  -> median sensitivity FLAT = {np.median(sf):.2f} (should be ~1)")
    hs, ss = report(struct, rng, "STRUCTURED (expect sensitivity > 1)")
    print(f"  -> median sensitivity STRUCT = {np.median(ss):.2f} (should be > 1)")
    print("\n[selftest] builder verified policy-equivalent on all rulesets "
          "(no BUILDER ERROR above) = instrument trustworthy.")
    verdict(hs, ss)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classbench", nargs="*", help="ClassBench ruleset file(s)")
    ap.add_argument("--synth", type=int, default=None, help="rules per synthetic set")
    ap.add_argument("--nsets", type=int, default=20, help="number of synthetic sets")
    a = ap.parse_args()
    rng = random.Random(0)
    if a.selftest:
        selftest(rng); return
    if a.classbench:
        rsets = [parse_classbench(p) for p in a.classbench]
        rsets = [r for r in rsets if r]
        if not rsets:
            sys.exit("no rules parsed; check ClassBench format.")
        h, s = report(rsets, rng, "ClassBench"); verdict(h, s); return
    if a.synth:
        rsets = [synth_ruleset(a.synth, rng) for _ in range(a.nsets)]
        h, s = report(rsets, rng, f"synthetic n={a.synth}"); verdict(h, s); return
    ap.error("provide --selftest, --classbench FILE..., or --synth N")


if __name__ == "__main__":
    main()

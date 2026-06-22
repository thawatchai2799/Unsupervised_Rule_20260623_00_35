# TreeMigrate

**Unsupervised Rule Clustering for Conflict-Free Migration of Listed-Rule Firewalls to Tree-Rule Structure**

[![Paper](https://img.shields.io/badge/Paper-IJIS%20Springer-blue)](https://link.springer.com/journal/10207)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](https://www.python.org/)

> **Author:** Thawatchai Chomsiri  
> Department of Information Technology, Research Center of Information Technology for the Future,  
> Faculty of Informatics, Mahasarakham University, Mahasarakham, Thailand  
> Email: thawatchai.c@msu.ac.th | ORCID: [0000-0001-5998-9376](https://orcid.org/0000-0001-5998-9376)

---

## Overview

TreeMigrate is a verified four-stage pipeline for migrating legacy **listed-rule firewalls** to conflict-free **Tree-Rule structure**.

**Key results on ClassBench rulesets:**
- Stage 2: 100% policy-equivalence verification on all tested rulesets
- Stage 3: 37.9%–93.9% tree-size reduction over distinct-count baseline (FW/IPC family)
- Formal proof: policy preserved regardless of clustering quality or ordering choice

---

## Repository Structure

| File | Purpose |
|------|---------|
| `treemigrate.py` | Full pipeline Stage 1–4 — **main experiment script** |
| `anomaly_resolver.py` | Stage 2: anomaly detection and resolution |
| `ordering_pilot.py` | Stage 3 tools, tree builder, oracle exhaustive search |
| `clustering_ordering.py` | Stage 1+3 standalone ablation test |
| `ugr16_regime_pilot.py` | UGR'16 negative result (Section 1.4 of paper) |

---

## Installation

```bash
pip install numpy pandas scikit-learn
```

Python ≥ 3.9 required. No GPU needed.

---

## Dataset Access

### ClassBench rulesets

```bash
git clone --depth 1 https://github.com/neurocuts/neurocuts.git
```

Files used: `neurocuts/classbench/acl1_1k`, `acl5_1k`, `fw1_1k`, `fw5_1k`, `ipc1_1k`

### UGR'16 NetFlow dataset

https://nesg.ugr.es/nesg-ugr16/ (free registration required)  
File used: `march.week3.csv` (~240M flows)

---

## Quick Start — Reproduce Table 1

```bash
# Step 1: validate instruments (mandatory before running real data)
python ordering_pilot.py --selftest
python anomaly_resolver.py --selftest
python treemigrate.py --selftest

# Step 2: run full pipeline
python treemigrate.py \
  --classbench \
    neurocuts/classbench/acl1_1k \
    neurocuts/classbench/acl5_1k \
    neurocuts/classbench/fw1_1k \
    neurocuts/classbench/fw5_1k \
    neurocuts/classbench/ipc1_1k \
  --sample 200 --oracle --verbose
```

Expected runtime: ~3 minutes on a laptop CPU.

### Output columns

| Column | Meaning |
|--------|---------|
| `n_orig` | Original rule count |
| `n_anom` | Anomaly pairs detected |
| `n_res` | Rules after Stage 2 resolution |
| `s2_ok` | ✓✓ = policy-equivalent AND anomaly-free |
| `k` / `sil` | HAC cluster count / silhouette score |
| `sz_rnd` | Tree nodes under random ordering |
| `sz_dc` | Tree nodes under distinct-count heuristic |
| `sz_local` | Tree nodes under local-greedy ordering (ours) |
| `sz_opt` | Oracle optimal node count |
| `gain_dc` | `(sz_dc − sz_local) / sz_dc` |
| `policy` | ✓ = Stage 4 policy-equivalence check passed |

---

## Reproduce Table 2 (Ordering Sensitivity)

```bash
python ordering_pilot.py \
  --classbench \
    neurocuts/classbench/acl1_1k \
    neurocuts/classbench/fw1_1k \
    neurocuts/classbench/ipc1_1k \
  --sample 200
```

---

## Reproduce Figure 5 (UGR'16 Negative Result)

```bash
# Edit CONFIG in ugr16_regime_pilot.py:
#   SUBWINDOW_SECONDS = 300
#   INTERVAL_SECONDS  = 3600

python ugr16_regime_pilot.py --selftest
python ugr16_regime_pilot.py \
  --csv march.week3.csv \
  --sweep 600 1800 3600 7200 14400 21600
```

Expected runtime: ~20–30 minutes.

---

## Script Reference

### `treemigrate.py`

```
python treemigrate.py --classbench FILE [FILE ...] [--sample N] [--oracle] [--verbose] [--selftest]

  --classbench    ClassBench ruleset file(s)
  --sample N      Max rules per file (default: 200)
  --oracle        Exhaustive optimal ordering (120 permutations); use for n ≤ 300
  --verbose       Per-stage progress bars with ETA
  --selftest      Validate on synthetic zone-based data
```

### `anomaly_resolver.py`

```
python anomaly_resolver.py --classbench FILE [FILE ...] [--sample N] [--selftest]

  --classbench    ClassBench ruleset file(s)
  --sample N      Max rules per file (default: 500)
  --selftest      Validate detection: shadowing / redundancy / correlation
```

### `ordering_pilot.py`

```
python ordering_pilot.py --classbench FILE [FILE ...] [--sample N] [--selftest]
python ordering_pilot.py --synth N [--nsets K]

  --classbench    ClassBench ruleset file(s)
  --sample N      Max rules per file
  --synth N       Generate N-rule synthetic rulesets instead
  --nsets K       Number of synthetic sets (default: 20)
  --selftest      Validate sensitivity detection on flat vs structured rulesets
```

### `ugr16_regime_pilot.py`

```
python ugr16_regime_pilot.py --csv FILE [FILE ...] [--sweep N [N ...]] [--selftest]

  --csv           UGR'16 NetFlow CSV file(s)
  --sweep         Interval lengths (seconds) to compare in one run
  --selftest      Validate on synthetic regime / stationary cases

CONFIG (edit before running):
  SUBWINDOW_SECONDS = 300     Sub-window size (5 min recommended)
  INTERVAL_SECONDS  = 3600    Reorder period (must be multiple of SUBWINDOW)
```

### `clustering_ordering.py`

```
python clustering_ordering.py --classbench FILE [FILE ...] [--sample N] [--selftest]

  --classbench    ClassBench ruleset file(s)
  --sample N      Max rules per file (default: 300)
  --selftest      Validate clustering ordering on synthetic structured data
```

---

## Known Limitations

1. **High-density rulesets:** Full correlation-split resolution is practical for ≤500 anomaly pairs. ClassBench fw1 at full scale (857 rules, 13,068 pairs) automatically uses lightweight mode.
2. **ACL rulesets:** Local-greedy underperforms distinct-count on rulesets with 100% source-port wildcards and /32 IP specificity. Use distinct-count for ACL-type deployments.
3. **Oracle scalability:** Exhaustive 120-ordering search is practical for n ≤ 300 rules.

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `CONFIG ERROR: ratio = 1` | INTERVAL ≤ SUBWINDOW | Set INTERVAL as multiple of SUBWINDOW |
| `TIMESTAMP PARSE ERROR` | UGR'16 CSV format mismatch | Check `format=` in `aggregate()` |
| `matrix: 2 sub-windows` | pandas version issue | `pip install --upgrade pandas numpy` |
| Pipeline hangs at `[S2]` | High anomaly density | Fixed: lightweight mode auto-triggers at >500 pairs |
| `sz_* = 400000` | Unresolved correlations cause tree explosion | Expected for high-density rulesets |

---

## Citation

```bibtex
@article{Chomsiri2025treemigrate,
  author  = {Thawatchai Chomsiri},
  title   = {Unsupervised Rule Clustering for Conflict-Free Migration
             of Listed-Rule Firewalls to Tree-Rule Structure},
  journal = {International Journal of Information Security},
  year    = {2025},
  note    = {Under review}
}
```

---

## Tree-Rule Firewall Series

| Year | Paper | Venue |
|------|-------|-------|
| 2012 | Limitation of Listed-Rule Firewall and the Design of Tree-Rule Firewall | IDCS, LNCS 7646 |
| 2014 | Improving Cloud Network Security Using the Tree-Rule Firewall | Future Generation Computer Systems |
| 2014 | A Stateful Mechanism for the Tree-Rule Firewall | IEEE TrustCom |
| 2016 | An Improvement of Tree-Rule Firewall for a Large Network | IEEE TrustCom |
| 2020 | Hybrid Tree-Rule Firewall for High Speed Data Transmission | IEEE Trans. Cloud Computing |
| **2025** | **TreeMigrate (this work)** | **IJIS (under review)** |

---

## AI Disclosure

Claude (Anthropic) was used for LaTeX typesetting, code scaffolding, and copy-editing. All research design, mathematical proofs, experimental results, and scientific conclusions are solely those of the author.

## License

MIT License

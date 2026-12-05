# E4: the lighter-soil test

Numbers are copied by `scripts/run_e4.py` from `outputs/e4_results.csv` and `outputs/e4_summary.csv`. Rerun the script to refresh them.

## What was done
- Held-out **test** crops: 1729 crops from 124 fields (US, Agriculture-Vision 2017), 60.7% stressed.
- Soil pixels only (NDVI below 0.2, inside the field boundary and valid mask) were brightened x1.3 on red, green, blue and NIR, then clipped to the valid range. Plant pixels were not changed.
- Soil covered a median 72% of each crop (middle half 39% to 96%).
- The models were **not retrained**: v2 and v3 as trained by `make_scores.py` score the changed crops. Field-relative features use the medians of the changed crops, as they would on a lighter-soil field.
- This is a **simulated** soil change on US images, not a test on Kyrgyz fields.

## Result (test AUC)

| Scorer | Normal soil | Lighter soil | AUC drop |
|---|---|---|---|
| Model v2 (15 features) | 0.838 | 0.726 | +0.112 |
| Model v3 (soil-robust) | 0.841 | 0.839 | +0.003 |
| NDVI baseline (pos_ndvi) | 0.428 | 0.425 | +0.004 |

Precision in the top 20%: v2 97.4% -> 91.3%, v3 95.7% -> 96.2%

## Verdict

**PASS: v3 lost +0.003 AUC vs v2 +0.112 (pass mark: v3 drop at most 50% of v2's).**

Pass mark (assumption, `config.yaml` t2.e4_pass_ratio): v3 must lose at most 50% as much AUC as v2.

## What it means
- Read a pass with care: the change is one uniform brightness factor, and v3's raw plant-only and NDVI features are unchanged by exactly that kind of change by design (plant pixels are not touched; NDVI is a ratio). So a pass shows v3 is built the way we intended; real soil also differs in colour, texture and moisture, which this test does not simulate.
- A pass shows the v3 features depend less on soil brightness. It does not show the model works on Kyrgyz beet: the domain gap (US fields, other crops, other cameras) remains, and the plan still needs about 100 labelled Kyrgyz plots.
- A fail means soil still leaks into the score, and the answer is to retrain on 100 Kyrgyz plots.

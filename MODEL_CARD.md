# Kezek model card (T2), v3

Numbers below are copied from `outputs/e2_report_nogit.md`, `outputs/v2_v3_compare.csv`,
`outputs/e4_summary.csv` and `outputs/satellite_screen.csv` (run of Dec 5, 2026). If you
rerun, recopy them from those files. E4 details: `docs/E4_REPORT.md`.

## What it does
Scores one 512 x 512 aerial crop (RGB + near-infrared) for "check this cell first".
Output: 0-1, higher = more likely stressed. It is a hint for where a drone looks first, not a
diagnosis, and it does not predict yield.

## Data
- Agriculture-Vision, 2020 paper release, 2017 data (`data2017_miniscale.tar.gz`, 1.88 GB).
  Aerial imagery of US farmland from cameras on aircraft, NIR + RGB, ~10-20 cm/pixel. **Not satellite.**
- Terms: non-commercial research only, may not be posted publicly. See `DATA_LICENSE.md`.
- Cite: Chiu et al., "Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern
  Analysis", CVPR 2020.

## Label rule (assumption, in config.yaml)
Valid area = inside the field boundary and the valid mask; crops under 50% valid are skipped.
Label 1 if any of drydown, nutrient deficiency, weed cluster or water covers >= 5% of the valid area.
In the 2017 data, crops with >= 5% of each class (train): drydown 46.2%, weed cluster 15.9%,
water 0.5%, nutrient deficiency 0.0%. **So in practice the label means "drydown or weeds".**
Stressed share: train 62.6%, val 65.3%, test 60.7%.

## Split
Official 2017 split, which is by **field ID**: train 4,285 crops / 355 fields, val 1,960 / 123,
test 1,729 / 124 (after dropping crops under 50% valid). The script asserts that no field
crosses sets. Every choice (NDVI variant, model settings, v3 feature list) was made on
validation. Test was scored once per model.

## Scorers
- **NDVI baseline:** the best of -mean NDVI, +mean NDVI, and |mean NDVI - field median| on validation.
- **Model v2:** HistGradientBoostingClassifier on 15 features: per-band mean/std (8, raw
  colours that follow the soil), NDVI p10/p50/p90/mean/std, low-NDVI share, green texture.
- **Model v3 (soil-robust):** same classifier, same split, same seed, same settings, 38 features:
  - **Plant-only:** mean and std of red, green, blue, NIR and NDVI over pixels with NDVI > 0.2,
    plus `plant_cover` (share of plant pixels).
  - **SAVI** with bands scaled 0-1, (NIR - red) x 1.5 / (NIR + red + 0.5): p10, p50, mean.
  - **Field-relative:** every feature above, plus the NDVI stats and green texture, minus that
    field's median, so a light or dark field is compared with itself.
  - **Raw plant-only and NDVI stats** kept as well. They do not follow soil brightness (plant
    pixels are not soil; NDVI is a ratio). Raw whole-crop colours are dropped.
  - Why the raw stats: with field-relative features only, validation AUC fell to 0.689, because
    drydown often covers a whole field and the field median removes it. On validation:
    all-relative 0.689, + raw plant-only 0.816, + raw plant-only and NDVI 0.823 (chosen).
  - The 15 v2 features stay in the code (`FEATURES_V2`), so the two can be compared.

Settings (chosen on validation for v2, reused for v3): learning_rate 0.1, max_leaf_nodes 15,
l2_regularization 1.0.

## Results (test: 1,729 crops, 124 held-out fields, 60.7% stressed)
| Scorer | AUC | Recall in top 20% | Precision in top 20% |
|---|---|---|---|
| NDVI (+mean NDVI, best on val) | 0.428 | 12.1% | 36.7% |
| Model v2 | 0.838 | 32.1% | 97.4% |
| Model v3 | 0.841 | 31.6% | 95.7% |
| Random order (reference) | 0.500 | 20.0% | 60.7% |

- **v3 is as good as v2 on normal soil:** test AUC 0.841 vs 0.838; the field-bootstrap 90%
  interval of v3 minus v2 is -0.023 to +0.031, so no real difference. Validation: v2 0.838,
  v3 0.823. Five seeds: v2 0.818-0.835, v3 0.808-0.832.
- Because 60.7% of test crops are stressed, recall in the top 20% cannot exceed 33.0%.
  Precision is the clearer number: 96-97% of each model's top-20% crops are truly stressed.
- v2 test AUC is 0.838 in this run (0.836 on Dec 2): same code and settings, rebuilt features.
- No leakage alarm (test below 0.95 and close to validation).
- **NDVI is unstable:** "+NDVI" was best on validation (0.580) but scored 0.428 on test,
  worse than random. No fixed NDVI direction works across fields.

## E4: the lighter-soil test (simulated)
Soil pixels (NDVI < 0.2) of the test crops brightened x1.3 on RGB and NIR, clipped; models not
retrained.

| Scorer | Normal soil | Lighter soil | AUC drop |
|---|---|---|---|
| Model v2 | 0.838 | 0.726 | 0.112 |
| Model v3 | 0.841 | 0.839 | 0.003 |
| NDVI baseline | 0.428 | 0.425 | 0.004 |

**PASS** (pass mark, assumption: v3 loses at most 50% as much AUC as v2). v2 leans on soil
colour; v3 does not. Read with care: the change is one uniform brightness factor, which v3's
raw plant-only and NDVI features ignore by design. Real soil also differs in colour, texture
and moisture. This does **not** show the model works on Kyrgyz fields.

## Simulated satellite screen (simulated from aerial images)
Each crop's NDVI averaged to ~10 m pixels (Sentinel-2 grid; 100 x 100 pixels at ~10 cm), the
field-relative bottom 15% of 10 m pixels flagged, a crop flagged if >= 25% of its 10 m pixels
are (assumptions in config.yaml). Column `satellite_flag` in `outputs/scores.csv`.

| Split | Crops flagged | Screen recall | Precision of flagged | Lift vs random |
|---|---|---|---|---|
| Val | 23.7% | 23.0% | 63.2% | 0.97 |
| Test | 23.0% | 22.3% | 58.8% | 0.97 |

**On this data the low-NDVI screen is no better than random** (lift 0.97: it catches stressed
crops in the same share as it flags crops). This matches the weak NDVI baseline: in this US
data, low NDVI does not reliably mean "drydown or weeds". Say so if asked; the satellite step
is untested as a filter, and the drone model is what finds the stress.

## Speed and size
About 26 ms per 512 px crop for v2 (Dec 2 timing: 24.7 ms features, one core, plus 1.5 ms
model). v3 adds plant-only and SAVI stats on the same pixels; not re-timed.

## Limits
- **Trained on US fields, 2017 imagery. Untested on Kyrgyz beet, fields or cameras; it needs
  retraining on about 100 labelled Kyrgyz plots** (Gate 1 of the pilot).
- Detects drydown and weeds; nutrient deficiency and water are too rare in this data to claim.
- Labels are human-drawn patches; the 5% threshold is our assumption.
- Image-level score only: it does not draw where the problem is inside the crop.
- E4 and the satellite screen are simulations on US aerial images.
- In Kezek the drones are simulated; nothing here was flown.
- Cannot be used commercially as is (dataset terms). A real product needs local imagery.
- Never say: "predicts yield", "works on Kyrgyz fields today", "satellite-proven".

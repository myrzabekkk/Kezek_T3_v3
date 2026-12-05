# Kezek v3: Tech 2 handoff (Dec 5, 2026)

All numbers come from the real Agriculture-Vision 2017 data (no fake data). Test set:
1,729 crops from 124 held-out US fields.

## Headline
| | Test AUC, normal soil | Test AUC, lighter soil (E4) |
|---|---|---|
| Model v2 | 0.838 | 0.726 (drops 0.112) |
| Model v3 | 0.841 | 0.839 (drops 0.003) |
| NDVI baseline | 0.428 | 0.425 |

E4: **PASS** (pass mark, assumption: v3 loses at most half as much AUC as v2).
Simulated satellite screen: no better than random on this data (lift 0.97).

## for_Tech1
- `scores.csv`: use **`score_model_v3`** for the v3 re-run of E1 to E3 (`score_model` is v2).
  Build farms from rows where `split == "test"`. Scores are rank-scaled 0-1, higher = check first.
- `v2_v3_compare.csv`: AUC and top-20% recall and precision for NDVI, v2, v3 (for the v2 vs v3 table).
- `e4_summary.csv`: the E4 row for the evidence table.

## for_Tech3
- `scores.csv`, `scores_detail.csv` (per-class shares for the farmer message).
- `satellite_flag` in `scores.csv` and `satellite_screen.csv`: label it
  **"simulated from aerial images"** everywhere.
- `MODEL_CARD.md`: text and numbers for the AI model page; "Never say" lines for Limits.
- `E4_REPORT.md`, `e4_summary.csv`: for the Evidence page.
- Thumbnails (`thumbs/`) are not in this folder; they are rebuilt with
  `python -m kezek.build --data data/av2017`. Dataset images: team use only, never public.

## for_Business
- `MODEL_CARD.md`, `E4_REPORT.md` and the three result tables for the deck.
- Say: trained on US fields; needs retraining on about 100 labelled Kyrgyz plots.
- Never say: "predicts yield", "works on Kyrgyz fields today", "satellite-proven".

## code
The Tech 2 code, without data or outputs. Run order is in `README_T2.md`.
Changes for v3: `kezek/features.py` (plant-only stats, plant_cover, SAVI, lighten_soil),
`kezek/model.py` (FEATURES_V3, field-relative features), `scripts/make_scores.py`
(score_model_v3), new `scripts/run_e4.py` and `scripts/make_satellite.py`, new tagged
settings in `config.yaml`.

## Decisions to confirm with the team
1. v3 keeps raw plant-only and NDVI stats next to the field-relative ones: field-relative
   only scored 0.689 on validation (drydown often covers a whole field).
2. E4 pass mark is 50% (`config.yaml` t2.e4_pass_ratio, assumption).
3. The satellite screen does not beat random here; do not claim it filters well.

Data licence: Agriculture-Vision is non-commercial research only. No dataset images in the
deck, the backup video or any public copy.

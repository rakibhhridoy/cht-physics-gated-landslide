# S22 independent recompute: verification report

Generated 2026-11-15 09:47 by `verify/s22_recompute.py` (written for S22 without importing or copying `src/eval/`; `src/` was read only to learn file formats, column names and the documented definitions). Checkpoints and per-row detail: `verify/out/` (`comparison_rows.csv` holds every compared row).

## Verdict

**No computational mismatch.** All 1457 recomputed point values and interval bounds (of 1689 compared results-log rows; the other 232 are Holm p values) agree with results_log.csv within tolerance (0 value mismatches, 0 bound mismatches). Point values agree to floating-point precision (largest difference 1.3e-05). The only differences are 5 Holm-adjusted bootstrap p values that fall on the other side of 0.05 when the bootstrap is redrawn: all sit at the resolution floor of a 2,000-draw bootstrap (raw p = 1-2 draws out of 2,000) and none changes a decision rule (listed below). **Leakage: gate out-of-fold PASS, fold-border edges PASS, tuning logs PASS; covariate dates FAIL under the strict reading of the check** (S1 and Dynamic World 2015 composites stand in for every earlier landslide year, and 2000 optical/ERA5 composites for four 1990/2000 landslides: the framework's documented first-full-year rule, already counted by the G2 audit, not a computation error). Taiwan zero-shot: not applicable (deferred).

## Tolerances

- Point values (AUC, SR-AUC, capture, AP, Brier, differences, transfer losses, gains): |recomputed - reported| <= 0.001.
- Bootstrap p values (Holm-adjusted): compared on the decision they carry (same side of 0.05), since a redrawn 2,000-draw bootstrap moves them by Monte Carlo error.
- Figure rows that store an interval bound as their value are held to the interval-bound tolerance below.
- Interval bounds (recomputed with an independent random stream, so only Monte Carlo agreement is expected): |difference| <= max(0.005, 10 % of the reported interval width).
- A row whose value matches but whose bound exceeds this is listed separately as bootstrap noise or a resampling difference, with a diagnosis.

## Summary

- results_log.csv rows: 2278; recomputed and compared: 1689; value matches: 1684; value and both bounds within tolerance: 1684.
- Point-value or bound mismatches: 0 and 0. Holm p values on the other side of 0.05: 5 of 232 (Monte Carlo; table below).
- Best expert by mean catchment AUC (recomputed): xgb_full.
- Rows not recomputed: 589 (figure duplicates of other rows, data-cleaning counts, physical-consistency, gate shares, robustness checks K01-K10, adversarial validation / AoA, storm hindcast and NASA-map rows; see the last section).

| source file | rows in log | compared | value match | value + bounds match |
|---|---|---|---|---|
| results/tables/metrics_summary.csv | 894 | 786 | 786 | 786 |
| results/tables/comparisons.csv | 362 | 360 | 355 | 355 |
| results/tables/physical_consistency.csv | 192 | 0 | 0 | 0 |
| results/tables/robustness_tuners.csv | 101 | 0 | 0 | 0 |
| results/tables/forward_years.csv | 86 | 84 | 84 | 84 |
| results/tables/daily_bootstrap.csv | 85 | 84 | 84 | 84 |
| results/tables/transfer_loss.csv | 63 | 63 | 63 | 63 |
| results/tables/forward_a01.csv | 63 | 63 | 63 | 63 |
| results/tables/hybrid_gain_folds.csv | 60 | 60 | 60 | 60 |
| results/tables/forward_controls_comparisons.csv | 60 | 50 | 50 | 50 |
| results/tables/hybrid_gain_partitions.csv | 40 | 40 | 40 | 40 |
| results/tables/daily_scores.csv | 33 | 30 | 30 | 30 |
| results/tables/robustness_variants.csv | 32 | 0 | 0 | 0 |
| results/tables/comparability.csv | 31 | 27 | 27 | 27 |
| results/tables/transfer_districts.csv | 25 | 20 | 20 | 20 |
| results/tables/daily_storms.csv | 18 | 0 | 0 | 0 |
| results/tables/daily_lead_summary.csv | 16 | 0 | 0 | 0 |
| results/tables/forward_a01_comparisons.csv | 16 | 16 | 16 | 16 |
| results/tables/cleaning_ledger.csv | 15 | 0 | 0 | 0 |
| results/tables/gate_shares.csv | 12 | 0 | 0 | 0 |
| results/tables/robustness_tuner_summary.csv | 12 | 0 | 0 | 0 |
| results/tables/daily_nasa_native.csv | 12 | 0 | 0 | 0 |
| results/tables/robustness.csv | 7 | 0 | 0 | 0 |
| results/tables/transfer_aoa.csv | 6 | 0 | 0 | 0 |
| results/tables/daily_coefs.csv | 4 | 0 | 0 | 0 |
| results/tables/r11_stable_saturated.csv | 4 | 0 | 0 | 0 |
| results/tables/daily_published_thresholds.csv | 4 | 0 | 0 | 0 |
| results/tables/hybrid_gain_partition_summary.csv | 3 | 3 | 3 | 3 |
| data/processed/graph_r1/features.parquet | 3 | 0 | 0 | 0 |
| results/tables/forward_controls.csv | 3 | 3 | 3 | 3 |
| results/tables/robustness_ensembles.csv | 2 | 0 | 0 | 0 |
| - | 2 | 0 | 0 | 0 |
| results/tables/graph_summary.json | 2 | 0 | 0 | 0 |
| results/tables/factor_list.csv | 2 | 0 | 0 | 0 |
| results/tables/daily_calibration.csv | 2 | 0 | 0 | 0 |
| results/tables/pgnn_params_by_formation.csv | 1 | 0 | 0 | 0 |
| config/tuner.yaml | 1 | 0 | 0 | 0 |
| results/tables/daily_alert_thresholds.csv | 1 | 0 | 0 | 0 |
| results/decision_rules.csv | 1 | 0 | 0 | 0 |
| data/raw/manifest.csv | 1 | 0 | 0 | 0 |
| src/features/factors.py (collinearity sample) | 1 | 0 | 0 | 0 |

## Headline numbers (recomputed)

| quantity | reported [95 % interval] | recomputed [95 % interval] |
|---|---|---|
| auc_cv_hybrid | 0.8770 [0.8027, 0.9124] | 0.8770 [0.8021, 0.9112] |
| auc_cv_xgb_full | 0.8623 [0.7799, 0.9038] | 0.8623 [0.7817, 0.9030] |
| auc_cv_physics_gnn | 0.8438 [0.7383, 0.8812] | 0.8438 [0.7334, 0.8803] |
| auc_cv_fos_cal | 0.6260 [0.5290, 0.6869] | 0.6260 [0.5309, 0.6827] |
| cap10_cv_hybrid | 0.7262 [0.5500, 0.8302] | 0.7262 [0.5486, 0.8265] |
| cap10_cv_xgb_full | 0.6983 [0.5158, 0.8250] | 0.6983 [0.5261, 0.8248] |
| cap10_cv_physics_gnn | 0.7089 [0.5034, 0.7778] | 0.7089 [0.5001, 0.7761] |
| auc_lodo_hybrid | 0.7783 [0.6676, 0.8486] | 0.7783 [0.6631, 0.8505] |
| auc_lodo_xgb_full | 0.7719 [0.6550, 0.8485] | 0.7719 [0.6475, 0.8486] |
| auc_lodo_physics_gnn | 0.7577 [0.6547, 0.8195] | 0.7577 [0.6540, 0.8207] |
| diff_auc_cv_hybrid_vs_xgb_full | 0.0147 [-0.0039, 0.0390] | 0.0147 [-0.0039, 0.0391] |
| diff_cap10_cv_hybrid_vs_xgb_full | 0.0280 [-0.0226, 0.0619] | 0.0280 [-0.0230, 0.0686] |
| diff_auc_cv_hybrid_vs_physics_gnn | 0.0332 [0.0057, 0.1068] | 0.0332 [0.0069, 0.1019] |
| diff_auc_lodo_hybrid_vs_xgb_full | 0.0065 [-0.0095, 0.0291] | 0.0065 [-0.0092, 0.0288] |
| hybrid_gain_fold_cv0_auc_vs_xgb_full | 0.0012 [-0.0637, 0.0153] | 0.0012 [-0.0598, 0.0152] |
| hybrid_gain_left_out_cv0_auc_vs_xgb_full | 0.0181 [-0.0003, 0.0495] | 0.0181 [0.0002, 0.0484] |
| k04_gain_blk_auc | -0.0078 [-0.0220, 0.0195] | -0.0078 [-0.0227, 0.0187] |
| transfer_loss_X | 0.0904 [-0.0199, 0.2093] | 0.0904 [-0.0196, 0.2105] |
| transfer_loss_G | 0.0861 [-0.0357, 0.1889] | 0.0861 [-0.0375, 0.1902] |
| transfer_loss_S | 0.0987 [-0.0062, 0.2054] | 0.0987 [-0.0074, 0.2160] |
| forward2023_auc_hybrid | 0.6512 [0.5888, 0.6903] | 0.6512 [0.5895, 0.6887] |
| forward2023_auc_xgb_full | 0.6163 [0.5418, 0.6620] | 0.6163 [0.5408, 0.6610] |
| forward2023_auc_physics_gnn | 0.6735 [0.5976, 0.7142] | 0.6735 [0.5950, 0.7119] |
| forward2023_auc_fos_cal | 0.7092 [0.5540, 0.7835] | 0.7092 [0.5417, 0.7828] |
| forward_diff_auc_hybrid_vs_xgb_full | 0.0349 [-0.0000, 0.0924] | 0.0349 [0.0005, 0.0892] |
| forward_diff_auc_physics_gnn_vs_xgb_full | 0.0572 [0.0216, 0.1052] | 0.0572 [0.0206, 0.1045] |
| temporal_capture10_hybrid | 0.1269 [0.0908, 0.1756] | 0.1269 [0.0928, 0.1734] |
| temporal_capture10_xgb_full | 0.1782 [0.1373, 0.2299] | 0.1782 [0.1393, 0.2287] |
| temporal_upazila_auc_hybrid | 0.5049 [, ] | 0.5049 [0.3512, 0.6750] |
| daily_auc_comb_held-out_2024-26 | 0.9461 [, ] | 0.9461 [, ] |
| daily_auc_lhasa_max_held-out_2024-26 | 0.9277 [, ] | 0.9277 [, ] |
| daily_diff_comb_lhasa_max_held-out_2024-26 | 0.0184 [-0.0097, 0.0623] | 0.0184 [-0.0085, 0.0609] |

## Mismatches larger than rounding (all are Holm p values crossing 0.05)

| log row | quantity | reported | recomputed | diff | diagnosis |
|---|---|---|---|---|---|
| 1993 | holm_auc_cv_xgb_full_vs_logreg_b16 | 0.0780 | 0.0450 | -0.0330 | raw bootstrap p at the 2,000-draw floor (1 vs 2-3 extreme draws); Holm turns that into 0.04 vs 0.08; diff and interval agree; ladder family (45 tests): xgb_full vs B1 baselines; the ladder rule is Not supported on physics_gnn rows (p_holm 1.0) either way |
| 1994 | holm_sr_auc_cv_xgb_full_vs_logreg_b16 | 0.0780 | 0.0450 | -0.0330 | raw bootstrap p at the 2,000-draw floor (1 vs 2-3 extreme draws); Holm turns that into 0.04 vs 0.08; diff and interval agree; ladder family (45 tests): xgb_full vs B1 baselines; the ladder rule is Not supported on physics_gnn rows (p_holm 1.0) either way |
| 2002 | holm_auc_cv_xgb_full_vs_xgb_b16 | 0.0450 | 0.0780 | 0.0330 | raw bootstrap p at the 2,000-draw floor (1 vs 2-3 extreme draws); Holm turns that into 0.04 vs 0.08; diff and interval agree; ladder family (45 tests): xgb_full vs B1 baselines; the ladder rule is Not supported on physics_gnn rows (p_holm 1.0) either way |
| 2003 | holm_sr_auc_cv_xgb_full_vs_xgb_b16 | 0.0450 | 0.0780 | 0.0330 | raw bootstrap p at the 2,000-draw floor (1 vs 2-3 extreme draws); Holm turns that into 0.04 vs 0.08; diff and interval agree; ladder family (45 tests): xgb_full vs B1 baselines; the ladder rule is Not supported on physics_gnn rows (p_holm 1.0) either way |
| 2120 | holm_sr_auc_lodo_physics_gnn_vs_sage | 0.0780 | 0.0390 | -0.0390 | raw bootstrap p at the 2,000-draw floor (1 vs 2-3 extreme draws); Holm turns that into 0.04 vs 0.08; diff and interval agree; controls family (15 tests, lodo): physics GNN BELOW SAGE (diff -0.053), so no claim in the GNN's favour changes |

## Interval-bound differences beyond tolerance (values match)

None.

## Leakage checks

### 1. Gate (hybrid stacker) training strictly out-of-fold: PASS

- For every outer unit (cv0-4, lodo0-4) the gate's expert inputs on training nodes come from the inner parts of the stage-3 XGBoost run (`S11_tune_xgb_full_<u>_woa`, parts inner0-3) and the S14 inner refit of the physics GNN (`S14_pgnn_inner_oof_<u>`); for the all-data stack (`all`) from the S16 all-data runs (inner0-4 = catchment folds). Checked 90 expert x part sets: every scored node lies in its own inner validation unit (fold = v), none in the outer unit, each set equals the inner validation set (hill, off the border) recomputed from folds.parquet, and no node is scored in two parts (0 failing sets, 0 duplicates).
- FoS expert / gate feature pi_cal: the training counts of all 40 inner calibration splits (cv<o>i<v>, lodo<o>i<v>) and 11 outer splits equal the hill nodes of the folds other than o and v (and their positives) exactly, once hill is taken with the earlier project's slope_p90 that S09 uses (see Observations); no calibration saw its scored unit.
- Code read (not reused): `src/models/stack.py` fits the gate on these inner parts and calls `assert_oof` for every unit; `src/models/cells.py` final() asserts no scored node is in the training set; `src/models/pgnn.py` final() asserts held-out nodes are not in the training ids.
- Caveat (not a label leak): the inner out-of-fold fits use the hyper-parameters chosen by the same inner folds' validation AUC, so the gate's training inputs come from settings tuned on those labels (standard nested stacking).

### 2. No edge crossing a fold border survives: PASS

| edges | scheme | edges | crossing a fold border | crossing but not flagged cut | flagged but not crossing | crossing edges touching a non-border node |
|---|---|---|---|---|---|---|
| adj | catchment | 721587 | 24078 | 0 | 0 | 0 |
| adj | district | 721587 | 6917 | 0 | 0 | 0 |
| adj | block | 721587 | 58612 | 0 | 0 | 0 |
| flow | catchment | 795433 | 25852 | 0 | 0 | 0 |
| flow | district | 795433 | 7613 | 0 | 0 | 0 |
| flow | block | 795433 | 62658 | 0 | 0 | 0 |
| chan | catchment | 98241 | 2797 | 0 | 0 | 0 |
| chan | district | 98241 | 3812 | 0 | 0 | 0 |
| chan | block | 98241 | 25377 | 0 | 0 | 0 |

- Every edge whose ends lie in different folds is flagged cut, and both ends of every such edge are border nodes (border = 1), so no scored test node and no node that trains touches a cross-fold edge under any scheme.
- At fit time the graph models cut every edge with exactly one end in the held set (`held[s] != held[t]`; `src/models/pgnn.py` fit_predict, `src/models/controls.py` graph()), held = outer unit (+ inner validation unit for inner fits), and drop nodes next to a cut edge from the labelled set. Edges inside the held unit stay (unlabelled context at prediction time).
- Each outer test set in the predictions equals the recomputed set (fold = f, hill, border = 0) for all 193 of 193 model x unit files checked (cv, lodo, blk and all).

### 3. No covariate postdates its landslide: FAIL (strict reading); by design under the framework's first-full-year rule

A landslide node takes the annual covariates of the year before its landslide (clamped to 2000-2016). Checked the `*_year_used` columns of features_annual.parquet for all 412 landslide nodes:

| covariate | landslide nodes | covariate year >= landslide year | example |
|---|---|---|---|
| t2m_annual | 412 | 4 | node 73437.0: landslide 2000, covariate 2000 |
| soil_water_l1_annual | 412 | 4 | node 73437.0: landslide 2000, covariate 2000 |
| ndvi_annual | 412 | 4 | node 73437.0: landslide 2000, covariate 2000 |
| ndmi_annual | 412 | 4 | node 73437.0: landslide 2000, covariate 2000 |
| nbr_annual | 412 | 4 | node 73437.0: landslide 2000, covariate 2000 |
| s1_vv_annual | 412 | 211 | node 5329.0: landslide 2015, covariate 2015 |
| s1_vh_annual | 412 | 211 | node 5329.0: landslide 2015, covariate 2015 |
| dw_tree_prob_annual | 412 | 211 | node 5329.0: landslide 2015, covariate 2015 |

- Sentinel-1 VV/VH and Dynamic World tree probability start in 2015, so all 153 landslide nodes dated 1990-2014 carry 2015 values (1-25 years after the landslide) and the 58 dated 2015 carry same-year values: 211 of 412 positive nodes. Negatives paired with those years get the same 2015 layers, so the substitution is symmetric, but a 2015 radar or land-cover composite can show an older scar. ERA5/optical: four nodes (three 1990, one 2000) use 2000.
- This is the framework's first-full-year rule; the G2 audit (`src/eval/leakage.py`, check 3) counts these cases and does not fail them. The S22 check as worded is not met; whether the rule is acceptable is the author's call (it was accepted at G2). One positive node (43233) has no landslide year and takes a random paired year.
- No annual covariate year exceeds 2016 for any landslide node; training landslides end in 2017, so nothing postdates the 2023 storm or the 2018-2026 test events. Static layers dated after many training landslides (WorldCover 2021, canopy 2020, OSM roads 2024, buildings 2016, camps 2017) are used as static factors by design and are not part of this check; the gate's human-modification inputs (hill cutting 2013, roads 2024, buildings 2016) are among them.
- Daily model: soil moisture enters with a one-day lag; ari7 is the 7-day antecedent rain index of the day itself (nowcast), not later data.

### 4. Tuning never read an outer fold: PASS

- 191 searches with history.csv (S10-S17, WOA / TPE / random): no history column holds an outer or test metric (0 with one); in every run the settings in best.json are the history row with the highest inner AUC (0 exceptions) and best_inner_auc equals that maximum (0 exceptions); every search ran its full budget. outer_auc in best.json is computed after the search by the final fits.
- 23 fixed-settings runs (S15 blk comparability x 20, S23 storm controls x 3) take the stage-3 settings of the catchment fold with the highest inner AUC (verified: XGB cv1, physics GNN cv2, SAGE cv2, GCN cv4, R-GCN cv3), a rule that reads no outer metric. Caveat: for the block partition those settings were tuned on catchment folds whose inner data overlap the block test areas (hyper-parameter reuse, no label of the scored block enters a fit).
- Code read: the objectives (`cells.inner_objective`, `controls.inner_objective`, `pgnn.inner_objective`) score only `inner_splits` validation nodes; the GNN objective uses the calibration fitted without the outer unit (cv<o>), which includes the inner validation unit's labels - a within-training-area effect on tuning only.

## Not recomputed or not applicable

- Taiwan zero-shot AUCs: **not applicable (deferred)** in this project (README); not searched for.
- Not recomputed (outside the S22 list or needing refits): data-cleaning counts and graph summary; Moran's I of residuals (999 permutations); physical-consistency shares (192 rows) and gate shares (12); robustness checks K01-K10 tables; adversarial validation AUCs and area of applicability (need XGBoost refits); location-proxy comparability; daily calibration, coefficients, alert thresholds, lead times, published thresholds, storm hindcasts and NASA native-map rows; the 2023 Bandarban sub-test intervals (point differences were recomputed and match). In all 589 of the 2,278 results-log rows are not compared; the per-source counts are in `verify/out/not_recomputed_by_source.csv`.
- Upazila AUC intervals are not in the results log (point AUCs are and match); my 2,000 upazila resamples give bounds up to 0.08 away from forward_years.csv, which used 500 of its 2,000 draws on 51 upazilas (very discrete statistic).
- Brier score recomputed as mean (expit(log-odds) - y)^2 and AP with scikit-learn; both match. SR-AUC and capture at 1/5/10/20 % match.

## Observations (not mismatches)

- Best expert by mean catchment AUC is xgb_full (0.862 vs physics GNN 0.844, FoS 0.626), as reported.
- 2023 storm: hybrid minus XGBoost +0.035, reported interval [-0.000, +0.092], recomputed [+0.0005, +0.089]: the lower bound sits on zero, so whether this interval 'excludes zero' depends on the random stream; the reported Holm p (0.156) and the recomputed (0.144) agree that it is not significant. Text should not call this interval positive.
- Holm-adjusted p values near 0.05 in the 45-comparison ladder family are at the resolution of a 2,000-draw bootstrap (minimum raw p 1/1000 x 45 = 0.045): `sig = True` for xgb_full vs xgb_b16 (cv, AUC and SR-AUC) is not robust to the draw.
- Hill definition: S09 calibration takes slope_p90 from the earlier project's physics.parquet; every other step uses features.parquet. The two disagree on 676 nodes (hill sets of 210,966 here); calibration training counts are ~600 nodes larger. Not a leak (fold exclusion is exact); a consistency note.
- lodo3 physics GNN: two of ten members diverged (non-finite) and were dropped from the member mean, as documented; the recomputed values reproduce this.
- fos_pub scores nodes without a FoS as -99 (most stable); reproduced as documented in headline.py's docstring.
- Daily 'LOYO all years' = district-days of years holding at least one trigger day (36,110 days); with all 46,920 days ari7 AUC would be 0.9370 instead of 0.9374.

## Author decision (2026-11-15)

Covariate-date check 3: the author accepts the first-full-year rule, as at gate G2, and keeps the Sentinel-1 and Dynamic World covariates. No rerun is needed. Instead the manuscript Methods now state the extent: 211 of 412 training landslides (all dated 2015 or earlier) take 2015 Sentinel-1 and Dynamic World values, as do their paired non-landslide nodes, and four 1990/2000 landslides take 2000 climate and optical composites. With this decision and no computational mismatch, S22 "Done when" is met; S20-S21 are not rerun.

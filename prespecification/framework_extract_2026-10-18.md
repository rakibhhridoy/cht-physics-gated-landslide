# Pre-specified comparisons, tests and decision rules (18 October 2026)

This file reproduces, verbatim, four sections of the study framework that fixed the comparisons, metrics,
validation designs, statistical tests, Holm families, robustness checks and decision rules before any outer
fold was scored (first scoring on 30 October 2026) and before the 2023 storm inventory was scored. The
source is the framework PDF created on 18 October 2026, 17:27 (UTC+6), pages 5-6 and 24-31,
omitting the AlphaEarth section on pages 29-30
(SHA-256 of the PDF: 43d6e4ede9d1589dab3fd56d8b7d7558d30533505f367062d91c58d40465477e). Only the page headers and footers were removed.

Sections: Claim and comparison design; Validation, transfer and metrics; Robustness checks; Decision rules.

How the article relates to this plan:

- The pre-specified headline (the physics-gated hybrid beats every expert) was not supported, and the
  decision rule for that case was applied: the article reports the hybrid as matching the best expert.
  The outcome of every rule is in `results/decision_rules.csv`.
- The Western Foothills of Taiwan tests and the AlphaEarth embedding comparison were deferred and were not
  run; the article does not report them.
- Comparisons added after these rules were fixed are labelled exploratory in the article and lie outside
  the pre-specified Holm families.

```text
  Claim and comparison design
  The paper makes one headline claim and tests it in a fixed order. The physics-gated hybrid
  ranks held-out landslides better than each of its three experts and better than
  conventional baselines; the two learned experts must also beat the baselines, and the
  physics-only FoS must beat its physics references. If a step fails, the decision rules below
  say what the paper reports instead.

    Tier             Models                    Inputs                    Role in the claim

    0 · Baseline     Logistic regression,      The 16 baseline           What a standard
    floor            random forest,            covariates of Fang et     study would report
                     multilayer perceptron,    al. (2026)
                     gradient-boosted trees

    1 · Baselines,   The same four models      Full factor stack after   Shows what the extra
    full stack                                 screening                 factors add without
                                                                         physics

    2 · Experts      Calibrated FoS (physics   Calibrated strengths;     The GNN and the
                     only); gradient-boosted   full stack; graph and     trees must beat tiers
                     trees (data only);        full stack                0 and 1; the FoS, which
                     physics-guided GNN                                  learns only strength,
                                                                         must beat slope alone
                                                                         and FoS with
                                                                         published strengths,
                                                                         and its gap to the
                                                                         baselines is reported

    3 · Hybrid       Physics-gated stack of    Expert predictions and    Headline: must beat
                     the three experts         gate features             every expert

    Controls         Generic GCN,              As in the model ladder    Show that the
                     GraphSAGE, GAT, R-                                  physics, not the graph
                     GCN; unweighted and                                 or the stacking alone,
                     logistic combiners;                                 carries the gain
                     AlphaEarth models

  Tests. Each comparison is a paired difference on the same held-out nodes: AUC, success-
  rate AUC (SR-AUC) and capture in the top 10% of hill area. Uncertainty comes from 2,000
  paired bootstrap resamples of whole catchments, two-sided 95% intervals, with Holm

  correction across the family of tier comparisons. A step is supported when the interval of
  the difference excludes zero on catchment cross-validation and the sign holds under
  district transfer and in Taiwan.

  Guarding against one lucky fold. Hybrid gains are reported per fold and with each fold
  left out in turn (robustness check 4), so a gain carried by one catchment group cannot
  pass as a regional result.

  Validation, transfer and metrics
  Accuracy on held-out catchments and accuracy under transfer are co-headline measures;
  comparability runs explain gaps to earlier scores and are never used for model selection.
  Random splits inflate scores when nearby cells share information (Brenning 2005; Ploton
  et al. 2020), so no headline number comes from them.

    Protocol              What is held out                   Purpose

    Catchment cross-      5 folds of HydroBASINS level-12    Main accuracy (Schratz et al.
    validation            catchments (Lehner and Grill       2019)
                          2013) with similar landslide
                          counts; tuning and the gate on
                          inner catchment folds

    District transfer     Each district in turn; covariate   Transfer between districts;
                          shift by adversarial validation;   districts with fewer than 30
                          area of applicability (Meyer and   landslide nodes flagged
                          Pebesma 2021)

    Forward test, 2023    Models trained on landslides up    A clean one-event forward test,
                          to 2022, tested on the 1,811       and the test set for the
                          points of the NASA open            AlphaEarth comparison
                          inventory of 6 August 2023

    Protocol               What is held out                     Purpose

    Temporal holdout       Static models trained to 2023,       Transfer to new storms
                           tested on 2024–2026 landslides,
                           including 21–25 Aug 2024 and 5–
                           12 Jul 2026; daily models on
                           held-out years and leave-one-
                           year-out

    Taiwan, zero-shot      Chittagong-trained models            Transfer to an independent fold-
                           applied to the Western Foothills     and-thrust belt
                           with crosswalked strength
                           priors, no Taiwan labels; scored
                           on landslides newly mapped in
                           2018–2024

    Taiwan, few-shot       Fine-tuning on landslides from       Labels each model needs to
                           1%, 5% and 10% of Western            adapt
                           Foothills catchments, 10 repeats

    Taiwan, in-region      Training and testing within the      Upper bound and second-region
                           Western Foothills by catchment       replication
                           folds, and by the forward
                           expanding window of Fang et al.
                           (2026), 2018 to 2024

    Taiwan, storm test     Typhoon Gaemi, 22–27 July            Daily hazard on an independent
                           2024: new 2024 polygons that         storm
                           Sentinel-2 shows forming in that
                           window; daily model against
                           LHASA v2

    Comparability runs     Random 70:30 splits; ten folds of    Placing scores beside earlier
                           5 km blocks                          regional work

    Location-proxy null    Coordinates, annual rainfall and     Exposing protocols that leak
                           distance to faults only, under       spatial structure (Roberts et al.
                           every protocol                       2017)

  Taiwan inputs. Labels come from the ARDSWC annual inventories, 2017–2024, as in Fang
  et al. (2026): a landslide in year t is a newly mapped polygon of at least 5 cells at 10 m that
  was absent in year t − 1, reduced to its highest cell. The annual layers are snapshots, so
  they date a failure only to its release year; only the Gaemi storm test uses dates, and only

  for polygons confirmed by Sentinel-2. Inputs are the same 30 m global stack (FABDEM,
  GLO-30, SoilGrids, Pelletier depth, SoilKsatDB, WorldCover, OSM, building footprints,
  HydroBASINS, IMERG), corrected against Central Weather Administration station
  records, with formations from the Central Geological Survey map. Formations are
  crosswalked to the Chittagong material classes by lithology (sandstone-dominated,
  interbedded, mudstone-dominated, unconsolidated), so the zero-shot run uses
  Chittagong posteriors; a second variant uses published Taiwan strength values. Caveats:
  higher relief, earthquake history (the 1999 Chi-Chi earthquake struck the Western
  Foothills), typhoon rather than monsoon peaks, and release-year rather than event dates.
  Fang et al. found that 2024, the year of the Hualien earthquake and Typhoon Gaemi, was
  the hardest forward year in Taiwan; the Western Foothills lie far from Hualien, but 2024 is
  still reported on its own.

  Metrics. Ranking: AUC and average precision. Area: success-rate curves and their area
  (SR-AUC; Chung and Fabbri 2003), with the share of held-out landslides captured in the
  top 1%, 5%, 10% and 20% of hill area (Fang et al. 2026). Transfer loss relative to catchment
  AUC; Brier score and reliability diagrams; Moran's I of node residuals with 999
  permutations. Differences between models come from 2,000 paired bootstrap resamples
  of whole catchments (static) or district-years (daily), with two-sided 95% intervals and
  Holm correction across each family of comparisons; DeLong tests (DeLong et al. 1988) are
  given for comparison with earlier work. Reporting follows the checklist of Reichenbach et
  al. (2018).

  Physical consistency. The share of each model's top 10% of hill area on very safe nodes,
  defined as πpub < 0.05 under saturation using published priors, never the calibrated
  values used in training, so it is independent of every model scored against it. The check
  rests on the finding that high statistical scores do not guarantee geomorphically plausible
  maps (Steger et al. 2016). Landslide density on held-out folds is compared between that
  area and the rest of the top-ranked area. Plain networks with no physics are scored too,
  so a low share is credited to physics only if they do not match it.

  Robustness checks
  Ten checks test whether the hybrid's lead survives changes that should not matter. Five
  follow the evaluation design of Fang et al. (2026); the rest test the choices this framework
  makes. Each is run in Chittagong, and checks 1 to 6 are repeated in Taiwan. A check passes
  when the hybrid still ranks first and its gain over the best expert keeps its sign in every
  variant; the share of variants in which the gain's 95% interval excludes zero is reported
  alongside.

    Check                 What changes               What it rules out          Source of design

    1 · Terrain strata    Every metric repeated      Scores earned by           Fang et al. 2026
                          on slope units with        separating hills from      (steep-slope
                          median slope of 20° or     plains, or only on cut     domain)
                          more, and separately       slopes
                          on natural and on
                          modified slopes

    2 · Near and far      AUC against non-           Skill that comes from      Fang et al. 2026
    negatives             landslide nodes 20–        easy, distant
                          200 m from a mapped        negatives
                          landslide and against
                          those farther away,
                          with a 0–20 m
                          exclusion zone

    3 · Failure history   Held-out landslides        Skill that only re-finds   Fang et al. 2026
                          split into reactivated     old scars
                          ones (on or beside an
                          earlier scar) and first-
                          time failures

    4 · Partition and     Catchment folds            A result tied to one       Fang et al. 2026 (two
    fold influence        against latitude-band      way of cutting the         partition schemes);
                          folds and 5 km blocks;     map, or carried by         this framework
                          the hybrid gain            one fold
                          recomputed with
                          each catchment fold
                          left out in turn

    5 · Frozen model      Models trained on          Skill that needs           Fang et al. 2026
                          landslides up to 2017,     constant retraining; a
                          frozen, then scored on     sharp drop flags a
                          each year 2018–2026        new trigger regime
                          without retraining; in
                          Taiwan, trained on
                          2017 → 2018 and
                          frozen

    Check              What changes                 What it rules out        Source of design

    6 · Sampling and   Near-to-far negative         Results tuned to one     Fang et al. 2026
    size thresholds    mixes of 1:1, 1:2 and 2:1;   sampling design
                       exclusion buffers of
                       10, 20 and 50 m;
                       minimum polygon size
                       of 1 to 20 cells

    7 · Mapping unit   Three r.slopeunits           A result made by one     This framework
                       delineations; whole          choice of unit or
                       slope units against          scoring rule; slope
                       height-band                  units give lower but
                       segments; cell models        steadier scores than
                       scored by node mean,         cells (Su et al. 2026)
                       90th percentile and
                       maximum

    8 · Inventory      Points moved within          A result that rests on   This framework
    perturbation       their stated accuracy        misplaced, road-
                       (100 draws); news-           biased or noisy labels
                       only records dropped;
                       road-side records
                       thinned to the hill-
                       wide road-distance
                       distribution; label-
                       noise flags removed

    9 · Input source   FABDEM against GLO-          A result tied to one     This framework
                       30; raw against gauge-       data product
                       corrected IMERG and
                       ERA5-Land rain;
                       SoilGrids against
                       HiHydroSoil
                       conductivity

    10 · Tuner, seed   WOA against TPE and          A result that depends    This framework
    and ensemble       random search; 10            on lucky tuning or
                       seeds; ensembles of 1,       initialisation
                       5 and 10 members

  Decision rules

    Test                            If supported                     If not

    Hybrid beats every expert       Headline: the physics-gated      Lead with the best expert;
    on catchment AUC and SR-        hybrid is more accurate than     the hybrid is reported as
    AUC (paired bootstrap,          physics alone, the physics-      matching it while keeping
    Holm)                           guided GNN and the trees         physical consistency

    Hybrid gain survives each       Regional claim                   Claim limited to the terrain
    fold left out (check 4)                                          where the gain sits, named
                                                                     in the abstract

    The GNN and the trees beat      The nested comparison is         The expert that fails is
    the baseline floor and the      reported in one figure           named; the hybrid is still
    full-stack baselines; the FoS                                    compared with the best
    beats its physics references                                     baseline

    Physics gate beats the          The physics gate is a            Combination is credited, not
    unweighted and logistic         contribution                     the gate
    combiners

    Physics models lose less        Co-headline in title and         One paragraph; catchment
    under district transfer         abstract                         accuracy leads

    Bounded routing works           Routing stays a claimed          Wetness described as static
    (critical recharge near         mechanism                        saturation
    SHALSTAB, routing adds
    AUC)

    Graph edges add skill over      Graph reported as a              One sentence in Results or
    no edges                        contribution                     the Supplement

    Hybrid beats the best           "Outperforms satellite-          Reported as matching them
    AlphaEarth model (2023          embedding models"                with calibrated, physically
    forward test and Taiwan)                                         interpretable output

    Hybrid holds its lead in the    Generality claim in abstract     Reported as a limit of
    Western Foothills (zero-        and title; Taiwan gets its own   transfer; Taiwan in the
    shot or few-shot)               Results section                  Supplement

    Hybrid passes at least 8 of     "Robust to sampling,             Each failed check is named
    the 10 robustness checks        partition, unit, input and       in Results with its effect size
                                    tuning choices"

    Test                             If supported                         If not

    Ranking unchanged under          One sentence: results do not         The tuner effect is reported
    TPE and random search            depend on the tuner                  beside the headline

    Daily model beats LHASA          "Exceeds LHASA"                      "Matches or exceeds
    on held-out years and on                                              LHASA"
    Gaemi

    Hybrid keeps physical            The gate keeps the trees'            Trade-off and gate maps
    consistency close to the         accuracy without their               reported
    GNN                              implausible hotspots
```

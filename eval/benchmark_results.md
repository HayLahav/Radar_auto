# Benchmark results: Tier 1 radar odometry on nuScenes-mini

All numbers are means over the **8 moving scenes** (GT path > 10 m) of the 10 nuScenes-mini scenes, full length
(~20 s each). They were copied from the run outputs (`tier1_results.md`, `baseline_comparison.md`,
`hybrid_comparison.md` in `MyDrive/Radar_ego_data/results/`); the code that produced them is in `src/`.

**Setup.** 5 radars fused (RADAR_FRONT, FRONT_LEFT, FRONT_RIGHT, BACK_LEFT, BACK_RIGHT), ~13 Hz, valid points only.
State per frame (v_x, v_y, w_z) in the ego frame; yaw rate is observable because the radars sit at different lever arms.
Sign convention verified against ground truth (89.5% of points match +H·xi_gt, 2.2% match -H·xi_gt).
Ground truth = nuScenes `ego_pose` (lidar-map localisation, planarised), **not RTK-GPS**.
Metrics: ATE = RMS position error with both trajectories starting at the identity (no alignment);
RPE = mean relative translation error over 10/25/50/100 m segments; rot = relative rotation error per 100 m;
velocity RMSEs over frames with GT speed > 0.5 m/s.

## Main table

| method | ATE [m] | RPE [%] | rot [deg/100 m] | RMSE v_x [m/s] | RMSE v_y [m/s] | RMSE w_z [deg/s] |
|---|---|---|---|---|---|---|
| OLS (unweighted Doppler) — Baseline 1 | 54.7 | 20.9 | 81.4 | 0.406 | 0.509 | 11.8 |
| ICP, geometry only — Baseline 2 | 4.69 | 7.08 | 5.76 | 1.27 | 0.618 | 1.38 |
| ICP + constant-velocity init | 4.35 | 6.29 | 4.16 | 1.19 | 0.592 | 1.24 |
| Robust IRLS (Huber), Doppler | 6.62 | 3.45 | 13.9 | 0.119 | 0.0983 | 1.62 |
| **Robust IRLS + non-holonomic prior — Proposed (Tier 1)** | 6.31 | 3.41 | 13.5 | 0.119 | 0.0944 | 1.57 |
| Hybrid: Doppler-init ICP | 4.29 | 6.03 | 4.9 | 1.18 | 0.597 | 1.25 |
| Hybrid: Doppler translation + ICP rotation | **2.37** | **1.72** | 4.9 | 0.126 | 0.0886 | 1.25 |

Not NDT: the "ICP / NDT" baseline of the brief is represented by point-to-point ICP only.

## Ablations (IRLS + prior, mean score = ATE / path length × 100)

| configuration | score [%] | RPE [%] | rot [deg/100 m] | w_z RMSE [deg/s] |
|---|---|---|---|---|
| all 5 radars | 4.83 | 3.41 | 13.51 | 1.57 |
| drop FRONT | 8.27 | 5.57 | 17.71 | 1.76 |
| drop FRONT_LEFT | 5.88 | 3.81 | 15.43 | 1.69 |
| drop FRONT_RIGHT | 7.24 | 4.33 | 16.33 | 1.90 |
| drop BACK_LEFT | 6.90 | 4.22 | 17.12 | 2.21 |
| drop BACK_RIGHT | 4.91 | 3.67 | 16.21 | 2.01 |
| only FRONT (3 DoF + prior) | 6.81 | 5.70 | 16.92 | 2.06 |
| all radars, w_z fixed to 0 | — | 15.4 | 60.2 | 5.28 |
| front radar, w_z fixed to 0 | — | 14.1 | 60.2 | 5.28 |

Yaw-rate observability from multi-radar Doppler is the main reason Doppler odometry works at all (15.4% -> 3.4% RPE).

## Findings

1. Robust IRLS beats plain OLS by ~9x in ATE and ~6x in relative error.
2. Doppler gives accurate **speed** (v_x RMSE 0.12 m/s vs ~1.2 m/s for ICP) and better relative translation than ICP (3.4% vs 6.3%).
3. Doppler's **heading** drifts: the yaw rate has a pooled bias of ~+0.5 deg/s (scale 0.955), concentrated in three slow/urban scenes
   (0916 +2.1, 0757 +1.1, 1077 +0.8 deg/s), worst at 2-5 m/s. No single radar is responsible (ablation).
4. ICP's heading is drift-free (4.2 deg/100 m vs 13.5), so ATE is better than Doppler's despite worse translation.
5. A Doppler->ICP hybrid takes each method's strength: ATE 2.37 m, RPE 1.72%. Using Doppler only to initialise ICP gives almost nothing.
6. The non-holonomic prior and the tuned parameters made no reliable difference: prior gain is within noise; leave-one-scene-out tuning of
   sigma / yaw-rate prior / smoothing was **not better** than the default held out (5.12% vs 4.83%).

## Limitations (read before citing)

- Only 10 short scenes (8 moving), mostly urban, **no snow, fog or heavy rain**; 3 night scenes and 1 "after rain" scene.
  Radar is lighting-independent, so night proves nothing about weather. **The adverse-weather claim is untested.**
- The hybrid is a Doppler->ICP cascade, i.e. the architecture the project brief argues against; it was designed after
  seeing diagnostics from the same scenes (not tuned on them). It is the bar a joint model must beat.
- Doppler sigma (0.25 m/s) was not tuned; ICP uses default settings.
- ICP is point-to-point, not NDT. Ground truth is lidar localisation, not RTK-GPS.
- Time skew between the 5 radars within a frame is ignored.
- nuScenes radar has no elevation (z = 0), so v_z is not estimated.

## Artifacts (on Drive: `MyDrive/Radar_ego_data/results/`)

`tier1_trajectories.png`, `tier1_method_comparison.png`, `tier1_velocity_timeseries.png`, `tier1_overlay_*.png`,
`baseline_trajectories.png`, `hybrid_trajectories.png`, `diagnostics.png`, `tuning_per_scene.png`, `dataset_analysis.png`,
and TUM trajectories (`traj_*`, `base_*`, `hyb_*`) for `evo`. Trajectory overlays were produced by the project's own code, not `evo`.


## NVIDIA PhysicalAI-Autonomous-Vehicles, chunk 0 (4 clips, 9 short-range radars, 90-336 m each)

Setup: `radar_config = low` (9 srr_0 radars), detections with `exist_probb >= 50` and range >= 3 m, ground truth = egomotion
labels (consistent with pose differences to 0.02 m/s). Doppler sign and the extrinsic convention (sensor -> rig, as stored)
were verified against the ground truth: 70-89% of detections within 0.5 m/s of H*xi_gt, 3-4% with the opposite sign.
Weather is NOT labelled in this dataset, so this table says nothing about adverse weather.

**Finding: Doppler wrap-around.** At ego speeds near 18 m/s the front and rear radars report Doppler wrapped at about 29.6 m/s
(pooled |residual| median 29.61, IQR 29.2-31.0, n = 71k). The field `doppler_ambiguity` (52-58) does not describe it.
Without correction the 336 m clip failed (IRLS+prior ATE 120 m, speed RMSE 2.9 m/s, yaw-rate RMSE 14.7 deg/s) because the
solver saw a self-consistent but wrong set of values (outlier fraction 0.00). After `dealias.py` (span 29.6):

| clip | method | raw ATE m / RPE % | de-aliased ATE m / RPE % |
|---|---|---|---|
| 038678de (336 m) | IRLS+prior | 120.1 / 11.6 | 11.6 / 1.33 |
| 038678de | Hybrid | 59.1 / 8.5 | 3.3 / 1.13 |
| other 3 clips | any | unchanged (<= 0.1 m, no harm) | |

Mean over the 4 clips, de-aliased: OLS ATE 12.2 / RPE 5.9 % / rot 17.2 deg per 100 m; IRLS+prior 6.4 / 2.35 % / 6.5; Hybrid 3.0 / 1.99 % / 4.5.
Scan-matching on the same clips (raw data, not affected by de-aliasing): ICP RPE 5.9-39 %, NDT 5.5-67 %; Doppler wins on translation, ICP on rotation, same as nuScenes.

Limits: 4 clips from one chunk; span estimated on ONE clip using the ground truth (one constant tuned); sigma not tuned; weather unknown;
the span is a fact about this radar type and speed range, not verified at other speeds.

### Update: span follows `doppler_ambiguity`, and 32 held-out clips

The "limits" above turned out to matter. On 20 clips (13k frame-radar samples at speed > 10 m/s) the wrap span is NOT constant:
`span x doppler_ambiguity` = 1679 (IQR 1674-1689, same on all radars), i.e. span = 1679 / ambiguity (32.5 m/s at ambiguity 52, 29.1 at 58).
Span notebook, IRLS+prior, 31 clips with > 50 m of motion (mean / median RPE %): no de-aliasing 30.1 / 5.7; constant 29.6: 7.2 / 3.7; **K / amb: 6.0 / 2.7**
(yaw-rate RMSE 37.2 / 3.3 / 2.1 deg/s). K was fitted with ground truth on clips that include the held-out ones, so that gain is partly in-sample.

32 held-out clips (26 with motion; 6 are stationary, so NaN), 12-100+ m of travel each, de-aliased with K / amb, nothing else tuned:

| method | RPE % mean / median | ATE m mean / median | rot deg/100 m mean / median | yaw-rate RMSE deg/s mean / median |
|---|---|---|---|---|
| Hybrid (Doppler translation + ICP rotation) | **2.95 / 1.52** | 5.2 / 2.1 | 6.5 / 2.7 | 1.08 / 0.94 |
| IRLS + prior | 5.33 / 3.50 | 18.4 / 5.8 | 15.3 / 8.8 | 1.45 / 0.84 |
| IRLS, no de-aliasing | 16.5 / 6.5 | 48.6 / 9.4 | 45.7 / 17.7 | 16.4 / 1.55 |
| OLS | 25.4 / 9.6 | 51.6 / 28.5 | 88.9 / 30.8 | 9.75 / 6.41 |
| ICP | 36.9 / 27.2 | 47.5 / 22.9 | 9.7 / 4.2 | 1.33 / 0.93 |
| NDT | 49.3 / 44.5 | 65.4 / 37.5 | 10.6 / 4.9 | 1.73 / 1.29 |

Winter-month clips (20) vs other (12): IRLS+prior RPE 5.2 vs 5.5 %, Hybrid 1.8 vs 4.5 %. No degradation in winter months. Month is not a weather label
and most of these clips are dry, so this says nothing about snow.
Weakest clips (IRLS+prior RPE): b7c53bdd 29 %, ff302bf1 17 %, 6e14b54a 16 %, 91f49cb7 11 % (slow or short clips; the hybrid rescues 6e14b54a to 1.4 %).
The 16-20 m/s "second residual group" is not a second wrap span (checked on 68 clips): after de-aliasing no residual exceeds 20 m/s. It is a set of detections whose Doppler is near 0 (11-38 % of bad points) while the stationary-world prediction is 12-15 m/s, concentrated on the front-centre and both rear radars (about 32 % of their bad points vs 8-15 % elsewhere), at 10-80 m range. That fits traffic moving with the ego vehicle, but this was not tested against labels. Sign flips are 5-15 % of bad points. Bad points are 7-13 % of all detections, rising with speed.
On the earlier clips, the rain (28a0e99c) and mist (78d3a240) clips were the worst at 53 % and 31 %, with or without de-aliasing; two clips support no weather claim.

Remaining limits: 36 clips from a handful of chunks; K fitted with ground truth; sigma not tuned; weather judged by eye on one frame per clip; K-Radar (real snow) not obtained.

### Update 2: Cauchy kernel (sigma 0.10) and a second, fresh held-out batch

Bad-clip diagnosis (b7c53bdd, ff302bf1, 91f49cb7, the worst IRLS+prior clips at 29 / 17 / 11 % RPE): the metric is not the cause (RPE with all
components set to truth is 0.01-0.03 %), loosening the non-holonomic prior changes nothing, and an oracle gate that keeps only points consistent with
the true motion gives 2.8 / 5.2 / 3.7 %. So the Huber kernel at sigma 0.25 kept the wrong points as inliers. On b7c53bdd the front-centre radar has a median
residual of +2.6 m/s against the truth (43 % of its points agree, 85-94 % on reference clips), concentrated in the +-15 deg cone ahead; consistent with a close
lead vehicle, not tested against labels. A Cauchy kernel with sigma 0.10 fixes it (3.5 / 4.4 / 2.5 %).
Kernel grid, IRLS+prior, clips with > 50 m of motion (mean RPE %): tune set (36 earlier clips) Huber 0.25: 6.03, Cauchy 0.10: 3.78, Cauchy 0.05: 3.60;
first held-out batch (25 clips, contains the three clips above) Huber 0.25: 5.06, Cauchy 0.10: 2.48 (21 clips better, 2 worse, worst +0.5 pp). Without the three clips: 3.5 -> 2.4.

Fresh batch: 32 further clips never used before (the held-out notebook excludes every cached clip), de-aliased with K / amb, IRLS+prior with Cauchy 0.10, nothing tuned on them.
30 have motion (2 are stationary).

| method | RPE % mean / median | ATE m mean / median | rot deg/100 m mean / median | yaw-rate RMSE deg/s mean / median |
|---|---|---|---|---|
| Hybrid (Doppler translation + ICP rotation) | **2.16 / 1.52** | 4.9 / 3.0 | 5.9 / 2.8 | 1.15 / 1.02 |
| IRLS + prior (Cauchy 0.10) | 2.63 / 1.76 | 13.6 / 4.4 | 6.8 / 4.1 | 0.86 / 0.60 |
| IRLS, no de-aliasing | 11.2 / 2.4 | 36.1 / 4.4 | 24.3 / 6.2 | 10.7 / 0.74 |
| OLS | 16.2 / 9.9 | 48.2 / 21.6 | 50.5 / 27.9 | 5.68 / 4.67 |
| ICP | 32.9 / 21.1 | 50.0 / 18.1 | 9.4 / 6.3 | 1.43 / 1.22 |
| NDT | 42.6 / 38.1 | 62.9 / 31.7 | 9.3 / 6.6 | 1.73 / 1.47 |

Winter-month clips (20) vs other (12): IRLS+prior 3.04 vs 2.01 %, Hybrid 1.97 vs 2.43 %: no consistent winter effect; month is not weather and weather was not labelled for this batch.
Worst clips: 4c4fb504 (12.4 %, hybrid 3.8 %) and 8a55799c (11.4 %, hybrid 0.57 %). Without de-aliasing five clips fail outright (d5621661 61 %, d0323299 77 %, 23a7581f 112 %).
Note: this batch overwrote `nvidia_heldout_selection.csv` / `nvidia_heldout_results.csv` on Drive; the earlier batch's per-clip numbers are in this file above.

### Update 3: the remaining bad clips are a per-clip radar yaw-offset (calibration) error

4c4fb504 (12.4 %) and 6e14b54a (12.3 %) are not fixed by the kernel, the de-aliasing or an oracle gate. Replacing only the estimated yaw rate by the truth gives 0.68 % and 0.25 %.
The estimated yaw rate has a constant bias proportional to speed (+2.6 and +5.3 deg/s, 0.29-0.30 deg/s per m/s, even when driving straight).
Across 84 clips with motion: median bias 0.018 deg/s per m/s, but 13 clips (15 %) exceed 0.1; the largest are d379922d (0.385, RPE 15.9 %), 4c4fb504, 6e14b54a, 8a55799c (0.278, 11.4 %) and 78d3a240 (0.182, 33 %).
The stored extrinsic yaw of each radar varies by 0.35-1.2 deg (std) between clips, and the two bad clips are within +-1.1 deg of the mean (not outliers).
Fitting one yaw offset per radar against the true motion gives the same pattern on both clips, about -1 deg on the front-facing radars (front_center, corner_front_left/right) and +0.3 to +0.6 deg on the rear radars; applying it brings RPE to 1.49 % and 0.53 % and the yaw-rate bias to 0.13 and 0.11 deg/s, and leaves three good clips unchanged (0.31 -> 0.27, 0.50 -> 0.51, 0.84 -> 0.47).
A front/rear antisymmetric yaw error of about 1 deg is read by the solver as rotation. The offsets were fitted with the ground truth (oracle); a GT-free self-calibration is not built yet. The hybrid (ICP rotation) already avoids the problem (3.8 % and 1.4 % on these two).

### Update 4: GT-free yaw self-calibration (first run, 25 clips: the 13 most biased + 12 others)

One number per clip (`a`: line of sight rotated by a * cos(mount yaw)), chosen so the Doppler yaw rate matches the hybrid's ICP yaw rate; applied only if the cost drops by >= 15 % and |a| >= 0.3 deg. Pytest: 100 passed.
The fitted `a` agrees with the oracle fit that uses the true yaw rate (corr 0.97 over 10 clips). IRLS+prior RPE: 4c4fb504 12.4 -> 2.24 %, 6e14b54a 12.28 -> 0.71 %, 8a55799c 11.35 -> 1.17 %, d379922d 15.88 -> 3.27 %, 4633eb8a 6.17 -> 0.72 %, 64a14b98 6.16 -> 1.41 %, 77534515 5.94 -> 2.11 % (oracle 0.84).
Biased group (13 clips, |bias| > 0.1 deg/s per m/s) mean RPE 9.67 -> 5.17 % (oracle 4.42); other 12 clips 1.56 -> 1.91 % because of one false positive.
Failures: c16b5505 (a = -0.83, cost gain only 0.18) went 1.69 -> 6.67 %; three small oracle corrections were missed (f9dfcba8 a = -0.26 below the 0.3 threshold, 5.78 vs oracle 1.12 %; e259cc54; ff302bf1). 78d3a240 (33 %) is not a yaw-offset problem: a = 0.06 and the hybrid is also 26.9 %.
Better on 8 clips, worse on 1, unchanged on 16. The hybrid does not benefit (0.60 -> 1.33 and 0.57 -> 0.95 on two biased clips; it is already insensitive to the yaw bias because its rotation comes from ICP).
The thresholds were fixed before this run; changing them afterwards is tuning, so they are re-examined on the other clips in Radar_ego_nvidia_selfcal2.ipynb.

## Update 5: self-calibration validated on the remaining 59 clips (set B)

Set B = the 59 other moving clips, none with a large yaw bias (all in the "other" group, bias below about 0.1 deg/s per m/s). Same pre-registered rule (min_gain 0.15, min_abs 0.3 deg).
- Pre-registered rule on B: applied on 3 clips, better on 3, worse on 0. Mean RPE 1.84 -> 1.77, median 1.62 -> 1.62.
- Rule picked by the sweep on A (gain 0.30, no size limit): on B it applied to 10 clips, better 7, worse 3 (worst +2.47 pp), mean 1.75. Not better than the pre-registered rule, so thresholds are unchanged.
- Always applying the fitted a: mean 1.62, but worse on 10 of 59 clips (worst +2.47 pp, e.g. b04bf809 0.52 -> 2.99).
- Limit: B has no strongly biased clips, so it shows the rule does no harm on healthy clips and fixes three mild ones (b7c53bdd 3.50 -> 2.16, dab78a88 3.46 -> 2.39, 28a0e99c 6.16 -> 4.65). The large-bias gain (set A) rests on 13 clips from a few chunks.

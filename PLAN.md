# Radar_ego plan (revised)

## Decisions
- **Dataset:** nuScenes-mini (6 cameras, as Alpamayo needs; radar has no elevation, so v_z is unobservable and the non-holonomic prior carries it). View-of-Delft is optional, radar-only experiments (1 camera, 3D radar). Boreas dropped unless Cell 5 finds per-point Doppler.
- **No DINO.** Tier 2 BEV latent = plain convolutional VAE. Alpamayo is a consumer of Tier 1/2 output, not a latent encoder.
- **Alpamayo 2 Edge is the last, optional stage.** Inputs per model card: 6 cameras (22 frames), 20 ego poses at 0.1 s, nav text; no radar input. Radar enters via the ego-pose history (`src/alpamayo_interface.py`). Prompt text / fine-tuning are later experiments.

## Order of work
1. Tier 1 on nuScenes-mini: loader -> IRLS -> trajectory -> evo vs GT. Run sign check (`check_sign_against_gt`) first. Report t_rel / r_rel / ATE vs OLS and ICP baselines.
2. BEV + telemetry + demo figure on real frames.
3. Tier 2: synthetic scene generator with GT, joint DiT + regression-head baseline, advection-consistency loss. Question to answer: does diffusion beat IRLS and the plain regression head?
4. Tier 3 (only if 1-3 hold up): Alpamayo with radar-derived ego history vs. its own history, under degraded cameras. Needs H100-class GPU (validated) / >=16 GB, Python 3.12, PyTorch 2.8, transformers 5.17.

## Open risks
- nuScenes-mini is tiny (10 scenes); radar rate ~13 Hz, not 10 Hz (handled by interpolation).
- Doppler cannot observe yaw rate; omega must come from IMU/CAN or scan matching.
- Alpamayo input spec is from a model-card summary; verify against NVlabs/alpamayo2-edge before relying on it.

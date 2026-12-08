# DriveTwin-3D: Physics-Informed Spatiotemporal Traffic Accident Anticipation with a Real-Time 3D Digital Twin

DriveTwin-3D is a zero-leakage traffic accident anticipation system and real-time Three.js 3D Digital Twin running natively on Apple Silicon (`torch.device("mps")`).

## Scope & Dataset Protocol
- **Dataset**: Labeled Nexar Dashcam Collision Prediction training corpus only (**1,500 MP4 videos**: **750** `collision_or_nearmiss`, **750** `normal` driving clips). Because Nexar public/private challenge test labels are withheld, **no external leaderboard claims are made**.
- **Primary Task (Declared Pre-Run)**: Binary anticipation of `collision_or_nearmiss` vs. `normal` across causal pre-event horizons `ΔTTE ∈ {500, 1000, 1500} ms`.
- **Secondary Sub-Analysis & Known Limitation**: Post-hoc subgroup breakdown for `collision`-only vs. `normal` clips (using the same trained model without re-training on collision-only labels).
- **Scale-Calibrated Physics**: Depth-Anything-V2-Small relative depth is scale-calibrated using detected vehicle width priors (`W_prior`, with ±10% and ±20% real-model sensitivity testing), combined with ego-motion-compensated optical-flow focus-of-expansion (FOE) divergence, bounding-box expansion rate, closing speed `-dZ/dt`, `TTC⁻¹`, and ego-conditioned `GATv2` graph attention. Because no LiDAR range ground truth exists in Nexar, range estimates are explicitly designated **scale-calibrated** rather than metric.

## Reproducible Pipeline & Integrity
1. **Splits (`data_pipeline/splitter.py`)**:
   - **Sealed 10% Holdout**: `data/sealed_holdout_ids.json` (151 grouped stratified videos), evaluated **exactly once** after tagging the frozen configuration `config-frozen`.
   - **5-Fold Outer × 3-Fold Inner Nested CV**: `data/nested_splits.json` over 1,349 development videos grouped strictly by `video_id`. Normalization statistics, backbone/resolution/lever selection, meta-learner fitting, temperature scaling, and Youden-J/Balanced-Accuracy thresholds are fit inside inner folds only.
2. **Causal Extraction**:
   ```bash
   make ingest
   make physics
   make backbones
   ```
3. **Nested 5-Fold × 3-Seed Evaluation & One-Shot Holdout**:
   ```bash
   make nested-cv
   git tag config-frozen
   make holdout
   make verify
   ```
4. **3D Digital Twin Workstation & Publication Assets**:
   ```bash
   make demo      # http://127.0.0.1:8000 (light-mode Apple Sequoia macOS UI)
   make assets    # Exports table1..7.tex, fig01..21, figS1..S9 in exports/paper_assets/
   make test      # Runs integrity & causal cutoff unit tests
   ```

All metrics in `results/computed_summary.json`, `results/claim.md`, `exports/paper_assets/`, and the web UI are derived strictly from `predictions/oof_predictions.csv` and `predictions/sealed_holdout_predictions.csv` and verified to `< 1e-6` discrepancy by `scripts/verify_results.py`.

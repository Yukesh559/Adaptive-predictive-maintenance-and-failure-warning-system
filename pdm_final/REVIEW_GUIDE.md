# Review guide

## 1. The story in 60 seconds
"Machines give off sensor readings every cycle. We use the NASA turbofan dataset. Three models look at the same readings: one predicts how many cycles are left (RUL), one gives the probability the engine is within 30 cycles of failure, and one flags readings that look unlike a healthy engine. We fuse them into one 0-100 risk score, turn it into a recommendation (Normal / Monitor / Maintenance now) with a service deadline, and explain every alert with SHAP."

## 2. Demo order (dashboard)
1. **Fleet Overview** - pick a subset in the sidebar; engines sorted by risk; colours = recommendation.
2. **Engine Detail** - pick the top engine: risk and RUL over its life, trend, persistence, "Why this risk?" (SHAP).
3. **Custom Input** - click *healthy profile* (risk ~low) then *degraded profile* (risk ~high); move one slider live.
4. **Evaluation** - all subsets table, confusion matrix, baselines, signal AUC, model comparison.

## 3. Key design choices (and why)
- RUL capped at 125: early life carries no failure signal.
- Per-flight-condition normalization (KMeans + scaling): FD002/FD004 mix 6 conditions; without this healthy engines look abnormal.
- Anomaly detector trained on healthy rows only (RUL >= 100) and calibrated on training data so a single engine or typed input still gets a meaningful score.
- Fused score weights 0.40 / 0.35 / 0.25 are a reasonable starting point, **not tuned**.
- Service deadline = predicted RUL minus max(15 cycles, 25% of RUL) - a heuristic safety margin.

## 4. Likely questions - honest answers
- **Where did you train?** `src/train_all.py` / notebook Step 6: three models per subset on the train files; test files are only used for grading.
- **Why is MAE bigger on FD002/FD004?** Six flight conditions add noise; single-condition subsets are easier.
- **Does fusing beat the single signals?** Check Step 10/Evaluation table (ROC-AUC). Quote what you see. If they are about equal, say the fusion's value is one interpretable number plus a recommendation, not extra accuracy.
- **Why not just a 3-sigma alarm?** It's the baseline row in the evaluation; it ignores flight conditions and gives a late warning.
- **Are the weights optimal?** No, untuned; the equal-weight row in the AUC table shows sensitivity.
- **Which error matters?** Near-failure MAE (engines within 30 cycles) and missed failures (false negatives).
- **What does SHAP do?** Splits one prediction into per-sensor pushes toward "at risk" or "safe".
- **Limitations:** simulated data, one failure mode per subset family, untuned weights, no cost model for downtime.

## 5. Sensor names
`src/data_loader.py` contains `SENSOR_NAMES` (e.g. sensor_2 = T24 LPC outlet temperature). Verify against the readme that ships with the NASA dataset before quoting them.

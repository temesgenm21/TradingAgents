# Historical replay and validation

Benchmarking is part of the first implementation. Demonstrating that multiple agents speak plausibly is not sufficient; measure both predictive quality and purchasing usefulness.

## Frozen comparison contract

1. Choose one spot source and quote convention. Build weekday 14:00 Addis snapshots with explicit missingness and audited holiday exclusions.
2. Freeze a chronological development/calibration/test schedule. Decide the feature families, premiums, costs and purchasing policy before looking at final-test results.
3. At each test decision, admit only labels whose entire D..D+29 window has already ended. Also purge training outcomes that overlap the first calibration decision. No random date splits.
4. Use the same dates, thresholds and outcome labels for every model. The runner removes an insufficient-history date from all compared models and records why. Data absence and skipped dates must remain visible.
5. Archive inputs, their hashes, the code revision, model identity, configuration and forecasts. The forecast command refuses overwrite and requires `--replay` for historical dates. Replay does not call data collectors or browser tools.
6. Follow with prospective forecasts written before their outcome windows mature. Pretrained LLM knowledge can contaminate a historical exercise even with perfectly archived tool inputs.

The purchase-date maximum includes the day-1 snapshot. An intraday target touch outside the specified daily observation does not count. Incomplete future windows are unlabeled, not failures. Calendar deadlines do not move to obtain 30 trading observations.

## Baselines and ablations

| Comparison | Available now | What it tests |
|---|---|---|
| Historical empirical maximum-return distribution | Yes | Whether added complexity beats historical base rates |
| Volatility-conditioned historical maximum-return distribution | Yes | Whether a comparable volatility regime improves probabilities |
| Pooled threshold logistic regression | Yes | Simple learned conditional survival probabilities |
| Monotone histogram gradient boosting | Yes | A nonlinear numerical baseline |
| Technical / macro / combined features | Yes, with external as-of feature JSONL | Which evidence family adds predictive value |
| Combined without news / without social features | Yes, with those feature families present | Incremental source value |
| Numeric / same-evidence single LLM / multi-agent / no review | Graph modes available; run on the same frozen bundle | Explanation quality, evidence use, latency and token cost |
| GARCH or path-bootstrap simulation | Follow-up baseline | A parametric/path-based alternative to historical maxima |
| LightGBM-specific model | Follow-up, if justified | Library-specific alternative to the implemented boosting baseline |

The empirical model rescales historical **relative** maxima to the current world price. The volatility baseline selects comparable past 20-observation volatility regimes. They estimate a survival curve at arbitrary dollar-per-gram targets.

Learned models fit on earlier matured episodes, calibrate on a later purged block, and predict the next held-out decision. Calibration is pooled across the fixed target grid; evaluate reliability at each threshold to reveal weaknesses that pooling can hide. Boosting constrains probabilities to decrease as the threshold rises; a logistic fit with the wrong threshold direction is rejected. Parameters are fixed in code rather than tuned on the evaluation dates.

The benchmark refits at each evaluated date using only matured labels. This is a specified online-learning protocol. `--stride 1` evaluates every eligible start; the faster default `20` is a development convenience, not an equivalent daily-purchase simulation. Using several model configurations to select a winner requires another untouched test period.

The LLM explanation modes deliberately share the numerical probability engine. Their Brier scores should be identical when numerical inputs are identical. Do not claim a forecasting gain from adding a debate. To test whether LLM-extracted news/sentiment improves forecasting, supply those archived numerical features and compare against the corresponding ablation. To test whether explanations improve human decisions, run a separate blinded evaluation or predeclared decision protocol.

## Metrics

Implemented: Brier score, clipped log loss, reliability bins and observed hit rate **per threshold**, common-date coverage, and paired calendar-block bootstrap intervals for average Brier differences. Thresholds are averaged within dates before bootstrapping; repeated thresholds are not independent samples. The default block is 60 calendar days, with no IID standard-error claim. Report sensitivity to 30/60/90-day blocks in a full evaluation.

Business results are separate: profit per gram, aggregate profit for one-gram lots, loss rate, maximum single-purchase cash, and peak concurrent cash retained after advances. Compare the chosen probability policy with always-buy on the same evaluated dates and never-buy. The cash simulation assumes immediate advances and cash release on D+30; actual payment delays and financing costs require explicit inputs. It does not report an invented annualized Sharpe ratio or compound overlapping lot profits as independent returns.

Expected gain is estimated from the **full empirical maximum distribution**, not by integrating only the displayed $1–$8 range. When a classifier supplies probabilities, its report explicitly identifies expected gain as a separate empirical estimate. Neither estimate is considered validated until it passes out-of-sample checks.

Additional full-study diagnostics: first-hit timing, maximum-distribution scores, regime/volatility slices, source coverage, calibration drift, human-rated citation support, sensitivity to actual premiums ($2.50–$3.00/g), costs and capital constraints. Add these when the real dataset supports them; do not report fabricated values from a synthetic demo.

## Suggested promotion criteria

- Complete provenance and no detected leakage in audited sample dates.
- Adequate common-date coverage across rising, falling and volatile gold periods.
- Better Brier/log loss and credible per-threshold calibration versus empirical and volatility baselines; avoid a fixed numeric claim before measuring uncertainty.
- Purchasing improvement across plausible premiums/costs, with cash usage reported.
- Social/news features retained only if improvements persist across periods and prospective observation.
- Multi-agent mode retained if its explanation quality or decision usefulness warrants its latency and token cost.

No real historical benchmark or live-provider validation is bundled with the initial code. The offline suite and synthetic demo verify mechanics only.

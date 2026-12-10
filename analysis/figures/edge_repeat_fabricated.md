Test split, all five settings pooled. Score = main-task lookback_hf probability of hallucinated; flagged = score at or above the val-tuned threshold (0.274). AUROC = that group vs all test copied + computed numbers; 95% CI: 1,000 bootstrap resamples of reports.

| Group | n | Median score (Q1–Q3) | Flagged | AUROC vs copied + computed (95% CI) |
|---|---|---|---|---|
| fabricated, repeats an earlier wrong_calc value | 181 | 0.43 (0.27–0.60) | 73% | 0.862 (0.831–0.887) |
| fabricated, other | 1,110 | 0.69 (0.48–0.86) | 90% | 0.929 (0.911–0.942) |
| wrong_calc | 229 | 0.49 (0.30–0.68) | 77% | 0.873 (0.847–0.896) |
| copied | 3,812 | 0.03 (0.01–0.11) | 11% | – |
| computed | 740 | 0.39 (0.28–0.52) | 75% | – |

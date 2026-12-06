# Findings

Based on 3,000 fold-level estimates across 3 dataset(s), 5 model families and 4 calibration treatments. Comparisons are paired on (seed, fold) and p-values are Holm-corrected within each family at alpha = 0.05.

## brfss_2023

### Uncalibrated performance

| Model | ROC AUC (95% CI) | ECE | Brier | Calib. slope |
| --- | --- | --- | --- | --- |
| Gradient boosting (XGBoost) | 0.833 (0.832-0.835) | 0.0088 | 0.0977 | 1.003 |
| Multilayer perceptron | 0.830 (0.828-0.831) | 0.0114 | 0.0986 | 0.976 |
| Random forest | 0.829 (0.828-0.830) | 0.0096 | 0.0985 | 1.070 |
| Logistic regression | 0.823 (0.821-0.824) | 0.0134 | 0.1000 | 1.009 |
| Decision tree | 0.807 (0.806-0.809) | 0.0109 | 0.1020 | 0.905 |

### RQ1: discrimination against logistic regression

- decision_tree vs logistic_regression: AUROC difference -0.0157 (95% CI -0.0169 to -0.0144), adjusted p = 0.0000, significant.
- random_forest vs logistic_regression: AUROC difference +0.0060 (95% CI +0.0053 to +0.0066), adjusted p = 0.0000, significant. Below the pre-specified practical threshold of 0.010, so statistically detectable but not large enough to matter.
- gradient_boosting vs logistic_regression: AUROC difference +0.0104 (95% CI +0.0098 to +0.0111), adjusted p = 0.0000, significant.
- mlp vs logistic_regression: AUROC difference +0.0068 (95% CI +0.0061 to +0.0075), adjusted p = 0.0000, significant. Below the pre-specified practical threshold of 0.010, so statistically detectable but not large enough to matter.

> 2 of 4 differences are significant but smaller than the threshold fixed before the results were seen. With this many paired folds the test detects differences far below the size that would change a decision; read the effect sizes, not the p-values.

### RQ3: effect of recalibration on expected calibration error

Negative differences mean the method improved calibration.

- Decision tree: platt -0.0030*, isotonic -0.0028*, beta -0.0031*
- Gradient boosting (XGBoost): platt +0.0001, isotonic +0.0002, beta -0.0013*
- Logistic regression: platt +0.0002*, isotonic -0.0050*, beta -0.0060*
- Multilayer perceptron: platt -0.0030*, isotonic -0.0029*, beta -0.0041*
- Random forest: platt -0.0017*, isotonic -0.0008, beta -0.0015*

(* adjusted p <= alpha)

### RQ4: best configurations by log loss

| Rank | Model | Calibration | Log loss | ROC AUC | ECE |
| --- | --- | --- | --- | --- | --- |
| 1 | Gradient boosting (XGBoost) | Beta calibration | 0.3145 | 0.833 | 0.0074 |
| 2 | Gradient boosting (XGBoost) | Uncalibrated | 0.3147 | 0.833 | 0.0088 |
| 3 | Gradient boosting (XGBoost) | Platt scaling | 0.3147 | 0.833 | 0.0088 |
| 4 | Multilayer perceptron | Beta calibration | 0.3171 | 0.830 | 0.0072 |
| 5 | Multilayer perceptron | Platt scaling | 0.3173 | 0.830 | 0.0083 |

### RQ5: threshold-based measures (uncalibrated)

The same models judged at threshold 0.5, which software applies by default, and at 0.15, near the outcome rate. Nothing about the models changes between the two columns; only the threshold does.

| Model | Acc @0.5 | Sens @0.5 | Acc @0.15 | Sens @0.15 | MCC @0.15 |
| --- | --- | --- | --- | --- | --- |
| Decision tree | 0.862 | 0.143 | 0.708 | 0.772 | 0.340 |
| Gradient boosting (XGBoost) | 0.865 | 0.198 | 0.739 | 0.781 | 0.378 |
| Logistic regression | 0.862 | 0.172 | 0.742 | 0.752 | 0.366 |
| Multilayer perceptron | 0.863 | 0.189 | 0.736 | 0.771 | 0.371 |
| Random forest | 0.864 | 0.144 | 0.720 | 0.797 | 0.366 |

### RQ6: observed calibration error against the measurement floor

Expected calibration error is positive even for a model whose probabilities are exactly right, because bin frequencies differ from bin probabilities by chance. The floor below is simulated from each model's own predictions at the fold size actually used.

| Model | ECE | Floor (median) | Floor (95th) | Distinguishable? |
| --- | --- | --- | --- | --- |
| Random forest | 0.0087 | 0.0070 | 0.0104 | no, within the floor |
| Gradient boosting (XGBoost) | 0.0090 | 0.0068 | 0.0102 | no, within the floor |
| Decision tree | 0.0111 | 0.0065 | 0.0100 | yes, above the floor |
| Logistic regression | 0.0128 | 0.0071 | 0.0106 | yes, above the floor |
| Multilayer perceptron | 0.0140 | 0.0068 | 0.0100 | yes, above the floor |

> 2 of 5 uncalibrated models have a calibration error indistinguishable from perfect at this sample size. Differences in ECE between two such models are not evidence of anything, whatever their p-value.

## nhanes_2021_2023

### Uncalibrated performance

| Model | ROC AUC (95% CI) | ECE | Brier | Calib. slope |
| --- | --- | --- | --- | --- |
| Gradient boosting (XGBoost) | 0.822 (0.818-0.826) | 0.0203 | 0.0908 | 1.032 |
| Logistic regression | 0.817 (0.813-0.821) | 0.0219 | 0.0919 | 1.007 |
| Random forest | 0.813 (0.809-0.817) | 0.0202 | 0.0921 | 1.107 |
| Multilayer perceptron | 0.795 (0.779-0.811) | 0.0324 | 0.0958 | 0.921 |
| Decision tree | 0.759 (0.754-0.764) | 0.0247 | 0.0988 | 0.753 |

### RQ1: discrimination against logistic regression

- decision_tree vs logistic_regression: AUROC difference -0.0580 (95% CI -0.0625 to -0.0535), adjusted p = 0.0000, significant.
- random_forest vs logistic_regression: AUROC difference -0.0037 (95% CI -0.0067 to -0.0006), adjusted p = 0.0191, significant. Below the pre-specified practical threshold of 0.010, so statistically detectable but not large enough to matter.
- gradient_boosting vs logistic_regression: AUROC difference +0.0054 (95% CI +0.0031 to +0.0078), adjusted p = 0.0002, significant. Below the pre-specified practical threshold of 0.010, so statistically detectable but not large enough to matter.
- mlp vs logistic_regression: AUROC difference -0.0218 (95% CI -0.0359 to -0.0077), adjusted p = 0.0002, significant.

> 2 of 4 differences are significant but smaller than the threshold fixed before the results were seen. With this many paired folds the test detects differences far below the size that would change a decision; read the effect sizes, not the p-values.

### RQ3: effect of recalibration on expected calibration error

Negative differences mean the method improved calibration.

- Decision tree: platt -0.0028*, isotonic -0.0044*, beta -0.0021
- Gradient boosting (XGBoost): platt +0.0010, isotonic -0.0008, beta +0.0008
- Logistic regression: platt -0.0001, isotonic -0.0015, beta -0.0004
- Multilayer perceptron: platt -0.0105*, isotonic -0.0117*, beta -0.0107*
- Random forest: platt +0.0003, isotonic +0.0005, beta +0.0006

(* adjusted p <= alpha)

### RQ4: best configurations by log loss

| Rank | Model | Calibration | Log loss | ROC AUC | ECE |
| --- | --- | --- | --- | --- | --- |
| 1 | Gradient boosting (XGBoost) | Beta calibration | 0.2983 | 0.822 | 0.0211 |
| 2 | Gradient boosting (XGBoost) | Uncalibrated | 0.2983 | 0.822 | 0.0203 |
| 3 | Gradient boosting (XGBoost) | Platt scaling | 0.2985 | 0.822 | 0.0213 |
| 4 | Logistic regression | Beta calibration | 0.3016 | 0.817 | 0.0215 |
| 5 | Logistic regression | Uncalibrated | 0.3020 | 0.817 | 0.0219 |

### RQ5: threshold-based measures (uncalibrated)

The same models judged at threshold 0.5, which software applies by default, and at 0.15, near the outcome rate. Nothing about the models changes between the two columns; only the threshold does.

| Model | Acc @0.5 | Sens @0.5 | Acc @0.15 | Sens @0.15 | MCC @0.15 |
| --- | --- | --- | --- | --- | --- |
| Decision tree | 0.875 | 0.000 | 0.717 | 0.674 | 0.280 |
| Gradient boosting (XGBoost) | 0.878 | 0.114 | 0.762 | 0.676 | 0.331 |
| Logistic regression | 0.876 | 0.111 | 0.761 | 0.684 | 0.334 |
| Multilayer perceptron | 0.875 | 0.107 | 0.759 | 0.662 | 0.319 |
| Random forest | 0.877 | 0.035 | 0.739 | 0.738 | 0.338 |

### RQ6: observed calibration error against the measurement floor

Expected calibration error is positive even for a model whose probabilities are exactly right, because bin frequencies differ from bin probabilities by chance. The floor below is simulated from each model's own predictions at the fold size actually used.

| Model | ECE | Floor (median) | Floor (95th) | Distinguishable? |
| --- | --- | --- | --- | --- |
| Gradient boosting (XGBoost) | 0.0241 | 0.0198 | 0.0292 | no, within the floor |
| Random forest | 0.0256 | 0.0206 | 0.0305 | no, within the floor |
| Decision tree | 0.0268 | 0.0173 | 0.0273 | no, within the floor |
| Logistic regression | 0.0282 | 0.0199 | 0.0298 | no, within the floor |
| Multilayer perceptron | 0.0299 | 0.0182 | 0.0273 | yes, above the floor |

> 4 of 5 uncalibrated models have a calibration error indistinguishable from perfect at this sample size. Differences in ECE between two such models are not evidence of anything, whatever their p-value.

## synthetic_n6000

### Uncalibrated performance

| Model | ROC AUC (95% CI) | ECE | Brier | Calib. slope |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.750 (0.744-0.755) | 0.0195 | 0.0965 | 1.028 |
| Gradient boosting (XGBoost) | 0.749 (0.744-0.754) | 0.0214 | 0.0974 | 1.006 |
| Random forest | 0.747 (0.742-0.752) | 0.0219 | 0.0978 | 1.062 |
| Multilayer perceptron | 0.708 (0.687-0.728) | 0.0376 | 0.1025 | 0.866 |
| Decision tree | 0.707 (0.700-0.714) | 0.0231 | 0.1014 | 0.811 |

### RQ1: discrimination against logistic regression

- decision_tree vs logistic_regression: AUROC difference -0.0429 (95% CI -0.0484 to -0.0374), adjusted p = 0.0000, significant.
- random_forest vs logistic_regression: AUROC difference -0.0025 (95% CI -0.0055 to +0.0006), adjusted p = 0.4824, not significant.
- gradient_boosting vs logistic_regression: AUROC difference -0.0004 (95% CI -0.0029 to +0.0021), adjusted p = 0.8583, not significant.
- mlp vs logistic_regression: AUROC difference -0.0418 (95% CI -0.0622 to -0.0214), adjusted p = 0.0000, significant.

### RQ3: effect of recalibration on expected calibration error

Negative differences mean the method improved calibration.

- Decision tree: platt -0.0014, isotonic -0.0046, beta -0.0016
- Gradient boosting (XGBoost): platt +0.0008, isotonic +0.0011, beta +0.0009
- Logistic regression: platt +0.0016*, isotonic +0.0035*, beta +0.0015*
- Multilayer perceptron: platt -0.0144*, isotonic -0.0149*, beta -0.0146*
- Random forest: platt +0.0004, isotonic -0.0000, beta +0.0002

(* adjusted p <= alpha)

### RQ4: best configurations by log loss

| Rank | Model | Calibration | Log loss | ROC AUC | ECE |
| --- | --- | --- | --- | --- | --- |
| 1 | Logistic regression | Uncalibrated | 0.3283 | 0.750 | 0.0195 |
| 2 | Logistic regression | Beta calibration | 0.3288 | 0.750 | 0.0210 |
| 3 | Logistic regression | Platt scaling | 0.3288 | 0.750 | 0.0211 |
| 4 | Gradient boosting (XGBoost) | Uncalibrated | 0.3299 | 0.749 | 0.0214 |
| 5 | Gradient boosting (XGBoost) | Platt scaling | 0.3301 | 0.749 | 0.0223 |

### RQ5: threshold-based measures (uncalibrated)

The same models judged at threshold 0.5, which software applies by default, and at 0.1, near the outcome rate. Nothing about the models changes between the two columns; only the threshold does.

| Model | Acc @0.5 | Sens @0.5 | Acc @0.1 | Sens @0.1 | MCC @0.1 |
| --- | --- | --- | --- | --- | --- |
| Decision tree | 0.876 | 0.000 | 0.675 | 0.653 | 0.230 |
| Gradient boosting (XGBoost) | 0.878 | 0.055 | 0.642 | 0.743 | 0.249 |
| Logistic regression | 0.877 | 0.042 | 0.606 | 0.776 | 0.237 |
| Multilayer perceptron | 0.875 | 0.008 | 0.503 | 0.767 | 0.195 |
| Random forest | 0.876 | 0.012 | 0.605 | 0.776 | 0.237 |

### RQ6: observed calibration error against the measurement floor

Expected calibration error is positive even for a model whose probabilities are exactly right, because bin frequencies differ from bin probabilities by chance. The floor below is simulated from each model's own predictions at the fold size actually used.

| Model | ECE | Floor (median) | Floor (95th) | Distinguishable? |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.0176 | 0.0213 | 0.0314 | no, within the floor |
| Decision tree | 0.0188 | 0.0136 | 0.0240 | no, within the floor |
| Random forest | 0.0215 | 0.0215 | 0.0313 | no, within the floor |
| Gradient boosting (XGBoost) | 0.0255 | 0.0214 | 0.0312 | no, within the floor |
| Multilayer perceptron | 0.0691 | 0.0234 | 0.0343 | yes, above the floor |

> Decision tree (7 values, floor 0.0136) emits fewer than ten distinct probabilities. The floor depends on how finely a model spreads its predictions, so for these the comparison is less informative than for the rest, and in the limit a model predicting a single constant has almost no floor at all: asserted certainty leaves no sampling slack to hide behind. Read these rows with that in mind rather than as an error in the simulation.

> 4 of 5 uncalibrated models have a calibration error indistinguishable from perfect at this sample size. Differences in ECE between two such models are not evidence of anything, whatever their p-value.

## How to read this

- ROC AUC measures ranking only. A model can rank well and still be unusable as a probability.
- Expected calibration error and the calibration slope measure whether the probabilities mean what they say. A slope below 1 indicates predictions that are too extreme.
- Log loss combines both, which is why RQ4 ranks on it.
- Confidence intervals that overlap heavily indicate differences this study cannot resolve at this sample size; report them as such.

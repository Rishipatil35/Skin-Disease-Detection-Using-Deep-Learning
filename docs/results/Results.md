# Skin lesion screening results

## Selected configuration
MobileNetV3Large, run `mobilenetv3large_auc_schedule`, with cutoff **0.35**.
The experiment starts from the saved classifier-head checkpoint, uses 35% dropout,
and fine-tunes the top quarter of backbone layers with batch normalization frozen.
Learning-rate reduction and early stopping monitor validation AUC, with minimum
improvement 0.001. Training stopped after 14 fine-tuning epochs.

## Dataset and evaluation
Existing HAM10000 splits: 7,002 training images, 1,519 validation images and
1,494 test images. A split audit found no overlapping image IDs or lesion IDs.
The binary mapping is suspicious: mel, bcc, akiec; non-suspicious: nv, bkl, df, vasc.
This is an educational screening mapping, not general diagnosis of skin disease.

The final schedule candidate and cutoff were fixed using validation results before
its test evaluation. The test set had previously been examined for other runs;
these results are therefore not a pristine external or prospective validation.
Future tuning should not use these test scores. Small differences between runs
have not been established as statistically reliable.

## Final test results at cutoff 0.35
| Metric | Result |
|---|---:|
| Accuracy | 79.38% |
| Precision | 51.00% |
| Suspicious-class recall | 80.19% |
| Specificity | 79.17% |
| F1 | 0.6235 |
| ROC-AUC | 0.8926 |
| True negatives | 931 |
| False positives | 245 |
| False negatives | 63 |
| True positives | 255 |

![Confusion matrix](confusion_matrix.png)

## Validation-based experiment selection
At cutoff 0.35 on the same validation split:
| Experiment | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| MobileNet original schedule | 79.59% | 83.09% | 0.5984 | 0.8912 |
| MobileNet dropout 50% | 75.64% | 85.61% | 0.5626 | 0.8848 |
| MobileNet AUC schedule | 80.32% | 83.45% | 0.6081 | 0.8927 |

The AUC-schedule candidate had modestly better validation results. The dropout
experiment was not selected. Randomness and differing training histories limit
causal claims from a single run.

![Training curves](training_curves.png)

## Recorded test comparisons
The CSV and plot below use saved metrics, not manually entered historical scores.
Cutoffs differ, so accuracy, recall, specificity and F1 should not be interpreted
as a matched-cutoff ranking. ROC-AUC measures ranking across thresholds.

![Test comparison](model_comparison.png)

## Limitations
The model was trained on dermoscopic images. Ordinary phone photos and unrelated
images are outside its validated scope. Its score is not a calibrated probability
of cancer. False negatives and false positives remain substantial. No external
clinical validation or subgroup fairness assessment has been performed.

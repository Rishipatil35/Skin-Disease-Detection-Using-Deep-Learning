from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'docs'/'results'
OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for run,label in [('mobilenetv3large_auc_schedule','MobileNet selected'),('mobilenetv3large_30epochs','MobileNet original schedule'),('densenet121','DenseNet121')]:
    path=ROOT/'outputs'/f'{run}_metrics.json'
    if path.exists():
        m=json.loads(path.read_text())
        rows.append({'Model':label,'Cutoff':m['threshold'],'Accuracy':m['accuracy'],'Recall':m['sensitivity_recall'],'Specificity':m['specificity'],'F1':m['f1'],'ROC_AUC':m['roc_auc']})
df=pd.DataFrame(rows)
df.to_csv(OUT/'model_comparison.csv',index=False)
ax=df.set_index(df.Model+' (cutoff '+df.Cutoff.astype(str)+')')[['Accuracy','Recall','Specificity','F1','ROC_AUC']].plot.bar(figsize=(11,5),rot=0)
ax.set_ylim(0,1);ax.set_xlabel('');ax.set_ylabel('Score');ax.set_title('Test results at the stated cutoffs - not a matched-cutoff ranking')
ax.legend(loc='lower right');plt.tight_layout();plt.savefig(OUT/'model_comparison.png',dpi=170);plt.close()
m=json.loads((ROOT/'outputs/mobilenetv3large_auc_schedule_metrics.json').read_text())
fig,ax=plt.subplots(figsize=(5.5,5))
mat=[[m['tn'],m['fp']],[m['fn'],m['tp']]]
ax.imshow(mat,cmap='Blues');ax.set_xticks([0,1],['Non-suspicious','Suspicious']);ax.set_yticks([0,1],['Non-suspicious','Suspicious'])
ax.set_xlabel('Predicted');ax.set_ylabel('Dataset label');ax.set_title('Selected MobileNet - test set\nCutoff 0.35 | 1,494 images')
for i in range(2):
    for j in range(2):ax.text(j,i,str(mat[i][j]),ha='center',va='center',fontsize=20,color='white' if mat[i][j]>500 else 'black')
fig.tight_layout();fig.savefig(OUT/'confusion_matrix.png',dpi=170);plt.close(fig)
h=json.loads((ROOT/'outputs/mobilenetv3large_auc_schedule_validation.json').read_text())['history']
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
x=range(1,len(h['val_auc'])+1)
axes[0].plot(x,h['auc'],label='Training AUC');axes[0].plot(x,h['val_auc'],label='Validation AUC');axes[0].legend();axes[0].set(xlabel='Fine-tuning epoch',ylabel='AUC',title='Selected experiment')
axes[1].plot(x,h['learning_rate']);axes[1].set(xlabel='Fine-tuning epoch',ylabel='Learning rate',yscale='log',title='Validation-AUC-based schedule')
for ax in axes:ax.grid(alpha=.2)
fig.savefig(OUT/'training_curves.png',dpi=170);plt.close(fig)
report='''# Skin lesion screening results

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
'''
(OUT/'Results.md').write_text(report)
print(df.to_string(index=False))
print('Generated report, confusion matrix, curves and comparison from saved results.')

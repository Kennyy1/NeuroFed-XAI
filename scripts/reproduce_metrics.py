from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import zipfile
import re
import pandas as pd
import numpy as np
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, log_loss

CLASSES = ['glioma', 'meningioma', 'pituitary', 'notumor']
T = 1.3641760447751972
THRESHOLD = 0.878
ALGORITHMS = ['centralized', 'fedavg', 'fedprox']
SEEDS = [42, 123, 2026]

def reproduce(predictions):
    rows, policies = [], {}
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            run = f'{algorithm}_seed{seed}'
            for cohort, n in [('internal', 1080), ('external', 3079)]:
                df = pd.read_csv(predictions / cohort / f'{run}.csv')
                assert len(df) == n, (run, cohort, len(df))
                subsets = [('internal', df)] if cohort == 'internal' else [(f'external_gt{k}', df[df.minimum_original_phash_distance > k]) for k in (6, 8, 10)]
                for name, data in subsets:
                    assert len(data) == {'internal':1080,'external_gt6':3079,'external_gt8':2421,'external_gt10':1422}[name]
                    y = data.true_class_index.to_numpy(dtype=int)
                    p = data[['prob_' + c for c in CLASSES]].to_numpy()
                    pred = p.argmax(axis=1)
                    assert np.allclose(p.sum(axis=1), 1, atol=1e-5)
                    assert np.array_equal(pred, data.predicted_class_index)
                    rows.append(dict(algorithm=algorithm, seed=seed, cohort=name, accuracy=accuracy_score(y,pred), macro_f1=f1_score(y,pred,average='macro'), macro_roc_auc=roc_auc_score(y,p,multi_class='ovr'), macro_average_precision=average_precision_score(np.eye(4)[y],p,average='macro')))
                if run == 'fedavg_seed123':
                    y = df.true_class_index.to_numpy(dtype=int)
                    z = df[['logit_' + c for c in CLASSES]].to_numpy()
                    raw, p = softmax(z,axis=1), softmax(z/T,axis=1)
                    def ece(q):
                        conf, correct = q.max(axis=1), q.argmax(axis=1)==y
                        total = 0.0
                        edges = np.linspace(0,1,16)
                        for lo, hi in zip(edges[:-1],edges[1:]):
                            m = (conf>lo)&(conf<=hi)
                            if m.any(): total += m.mean()*abs(correct[m].mean()-conf[m].mean())
                        return float(total)
                    a = p.max(axis=1)>=THRESHOLD
                    correct = p.argmax(axis=1)==y
                    policies[cohort] = dict(raw_ece=ece(raw), calibrated_ece=ece(p), raw_nll=log_loss(y,raw,labels=range(4)), calibrated_nll=log_loss(y,p,labels=range(4)), accepted=int(a.sum()), deferred=int((~a).sum()), coverage=float(a.mean()), selective_accuracy=float(correct[a].mean()), accepted_errors=int((a&~correct).sum()), error_capture=float((~a&~correct).sum()/(~correct).sum()))
    return pd.DataFrame(rows), policies

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    metrics, policies = reproduce(args.predictions)
    print(metrics.to_string(index=False))
    print(json.dumps(policies, indent=2))

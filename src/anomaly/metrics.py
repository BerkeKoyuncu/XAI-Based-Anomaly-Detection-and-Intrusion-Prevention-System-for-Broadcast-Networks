import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def ratio(a, b):
    return float(a / b) if b else None


def metrics(y, scores, tau):
    pred = scores > tau
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    both = bool(y.any() and (~y).any())
    return dict(
        n=len(y),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=ratio(tp + tn, len(y)),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        fpr=ratio(fp, fp + tn),
        roc_auc=float(roc_auc_score(y, scores)) if both else None,
        average_precision=float(average_precision_score(y, scores)) if both else None,
    )


def by_label(labels, pred, normal):
    output = {}
    for label in np.unique(labels):
        mask = labels == label
        output[str(label)] = {
            "n": int(mask.sum()),
            "flagged": int(pred[mask].sum()),
            "fpr" if label == normal else "recall": float(pred[mask].mean()),
        }
    return output

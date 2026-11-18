"""Standard word-level metrics. F1 is not fragment/hybrid F1."""
import numpy as np

def score(records,threshold):
    y=np.array([w['label'] for r in records for w in r['words']]);p=np.array([w['probability'] for r in records for w in r['words']],dtype=np.float64)
    assert len(y) and np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    q=p>=threshold;tp=int(((y==1)&q).sum());fp=int(((y==0)&q).sum());fn=int(((y==1)&~q).sum());tn=int(((y==0)&~q).sum())
    order=np.argsort(-p,kind='stable');sy=y[order];sp=p[order];ends=np.r_[np.flatnonzero(np.diff(sp)),len(sp)-1]
    ctp=np.cumsum(sy)[ends];cfp=ends+1-ctp;npos=int(y.sum());nneg=len(y)-npos
    auc=None;ap=None
    if npos:
        ap=float(np.sum(np.diff(np.r_[0.,ctp])/npos*(ctp/(ends+1))))
    if npos and nneg:
        tpr=np.r_[0.,ctp/npos];fpr=np.r_[0.,cfp/nneg];auc=float(np.sum(np.diff(fpr)*(tpr[:-1]+tpr[1:])/2))
    return dict(threshold=float(threshold),responses=len(records),words=len(y),TP=tp,FP=fp,FN=fn,TN=tn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,accuracy=(tp+tn)/len(y),AUROC=auc,AP=ap)

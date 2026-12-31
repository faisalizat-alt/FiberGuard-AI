"""FiberGuard AI • synthetic optical telemetry experiment."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,confusion_matrix

LIMIT=-27
PATTERNS=['Stable','Gradual loss','Step loss','Intermittent']
FEATURES=['Latest power','Recent slope','Short-term scatter','Largest drop','Loss since start','Near-limit readings']

def simulate(n,seed):
    rng=np.random.default_rng(seed)
    kind=rng.choice(4,n,p=[.49,.23,.14,.14])
    t=np.arange(30)[None,:]
    x=rng.uniform(-25.8,-16,(n,1))+np.cumsum(rng.normal(0,.08,(n,30)),axis=1)
    x+=rng.normal(0,rng.uniform(.09,.33,(n,1)),(n,30))
    onset=rng.integers(5,24,(n,1))
    x-=(kind[:,None]==1)*np.maximum(0,t-onset)*rng.uniform(.08,.44,(n,1))
    x-=(kind[:,None]==2)*(t>=onset)*rng.uniform(1,6,(n,1))
    x-=(kind[:,None]==3)*(rng.random(x.shape)<.23)*rng.uniform(.8,5,(n,1))
    # Some future disturbances have no observable precursor.
    x[:,24:]-=(rng.random((n,1))<.065)*rng.uniform(1,7,(n,1))
    x=np.round(x,3)
    return x[:,:24],x[:,24:],kind

def features(x):
    if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all():raise ValueError('Expected 24 finite readings')
    d=np.diff(x,axis=1)
    return np.column_stack((x[:,-1],(x[:,-3:].mean(1)-x[:,-9:-6].mean(1))/6,d.std(1),-d.min(1),x[:,:4].mean(1)-x[:,-4:].mean(1),(x<=LIMIT+1).sum(1)))

def event(y):return (y<=LIMIT).any(axis=1).astype(int)
def params(m):return dict(w=m.coef_.tolist(),b=m.intercept_.tolist())
def build():
    x,y,k=simulate(6000,41)
    h,f,z=simulate(1500,77)
    sc=StandardScaler().fit(features(x))
    a,b=sc.transform(features(x)),sc.transform(features(h))
    risk=LogisticRegression(max_iter=1000).fit(a,event(y))
    pattern=LogisticRegression(max_iter=1000).fit(a,k)
    reg=Ridge(alpha=5).fit(a,y)
    p=risk.predict_proba(b)[:,1]
    pred=reg.predict(b)
    label=event(f)
    guess=pattern.predict(b)
    rows=[dict(id='ONT-%04d'%(i+1),x=h[i].tolist(),y=f[i].tolist(),actual=int(z[i]),prob=float(p[i]),guess=int(guess[i]),forecast=pred[i].tolist()) for i in range(len(h))]
    report=dict(fit=len(x),test=len(h),events=int(label.sum()),auc=roc_auc_score(label,p),pattern_accuracy=float((guess==z).mean()),mae=float(abs(pred-f).mean()),persistence_mae=float(abs(h[:,[-1]]-f).mean()))
    for name,rule in [('model',p>=.5),('baseline',h[:,-1]<=LIMIT)]:
        tn,fp,fn,tp=confusion_matrix(label,rule).ravel()
        report[name]=dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    return dict(report=report,limit=LIMIT,names=PATTERNS,features=FEATURES,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),risk=params(risk),pattern=params(pattern),reg=params(reg),rows=rows)

if __name__=='__main__':
    data=build()
    Path('metrics.json').write_text(json.dumps(data['report'],indent=2))
    Path('index.html').write_text(Path('dashboard.in').read_text(encoding='utf8').replace('/*MODEL*/',json.dumps(data,separators=(',',':'))),encoding='utf8')
    print(data['report'])

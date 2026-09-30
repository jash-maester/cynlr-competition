"""Learned green predictor vs the live agent's quadratic lead, offline on logged speed-500 cells (cross-seed).

    uv run python scripts/learned_predictor_eval.py rep_inf_s21 rep_inf_s23 --horizon-ms 80

Self-supervised: every snapshot, once it has arrived, is the label for forecasts made before it, so a predictor can
be trained without flags. At packet times t, features are the last K = 10 snapshots (positions relative to the
newest, first-arrival times relative to t) and the target is the snapshot content at t + H (interpolated between
first arrivals; the scored green is ~70 ms ahead of the packet's snapshot plus ~12 ms of command age, so H ~ 80 ms).
Trained on the first run, tested on the second (different paths). Reported: error percentiles and the share inside
2T at 500/30, 500/50, 500/70 (against the reconstruction, which itself has ~1 px noise against the app's scoring).
Predictors: quadratic over 6 snapshots (the live lead), ridge regression, and a small MLP that corrects the quadratic.
"""
import sys, numpy as np, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0,str(Path(__file__).resolve().parent)); sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pathlib import Path
from speed500_audit import load
from chase.online.reward import tolerance_T
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("train"); ap.add_argument("test"); ap.add_argument("--horizon-ms", type=float, default=80.0)
A_=ap.parse_args(); H=A_.horizon_ms
K=10
def dataset(run, speed=500):
    cfg, clk, p, c = load(Path("data/online")/run)
    tsa=(p["t_arrival_us"]-clk["perf_us"])/1e6+clk["sched_s"]; ph=cfg["sweep"]["phases_s"]
    X,Y,Q,S=[],[],[],[]
    seen=set()
    for cell in cfg["sweep"]["cells"]:
        key=(cell["speed"],int(cell["size"]))
        if cell["speed"]!=speed or key in seen: continue
        seen.add(key)
        m=(tsa>=cell["t0"]+ph["settle"])&(tsa<cell["t0"]+sum(ph.values()))
        t=p["t_arrival_us"][m].astype(float)/1000; g=np.stack([p["gx"][m],p["gy"][m]],1).astype(float)
        new=np.r_[True,np.any(g[1:]!=g[:-1],1)]; ts,gs=t[new],g[new]
        for i in range(0,len(t),2):
            k=np.searchsorted(ts,t[i],side="right")-1
            if k<K or t[i]+H>ts[-1]: continue
            tt=ts[k-K+1:k+1]-t[i]; gg=gs[k-K+1:k+1]-gs[k]
            target=np.array([np.interp(t[i]+H,ts,gs[:,a]) for a in (0,1)])-gs[k]
            # quad6 baseline on the same query
            t6=tt[-6:]; A=np.stack([np.ones(6),t6,t6**2],1); co=np.linalg.lstsq(A,gg[-6:],rcond=None)[0]
            q6=co[0]+co[1]*H+co[2]*H**2
            X.append(np.concatenate([gg[:-1].ravel(), tt, [H]])); Y.append(target); Q.append(q6); S.append(key[1])
    return np.array(X),np.array(Y),np.array(Q),np.array(S)
Xtr,Ytr,Qtr,Str=dataset(A_.train); Xte,Yte,Qte,Ste=dataset(A_.test)
print("train",Xtr.shape,"test",Xte.shape)
# features: positions relative to the last snapshot, snapshot times relative to now; ridge per output
import torch
def ridge(X,Y,lam=1.0):
    mu,sd=X.mean(0),X.std(0)+1e-9; Z=(X-mu)/sd; Z1=np.hstack([Z,np.ones((len(Z),1))])
    W=np.linalg.solve(Z1.T@Z1+lam*np.eye(Z1.shape[1]),Z1.T@Y)
    return lambda Xn: np.hstack([(Xn-mu)/sd,np.ones((len(Xn),1))])@W
def rep(name, pred):
    e=pred-Yte; ae=np.abs(e)
    out=f"{name:24s} p50 ({np.median(ae[:,0]):.2f},{np.median(ae[:,1]):.2f}) p90 ({np.percentile(ae[:,0],90):.2f},{np.percentile(ae[:,1],90):.2f}) |"
    for sz in (30,50,70):
        s=Ste==sz; tt=2*tolerance_T(500,sz)
        out+=f" 500/{sz} in2T {100*(ae[s]<tt).all(1).mean():5.1f}%"
    print(out)
rep("quadratic K=6 (live)", Qte)
rep("ridge linear K=10", ridge(Xtr,Ytr)(Xte))
torch.manual_seed(0)
Xtr2=np.hstack([Xtr,Qtr]); Xte2=np.hstack([Xte,Qte])
mu,sd=Xtr2.mean(0),Xtr2.std(0)+1e-9
xt=torch.tensor((Xtr2-mu)/sd,dtype=torch.float32); yt=torch.tensor(Ytr-Qtr,dtype=torch.float32)
net=torch.nn.Sequential(torch.nn.Linear(xt.shape[1],128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,2))
opt=torch.optim.Adam(net.parameters(),lr=1e-3)
for ep in range(60):
    perm=torch.randperm(len(xt))
    for b in range(0,len(xt),512):
        j=perm[b:b+512]; loss=torch.nn.functional.huber_loss(net(xt[j]),yt[j],delta=1.0)
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    pr=net(torch.tensor((Xte2-mu)/sd,dtype=torch.float32)).numpy()+Qte
rep("MLP residual on quad6", pr)

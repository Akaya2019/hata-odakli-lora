"""ARC-Easy doğruluklarını ve eşlenmiş güven aralıklarını hesaplar."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from common import read, align, save

ROOT = Path("runs/arc")
GROUPS = {"E1":["A"], "E3":["A","B0","C0"], "E4":["A","B","C"],
          "E6":["A","E6/B","E6/C"]}
SEEDS = (42,52,62)


def meta(path):
    return json.loads(path.read_text())


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit():
    rows = read(ROOT/"data/train.jsonl")
    for seed in SEEDS:
        folder = ROOT/str(seed)
        def misses(name):
            preds = align(rows,read(folder/name/"train.jsonl"))
            return np.array([p["pred"]!=p["y"] for p in preds],float)
        a = misses("A")
        for name in ("A","B0","C0","B","C","E6/B","E6/C"):
            run = folder/name
            role = run.name[0]
            train = meta(run/"training.json")
            assert train["steps"] == (len(rows)+15)//16
            assert train["seed"] == seed + "ABC".index(role)
            w = read(run/"weights.jsonl")
            assert [r["id"] for r in rows] == [r["id"] for r in w]
            expected = np.ones(len(rows))
            if name not in ("A","B0","C0"):
                rate = a if role=="B" else (a+misses(name[:-1]+"B"))/2
                expected += (0.5 if name.startswith("E6") else 1)*rate
            np.testing.assert_allclose([r["weight"] for r in w], expected/expected.mean())


def interval(d):
    # Aynı sorunun üç tekrarı tek örnek sayılır.
    values, counts = np.unique(d.sum(axis=0), return_counts=True)
    samples = np.random.default_rng(42).multinomial(d.shape[1],counts/counts.sum(),20000)
    return np.percentile(samples @ values * 100 / d.size, [2.5,97.5])


def report(split):
    rows = read(ROOT/"data"/(split+".jsonl"))
    n = len(rows)
    gold = np.array([r["y"] for r in rows])
    out = ROOT/("results_"+split)
    out.mkdir(exist_ok=True)
    metrics, scores = [], {}
    def measure(seed, method, members):
        probs = []
        for path in members:
            pred = align(rows, read(path/(split+".jsonl")))
            p = np.array([r["p"] for r in pred])
            assert p.shape==(n,4) and np.isfinite(p).all() and p.min()>=0
            np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
            assert np.array_equal(p.argmax(1),[r["pred"] for r in pred])
            probs.append(p)
        mean = np.mean(probs,axis=0)
        y = mean.argmax(1)
        save(out/f"{seed}_{method}.jsonl",[dict(id=r["id"],y=r["y"],pred=int(v),p=p.tolist())
                                           for r,v,p in zip(rows,y,mean)])
        ok = (y==gold).astype(int)
        scores.setdefault(method,[]).append(ok)
        fit = [meta(m/"training.json") for m in members if method!="E0"]
        extra = sum(meta(m/"train.json")["seconds"] for m in members[:2]) if method in ("E4","E6") else 0
        infer = [meta(m/f"{split}.json") for m in members]
        metrics.append(dict(seed=seed,method=method,n=n,correct=ok.sum(),wrong=n-ok.sum(),
                            accuracy=100*ok.mean(),macro_f1=f1_score(gold,y,average="macro"),
                            fit_s=sum(x["seconds"] for x in fit),rescore_s=extra,
                            peak_MiB=max(x["peak_MiB"] for x in fit+infer),
                            ms_per_question=sum(x["ms"] for x in infer)))
    measure("base","E0",[ROOT/"reference/base"])
    for seed in SEEDS:
        for method, names in GROUPS.items():
            measure(seed,method,[ROOT/str(seed)/name for name in names])
    write(out/"metrics.csv", metrics)
    summary = []
    for method, items in scores.items():
        x = np.mean(items,axis=1)*100
        group = [m for m in metrics if m["method"]==method]
        summary.append(dict(method=method,mean_pct=x.mean(),sd_pp=x.std(ddof=1) if len(x)>1 else "",
                            macro_f1=np.mean([m["macro_f1"] for m in group]),
                            train_s=np.mean([m["fit_s"]+m["rescore_s"] for m in group]),
                            ms=np.mean([m["ms_per_question"] for m in group])))
        print(split,method,np.sum(items,axis=1),round(x.mean(),3))
    write(out/"summary.csv",summary)
    pairs = []
    for ref in ("E0","E1","E3"):
        for method in ("E1","E3","E4","E6"):
            if method<=ref:
                continue
            d = np.array(scores[method])-np.array(scores[ref])
            low, high = interval(d)
            pairs.append(dict(pair=method+"-"+ref,delta_pp=100*d.mean(),low=low,high=high,
                              gained=(d>0).sum()/3,lost=(d<0).sum()/3))
    write(out/"paired.csv",pairs)


if __name__ == "__main__":
    audit()
    report("dev")
    report("test")

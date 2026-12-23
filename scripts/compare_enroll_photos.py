"""Does enrolling more photos per worker help? Same probes, same strangers, 1 vs 3 enrolled photos."""
import sqlite3, sys
from collections import defaultdict
import numpy as np
con = sqlite3.connect("data/test_eval.db")
pers = {r[0]: r[1:] for r in con.execute("select id,source,grp from person")}
ok = defaultdict(list)
for p, ph in con.execute("select person_id,id from photo where status='ok' order by id"): ok[p].append(ph)
workers = [p for p, f in ok.items() if len(f) >= 4 and pers[p][0] != "fairface"]
probes = [(p, x) for p in workers for x in ok[p][3:]]
strangers = [x for p, f in ok.items() if pers[p][0] == "fairface" or len(f) == 1 for x in f]
print("workers", len(workers), "probes", len(probes), "strangers", len(strangers))
for model, acc in (("auraface_glintr100", 0.45), ("sface", 0.45)):
    V = {i: np.frombuffer(b, np.float32) for i, b in con.execute("select photo_id,vec from embedding where model=?", (model,))}
    w = [p for p in workers if all(x in V for x in ok[p][:3])]
    keep = {p for p in w}
    pr = [(p, x) for p, x in probes if p in keep and x in V]
    st = [x for x in strangers if x in V]
    E = np.stack([[V[x] for x in ok[p][:3]] for p in w])          # W,3,D
    def run(k):
        G = E[:, :k, :]
        def score(ids):
            Q = np.stack([V[i] for i in ids]); S = np.einsum("qd,wkd->qwk", Q, G)
            S.sort(axis=2); top = S[:, :, -2:] if k >= 2 else S
            return top.mean(axis=2)
        out = {}
        for name, ids in (("g", [x for _, x in pr]), ("s", st)):
            M = score(ids); o = np.argsort(-M, 1)[:, :2]; r = np.arange(len(M))
            s1, s2 = M[r, o[:, 0]], M[r, o[:, 1]]
            out[name] = (o[:, 0], s1, s1 - s2)
        wi = {p: i for i, p in enumerate(w)}; true = np.array([wi[p] for p, _ in pr])
        ga = (out["g"][1] >= acc) & (out["g"][2] >= 0.08); sa = (out["s"][1] >= acc) & (out["s"][2] >= 0.08)
        corr = out["g"][0] == true
        return (ga & corr).mean(), (ga & ~corr).mean(), sa.mean(), int(sa.sum())
    print(model, "workers", len(w), "probes", len(pr))
    for k in (1, 3):
        a, b, c, n = run(k)
        print(f"  {k} enrolled photo(s): pass {a:.1%}  wrong-person {b:.2%}  stranger false accept {c:.2%} ({n} of {len(st)})")

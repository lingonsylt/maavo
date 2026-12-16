#!/usr/bin/env python3
"""M7.15: aggregate the inline router-screening stats of maavo-headscreen-dump (*.rt.tsv).
Teacher-forced files: positions < 1000 (the evaluation range of the head study); generated files: the generated
positions only (pos >= prompt length - 1, from the .tsv)."""
import glob, os, sys, json
import numpy as np
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.rt.tsv"))):
    name = os.path.basename(f)[:-7]
    a = np.loadtxt(f, skiprows=1, ndmin=2)
    if name.startswith("tf_"):
        a = a[a[:, 0] < 1000]
    else:
        meta = np.loadtxt(os.path.join(d, name + ".tsv"), skiprows=1, ndmin=2)
        a = a[a[:, 0] >= meta[:, 1].min()]
    rows.append(a)
a = np.concatenate(rows)
def st(x):
    return dict(mean=float(x.mean()), p50=float(np.percentile(x, 50)), p99=float(np.percentile(x, 99)), max=float(x.max()), min=float(x.min()))
res = dict(records=int(a.shape[0]), viol_bf16=int(a[:, 4].sum()), viol_int8=int(a[:, 5].sum()),
           cand_bf16=st(a[:, 2]), cand_int8=st(a[:, 3]), gap8_9=st(a[:, 6]),
           per_layer_mean_bf16=[float(a[a[:, 1] == l, 2].mean()) for l in range(40)],
           per_layer_max_bf16=[int(a[a[:, 1] == l, 2].max()) for l in range(40)])
print(json.dumps(res, indent=1))

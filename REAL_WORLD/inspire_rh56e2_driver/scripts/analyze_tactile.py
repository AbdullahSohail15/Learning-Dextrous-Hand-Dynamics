import csv, collections, sys
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tactile_rec.csv")))
print("rows", len(rows))
by = collections.defaultdict(list)
for r in rows:
    by[r["patch"]].append(r)
for p, rs in by.items():
    md = sorted(int(r["max_delta"]) for r in rs)
    early = [int(r["max_delta"]) for r in rs if float(r["t"]) < 8]
    mx = lambda k: max(int(r[k]) for r in rs)
    print(f"{p:7} n={len(rs)} early_max={max(early) if early else None} p50={md[len(md)//2]} "
          f"p95={md[int(.95*len(md))]} max={md[-1]} | max count >60={mx('n_gt60')} >100={mx('n_gt100')} >200={mx('n_gt200')}")
tl = collections.defaultdict(dict)
for r in rows:
    b = int(float(r["t"]))
    tl[b][r["patch"]] = max(tl[b].get(r["patch"], (0, 0))[0], int(r["max_delta"])), max(tl[b].get(r["patch"], (0, 0))[1], int(r["n_gt60"]))
print("timeline (s: patch=(max_delta, taxels>60)) where max_delta>60")
for b in sorted(tl):
    act = {k: v for k, v in tl[b].items() if v[0] > 60}
    if act:
        print(b, act)

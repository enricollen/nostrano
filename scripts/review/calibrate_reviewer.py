"""Compare a cheaper reviewer with the reference test review on B and C.

Usage: calibrate_reviewer.py <dir>, where results/m3/<dir>/llm-*.json are the reviewer's votes on the
test split and results/m3/revisione_test/ holds the reference votes. A record counts as rejected when
its vote is "sbagliato"; recall and precision are computed against the reference rejections.
"""
import collections
import glob
import json
import sys

reference, reviewer = {}, {}
for f in glob.glob("results/m3/revisione_test/llm-*.json"):
    reference.update(json.load(open(f))["valutazioni"])
for f in glob.glob(f"results/m3/{sys.argv[1]}/llm-*.json"):
    reviewer.update(json.load(open(f))["valutazioni"])

for ds in "BC":
    ids = [i for i in reviewer if reviewer[i]["dataset"] == ds and i in reference]
    ref_bad = {i for i in ids if reference[i]["voto"] == "sbagliato"}
    rev_bad = {i for i in ids if reviewer[i]["voto"] == "sbagliato"}
    rev_flag = {i for i in ids if reviewer[i]["voto"] != "corretto"}
    tp = len(ref_bad & rev_bad)
    print(f"{ds}: n={len(ids)} | voti {dict(collections.Counter(reviewer[i]['voto'] for i in ids))}"
          f" | sbagliate (riferimento) {len(ref_bad)} | in comune {tp}"
          f" | richiamo {tp / len(ref_bad):.2f} | precisione {tp / len(rev_bad) if rev_bad else 0:.2f}"
          f" | non corretto: richiamo {len(ref_bad & rev_flag) / len(ref_bad):.2f}, tolti {len(rev_flag) / len(ids):.0%}")

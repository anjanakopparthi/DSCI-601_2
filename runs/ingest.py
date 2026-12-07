#!/usr/bin/env python3
"""Ingest a JSON block pasted from either notebook into the results store.

    python3 ingest.py < pasted.json
    python3 ingest.py pasted.json

Accepts three shapes:
  * one job dict  (finetune_earlystop.ipynb)
  * {"control_stock": {...}, "dapt": {...}}  (dapt_tamil_xlmr.ipynb)
  * a list of either
"""
import json, sys, re, pathlib

STORE = pathlib.Path(__file__).parent / "results" / "store.json"
STORE.parent.mkdir(exist_ok=True)

FIELDS = ("tag lr seed budget patience epochs_ran stopped_early best_epoch "
          "dev_macro_f1 test_macro_f1 test_hope_f1 minutes").split()


def parse_tag(tag):
    """english_gold_xlm-roberta-base_lr2e-05_seed42 -> components."""
    m = re.match(r"(?P<lang>\w+?)_(?P<labels>gold|silver)_(?P<model>.+)_lr(?P<lr>[\d.e+-]+)_seed(?P<seed>\d+)$", tag)
    if m:
        d = m.groupdict(); d["lr"] = float(d["lr"]); d["seed"] = int(d["seed"])
        return d
    if tag in ("control_stock", "dapt"):          # DAPT notebook arms
        return {"lang": "tamil", "labels": "silver",
                "model": "xlm-roberta-base", "arm": tag}
    return {"raw_tag": tag}


def norm(rec):
    out = {k: rec.get(k) for k in FIELDS}
    out.update(parse_tag(rec.get("tag", "")))
    key = rec.get("tag")
    # DAPT arm tags carry no seed, so two seeds would collide in the store.
    if out.get("arm"):
        key = f"{key}_seed{rec.get('seed')}"
    out["key"] = key
    return out


def main():
    raw = (pathlib.Path(sys.argv[1]).read_text() if len(sys.argv) > 1
           else sys.stdin.read())
    # tolerate surrounding prose from a paste
    start = min([i for i in (raw.find("{"), raw.find("[")) if i != -1])
    blob = json.loads(raw[start:raw.rfind("}") + 1] if raw.rfind("}") > raw.rfind("]")
                      else raw[start:raw.rfind("]") + 1])

    records = []
    if isinstance(blob, list):
        for b in blob: records.append(b)
    elif "tag" in blob:
        records.append(blob)
    else:                                   # mapping of arm -> record
        for arm, rec in blob.items():
            rec.setdefault("tag", arm); records.append(rec)

    store = json.loads(STORE.read_text()) if STORE.exists() else {}
    for r in records:
        n = norm(r)
        k = n["key"]
        if k in store:
            print(f"  replacing existing entry {k}")
        store[k] = n
        print(f"  + {k:52s} test macro F1 {n['test_macro_f1']:.4f}"
              f"  [{n['epochs_ran']}/{n['budget']} epochs,"
              f" {'stopped' if n['stopped_early'] else 'HIT CAP'}]")
        if not n["stopped_early"]:
            print(f"    ^ hit the cap: this score is a floor, not a peak.")
    STORE.write_text(json.dumps(store, indent=2))
    print(f"\nstore now holds {len(store)} runs -> {STORE}")


if __name__ == "__main__":
    main()

"""Peek at the gold workbook without loading it into context: distributions + 2 rows per purpose.

    uv run --no-project --with openpyxl python -I techbridge/tools/sample_gold.py <xlsx>
"""
import collections
import random
import sys

import openpyxl

SAMPLES_PER_PURPOSE = 2


def main(path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = list(wb["语料1000"].iter_rows(values_only=True))
    data = [dict(zip(rows[0], r)) for r in rows[1:] if r[0]]
    print("N", len(data))
    for col in ("主题领域", "沟通目的", "目标听众", "数据属性"):
        counts = collections.Counter(d[col] for d in data)
        print(f"\n== {col} ({len(counts)})", dict(counts.most_common()))
    tech = [len(d["Technical English"].split()) for d in data]
    plain = [len(d["Plain English"].split()) for d in data]
    print(f"\nconcepts: {len({d['技术概念'] for d in data})}; "
          f"avg words tech/plain: {sum(tech) / len(tech):.1f} / {sum(plain) / len(plain):.1f}")

    random.seed(1)
    by_purpose = collections.defaultdict(list)
    for d in data:
        by_purpose[d["沟通目的"]].append(d)
    for purpose, items in by_purpose.items():
        print(f"\n### 沟通目的={purpose}")
        for d in random.sample(items, SAMPLES_PER_PURPOSE):
            print(f"  [{d['主题领域']}|{d['技术概念']}|{d['目标听众']}]")
            print(f"   T: {d['Technical English']}\n   P: {d['Plain English']}")

    cases = list(wb["真实案例22"].iter_rows(values_only=True))
    print("\n### 真实案例 (first 3)")
    for r in cases[1:4]:
        print(f"  T: {r[4]}\n  P: {r[5]}\n  技巧: {r[6]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

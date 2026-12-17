"""MC-Fake: decoding and validating tweet times from Snowflake IDs.

The MC-Fake CSV has no tweet times, but Twitter IDs (after November 2010) use the Snowflake format: the upper bits
are milliseconds since the Twitter epoch.

    time_ms = (tweet_id >> 22) + 1288834974657

Usage:
    python -m src.data.mcfake_snowflake /path/to/MC_Fake_dataset.csv

Report:
  - consistency test on retweet / reply edges: "is the child tweet earlier than its parent?"
  - per source (data_name): first-tweet date, lifetime, number of posts
  - spreading speed (share of posts within the first k hours)
  - time -> source / label leakage check (single-feature AUC within topic)
"""

import argparse
import bisect
import collections
import csv
import datetime as dt
import random

TWITTER_EPOCH_MS = 1288834974657
# IDs before November 2010 are sequence numbers and carry no time
MIN_SNOWFLAKE_ID = 27_000_000_000

# data_name -> the 5 PSIN topics (our inference; not in the dataset README)
TOPIC = {
    "politifact": "Politics", "RealPolitics": "Politics",
    "gossipcop": "Entertainment",
    "HealthRelease": "Health", "HealthStory": "Health", "RealHealth": "Health",
    "FakeCovid": "Covid", "FakeCovidClaimFiltered": "Covid", "RealCovid": "Covid",
    "FA-KES": "Syria", "RealSyria": "Syria",
}


def snowflake_to_ms(tweet_id):
    """Snowflake ID -> unix time (ms). None for pre-Snowflake IDs."""
    if tweet_id < MIN_SNOWFLAKE_ID:
        return None
    return (tweet_id >> 22) + TWITTER_EPOCH_MS


def _ids(field):
    return [int(x) for x in field.split(",") if x.strip()] if field else []


def load(csv_path):
    """Read the CSV in one pass; return per-article time summaries + edge consistency counts."""
    csv.field_size_limit(2**31 - 1)
    rows = []
    rel = collections.Counter()
    n_ids = n_pre = 0
    with open(csv_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            post_ids = _ids(r["tweet_ids"]) + _ids(r["retweet_ids"]) + _ids(r["reply_ids"])
            n_ids += len(post_ids)
            times = {}
            for i in post_ids:
                t = snowflake_to_ms(i)
                if t is None:
                    n_pre += 1
                else:
                    times[i] = t / 1000.0
            # edge format: {tweetA}-{tweetB}-{userA}-{userB}; A retweets / replies to B
            for col in ("retweet_relations", "reply_relations"):
                for e in (r[col] or "").split(","):
                    p = e.strip().split("-")
                    if len(p) != 4:
                        continue
                    a, b = int(p[0]), int(p[1])
                    if a in times and b in times:
                        d = times[a] - times[b]
                        rel["child_later" if d > 0 else "equal" if d == 0 else "child_earlier"] += 1
            ts = sorted(times.values())
            rows.append({
                "label": r["labels"], "src": r["data_name"], "n_posts": len(post_ids),
                "first": ts[0] if ts else None, "last": ts[-1] if ts else None, "times": ts,
            })
    return rows, rel, n_ids, n_pre


def _q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))] if xs else None


def _day(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d") if t else "-"


def _auc(pos, neg):
    neg = sorted(neg)
    s = 0.0
    for p in pos:
        lo, hi = bisect.bisect_left(neg, p), bisect.bisect_right(neg, p)
        s += lo + 0.5 * (hi - lo)
    return s / (len(pos) * len(neg))


def report(rows, rel, n_ids, n_pre):
    print(f"articles: {len(rows)}  IDs: {n_ids}  pre-Snowflake IDs: {n_pre}")
    print(f"articles without a decodable time: {sum(1 for r in rows if r['first'] is None)}")
    print(f"edge consistency: child later={rel['child_later']}  same ms={rel['equal']}  "
          f"child earlier (violation)={rel['child_earlier']}")

    print("\nsource | n | first tweet p5 / p50 / p95 | median lifetime (hours) | median posts")
    for s in sorted({r["src"] for r in rows}):
        g = [r for r in rows if r["src"] == s and r["first"]]
        first = [r["first"] for r in g]
        life = [(r["last"] - r["first"]) / 3600 for r in g]
        print(f"{s:24s} {len(g):6d} | {_day(_q(first, .05))} {_day(_q(first, .5))} {_day(_q(first, .95))}"
              f" | {_q(life, .5):.1f} | {_q([r['n_posts'] for r in g], .5)}")

    print("\nspreading speed: share of posts within the first k hours (median over articles)")
    multi = [r for r in rows if len(r["times"]) > 1]
    for k in (1, 2, 4, 6, 24, 72, 240):
        fr = [sum(1 for t in r["times"] if t - r["first"] <= k * 3600) / len(r["times"]) for r in multi]
        print(f"  {k:4d} hours: {_q(fr, .5):.3f}")

    # leakage: predict the source from the posting month alone (random 80/20, majority per month)
    month = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m")
    xs = [(month(r["first"]), r["src"]) for r in rows if r["first"]]
    random.Random(0).shuffle(xs)
    cut = int(.8 * len(xs))
    by_month = collections.defaultdict(collections.Counter)
    for m, s in xs[:cut]:
        by_month[m][s] += 1
    hits = sum(1 for m, s in xs[cut:] if by_month[m] and by_month[m].most_common(1)[0][0] == s)
    print(f"\nleakage: accuracy of predicting the source (11 classes) from the posting month alone: {hits / (len(xs) - cut):.3f}")

    print("\nsingle-feature AUC within topic (label=1 fake; 0.5 = no signal)")
    feats = {
        "lifetime": lambda r: r["last"] - r["first"],
        "first_tweet_time": lambda r: r["first"],
        "n_posts": lambda r: r["n_posts"],
    }
    for tp in ("Politics", "Entertainment", "Health", "Covid", "Syria"):
        g = [r for r in rows if r["first"] and TOPIC.get(r["src"]) == tp]
        pos = [r for r in g if r["label"] == "1"]
        neg = [r for r in g if r["label"] == "0"]
        aucs = "  ".join(f"{n}={_auc([f(r) for r in pos], [f(r) for r in neg]):.3f}" for n, f in feats.items())
        print(f"  {tp:13s} fake={len(pos):5d} real={len(neg):5d}  {aucs}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_path", help="path to MC_Fake_dataset.csv")
    args = ap.parse_args()
    report(*load(args.csv_path))


if __name__ == "__main__":
    main()

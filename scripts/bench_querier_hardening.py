"""Legacy vs hardened batched CKKS path on a synthetic database.

    python scripts/bench_querier_hardening.py --records 1000 --queries 20 --probes 3 --groups 0 1 4
    (--groups 0 means one shuffle per query, the default policy)

Synthetic names/DOBs only: the numbers show the RELATIVE cost of hardening on
this machine, not the RLdata / Fused-10K figures quoted in docs/.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core_ckks"))

from hardening import BudgetPolicy, QueryGuard  # noqa: E402
from multi_attribute import batched_protocol as batched  # noqa: E402
from multi_attribute import hardened  # noqa: E402
from multi_attribute import protocol as serial  # noqa: E402
from multi_attribute.model import MatchRecord  # noqa: E402

FIRST = ["john", "mary", "ahmed", "li", "olga", "pedro", "yuki", "fatima", "ivan", "sara",
         "tom", "anna", "omar", "chen", "maria", "kenji", "amina", "pavel", "lucia", "noah"]
LAST = ["smith", "garcia", "khan", "wang", "petrova", "silva", "tanaka", "ali", "ivanov", "jones",
        "brown", "lee", "nguyen", "kim", "lopez", "sato", "hassan", "novak", "rossi", "muller"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--probes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--groups", type=int, nargs="+", default=[0],
                        help="shuffle groups to measure; 0 = one shuffle per query")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    db = [MatchRecord(f"{rng.choice(FIRST)} {rng.choice(LAST)} {rng.choice(LAST)}",
                      f"19{rng.randint(40, 99)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")
          for _ in range(args.records)]
    queries = [db[rng.randrange(len(db))] for _ in range(args.queries // 2)]
    queries += [MatchRecord(f"{rng.choice(FIRST)}q {rng.choice(LAST)}", "1930-01-01")
                for _ in range(args.queries - len(queries))]
    artifacts = serial.prepare_party_b_multi_offline(db)
    session = serial.create_multi_client_session()
    public = serial.accept_multi_public_session(session.public_context_bytes)
    legacy = batched.run_multi_attribute_batch(queries, artifacts=artifacts, probes=args.probes,
                                               session=session, public_session=public)
    result = dict(
        records=args.records, queries=args.queries, probes=args.probes,
        k=int(artifacts.cluster_matrix.shape[0]), max_size=int(artifacts.max_size),
        match_dim=int(artifacts.cluster_matrix.shape[2]),
        legacy_seconds=round(legacy.timings["total_seconds"], 2),
        legacy_round2_ct_pt=legacy.plan["round2_ct_pt"],
        legacy_bytes=legacy.communication["total_bytes"], hardened=[])
    for groups in args.groups:
        guard = QueryGuard(BudgetPolicy(max_lanes_per_request=max(args.queries, 1), max_probes=args.probes))
        hard = hardened.run_hardened_multi_attribute_batch(
            queries, artifacts=artifacts, guard=guard, principal="bench", probes=args.probes,
            session=session, public_session=public, shuffle_groups=groups or None)
        result["hardened"].append(dict(
            shuffle_groups=groups or "per-query",
            decisions_identical=[a.catch for a in legacy.runs] == [b.catch for b in hard["runs"]],
            seconds=round(hard["timings"]["total_seconds"], 2),
            slowdown=round(hard["timings"]["total_seconds"] / legacy.timings["total_seconds"], 2),
            bytes=hard["communication"]["total_bytes"]))
        print(json.dumps(result["hardened"][-1]), flush=True)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

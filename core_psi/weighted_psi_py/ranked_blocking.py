"""Local reference for rank-lifted blocking. NOT a private PSI implementation.

Receiver duplicates get distinct local ranks; the database repeats each key for
every PUBLIC rank. All database bucket records remain in its bounded payload.
This eliminates the GC cross product with a second padded query-bucket list,
at the expense of more PSI sender keys and an explicit receiver overflow abort.
"""
from dataclasses import dataclass
from .weighted_score import build_buckets


@dataclass(frozen=True)
class RankedPlan:
    sender: dict
    receiver: dict
    database_capacity: int
    receiver_rank_capacity: int
    public_sender_row_bound: int
    public_receiver_row_bound: int


def build_ranked_plan(database, queries, patterns, database_capacity, receiver_rank_capacity):
    db=build_buckets(database,patterns,database_capacity)
    qs=build_buckets(queries,patterns,receiver_rank_capacity)
    sender={(*key,rank):tuple(rows) for key,rows in db.items() for rank in range(receiver_rank_capacity)}
    receiver={(*key,rank):row for key,rows in qs.items() for rank,row in enumerate(rows)}
    return RankedPlan(sender,receiver,database_capacity,receiver_rank_capacity,
        len(database)*len(patterns)*receiver_rank_capacity,len(queries)*len(patterns))


def local_candidate_pairs(plan):
    """Diagnostic ONLY. These pairs must never be transmitted or opened."""
    return {(qrow,drow) for key,qrow in plan.receiver.items() for drow in plan.sender.get(key,())}

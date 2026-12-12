"""Role-local Q16 weighted PSI input/export contract. No labels or candidate oracle.

This is a distinct semi-honest weighted protocol, NOT the native Hamming method.
Export Alice and Bob separately. A role never loads the other party's CSV.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'baseline_Integration')]
from multi_attribute_comparison.scripts import weighted_score_q16 as q16
from multi_attribute_comparison.scripts.weighted_score import EXACT_UNITS, build_buckets

VERSION = 'PFM_WEIGHTED_PSI_V1'


def guarded_patterns(threshold):
    """Cover EVERY possible non-reject, including gray, not only float positives.

    Score = 40*dot + exact_units*S^2; dot <= MAX_NAME_NORM2.
    Non-reject => exact_units*S^2 > threshold-GUARD-40*MAX_NAME_NORM2.
    Minimal subsets enumerate a superset with no representative sampling.
    """
    lower = threshold - q16.GUARD - 40*q16.MAX_NAME_NORM2
    if lower < 0:
        raise ValueError('threshold too low for exact necessary-condition blocking')
    result = []
    for n in range(1, 7):
        for subset in itertools.combinations(range(6), n):
            units = sum(EXACT_UNITS[j] for j in subset)
            if (units*q16.SCALE**2 > lower and
                    all((units-EXACT_UNITS[j])*q16.SCALE**2 <= lower for j in subset)):
                result.append(subset)
    return tuple(result)


def validate_shape(database_count, query_count, capacity, ranks, chunk_bins):
    if (any(type(x) is not int for x in (database_count, query_count, capacity, ranks, chunk_bins))
            or not 1 <= database_count <= 20000 or not 1 <= query_count <= 200
            or not 1 <= capacity <= 16 or not 1 <= ranks <= 16 or not 1 <= chunk_bins <= 16):
        raise ValueError('public service bounds exceeded')


def write_role(path, records, *, role, database_count, query_count, threshold,
               semantic_id, capacity=16, ranks=2, chunk_bins=4):
    validate_shape(database_count, query_count, capacity, ranks, chunk_bins)
    if role not in ('alice', 'bob') or len(records) != (database_count if role == 'alice' else query_count):
        raise ValueError('role/record count mismatch')
    if len(semantic_id) != 64 or any(c not in '0123456789abcdef' for c in semantic_id):
        raise ValueError('semantic id must be canonical SHA256')
    if not q16.GUARD <= threshold <= q16.DENOMINATOR-q16.GUARD:
        raise ValueError('guarded threshold range')
    patterns = guarded_patterns(threshold)
    for record in records:
        q16.validate(record)
    # Validate ALL patterns before opening a session, not one at a time.
    build_buckets(records, patterns, capacity if role == 'alice' else ranks)
    header = f'{VERSION} {database_count} {query_count} {capacity} {ranks} {chunk_bins} {threshold} {semantic_id}'
    with Path(path).open('x', encoding='ascii', newline='\n') as stream:
        stream.write(header+'\n')
        for record in records:
            stream.write(q16.pack(record).hex()+'\n')


def semantic_id(job):
    # Bind the common encoder implementation too, not only its schema settings.
    base = ROOT/'baseline_Integration'
    paths = sorted(p for p in (base/'multi_attribute').glob('*.py')
                   if p.name not in ('protocol.py', 'batched_protocol.py', 'jobfile.py', 'streaming_engine.py'))
    paths += sorted((base/'preprocessing').glob('*.py'))
    spec = {'version': VERSION, 'schema': job['schema'],
            'attribute_columns': job['attribute_columns'], 'aliases': job.get('database_aliases'),
            'codec': {'fraction_bits': 16, 'guard': q16.GUARD, 'rounding': 'nearest-ties-even',
                      'value_sharing': 'add32', 'flags': 'xor', 'output': 'bob-membership-final-global-gray'},
            'encoder_sources': {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in paths}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def export_role(job_path, role, output, *, database_count, query_count,
                capacity=16, ranks=2, chunk_bins=4):
    from multi_attribute.jobfile import load_job, resolve_path
    from multi_attribute.dataset import load_attribute_records
    from multi_attribute.aliases import load_alias_database, validate_single_query_alias
    from multi_attribute.encoder import encode_record_vectors
    job = load_job(job_path)
    columns = job['attribute_columns']
    if job.get('link_mode'):
        raise ValueError('only the declared ordinary CSV contract is supported')
    # Deliberately do NOT call load_data/apply_labels or read labels/provenance.
    if role == 'alice':
        if 'database_aliases' in job:
            records, _ = load_alias_database(resolve_path(job['database']), columns,
                options=job['database_aliases'], id_column=job['id_column'])
        else:
            records = load_attribute_records(resolve_path(job['database']), columns, id_column=job['id_column'])
    elif role == 'bob':
        if 'database_aliases' in job:
            validate_single_query_alias(resolve_path(job['queries']), job['database_aliases'])
        records = load_attribute_records(resolve_path(job['queries']), columns, id_column=job['query_id_column'])
    else:
        raise ValueError('unknown role')
    if len(records) != (database_count if role == 'alice' else query_count):
        raise ValueError('public count differs from local CSV; no silent limit/subsampling')
    # Keep existing encoding semantics. Bound temporary dense arrays by block.
    compact = []
    for start in range(0, len(records), 128):
        cluster, match = encode_record_vectors(records[start:start+128], job['schema_object'])
        del cluster
        compact.extend(q16.compact_vectors(match, job['schema_object']))
    write_role(output, compact, role=role, database_count=database_count, query_count=query_count,
               threshold=q16.threshold_integer(job['schema_object'].similarity_threshold),
               semantic_id=semantic_id(job), capacity=capacity, ranks=ranks, chunk_bins=chunk_bins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--role', choices=('alice', 'bob'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--database-count', type=int, required=True)
    parser.add_argument('--query-count', type=int, required=True)
    parser.add_argument('--capacity', type=int, default=16)
    parser.add_argument('--ranks', type=int, default=2)
    parser.add_argument('--chunk-bins', type=int, default=4)
    args = parser.parse_args()
    export_role(args.job, args.role, args.output, database_count=args.database_count,
                query_count=args.query_count, capacity=args.capacity, ranks=args.ranks, chunk_bins=args.chunk_bins)


if __name__ == '__main__':
    main()

"""Q16/add32 research encoding, reusing the frozen schema/blocking semantics.

Not a protocol or a replacement default. Source name vectors are ALREADY
weighted, nonnegative and have norm <= sqrt(.4 + 1e-12). The Q16 rounding
envelope fits the existing 1e-4 guard; Q15 does not. Native payload is 57 little
endian uint32 words, to match RsCpsi add32 (NOT XOR sharing).
"""
from fractions import Fraction
import math
from numbers import Integral
import struct

from .weighted_score import CompactRecord,EXACT_UNITS,compact_vectors as validate_schema_vectors

SCALE=1<<16
DENOMINATOR=40*SCALE*SCALE
GUARD=(DENOMINATOR+9999)//10000
PAYLOAD_BYTES=57*4
ROUNDING_NORM=math.sqrt(50)/(2*SCALE)
ERROR_BOUND=2*math.sqrt(.4+1e-12)*ROUNDING_NORM+ROUNDING_NORM**2
MAX_NAME_NORM2=math.ceil((math.sqrt(.4+1e-12)*SCALE+math.sqrt(50)/2)**2)
assert ERROR_BOUND<1e-4 and MAX_NAME_NORM2<1<<31


def validate(record):
    if len(record.name)!=50 or len(record.buckets)!=6:raise ValueError('Q16 dimensions')
    if any(not isinstance(n,Integral) or not 0<=n<SCALE for n in record.name):raise ValueError('Q16 coordinate range')
    if sum(int(n)**2 for n in record.name)>MAX_NAME_NORM2:raise ValueError('Q16 norm breaks arithmetic range proof')
    if any(not isinstance(b,Integral) or not -1<=b<512 for b in record.buckets):raise ValueError('exact bucket range')
    if not isinstance(record.valid,bool):raise ValueError('record validity')


def compact_vectors(vectors,schema):
    import numpy as np
    old=validate_schema_vectors(vectors,schema)  # ONE schema/one-hot validation path
    quantized=np.rint(np.asarray(vectors,dtype=np.float64)[:,:50]*SCALE).astype(np.int64)
    rows=[CompactRecord(tuple(map(int,n)),r.buckets,r.valid) for n,r in zip(quantized,old)]
    for row in rows:validate(row)
    return rows


def words(record):
    validate(record)
    return (*map(int,record.name),*(int(b)+512 if b>=0 else 0 for b in record.buckets),int(record.valid))


def pack(record):return struct.pack('<57I',*words(record))


def unpack(payload):
    if len(payload)!=PAYLOAD_BYTES:raise ValueError('Q16 payload length')
    values=struct.unpack('<57I',payload)
    if values[-1]>1 or any(b>=1024 or (b<512 and b!=0) for b in values[50:56]):raise ValueError('noncanonical fields')
    result=CompactRecord(tuple(values[:50]),tuple(b-512 if b>=512 else -1 for b in values[50:56]),bool(values[-1]))
    validate(result);return result


def threshold_integer(tau):
    if not math.isfinite(tau) or not 0<tau<1:raise ValueError('threshold range')
    t=int(Fraction.from_float(float(tau))*DENOMINATOR)
    if not GUARD<=t<=DENOMINATOR-GUARD:raise ValueError('guarded threshold range')
    return t


def score_integer(a,b):
    validate(a);validate(b)
    dot=sum(int(x)*int(y) for x,y in zip(a.name,b.name))
    if dot>MAX_NAME_NORM2:raise AssertionError('dot range proof violated')
    exact=sum(w for w,x,y in zip(EXACT_UNITS,a.buckets,b.buckets) if x>=0 and x==y)
    return 40*dot+exact*SCALE*SCALE


def classify(a,b,tau,hit=True):
    if not hit or not a.valid or not b.valid:return 'reject'
    value,t=score_integer(a,b),threshold_integer(tau)
    if value>t+GUARD:return 'accept'
    if value+GUARD<=t:return 'reject'
    return 'gray'

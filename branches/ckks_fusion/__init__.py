"""Fusion branch: candidate filtering -> execution plan -> blockwise CKKS exact matching.

Coexists alongside the original baseline (party_a/party_b/ckks) without modifying it.
This branch answers a single question: **can candidate filtering results alter the actual execution path**.
"""

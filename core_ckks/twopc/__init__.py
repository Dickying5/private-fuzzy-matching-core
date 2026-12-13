"""Two-party comparison layer (garbled circuits + oblivious transfer).

See docs/THREE_WAY_OUTPUT.md. Pure Python + numpy + ``cryptography``.

REFERENCE IMPLEMENTATION, NOT FOR PRODUCTION. The garbled circuit, the OT
and the masking here were written for this repository and have had no
independent security review. They are semi-honest for the garbler, their
statistical hiding is below the usual 40-bit margin (see the doc), and they
are not constant time. A deployment must replace them with an audited 2PC
library (for example EMP-toolkit) and have the HE-to-GC conversion reviewed.
"""

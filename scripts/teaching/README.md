# Teaching walkthrough

Scripts behind the teaching deck "隐私模糊匹配从零讲透：一个小名单走完全程".
Every number on the slides comes from one run of these scripts.

- `toy_ckks.py` — a hand-written toy CKKS (N = 8, 4 slots, power-of-two moduli,
  digit-decomposition key switching). Insecure; only for looking at the numbers.
  Writes `out/toy_ckks.json`.
- `walkthrough.py` — an 8-record watchlist and 4 queries run through the repo's own
  encoding, clustering and protocol code with TenSEAL (legacy and hardened rounds,
  the three querier attacks, QueryGuard and the hit token). Writes `out/walkthrough.json`.
- `deckgen/` — builds the slide deck from the two JSON files:
  `python3 scripts/teaching/deckgen/build_deck.py OUT_DIR` writes
  `OUT_DIR/project/deck.json` and `OUT_DIR/project/slides/*.html`; `deckgen/deck.css`
  is the shared stylesheet. Set `TEACHING_OUT` to read the JSON from elsewhere.

Dependencies: tenseal, numpy, scikit-learn, scipy, pandas, anyascii.

Not run here: the accountability layer's signatures and transparency log, and the
unmerged three-way output (PR #3). Large-scale figures on the slides are quoted from
docs/TRACK_COMPARISON.md (compare-tracks branch) and docs/QUERIER_HARDENING.md.

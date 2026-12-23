"""Regenerate the SVG figures in docs/figures/: python docs/figures/src/make_figures.py"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
FONT = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace"

INK = "#0f172a"
SUB = "#475569"
MUTE = "#94a3b8"
LINE = "#cbd5e1"

PAL = {
    "a": ("#eff6ff", "#2563eb"),
    "b": ("#ecfdf5", "#059669"),
    "c": ("#fffbeb", "#d97706"),
    "w": ("#f5f3ff", "#7c3aed"),
    "g": ("#f8fafc", "#64748b"),
    "r": ("#fef2f2", "#dc2626"),
}


class Svg:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=14, color=INK, weight=400, anchor="start", mono=False, italic=False):
        fam = MONO if mono else FONT
        indent = len(s) - len(s.lstrip(" "))
        if indent and anchor == "start":
            x += indent * size * 0.45
            s = s.lstrip(" ")
        style = ' font-style="italic"' if italic else ""
        self.add(
            f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{style}>{escape(s)}</text>'
        )

    def rect(self, x, y, w, h, fill, stroke, r=12, sw=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>'
        )

    def box(self, x, y, w, h, key, title, lines=(), size=13, title_size=15, lh=19, mono_lines=()):
        fill, stroke = PAL[key]
        self.rect(x, y, w, h, fill, stroke)
        self.add(f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{stroke}"/>')
        self.text(x + 20, y + 28, title, size=title_size, weight=700, color=INK)
        yy = y + 28 + lh + 4
        for i, line in enumerate(lines):
            self.text(x + 20, yy, line, size=size, color=SUB, mono=i in mono_lines)
            yy += lh

    def arrow(self, x1, y1, x2, y2, color=SUB, sw=1.8, dash=None, head=True):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#ah-{color[1:]})"' if head else ""
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}{m}/>'
        )
        self._markers.add(color)

    def path(self, d, color=SUB, sw=1.8, dash=None, head=True):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#ah-{color[1:]})"' if head else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da}{m}/>')
        self._markers.add(color)

    def pill(self, x, y, s, key, size=12):
        fill, stroke = PAL[key]
        w = int(len(s) * size * 0.58) + 20
        self.rect(x, y, w, size + 12, fill, stroke, r=(size + 12) // 2, sw=1.2)
        self.text(x + w / 2, y + size + 3, s, size=size, color=stroke, weight=600, anchor="middle")
        return w

    def badge(self, cx, cy, n, key="g"):
        _, stroke = PAL[key]
        self.add(f'<circle cx="{cx}" cy="{cy}" r="11" fill="{stroke}"/>')
        self.text(cx, cy + 4.5, str(n), size=12, color="#ffffff", weight=700, anchor="middle")

    _markers: set

    def save(self, name):
        defs = "".join(
            f'<marker id="ah-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for c in sorted(self._markers)
        )
        body = "\n".join(self.parts)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n<defs>{defs}</defs>\n'
            f'<rect width="{self.w}" height="{self.h}" rx="16" fill="#ffffff"/>\n{body}\n</svg>\n'
        )
        (OUT / name).write_text(svg, encoding="utf-8")


def new(w, h):
    s = Svg(w, h)
    s._markers = set()
    return s


def header(s, title, subtitle):
    s.text(40, 52, title, size=24, weight=800)
    s.text(40, 80, subtitle, size=14, color=SUB)


def overview():
    s = new(1240, 730)
    header(s, "Who learns what",
           "Bank A screens a subject against Bank B's records. Fuzzy names, no plaintext exchanged, every step attributable.")

    s.box(40, 120, 330, 250, "a", "Bank A  \u00b7  querier", [
        "Holds: the subjects it must screen",
        "Holds: CKKS secret key, fresh per batch",
        "",
        "Learns per subject:",
        "  \u2022 hit or miss (three-way in PR #3)",
        "  \u2022 a pseudonymous match token on a hit",
        "Cannot: read centroids or records,",
        "  amplify scores, or query without budget",
    ])
    s.box(870, 120, 330, 250, "b", "Bank B  \u00b7  matching service", [
        "Holds: customer list / watch list",
        "Holds: only the public escrow key",
        "",
        "Learns: who asked, when, how many lanes,",
        "  legal-basis and purpose codes",
        "Never learns: the subject, the case,",
        "  or whether anything hit",
        "  (so it cannot tip off the customer)",
    ])

    s.rect(400, 140, 440, 210, "#f8fafc", LINE, dash="6 5")
    s.text(620, 166, "encrypted two-party protocol", size=13, color=MUTE, weight=600, anchor="middle")
    s.badge(428, 202, 1, "a")
    s.arrow(446, 212, 860, 212, color=PAL["a"][1])
    s.text(450, 200, "signed, case-bound authorization", size=13, color=INK, weight=600)
    s.text(450, 232, "+ encrypted queries (CKKS or circuit-PSI)", size=12, color=SUB)
    s.badge(428, 286, 2, "b")
    s.arrow(860, 296, 446, 296, color=PAL["b"][1])
    s.text(450, 284, "masked encrypted results", size=13, color=INK, weight=600)
    s.text(450, 316, "+ B-signed receipt with Merkle proofs", size=12, color=SUB)

    s.box(870, 470, 330, 220, "c", "B compliance unit  \u00b7  MLRO", [
        "Holds the escrow private key",
        "Resolves a token only if:",
        "  \u2022 the request is signed and case-bound",
        "  \u2022 case + query commitments open",
        "  \u2022 the escrow digest matches the log",
        "  \u2022 a plaintext re-check confirms the hit",
        "Returns permitted fields only",
    ])
    s.box(455, 470, 330, 220, "w", "Transparency log", [
        "Append-only Merkle tree (RFC 6962)",
        "B appends every step; leaves hold",
        "  digests and codes only: no queries,",
        "  no ciphertexts, no names",
        "B signs checkpoints; A and a witness",
        "  cosign after consistency proofs",
        "A rewritten history is provable",
    ])
    s.box(40, 470, 330, 220, "g", "Regulator / auditor", [
        "Optional witness: cosigns checkpoints",
        "Runs audit_log(): leaf hashes,",
        "  signatures, consistency, receipts",
        "Needs neither party's secrets",
    ])

    c = PAL["c"][1]
    s.path("M 1110 466 V 398 H 250 V 378", color=c, dash="5 4")
    s.badge(700, 398, 4, "c")
    s.text(718, 390, "signed package: permitted fields, NO CUSTOMER CONTACT", size=12, color=SUB)
    s.path("M 150 372 V 432 H 980 V 462", color=c)
    s.badge(300, 432, 3, "c")
    s.text(318, 451, "disclosure request: token + case opening + query opening + legal instrument",
           size=12, color=INK, weight=600)

    s.arrow(866, 600, 793, 600, color=PAL["w"][1], dash="4 4")
    s.arrow(451, 600, 378, 600, color=PAL["w"][1], dash="4 4")
    s.text(414, 590, "checked by", size=11, color=PAL["w"][1], anchor="middle")
    s.text(830, 590, "logs", size=11, color=PAL["w"][1], anchor="middle")
    s.save("overview.svg")


def pipeline():
    s = new(1240, 650)
    header(s, "Matching pipeline",
           "One scoring model, two cryptographic back ends. Both are checked against the plaintext decision.")

    cols = [40, 245, 450]
    s.box(cols[0], 120, 185, 342, "g", "1 \u00b7 Records", [
        "name in any script:",
        "Latin (accented),",
        "Arabic, Han, Burmese,",
        "Cyrillic, mixed",
        "",
        "+ date of birth",
        "+ city",
        "+ phone",
        "",
        "missing fields OK",
    ])
    s.box(cols[1], 120, 185, 342, "g", "2 \u00b7 Normalize", [
        "Unicode folding,",
        "diacritics stripped",
        "",
        "anyascii",
        "transliteration into",
        "one matching space",
        "",
        "script-variant aliases",
        "10,000 entities",
        "\u2192 15,209 candidates",
    ])
    s.box(cols[2], 120, 205, 342, "g", "3 \u00b7 Encode", [
        "name: char-trigram",
        "MinHash signature",
        "",
        "DOB / city / phone:",
        "hashed exact blocks",
        "",
        "blocks scaled by \u221aw\u1d62:",
        "one dot product =",
        "S = \u03a3 w\u1d62 \u00b7 sim\u1d62",
        "",
        "w = .40 / .25 / .15 / .20",
    ])
    for x in (228, 433):
        s.arrow(x, 270, x + 14, 270)

    s.text(680, 128, "4 \u00b7 Candidate recall", size=13, weight=700, color=SUB)
    s.text(935, 128, "5 \u00b7 Private scoring", size=13, weight=700, color=SUB)

    s.box(680, 142, 235, 150, "a", "Track A: cluster routing", [
        "spherical k-means at B",
        "Round 1: encrypted query",
        "vs centroids \u2192 top-p",
        "(rank-only after hardening)",
    ], size=12, lh=18, title_size=14)
    s.box(935, 142, 265, 150, "a", "CKKS inner product", [
        "encrypted one-hot selector",
        "clusters padded to max_size",
        "2D slot-tiled query batches",
        "m\u00b7(score \u2212 \u03c4) + validity terms",
    ], size=12, lh=18, title_size=14)
    s.box(680, 312, 235, 150, "b", "Track B: keyed lookup", [
        "exact necessary-condition",
        "blocking keys (lossless)",
        "volePSI RsCpsi: secret-",
        "shared hit + payload",
    ], size=12, lh=18, title_size=14)
    s.box(935, 312, 265, 150, "b", "Yao circuit scoring", [
        "ABY / EMP garbled circuits",
        "exact Q16 integer score",
        "gray-zone guard [T\u2212G, T+G]",
        "only the decision bit opens",
    ], size=12, lh=18, title_size=14)
    s.path("M 657 270 C 668 270, 668 217, 678 217", color=PAL["a"][1])
    s.path("M 657 270 C 668 270, 668 387, 678 387", color=PAL["b"][1])
    s.arrow(917, 217, 932, 217, color=PAL["a"][1])
    s.arrow(917, 387, 932, 387, color=PAL["b"][1])

    s.rect(40, 490, 1160, 132, "#f8fafc", LINE)
    s.text(60, 520, "6 \u00b7 Decision and checks", size=15, weight=700)
    x = 60
    for label, key in (("hit", "r"), ("gray zone \u2192 human review", "c"), ("miss", "b")):
        x += s.pill(x, 534, label, key, size=13) + 10
    s.text(430, 553, "Thresholds are frozen on an entity-disjoint calibration split.", size=13, color=SUB)
    s.text(60, 588, "Weighted PSI reproduced a plaintext Q16 full scan on 200/200 queries.", size=13, color=SUB)
    s.text(60, 606, "Hardened CKKS gave the same decisions as the legacy path on every synthetic run.", size=13, color=SUB)
    s.save("pipeline.svg")


def protocol():
    s = new(1240, 960)
    header(s, "Hardened, accountable CKKS batch (as merged in PRs #1 and #2)",
           "Every arrow is signed or committed. Querier-side deviations turn into random-sign noise or a refused request.")
    lanes = [(150, "Bank A", "querier", "a"), (520, "B matching service", "QueryGuard + responder", "b"),
             (830, "B transparency log", "Merkle, RFC 6962", "w"), (1090, "B compliance", "escrow + desk", "c")]
    for x, t, sub, key in lanes:
        fill, stroke = PAL[key]
        s.rect(x - 105, 105, 210, 54, fill, stroke)
        s.text(x, 128, t, size=14, weight=700, anchor="middle")
        s.text(x, 147, sub, size=12, color=SUB, anchor="middle")
        s.add(f'<line x1="{x}" y1="160" x2="{x}" y2="930" stroke="{LINE}" stroke-width="2" stroke-dasharray="3 5"/>')

    A, B, L, C = (l[0] for l in lanes)
    y = 196
    n = 0

    def msg(x1, x2, title, detail=None, key="g", dash=None):
        nonlocal y, n
        n += 1
        color = PAL[key][1]
        s.arrow(x1, y, x2 + (-8 if x2 > x1 else 8), y, color=color, dash=dash)
        lx = min(x1, x2) + 14
        s.badge(min(x1, x2) - 2 if x2 > x1 else max(x1, x2) + 2, y, n, key)
        s.text(lx + 10, y - 9, title, size=13, weight=600)
        if detail:
            s.text(lx + 10, y + 20, detail, size=12, color=SUB)
            y += 18
        y += 46

    def note(x, w, lines, key="g"):
        nonlocal y
        fill, stroke = PAL[key]
        h = 14 + 18 * len(lines)
        s.rect(x - w / 2, y - 16, w, h, fill, stroke, r=8, sw=1)
        for i, line in enumerate(lines):
            s.text(x - w / 2 + 12, y + 2 + 18 * i, line, size=12, color=INK, mono=line.startswith("z ="))
        y += h + 18

    msg(A, B, "QueryAuthorization (Ed25519) + Round 1 ciphertexts",
        "agreement digest, legal basis, purpose, H(case), H(query) per lane, payload digest", "a")
    note(B, 330, ["verify signature, agreement, freshness, lane count", "QueryGuard: per-principal budget, audit"])
    msg(B, L, "append: authorization, admission", None, "w")
    msg(B, C, "seal per-lane permutations (X25519 escrow)", "only the digest stays with B, and is logged", "c")
    msg(B, A, "Round 1: permuted, affine-masked centroid scores",
        "a\u00b7<q, c\u03c0(j)> + b, a > 0: ranking survives, coordinates do not", "b")
    msg(A, B, "Round2Authorization + Enc(one-hot selectors), Enc(q \u2016 slack)",
        "single-use ticket from Round 1; ||q'|| = 1 by construction", "a")
    note(B, 470, ["z = m(<c, q> \u2212 \u03c4) + \u03a3 r\u2c7c s\u2c7c(s\u2c7c\u22121) + r\u2080(\u03a3s\u2c7c\u22121)\u00b2 + r\u2099(||q'||\u00b2\u22121)",
                  "invalid selector or inflated norm \u2192 noise of random sign; still depth 2"])
    msg(B, A, "masked score tiles + signed receipt", "inclusion proofs; A verifies and cosigns the checkpoint", "b")
    note(A + 20, 250, ["hit \u2192 token (request, lane,", "probe, position, column)"], "a")
    msg(A, C, "DisclosureRequest: token, case opening, query opening, instrument", None, "c")
    note(C, 260, ["8 checks incl. escrow digest", "and plaintext re-check of the hit"], "c")
    msg(C, A, "signed DisclosurePackage: permitted fields only", None, "c", dash="5 4")
    msg(C, L, "append decision (digest only)", None, "w")
    s.save("protocol.svg")


def accountability():
    s = new(1240, 660)
    header(s, "Accountability chain and compliant exit",
           "Covert security with accountability: a deviation the protocol cannot prevent leaves signed, checkable evidence.")

    s.rect(40, 110, 560, 520, "#ffffff", PAL["w"][1], r=14)
    s.text(64, 144, "Transparency log at B", size=16, weight=700)
    s.text(64, 166, "RFC 6962 Merkle hashing, digests only", size=12, color=SUB)

    def node(cx, cy, label, key="w", w=96):
        fill, stroke = PAL[key]
        s.rect(cx - w / 2, cy - 16, w, 32, fill, stroke, r=8, sw=1.2)
        s.text(cx, cy + 5, label, size=12, weight=600, anchor="middle", color=INK)

    leaves = ["auth", "admit", "response", "seal", "auth", "disclose"]
    lx = [100 + i * 88 for i in range(6)]
    for x, l in zip(lx, leaves):
        node(x, 420, l, "g", 78)
    mids = [(lx[0] + lx[1]) / 2, (lx[2] + lx[3]) / 2, (lx[4] + lx[5]) / 2]
    for i, m in enumerate(mids):
        node(m, 350, "H", "w", 56)
        s.arrow(lx[2 * i], 404, m - 10, 366, color=MUTE, head=False)
        s.arrow(lx[2 * i + 1], 404, m + 10, 366, color=MUTE, head=False)
    top1 = (mids[0] + mids[1]) / 2
    node(top1, 280, "H", "w", 56)
    s.arrow(mids[0], 334, top1 - 10, 296, color=MUTE, head=False)
    s.arrow(mids[1], 334, top1 + 10, 296, color=MUTE, head=False)
    root = (top1 + mids[2]) / 2 + 20
    node(root, 212, "root", "w", 80)
    s.arrow(top1, 264, root - 14, 228, color=MUTE, head=False)
    s.arrow(mids[2], 334, root + 14, 228, color=MUTE, head=False)
    s.text(root + 52, 208, "signed by B,", size=12, color=PAL["w"][1], weight=600)
    s.text(root + 52, 225, "cosigned by A + witness", size=12, color=PAL["w"][1], weight=600)

    s.rect(64, 470, 512, 140, "#f5f3ff", PAL["w"][1], r=10, sw=1)
    rows = [
        ("checkpoint", "(log_id, size, root, time) signed by B"),
        ("receipt", "inclusion proofs + digest of exact response bytes"),
        ("cosign", "A, and optionally a regulator, after consistency proof"),
        ("evidence", "two inconsistent B checkpoints = proof of rewrite"),
    ]
    for i, (k, v) in enumerate(rows):
        s.text(84, 500 + 28 * i, k, size=12, weight=700, color=PAL["w"][1], mono=True)
        s.text(180, 500 + 28 * i, v, size=12, color=INK)

    s.rect(640, 110, 560, 520, "#ffffff", PAL["c"][1], r=14)
    s.text(664, 144, "Disclosure desk at B compliance", size=16, weight=700)
    s.text(664, 166, "A match token resolves only if every check passes", size=12, color=SUB)
    checks = [
        ("Signed request", "agreement, parties, freshness, id unused"),
        ("Original query exists", "same requester, within retention"),
        ("Case commitment opens", "instrument kind allowed by agreement"),
        ("Query commitment opens", "no swapping the subject afterwards"),
        ("Escrow opens, digest = log", "token maps to a real record"),
        ("Plaintext re-check", "record really matched: stops fishing"),
        ("Fields allowed by agreement", "data minimization"),
        ("Token not used before", "one disclosure per hit"),
    ]
    for i, (t, d) in enumerate(checks):
        yy = 196 + 50 * i
        s.badge(680, yy + 4, i + 1, "c")
        s.text(704, yy, t, size=13, weight=700)
        s.text(704, yy + 19, d, size=12, color=SUB)
    s.text(664, 612, "Accepted and refused decisions are both signed and logged.", size=12, color=SUB, italic=True)
    s.save("accountability.svg")


def bar_panel(s, x, y, w, h, title, note, bars, vmax, fmt, unit="", src=""):
    s.rect(x, y, w, h, "#ffffff", LINE, r=12, sw=1.2)
    s.text(x + 20, y + 30, title, size=14, weight=700)
    for i, line in enumerate(note):
        s.text(x + 20, y + 50 + 17 * i, line, size=12, color=SUB)
    top = y + 60 + 17 * len(note)
    label_w = 205
    bx = x + 20 + label_w
    bw_max = w - label_w - 110
    s.text(x + 20, y + h - 16, src, size=11, color=MUTE, mono=True)
    row = (y + h - 44 - top) / len(bars)
    bh = min(24, row * 0.62)
    for i, (label, v, key) in enumerate(bars):
        cy = top + row * i + row / 2
        s.text(bx - 10, cy + 4.5, label, size=12, color=INK, anchor="end")
        bw = max(2, bw_max * v / vmax)
        _, stroke = PAL[key]
        s.rect(bx, cy - bh / 2, bw, bh, stroke, stroke, r=4, sw=0)
        s.text(bx + bw + 8, cy + 4.5, fmt(v) + unit, size=12, weight=700, color=INK)


def results():
    s = new(1240, 970)
    header(s, "Results at a glance",
           "Setups and raw tables are in the docs named under each panel. Benchmark or synthetic data, not production traffic.")
    w, h = 570, 400
    bar_panel(s, 40, 110, w, h, "a \u00b7 Single-attribute fuzzy names (RLdata10000)",
              ["Online latency, seconds, 200 queries per row.",
               "Fuzzy top-1 F1: PSI 0.822 vs CKKS 0.781 (traffic 300 vs 172 MB)."],
              [("CKKS  fuzzy, top-1", 169.76, "a"), ("PSI  fuzzy, top-1", 7.70, "b"),
               ("CKKS  fuzzy, top-3", 712.94, "a"), ("PSI  fuzzy, top-3", 7.26, "b"),
               ("CKKS  exact, top-1", 212.32, "a"), ("PSI  exact, top-1", 7.78, "b")],
              800, lambda v: f"{v:.1f}", " s", "docs/EXPLORATION_BRANCHES.md  (branch 6)")
    bar_panel(s, 630, 110, w, h, "b \u00b7 4-attribute weighted PSI, 10K multilingual",
              ["200 queries (160 pos / 40 neg), real 2PC run.",
               "200/200 parity with plaintext Q16 full scan."],
              [("precision", 100.0, "b"), ("recall", 84.38, "b"), ("F1", 91.53, "b"),
               ("precision + aliases", 100.0, "a"), ("recall + aliases", 86.25, "a"), ("F1 + aliases", 92.62, "a")],
              110, lambda v: f"{v:.2f}", "%", "docs/EXPLORATION_BRANCHES.md  (branch 7)")
    bar_panel(s, 40, 530, w, h, "c \u00b7 Price of querier hardening (synthetic)",
              ["4,000 records, k = 63, 20 queries, top-3. Seconds.",
               "Decisions identical to legacy in every row."],
              [("legacy (attackable)", 35.0, "r"), ("hardened, per query", 108.7, "b"),
               ("10 shuffle groups", 94.8, "b"), ("4 shuffle groups", 63.5, "b"),
               ("2 shuffle groups", 45.2, "b"), ("1 shuffle group", 34.3, "c")],
              125, lambda v: f"{v:.1f}", " s", "docs/QUERIER_HARDENING.md \u00a73.4  \u00b7  scripts/bench_querier_hardening.py")
    bar_panel(s, 630, 530, w, h, "d \u00b7 True matches never scored (synthetic, 10K)",
              ["Candidate-stage loss before any threshold.",
               "Why keyed PSI lookup became the mainline."],
              [("CKKS top-3 clusters", 17.0, "a"), ("CKKS top-10 clusters", 13.5, "a"),
               ("CKKS top-20 clusters", 10.2, "a"), ("PSI exact-DOB blocking", 19.3, "c"),
               ("PSI name LSH 25x2 + DOB", 0.33, "b"), ("PSI name LSH 16x3 + DOB", 0.17, "b")],
              22, lambda v: f"{v:.2f}".rstrip("0").rstrip("."), "%",
              "docs/TRACK_COMPARISON.md  (branch compare-tracks)")
    s.save("results.svg")


if __name__ == "__main__":
    overview()
    pipeline()
    protocol()
    accountability()
    results()

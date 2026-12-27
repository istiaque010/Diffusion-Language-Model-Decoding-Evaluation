"""Approach diagram, drawn in points. Every text box is measured and gets at least 3 pt of padding.
The trace is real (LLaDA, Fast-dLLM, math500 algebra/686); it is read from the result files and checked here."""

import json
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
K = "math500/test/algebra/686.json"
R = {}
for b in (1, 16):
    for l in open(f"{H}/results/main/llada_test_fd-b{b}-bf16.scored.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["key"] == K:
            R[b] = r["arms"]["fd"]
for c in range(1, 6):
    assert [(i, R[1]["ids"][i]) for i in range(32) if R[1]["rpass"][i] == c] == [
        (i, R[16]["ids"][i]) for i in range(32) if R[16]["rpass"][i] == c
    ]
assert (
    R[1]["ok"] == 1
    and R[16]["ok"] == 0
    and R[1]["text"].endswith("\\boxed{4}$.")
    and R[16]["text"].endswith("\\boxed{13}$.")
)
assert R[1]["text"].startswith("The sum of the infinite geometric series $4") and R[16]["text"].startswith(
    "The sum of an infinite geometric series $a"
)
W = {
    1: ["The", "sum", "of", "the", "infinite", "geometric", "series", "\\$", "4"],
    16: ["The", "sum", "of", "an", "infinite", "geometric", "series", "\\$", "a"],
}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8,
        "figure.dpi": 600,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
    }
)
INK, BD, ARR = "#111111", "#4B5563", "#404040"
# Muted Professional palette and its tints
BLUE, TEAL, GOLD, PURPLE, GRAY, RED, GREEN = "#426B8A", "#548C87", "#C39B62", "#8D829F", "#8493A5", "#B76E70", "#72966D"


def tint(c, a):
    return tuple(1 - a * (1 - int(c[i : i + 2], 16) / 255) for i in (1, 3, 5))


DARK = {1: "#4F4370", 16: "#8A3336"}
ROW = {1: PURPLE, 16: RED}
PADS = []


class Canvas:
    def __init__(s, w, h):
        s.w, s.h = w, h
        s.f = plt.figure(figsize=(w / 72, h / 72))
        s.a = s.f.add_axes([0, 0, 1, 1])
        s.a.set_xlim(0, w)
        s.a.set_ylim(h, 0)
        s.a.axis("off")
        s.r = s.f.canvas.get_renderer()

    def size(s, t, **k):
        o = s.a.text(0, 0, t, **k)
        e = o.get_window_extent(s.r)
        o.remove()
        return e.width * 72 / s.f.dpi, e.height * 72 / s.f.dpi

    def text(s, x, y, t, **k):
        return s.a.text(x, y, t, **{"ha": "center", "va": "center", "color": INK, "fontsize": 7.5, "zorder": 5, **k})

    def frame(s, x, y, w, h, t):
        s.a.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3", fc="white", ec=BD, lw=0.9, zorder=1)
        )
        s.text(x + 6, y + 9, t, ha="left", weight="bold", fontsize=8)

    def box(s, x, y, t, fc, w=0, h=0, px=3.6, py=3.2, **k):
        """x: left edge, y: centre. Grows to the text plus padding; returns the right edge."""
        tw, th = s.size(t, **{"fontsize": 7.5, **k})
        rw, rh = max(w, tw + 2 * px), max(h, th + 2 * py)
        PADS.append((round((rw - tw) / 2, 1), round((rh - th) / 2, 1), t))
        s.a.add_patch(
            FancyBboxPatch(
                (x, y - rh / 2), rw, rh, boxstyle="round,pad=0,rounding_size=2", fc=fc, ec=BD, lw=0.75, zorder=3
            )
        )
        s.text(x + rw / 2, y, t, **k)
        return x + rw

    def arrow(s, p, q):
        s.a.annotate(
            "",
            q,
            p,
            arrowprops=dict(arrowstyle="-|>", lw=1, color=ARR, shrinkA=0, shrinkB=0, mutation_scale=7),
            zorder=4,
        )

    def trace(s, x, y, b, keep, gap, fs, h):
        """One decoded row: words with the call that revealed them below."""
        call = R[b]["rpass"][:9]
        for i in keep:
            if i == "...":
                s.text(x + 5, y, "...", fontsize=fs + 1)
                x += 10 + gap
                continue
            late = call[i] >= 6
            first = call[i] == 6
            x2 = s.box(
                x,
                y,
                W[b][i],
                tint(ROW[b], 0.75) if first else tint(ROW[b], 0.3) if late else "white",
                h=h,
                fontsize=fs,
                weight="bold" if first else "normal",
            )
            s.text(
                (x + x2) / 2,
                y + h / 2 + 5.2,
                str(call[i]),
                fontsize=fs - 0.3,
                color=DARK[b] if late else INK,
                weight="bold" if late else "normal",
            )
            x = x2 + gap
        return x

    def save(s, p):
        for e in ("pdf", "png"):
            s.f.savefig(f"{H}/{p}.{e}", dpi=300)
        plt.close(s.f)


# ---------- long version
T1, T2, G = 88, 76, 12
c = Canvas(453.6, T1 + T2 + G + 1.5)
xa, xb = 206, 220
c.frame(0.8, 0.8, xa, T1, "(a) One network call for a batch of size $B$")
cw, ch, x0 = 6.1, 10, 18
for i, (q0, q, r, m) in enumerate([(2, 4, 4, 3), (0, 5, 2, 6), (1, 3, 7, 2)]):
    x, y = x0, 29.5 + i * 12.6
    for n, fc, ht in (
        (q0, "white", "/////"),
        (q, tint(GOLD, 0.9), None),
        (r, tint(BLUE, 0.9), None),
        (m, "#EEF0F3", None),
    ):
        for _ in range(n):
            c.a.add_patch(Rectangle((x, y), cw, ch, fc=fc, ec=BD, lw=0.5, hatch=ht, zorder=3))
            x += cw
c.text(11, 47, "$B$", fontsize=9)
for x, s, co in (
    (x0 + 5, "pad", INK),
    (x0 + 24, "prompt", "#6E4A0C"),
    (x0 + 49, "revealed", "#1F4E79"),
    (x0 + 73.5, "mask", INK),
):
    c.text(x, 24, s, fontsize=7, color=co, style="italic", weight="bold")
c.arrow((x0 + 13 * cw + 3, 47), (x0 + 13 * cw + 14, 47))
e = c.box(x0 + 13 * cw + 15, 47, "network $f_\\theta$\nbfloat16", tint(BLUE, 0.25), px=5, py=5)
c.arrow((e + 1, 47), (e + 12, 47))
wa = c.size("attention $A$", fontsize=7.5)[0]
m = e + 14 + wa / 2
assert e + 14 + wa < xa - 3, e + 14 + wa
c.text(m, 41, "logits $\\hat{z}_j$", fontsize=8)
c.text(m, 53, "attention $A$")
c.text(8, 78, "$\\hat{z}_j = z_j + \\varepsilon_j(B)$", fontsize=9, ha="left")
c.text(76, 78, "$\\varepsilon_j(B)$: rounding error, changes with $B$", ha="left", fontsize=7.3)
c.arrow((xa + 2, 45), (xb - 1, 45))
c.frame(xb, 0.8, 453.6 - xb - 0.8, T1, "(b) The decoder turns logits into discrete choices")
wd = max(c.size(n, fontsize=7.5, weight="bold")[0] for n in ("Fast-dLLM", "DAPD", "DAWN")) + 8
for i, (n, co, s) in enumerate(
    (
        ("Fast-dLLM", BLUE, "$S=\\{j: p_j\\geq 0.9\\}$,  $p_j=\\max\\,\\mathrm{softmax}(\\hat{z}_j)$"),
        ("DAPD", GOLD, "$S=$ independent set of a graph built from $A$"),
        ("DAWN", TEAL, "$S=\\{j: p_j\\geq 0.9\\}\\,\\cup$ positions allowed by $A$"),
    )
):
    y = 25 + i * 16
    e = c.box(xb + 6, y, n, tint(co, 0.45), w=wd, h=13.6, weight="bold")
    c.text(e + 6, y, s, ha="left")
e = c.box(xb + 6, 77.5, "reveal $S$ (at least one token)", tint(GRAY, 0.22), h=14)
c.arrow((e + 1, 77.5), (e + 13, 77.5))
e = c.box(e + 14, 77.5, "next call sees them; repeat", tint(GRAY, 0.22), h=14)
assert e < 449, e
y0 = T1 + G
c.arrow((104, T1 + 1.8), (104, y0 - 0.5))
xc = 318
c.frame(0.8, y0, xc, T2, "(c) A real trace: same problem, model and decoder")
for b, y, out, oc in ((1, y0 + 25, "4, correct", GREEN), (16, y0 + 53, "13, wrong", RED)):
    c.text(8, y, f"$B={b}$", ha="left", fontsize=8, color=DARK[b], weight="bold")
    c.text(8, y + 12.2, "call", ha="left", fontsize=7.2)
    x = c.trace(37, y, b, list(range(9)) + ["..."], 2.4, 7.5, 13.6)
    e = c.box(x - 1, y, out, tint(oc, 0.55), h=13.6, w=46, weight="bold")
    assert e < xc - 3, e
xd = xc + 14
c.arrow((xc + 2, y0 + 38), (xd - 1, y0 + 38))
wdt = 453.6 - xd - 0.8
c.frame(xd, y0, wdt, T2, "(d) Noise floor")
m = xd + wdt / 2
c.text(m, y0 + 20.5, "$f$: share of $i$ with $o_i(B)\\neq o_i(B')$", fontsize=7.3)
c.arrow((m, y0 + 25.5), (m, y0 + 32))
w_ = c.size("$F(n)=196\\sqrt{f/n}$", fontsize=8.5)[0] + 12
c.box(m - w_ / 2, y0 + 41.5, "$F(n)=196\\sqrt{f/n}$", tint(GOLD, 0.3), w=w_, px=6, py=3.2, fontsize=8.5)
c.text(m, y0 + 57.5, "gap below $F(n)$: inconclusive", weight="bold", fontsize=7.3)
c.text(m, y0 + 67.5, "gap above $F(n)$: test over problems", fontsize=7.3)
c.save("figures/method")
print("smallest padding (pt): horizontal", min(p[0] for p in PADS), "vertical", min(p[1] for p in PADS))
assert min(min(p[:2]) for p in PADS) >= 3

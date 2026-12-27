"""Are both numbers of each surveyed gap in the stated table, and do they share a row or a column? Run with python -I."""

import sys
import json
import re
import csv
from html.parser import HTMLParser

sys.stdout.reconfigure(encoding="utf-8")
H = sys.argv[1]


class T(HTMLParser):
    def __init__(s):
        super().__init__(convert_charrefs=True)
        s.fig = []
        s.tabs = []
        s.cell = None
        s.cap = None
        s.ann = 0

    def handle_starttag(s, t, a):
        a = dict(a)
        c = a.get("class") or ""
        if t == "figure":
            s.fig.append({"cap": "", "rows": []})
        elif t == "figcaption":
            s.cap = ""
        elif t == "tr" and s.fig:
            s.fig[-1]["rows"].append([])
        elif t in ("td", "th") and s.fig and s.fig[-1]["rows"]:
            s.cell = [
                "",
                int(re.sub(r"\D", "", a.get("colspan") or "1") or 1),
                int(re.sub(r"\D", "", a.get("rowspan") or "1") or 1),
            ]
        elif t in ("annotation", "annotation-xml"):
            s.ann += 1

    def handle_endtag(s, t):
        if t == "figure" and s.fig:
            f = s.fig.pop()
            s.tabs.append(f)
        elif t == "figcaption":
            if s.fig:
                s.fig[-1]["cap"] += s.cap or ""
            s.cap = None
        elif t in ("td", "th") and s.cell is not None and s.fig and s.fig[-1]["rows"]:
            s.fig[-1]["rows"][-1].append(s.cell)
            s.cell = None
        elif t in ("annotation", "annotation-xml"):
            s.ann -= 1

    def handle_data(s, d):
        if s.ann:
            return
        if s.cell is not None:
            s.cell[0] += d
        elif s.cap is not None:
            s.cap += d


def grid(rows):
    G = {}
    for i, r in enumerate(rows):
        j = 0
        for x, cs, rs in r:
            while (i, j) in G:
                j += 1
            for a in range(rs):
                for b in range(cs):
                    G[i + a, j + b] = x if a == b == 0 else ("" if re.search(r"\d", x) else x)
            j += cs
    return G


S = json.load(open(H + "/literature/survey.json"))["rows"]
cache = {}
res = []
for r in S:
    p = f"{H}/literature/html/{r['arxiv']}.html"
    if r["arxiv"] not in cache:
        t = T()
        t.feed(open(p, encoding="utf-8", errors="replace").read())
        cache[r["arxiv"]] = t.tabs
    tabs = [t for t in cache[r["arxiv"]] if re.match(rf"\s*Table\s*{r['table']}\b", t["cap"])]

    def pos(G, v):
        return [k for k, x in G.items() if any(abs(float(z) - v) < 1e-9 for z in re.findall(r"\d+\.?\d*", x))]

    st, where = "table not parsed", ""
    for t in tabs:
        G = grid(t["rows"])
        if not G:
            continue
        a, b = pos(G, r["method"]), pos(G, r["best_other"])
        st = "missing number" if not (a and b) else "not aligned"
        al = [
            (x, y)
            for x in a
            for y in b
            if (x != y or r["method"] == r["best_other"]) and (x[0] == y[0] or x[1] == y[1])
        ]
        if al:
            st = "aligned"
            x, y = al[0]
            lab = lambda c: " | ".join(
                dict.fromkeys(
                    G.get((c[0], j), "").strip()[:28]
                    for j in range(3)
                    if not re.fullmatch(r"[\s\d.()%+\-↑↓]*", G.get((c[0], j), ""))
                )
            )
            where = f"row {x[0]} col {x[1]} [{lab(x)}] vs row {y[0]} col {y[1]} [{lab(y)}]"
            break
    res.append(
        {
            **{
                k: r[k]
                for k in (
                    "paper",
                    "arxiv",
                    "table",
                    "model",
                    "bench",
                    "n",
                    "method",
                    "best_other",
                    "gap",
                    "floor",
                    "floor_low",
                    "below",
                    "below_low",
                )
            },
            "cell_check": st,
            "cells": where,
        }
    )
with open(H + "/literature/survey_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, res[0])
    w.writeheader()
    w.writerows(res)
from collections import Counter

print(Counter(x["cell_check"] for x in res))
[
    print(x["paper"], x["table"], x["model"], x["bench"], x["method"], x["best_other"], x["cell_check"])
    for x in res
    if x["cell_check"] != "aligned"
]

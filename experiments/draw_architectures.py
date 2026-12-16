"""Draw the home page's schematic and one diagram per learner, as SVG.

A plain circle is a source, a gray rounded box a featurizer (one input), a
green circle a combiner (two or more inputs), a heavy box a collapsed named
subgraph, and a blue wire a retained state. Gray wires carry values, and
numbers on wires are widths. Run from the repository's top:

    uv run python experiments/draw_architectures.py

It writes docs/algorithms/architectures/*.svg, which the docs commit, and a
test checks that they match this script. Every size in a label comes from
the code or a published config, as each figure's caption says. The ink is dark
on no background, and docs/_static/theme.css inverts it in dark mode.
"""

from __future__ import annotations

import math
import re
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "docs" / "algorithms" / "architectures"
GREEN = "#1a9850"
BLUE = "#2c7fb8"


# ---------------------------------------------------------------- text


def rich(s: str, fs: float) -> str:
    """Turn ``a_{b}`` and ``a^{b}`` into tspans, shifted with dy and reset."""
    out: list[str] = []
    shift = 0.0
    small = round(fs * 0.72, 1)
    for part in re.split(r"([_^]\{[^}]*\})", s):
        if not part:
            continue
        if part[0] in "_^" and part[1:2] == "{":
            dy = fs * 0.32 if part[0] == "_" else -fs * 0.42
            body = esc(part[2:-1])
            out.append(
                f'<tspan font-size="{small}" dy="{dy - shift:.1f}">{body}</tspan>'
            )
            shift = dy
        else:
            if shift:
                # A tspan drops its leading space, so write it as a fixed one.
                if part.startswith(" "):
                    part = "\N{NO-BREAK SPACE}" + part[1:]
                out.append(f'<tspan dy="{-shift:.1f}">{esc(part)}</tspan>')
                shift = 0.0
            else:
                out.append(esc(part))
    return "".join(out)


def esc(s: str) -> str:
    """Escape the XML special characters in a string."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plain_len(s: str) -> float:
    """Approximate rendered width in units of the font size."""
    n = 0.0
    for part in re.split(r"([_^]\{[^}]*\})", s):
        if part[:2] in ("_{", "^{"):
            n += 0.72 * len(part[2:-1])
        else:
            n += len(part)
    return n


# ---------------------------------------------------------------- nodes


class Node:
    """A drawn node, with its center, kind and size."""

    def __init__(
        self,
        x: float,
        y: float,
        kind: str,
        w: float = 0.0,
        h: float = 0.0,
        r: float = 0.0,
    ) -> None:
        self.x, self.y, self.kind, self.w, self.h, self.r = x, y, kind, w, h, r

    def edge_point(self, tx: float, ty: float, pad: float = 2.0) -> tuple[float, float]:
        """Return the point on the node's edge, padded, toward a target."""
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy) or 1.0
        if self.r:
            k = (self.r + pad) / d
            return self.x + dx * k, self.y + dy * k
        hw, hh = self.w / 2 + pad, self.h / 2 + pad
        sx = hw / abs(dx) if dx else math.inf
        sy = hh / abs(dy) if dy else math.inf
        s = min(sx, sy)
        return self.x + dx * s, self.y + dy * s


class Fig:
    """An SVG figure that collects wires behind and shapes in front."""

    def __init__(self, w: float, h: float) -> None:
        self.w, self.h = w, h
        self.back: list[str] = []
        self.front: list[str] = []

    # shapes
    def source(
        self, x: float, y: float, label: str, r: float = 16, fs: float = 12
    ) -> Node:
        """Draw a source, a plain circle with a label."""
        self.front.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="currentColor"'
            ' stroke-width="1.4"/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            ' text-anchor="middle" fill="currentColor">'
            f"{rich(label, fs)}</text>"
        )
        return Node(x, y, "src", r=r)

    def feat(
        self,
        x: float,
        y: float,
        label: str,
        w: float | None = None,
        h: float = 28,
        fs: float = 12,
    ) -> Node:
        """Draw a featurizer, a gray rounded box with a label."""
        w = w or max(38.0, plain_len(label) * fs * 0.58 + 18)
        self.front.append(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}"'
            f' height="{h}" rx="7" fill="none" stroke="currentColor"'
            f' stroke-width="1.6"/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            f' text-anchor="middle" fill="currentColor">'
            f"{rich(label, fs)}</text>"
        )
        return Node(x, y, "feat", w=w, h=h)

    def heavy(
        self,
        x: float,
        y: float,
        label: str,
        w: float,
        h: float = 34,
        fs: float = 12.5,
    ) -> Node:
        """Draw a collapsed named subgraph, a heavy box with a label."""
        self.front.append(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}"'
            f' height="{h}" rx="9" fill="none" stroke="currentColor"'
            ' stroke-width="2.4"/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            f' text-anchor="middle" fill="currentColor">{rich(label, fs)}</text>'
        )
        return Node(x, y, "heavy", w=w, h=h)

    def comb(
        self, x: float, y: float, label: str, r: float = 17, fs: float = 13
    ) -> Node:
        """Draw a combiner, a green circle with a label."""
        self.front.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{GREEN}"'
            ' stroke-width="1.8"/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            f' text-anchor="middle" fill="{GREEN}">{rich(label, fs)}</text>'
        )
        return Node(x, y, "comb", r=r)

    def blue_box(
        self,
        x: float,
        y: float,
        label: str,
        w: float | None = None,
        h: float = 28,
        fs: float = 11,
    ) -> Node:
        """Draw a retained memory, a blue rounded box with a label."""
        w = w or max(60.0, plain_len(label) * fs * 0.58 + 18)
        self.front.append(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}"'
            f' height="{h}" rx="7" fill="none" stroke="{BLUE}" stroke-width="1.6"/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            f' text-anchor="middle" fill="{BLUE}">{rich(label, fs)}</text>'
        )
        return Node(x, y, "feat", w=w, h=h)

    # wires
    def wire(
        self,
        a: Node,
        b: Node,
        kind: str = "v",
        label: str | None = None,
        lx: float | None = None,
        ly: float | None = None,
        anchor: str = "middle",
    ) -> None:
        """Draw a wire from node a to node b. kind: v value, b state."""
        x1, y1 = a.edge_point(b.x, b.y)
        x2, y2 = b.edge_point(a.x, a.y, pad=3.0)
        self.path(f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}", kind)
        if label:
            mx = lx if lx is not None else (a.x + b.x) / 2
            my = ly if ly is not None else (a.y + b.y) / 2 - 5
            col = {"v": "currentColor", "b": BLUE}[kind]
            op = ' fill-opacity="0.65"' if kind == "v" else ""
            self.front.append(
                f'<text x="{mx:.1f}" y="{my:.1f}" font-size="10.5"'
                f' text-anchor="{anchor}" fill="{col}"{op}>'
                f"{rich(label, 10.5)}</text>"
            )

    def path(self, d: str, kind: str = "v") -> None:
        """Draw a path of the given kind: v value, b state."""
        stroke, marker = {
            "v": ('"currentColor" stroke-opacity="0.5" stroke-width="1.4"', "a"),
            "b": (f'"{BLUE}" stroke-width="1.7"', "ab"),
        }[kind]
        self.back.append(
            f'<path d="{d}" fill="none" stroke={stroke} marker-end="url(#{marker})"/>'
        )

    def out_arrow(
        self,
        a: Node,
        x2: float,
        y2: float,
        label: str | None = None,
        fs: float = 13,
    ) -> None:
        """Draw an arrow out of node a to a point, with an optional label."""
        x1, y1 = a.edge_point(x2, y2)
        self.path(f"M {x1:.1f} {y1:.1f} L {x2} {y2}")
        if label:
            dx = 8 if x2 > a.x + 1 else 0
            dy = -8 if y2 < a.y - 1 else 4
            anchor = "start" if dx else "middle"
            self.front.append(
                f'<text x="{x2 + dx}" y="{y2 + dy}" font-size="{fs}"'
                f' text-anchor="{anchor}" fill="currentColor">'
                f"{rich(label, fs)}</text>"
            )

    # annotations
    def note(
        self,
        x: float,
        y: float,
        text: str,
        fs: float = 10.5,
        anchor: str = "middle",
        op: float = 0.65,
        color: str = "currentColor",
    ) -> None:
        """Write a line of annotation text."""
        self.front.append(
            f'<text x="{x}" y="{y}" font-size="{fs}" text-anchor="{anchor}"'
            f' fill="{color}" fill-opacity="{op}">{rich(text, fs)}</text>'
        )

    def mono(
        self, x: float, y: float, lines: list[str], fs: float = 10.5, lh: float = 13
    ) -> None:
        """Write lines of monospace text, one under another."""
        for i, s in enumerate(lines):
            self.front.append(
                f'<text x="{x}" y="{y + i * lh}" font-size="{fs}"'
                ' font-family="Menlo, Consolas, monospace" fill="currentColor"'
                f' fill-opacity="0.8">{esc(s)}</text>'
            )

    def panel(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str | None = None,
        dashed: bool = False,
    ) -> None:
        """Draw a panel's frame behind everything, with an optional title."""
        if dashed:
            self.back.insert(
                0,
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"'
                ' fill="none" stroke="currentColor" stroke-opacity="0.4"'
                ' stroke-width="1.2" stroke-dasharray="5 4"/>',
            )
        else:
            self.back.insert(
                0,
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10"'
                ' fill="none" stroke="currentColor" stroke-opacity="0.13"'
                ' stroke-width="1"/>',
            )
        if title:
            self.front.append(
                f'<text x="{x + 8}" y="{y - 10}" font-size="14" font-weight="bold"'
                f' fill="currentColor">{rich(title, 14)}</text>'
            )

    def title(self, text: str, sub: str | None = None) -> None:
        """Write the figure's title and an optional subtitle."""
        self.front.append(
            f'<text x="{self.w / 2}" y="26" text-anchor="middle" font-size="16"'
            f' font-weight="bold" fill="currentColor">{rich(text, 16)}</text>'
        )
        if sub:
            self.front.append(
                f'<text x="{self.w / 2}" y="45" text-anchor="middle" font-size="11"'
                f' fill="currentColor" fill-opacity="0.65">{rich(sub, 11)}</text>'
            )

    def legend(self, y: float, items: tuple[str, ...]) -> None:
        """Draw a legend row of the given item kinds."""
        spec = {
            "src": "source",
            "feat": "featurizer (1 input)",
            "comb": "combiner (≥2 inputs)",
        }
        x = 24
        for it in items:
            if it == "src":
                self.front.append(
                    f'<circle cx="{x + 9}" cy="{y}" r="9" fill="none"'
                    ' stroke="currentColor" stroke-width="1.4"/>'
                )
            elif it == "feat":
                self.front.append(
                    f'<rect x="{x}" y="{y - 9}" width="20" height="18" rx="5"'
                    ' fill="none" stroke="currentColor" stroke-width="1.6"/>'
                )
            elif it == "comb":
                self.front.append(
                    f'<circle cx="{x + 9}" cy="{y}" r="9" fill="none"'
                    f' stroke="{GREEN}" stroke-width="1.8"/>'
                )
            label = spec[it]
            self.front.append(
                f'<text x="{x + 34}" y="{y + 4}" font-size="11.5"'
                f' fill="currentColor">{label}</text>'
            )
            x += 34 + len(label) * 6.4 + 26

    def save(self, name: str) -> None:
        """Write the figure to docs/algorithms/architectures/<name>.svg."""
        marker = (
            'markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"'
            ' markerUnits="userSpaceOnUse"><path d="M0,0 L7,3 L0,6 Z"'
        )
        head = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" \
font-family="Helvetica, Arial, sans-serif">
  <style>
    svg {{ color: #222; }}
  </style>
  <defs>
    <marker id="a" {marker} fill="currentColor" opacity="0.5"/></marker>
    <marker id="ag" {marker} fill="{GREEN}"/></marker>
    <marker id="ab" {marker} fill="{BLUE}"/></marker>
  </defs>
"""
        body = "\n  ".join(self.back + self.front)
        (HERE / f"{name}.svg").write_text(head + "  " + body + "\n</svg>\n")
        print("wrote", name + ".svg")


# ---------------------------------------------------------------- figures


def main_idea() -> None:
    """Draw the main idea, after Figure 1 of De Silva et al. (NeurIPS 2024)."""
    f = Fig(680, 372)
    now, axis = 268, 340
    columns = (364, 454, 544)
    f.note(138, 88, "Realized past", fs=15, op=1)
    f.note(454, 24, "Potential futures", fs=15, op=1)
    # The past, one stream.
    f.panel(16, 104, 280, 60, dashed=True)
    for x, label in ((52, "z_{1}"), (122, "z_{2}"), (now, "z_{t}")):
        f.source(x, 134, label, r=23, fs=16)
    f.note(195, 138, "\N{MIDLINE HORIZONTAL ELLIPSIS}", fs=18)
    # The futures, one stream per row.
    for y in (62, 134, 206):
        for k, x in enumerate(columns, start=1):
            f.comb(x, y, f"z_{{t+{k}}}", r=23, fs=14)
        f.note(606, y + 4, "\N{MIDLINE HORIZONTAL ELLIPSIS}", fs=18)
    # The learner turns the past into one predictor for each future step.
    learner = f.heavy(138, 226, "Learner", w=104, h=38, fs=16)
    f.path(f"M 138 166 L 138 {learner.y - 22}")
    f.panel(324, 264, 300, 52, dashed=True)
    f.path(f"M 138 {learner.y + 20} L 138 290 L 320 290")
    for k, x in enumerate(columns, start=1):
        f.blue_box(x, 290, f"f_{{t+{k}}}", w=54, h=32, fs=16)
    f.note(606, 294, "\N{MIDLINE HORIZONTAL ELLIPSIS}", fs=18)
    # Time.
    f.back.append(
        f'<path d="M {now} 44 L {now} 108 M {now} 160 L {now} {axis}" fill="none"'
        ' stroke="currentColor" stroke-opacity="0.5" stroke-width="1.4"'
        ' stroke-dasharray="5 4"/>'
    )
    f.path(f"M 16 {axis} L 664 {axis}")
    f.note(now, axis + 20, "t", fs=15, op=1)
    f.note(664, axis + 20, "time", fs=15, anchor="end", op=1)
    f.save("main_idea")


def mlp() -> None:
    """Draw the Pro-MLP and MLP diagram."""
    f = Fig(990, 350)
    f.title(
        "Pro-MLP: f(y | φ(s), x), two hidden layers of 32",
        "one sample at a time · input x and 50 Fourier features of its step s · "
        "2,786 weights with one input and two classes",
    )
    f.panel(16, 66, 958, 236)
    y0 = 170
    x = f.source(56, 125, "x")
    s = f.source(56, 225, "s")
    sx = f.feat(150, 125, "standardize")
    phi = f.feat(150, 225, "φ(s)")
    f.note(150, 256, "50 Fourier features of the step")
    cat = f.comb(262, y0, "concat", r=20, fs=10)
    w1 = f.feat(355, y0, "W_{1}, b_{1}")
    r1 = f.feat(445, y0, "ReLU")
    w2 = f.feat(535, y0, "W_{2}, b_{2}")
    r2 = f.feat(625, y0, "ReLU")
    w3 = f.feat(715, y0, "W_{3}, b_{3}")
    sm = f.feat(810, y0, "softmax")
    f.wire(x, sx)
    f.wire(s, phi)
    f.wire(sx, cat, label="1", lx=212, ly=136)
    f.wire(phi, cat, label="50", lx=214, ly=218)
    f.wire(cat, w1, label="51", lx=304, ly=y0 - 6)
    f.wire(w1, r1, label="32", lx=400, ly=y0 - 6)
    f.wire(r1, w2)
    f.wire(w2, r2, label="32", lx=580, ly=y0 - 6)
    f.wire(r2, w3)
    f.wire(w3, sm, label="2", lx=762, ly=y0 - 6)
    f.out_arrow(sm, 880, y0, "f(y | φ(s), x)")
    for xx, t in (
        (355, "51 → 32 · 1,664"),
        (535, "32 → 32 · 1,056"),
        (715, "32 → 2 · 66"),
    ):
        f.note(xx, y0 + 34, t)
    f.note(56, 98, "input", fs=10)
    f.note(56, 198, "step", fs=10)
    f.note(
        30,
        284,
        "MLP, with no prefix, drops this branch: 1 input, 1,186 weights",
        anchor="start",
        fs=10.5,
        op=0.8,
    )
    f.legend(328, ("src", "feat", "comb"))
    f.save("mlp")


def transformer() -> None:
    """Draw the Transformer, from samples to prediction, with attention as one box."""
    f = Fig(680, 420)
    script_k = "\N{MATHEMATICAL SCRIPT CAPITAL K}"
    star = "\N{BLACK STAR}"
    f.title("Transformer: the query's token reads the context's tokens")
    y_in, y_tok, y_att, q = 344, 274, 198, 510
    f.heavy(340, y_att, "attention block (Figure 2)", w=640, h=44, fs=16)
    for cx, r, inputs, x, y in (
        (170, "r", "x_{r}, y_{r}", "x_{r}", "y_{r}"),
        (q, "s", f"x, {star}", "x", star),
    ):
        inp = f.feat(cx, y_in, inputs, w=84, h=32, fs=14)
        token = f"a_{{{r}}} = RMSNorm(W_{{in}} std({x}) + E({y}))"
        tok = f.feat(cx, y_tok, token, w=292, h=32, fs=14)
        f.wire(inp, tok)
        f.path(f"M {cx} {y_tok - 18} L {cx} {y_att + 25}")
        f.note(cx + 9, 243, "a_{" + r + "}", fs=14, anchor="start", op=0.8)
    f.note(170, 384, "each context step r, from t₀ to t", fs=13, op=0.8)
    f.note(q, 384, "the query, at step s, with no label yet", fs=13, op=0.8)
    head = f.feat(q, 130, "c = 15 tanh(W_{head} RMSNorm(z) / 15)", w=272, h=32, fs=14)
    label = "f(· | s, x, " + script_k + "_{t}) = softmax(c)"
    soft = f.feat(q, 76, label, w=212, h=32, fs=14)
    f.path(f"M {q} {y_att - 24} L {q} 149")
    f.note(q + 9, 167, "z", fs=14, anchor="start", op=0.8)
    f.wire(head, soft)
    f.save("transformer")


def transformer_block() -> None:
    """Draw the Transformer's attention block, for the query's token."""
    f = Fig(680, 496)
    f.title("The attention block, for the query's token")
    q, k, v = 148, 374, 556
    bar = "a\N{COMBINING MACRON}"
    y_a, y_norm, y_qkv, y_p, y_b, y_z = 430, 366, 300, 234, 168, 102
    a_s = f.source(q, y_a, "a_{s}", r=19, fs=15)
    a_r = f.source(k, y_a, "a_{r}", r=19, fs=15)
    f.note(q, 470, "the query's token", fs=13, op=0.8)
    f.note(k, 470, "each token, the context's and the query's", fs=13, op=0.8)
    norm_s = f.feat(q, y_norm, bar + "_{s} = RMSNorm(λ a_{s})", w=174, h=32, fs=14)
    norm_r = f.feat(k, y_norm, bar + "_{r} = RMSNorm(λ a_{r})", w=174, h=32, fs=14)
    f.wire(a_s, norm_s)
    f.wire(a_r, norm_r)
    to_q = f.feat(
        q, y_qkv, "q = 1.2 RMSNorm(R(W_{Q} " + bar + "_{s}, s))", w=212, h=32, fs=13
    )
    to_k = f.feat(
        k, y_qkv, "k_{r} = 1.2 RMSNorm(R(W_{K} " + bar + "_{r}, r))", w=218, h=32, fs=13
    )
    f.feat(v, y_qkv, "v_{r} = W_{V} " + bar + "_{r}", w=110, h=32, fs=14)
    f.wire(norm_s, to_q)
    f.wire(norm_r, to_k)
    f.path(f"M {k + 89} {y_norm} L {v} {y_norm} L {v} {y_qkv + 19}")
    f.feat(
        261,
        y_p,
        "p_{r} = exp(q · k_{r} / √M) / Σ_{r\N{PRIME}} exp(q · k_{r\N{PRIME}} / √M)",
        w=356,
        h=32,
        fs=14,
    )
    f.path(f"M {q} {y_qkv - 18} L {q} {y_p + 19}")
    f.path(f"M {k} {y_qkv - 18} L {k} {y_p + 19}")
    b = f.heavy(k, y_b, "b = λ a_{s} + W_{O} Σ_{r} p_{r} v_{r}", w=232, h=36, fs=15)
    f.path(f"M {k} {y_p - 18} L {k} {y_b + 21}")
    f.path(f"M {v} {y_qkv - 18} L {v} {y_b} L {k + 121} {y_b}")
    f.path(f"M {q - 22} {y_a} L 22 {y_a} L 22 {y_b} L {k - 121} {y_b}")
    z = f.feat(k, y_z, "z = b + W_{2} ReLU(W_{1} RMSNorm(b))^{2}", w=272, h=32, fs=14)
    f.wire(b, z)
    f.out_arrow(z, k, 64, "to the head", fs=14)
    f.save("transformer_block")


def gru() -> None:
    """Draw the GRU diagram, with each step's GRU as one box."""
    f = Fig(680, 396)
    script_k = "\N{MATHEMATICAL SCRIPT CAPITAL K}"
    f.title("GRU: reads the context, then ticks on to the query's step")
    y_gru, y_in = 228, 306
    cells: list[Node] = []
    for cx, r, seen in (
        (90, "t₀", True),
        (257, "t", True),
        (424, "t+1", False),
        (591, "s", False),
    ):
        label = f"std(x_{{{r}}}), e(y_{{{r}}})" if seen else "0"
        inp = f.feat(cx, y_in, label, w=132 if seen else 44, h=32, fs=14)
        cell = f.heavy(cx, y_gru, "GRU", w=104, h=44, fs=17)
        f.wire(inp, cell)
        f.note(cx + 9, 274, "v_{" + r + "}", fs=14, anchor="start", op=0.8)
        f.note(cx, 346, "step " + r, fs=13, op=0.8)
        cells.append(cell)
    for a, b in pairwise(cells):
        f.wire(a, b, kind="b")
    for x, label in ((173, "⋯"), (340, "z_{t}"), (507, "⋯")):
        f.note(x, y_gru - 10, label, fs=14, color=BLUE, op=1)
    f.note(173, 374, "read the context, oldest first", fs=13, op=0.8)
    f.note(507, 374, "tick on, with empty inputs", fs=13, op=0.8)
    q, top = 555, "z\N{COMBINING MACRON}_{s}"
    x = f.feat(340, 142, "std(x)", w=64, h=32, fs=14)
    f.note(340, 116, "the query's input", fs=13, op=0.8)
    hidden = f.feat(
        q, 142, "h_{1} = ReLU(W_{1} (" + top + ", std(x)) + b_{1})", w=236, h=32, fs=14
    )
    label = "f(· | s, x, " + script_k + "_{t}) = softmax(W_{2} h_{1} + b_{2})"
    out = f.feat(q, 76, label, w=236, h=32, fs=13)
    f.wire(x, hidden)
    f.path("M 591 204 L 591 161")
    read = top + ", the top layer of z_{s}"
    f.note(582, 188, read, fs=13, anchor="end", color=BLUE, op=1)
    f.wire(hidden, out)
    f.save("gru")


def gru_layer() -> None:
    """Draw what one layer of the GRU computes at one step."""
    f = Fig(680, 372)
    old, cand, dot = "z", "z\N{COMBINING TILDE}", "\N{CIRCLED DOT OPERATOR}"
    new, reset = "z\N{PRIME}", "\N{GREEK SMALL LETTER ALPHA}"
    sigma = "\N{GREEK SMALL LETTER SIGMA}"
    f.title("Inside the GRU: one layer, at one step")
    y_in, y_gate, y_cand, y_new = 316, 236, 168, 100
    f.feat(340, y_in, "v, z", w=72, h=32, fs=14)
    f.note(340, 350, "the layer's input and its old state", fs=13, op=0.8)
    for cx, gate in ((142, reset), (540, "β")):
        label = f"{gate} = {sigma}(W_{{{gate}}} (v, z) + b_{{{gate}}})"
        f.feat(cx, y_gate, label, w=196, h=32, fs=14)
    f.feat(
        186,
        y_cand,
        f"{cand} = tanh(W_{{v}} v + b_{{v}} + {reset} {dot} (W_{{z}} z + b_{{z}}))",
        w=284,
        h=32,
        fs=14,
    )
    minus = "\N{MINUS SIGN}"
    mix = f.heavy(
        340,
        y_new,
        f"{new} = β {dot} {old} + (1 {minus} β) {dot} {cand}",
        w=236,
        h=36,
        fs=15,
    )
    f.path(f"M 302 {y_in} L 142 {y_in} L 142 {y_gate + 19}")
    f.path(f"M 378 {y_in} L 540 {y_in} L 540 {y_gate + 19}")
    f.path(f"M 316 {y_in - 18} L 316 {y_cand + 19}")
    f.path(f"M 352 {y_in - 18} L 352 {y_new + 21}")
    f.path(f"M 142 {y_gate - 18} L 142 {y_cand + 19}")
    f.path(f"M 270 {y_cand - 18} L 270 {y_new + 21}")
    f.path(f"M 540 {y_gate - 18} L 540 {y_new} L 461 {y_new}")
    f.note(151, 284, "reset gate", fs=13, anchor="start", op=0.8)
    f.note(531, 284, "update gate", fs=13, anchor="end", op=0.8)
    f.note(361, 208, "z", fs=14, anchor="start", op=0.8)
    f.out_arrow(mix, 340, 62, "the layer's new state", fs=14)
    f.save("gru_layer")


def deepar() -> None:
    """Draw the DeepAR diagram, with each step's LSTM as one box."""
    f = Fig(680, 424)
    minus = "\N{MINUS SIGN}"
    f.title("DeepAR: forecasts a step, then reads its own mean as the label")
    y_out, y_lstm, y_in = 172, 250, 330
    lstms: list[Node] = []
    heads: list[Node] = []
    for cx, r, last in (
        (90, "t", "y_{t" + minus + "1}"),
        (257, "t+1", "y_{t}"),
        (424, "t+2", "μ_{t+1}"),
        (591, "s", "μ_{s" + minus + "1}"),
    ):
        inp = f.feat(cx, y_in, last + ", x_{" + r + "}", w=100, h=32, fs=14)
        cell = f.heavy(cx, y_lstm, "LSTM", w=104, h=44, fs=17)
        head = f.feat(cx, y_out, "W, b", w=64, h=32, fs=14)
        f.wire(inp, cell)
        f.wire(cell, head)
        f.note(cx, 370, "step " + r, fs=13, op=0.8)
        if r != "s":
            f.out_arrow(head, cx, 136, "μ_{" + r + "}", fs=14)
        lstms.append(cell)
        heads.append(head)
    for a, b in pairwise(lstms):
        f.wire(a, b, kind="b")
    f.note(173, y_lstm - 10, "z_{t}", fs=14, color=BLUE, op=1)
    f.note(507, y_lstm - 10, "⋯", fs=14, color=BLUE, op=1)
    f.path(f"M 291 {y_out} L 340 {y_out} L 340 {y_in} L 371 {y_in}")
    clip = f.feat(591, 112, "clip to [0, 1]", w=116, h=32, fs=14)
    f.wire(heads[-1], clip)
    f.note(600, 146, "μ_{s}", fs=14, anchor="start", op=0.8)
    f.out_arrow(clip, 591, 74, "f(1 | s, x_{1:s}, y_{1:t})", fs=15)
    f.note(90, 400, "the last known step", fs=13, op=0.8)
    f.note(424, 400, "the forecast", fs=13, op=0.8)
    f.save("deepar")


def chronos2() -> None:
    """Draw what prolearn does with Chronos-2."""
    f = Fig(680, 220)
    f.title("Chronos-2 forecasts the labels, and prolearn reads its median")
    ys = f.feat(80, 84, "y_{1:t}", w=88, h=32, fs=14)
    xs = f.feat(80, 160, "x_{1:t+H}", w=88, h=32, fs=14)
    f.note(80, 118, "the labels so far", fs=13, op=0.8)
    f.note(80, 194, "known in the future", fs=13, op=0.8)
    model = f.heavy(250, 122, "Chronos-2", w=124, h=44, fs=17)
    read = f.feat(418, 122, "median, clip to [0, 1]", w=164, h=32, fs=14)
    f.wire(ys, model)
    f.wire(xs, model)
    f.wire(model, read)
    f.out_arrow(read, 530, 122, "f(1 | s, x_{1:t+H}, y_{1:t})", fs=14)
    f.save("chronos2")


def chronos2_model() -> None:
    """Draw Chronos-2's published architecture."""
    f = Fig(680, 440)
    times = "\N{MULTIPLICATION SIGN}"
    f.title("Inside Chronos-2: both series pass the same blocks")
    y_blocks = 150
    f.heavy(
        340,
        y_blocks,
        f"12 {times} (time attention, group attention, feedforward)",
        w=620,
        h=44,
        fs=16,
    )
    for cx, series, name in (
        (180, "y_{1:t}", "the label series"),
        (500, "x_{1:t+H}", "the input series"),
    ):
        boxes = [
            f.feat(cx, 376, series, w=88, h=32, fs=14),
            f.feat(cx, 326, "standardize, arcsinh", w=164, h=32, fs=14),
            f.feat(cx, 276, "concat time and mask, patches of 16", w=250, h=32, fs=14),
            f.feat(cx, 226, "residual MLP", w=112, h=32, fs=14),
        ]
        for a, b in pairwise(boxes):
            f.wire(a, b)
        f.path(f"M {cx} 208 L {cx} {y_blocks + 25}")
        f.note(cx, 414, name, fs=13, op=0.8)
    head = f.feat(180, 92, "quantile head", w=116, h=32, fs=14)
    f.path(f"M 180 {y_blocks - 24} L 180 111")
    f.out_arrow(head, 180, 64, "21 quantiles for each future step", fs=14)
    f.save("chronos2_model")


def lm_prompt() -> None:
    """Draw what prolearn asks a language model, and reads back."""
    f = Fig(680, 244)
    f.title("A language model reads the history as text and labels each query row")
    f.panel(24, 78, 170, 134)
    f.note(109, 66, "the prompt, after the task", fs=13, op=0.8)
    f.mono(
        44,
        99,
        ["t,x,y", "1,0.4312,0", "2,-1.207,1", "…", "i,t,x", "1,201,0.8812", "…"],
        fs=13,
        lh=17,
    )
    model = f.heavy(318, 145, "Qwen or Gemma", w=156, h=44, fs=17)
    f.path("M 196 145 L 236 145")
    f.panel(442, 108, 84, 74)
    f.note(484, 96, "the reply, i,y", fs=13, op=0.8)
    f.mono(464, 130, ["1,0", "2,1", "…"], fs=13, lh=19)
    f.path(f"M {model.x + 80} 145 L 439 145")
    f.path("M 528 145 L 562 145")
    f.note(570, 150, "ŷ for each row", fs=14, anchor="start", op=1)
    f.save("lm_prompt")


def lm_stack(
    f: Fig, layers: tuple[tuple[str, str], ...], repeats: int, out: str
) -> list[Node]:
    """Draw a language model's layers, bottom to top, with what each keeps."""
    c = 310
    tokens = f.feat(c, 372, "tokens", w=76, h=32, fs=14)
    prev = f.feat(c, 316, "look up a vector per token", w=200, h=32, fs=14)
    f.wire(tokens, prev)
    drawn = [tokens]
    for y, (layer, memory) in zip((246, 186), layers, strict=True):
        box = f.heavy(c, y, layer, w=206, h=36, fs=14.5)
        kept = f.blue_box(562, y, memory, w=212, h=32, fs=13.5)
        f.wire(prev, box)
        f.wire(box, kept, kind="b")
        drawn.append(box)
        prev = box
    f.panel(c - 118, 156, 236, 120, dashed=True)
    f.note(
        c + 126, 166, f"\N{MULTIPLICATION SIGN} {repeats}", fs=16, anchor="start", op=1
    )
    head = f.feat(c, 116, out, h=32, fs=14)
    f.wire(prev, head)
    f.out_arrow(head, c, 78, "the next token", fs=14)
    return drawn


def qwen() -> None:
    """Draw Qwen's published architecture."""
    f = Fig(680, 406)
    f.title("Inside Qwen3.5-0.8B: 24 layers of two kinds")
    lm_stack(
        f,
        (
            ("3 linear-attention layers", "a state of fixed size"),
            ("gated attention layer", "keys, values of all tokens"),
        ),
        6,
        "output weights, softmax",
    )
    f.save("qwen")


def gemma() -> None:
    """Draw Gemma's published architecture."""
    f = Fig(680, 406)
    f.title("Inside Gemma 4 E2B: 35 layers of two kinds")
    tokens, *layers = lm_stack(
        f,
        (
            ("4 sliding-window layers", "keys, values of the last 512"),
            ("full-attention layer", "keys, values of all tokens"),
        ),
        7,
        "output weights, 30 tanh(· / 30), softmax",
    )
    per_layer = f.feat(88, 316, "a vector per layer", w=144, h=32, fs=14)
    f.path(f"M {tokens.x - 40} {tokens.y} L {per_layer.x} {tokens.y} L 88 335")
    f.path(f"M 88 298 L 88 {layers[1].y} L {layers[1].x - 106} {layers[1].y}")
    f.path(f"M 88 {layers[0].y} L {layers[0].x - 106} {layers[0].y}")
    f.save("gemma")


if __name__ == "__main__":
    import sys

    names = sys.argv[1:] or [
        "main_idea",
        "mlp",
        "transformer",
        "transformer_block",
        "gru",
        "gru_layer",
        "deepar",
        "chronos2",
        "chronos2_model",
        "lm_prompt",
        "qwen",
        "gemma",
    ]
    for n in names:
        globals()[n]()

"""Draw one architecture diagram per learner the experiments run, as SVG.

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

    def state(
        self, x: float, y: float, label: str, r: float = 17, fs: float = 12
    ) -> Node:
        """Draw a retained state, a blue circle with a label."""
        self.front.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{BLUE}"'
            ' stroke-width="1.8"/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            f' text-anchor="middle" fill="{BLUE}">{rich(label, fs)}</text>'
        )
        return Node(x, y, "state", r=r)

    def feat(
        self,
        x: float,
        y: float,
        label: str,
        w: float | None = None,
        h: float = 28,
        fs: float = 12,
        fade: bool = False,
    ) -> Node:
        """Draw a featurizer, a gray rounded box with a label."""
        w = w or max(38.0, plain_len(label) * fs * 0.58 + 18)
        op = ' stroke-opacity="0.35"' if fade else ""
        top = ' fill-opacity="0.4"' if fade else ""
        self.front.append(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}"'
            f' height="{h}" rx="7" fill="none" stroke="currentColor"'
            f' stroke-width="1.6"{op}/>'
        )
        self.front.append(
            f'<text x="{x}" y="{y + fs * 0.36:.1f}" font-size="{fs}"'
            f' text-anchor="middle" fill="currentColor"{top}>'
            f"{rich(label, fs)}</text>"
        )
        return Node(x, y, "feat", w=w, h=h)

    def heavy(
        self,
        x: float,
        y: float,
        label: str,
        w: float | None = None,
        h: float = 34,
        fs: float = 12.5,
        sub: str | None = None,
        shade: bool = False,
        blue: bool = False,
    ) -> Node:
        """Draw a collapsed named subgraph, a heavy box with a label."""
        w = w or max(60.0, plain_len(label) * fs * 0.58 + 26)
        fill = ' fill="currentColor" fill-opacity="0.07"' if shade else ' fill="none"'
        col = BLUE if blue else "currentColor"
        self.front.append(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}"'
            f' height="{h}" rx="9"{fill} stroke="{col}" stroke-width="2.4"/>'
        )
        ty = y + fs * 0.36 - (6 if sub else 0)
        self.front.append(
            f'<text x="{x}" y="{ty:.1f}" font-size="{fs}" text-anchor="middle"'
            f' fill="{col}">{rich(label, fs)}</text>'
        )
        if sub:
            self.front.append(
                f'<text x="{x}" y="{ty + 14:.1f}" font-size="10"'
                f' text-anchor="middle" fill="{col}" fill-opacity="0.7">'
                f"{rich(sub, 10)}</text>"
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
        via: tuple[float, float] | None = None,
        label: str | None = None,
        lx: float | None = None,
        ly: float | None = None,
        anchor: str = "middle",
        fade: bool = False,
    ) -> None:
        """A value wire from node a to node b. kind: v value, b state, g gate."""
        if via is None:
            x1, y1 = a.edge_point(b.x, b.y)
            x2, y2 = b.edge_point(a.x, a.y, pad=3.0)
            d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
        else:
            cx, cy = via
            x1, y1 = a.edge_point(cx, cy)
            x2, y2 = b.edge_point(cx, cy, pad=3.0)
            d = f"M {x1:.1f} {y1:.1f} Q {cx} {cy} {x2:.1f} {y2:.1f}"
        self.path(d, kind, fade=fade)
        if label:
            mx = lx if lx is not None else (a.x + b.x) / 2
            my = ly if ly is not None else (a.y + b.y) / 2 - 5
            col = {"v": "currentColor", "b": BLUE, "g": GREEN}[kind]
            op = ' fill-opacity="0.65"' if kind == "v" else ""
            self.front.append(
                f'<text x="{mx:.1f}" y="{my:.1f}" font-size="10.5"'
                f' text-anchor="{anchor}" fill="{col}"{op}>'
                f"{rich(label, 10.5)}</text>"
            )

    def path(self, d: str, kind: str = "v", fade: bool = False) -> None:
        """Draw a path of the given kind: v value, b state, g gate."""
        if kind == "v":
            op = "0.22" if fade else "0.5"
            dash = ' stroke-dasharray="4 3"' if fade else ""
            self.back.append(
                f'<path d="{d}" fill="none" stroke="currentColor"'
                f' stroke-opacity="{op}" stroke-width="1.4"{dash}'
                ' marker-end="url(#a)"/>'
            )
        elif kind == "b":
            self.back.append(
                f'<path d="{d}" fill="none" stroke="{BLUE}" stroke-width="1.7"'
                ' marker-end="url(#ab)"/>'
            )
        elif kind == "g":
            self.back.append(
                f'<path d="{d}" fill="none" stroke="{GREEN}" stroke-width="1.5"'
                ' stroke-dasharray="5 3" marker-end="url(#ag)"/>'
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
        italic: bool = False,
        bold: bool = False,
    ) -> None:
        """Write a line of annotation text."""
        sty = ' font-style="italic"' if italic else ""
        sty += ' font-weight="bold"' if bold else ""
        self.front.append(
            f'<text x="{x}" y="{y}" font-size="{fs}" text-anchor="{anchor}"'
            f' fill="{color}" fill-opacity="{op}"{sty}>{rich(text, fs)}</text>'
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

    def legend(
        self, y: float, items: tuple[str, ...] = ("src", "feat", "comb", "heavy")
    ) -> None:
        """Draw a legend row of the given item kinds."""
        spec = {
            "src": "source",
            "feat": "featurizer (1 input)",
            "comb": "combiner (≥2 inputs)",
            "heavy": "named subgraph, collapsed",
            "state": "retained state, read one step later",
            "memory": "retained state or K/V cache, read at later tokens",
            "gate": "gate edge",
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
            elif it == "heavy":
                self.front.append(
                    f'<rect x="{x}" y="{y - 9}" width="22" height="18" rx="6"'
                    ' fill="none" stroke="currentColor" stroke-width="2.4"/>'
                )
            elif it in ("state", "memory"):
                self.front.append(
                    f'<path d="M {x} {y} L {x + 26} {y}" stroke="{BLUE}"'
                    ' stroke-width="1.7" marker-end="url(#ab)"/>'
                )
            elif it == "gate":
                self.front.append(
                    f'<path d="M {x} {y} L {x + 26} {y}" stroke="{GREEN}"'
                    ' stroke-width="1.5" stroke-dasharray="5 3"'
                    ' marker-end="url(#ag)"/>'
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
    cat = f.comb(262, y0, "‖")
    f.note(262, y0 - 26, "concat")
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
    """Draw the Transformer diagram."""
    f = Fig(1100, 860)
    f.title(
        "Transformer: rotary attention on steps, f(y | s, x, "
        "\N{MATHEMATICAL SCRIPT CAPITAL K})",
        "one block of width 16 · one head · feedforward of 48 · context of the latest "
        "64 samples · 2,658 weights with one input and two classes",
    )
    # ---------------- panel (a): embed every token, then one block for the query
    f.panel(
        16,
        80,
        520,
        740,
        "(a) one token per sample, then one attention block",
    )
    star = "\N{STAR OPERATOR}"
    cols = ((100, "t\N{SUBSCRIPT ZERO}", False), (240, "t", False), (420, "s", True))
    alphas: list[Node] = []
    for cx, r, query in cols:
        xs = f.source(cx - 28, 776, "x" if query else "x_{" + r + "}")
        ys = f.source(
            cx + 28, 776, star if query else "y_{" + r + "}", fs=22 if query else 12
        )
        alpha = f.heavy(cx, 652, "embed", w=96)
        f.wire(xs, alpha)
        f.wire(ys, alpha)
        f.note(cx, 812, "query, step s" if query else "step " + r, fs=10, op=0.8)
        alphas.append(alpha)
    f.note(170, 656, "\N{MIDLINE HORIZONTAL ELLIPSIS}", fs=18, op=0.6)
    a0, at, as_ = alphas
    beta = f.heavy(420, 520, "attention block (b)", w=170, shade=True)
    f.wire(as_, beta, label="a_{s}", lx=428, ly=590, anchor="start")
    f.wire(
        a0,
        beta,
        via=(100, 520),
        label="a_{t\N{SUBSCRIPT ZERO}}, offset s \N{MINUS SIGN} t\N{SUBSCRIPT ZERO}",
        lx=108,
        ly=590,
        anchor="start",
    )
    f.wire(
        at,
        beta,
        via=(240, 540),
        label="a_{t}, offset s \N{MINUS SIGN} t",
        lx=248,
        ly=600,
        anchor="start",
    )
    f.note(250, 470, "context tokens: keys and values only", fs=10)
    # query head
    q = 420
    r2 = f.feat(q, 446, "RMSNorm")
    hd = f.feat(q, 398, "W_{head}")
    cap = f.feat(q, 350, "15 tanh( \N{MIDDLE DOT} / 15)")
    sm = f.feat(q, 302, "softmax")
    f.wire(beta, r2, label="z", lx=q + 8, ly=478, anchor="start")
    f.wire(r2, hd)
    f.wire(hd, cap, label="2", lx=q + 8, ly=378, anchor="start")
    f.wire(cap, sm)
    f.out_arrow(sm, q, 258, "f(y | s, x, \N{MATHEMATICAL SCRIPT CAPITAL K})")
    f.note(q + 34, 402, "16 \N{RIGHTWARDS ARROW} 2 \N{MIDDLE DOT} 32", anchor="start")
    f.note(
        30,
        116,
        "embed: a_{r} = RMSNorm(W_{in} std(x_{r}) + E(y_{r}))",
        anchor="start",
        op=0.8,
    )
    f.note(
        30,
        132,
        "E: one learned vector per label, and one for the query's " + star,
        anchor="start",
        op=0.8,
    )
    f.note(
        30,
        148,
        "A context of 64 samples is 64 tokens. Two are drawn.",
        anchor="start",
        op=0.8,
    )
    # ---------------- panel (b): one block
    f.panel(
        556,
        80,
        528,
        740,
        "(b) the attention block, for the query's token",
    )
    c = 780
    v0 = f.source(c, 786, "a_{s}", fs=11)
    lam = f.feat(c, 736, "\N{MULTIPLICATION SIGN} \u03bb")
    f.note(
        c + 30,
        740,
        "\u03bb = \u03bb_{res} + \u03bb_{in}, two learned scalars",
        anchor="start",
    )
    n1 = f.feat(c, 688, "RMSNorm")
    wq = f.feat(c - 80, 638, "W_{Q}")
    wk = f.feat(c, 638, "W_{K}")
    wv = f.feat(c + 80, 638, "W_{V}")
    st = f.source(c - 40, 586, "s", r=13, fs=11)
    rq = f.comb(c - 80, 586, "R")
    rk = f.comb(c, 586, "R")
    nq = f.feat(c - 80, 536, "norm")
    nk = f.feat(c, 536, "norm")
    kv = f.source(c + 150, 536, "k_{r}, v_{r}", r=20, fs=11)
    f.note(c + 150, 566, "each context token's key and value,", fs=10)
    f.note(c + 150, 578, "the key turned by its step r", fs=10)
    att = f.comb(c, 478, "attn", r=20, fs=11)
    wo = f.feat(c, 428, "W_{O}")
    s1 = f.comb(c, 380, "Σ")
    n2 = f.feat(c, 332, "RMSNorm")
    fc = f.feat(c, 286, "W_{1}")
    rl = f.feat(c, 240, "ReLU^{2}")
    w2 = f.feat(c, 194, "W_{2}")
    s2 = f.comb(c, 146, "Σ")
    f.out_arrow(s2, c, 104, "z, to the head")
    f.wire(v0, lam)
    f.wire(lam, n1)
    for w in (wq, wk, wv):
        f.wire(n1, w)
    f.wire(wq, rq)
    f.wire(wk, rk)
    f.wire(st, rq, label="s", lx=c - 62, ly=600, anchor="start")
    f.wire(st, rk, label="s", lx=c - 18, ly=600, anchor="end")
    f.wire(rq, nq)
    f.wire(rk, nk)
    f.wire(nq, att, label="q", lx=c - 54, ly=506, anchor="end")
    f.wire(nk, att, label="k_{s}", lx=c - 6, ly=513, anchor="end")
    f.wire(wv, att, label="v_{s}", lx=c + 48, ly=560, anchor="start")
    f.wire(kv, att)
    f.wire(att, wo)
    f.wire(wo, s1)
    f.path(f"M {c - 32} 736 L 622 736 L 622 380 L {c - 20} 380")
    f.wire(s1, n2, label="b", lx=c - 8, ly=360, anchor="end")
    f.wire(n2, fc)
    f.wire(fc, rl, label="48", lx=c + 26, ly=266, anchor="start")
    f.wire(rl, w2)
    f.wire(w2, s2)
    f.wire(s1, s2, via=(960, 262))
    f.note(
        574,
        772,
        "R: each pair turns by ω_{j} \N{MULTIPLICATION SIGN} step",
        anchor="start",
        fs=10,
        op=0.8,
    )
    f.note(
        574,
        786,
        "ω_{j} = π / j, j = 1, 4, …, 22",
        anchor="start",
        fs=10,
        op=0.8,
    )
    f.note(
        574,
        800,
        "norm: 1.2 \N{MULTIPLICATION SIGN} RMSNorm",
        anchor="start",
        fs=10,
        op=0.8,
    )
    f.note(c + 26, 452, "softmax(q · k_{r} / 4)", anchor="start", fs=10)
    f.note(c + 26, 465, "over the context and s", anchor="start", fs=10)
    f.note(c + 30, 432, "16 → 16 · 256", anchor="start")
    f.note(c - 30, 290, "16 → 48 · 768", anchor="end")
    f.note(c - 30, 198, "48 → 16 · 768", anchor="end")
    f.note(c + 112, 650, "16 → 16 · 256 each", anchor="start")
    f.note(1070, 116, "RMSNorm has no learned scale", anchor="end", op=0.8)
    f.note(
        1070,
        132,
        "q \N{MIDDLE DOT} k_{r} depends only on the offset s \N{MINUS SIGN} r",
        anchor="end",
        op=0.8,
    )
    f.legend(846, ("src", "feat", "comb", "heavy"))
    f.save("transformer")


def gru() -> None:
    """Draw the GRU diagram, with the cell as one box."""
    f = Fig(1000, 730)
    script_k = "\N{MATHEMATICAL SCRIPT CAPITAL K}"
    f.title(
        "GRU: a recurrent network that reads the context, then ticks on to the query "
        "step",
        "context of the latest 64 samples · 2,802 weights with one input and two "
        "classes",
    )
    f.panel(16, 66, 968, 618)
    cols = (
        (130, "t₀", "ctx"),
        (330, "t", "ctx"),
        (540, "t+1", "roll"),
        (740, "s", "roll"),
    )
    cells: list[Node] = []
    for cx, r, kind in cols:
        if kind == "ctx":
            xs = f.source(cx - 30, 616, "x_{" + r + "}")
            ys = f.source(cx + 30, 616, "y_{" + r + "}")
            sx = f.feat(cx - 30, 560, "std")
            oh = f.feat(cx + 30, 560, "e")
            inp = f.comb(cx, 506, "‖")
            f.wire(xs, sx)
            f.wire(ys, oh)
            f.wire(sx, inp)
            f.wire(oh, inp)
            vlab = "v_{" + r + "}"
        else:
            inp = f.source(cx, 506, "0")
            vlab = None
        cell = f.heavy(
            cx,
            426,
            "cell \N{GREEK SMALL LETTER GAMMA}",
            w=112,
            h=44,
            sub="2 GRU layers of 16",
        )
        f.wire(inp, cell, label=vlab, lx=cx + 8, ly=474, anchor="start")
        f.note(cx, 654, "step " + r, fs=11, op=0.8)
        cells.append(cell)
    for i, (a, b) in enumerate(pairwise(cells)):
        label = "z_{t}" if i == 1 else None
        f.wire(a, b, kind="b", label=label, lx=435, ly=418)
    f.note(230, 431, "⋯", fs=16, color=BLUE, op=1)
    f.note(640, 431, "⋯", fs=16, color=BLUE, op=1)
    f.note(
        30, 390, "z_{t₀\N{MINUS SIGN}1} = 0", anchor="start", color=BLUE, op=1, fs=11
    )
    f.note(230, 672, "read the context, oldest first", fs=10.5)
    f.note(640, 672, "roll forward, one tick per step", fs=10.5)
    q = 740
    xq = f.source(890, 426, "x")
    sxq = f.feat(890, 362, "std")
    cat = f.comb(q, 362, "‖")
    w1 = f.feat(q, 308, "W_{1}, b_{1}")
    relu = f.feat(q, 258, "ReLU")
    w2 = f.feat(q, 208, "W_{2}, b_{2}")
    sm = f.feat(q, 158, "softmax")
    f.wire(xq, sxq)
    f.wire(sxq, cat)
    f.wire(cells[-1], cat, label="top layer of z_{s}", lx=q - 8, ly=398, anchor="end")
    f.wire(cat, w1)
    f.wire(w1, relu)
    f.wire(relu, w2)
    f.wire(w2, sm)
    f.out_arrow(sm, q, 116, "f(y | s, x, " + script_k + ")")
    f.note(q + 46, 312, "17 → 8 · 144", anchor="start")
    f.note(q + 46, 212, "8 → 2 · 18", anchor="start")
    f.note(30, 96, "‖ joins its inputs into one vector", anchor="start", op=0.8)
    f.note(30, 112, "0: the empty input, all zeros", anchor="start", op=0.8)
    f.legend(710, ("src", "feat", "comb", "heavy", "state"))
    f.save("gru")


def deepar() -> None:
    """Draw the DeepAR diagram."""
    f = Fig(1000, 650)
    f.title(
        "DeepAR: an autoregressive LSTM forecaster of the label series",
        "Salinas et al. 2020, through neuralforecast 3.4.0 · trained from new weights "
        "at each checkpoint · one sample per step",
    )
    f.panel(16, 66, 968, 534)
    cols = (
        (130, "r", "hist"),
        (300, "t", "hist"),
        (480, "t+1", "fut"),
        (650, "t+2", "fut"),
        (850, "t+Δ", "fut"),
    )
    lstms: list[Node] = []
    dists: list[Node] = []
    cats: list[Node] = []
    for cx, r, kind in cols:
        xs = f.source(cx + 28, 520, "x_{" + r + "}", fs=11)
        cat = f.comb(cx, 466, "‖")
        if kind == "hist" or r == "t+1":
            prev = {"r": "r\N{MINUS SIGN}1", "t": "t\N{MINUS SIGN}1", "t+1": "t"}[r]
            ys = f.source(cx - 28, 520, "y_{" + prev + "}", fs=11)
            f.wire(ys, cat)
        f.wire(xs, cat)
        ls = f.heavy(cx, 400, "LSTM", w=86, sub="1 or 2 layers")
        wd = f.feat(cx, 336, "W, b")
        st = f.feat(cx, 286, "Student-t")
        f.wire(cat, ls)
        f.wire(ls, wd)
        f.wire(wd, st)
        lstms.append(ls)
        dists.append(st)
        cats.append(cat)
        f.note(cx, 560, "step " + r, fs=11, op=0.8)
        if kind == "fut":
            cl = f.feat(cx, 226, "clip mean to [0, 1]")
            th = f.feat(cx, 176, "> 1/2")
            f.wire(st, cl)
            f.wire(cl, th)
            f.out_arrow(th, cx, 132, "ŷ_{" + r + "}")
    f.out_arrow(dists[0], 130, 240, None)
    f.note(130, 232, "log-likelihood of y_{r}", fs=10.5)
    f.out_arrow(dists[1], 300, 240, None)
    f.note(300, 232, "log-likelihood of y_{t}", fs=10.5)
    for i, (a, b) in enumerate(pairwise(lstms)):
        f.wire(a, b, kind="b", label="state" if i == 1 else None, lx=390, ly=392)
    f.note(215, 405, "⋯", fs=16, color="#2c7fb8", op=1)
    f.note(750, 405, "⋯", fs=16, color="#2c7fb8", op=1)
    # mean fed back
    f.wire(
        dists[2], cats[3], via=(575, 500), label="mean", lx=566, ly=508, anchor="end"
    )
    f.wire(
        dists[3],
        cats[4],
        via=(760, 500),
        label="mean",
        lx=752,
        ly=508,
        anchor="end",
    )
    f.note(215, 586 - 8, "history: trains on windows of 100 steps", fs=10.5)
    f.note(665, 586 - 8, "forecast: up to 200 steps ahead, the run's horizon", fs=10.5)
    f.note(
        32,
        108,
        "DeepAR (large): 2 layers of 128 · 200,072 weights",
        anchor="start",
        op=0.85,
        fs=11,
    )
    f.note(
        32,
        124,
        "DeepAR: 1 layer of 24 · 2,768 weights",
        anchor="start",
        op=0.85,
        fs=11,
    )
    f.note(32, 140, "‖ joins its inputs into one vector", anchor="start", op=0.8)
    f.legend(628, ("src", "feat", "comb", "heavy", "state"))
    f.save("deepar")


def chronos2() -> None:
    """Draw the Chronos-2 diagram."""
    f = Fig(1100, 720)
    f.title(
        "Chronos-2: a pretrained forecaster that reads the label series and x as a "
        "known covariate",
        "Ansari et al. 2025, arXiv 2510.15821 · amazon/chronos-2 at revision 29ec376 "
        "· trains on nothing in prolearn · one sample per step",
    )
    # ---------------- panel (a)
    f.panel(16, 80, 410, 580, "(a) what prolearn does with it")
    ys = f.source(90, 600, "y_{1:t}", r=22, fs=11)
    xs = f.source(230, 600, "x_{1:t+H}", r=24, fs=10)
    grp = f.comb(160, 520, "‖", r=18)
    f.note(186, 524, "one group of two series", anchor="start", fs=10)
    ch = f.heavy(160, 440, "Chronos-2", w=150, h=44, sub="frozen weights")
    md = f.feat(160, 370, "median")
    cl = f.feat(160, 320, "clip to [0, 1]")
    th = f.feat(160, 270, "> 1/2")
    f.wire(ys, grp)
    f.wire(xs, grp)
    f.wire(grp, ch)
    f.wire(ch, md, label="21 quantiles per future step", lx=170, ly=404, anchor="start")
    f.wire(md, cl)
    f.wire(cl, th)
    f.out_arrow(th, 160, 224, "ŷ_{t+1}, …, ŷ_{t+H}")
    f.note(90, 636, "labels: the target", fs=10)
    f.note(250, 640, "inputs: a covariate", fs=10)
    f.note(250, 652, "known in the future", fs=10)
    f.note(32, 116, "Each future is its own continuation, with", anchor="start", op=0.8)
    f.note(32, 130, "the same history and its own future x.", anchor="start", op=0.8)
    f.note(32, 148, "The clipped median is the probability", anchor="start", op=0.8)
    f.note(32, 162, "of the second class.", anchor="start", op=0.8)
    f.note(32, 180, "H: the run's horizon", anchor="start", op=0.8)
    # ---------------- panel (b)
    f.panel(446, 80, 638, 580, "(b) its published architecture")
    blocks: list[Node] = []
    for cx, lab, name in ((560, "y", "target"), (760, "x", "covariate")):
        sv = f.source(cx, 620, lab)
        sc = f.feat(cx, 566, "standardize, arcsinh")
        tm = f.source(cx + 80, 516, "time, mask", r=25, fs=8.5)
        cat = f.comb(cx, 516, "‖")
        pt = f.feat(cx, 466, "patches of 16")
        em = f.feat(cx, 416, "residual MLP")
        bk = f.heavy(cx, 336, "Block \N{MULTIPLICATION SIGN} 12", w=130, shade=True)
        f.wire(sv, sc)
        f.wire(sc, cat)
        f.wire(tm, cat)
        f.wire(cat, pt)
        f.wire(pt, em)
        f.wire(em, bk, label="768 per patch", lx=cx + 8, ly=384, anchor="start")
        f.note(cx, 652, name, fs=10)
        blocks.append(bk)
    b1, b2 = blocks
    f.wire(b1, b2, via=(660, 312), label="group attention", lx=660, ly=300)
    f.wire(b2, b1, via=(660, 360))
    qh = f.feat(560, 260, "quantile head")
    f.wire(b1, qh)
    f.out_arrow(qh, 560, 222, "21 quantiles \N{MULTIPLICATION SIGN} 16 steps per patch")
    f.note(760, 270, "covariate outputs", fs=10)
    f.note(760, 283, "are discarded", fs=10)
    # inset: one block
    f.panel(906, 210, 164, 250, None, dashed=True)
    f.note(988, 228, "one Block", fs=11, op=0.85)
    bi = f.source(988, 428, "patch", r=17, fs=10)
    ta = f.comb(988, 376, "time", r=20, fs=10.5)
    ga = f.comb(988, 318, "group", r=20, fs=10.5)
    ff = f.feat(988, 266, "feedforward")
    f.wire(bi, ta)
    f.wire(ta, ga)
    f.wire(ga, ff)
    f.note(
        470,
        116,
        "encoder only, after the T5 encoder · 12 blocks · width 768",
        anchor="start",
        op=0.8,
    )
    f.note(
        470,
        132,
        "12 heads of 64 · feedforward 3,072, ReLU · about 120M weights",
        anchor="start",
        op=0.8,
    )
    f.note(
        470,
        148,
        "context up to 8,192 steps · up to 64 output patches of 16",
        anchor="start",
        op=0.8,
    )
    f.note(
        470,
        168,
        "time: attention along one series' patches, with RoPE",
        anchor="start",
        op=0.8,
    )
    f.note(
        470,
        184,
        "group: attention across the series of a group at one patch",
        anchor="start",
        op=0.8,
    )
    f.note(988, 476, "residual sums and norms", fs=10)
    f.note(988, 489, "inside a Block not drawn", fs=10)
    f.note(988, 514, "A REG token sits", fs=10)
    f.note(988, 527, "between the context", fs=10)
    f.note(988, 540, "and future patches", fs=10)
    f.legend(696, ("src", "feat", "comb", "heavy"))
    f.save("chronos2")


def llm_panel(f: Fig, name: str, sampling: str) -> None:
    """Draw panel (a), what prolearn does with a language model."""
    f.panel(16, 80, 430, 600, "(a) what prolearn does with it")
    hist = f.source(100, 626, "D_{1:t}", r=20, fs=11)
    qr = f.source(250, 626, "rows", r=20, fs=11)
    pr = f.comb(175, 560, "prompt", r=24, fs=10.5)
    tk = f.feat(175, 500, "tokenize")
    lm = f.heavy(175, 430, name, w=170, h=46, sub="frozen weights · bf16 · vLLM")
    rd = f.feat(175, 360, "read the lines i,y")
    f.wire(hist, pr)
    f.wire(qr, pr)
    f.wire(pr, tk)
    f.wire(tk, lm)
    f.wire(lm, rd, label="reply text", lx=185, ly=394, anchor="start")
    f.out_arrow(rd, 175, 314, "ŷ for each query row")
    f.note(100, 660, "history rows t,x,y", fs=10)
    f.note(260, 660, "query rows i,t,x", fs=10)
    f.note(
        32,
        116,
        "Each call holds the task, every history row and",
        anchor="start",
        op=0.8,
    )
    f.note(
        32, 130, "at most 20 query rows of one future, numbered", anchor="start", op=0.8
    )
    f.note(
        32, 144, "from 1. The reply gives one line i,y per row.", anchor="start", op=0.8
    )
    f.note(
        32,
        162,
        "Numbers to 4 significant figures, steps as integers.",
        anchor="start",
        op=0.8,
    )
    f.note(32, 176, "Thinking off · " + sampling, anchor="start", op=0.8)
    f.note(
        32, 190, "A bad reply is asked again, up to 2 times.", anchor="start", op=0.8
    )
    f.mono(
        300,
        214,
        ["t,x,y", "1,0.4312,0", "2,-1.207,1", "…", "i,t,x", "1,201,0.8812", "…"],
        fs=10,
        lh=13,
    )
    f.note(300, 312, "format sketch", fs=9.5, anchor="start", italic=True)


def qwen() -> None:
    """Draw the Qwen diagram."""
    f = Fig(1100, 730)
    f.title(
        "Qwen: Qwen3.5-0.8B labels each future in context",
        "open weights, Apache-2.0 · trains on nothing · reads the whole history at "
        "each checkpoint · sizes from the Hugging Face config",
    )
    llm_panel(f, "Qwen3.5-0.8B", "temperature 0.7, top-p 0.8, top-k 20, presence 1.5")
    f.panel(466, 80, 618, 600, "(b) its published architecture")
    c = 640
    tok = f.source(c, 646, "tokens", r=20, fs=10)
    em = f.feat(c, 596, "Embed, 248,320 \N{MULTIPLICATION SIGN} 1,024")
    rows = [
        (540, "linear-attention layer", "state, fixed size"),
        (492, "linear-attention layer", "state, fixed size"),
        (444, "linear-attention layer", "state, fixed size"),
        (390, "gated attention layer", "K/V cache, grows with context"),
    ]
    f.wire(tok, em)
    prev = em
    for y, lab, mem in rows:
        h = f.heavy(c, y, lab, w=220, h=32)
        b = f.blue_box(c + 220, y, mem, w=170)
        f.wire(prev, h)
        f.wire(h, b, kind="b")
        prev = h
    f.panel(c - 126, 366, 252, 196, None, dashed=True)
    f.note(
        c - 134,
        470,
        "\N{MULTIPLICATION SIGN} 6",
        anchor="end",
        fs=14,
        op=0.9,
        bold=True,
    )
    op = f.feat(c, 316, "output projection, tied to Embed")
    sm = f.feat(c, 266, "softmax")
    f.wire(prev, op)
    f.wire(op, sm)
    f.out_arrow(sm, c, 226, "next token")
    f.note(1068, 116, "24 layers, width 1,024 · 0.8B weights", anchor="end", op=0.8)
    f.note(
        1068,
        132,
        "the model card calls the linear-attention layer Gated DeltaNet",
        anchor="end",
        op=0.65,
    )
    f.legend(708, ("src", "feat", "comb", "heavy", "memory"))
    f.save("qwen")


def gemma() -> None:
    """Draw the Gemma diagram."""
    f = Fig(1100, 730)
    f.title(
        "Gemma: Gemma 4 E2B labels each future in context",
        "open weights, Apache-2.0 · trains on nothing · reads the whole history at "
        "each checkpoint · sizes from the Hugging Face config",
    )
    llm_panel(f, "Gemma 4 E2B", "temperature 1.0, top-p 0.95, top-k 64")
    f.panel(466, 80, 618, 600, "(b) its published architecture")
    c = 690
    tok = f.source(c, 646, "tokens", r=20, fs=10)
    em = f.feat(c, 600, "Embed, 262,144 \N{MULTIPLICATION SIGN} 1,536")
    ple = f.feat(c - 170 + 30, 600, "per-layer", w=74)
    rows = [
        (552, "sliding-window layer", "K/V of the last 512 tokens"),
        (510, "sliding-window layer", "K/V of the last 512 tokens"),
        (468, "sliding-window layer", "K/V of the last 512 tokens"),
        (426, "sliding-window layer", "K/V of the last 512 tokens"),
        (378, "full-attention layer", "K/V cache, grows with context"),
    ]
    f.wire(tok, em)
    f.wire(tok, ple)
    prev = em
    hs: list[Node] = []
    for y, lab, mem in rows:
        h = f.heavy(c, y, lab, w=220, h=30)
        b = f.blue_box(c + 222, y, mem, w=176)
        f.wire(prev, h)
        f.wire(h, b, kind="b")
        prev = h
        hs.append(h)
    f.path(f"M {c - 140} 584 L {c - 140} 380")
    for h in hs:
        f.path(f"M {c - 140} {h.y} L {c - 113} {h.y}")
    f.panel(c - 126, 354, 252, 216, None, dashed=True)
    f.note(
        c - 158,
        470,
        "\N{MULTIPLICATION SIGN} 7",
        anchor="end",
        fs=14,
        op=0.9,
        bold=True,
    )
    op = f.feat(c, 312, "output projection, tied to Embed")
    cap = f.feat(c, 268, "30 tanh( \N{MIDDLE DOT} / 30)")
    sm = f.feat(c, 224, "softmax")
    f.wire(prev, op)
    f.wire(op, cap)
    f.wire(cap, sm)
    f.out_arrow(sm, c, 186, "next token")
    f.note(c - 140, 636, "per-layer embeddings,", fs=10)
    f.note(c - 140, 649, "256 per token per layer", fs=10)
    f.note(1068, 116, "35 layers, width 1,536", anchor="end", op=0.8)
    f.note(
        1068, 132, "2.3B effective weights, 5.1B with embeddings", anchor="end", op=0.8
    )
    f.legend(708, ("src", "feat", "comb", "heavy", "memory"))
    f.save("gemma")


if __name__ == "__main__":
    import sys

    names = sys.argv[1:] or [
        "mlp",
        "transformer",
        "gru",
        "deepar",
        "chronos2",
        "qwen",
        "gemma",
    ]
    for n in names:
        globals()[n]()

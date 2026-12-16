"""Draw the home page's schematic and one diagram per learner, as SVG.

A plain circle is a source, a box holds the right-hand side of the equation
it computes, a heavy box is a collapsed named subgraph, and a blue wire carries
a retained state. Each wire out of a box is labeled with the equation's
left-hand side. A green bracket spans the boxes of one step of the algorithm. Run
from the repository's top:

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
PICK = "argmax_{y} f(y | ·)"
LABEL = "y\N{COMBINING CIRCUMFLEX ACCENT}_{s}"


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

    def __init__(self, w: float, h: float, top: float = 0, left: float = 0) -> None:
        self.w, self.h, self.top, self.left = w, h, top, left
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
    def wire(self, a: Node, b: Node, kind: str = "v") -> None:
        """Draw a wire from node a to node b. kind: v value, b state."""
        x1, y1 = a.edge_point(b.x, b.y)
        x2, y2 = b.edge_point(a.x, a.y, pad=3.0)
        self.path(f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}", kind)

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

    def tag(
        self, x: float, y: float, text: str, anchor: str = "start", blue: bool = False
    ) -> None:
        """Name the value an arrow carries, beside the arrow."""
        if blue:
            self.note(x, y, text, fs=14, anchor=anchor, color=BLUE, op=1)
        else:
            self.note(x, y, text, fs=14, anchor=anchor, op=0.8)

    def step(self, x: float, y1: float, y2: float, name: str) -> None:
        """Bracket the boxes from height y1 to y2 as one step of the algorithm."""
        self.bracket(f"M {x + 7} {y1} L {x} {y1} L {x} {y2} L {x + 7} {y2}")
        y = (y1 + y2) / 2 + 4.5
        self.note(x - 7, y, name, fs=13, anchor="end", color=GREEN, op=1)

    def step_over(self, x1: float, x2: float, y: float, name: str) -> None:
        """Bracket the boxes from x1 to x2, below height y, as one step."""
        self.bracket(f"M {x1} {y + 7} L {x1} {y} L {x2} {y} L {x2} {y + 7}")
        self.note((x1 + x2) / 2, y - 7, name, fs=13, color=GREEN, op=1)

    def bracket(self, d: str) -> None:
        """Draw a step's bracket."""
        self.front.append(
            f'<path d="{d}" fill="none" stroke="{GREEN}" stroke-width="1.6"/>'
        )

    def decide(self, box: Node, x: float, carried: str) -> float:
        """Draw the arrow that carries f to the box that picks a label, and the
        label out of it. Return the height of that box's top."""
        top = box.y - box.h / 2
        pick = self.feat(x, top - 46, PICK, w=132, h=32, fs=14)
        self.path(f"M {x} {top - 2:.1f} L {x} {top - 27:.1f}")
        self.tag(x + 9, top - 10, carried)
        self.out_arrow(pick, x, top - 88, LABEL, fs=15)
        return pick.y - 16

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
        middle = (self.w - self.left) / 2
        self.front.append(
            f'<text x="{middle}" y="{26 - self.top}" text-anchor="middle"'
            f' font-size="16" font-weight="bold" fill="currentColor">{rich(text, 16)}'
            "</text>"
        )
        if sub:
            self.front.append(
                f'<text x="{self.w / 2}" y="45" text-anchor="middle" font-size="11"'
                f' fill="currentColor" fill-opacity="0.65">{rich(sub, 11)}</text>'
            )

    def save(self, name: str) -> None:
        """Write the figure to docs/algorithms/architectures/<name>.svg."""
        marker = (
            'markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto"'
            ' markerUnits="userSpaceOnUse"><path d="M0,0 L7,3 L0,6 Z"'
        )
        view = f"{-self.left} {-self.top} {self.w + self.left} {self.h + self.top}"
        head = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" \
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
    """Draw the main idea, modified from Figure 1 of De Silva et al. (NeurIPS 2024)."""
    f = Fig(680, 372)
    now, axis = 268, 340
    columns = (364, 454, 544)
    f.note(138, 88, "Realized past", fs=15, op=1)
    f.note(454, 24, "Potential futures", fs=15, op=1)
    # The past, one stream.
    f.panel(16, 104, 280, 60, dashed=True)
    for x, label in ((52, "1"), (122, "2"), (now, "t")):
        f.source(x, 134, "", r=25)
        f.note(x, 130, f"x_{{{label}}}", fs=14, op=1)
        f.note(x, 148, f"y_{{{label}}}", fs=14, op=1)
    f.note(195, 138, "\N{MIDLINE HORIZONTAL ELLIPSIS}", fs=18)
    # The futures, one stream per row.
    for y in (62, 134, 206):
        for k, x in enumerate(columns, start=1):
            f.comb(x, y, "", r=25)
            f.note(x, y - 4, f"x_{{t+{k}}}", fs=13, color=GREEN, op=1)
            f.note(x, y + 14, f"y_{{t+{k}}}", fs=13, color=GREEN, op=1)
        f.note(606, y + 4, "\N{MIDLINE HORIZONTAL ELLIPSIS}", fs=18)
    # The agent turns the past into one prediction for each future step.
    agent = f.heavy(138, 226, "", w=216, h=46)
    f.note(138, 222, "Agent", fs=16, op=1)
    f.note(138, 241, "learn, perceive, think, decide", fs=13, color=GREEN, op=1)
    f.path(f"M 138 166 L 138 {agent.y - 26}")
    f.tag(147, 187, "D_{t}")
    f.tag(147, 282, "y\N{COMBINING CIRCUMFLEX ACCENT}_{s}, for s > t")
    f.panel(324, 264, 300, 52, dashed=True)
    f.path(f"M 138 {agent.y + 24} L 138 290 L 320 290")
    for k, x in enumerate(columns, start=1):
        f.blue_box(
            x, 290, f"y\N{COMBINING CIRCUMFLEX ACCENT}_{{t+{k}}}", w=54, h=32, fs=16
        )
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
    f = Fig(680, 452, top=112)
    c = 340
    f.title("Pro-MLP: two hidden layers, on the input and its step")
    v = f.feat(c, 292, "(std(x_{s}), φ(s))", w=140, h=32, fs=14)
    for cx, label, name, dx in (
        (250, "x_{s}", "the query's input", -1),
        (430, "s", "the query's step", 1),
    ):
        source = f.source(cx, 376, label, r=19, fs=15)
        f.note(cx, 416, name, fs=13, op=0.8)
        f.path(
            f"M {cx} {source.y - 21} L {cx} 336 L {c + 40 * dx} 336 L {c + 40 * dx} 311"
        )
        f.tag(cx + 9 * dx, 350, label, anchor="start" if dx > 0 else "end")
    h1 = f.feat(c, 220, "ReLU(W_{1} b + c_{1})", w=160, h=32, fs=14)
    h2 = f.feat(c, 148, "ReLU(W_{2} a_{1} + c_{2})", w=168, h=32, fs=14)
    out = f.feat(c, 76, "softmax(W_{3} a_{2} + c_{3})", w=184, h=32, fs=14)
    for a, b, name in ((v, h1, "b"), (h1, h2, "a_{1}"), (h2, out, "a_{2}")):
        f.wire(a, b)
        f.tag(c + 9, (a.y + b.y) / 2 + 5, name)
    top = f.decide(out, c, "f(· | φ(s), x_{s})")
    f.step(226, top, 236, "decide (f)")
    f.step(226, 276, 308, "perceive (h)")
    f.save("mlp")


def transformer() -> None:
    """Draw the Transformer, from samples to prediction, with attention as one box."""
    f = Fig(680, 420, top=112, left=84)
    star = "\N{BLACK STAR}"
    f.title("Transformer: the query's token reads the context's tokens")
    y_in, y_tok, y_att, q = 344, 274, 198, 510
    f.heavy(340, y_att, "attention block, drawn below", w=640, h=44, fs=16)
    for cx, r, inputs, x, y in (
        (170, "r", "x_{r}, y_{r}", "x_{r}", "y_{r}"),
        (q, "s", f"x_{{s}}, {star}", "x_{s}", star),
    ):
        inp = f.feat(cx, y_in, inputs, w=84, h=32, fs=14)
        token = f"RMSNorm(W_{{in}} std({x}) + E({y}))"
        tok = f.feat(cx, y_tok, token, w=256, h=32, fs=14)
        f.wire(inp, tok)
        f.tag(cx + 9, 314, inputs)
        f.path(f"M {cx} {y_tok - 18} L {cx} {y_att + 25}")
        f.note(cx + 9, 243, "b_{" + r + "}", fs=14, anchor="start", op=0.8)
    f.note(170, 384, "each context step r, from t₀ to t", fs=13, op=0.8)
    f.note(q, 384, "the query, at step s, with no label yet", fs=13, op=0.8)
    head = f.feat(
        q, 130, "15 tanh(W_{head} RMSNorm(b\N{PRIME}_{s}) / 15)", w=256, h=32, fs=14
    )
    soft = f.feat(q, 76, "softmax(a)", w=100, h=32, fs=14)
    f.path(f"M {q} {y_att - 24} L {q} 149")
    f.note(q + 9, 167, "b\N{PRIME}_{s}", fs=14, anchor="start", op=0.8)
    f.wire(head, soft)
    f.tag(q + 9, 108, "a")
    top = f.decide(soft, q, "f(· | b\N{PRIME}_{s})")
    f.step(366, top, 146, "decide (f)")
    f.step(8, 176, 220, "think (u)")
    f.step(8, 258, 290, "perceive (h)")
    f.save("transformer")


def transformer_block() -> None:
    """Draw the Transformer's attention block, for the query's token."""
    f = Fig(680, 496, left=70)
    f.title("The attention block, for the query's token")
    q, k, v = 148, 374, 556
    bar = "b\N{COMBINING MACRON}"
    y_a, y_norm, y_qkv, y_p, y_b, y_z = 430, 366, 300, 234, 168, 102
    a_s = f.source(q, y_a, "b_{s}", r=19, fs=15)
    a_r = f.source(k, y_a, "b_{r}", r=19, fs=15)
    f.note(q, 470, "the query's token", fs=13, op=0.8)
    f.note(k, 470, "each token, the context's and the query's", fs=13, op=0.8)
    norm_s = f.feat(q, y_norm, "RMSNorm(λ b_{s})", w=140, h=32, fs=14)
    norm_r = f.feat(k, y_norm, "RMSNorm(λ b_{r})", w=140, h=32, fs=14)
    f.wire(a_s, norm_s)
    f.wire(a_r, norm_r)
    f.tag(q + 9, 402, "b_{s}")
    f.tag(k + 9, 402, "b_{r}")
    to_q = f.feat(
        q, y_qkv, "1.2 RMSNorm(R(W_{Q} " + bar + "_{s}, s))", w=212, h=32, fs=13
    )
    to_k = f.feat(
        k, y_qkv, "1.2 RMSNorm(R(W_{K} " + bar + "_{r}, r))", w=218, h=32, fs=13
    )
    f.feat(v, y_qkv, "W_{V} " + bar + "_{r}", w=76, h=32, fs=14)
    f.wire(norm_s, to_q)
    f.wire(norm_r, to_k)
    f.tag(q + 9, 338, bar + "_{s}")
    f.tag(k + 9, 338, bar + "_{r}")
    f.tag(v + 9, 338, bar + "_{r}")
    f.path(f"M {k + 72} {y_norm} L {v} {y_norm} L {v} {y_qkv + 19}")
    f.feat(
        261,
        y_p,
        "exp(q · k_{r} / √M) / Σ_{r\N{PRIME}} exp(q · k_{r\N{PRIME}} / √M)",
        w=330,
        h=32,
        fs=14,
    )
    f.path(f"M {q} {y_qkv - 18} L {q} {y_p + 19}")
    f.path(f"M {k} {y_qkv - 18} L {k} {y_p + 19}")
    f.tag(q + 9, 272, "q")
    f.tag(k + 9, 272, "k_{r}")
    f.tag(v + 9, 272, "v_{r}")
    f.tag(k + 9, 207, "p_{r}")
    f.tag(31, 207, "b_{s}")
    f.tag(k + 9, 140, "o")
    b = f.heavy(k, y_b, "λ b_{s} + W_{O} Σ_{r} p_{r} v_{r}", w=200, h=36, fs=15)
    f.path(f"M {k} {y_p - 18} L {k} {y_b + 21}")
    f.path(f"M {v} {y_qkv - 18} L {v} {y_b} L {k + 105} {y_b}")
    f.path(f"M {q - 22} {y_a} L 22 {y_a} L 22 {y_b} L {k - 105} {y_b}")
    z = f.feat(
        k,
        y_z,
        "o + W_{2} ReLU(W_{1} RMSNorm(o))^{2}",
        w=250,
        h=32,
        fs=14,
    )
    f.wire(b, z)
    f.out_arrow(z, k, 64, "b\N{PRIME}_{s}, to the head", fs=14)
    f.step(6, 86, 382, "think (u)")
    f.save("transformer_block")


def gru() -> None:
    """Draw the GRU diagram, with each step's GRU as one box."""
    f = Fig(680, 396, top=112, left=84)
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
    minus = "\N{MINUS SIGN}"
    for mid, label in (
        (173, "⋯ b_{t" + minus + "1}"),
        (340, "b_{t}"),
        (507, "⋯ b_{s" + minus + "1}"),
    ):
        f.tag(mid, y_gru - 10, label, anchor="middle", blue=True)
    f.note(173, 374, "read the context, oldest first", fs=13, op=0.8)
    f.note(507, 374, "tick on, with empty inputs", fs=13, op=0.8)
    q, top = 555, "b\N{COMBINING MACRON}_{s}"
    x = f.source(340, 142, "x_{s}", r=19, fs=15)
    f.note(340, 112, "the query's input", fs=13, op=0.8)
    hidden = f.feat(
        q, 142, "ReLU(W_{1} (" + top + ", std(x_{s})) + c_{1})", w=220, h=32, fs=14
    )
    out = f.feat(q, 76, "softmax(W_{2} a + c_{2})", w=176, h=32, fs=14)
    f.wire(x, hidden)
    f.tag(398, 134, "std(x_{s})", anchor="middle")
    f.path("M 591 204 L 591 161")
    read = top + ", the top layer of b_{s}"
    f.note(582, 188, read, fs=13, anchor="end", color=BLUE, op=1)
    f.wire(hidden, out)
    f.tag(q + 9, 114, "a")
    picked = f.decide(out, q, "f(· | " + top + ", x_{s})")
    f.step(280, picked, 158, "decide (f)")
    f.step(8, 206, 250, "think (u)")
    f.step(8, 290, 322, "perceive (h)")
    f.save("gru")


def gru_layer() -> None:
    """Draw what one layer of the GRU computes at one step."""
    f = Fig(680, 372, left=56)
    old, cand, dot = "b", "b\N{COMBINING TILDE}", "\N{CIRCLED DOT OPERATOR}"
    new, reset = "b\N{PRIME}", "\N{GREEK SMALL LETTER ALPHA}"
    sigma = "\N{GREEK SMALL LETTER SIGMA}"
    f.title("Inside the GRU: one layer, at one step")
    y_in, y_gate, y_cand, y_new = 316, 236, 168, 100
    f.feat(340, y_in, "v, b", w=72, h=32, fs=14)
    f.note(340, 350, "the layer's input and its old state", fs=13, op=0.8)
    for cx, gate in ((142, reset), (540, "β")):
        label = f"{sigma}(W_{{{gate}}} (v, b) + c_{{{gate}}})"
        f.feat(cx, y_gate, label, w=160, h=32, fs=14)
    f.feat(
        186,
        y_cand,
        f"tanh(W_{{v}} v + c_{{v}} + {reset} {dot} (W_{{b}} b + c_{{b}}))",
        w=284,
        h=32,
        fs=14,
    )
    minus = "\N{MINUS SIGN}"
    mix = f.heavy(
        340,
        y_new,
        f"β {dot} {old} + (1 {minus} β) {dot} {cand}",
        w=200,
        h=36,
        fs=15,
    )
    f.path(f"M 302 {y_in} L 142 {y_in} L 142 {y_gate + 19}")
    f.path(f"M 378 {y_in} L 540 {y_in} L 540 {y_gate + 19}")
    f.path(f"M 316 {y_in - 18} L 316 {y_cand + 19}")
    f.path(f"M 352 {y_in - 18} L 352 {y_new + 21}")
    f.path(f"M 142 {y_gate - 18} L 142 {y_cand + 19}")
    f.path(f"M 270 {y_cand - 18} L 270 {y_new + 21}")
    f.path(f"M 540 {y_gate - 18} L 540 {y_new} L 445 {y_new}")
    f.note(151, 284, "reset gate", fs=13, anchor="start", op=0.8)
    f.note(531, 284, "update gate", fs=13, anchor="end", op=0.8)
    f.tag(222, y_in - 8, "v, b", anchor="middle")
    f.tag(459, y_in - 8, "v, b", anchor="middle")
    f.tag(307, 262, "v, b", anchor="end")
    f.tag(361, 208, "b")
    f.tag(151, 207, reset)
    f.tag(279, 139, cand)
    f.tag(549, 168, "β")
    f.out_arrow(mix, 340, 62, new + ", the layer's new state", fs=14)
    f.step(26, 82, 252, "think (u)")
    f.save("gru_layer")


def deepar() -> None:
    """Draw the DeepAR diagram, with each step's LSTM as one box."""
    f = Fig(680, 424, top=84, left=70)
    minus = "\N{MINUS SIGN}"
    f.title("DeepAR: forecasts a step, then reads its own mean as the label")
    y_out, y_lstm, y_in = 172, 250, 330
    lstms: list[Node] = []
    heads: list[Node] = []
    for cx, r, before, label in (
        (90, "t", "t" + minus + "1", "y"),
        (257, "t+1", "t", "y"),
        (424, "t+2", "t+1", "μ"),
        (591, "s", "s" + minus + "1", "μ"),
    ):
        last = f"{label}_{{{before}}}"
        inp = f.feat(cx, y_in, last + ", x_{" + r + "}", w=100, h=32, fs=14)
        cell = f.heavy(cx, y_lstm, "LSTM", w=104, h=44, fs=17)
        top = "b\N{COMBINING MACRON}_{" + r + "}"
        head = f.feat(cx, y_out, f"W {top} + c", w=96, h=32, fs=14)
        f.wire(inp, cell)
        f.wire(cell, head)
        f.tag(cx + 9, 297, f"y\N{COMBINING TILDE}_{{{before}}}, x_{{{r}}}")
        f.tag(cx + 9, 213, top)
        f.note(cx, 370, "step " + r, fs=13, op=0.8)
        if r != "s":
            f.out_arrow(head, cx, 136, "μ_{" + r + "}", fs=14)
        lstms.append(cell)
        heads.append(head)
    for a, b in pairwise(lstms):
        f.wire(a, b, kind="b")
    for mid, state in (
        (173, "b_{t}"),
        (340, "b_{t+1}"),
        (507, "⋯ b_{s" + minus + "1}"),
    ):
        f.tag(mid, y_lstm - 10, state, anchor="middle", blue=True)
    f.path(f"M 307 {y_out} L 322 {y_out} L 322 {y_in} L 371 {y_in}")
    f.tag(331, 322, "μ_{t+1}")
    clip = f.feat(
        591,
        104,
        "min(1, max(0, μ_{s}))",
        w=160,
        h=32,
        fs=14,
    )
    f.path(f"M 591 {heads[-1].y - 18} L 591 123")
    f.note(600, 146, "μ_{s}", fs=14, anchor="start", op=0.8)
    picked = f.decide(clip, 591, "f(1 | b\N{COMBINING MACRON}_{s})")
    f.note(90, 400, "the last known step", fs=13, op=0.8)
    f.note(424, 400, "the forecast", fs=13, op=0.8)
    f.step(22, picked, 188, "decide (f)")
    f.step(22, 228, 272, "think (u)")
    f.step(22, 314, 346, "perceive (h)")
    f.save("deepar")


def chronos2() -> None:
    """Draw what prolearn does with Chronos-2."""
    f = Fig(736, 220)
    f.title("Chronos-2 forecasts the labels, and prolearn reads its median")
    f.feat(64, 84, "y_{1:t}", w=88, h=32, fs=14)
    f.feat(64, 160, "x_{1:t+H}", w=88, h=32, fs=14)
    f.note(20, 118, "the labels so far", fs=13, anchor="start", op=0.8)
    f.note(20, 194, "known in the future", fs=13, anchor="start", op=0.8)
    f.heavy(230, 122, "Chronos-2", w=116, h=64, fs=17)
    f.path("M 110 84 L 140 84 L 140 108 L 169 108")
    f.path("M 110 160 L 140 160 L 140 136 L 169 136")
    f.tag(149, 88, "y_{1:t}")
    f.tag(149, 172, "x_{1:t+H}")
    read = f.feat(410, 122, "min(1, max(0, q_{0.5}))", w=158, h=32, fs=14)
    pick = f.feat(614, 122, PICK, w=118, h=32, fs=14)
    f.wire(read, pick)
    f.path("M 290 122 L 331 122")
    f.tag(311, 112, "q_{0.5}", anchor="middle")
    f.out_arrow(pick, 696, 122, LABEL, fs=15)
    f.tag(522, 112, "f(1 | q_{0.5})", anchor="middle")
    f.step_over(172, 288, 78, "perceive (h), think (u)")
    f.step_over(331, 673, 94, "decide (f)")
    f.save("chronos2")


def chronos2_model() -> None:
    """Draw Chronos-2's published architecture."""
    f = Fig(680, 492, left=70)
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
            f.feat(cx, 428, series, w=88, h=32, fs=14),
            f.feat(cx, 366, "standardize, arcsinh", w=164, h=32, fs=14),
            f.feat(cx, 304, "concat time and mask, patches of 16", w=250, h=32, fs=14),
            f.feat(cx, 242, "residual MLP", w=112, h=32, fs=14),
        ]
        for (a, b), carried in zip(
            pairwise(boxes), (series, "scaled values", "patches"), strict=True
        ):
            f.wire(a, b)
            f.tag(cx + 9, (a.y + b.y) / 2 + 5, carried)
        f.tag(cx + 9, 204, "b, width 768")
        f.path(f"M {cx} 224 L {cx} {y_blocks + 25}")
        f.note(cx, 466, name, fs=13, op=0.8)
    head = f.feat(180, 92, "quantile head", w=116, h=32, fs=14)
    f.path(f"M 180 {y_blocks - 24} L 180 111")
    f.tag(189, 123, "b, for the label series")
    f.out_arrow(head, 180, 64, "21 quantiles for each future step", fs=14)
    f.step(108, 76, 108, "decide (f)")
    f.step(18, 128, 172, "think (u)")
    f.step(18, 226, 382, "perceive (h)")
    f.save("chronos2_model")


def lm_prompt() -> None:
    """Draw what prolearn asks a language model, and reads back."""
    f = Fig(680, 244)
    f.title("A language model reads the history as text and labels each query row")
    f.panel(24, 82, 170, 130)
    f.note(109, 230, "the prompt, after the task", fs=13, op=0.8)
    f.mono(
        44,
        99,
        ["t,x,y", "1,0.4312,0", "2,-1.207,1", "…", "i,t,x", "1,201,0.8812", "…"],
        fs=13,
        lh=17,
    )
    model = f.heavy(318, 145, "Qwen or Gemma", w=156, h=44, fs=17)
    f.path("M 196 145 L 236 145")
    f.note(217, 136, "prompt", fs=12, op=0.8)
    f.note(419, 136, "reply", fs=12, op=0.8)
    f.panel(442, 108, 84, 74)
    f.note(484, 200, "the reply, i,y", fs=13, op=0.8)
    f.mono(464, 130, ["1,0", "2,1", "…"], fs=13, lh=19)
    f.path(f"M {model.x + 80} 145 L 439 145")
    f.path("M 528 145 L 562 145")
    f.note(545, 136, "y", fs=12, op=0.8)
    f.note(570, 150, "ŷ for each row", fs=14, anchor="start", op=1)
    f.step_over(24, 194, 74, "perceive (h)")
    f.step_over(240, 396, 112, "think (u)")
    f.step_over(442, 526, 100, "decide (f)")
    f.save("lm_prompt")


def lm_stack(
    f: Fig,
    layers: tuple[tuple[str, str, str], ...],
    repeats: int,
    width: str,
    out: str,
    side: float,
) -> list[Node]:
    """Draw a language model's layers, bottom to top, with what each keeps. The
    steps' brackets stand at ``side``."""
    c = 266
    tokens = f.feat(c, 372, "tokens", w=76, h=32, fs=14)
    prev = f.feat(c, 316, "look up a vector per token", w=200, h=32, fs=14)
    f.wire(tokens, prev)
    f.tag(c + 9, 349, "tokens")
    f.tag(c + 9, 291, f"b, width {width}")
    f.tag(c + 9, 221, "b")
    f.tag(c + 9, 149, "b")
    drawn = [tokens]
    for y, (layer, carried, memory) in zip((246, 186), layers, strict=True):
        box = f.heavy(c, y, layer, w=206, h=36, fs=14.5)
        kept = f.blue_box(573, y, memory, w=190, h=32, fs=13.5)
        f.wire(prev, box)
        f.wire(box, kept, kind="b")
        f.tag(431, y - 8, carried, anchor="middle", blue=True)
        drawn.append(box)
        prev = box
    f.panel(c - 118, 156, 236, 120, dashed=True)
    f.note(
        c + 126, 158, f"\N{MULTIPLICATION SIGN} {repeats}", fs=16, anchor="start", op=1
    )
    head = f.feat(c, 116, out, h=32, fs=14)
    f.wire(prev, head)
    f.out_arrow(head, c, 78, "probabilities of the next token", fs=14)
    f.step(side, 100, 132, "decide (f)")
    f.step(side, 156, 276, "think (u)")
    f.step(side, 300, 332, "perceive (h)")
    return drawn


def qwen() -> None:
    """Draw Qwen's published architecture."""
    f = Fig(680, 406)
    f.title("Inside Qwen3.5-0.8B: 24 layers of two kinds")
    lm_stack(
        f,
        (
            ("3 linear-attention layers", "state", "a state of fixed size"),
            ("gated attention layer", "keys, values", "keys, values of all tokens"),
        ),
        6,
        "1,024",
        "output weights, softmax",
        134,
    )
    f.save("qwen")


def gemma() -> None:
    """Draw Gemma's published architecture."""
    f = Fig(680, 406, left=86)
    f.title("Inside Gemma 4 E2B: 35 layers of two kinds")
    tokens, *layers = lm_stack(
        f,
        (
            ("4 sliding-window layers", "keys, values", "keys, values of the last 512"),
            ("full-attention layer", "keys, values", "keys, values of all tokens"),
        ),
        7,
        "1,536",
        "output weights, 30 tanh(· / 30), softmax",
        0,
    )
    per_layer = f.feat(80, 316, "a vector per layer", w=132, h=32, fs=14)
    f.path(f"M {tokens.x - 40} {tokens.y} L {per_layer.x} {tokens.y} L 80 335")
    f.tag(153, tokens.y - 8, "tokens", anchor="middle")
    f.path(f"M 80 298 L 80 {layers[1].y} L {layers[1].x - 106} {layers[1].y}")
    f.path(f"M 80 {layers[0].y} L {layers[0].x - 106} {layers[0].y}")
    f.tag(89, 291, "vectors, width 256")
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

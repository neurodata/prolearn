"""Draw the home page's schematic and one diagram per learner, as SVG.

A plain circle is an input, whose wires need no label. A box holds the right-hand
side of the equation it computes, a heavy box is a collapsed named subgraph, and
a blue wire carries a retained state. Each wire out of a box is labeled with the
equation's left-hand side. A green bracket spans the boxes of one step of the
algorithm. Run from the repository's top:

    uv run python experiments/draw_architectures.py

It writes docs/algorithms/architectures/*.svg, which the docs commit, and a
test checks that they match this script. Every size in a label comes from
the code or a published config, as each figure's caption says. The ink is dark
on no background, and docs/_static/theme.css inverts it in dark mode. The text
is set in the result figures' fonts, embedded in each file.
"""

from __future__ import annotations

import math
import re
from itertools import pairwise
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont

from prolearn import _draw

HERE = Path(__file__).resolve().parents[1] / "docs" / "algorithms" / "architectures"
GREEN = "#1a9850"
BLUE = "#2c7fb8"
PICK = "argmax_{y} f(y | ·)"
LABEL = "y\N{COMBINING CIRCUMFLEX ACCENT}_{s}"


# ---------------------------------------------------------------- text

# The body font's own glyph for each symbol it lacks, and a curly apostrophe.
STAND_INS = str.maketrans(
    {
        "'": "\N{RIGHT SINGLE QUOTATION MARK}",
        "\N{PRIME}": "\N{MODIFIER LETTER PRIME}",
        "\N{BLACK STAR}": "\N{STAR OPERATOR}",
        "\N{MIDLINE HORIZONTAL ELLIPSIS}": "\N{MIDDLE DOT}" * 3,
    }
)
DOT_OPERATOR = "\N{CIRCLED DOT OPERATOR}"


def circled_dot() -> str:
    """The body font has no circled dot, so set a middle dot back over a circle."""
    font: Any = TTFont(_draw.BODY_FONT)
    glyphs, em = font.getBestCmap(), font["head"].unitsPerEm
    circle, dot = (
        font["hmtx"][glyphs[ord(c)]][0] / em
        for c in ("\N{WHITE CIRCLE}", "\N{MIDDLE DOT}")
    )
    back, on = (circle + dot) / 2, (circle - dot) / 2
    return (
        f'\N{WHITE CIRCLE}<tspan dx="-{back:.3f}em">\N{MIDDLE DOT}</tspan>'
        f'<tspan dx="{on:.3f}em">\N{ZERO WIDTH SPACE}</tspan>'
    )


CIRCLED_DOT = circled_dot()


def set_fonts(text: str) -> str:
    """Set a text element in the body font, or in the title font if it is bold.
    Monospace text keeps its own."""
    if "monospace" in text:
        return text
    bold = 'font-weight="bold"' in text
    family = _draw.TITLE_FAMILY if bold else _draw.BODY_FAMILY
    text = text.translate(STAND_INS).replace(DOT_OPERATOR, CIRCLED_DOT)
    return text.replace("<text ", f"<text style=\"font-family: '{family}'\" ", 1)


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
<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">
  <style>
    svg {{ color: #222; }}
  </style>
  <defs>
    <marker id="a" {marker} fill="currentColor" opacity="0.5"/></marker>
    <marker id="ag" {marker} fill="{GREEN}"/></marker>
    <marker id="ab" {marker} fill="{BLUE}"/></marker>
  </defs>
"""
        drawn = [
            set_fonts(part) if part.startswith("<text ") else part
            for part in self.back + self.front
        ]
        svg = head + "  " + "\n  ".join(drawn) + "\n</svg>\n"
        (HERE / f"{name}.svg").write_text(_draw.embed_fonts(svg))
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
    f = Fig(680, 424, top=66)
    c = 340
    f.title("Pro-MLP: two hidden layers, on the input and its step")
    v = f.feat(c, 292, "(std(x_{s}), φ(s))", w=220, h=32, fs=14)
    for cx, label, name in (
        (270, "x_{s}", "the query's input"),
        (410, "s", "the query's step"),
    ):
        source = f.source(cx, 364, label, r=19, fs=15)
        f.note(cx, 404, name, fs=13, op=0.8)
        f.path(f"M {cx} {source.y - 21} L {cx} 311")
    h1 = f.feat(c, 220, "ReLU(W_{1} z^{(0)} + c_{1})", w=176, h=32, fs=14)
    h2 = f.feat(c, 148, "ReLU(W_{2} z^{(1)} + c_{2})", w=176, h=32, fs=14)
    out = f.feat(c, 76, "argmax softmax(W_{3} z^{(2)} + c_{3})", w=244, h=32, fs=14)
    for a, b, name in ((v, h1, "z^{(0)}"), (h1, h2, "z^{(1)}"), (h2, out, "z^{(2)}")):
        f.wire(a, b)
        f.tag(c + 9, (a.y + b.y) / 2 + 5, name)
    f.out_arrow(out, c, 34, LABEL, fs=15)
    f.step(200, 60, 92, "decide (f)")
    f.step(200, 132, 308, "perceive (h)")
    f.save("mlp")


def dqn() -> None:
    """Draw the DQN diagram, from the cell to the action it takes."""
    f = Fig(680, 424, top=66)
    c = 340
    f.title("DQN: two hidden layers, from the cell to each action's value")
    source = f.source(c, 364, "x_{s}", r=19, fs=15)
    f.note(c, 404, "the agent's cell", fs=13, op=0.8)
    v = f.feat(c, 292, "one-hot(x_{s})", w=176, h=32, fs=14)
    f.wire(source, v)
    h1 = f.feat(c, 220, "ReLU(W_{1} z^{(0)} + c_{1})", w=176, h=32, fs=14)
    h2 = f.feat(c, 148, "ReLU(W_{2} z^{(1)} + c_{2})", w=176, h=32, fs=14)
    out = f.feat(c, 76, "argmax_{a} (W_{3} z^{(2)} + c_{3})", w=204, h=32, fs=14)
    for a, b, name in ((v, h1, "z^{(0)}"), (h1, h2, "z^{(1)}"), (h2, out, "z^{(2)}")):
        f.wire(a, b)
        f.tag(c + 9, (a.y + b.y) / 2 + 5, name)
    f.out_arrow(out, c, 34, "a_{s}", fs=15)
    f.step(220, 60, 92, "decide (f)")
    f.step(220, 132, 308, "perceive (h)")
    f.save("dqn")


def transformer() -> None:
    """Draw the Transformer, from samples to prediction, with attention as one box."""
    f = Fig(680, 496, top=-10, left=84)
    star = "\N{BLACK STAR}"
    f.title("Transformer: one token per sample, all made at once")
    y_in, y_tok, y_att, q = 364, 284, 198, 500
    minus = "\N{MINUS SIGN}"
    f.heavy(330, y_att, "attention block, run once, drawn below", w=620, h=44, fs=16)
    for cx, r, y, token in (
        (104, "t₀", "y_{t₀}", "token 1"),
        (296, "t", "y_{t}", "token N_{c}"),
        (q, "s", star, f"token N_{{c}} + s {minus} t"),
    ):
        x = f"x_{{{r}}}"
        inp = f.source(cx, y_in, f"{x}, {y}", r=24, fs=13)
        tok = f.feat(cx, y_tok, "", w=156, h=50)
        f.note(cx, y_tok - 5, f"RMSNorm(W_{{in}} std({x})", fs=14, op=1)
        f.note(cx, y_tok + 15, f"+ W_{{y}} e({y}))", fs=14, op=1)
        f.wire(inp, tok)
        f.path(f"M {cx} {y_tok - 27} L {cx} {y_att + 25}")
        f.note(cx + 9, 243, "z_{" + r + "}", fs=14, anchor="start", op=0.8)
        f.note(cx, 408, "step " + r, fs=13, op=0.8)
        f.note(cx, 428, token, fs=13, color=BLUE, op=1)
    for x in (200, 398, 598):
        for y in (y_tok, y_in):
            f.note(x, y + 6, "⋯", fs=20, op=0.8)
    for x1, x2, what in (
        (26, 374, "N_{c} context samples"),
        (392, 608, "T_{h} queries, no labels yet"),
    ):
        f.front.append(
            f'<path d="M {x1} 438 L {x1} 445 L {x2} 445 L {x2} 438" fill="none"'
            f' stroke="{BLUE}" stroke-width="1.6"/>'
        )
        f.note((x1 + x2) / 2, 464, what, fs=14, color=BLUE, op=1)
    f.note(
        322,
        486,
        "all N_{c} + T_{h} made at once, each on its own, with the same weights",
        13,
        op=0.8,
    )
    f.feat(
        500,
        130,
        "argmax softmax(15 tanh(W_{head} RMSNorm(z\N{PRIME}\N{PRIME}_{s}) / 15))",
        w=318,
        h=32,
        fs=13,
    )
    f.path(f"M {q} {y_att - 24} L {q} 149")
    f.note(q + 9, 167, "z\N{PRIME}\N{PRIME}_{s}", fs=14, anchor="start", op=0.8)
    f.path(f"M {q} 112 L {q} 88")
    f.note(q, 80, LABEL, fs=15, op=1)
    f.step(322, 114, 146, "decide (f)")
    f.step(8, 176, 220, "think (g)")
    f.step(8, 259, 309, "perceive (h)")
    f.save("transformer")


def transformer_block() -> None:
    """Draw the Transformer's attention block, for the query's token."""
    f = Fig(680, 496, left=70)
    f.title("The attention block, for the query's token")
    q, k, v = 148, 374, 556
    bar = "z\N{COMBINING MACRON}"
    y_a, y_norm, y_qkv, y_p, y_b, y_z = 430, 366, 300, 234, 168, 102
    a_s = f.source(q, y_a, "z_{s}", r=19, fs=15)
    a_r = f.source(k, y_a, "z_{r}", r=19, fs=15)
    f.note(q, 470, "the query's token", fs=13, op=0.8)
    f.note(k, 470, "each token, the context's and the query's", fs=13, op=0.8)
    norm_s = f.feat(q, y_norm, "RMSNorm(λ z_{s})", w=140, h=32, fs=14)
    norm_r = f.feat(k, y_norm, "RMSNorm(λ z_{r})", w=140, h=32, fs=14)
    f.wire(a_s, norm_s)
    f.wire(a_r, norm_r)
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
        "exp(q · k_{r} / √D_{z}) / Σ_{r\N{PRIME}} exp(q · k_{r\N{PRIME}} / √D_{z})",
        w=330,
        h=32,
        fs=14,
    )
    f.path(f"M {q} {y_qkv - 18} L {q} {y_p + 19}")
    f.path(f"M {k} {y_qkv - 18} L {k} {y_p + 19}")
    f.tag(q + 9, 272, "q")
    f.tag(k + 9, 272, "k_{r}")
    f.tag(v + 9, 272, "v_{r}")
    f.tag(k + 9, 207, "\N{GREEK SMALL LETTER ALPHA}_{r}")
    f.tag(k + 9, 140, "z\N{PRIME}_{s}")
    b = f.heavy(
        k,
        y_b,
        "λ z_{s} + W_{O} Σ_{r} \N{GREEK SMALL LETTER ALPHA}_{r} v_{r}",
        w=200,
        h=36,
        fs=15,
    )
    f.path(f"M {k} {y_p - 18} L {k} {y_b + 21}")
    f.path(f"M {v} {y_qkv - 18} L {v} {y_b} L {k + 105} {y_b}")
    f.path(f"M {q - 22} {y_a} L 22 {y_a} L 22 {y_b} L {k - 105} {y_b}")
    z = f.feat(
        k,
        y_z,
        "z\N{PRIME}_{s} + W_{2} ReLU(W_{1} RMSNorm(z\N{PRIME}_{s}))^{2}",
        w=280,
        h=32,
        fs=14,
    )
    f.wire(b, z)
    f.out_arrow(z, k, 64, "z\N{PRIME}\N{PRIME}_{s}, to the head", fs=14)
    f.step(6, 86, 382, "think (g)")
    f.save("transformer_block")


def gru() -> None:
    """Draw the GRU diagram, with each step's GRU as one box."""
    f = Fig(680, 446, top=-20, left=84)
    f.title("GRU: one run per context sample, then one per step ahead")
    y_gru, y_in = 228, 306
    cells: list[Node] = []
    minus = "\N{MINUS SIGN}"
    for cx, r, seen, run in (
        (90, "t₀", True, "run 1"),
        (257, "t", True, "run N_{c}"),
        (424, "s", False, f"run N_{{c}} + s {minus} t"),
        (591, "t + T_{h}", False, "run N_{c} + T_{h}"),
    ):
        label = f"std(x_{{{r}}}), e(y_{{{r}}})" if seen else "0"
        inp = f.feat(cx, y_in, label, w=132 if seen else 44, h=32, fs=14)
        cell = f.heavy(cx, y_gru, "GRU", w=104, h=44, fs=17)
        f.wire(inp, cell)
        if r != "t + T_{h}":
            f.note(cx + 9, 274, "v_{" + r + "}", fs=14, anchor="start", op=0.8)
        f.note(cx, 346, "step " + r, fs=13, op=0.8)
        f.note(cx, 366, run, fs=13, color=BLUE, op=1)
        cells.append(cell)
    for a, b in pairwise(cells):
        f.wire(a, b, kind="b")
    # The last input's index has a subscript of its own, which rich cannot nest.
    f.front.append(
        '<text x="600" y="274" font-size="14" fill="currentColor" fill-opacity="0.8">'
        'v<tspan font-size="10.1" dy="4.5">t+T</tspan>'
        '<tspan font-size="7.5" dy="2.5">h</tspan></text>'
    )
    for mid, label in (
        (173, "z_{t₀} ⋯"),
        (340, "z_{t} ⋯"),
        (507, "z_{s} ⋯"),
    ):
        f.tag(mid, y_gru - 10, label, anchor="middle", blue=True)
    for x1, x2, runs, why in (
        (24, 323, "N_{c} runs", "one per context sample, oldest first"),
        (358, 657, "T_{h} runs", "one per step ahead, on empty inputs"),
    ):
        f.front.append(
            f'<path d="M {x1} 378 L {x1} 385 L {x2} 385 L {x2} 378" fill="none"'
            f' stroke="{BLUE}" stroke-width="1.6"/>'
        )
        f.note((x1 + x2) / 2, 404, runs, fs=15, color=BLUE, op=1)
        f.note((x1 + x2) / 2, 423, why, fs=13, op=0.8)
    q, top = 488, "z\N{COMBINING MACRON}_{s}"
    x = f.source(262, 142, "x_{s}", r=19, fs=15)
    f.note(262, 112, "the query's input", fs=13, op=0.8)
    inner = "ReLU(W_{1} (" + top + ", std(x_{s})) + c_{1})"
    out = f.feat(
        q, 142, "argmax softmax(W_{2} " + inner + " + c_{2})", w=352, h=32, fs=14
    )
    f.wire(x, out)
    f.path("M 424 204 L 424 161")
    read = top + ", the top layer of z_{s}"
    f.note(433, 188, read, fs=13, anchor="start", color=BLUE, op=1)
    f.out_arrow(out, q, 100, LABEL, fs=15)
    f.step(206, 126, 158, "decide (f)")
    f.step(8, 206, 250, "think (g)")
    f.step(8, 290, 322, "perceive (h)")
    f.save("gru")


def gru_layer() -> None:
    """Draw what one layer of the GRU computes at one step."""
    f = Fig(680, 372, left=56)
    old, cand, dot = "z", "z\N{COMBINING TILDE}", "\N{CIRCLED DOT OPERATOR}"
    new, reset = "z\N{PRIME}", "\N{GREEK SMALL LETTER ALPHA}"
    sigma = "\N{GREEK SMALL LETTER SIGMA}"
    f.title("Inside the GRU: one layer, at one step")
    y_in, y_gate, y_cand, y_new = 316, 236, 168, 100
    f.source(340, y_in, "v, z", r=22, fs=14)
    f.note(340, 356, "the layer's input and its old state", fs=13, op=0.8)
    for cx, gate in ((142, reset), (540, "β")):
        label = f"{sigma}(W_{{{gate}}} (v, z) + c_{{{gate}}})"
        f.feat(cx, y_gate, label, w=160, h=32, fs=14)
    f.feat(
        186,
        y_cand,
        f"tanh(W_{{v}} v + c_{{v}} + {reset} {dot} (W_{{z}} z + c_{{z}}))",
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
    f.path(f"M 317 {y_in - 7} L 142 {y_gate + 19}")
    f.path(f"M 364 {y_in - 7} L 540 {y_gate + 19}")
    f.path(f"M 324 {y_in - 18} L 324 {y_cand + 19}")
    f.path(f"M 352 {y_in - 21} L 352 {y_new + 21}")
    f.path(f"M 142 {y_gate - 18} L 142 {y_cand + 19}")
    f.path(f"M 270 {y_cand - 18} L 270 {y_new + 21}")
    f.path(f"M 540 {y_gate - 18} L 540 {y_new} L 445 {y_new}")
    f.note(128, 274, "reset gate", fs=13, anchor="end", op=0.8)
    f.note(554, 274, "update gate", fs=13, anchor="start", op=0.8)
    f.tag(151, 207, reset)
    f.tag(279, 139, cand)
    f.tag(549, 168, "β")
    f.out_arrow(mix, 340, 62, new + ", the layer's new state", fs=14)
    f.step(26, 82, 252, "think (g)")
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
        top = "z\N{COMBINING MACRON}_{" + r + "}"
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
        (173, "z_{t}"),
        (340, "z_{t+1}"),
        (507, "⋯ z_{s" + minus + "1}"),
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
    picked = f.decide(clip, 591, "f(1 | z\N{COMBINING MACRON}_{s})")
    f.note(90, 400, "the last known step", fs=13, op=0.8)
    f.note(424, 400, "the forecast", fs=13, op=0.8)
    f.step(22, picked, 188, "decide (f)")
    f.step(22, 228, 272, "think (g)")
    f.step(22, 314, 346, "perceive (h)")
    f.save("deepar")


def lstm_layer() -> None:
    """Draw what one layer of the LSTM computes at one step."""
    f = Fig(680, 460, left=56)
    alpha, gamma = "\N{GREEK SMALL LETTER ALPHA}", "\N{GREEK SMALL LETTER GAMMA}"
    sigma, dot = "\N{GREEK SMALL LETTER SIGMA}", "\N{CIRCLED DOT OPERATOR}"
    bar, cand = "z\N{COMBINING MACRON}", "m\N{COMBINING TILDE}"
    new = "m\N{PRIME}"
    f.title("Inside the LSTM: one layer, at one step")
    y_in, y_gate, y_mem, y_out = 404, 318, 206, 118
    columns = (
        (98, alpha, sigma, "forget gate"),
        (260, "β", sigma, "write gate"),
        (422, cand, "tanh", "candidate"),
        (584, gamma, sigma, "output gate"),
    )
    f.source(341, y_in, f"v, {bar}", r=22, fs=14)
    f.note(341, 444, "the layer's input and its last output", fs=13, op=0.8)
    for cx, name, squash, role in columns:
        sub = "m" if name == cand else name
        label = f"{squash}(W_{{{sub}}} (v, {bar}) + c_{{{sub}}})"
        f.feat(cx, y_gate, label, w=152, h=32, fs=13)
        side = -1 if cx < 341 else 1
        anchor = "end" if side < 0 else "start"
        f.note(cx + 8 * side, 291, role, fs=13, op=0.8, anchor=anchor)
        f.path(f"M {341 + (cx - 341) * 0.085:.0f} 383 L {cx} {y_gate + 19}")
    mix = f"{alpha} {dot} m + β {dot} {cand}"
    f.heavy(260, y_mem, mix, w=190, h=36, fs=15)
    out = f.heavy(422, y_out, f"{gamma} {dot} tanh({new})", w=160, h=36, fs=15)
    f.blue_box(341, 258, "m, the old memory", w=140, h=28, fs=13)
    f.path(f"M 310 242 L 296 {y_mem + 21}", kind="b")
    f.path(f"M 98 {y_gate - 18} L 98 {y_mem} L 162 {y_mem}")
    f.path(f"M 260 {y_gate - 18} L 260 {y_mem + 21}")
    f.path(f"M 422 {y_gate - 18} L 422 {y_mem} L 358 {y_mem}")
    f.path(f"M 584 {y_gate - 18} L 584 {y_out} L 505 {y_out}")
    f.path(f"M 260 {y_mem - 20} L 260 {y_out} L 339 {y_out}", kind="b")
    f.tag(107, 250, alpha)
    f.tag(251, 270, "β", anchor="end")
    f.tag(431, 250, cand)
    f.tag(593, 220, gamma)
    f.tag(251, 160, new + ", the new memory", anchor="end", blue=True)
    f.out_arrow(out, 422, 74, bar + "\N{PRIME}, the layer's new output", fs=14)
    f.step(8, 98, 336, "think (g)")
    f.save("lstm_layer")


def chronos2() -> None:
    """Draw what prolearn does with Chronos-2."""
    f = Fig(736, 220)
    f.title("Chronos-2 forecasts the labels, and prolearn reads its median")
    f.source(64, 86, "y_{1:t}", r=24, fs=14)
    f.source(64, 160, "x", r=26, fs=13)
    f.note(20, 126, "the labels so far", fs=13, anchor="start", op=0.8)
    f.note(20, 203, "known through step t + T_{h}", fs=13, anchor="start", op=0.8)
    f.heavy(230, 122, "Chronos-2", w=116, h=108, fs=17)
    f.path("M 90 86 L 169 86")
    f.path("M 92 160 L 169 160")
    read = f.feat(410, 122, "min(1, max(0, q_{0.5}))", w=158, h=32, fs=14)
    pick = f.feat(614, 122, PICK, w=118, h=32, fs=14)
    f.wire(read, pick)
    f.path("M 290 122 L 331 122")
    f.tag(311, 112, "q_{0.5}", anchor="middle")
    f.out_arrow(pick, 696, 122, LABEL, fs=15)
    f.tag(522, 112, "f(1 | q_{0.5})", anchor="middle")
    f.step_over(172, 288, 58, "perceive (h), think (g)")
    f.step_over(331, 673, 94, "decide (f)")
    f.save("chronos2")


def chronos2_model() -> None:
    """Draw Chronos-2's published architecture, with what each box computes."""
    f = Fig(704, 660, left=70)
    times, minus = "\N{MULTIPLICATION SIGN}", "\N{MINUS SIGN}"
    mu, sigma = "\N{GREEK SMALL LETTER MU}", "\N{GREEK SMALL LETTER SIGMA}"
    f.title("Inside Chronos-2, for patch r of each series")
    left, right = 180, 500
    parts = (
        (326, "time attention: read every patch of the same series"),
        (262, "group attention: read patch r of both series"),
        (198, "feedforward: each patch on its own"),
    )
    blocks = [f.heavy(340, y, part, w=584, h=38, fs=15) for y, part in parts]
    f.panel(38, 168, 604, 188, dashed=True)
    f.note(650, 182, f"{times} 12", fs=16, anchor="start", op=1)
    for i, cx, series, value, name in (
        (1, left, "y_{1:t}", "y_{s}", "the label series"),
        (2, right, "x", "x_{s}", "the input series, through step t + T_{h}"),
    ):
        scale = f"arcsinh(({value} {minus} {mu}_{{{i}}}) / {sigma}_{{{i}}})"
        boxes = [
            f.source(cx, 596, series, r=26, fs=13),
            f.feat(cx, 534, scale, w=180, h=32, fs=14),
            f.feat(cx, 472, "16 steps of (time, value, known)", w=240, h=32, fs=14),
            f.feat(cx, 410, "W_{2} ReLU(W_{1} u) + W_{3} u", w=200, h=32, fs=14),
        ]
        carried = ("", "scaled values", f"u_{{{i},r}}, 48 numbers")
        for (a, b), what in zip(pairwise(boxes), carried, strict=True):
            f.wire(a, b)
            if what:
                f.tag(cx + 9, (a.y + b.y) / 2 + 5, what)
        f.path(f"M {cx} 392 L {cx} 348")
        f.tag(cx + 9, 377, f"z_{{{i},r}}, 768 numbers")
        for (a, b), mark in zip(
            pairwise(blocks), ("\N{PRIME}", "\N{PRIME}\N{PRIME}"), strict=True
        ):
            f.path(f"M {cx} {a.y - 20} L {cx} {b.y + 22}")
            f.tag(cx + 9, (a.y + b.y) / 2 + 5, f"z{mark}_{{{i},r}}")
        f.note(cx, 640, name, fs=13, op=0.8)
    undo = f"{mu}_{{1}} + {sigma}_{{1}} sinh(V_{{2}} ReLU(V_{{1}} z) + V_{{3}} z)"
    head = f.feat(left, 116, undo, w=250, h=32, fs=14)
    f.path(f"M {left} 178 L {left} 135")
    f.tag(left + 9, 157, "z_{1,r}, if patch r is in the future")
    f.out_arrow(head, left, 78, "21 quantiles for each of 16 future steps", fs=14)
    f.step(18, 100, 132, "decide (f)")
    f.step(18, 168, 356, "think (g)")
    f.step(18, 394, 550, "perceive (h)")
    f.save("chronos2_model")


def chronos2_attention() -> None:
    """Draw which patches each of Chronos-2's attentions reads."""
    f = Fig(680, 226)
    f.title("What one patch of the labels reads")
    cell, rows = 38, ((104, "labels"), (148, "input"))
    for left, name in ((76, "time attention"), (412, "group attention")):
        f.note(left + 3 * cell, 72, name, fs=15, op=1)
        for y, series in rows:
            if left == 76:
                f.note(left - 12, y + 5, series, fs=13, anchor="end", op=0.8)
            for col in range(6):
                label = series == "labels"
                asks = label and col == 4
                reads = label if name == "time attention" else col == 4
                shade = 0.5 if asks else 0.18 if reads else 0
                f.back.append(
                    f'<rect x="{left + col * cell}" y="{y - 17}" width="{cell - 4}"'
                    ' height="34" rx="4" fill="currentColor"'
                    f' fill-opacity="{shade}" stroke="currentColor"'
                    f' stroke-width="{2.4 if asks else 1.2}"/>'
                )
                mark = ("?" if col > 3 else "y") if label else "x"
                f.note(left + col * cell + 17, y + 5, mark, fs=14, op=1)
        f.note(left + 2 * cell, 186, "past", fs=13, op=0.8)
        f.note(left + 5 * cell, 186, "future", fs=13, op=0.8)
    f.note(340, 214, "bold outline: the patch that asks, shaded: what it reads", fs=13)
    f.save("chronos2_attention")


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
    f.step_over(240, 396, 112, "think (g)")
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
    tokens = f.source(c, 384, "tokens", r=28, fs=14)
    prev = f.feat(c, 316, "look up a vector per token", w=200, h=32, fs=14)
    f.wire(tokens, prev)
    f.tag(c + 9, 291, f"z, width {width}")
    f.tag(c + 9, 221, "z")
    f.tag(c + 9, 149, "z")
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
    f.step(side, 156, 276, "think (g)")
    f.step(side, 300, 332, "perceive (h)")
    return drawn


def lm_layer() -> None:
    """Draw the two parts of one language model layer, for one token."""
    f = Fig(680, 470, left=0)
    prime, dot = "\N{PRIME}", "\N{CIRCLED DOT OPERATOR}"
    f.title("Inside one layer, for token r")
    c, skip = 300, 130
    rows = (428, 368, 306, 246, 186, 128)
    z = f.source(c, rows[0], "z_{r}", r=19, fs=15)
    norm = f.feat(c, rows[1], "RMSNorm(z_{r})", w=150, h=32, fs=14)
    read = f.heavy(c, rows[2], "attention, one of four kinds", w=236, h=38, fs=15)
    add = f.feat(c, rows[3], "z_{r} + what it read", w=170, h=32, fs=14)
    norm2 = f.feat(c, rows[4], f"RMSNorm(z{prime}_{{r}})", w=150, h=32, fs=14)
    inner = f"z{prime}_{{r}} + W_{{3}} (a(W_{{1}} u_{{r}}) {dot} W_{{2}} u_{{r}})"
    last = f.heavy(c, rows[5], inner, w=250, h=38, fs=15)
    for a, b in pairwise((z, norm, read, add, norm2, last)):
        f.wire(a, b)
    f.path(
        f"M {c - 22} {rows[0]} L {skip} {rows[0]} L {skip} {rows[3]} L 212 {rows[3]}"
    )
    f.path(f"M {c} 217 L {skip} 217 L {skip} {rows[5]} L 172 {rows[5]}")
    f.tag(c + 9, 214, f"z{prime}_{{r}}")
    f.tag(c + 9, 161, "u_{r}")
    f.tag(c + 9, 340, "z\N{COMBINING MACRON}_{r}")
    kept = f.blue_box(570, rows[2], "what it kept of tokens 1 to r", w=204, h=32, fs=13)
    f.wire(kept, read, kind="b")
    f.note(570, 340, "the only place tokens meet", fs=13, op=0.8)
    f.note(438, rows[5] + 5, "feedforward, on token r alone", fs=13, anchor="start")
    f.out_arrow(last, c, 84, f"z{prime}{prime}_{{r}}, to the next layer", fs=14)
    f.save("lm_layer")


def qwen() -> None:
    """Draw Qwen's published architecture."""
    f = Fig(680, 424)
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
    f = Fig(680, 424, left=86)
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
    f.wire(tokens, per_layer)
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
        "lstm_layer",
        "chronos2",
        "chronos2_model",
        "chronos2_attention",
        "lm_prompt",
        "lm_layer",
        "qwen",
        "gemma",
        "dqn",
    ]
    for n in names:
        globals()[n]()

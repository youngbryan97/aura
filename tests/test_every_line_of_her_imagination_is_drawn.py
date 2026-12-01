"""Each link drawn in her imagination's picture has a line that is painted, at whatever angle it lies.

Bryan, 30 November 2026: "it only ever makes one connection in that upper right quadrant". Two were there. They shared
one gradient, fitted to the box round each line. SVG does not paint that where the box has no width or no height. With
four things in the picture the third is straight below the first, so the second link was an arrowhead and its label with
no line. These run the drawing the page ships, through node.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

AURA_JS = Path(__file__).resolve().parents[1] / "interface" / "static" / "aura.js"
AURA_CSS = AURA_JS.with_suffix(".css")

pytestmark = [pytest.mark.unit, pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the page's drawing")]


def _drawn(things: list[str], links: list[tuple[str, str]]) -> str:
    script = """
    const src = require('fs').readFileSync(process.argv[1], 'utf8');
    const start = src.indexOf('    function renderCanvas(canvas, links)');
    const end = src.indexOf('\\n    }\\n', start) + 6;
    const svg = { innerHTML: '' };
    const draw = new Function('$', 'setText', 'escHtml', src.slice(start, end) + '\\nreturn renderCanvas;')(
        () => svg, () => {}, (text) => String(text));
    const [things, links] = JSON.parse(process.argv[2]);
    draw({ objects: things.map((id, i) => ({ id, role: i ? 'support' : 'focus' })),
           relations: links.map(([source, target]) => ({ source, target, relation: 'leads to' })) }, []);
    console.log(svg.innerHTML);
    """
    return subprocess.run(["node", "-e", script, str(AURA_JS), json.dumps([things, links])],
                          capture_output=True, text=True, timeout=60, check=True).stdout


def _painted(drawn: str) -> list[tuple[float, float]]:
    """How far across and how far down each line goes, where the gradient it is painted with runs along the line."""
    shades = {name: (how, [float(at) for at in ends]) for name, how, *ends in re.findall(
        r'<linearGradient id="([^"]+)" gradientUnits="([^"]+)" x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)">', drawn)}
    lines = []
    for path, shade in re.findall(r'<path d="([^"]+)" class="imagine-edge" style="stroke:url\(#([^)]+)\)"', drawn):
        at = [float(one) for one in re.findall(r"-?\d+\.\d+", path)]
        how, ends = shades[shade]
        assert how == "userSpaceOnUse" and ends == [at[0], at[1], at[4], at[5]]
        lines.append((at[4] - at[0], at[5] - at[1]))
    return lines


def test_a_line_straight_up_or_across_is_painted_as_any_other_is() -> None:
    things = ["lamp", "rope", "boat", "tide"]
    links = [(a, b) for a in things for b in things if a != b]
    drawn = _drawn(things, links)
    lines = _painted(drawn)
    assert len(lines) == drawn.count('class="imagine-edge"') == len(links)
    assert any(across == 0.0 and down for across, down in lines), "one goes straight up or down"
    assert any(down == 0.0 and across for across, down in lines), "one goes straight across"
    assert all(abs(across) + abs(down) > 1.0 for across, down in lines)


def test_no_two_lines_share_a_gradient_and_the_stylesheet_gives_them_none() -> None:
    drawn = _drawn(["lamp", "rope", "boat"], [("lamp", "rope"), ("boat", "lamp")])
    shades = re.findall(r'<linearGradient id="([^"]+)"', drawn)
    assert len(shades) == len(set(shades)) == 2
    for rule in re.findall(r"(?m)^\.imagine-edge \{([^}]*)\}", AURA_CSS.read_text(encoding="utf-8")):
        assert "url(" not in rule


def test_a_thing_with_no_link_has_none_drawn() -> None:
    drawn = _drawn(["lamp", "rope", "boat"], [("lamp", "rope"), ("lamp", "nothing there")])
    assert len(_painted(drawn)) == drawn.count('class="imagine-edge"') == 1

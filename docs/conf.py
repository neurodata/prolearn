"""Sphinx configuration for the prolearn documentation."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from sphinx.application import Sphinx

import prolearn

sys.path.insert(0, str(Path(__file__).parent))

project = "prolearn"
author = "The prolearn developers"
copyright = "2026, The prolearn developers"
release = prolearn.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "numpydoc",
    "myst_parser",
    "sphinx_gallery.gen_gallery",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "mathjax", "auto_examples/*.ipynb", "auto_examples/*.py"]

myst_enable_extensions = ["dollarmath", "amsmath"]
# MathJax 4 breaks long inline formulas across lines. Keep each on one line.
mathjax4_config = {"output": {"linebreaks": {"inline": False}}}

autosummary_generate = True
templates_path = ["_templates"]
autodoc_default_options = {"members": True}
numpydoc_show_class_members = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

sphinx_gallery_conf: dict[str, object] = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "doc_module": ("prolearn",),
    "backreferences_dir": "generated/backreferences",
    "reference_url": {"prolearn": None},
    "filename_pattern": r"/plot_",
    "image_scrapers": ("svg_scraper.svg_scraper",),
}

html_theme = "pydata_sphinx_theme"
html_title = "prolearn"
html_static_path = ["_static"]
# experiments/draw_pages.py lists each page's figures, arms and seeds in
# pages.json. The site serves it at its root, so a dashboard can tell what is
# published. A build that drew no figures has none to serve.
_pages = Path(__file__).parent / "experiments" / "figures" / "pages.json"
html_extra_path = [str(_pages)] if _pages.exists() else []
# Fonts and colours are shared with neurodata.io and jovo.me: the first file is
# neurodata/neurodata.io's source/css/theme.css, served from jsDelivr and pinned to
# the commit that last changed it (also pinned in _templates/layout.html).
html_css_files = [
    "https://cdn.jsdelivr.net/gh/neurodata/neurodata.io@b48b5bd640da1e64f7c27638ff1d6b7204569722/source/css/theme.css",
    "theme.css",
    "notation.css",
]
html_favicon = "_static/favicon.ico"
# The examples sit under no section of the top bar, so they have no section
# sidebar to show.
html_sidebars: dict[str, list[str]] = {"auto_examples/**": []}
html_theme_options = {
    "github_url": "https://github.com/neurodata/prolearn",
    "navigation_with_keys": False,
    # Dark only, like neurodata.io and jovo.me: no light/dark switcher.
    "navbar_end": ["navbar-icon-links"],
    "footer_center": ["nd-family"],
}
html_context = {"default_mode": "dark"}


# Math is typeset at build time by MathJax in Node (mathjax/prerender.mjs), so
# readers' browsers download no MathJax and the page does not shift as equations
# appear. Without Node the step is skipped and the browser typesets the math, as
# before. A page whose math fails to typeset keeps the script, with a warning.
def _prerender_math(app: Sphinx, exception: Exception | None) -> None:
    if exception or app.builder.format != "html":
        return
    from sphinx.util import logging

    log = logging.getLogger(__name__)
    here = Path(__file__).parent / "mathjax"
    node, npm = shutil.which("node"), shutil.which("npm")
    if not node or not npm:
        log.warning("Node not found: the browser will typeset the math")
        return
    if not (here / "node_modules").exists():
        subprocess.run(
            [npm, "ci", "--no-audit", "--no-fund", "--silent"], cwd=here, check=True
        )
    env = {**os.environ, "MATHJAX_CONFIG": json.dumps(app.config.mathjax4_config or {})}
    done = subprocess.run(
        [node, str(here / "prerender.mjs"), str(app.outdir)],
        env=env,
        capture_output=True,
        text=True,
    )
    log.info(done.stdout.strip())
    if done.returncode:
        log.warning("math prerender: %s", done.stderr.strip())


def setup(app: Sphinx) -> None:
    """Register the build-time math step."""
    app.connect("build-finished", _prerender_math)

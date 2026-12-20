"""Sphinx configuration for the prolearn documentation."""

import sys
from pathlib import Path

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
exclude_patterns = ["_build", "auto_examples/*.ipynb", "auto_examples/*.py"]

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
# neurodata/neurodata.io's source/css/theme.css, served from jsDelivr.
html_css_files = [
    "https://cdn.jsdelivr.net/gh/neurodata/neurodata.io@deploy/source/css/theme.css",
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

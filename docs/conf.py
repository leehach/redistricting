# Configuration file for the Sphinx documentation builder.
#
# Build the HTML docs from this folder with:
#
#     make html
#
# The pages are written to docs/_build/html; open index.html in a browser.
# For the full list of settings see
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import re
import sys
from pathlib import Path

# -- Path setup --------------------------------------------------------------
# autodoc imports the package to read its docstrings, so the repo root (the
# folder that holds redistricting/) has to be importable.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Some modules import their neighbors by bare name, the way they are run as
# scripts: the step scripts (``import step1_plan_assignments``) and the metrics
# GUI (``from registry import``, ``from pa_redistricting... import``). Put those
# folders on the path too, so autodoc can import them.
sys.path.insert(0, str(ROOT / "redistricting"))
sys.path.insert(0, str(ROOT / "redistricting" / "metrics_gui"))
sys.path.insert(0, str(ROOT / "redistricting" / "pa_redistricting_partisan_metrics"))

# -- Project information -----------------------------------------------------

project = "redistricting"
copyright = "2026, redistricting contributors"
author = "redistricting contributors"

# The version comes from pyproject.toml, so the docs always name the release
# they were built from. It shows under the title in the sidebar and in the
# browser tab.
# (A regular expression rather than tomllib, which needs Python 3.11, while
# the project supports 3.10.)
_pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
release = re.search(r'^version\s*=\s*"([^"]+)"', _pyproject, re.MULTILINE).group(1)
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",      # pull documentation from docstrings
    "sphinx.ext.napoleon",     # read NumPy-style docstrings
    "sphinx.ext.mathjax",      # the .. math:: blocks in the metric docstrings
    "sphinx.ext.viewcode",     # "[source]" links next to each function
    "myst_parser",             # Markdown pages: the user guide shows README.md
]

# Give README headings link targets, as GitHub does
myst_heading_anchors = 3

# NumPy-style docstrings only, as in the course docs workshop
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# The API pages (modules.rst, redistricting*.rst) are written by sphinx-apidoc;
# see writing_docs.rst for the command. List functions in source order.
autodoc_member_order = "bysource"

# Show ``score()`` rather than ``redistricting.DEA.dea.score()``; the page
# heading already names the module.
add_module_names = False
toc_object_entries_show_parents = "hide"

# The module index groups modules under their names without this prefix
modindex_common_prefix = ["redistricting."]

# The README has ``csv`` code blocks, which Pygments has no colors for. They
# still show, as plain text.
suppress_warnings = ["misc.highlighting_failure"]

# Libraries that the documented modules import but the docs do not need.
# Mocking them lets the docs build in an environment without Qt, the DEA
# solvers or the spatial statistics library.
autodoc_mock_imports = ["PyQt5", "pyqtgraph", "pyomo", "dash", "plotly", "esda"]

# _templates/layout.html adds the version under the sidebar title
templates_path = ["_templates"]
# plans/ holds planning notes, not documentation pages
exclude_patterns = ["_build", "plans", "Thumbs.db", ".DS_Store"]

language = "en"

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_title = f"{project} {release} documentation"

html_theme_options = {
    "style_nav_header_background": "#9D2235",  # Temple cherry
    "collapse_navigation": False,  # keep other sections open in the sidebar
    "navigation_depth": 3,
    "sticky_navigation": True,
}

# "Edit on GitHub" links in place of "View page source"
html_context = {
    "display_github": True,
    "github_user": "leehach",
    "github_repo": "redistricting",
    "github_version": "dev",
    "conf_py_path": "/docs/",
}

# _static/custom.css lets table text wrap instead of scrolling sideways
html_static_path = ["_static"]
html_css_files = ["custom.css"]

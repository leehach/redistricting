# Configuration file for the Sphinx documentation builder.
#
# Build the HTML docs from this folder with:
#
#     make html
#
# The pages are written to docs/_build/html; open index.html in a browser.
# For the full list of settings see
# https://www.sphinx-doc.org/en/master/usage/configuration.html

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
release = "0.0.1"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",      # pull documentation from docstrings
    "sphinx.ext.napoleon",     # read NumPy-style docstrings
    "sphinx.ext.mathjax",      # the .. math:: blocks in the metric docstrings
    "sphinx.ext.viewcode",     # "[source]" links next to each function
]

# NumPy-style docstrings only, as in the course docs workshop
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# The API pages (modules.rst, redistricting*.rst) are written by sphinx-apidoc;
# see writing_docs.rst for the command. List functions in source order.
autodoc_member_order = "bysource"

# Libraries that the documented modules import but the docs do not need.
# Mocking them lets the docs build in an environment without Qt, the DEA
# solvers or the spatial statistics library.
autodoc_mock_imports = ["PyQt5", "pyqtgraph", "pyomo", "dash", "plotly", "esda"]

templates_path = []
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

language = "en"

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = []

"""Sphinx configuration for ordecomp documentation."""
import os
import sys

# make the package importable for autodoc (src/ layout)
sys.path.insert(0, os.path.abspath("../src"))

project = "ordecomp"
author = "Garrett A. Meek"
copyright = "2026, Garrett A. Meek"
release = "0.17.0"
version = "0.17.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

# heavy scientific deps are mocked so the docs build without installing them
autodoc_mock_imports = [
    "numpy", "pandas", "scipy", "sklearn", "rdkit", "joblib",
    "matplotlib", "interpret",
]
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

# dollarmath/amsmath: $...$ and $$...$$ equations, written as in the article
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]
# generate anchors for headings so pages can link to #section-slugs
myst_heading_anchors = 3
# no numbered figures in the docs
numfig = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

html_theme = "furo"
html_title = "ordecomp"
html_static_path = ["_static"]
# Sidebar logo, switching with the light/dark theme. docs/images/make_logo.py writes
# these 480 px copies, the 1254 px README versions and the favicon in one run.
html_theme_options = {
    "light_logo": "logo_light.png",
    "dark_logo": "logo_dark.png",
    "sidebar_hide_name": True,  # the logo already carries the name
}
html_favicon = "_static/favicon.ico"
html_css_files = ["custom.css"]
html_js_files = [
    ("https://cloud.umami.is/script.js", {"defer": "defer", "data-website-id": "4f99047e-7bf9-4fa1-9220-b3b83a70077f"}),
]
# templates_path = ["_templates"]  # no _templates/ dir in this repo
# _generated holds table fragments the pages include (written by check_numbers.py), and
# record/ holds the manifest of the run of record with its README: neither is a page.
exclude_patterns = ["_build", "_generated", "record"]

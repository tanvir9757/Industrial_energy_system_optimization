# -- Path setup --------------------------------------------------------------

import os
import sys

# Make project importable (repo root)
sys.path.insert(0, os.path.abspath(".."))


# -- Project information -----------------------------------------------------

project = "ETA Components"
copyright = (
    "Technical University of Darmstadt, Institute for Production Management, "
    "Technology and Machine Tools (PTW)."
)

# Ideally import version dynamically, but keep static for now
release = "0.1"


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "myst_parser",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

autosummary_generate = True

# MyST configuration
myst_heading_anchors = 2

# Suppress selected warnings
suppress_warnings = [
    "autodoc.mocked_object",
    "myst.header",
]

# If heavy/optional dependencies ever cause CI issues, mock them here:
autodoc_mock_imports = [
    # Example:
    # "highspy",
]

# Napoleon (Google-style docstrings)
napoleon_google_docstring = True
napoleon_numpy_docstring = False

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]


# -- Intersphinx -------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}


# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

# Prevent copy button from copying prompts like >>> or $
copybutton_exclude = ".linenos, .gp"

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import shutil

project = "fird"
copyright = "2025, Oscar Gustafsson"
author = "Oscar Gustafsson"
pygments_style = "sphinx"
# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.intersphinx",
    "numpydoc",  # Needs to be loaded *after* autodoc.
    "sphinx_copybutton",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autodoc_docstring_signature = True
# nitpicky = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "mplsignal": ("https://mplsignal.readthedocs.io/en/stable/", None),
}
numpydoc_show_class_members = False
numpydoc_validation_checks = {
    "all",
    "ES01",
    "SA01",
    "EX01",
    "RT01",
    "GL08",
    "SA04",
    "RT03",
}
inheritance_node_attrs = {"fontsize": 16}

graphviz_dot = shutil.which("dot")
# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output
html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["extra.css"]

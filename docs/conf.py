# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import shutil

from sphinx.application import Sphinx

project = "fird"
copyright = "2025, Oscar Gustafsson"  # noqa: A001
author = "Oscar Gustafsson"
pygments_style = "sphinx"
# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.intersphinx",
    "sphinx_gallery.gen_gallery",
    "numpydoc",  # Needs to be loaded *after* autodoc.
    "sphinx_copybutton",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autodoc_docstring_signature = True
# NumPy-style parameter sections provide the linked public types. Suppress
# duplicate signature annotations that can expose NumPy's private aliases.
autodoc_typehints = "none"
# nitpicky = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "mplsignal": ("https://mplsignal.readthedocs.io/en/stable/", None),
    "pyomo": ("https://pyomo.readthedocs.io/en/stable/", None),
    "apytypes": ("https://apytypes.github.io/apytypes/", None),
    "graphviz": ("https://graphviz.readthedocs.io/en/stable/", None),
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
html_theme_options = {
    "light_logo": "fird_logo.svg",
    "dark_logo": "fird_logo_white.svg",
}
html_favicon = "_static/fird_icon.png"

# -- Options for sphinx-gallery --
sphinx_gallery_conf = {
    "examples_dirs": "../examples",  # path to your example scripts
    "gallery_dirs": "examples",  # path to where to save gallery generated output
    "plot_gallery": "True",  # sphinx-gallery/913
    "filename_pattern": ".",
    "doc_module": ("fird",),
    "reference_url": {"fird": None},
    "image_scrapers": ("matplotlib",),
    "reset_modules": ("matplotlib",),
    "parallel": 2,
}


def _public_bases(
    _app: Sphinx,
    _name: str,
    _obj: type,
    _options: object,
    bases: list[object],
) -> None:
    """Omit private implementation bases that have no public API targets."""
    bases[:] = [
        base for base in bases if not getattr(base, "__name__", "").startswith("_")
    ]


def setup(app: Sphinx) -> None:
    """
    Configure public API inheritance summaries.

    Parameters
    ----------
    app : :class:`~sphinx.application.Sphinx`
        Documentation application receiving the autodoc event handler.
    """
    app.connect("autodoc-process-bases", _public_bases)

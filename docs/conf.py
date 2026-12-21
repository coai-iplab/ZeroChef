"""Sphinx configuration of the ZeroChef documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "ZeroChef"
author = "Simone Battiato, Emanuele Galiano, Michela Maria Tasca, Antonino Furnari"
copyright = "2027, " + author
release = version = "1.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
# The documentation is built without a GPU stack: these packages are replaced by mock objects.
autodoc_mock_imports = ["torch", "cv2", "xlstm", "mamba_ssm", "matplotlib"]
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": False}
napoleon_google_docstring = True
napoleon_numpy_docstring = False

templates_path = []
exclude_patterns = ["_build"]

html_theme = "furo"
html_title = "ZeroChef"
html_theme_options = {
    "source_repository": "https://github.com/coai-iplab/ZeroChef",
    "source_branch": "main",
    "source_directory": "docs/",
}

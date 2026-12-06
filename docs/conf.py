"""Sphinx configuration for regionmaskx documentation."""

project = "regionmaskx"
copyright = "2026, Qianye Su and Skyborn Organization"
author = "Qianye Su"

extensions = [
    "myst_parser",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
]

source_suffix = {
    ".md": "markdown",
}

master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "regionmaskx Documentation"

"""Clustering page: group observations with K-Means (US22, US27).

Only UI layout lives here; the section lives in components/clustering_section.py
and all ML logic lives in core/clustering.py.
"""

from components.clustering_section import render_clustering_section
from core.ui import page_header, pipeline_tracker, setup_page

setup_page("Clustering", icon="🫧")
page_header(
    "🫧",
    "Clustering",
    "Group similar rows with K-Means and explore the clusters.",
    color="#9CC9FF",
)
pipeline_tracker()
render_clustering_section()

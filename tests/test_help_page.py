"""UI tests for pages/7_Help.py and algorithm documentation in docs/algorithms/."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

PAGE_PATH = Path(__file__).resolve().parent.parent / "pages" / "7_Help.py"


def test_help_page_renders_workflow_and_algorithm_guides():
    at = AppTest.from_file(PAGE_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    expander_labels = [exp.label for exp in at.expander]
    assert "K-Means Clustering" in expander_labels
    assert "Naïve Bayes (`GaussianNB`)" in expander_labels
    assert "📥 Data" in expander_labels
    assert "🫧 Clustering" in expander_labels
    assert "🔮 Predict" in expander_labels

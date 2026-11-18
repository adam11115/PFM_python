

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from matplotlib.figure import Figure

from core.export import (
    export_chart_png,
    generate_html_report,
    generate_pdf_report,
)


# ============================================================
# US36 - PNG Export Tests
# ============================================================

def test_export_chart_png(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [10, 20, 30])

    output_path = tmp_path / "chart.png"

    result = export_chart_png(fig, output_path)

    assert isinstance(result, type(output_path))
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    plt.close(fig)


def test_export_chart_png_creates_parent_directory(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [3, 2, 1])

    output_path = tmp_path / "charts" / "chart.png"

    export_chart_png(fig, output_path)

    assert output_path.exists()

    plt.close(fig)


def test_export_chart_png_rejects_invalid_figure(tmp_path):
    output_path = tmp_path / "chart.png"

    with pytest.raises(TypeError, match="Matplotlib Figure"):
        export_chart_png("not a figure", output_path)


def test_export_chart_png_rejects_empty_path():
    fig, ax = plt.subplots()

    with pytest.raises(ValueError, match="must not be empty"):
        export_chart_png(fig, "")

    plt.close(fig)


def test_export_chart_png_rejects_wrong_extension(tmp_path):
    fig, ax = plt.subplots()
    output_path = tmp_path / "chart.jpg"

    with pytest.raises(ValueError, match=r"\.png"):
        export_chart_png(fig, output_path)

    plt.close(fig)


# ============================================================
# US36 - HTML Report Tests
# ============================================================

def test_generate_html_report(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [10, 20, 30])

    report_data = {
        "title": "Machine Learning Report",
        "dataset": {
            "name": "Iris",
            "rows": 150,
            "features": 4,
        },
        "model": {
            "name": "Random Forest",
            "task": "Classification",
        },
        "metrics": {
            "Accuracy": 0.95,
            "F1-score": 0.94,
        },
    }

    output_path = tmp_path / "report.html"

    result = generate_html_report(
        report_data,
        {"Prediction Chart": fig},
        output_path,
    )

    content = output_path.read_text(encoding="utf-8")

    assert result == output_path
    assert output_path.exists()
    assert "Machine Learning Report" in content
    assert "Random Forest" in content
    assert "Accuracy" in content
    assert "Prediction Chart" in content
    assert "data:image/png;base64," in content

    plt.close(fig)


def test_generate_html_report_creates_parent_directory(tmp_path):
    output_path = tmp_path / "reports" / "report.html"

    result = generate_html_report(
        {"title": "Test Report"},
        {},
        output_path,
    )

    assert result == output_path
    assert output_path.exists()


def test_generate_html_report_rejects_invalid_report_data(tmp_path):
    with pytest.raises(TypeError, match="report_data"):
        generate_html_report(
            "invalid",
            {},
            tmp_path / "report.html",
        )


def test_generate_html_report_rejects_invalid_charts(tmp_path):
    with pytest.raises(TypeError, match="charts"):
        generate_html_report(
            {},
            [],
            tmp_path / "report.html",
        )


def test_generate_html_report_rejects_invalid_figure(tmp_path):
    with pytest.raises(TypeError, match="Matplotlib Figure"):
        generate_html_report(
            {},
            {"Invalid Chart": "not a figure"},
            tmp_path / "report.html",
        )


def test_generate_html_report_rejects_wrong_extension(tmp_path):
    with pytest.raises(ValueError, match=r"\.html"):
        generate_html_report(
            {},
            {},
            tmp_path / "report.pdf",
        )


@pytest.mark.parametrize(
    "section",
    ["dataset", "model", "metrics"],
)
def test_generate_html_report_rejects_invalid_section(
    tmp_path,
    section,
):
    report_data = {section: None}

    with pytest.raises(TypeError, match=section):
        generate_html_report(
            report_data,
            {},
            tmp_path / "report.html",
        )


# ============================================================
# US36 - PDF Report Tests
# ============================================================

def test_generate_pdf_report(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [10, 20, 30])

    report_data = {
        "title": "Machine Learning Report",
        "dataset": {
            "name": "Iris",
            "rows": 150,
            "features": 4,
        },
        "model": {
            "name": "Random Forest",
            "task": "Classification",
        },
        "metrics": {
            "Accuracy": 0.95,
            "F1-score": 0.94,
        },
    }

    output_path = tmp_path / "report.pdf"

    result = generate_pdf_report(
        report_data,
        {"Prediction Chart": fig},
        output_path,
    )

    assert result == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes().startswith(b"%PDF")

    plt.close(fig)


def test_generate_pdf_report_creates_parent_directory(tmp_path):
    output_path = tmp_path / "reports" / "report.pdf"

    result = generate_pdf_report(
        {"title": "Test Report"},
        {},
        output_path,
    )

    assert result == output_path
    assert output_path.exists()


def test_generate_pdf_report_rejects_invalid_report_data(tmp_path):
    with pytest.raises(TypeError, match="report_data"):
        generate_pdf_report(
            "invalid",
            {},
            tmp_path / "report.pdf",
        )


def test_generate_pdf_report_rejects_invalid_charts(tmp_path):
    with pytest.raises(TypeError, match="charts"):
        generate_pdf_report(
            {},
            [],
            tmp_path / "report.pdf",
        )


def test_generate_pdf_report_rejects_invalid_figure(tmp_path):
    with pytest.raises(TypeError, match="Matplotlib Figure"):
        generate_pdf_report(
            {},
            {"Invalid Chart": "not a figure"},
            tmp_path / "report.pdf",
        )


def test_generate_pdf_report_rejects_wrong_extension(tmp_path):
    with pytest.raises(ValueError, match=r"\.pdf"):
        generate_pdf_report(
            {},
            {},
            tmp_path / "report.html",
        )


@pytest.mark.parametrize(
    "section",
    ["dataset", "model", "metrics"],
)
def test_generate_pdf_report_rejects_invalid_section(
    tmp_path,
    section,
):
    report_data = {section: None}

    with pytest.raises(TypeError, match=section):
        generate_pdf_report(
            report_data,
            {},
            tmp_path / "report.pdf",
        )

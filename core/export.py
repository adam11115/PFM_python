

"""Export charts and machine learning analysis reports."""

import base64
import html
import io
import json
import textwrap
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


def _validate_report_inputs(report_data, charts):
    """Validate report data and chart inputs."""
    if not isinstance(report_data, dict):
        raise TypeError("report_data must be a dictionary.")

    if not isinstance(charts, dict):
        raise TypeError("charts must be a dictionary.")

    if "title" in report_data:
        title = report_data["title"]
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Report title must be a non-empty string.")

    for section in ("dataset", "preparation", "model", "metrics", "evaluation_context", "decision"):
        if section in report_data and not isinstance(report_data[section], dict):
            raise TypeError(
                f"report_data['{section}'] must be a dictionary."
            )

    for title, fig in charts.items():
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Chart titles must be non-empty strings.")

        if not isinstance(fig, Figure):
            raise TypeError("Every chart must be a Matplotlib Figure.")


def _format_report_value(value):
    """Convert a report value into readable text."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    return str(value)


def export_chart_png(fig, output_path):
    """
    Export a Matplotlib figure as a PNG image.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to export.
    output_path : str or pathlib.Path
        Destination path. Must have a .png extension.

    Returns
    -------
    pathlib.Path
        Path of the generated PNG file.
    """
    if not isinstance(fig, Figure):
        raise TypeError("fig must be a Matplotlib Figure.")

    if not output_path:
        raise ValueError("output_path must not be empty.")

    path = Path(output_path)

    if path.suffix.lower() != ".png":
        raise ValueError("output_path must have a .png extension.")

    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        format="png",
        dpi=300,
        bbox_inches="tight",
    )

    return path


def _render_info_section(title, data):
    """Render a dictionary as an HTML information table."""
    if not data:
        return ""

    rows = []

    for key, value in data.items():
        safe_key = html.escape(str(key))
        safe_value = html.escape(_format_report_value(value))

        rows.append(
            f"""
            <tr>
                <th>{safe_key}</th>
                <td><pre>{safe_value}</pre></td>
            </tr>
            """
        )

    return f"""
    <section>
        <h2>{html.escape(title)}</h2>
        <table>
            {''.join(rows)}
        </table>
    </section>
    """


def generate_html_report(report_data, charts, output_path):
    """
    Generate a standalone HTML report with embedded charts.

    Parameters
    ----------
    report_data : dict
        Report information containing title, dataset, model and metrics.
    charts : dict
        Dictionary mapping chart titles to Matplotlib Figures.
    output_path : str or pathlib.Path
        Destination path. Must have an .html extension.

    Returns
    -------
    pathlib.Path
        Path of the generated HTML report.
    """
    _validate_report_inputs(report_data, charts)

    if not output_path:
        raise ValueError("output_path must not be empty.")

    path = Path(output_path)

    if path.suffix.lower() != ".html":
        raise ValueError("output_path must have an .html extension.")

    path.parent.mkdir(parents=True, exist_ok=True)

    report_title = html.escape(
        report_data.get("title", "Machine Learning Report")
    )

    sections = [
        _render_info_section(
            "Dataset Information",
            report_data.get("dataset", {}),
        ),
        _render_info_section("Data Preparation", report_data.get("preparation", {})),
        _render_info_section(
            "Model Information",
            report_data.get("model", {}),
        ),
        _render_info_section(
            "Evaluation Metrics",
            report_data.get("metrics", {}),
        ),
    ]

    sections.extend([
        _render_info_section("Evaluation Context", report_data.get("evaluation_context", {})),
        _render_info_section("Model Decision", report_data.get("decision", {})),
    ])

    chart_sections = []

    for title, fig in charts.items():
        buffer = io.BytesIO()

        fig.savefig(
            buffer,
            format="png",
            dpi=150,
            bbox_inches="tight",
        )

        encoded_image = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        chart_sections.append(
            f"""
            <section>
                <h2>{html.escape(title)}</h2>
                <img
                    src="data:image/png;base64,{encoded_image}"
                    alt="{html.escape(title)}"
                >
            </section>
            """
        )

    document = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{report_title}</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 1000px;
                margin: 40px auto;
                padding: 0 20px;
                color: #222;
                background: #f7f7f7;
            }}

            h1 {{
                text-align: center;
                margin-bottom: 35px;
            }}

            section {{
                background: white;
                padding: 20px;
                margin-bottom: 25px;
                border-radius: 8px;
            }}

            table {{
                width: 100%;
                border-collapse: collapse;
            }}

            th, td {{
                text-align: left;
                padding: 10px;
                border-bottom: 1px solid #ddd;
                vertical-align: top;
            }}

            th {{
                width: 30%;
            }}

            pre {{
                white-space: pre-wrap;
                overflow-wrap: anywhere;
                font-family: inherit;
                margin: 0;
            }}

            img {{
                display: block;
                max-width: 100%;
                height: auto;
                margin: 15px auto;
            }}
        </style>
    </head>
    <body>
        <h1>{report_title}</h1>
        {''.join(sections)}
        {''.join(chart_sections)}
    </body>
    </html>
    """

    path.write_text(document, encoding="utf-8")

    return path


def generate_pdf_report(report_data, charts, output_path):
    """
    Generate a PDF report containing information and charts.

    The report summary may span multiple pages.
    Each chart is placed on a separate page.

    Parameters
    ----------
    report_data : dict
        Report information containing title, dataset, model and metrics.
    charts : dict
        Dictionary mapping chart titles to Matplotlib Figures.
    output_path : str or pathlib.Path
        Destination path. Must have a .pdf extension.

    Returns
    -------
    pathlib.Path
        Path of the generated PDF report.
    """
    _validate_report_inputs(report_data, charts)

    if not output_path:
        raise ValueError("output_path must not be empty.")

    path = Path(output_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("output_path must have a .pdf extension.")

    path.parent.mkdir(parents=True, exist_ok=True)

    report_title = report_data.get(
        "title",
        "Machine Learning Report",
    )

    sections = [
        report_title,
        "",
        "DATASET INFORMATION",
    ]

    for key, value in report_data.get("dataset", {}).items():
        sections.append(
            f"{key}: {_format_report_value(value)}"
        )

    preparation = report_data.get("preparation", {})
    if preparation:
        sections.extend(["", "DATA PREPARATION"])
        sections.extend(f"{key}: {_format_report_value(value)}" for key, value in preparation.items())

    sections.extend(["", "MODEL INFORMATION"])

    for key, value in report_data.get("model", {}).items():
        sections.append(
            f"{key}: {_format_report_value(value)}"
        )

    sections.extend(["", "EVALUATION METRICS"])

    for key, value in report_data.get("metrics", {}).items():
        sections.append(
            f"{key}: {_format_report_value(value)}"
        )

    for name, title in (("evaluation_context", "EVALUATION CONTEXT"), ("decision", "MODEL DECISION")):
        details = report_data.get(name, {})
        if details:
            sections.extend(["", title])
            sections.extend(f"{key}: {_format_report_value(value)}" for key, value in details.items())

    # Wrap long lines to keep the content inside the page.
    formatted_lines = []

    for line in sections:
        if line:
            formatted_lines.extend(
                textwrap.wrap(line, width=85) or [""]
            )
        else:
            formatted_lines.append("")

    with PdfPages(path) as pdf:

        # Split long summaries into multiple pages.
        lines_per_page = 45

        for start in range(0, len(formatted_lines), lines_per_page):
            page_lines = formatted_lines[
                start:start + lines_per_page
            ]

            page_text = "\n".join(page_lines)

            summary_fig = Figure(figsize=(8.27, 11.69))
            summary_ax = summary_fig.add_subplot(111)
            summary_ax.axis("off")

            summary_ax.text(
                0.02,
                0.98,
                page_text,
                transform=summary_ax.transAxes,
                verticalalignment="top",
                fontsize=10,
                family="monospace",
            )

            pdf.savefig(summary_fig, bbox_inches="tight")

        # Each chart gets its own page.
        for fig in charts.values():
            pdf.savefig(fig, bbox_inches="tight")

    return path

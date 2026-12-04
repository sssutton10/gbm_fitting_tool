"""Export explanation tables and figures to a directory or Excel workbook."""

from functools import partial
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .results import _metadata


def _shap_charts(result, include_dependence, auto_color):
    yield "importance", "SHAP importance", result.plot_importance
    yield "beeswarm", "SHAP beeswarm", result.plot_beeswarm
    if include_dependence:
        for index, feature in enumerate(result.samples.columns, 1):
            stem = f"dependence/{_feature_stem(index, feature)}"
            yield stem, f"SHAP dependence: {feature}", partial(result.plot_dependence, feature, auto_color=auto_color)


def _feature_stem(index, feature):
    safe = re.sub(r"[^\w.-]+", "_", feature).strip("._")[:80]
    return f"{index:03d}_{safe or 'feature'}"


def _shap_tables(result):
    yield "importance", result.summary()
    for name in ("contributions", "predictions", "samples"):
        yield name, getattr(result, name)


def export_explanations(result, destination, *, include_dependence, auto_color, pdps=()):
    """Export a stored SHAP result with any supplied one-feature PDP results."""
    destination = Path(destination)
    charts = _shap_charts(result, include_dependence, auto_color)
    if destination.suffix.lower() == ".xlsx":
        _export_workbook(destination, result, charts, pdps)
        return

    import matplotlib.pyplot as plt

    _metadata(destination, result.settings)
    for name, table in _shap_tables(result):
        table.write_csv(destination / f"{name}.csv")
    for stem, _, plot in charts:
        path = destination / stem
        path.parent.mkdir(parents=True, exist_ok=True)
        figure = plot()
        try:
            for suffix in ("png", "svg"):
                figure.savefig(path.parent / f"{path.name}.{suffix}", dpi=160, bbox_inches="tight")
        finally:
            plt.close(figure)
    for index, pdp in enumerate(pdps, 1):
        feature, = pdp.settings["features"]
        pdp.export(destination / "pdp" / _feature_stem(index, feature))


class _WorkbookTable:
    """Append rows, repeating headers when a table reaches Excel's row limit."""

    def __init__(self, workbook, name, columns, header_format):
        self.workbook = workbook
        self.name = name
        self.columns = columns
        self.header_format = header_format
        self.page = 0
        self._next_sheet()

    def _next_sheet(self):
        self.page += 1
        name = self.name if self.page == 1 else f"{self.name} {self.page}"
        self.sheet = self.workbook.add_worksheet(name)
        if self.sheet.write_row(0, 0, self.columns, self.header_format):
            raise ValueError(f"Column headers exceed Excel limits in {name}")
        self.sheet.freeze_panes(1, 0)
        self.sheet.set_column(0, len(self.columns) - 1, 21)
        self.row = 1

    def append(self, rows):
        for values in rows:
            if self.row == self.sheet.xls_rowmax:
                self._next_sheet()
            status = self.sheet.write_row(self.row, 0, [_excel_value(value) for value in values])
            if status:
                raise ValueError(f"Data exceeds Excel cell or column limits in {self.name}")
            self.row += 1


def _excel_value(value):
    if isinstance(value, int) and abs(value) >= 10**15:
        return str(value)  # Excel retains at most 15 significant digits.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (list, dict, bytes)):
        return json.dumps(value, default=str)
    return value


def _settings_rows(section, settings):
    for key, value in settings.items():
        serialized = json.dumps(value, default=str)
        for start in range(0, len(serialized), 32_000):
            yield section, key, start // 32_000 + 1, serialized[start:start + 32_000]


def _insert_chart(sheet, row, title, plot, image_path, heading):
    import matplotlib.pyplot as plt

    figure = plot()
    try:
        width, height = figure.get_size_inches()
        figure.savefig(image_path, dpi=96)
    finally:
        plt.close(figure)
    scale = min(1., 800 / (width * 96))
    sheet.write(row, 0, title, heading)
    sheet.insert_image(row + 1, 0, image_path,
                       {"x_scale": scale, "y_scale": scale, "description": title})
    return row + math.ceil(height * 96 * scale / 20) + 3


def _export_workbook(destination, result, charts, pdps):
    try:
        from xlsxwriter import Workbook
    except ImportError as exc:
        raise ImportError("Excel exports require the excel extra (pip install 'ins_gbm[excel]')") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    options = {"constant_memory": True, "strings_to_formulas": False, "strings_to_urls": False,
               "default_date_format": "yyyy-mm-dd hh:mm:ss", "remove_timezone": True}
    with TemporaryDirectory(dir=destination.parent) as staging:
        staging = Path(staging)
        workbook_path = staging / "explanations.xlsx"
        with Workbook(workbook_path, {**options, "tmpdir": str(staging)}) as workbook:
            chart_sheet = workbook.add_worksheet("Charts")
            chart_sheet.hide_gridlines(2)
            chart_sheet.set_column(0, 0, 115)
            heading = workbook.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#23425C"})
            for name, frame in _shap_tables(result):
                _WorkbookTable(workbook, name.title(), frame.columns, heading).append(frame.iter_rows())
            settings = _WorkbookTable(workbook, "Settings", ["section", "key", "part", "value"], heading)
            settings.append(_settings_rows("SHAP", result.settings))
            row = 0
            for index, (_, title, plot) in enumerate(charts):
                row = _insert_chart(chart_sheet, row, title, plot, staging / f"shap_{index}.png", heading)
            effects = support = None
            for index, pdp in enumerate(pdps):
                feature, = pdp.settings["features"]
                if effects is None:
                    effects = _WorkbookTable(workbook, "PDP", ["feature", *pdp.table.columns], heading)
                    support = _WorkbookTable(workbook, "PDP support", ["feature", *pdp.support.columns], heading)
                effects.append((feature, *record) for record in pdp.table.iter_rows())
                support.append((feature, *record) for record in pdp.support.iter_rows())
                settings.append(_settings_rows(f"PDP: {feature}", pdp.settings))
                row = _insert_chart(chart_sheet, row, f"PDP: {feature}", pdp.plot, staging / f"pdp_{index}.png", heading)
        workbook_path.replace(destination)

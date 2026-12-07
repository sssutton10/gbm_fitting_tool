"""Export explanation tables and figures to a directory or Excel workbook."""

from contextlib import contextmanager
import errno
from functools import partial
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from ins_gbm.progress import PipelineCancelled

from .results import _metadata, _validate_missing_value


@contextmanager
def _continue_on_error(item):
    """Report an item failure while preserving cancellation and resource errors."""
    try:
        yield
    except (PipelineCancelled, ImportError, MemoryError):
        raise
    except Exception as exc:
        if isinstance(exc, OSError) and errno.errorcode.get(exc.errno) in {
            "EDQUOT", "EIO", "EMFILE", "ENFILE", "ENOMEM", "ENOSPC", "EROFS",
        }:
            raise
        print(f"Explanation export skipped {item}: {type(exc).__name__}: {exc}", file=sys.stderr)


@contextmanager
def _plot_figure(plot):
    import matplotlib.pyplot as plt

    existing = set(plt.get_fignums())
    try:
        yield plot()
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _save_plot(plot, stem, title):
    with _continue_on_error(title), _plot_figure(plot) as figure:
        stem.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=stem.parent) as staging:
            for suffix in ("png", "svg"):
                with _continue_on_error(f"{title} ({suffix.upper()})"):
                    output = stem.parent / f"{stem.name}.{suffix}"
                    temporary = Path(staging) / output.name
                    figure.savefig(temporary, dpi=160, bbox_inches="tight")
                    temporary.replace(output)


def _calculate_pdps(pdps):
    for index, (feature, calculate) in enumerate(pdps, 1):
        pdp = None
        with _continue_on_error(f"PDP calculation for {feature!r}"):
            pdp = calculate()
        if pdp is not None:
            yield index, feature, pdp


def _shap_charts(result, include_dependence, auto_color, cap_outliers, missing_value):
    yield "importance", "SHAP importance", partial(result.plot_importance, cap_outliers=cap_outliers)
    yield "beeswarm", "SHAP beeswarm", partial(
        result.plot_beeswarm, cap_outliers=cap_outliers, missing_value=missing_value)
    if include_dependence:
        for index, feature in enumerate(result.samples.columns, 1):
            stem = f"dependence/{_feature_stem(index, feature)}"
            yield stem, f"SHAP dependence: {feature}", partial(
                result.plot_dependence, feature, auto_color=auto_color, cap_outliers=cap_outliers,
                missing_value=missing_value)


def _feature_stem(index, feature):
    safe = re.sub(r"[^\w.-]+", "_", feature).strip("._")[:80]
    return f"{index:03d}_{safe or 'feature'}"


def _shap_tables(result, detail_tables):
    summary = None
    with _continue_on_error("SHAP importance summary"):
        summary = result.summary()
    if summary is not None:
        yield "importance", summary
    for name in detail_tables:
        yield name, getattr(result, name)


def export_explanations(result, destination, *, include_dependence, auto_color, pdps=(),
                        cap_outliers=False, missing_value=None):
    """Export a stored SHAP result with any supplied one-feature PDP results."""
    destination = Path(destination)
    charts = _shap_charts(result, include_dependence, auto_color, cap_outliers, _validate_missing_value(missing_value))
    if destination.suffix.lower() == ".xlsx":
        _export_workbook(destination, result, charts, pdps, cap_outliers)
        return

    _metadata(destination, result.settings)
    for name, table in _shap_tables(result, ("contributions", "predictions", "samples")):
        table.write_csv(destination / f"{name}.csv")
    for stem, title, plot in charts:
        _save_plot(plot, destination / stem, title)
    for index, feature, pdp in _calculate_pdps(pdps):
        with _continue_on_error(f"PDP export for {feature!r}"):
            pdp.export(destination / "pdp" / _feature_stem(index, feature), cap_outliers=cap_outliers)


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
    with _continue_on_error(title):
        with _plot_figure(plot) as figure:
            width, height = figure.get_size_inches()
            figure.savefig(image_path, dpi=96)
        scale = min(1., 800 / (width * 96))
        if sheet.insert_image(row + 1, 0, image_path,
                              {"x_scale": scale, "y_scale": scale, "description": title}):
            raise ValueError("Chart position exceeds Excel's worksheet limits")
        sheet.write(row, 0, title, heading)
        return row + math.ceil(height * 96 * scale / 20) + 3
    return row


def _export_workbook(destination, result, charts, pdps, cap_outliers):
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
            for name, frame in _shap_tables(result, ("samples",)):
                _WorkbookTable(workbook, name.title(), frame.columns, heading).append(frame.iter_rows())
            settings = _WorkbookTable(workbook, "Settings", ["section", "key", "part", "value"], heading)
            settings.append(_settings_rows("SHAP", result.settings))
            row = 0
            for index, (_, title, plot) in enumerate(charts):
                row = _insert_chart(chart_sheet, row, title, plot, staging / f"shap_{index}.png", heading)
            effects = support = None
            for index, feature, pdp in _calculate_pdps(pdps):
                if effects is None:
                    effects = _WorkbookTable(workbook, "PDP", ["feature", *pdp.table.columns], heading)
                    support = _WorkbookTable(workbook, "PDP support", ["feature", *pdp.support.columns], heading)
                effects.append((feature, *record) for record in pdp.table.iter_rows())
                support.append((feature, *record) for record in pdp.support.iter_rows())
                settings.append(_settings_rows(f"PDP: {feature}", pdp.settings))
                plot = partial(pdp.plot, cap_outliers=cap_outliers)
                row = _insert_chart(chart_sheet, row, f"PDP: {feature}", plot, staging / f"pdp_{index}.png", heading)
        workbook_path.replace(destination)

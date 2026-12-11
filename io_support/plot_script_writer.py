from pathlib import Path
from pprint import pformat



_DEFAULTS = {
    "DATA_FILE": None,
    "OUTPUT_FILE": None,
    "TITLE": "",
    "X_TITLE": "x",
    "Y_TITLE": "y",
    "VALUE_TITLE": "",
    "X_SCALE": 1.0,
    "Y_SCALE": 1.0,
    "VALUE_SCALE": 1.0,
    "X_MIN": None,
    "X_MAX": None,
    "Y_MIN": None,
    "Y_MAX": None,
    "X_TICS": None,
    "Y_TICS": None,
    "MINOR_DIVISIONS": 2,
    "AUTO_VALUE_RANGE": True,
    "VALUE_MIN": 0.0,
    "VALUE_MAX": 1.0,
    "SMOOTHING_MODE": "none",
    "SIGMA_X": 0.0,
    "SIGMA_Y": 0.0,
    "REBIN_X": 2,
    "REBIN_Y": 2,
    "REBIN_OPERATION": "sum",
    "RENORMALIZE": True,
    "UPSAMPLE_FACTOR": 5,
    "UPSAMPLE_ORDER": 3,
    "DRAW_CONTOURS": True,
    "N_CONTOURS": 30,
    "IMAGE_WIDTH": 1000,
    "IMAGE_HEIGHT": 1000,
    "HEATMAP_LEFT": 150,
    "HEATMAP_TOP": 50,
    "HEATMAP_WIDTH": 800,
    "HEATMAP_HEIGHT": 800,
    "DPI": 100,
    "TITLE_FONT_SIZE": 28,
    "AXIS_LABEL_FONT_SIZE": 23,
    "TICK_FONT_SIZE": 23,
    "WRITE_COLOR_SCALE": True,
    "COLOR_SCALE_IMAGE_WIDTH": 1000,
    "COLOR_SCALE_IMAGE_HEIGHT": 200,
    "COLOR_SCALE_LEFT": 150,
    "COLOR_SCALE_TOP": 50,
    "COLOR_SCALE_WIDTH": 800,
    "COLOR_SCALE_HEIGHT": 60,
    "REFERENCE_ATOMS": [],
    "REFERENCE_BONDS": [],
    "SHOW_REFERENCE": True,
    "REFERENCE_RADIUS_SCALE": 0.75,
}


def write_2d_plot_script(filename, **overrides):
    """Write a self-contained plotter for one three-column rectangular grid."""
    unknown = set(overrides) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown 2D plot setting(s): {', '.join(sorted(unknown))}.")
    settings = {**_DEFAULTS, **overrides}
    if not settings["DATA_FILE"] or not settings["OUTPUT_FILE"]:
        raise ValueError("DATA_FILE and OUTPUT_FILE are required.")

    assignments = "\n".join(f"{name} = {pformat(value, width=100)}" for name, value in settings.items())
    template = Path(__file__).with_name("plot_2d_template.py").read_text(encoding="utf-8")
    marker = "# __DYANA_PLOT_SETTINGS__"
    if template.count(marker) != 1:
        raise RuntimeError("The 2D plotting template has an invalid settings marker.")
    path = Path(filename)
    path.write_text(template.replace(marker, assignments), encoding="utf-8")
    return path

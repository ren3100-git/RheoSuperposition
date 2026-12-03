import json

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rheo_superposition.controller import TTSController
from rheo_superposition.models import TTSConfig
from rheo_superposition.plotting import draw_template_curves
from rheo_superposition.templates import CurveTemplate, Variable


@pytest.mark.parametrize("dynamic", [False, True])
def test_custom_template_fit_and_export(tmp_path, dynamic):
    names = ("frequency", "shape", "G1", "G2", "J")
    template = CurveTemplate(
        "Example", tuple(Variable(name, "", unit) for name, unit in
                         zip(names, ("rad/s", "", "Pa", "Pa", "Pa⁻¹"))),
        "frequency", ("G1", "G2", "J"), "shape", ("G1", "G2", "J"), "Concentration", "%", dynamic,
    )
    template = CurveTemplate.from_json(template.to_json())
    x = np.linspace(-1, 2, 41)
    shape = 0.25 * x**2
    g1 = 1 + 0.5 * x
    response = np.column_stack([g1, g1 + shape, 2 - 0.2 * x])
    ref = 10 ** np.column_stack([x, shape, response])
    target = 10 ** np.column_stack([x - 0.35, shape, response - 0.6])
    target[5, 2] = np.nan
    target[16, 4] = np.nan
    raw = pd.DataFrame([
        ["25", "", "", "", "", "30", "", "", "", ""],
        list(names) * 2,
        [f"ref_{name}" for name in names] + [f"target_{name}" for name in names],
        *np.column_stack([ref, target]),
    ])
    path = tmp_path / "input.csv"
    raw.to_csv(path, header=False, index=False)
    config = TTSConfig(data_path=path, output_dir=tmp_path, input_delimiter=",",
                       measurement="custom", template=template)
    controller = TTSController()
    data, _ = controller.load_data(config)
    horizontal = controller.run_horizontal(config)
    vertical = controller.run_vertical(horizontal, config)
    row = vertical.set_index("T_label").loc["30"]
    assert row.success_aT and row.success_bT
    assert row.log10_aT == pytest.approx(0.35, abs=1e-5)
    assert row.log10_bT == pytest.approx(0.6, abs=1e-6)
    counts = json.loads(row.overlap_by_response)
    assert counts["G1"] == counts["G2"] - 1 == counts["J"]

    shifted, commands = controller.export(vertical, config)
    assert set(shifted.response_variable) == set(names[1:])
    assert "target_J" in commands.read_text()
    assert "target_frequency" not in commands.read_text()
    assert json.loads((tmp_path / "analysis_metadata.json").read_text())["template"]["x"] == "frequency"

    figure = Figure()
    FigureCanvasAgg(figure)
    region = figure.add_gridspec(1, 1)[0, 0]
    axis = figure.add_subplot(region)
    colors = {"25": "blue", "30": "red"}
    draw_template_curves(axis, region, data, template, colors, stage="vertical", shifts=vertical)
    assert len(figure.axes) == 2
    figure.canvas.draw()
    draw_template_curves(axis, region, data, template, colors, stage="horizontal", shifts=horizontal)
    assert len(figure.axes) == 1
    assert axis.get_ylabel() == (r"$\tan\delta$" if dynamic else "shape")
    figure.canvas.draw()


def test_vertical_fit_weights_each_response_equally():
    from rheo_superposition.templates import fit_vertical

    template = CurveTemplate("Test", (Variable("x"), Variable("p"), Variable("q")),
                             "x", ("p", "q"), "p", ("p", "q"))
    config = TTSConfig(template=template, measurement="custom", log10_bT_bounds=(-0.1, 0.1))
    x = np.linspace(0, 1, 40)
    reference = {"x": x, "log_series": {"p": np.zeros_like(x), "q": np.zeros_like(x)}}
    sparse = np.full_like(x, np.nan)
    sparse[:6] = 0.02
    target = {"x": x, "log_series": {"p": np.full_like(x, -0.02), "q": sparse}}
    fit = fit_vertical(reference, target, 0, config)
    assert fit["success_bT"]
    assert fit["log10_bT"] == pytest.approx(0, abs=1e-6)
    sparse[4:] = np.nan
    assert not fit_vertical(reference, target, 0, config)["success_bT"]

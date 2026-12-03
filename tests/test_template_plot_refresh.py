from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from matplotlib.figure import Figure

from rheo_superposition.controller import TTSController
from rheo_superposition.gui.app import TTSShiftGUI
from rheo_superposition.models import TTSConfig
from rheo_superposition.templates import CurveTemplate, Variable


def make_app():
    app = SimpleNamespace(
        config=None, horizontal_current=None, vertical_current=None,
        controller=TTSController(), _template_plot_regions={},
        notebook=Mock(), input_tab='preview',
        input_table=Mock(), _save_path_settings=Mock(),
        _validate_condition_axis=Mock(), _show_error=Mock(),
        _refresh_preview=Mock(), _refresh_horizontal_view=Mock(),
        _refresh_vertical_view=Mock(), status_var=Mock(),
        horizontal_temperature_var=Mock(), vertical_temperature_var=Mock(),
        horizontal_temperature_combo=Mock(), vertical_temperature_combo=Mock(),
        condition_axis_scale_var=Mock(get=Mock(return_value='linear')),
        _plot_x_limits=lambda: (0.001, 1000), _apply_factor_y_direction=Mock(),
    )
    app._condition_axis_label = lambda: app.config.condition_axis_label
    for stage in ('horizontal', 'vertical'):
        figure = Figure()
        setattr(app, stage + '_curve_ax', figure.add_subplot(211))
        setattr(app, stage + '_factor_ax', figure.add_subplot(212))
        setattr(app, stage + '_canvas', Mock())
    for name in ('load_data', '_draw_horizontal_plots', '_draw_vertical_plots',
                 '_draw_template_shift_plot', '_draw_scalar_plots',
                 '_draw_empty_horizontal_plots', '_draw_empty_vertical_plots',
                 '_restore_template_plot'):
        setattr(app, name, MethodType(getattr(TTSShiftGUI, name), app))
    return app


def apply_data(app, config):
    names = config.stacked_header_expected_vars
    rows = [['25'] + [''] * (len(names) - 1), list(names),
            [name + '_ref' for name in names]]
    rows += [[str((i + 1) * (j + 1)) for j in range(len(names))] for i in range(6)]
    app._build_config = lambda: config
    app.input_table.dataframe.return_value = pd.DataFrame(rows)
    app.load_data()
    app._show_error.assert_not_called()


@pytest.mark.parametrize('measurement', ['custom', 'relaxation', 'creep', 'dynamic'])
def test_apply_data_refreshes_hidden_shift_axes(measurement):
    app = make_app()
    template = CurveTemplate(
        'Responses', (Variable('time', 'Time', 's'), Variable('stress', 'Stress', 'Pa'),
                      Variable('strain', 'Strain', '%')),
        'time', ('stress', 'strain'), 'stress', ('stress',), 'Concentration', '%',
    )
    # Start with multiple response axes, then replace them with a new configuration.
    apply_data(app, TTSConfig(measurement='custom', template=template))
    for stage in ('horizontal', 'vertical'):
        getattr(app, stage + '_canvas').draw_idle.reset_mock()
    if measurement == 'custom':
        template = CurveTemplate(
            'Updated', (Variable('frequency', 'Frequency', 'Hz'), Variable('modulus', 'Modulus', 'kPa')),
            'frequency', ('modulus',), 'modulus', ('modulus',), 'Pressure', 'MPa',
        )
    config = TTSConfig(measurement=measurement, template=template if measurement == 'custom' else None)
    apply_data(app, config)
    for stage in ('horizontal', 'vertical'):
        ax = getattr(app, stage + '_curve_ax')
        assert len(ax.figure.axes) == 2
        assert not getattr(app, '_' + stage + '_plot_dirty')
        getattr(app, stage + '_canvas').draw_idle.assert_called_once()
        assert getattr(app, stage + '_factor_ax').get_xlabel() == config.condition_axis_label
        assert not ax.lines  # No old curves or shift results remain.
        if measurement == 'custom':
            assert 'Frequency' in ax.get_xlabel() and 'Hz' in ax.get_xlabel()
            assert 'Modulus' in ax.get_ylabel() and 'kPa' in ax.get_ylabel()
        elif measurement in ('relaxation', 'creep'):
            assert 't a_x' in ax.get_xlabel()
            assert config.response_name in ax.get_ylabel()
        else:
            assert r'\omega' in ax.get_xlabel()

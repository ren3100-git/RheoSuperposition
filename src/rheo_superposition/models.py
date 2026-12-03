from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
from typing import Any

import pandas as pd

from .templates import CurveTemplate


@dataclass(frozen=True)
class TTSConfig:
    data_path: Path = Path("input_rheology.csv")
    output_dir: Path = Path("tts_output")

    input_delimiter: str = "auto"
    input_scale: str = "linear"
    input_format: str = "stacked_header"

    measurement: str = "dynamic"
    condition_name: str = "Temperature"
    condition_unit: str = "°C"

    shift_mode: str = "both"
    fixed_log10_aT: float = 0.0
    fixed_log10_bT: float = 0.0

    stacked_header_temperature_row: int = 0
    stacked_header_variable_row: int = 1
    stacked_header_trace_row: int = 2
    stacked_header_data_start_row: int = 3
    stacked_header_block_size: int = 3
    stacked_header_expected_vars: tuple[str, ...] = ("w", "G1", "G2")

    omega_col_prefixes: tuple[str, ...] = ("omega", "w")
    omega_col_suffixes: tuple[str, ...] = ("",)
    gp_col_prefixes: tuple[str, ...] = ("G1", "Gp")
    gp_col_suffixes: tuple[str, ...] = ("",)
    gpp_col_prefixes: tuple[str, ...] = ("G2", "Gpp")
    gpp_col_suffixes: tuple[str, ...] = ("",)

    column_case_sensitive: bool = False
    temp_label_strip_suffixes: tuple[str, ...] = ("°C", "℃", "degC", "C")

    T_ref: str = "25"
    log10_aT_bounds: tuple[float, float] = (-6.0, 6.0)
    log10_bT_bounds: tuple[float, float] = (-6.0, 6.0)
    min_overlap_points: int = 5

    # Custom composite loss:
    # rho(x) = b x^4 / ((0.481 c)^2 + |x|^3)
    #          + x^2 / ((0.333 c)^2 + x^2)
    loss_b: float = 0.1
    loss_c: float = 0.5

    save_shifted_data: bool = True


    template: CurveTemplate | None = None
    sequential_scalar_fit: bool = False
    fit_partial_conditions: bool = False
    horizontal_responses: tuple[str, ...] = ()
    vertical_responses: tuple[str, ...] = ()

    def __post_init__(self):
        for bounds in (self.log10_aT_bounds, self.log10_bT_bounds):
            if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
                raise ValueError("Shift bounds must be finite and increasing.")
        if not all(math.isfinite(v) for v in (self.fixed_log10_aT, self.fixed_log10_bT, self.loss_b, self.loss_c)):
            raise ValueError("Fixed shifts and loss parameters must be finite.")
        if self.loss_b <= 0 or self.loss_c <= 0:
            raise ValueError("Loss parameters must be positive.")
        if self.measurement not in {"dynamic", "relaxation", "creep", "custom"}:
            raise ValueError("Unknown measurement type.")
        if self.measurement == "custom" and self.template is None:
            raise ValueError("Create or load a custom template first.")
        if self.template is not None:
            object.__setattr__(self, "condition_name", self.template.condition_name)
            object.__setattr__(self, "condition_unit", self.template.condition_unit)
        if not self.condition_name.strip():
            raise ValueError("Condition name is required.")
        if self.input_scale not in {"linear", "log10", "ln"}:
            raise ValueError("Unknown input scale.")
        if self.min_overlap_points < 4:
            raise ValueError("Minimum overlap must be at least 4.")
        if self.template is not None:
            names = tuple(variable.name for variable in self.template.variables)
            object.__setattr__(self, "stacked_header_block_size", len(names))
            object.__setattr__(self, "stacked_header_expected_vars", names)
        elif self.measurement != "dynamic":
            object.__setattr__(self, "stacked_header_block_size", 2)
            object.__setattr__(self, "stacked_header_expected_vars", ("t", self.response_name))
        if self.condition_name.lower() != "temperature":
            object.__setattr__(self, "temp_label_strip_suffixes", ())

        horizontal, vertical = self.response_options
        if len(set(self.horizontal_responses)) != len(self.horizontal_responses) or not set(self.horizontal_responses) <= set(horizontal):
            raise ValueError("Invalid horizontal fit response.")
        if len(set(self.vertical_responses)) != len(self.vertical_responses) or not set(self.vertical_responses) <= set(vertical):
            raise ValueError("Invalid vertical fit response.")

    @property
    def response_options(self):
        variables = self.stacked_header_expected_vars
        x = self.template.x if self.template else variables[0]
        responses = tuple(name for name in variables if name != x)
        return responses + self.unshifted_fit_responses, responses

    @property
    def unshifted_fit_responses(self):
        dynamic = self.template.dynamic if self.template else self.measurement == "dynamic"
        return ("tan δ",) if dynamic else ()

    @property
    def default_fit_responses(self):
        if self.unshifted_fit_responses:
            return ("tan δ",), self.template.vertical if self.template else ("G1", "G2")
        if self.template:
            return (self.template.horizontal,), self.template.vertical
        return (self.response_name,), (self.response_name,)

    @property
    def response_name(self):
        return "J" if self.measurement == "creep" else "G"

    @property
    def condition_axis_label(self):
        return self.condition_name + (f" ({self.condition_unit})" if self.condition_unit else "")


@dataclass
class AppState:
    config: TTSConfig | None = None
    data: dict[str, dict[str, Any]] | None = None
    trace_map: pd.DataFrame | None = None
    horizontal_shifts: pd.DataFrame | None = None
    vertical_shifts: pd.DataFrame | None = None
    vertical_stale: bool = False
    horizontal_visible: dict[str, bool] = field(default_factory=dict)
    vertical_visible: dict[str, bool] = field(default_factory=dict)

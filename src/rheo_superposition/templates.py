from dataclasses import asdict, dataclass
import json

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Variable:
    name: str
    label: str = ""
    unit: str = ""

    def axis_label(self, factor=""):
        label = self.label or self.name
        return label + factor + (f" ({self.unit})" if self.unit else "")


@dataclass(frozen=True)
class CurveTemplate:
    name: str
    variables: tuple[Variable, ...]
    x: str
    y: tuple[str, ...]
    horizontal: str
    vertical: tuple[str, ...]
    condition_name: str = "Temperature"
    condition_unit: str = "°C"
    dynamic: bool = False

    def __post_init__(self):
        names = [variable.name for variable in self.variables]
        if not self.name.strip() or not self.condition_name.strip():
            raise ValueError("Template and condition names are required.")
        if any(not name or name != name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError("Column names must be unique and nonempty.")
        responses = set(names) - {self.x}
        if self.x not in names or not self.y or not self.vertical:
            raise ValueError("Select an x variable, plotted responses and vertical fit responses.")
        if len(set(self.y)) != len(self.y) or len(set(self.vertical)) != len(self.vertical):
            raise ValueError("Response selections must be unique.")
        if not set(self.y + self.vertical) <= responses:
            raise ValueError("Response selections must refer to columns other than x.")
        if self.dynamic and not {"G1", "G2"} <= responses:
            raise ValueError("A dynamic template requires G1 and G2 responses.")
        if not self.dynamic and self.horizontal not in responses:
            raise ValueError("Select a horizontal fit response.")

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text):
        values = json.loads(text)
        values["variables"] = tuple(Variable(**variable) for variable in values["variables"])
        for key in ("y", "vertical"):
            values[key] = tuple(values[key])
        return cls(**values)

    def variable(self, name):
        return next(variable for variable in self.variables if variable.name == name)


def parse_template_table(raw, config):
    from .readers import build_trace_map_from_stacked_header, convert_to_linear

    template = config.template
    start = config.stacked_header_data_start_row
    if len(raw) <= max(start, config.stacked_header_temperature_row,
                       config.stacked_header_variable_row, config.stacked_header_trace_row):
        raise ValueError("The input requires three header rows and numeric data.")
    traces = build_trace_map_from_stacked_header(raw, config)
    data = {}
    for condition, block in traces.groupby("T_label", sort=False):
        columns = block.set_index("var").source_column_index
        values = {}
        for name, column in columns.items():
            cells = raw.iloc[start:, column].astype("string").str.strip()
            missing = cells.isna() | cells.str.lower().isin(["", "nan"])
            numeric = pd.to_numeric(cells.mask(missing), errors="coerce").to_numpy(dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                linear = convert_to_linear(numeric, config.input_scale)
            invalid = ~missing.to_numpy(dtype=bool) & (~np.isfinite(linear) | (linear <= 0))
            if invalid.any():
                row = int(np.flatnonzero(invalid)[0]) + start + 1
                raise ValueError(f"Condition {condition}, column {name}, row {row}: expected a finite positive value after conversion.")
            values[name] = linear

        observed = np.column_stack([np.isfinite(series) for series in values.values()])
        missing_values = bool(config.fit_partial_conditions
                              and np.any(observed.any(axis=1) & ~observed.all(axis=1)))
        x = np.log10(values[template.x])
        logs = {name: np.log10(series) for name, series in values.items() if name != template.x}
        if template.dynamic:
            horizontal = logs["G2"] - logs["G1"]
        else:
            horizontal = logs[template.horizontal]
        for name, response in [("tan δ" if template.dynamic else template.horizontal, horizontal),
                               *((name, logs[name]) for name in template.vertical)]:
            valid = np.isfinite(x) & np.isfinite(response)
            if not missing_values and np.unique(x[valid]).size < 4:
                raise ValueError(f"Condition {condition}, {name}: at least four distinct paired x values are required.")
        data[condition] = dict(x=x, values=values, log_series=logs, log_horizontal=horizontal,
                               template=template, missing_values=missing_values)
    return data, traces


def template_shifted_dataframe(data, shifts):
    frames = []
    factors = shifts.set_index("T_label")
    for condition, block in data.items():
        row = factors.loc[condition]
        template = block["template"]
        x = block["values"][template.x]
        for name, response in block["values"].items():
            if name == template.x:
                continue
            frames.append(pd.DataFrame(dict(
                condition=condition, x_variable=template.x, response_variable=name,
                x_unit=template.variable(template.x).unit, response_unit=template.variable(name).unit,
                x=x, response=response, a_x=row.aT, b_y=row.bT,
                x_shifted=x * row.aT, response_shifted=response * row.bT,
                success=bool(row.success_aT and row.success_bT),
            )))
    return pd.concat(frames, ignore_index=True)


def fit_horizontal(ref, target, config):
    from .scalar import fit_curve

    def paired(block):
        valid = np.isfinite(block["x"]) & np.isfinite(block["log_horizontal"])
        return dict(x=block["x"][valid], log_response=block["log_horizontal"][valid])

    fit = fit_curve(paired(ref), paired(target), config, fixed_y=0.0, check_alternatives=True)
    return dict(log10_aT=fit["dx"], aT=10.0 ** fit["dx"], loss_aT=fit["loss"],
                success_aT=fit["success"], n_overlap_aT=fit["count"],
                aT_search_lower=config.log10_aT_bounds[0],
                aT_search_upper=config.log10_aT_bounds[1], aT_is_fixed=False,
                diagnostic_aT=fit["diagnostic"])


def fit_vertical(ref, target, log10_aT, config):
    from scipy.optimize import minimize_scalar
    from .losses import custom_composite_loss
    from .shifts import make_cubic_spline

    responses = config.vertical_responses or config.default_fit_responses[1]
    x = target["x"] + log10_aT
    residuals = []
    counts = {}
    for name in responses:
        ref_y = ref["log_series"][name]
        paired = np.isfinite(ref["x"]) & np.isfinite(ref_y)
        if len(np.unique(ref["x"][paired])) < 4:
            counts[name] = 0
            continue
        spline, (lower, upper), _, _ = make_cubic_spline(ref["x"][paired], ref_y[paired])
        y = target["log_series"][name]
        valid = (x >= lower) & (x <= upper) & np.isfinite(y)
        counts[name] = int(valid.sum())
        residuals.append(y[valid] - spline(x[valid]))

    def objective(shift):
        return float(np.mean([custom_composite_loss(series + shift, b=config.loss_b, c=config.loss_c)
                              for series in residuals]))

    bounds = config.log10_bT_bounds
    enough_overlap = min(counts.values()) >= config.min_overlap_points
    shift, loss, success = np.nan, np.inf, False
    if enough_overlap:
        # The composite loss can have several minima for conflicting responses.
        grid = np.linspace(*bounds, 101)
        scores = np.array([objective(value) for value in grid])
        candidates = [(scores[0], grid[0]), (scores[-1], grid[-1])]
        minima = np.flatnonzero((scores[1:-1] <= scores[:-2]) & (scores[1:-1] < scores[2:])) + 1
        for index in minima:
            fit = minimize_scalar(objective, bounds=(grid[index - 1], grid[index + 1]),
                                  method="bounded", options={"xatol": 1e-9})
            if fit.success:
                candidates.append((fit.fun, fit.x))
        loss, shift = min(candidates)
        success = bool(np.isfinite(loss))
    return dict(log10_bT=shift, bT=10.0 ** shift, loss_bT=loss, success_bT=success,
                n_overlap_bT=min(counts.values()), overlap_by_response=json.dumps(counts, ensure_ascii=False),
                bT_search_lower=bounds[0], bT_search_upper=bounds[1], bT_is_fixed=False,
                diagnostic_bT="" if success else "Vertical fit failed. Check overlap for each response.")

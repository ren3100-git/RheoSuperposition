from __future__ import annotations

import numpy as np

from .readers import temp_sort_value


def get_temperature_colors(data: dict[str, dict]) -> dict[str, tuple[float, float, float]]:
    """
    Assign temperature-dependent colors.

    Low temperature  : blue  = (0, 0, 255)
    Middle temperature: green = (0, 170, 0)
    High temperature : red   = (255, 0, 0)
    """
    temps = sorted(data.keys(), key=temp_sort_value)
    values = np.array([temp_sort_value(T) for T in temps], dtype=float)

    blue = np.array([0, 0, 255], dtype=float) / 255.0
    green = np.array([0, 170, 0], dtype=float) / 255.0
    red = np.array([255, 0, 0], dtype=float) / 255.0

    if len(temps) == 1:
        return {T: tuple(green) for T in temps}
    if not np.all(np.isfinite(values)):
        values = np.arange(len(temps), dtype=float)

    vmin = np.min(values)
    vmax = np.max(values)

    if vmax == vmin:
        return {T: tuple(green) for T in temps}

    colors = {}

    for T, v in zip(temps, values):
        p = (v - vmin) / (vmax - vmin)

        if p <= 0.5:
            q = p / 0.5
            color = blue * (1.0 - q) + green * q
        else:
            q = (p - 0.5) / 0.5
            color = green * (1.0 - q) + red * q

        colors[T] = tuple(color)

    return colors


def set_equal_log_decade_aspect(ax) -> None:
    """Make one logarithmic decade occupy the same physical length on x and y."""
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    values = np.asarray([x_min, x_max, y_min, y_max], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        return
    if x_min >= x_max or y_min >= y_max:
        return

    x_decades = float(np.log10(x_max) - np.log10(x_min))
    y_decades = float(np.log10(y_max) - np.log10(y_min))
    if x_decades <= 0 or y_decades <= 0:
        return

    # H / W = y decades / x decades gives identical physical length per decade.
    ax.set_box_aspect(y_decades / x_decades)


def decade_limits(limits, *, logarithmic=True):
    """Round display bounds outward to integer decades in the axis coordinates."""
    lower, upper = limits
    values = np.log10([lower, upper]) if logarithmic else np.asarray([lower, upper])
    start, stop = np.sort(values)
    # Keep existing decade boundaries despite log10 round-off.
    if abs(start - round(start)) < 1e-12:
        start = round(start)
    if abs(stop - round(stop)) < 1e-12:
        stop = round(stop)
    bounds = np.array([np.floor(start), np.ceil(stop)])
    if bounds[0] == bounds[1]:
        bounds[1] += 1
    if logarithmic:
        bounds = np.power(10.0, bounds)
    return tuple(bounds if lower <= upper else bounds[::-1])


def fit_master_curve_view(axes, x_limits):
    """Frame the visible series with a common physical unit per logarithmic decade."""
    x_limits = decade_limits(x_limits)
    x_low, x_high = np.log10(x_limits)
    y_extents = []
    ratios = []
    for ax in axes:
        values = []
        for line in ax.lines:
            x, y = line.get_data()
            visible = np.isfinite(x) & np.isfinite(y) & (y > 0)
            visible &= (x >= x_limits[0]) & (x <= x_limits[1])
            if np.any(visible):
                values.append(np.log10(y[visible]))
        if values:
            low = min(float(v.min()) for v in values)
            high = max(float(v.max()) for v in values)
            padding = max(0.08, 0.05 * (high - low))
            y_extents.append((low - padding, high + padding))
        else:
            y_extents.append(tuple(np.log10(ax.get_ylim())))
        slot = ax.get_position(original=True)
        ratios.append(slot.height * ax.figure.get_figheight() / (slot.width * ax.figure.get_figwidth()))

    # Expand the requested x window only if a visible response needs more y room.
    required_x_span = max((hi - lo) / ratio for (lo, hi), ratio in zip(y_extents, ratios))
    span = max(x_high - x_low, required_x_span)
    center = (x_low + x_high) / 2
    x_view = decade_limits(np.clip([center - span / 2, center + span / 2], -307, 307), logarithmic=False)
    for ax, (lo, hi), ratio in zip(axes, y_extents, ratios):
        center_y = (lo + hi) / 2
        half_height = span * ratio / 2
        y_view = decade_limits(
            np.clip([center_y - half_height, center_y + half_height], -307, 307), logarithmic=False,
        )
        ax.set_xlim(*np.power(10.0, x_view))
        ax.set_ylim(*np.power(10.0, y_view))
        ax.set_aspect("equal", adjustable="box")
        for line in ax.lines:
            line.set_linewidth(max(line.get_linewidth(), 1.15))
            line.set_markersize(3.5)


def balance_preview_axes(gp_ax, tan_ax) -> None:
    """Align widths while preserving equal log-decade lengths and all data."""
    x_min = min(gp_ax.get_xlim()[0], tan_ax.get_xlim()[0])
    x_max = max(gp_ax.get_xlim()[1], tan_ax.get_xlim()[1])
    x_decades = np.log10(x_max) - np.log10(x_min)
    y_logs = [np.log10(ax.get_ylim()) for ax in (gp_ax, tan_ax)]
    # Expand only the display limits; never crop data to achieve the layout.
    gp_aspect = max(0.5, np.diff(y_logs[0])[0] / x_decades,
                    np.diff(y_logs[1])[0] / x_decades / 0.6)
    for ax, limits, aspect in zip((gp_ax, tan_ax), y_logs, (gp_aspect, gp_aspect * 0.6)):
        center = np.mean(limits)
        half_span = x_decades * aspect / 2
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(10 ** (center - half_span), 10 ** (center + half_span))
        set_equal_log_decade_aspect(ax)
    grid = gp_ax.get_subplotspec().get_gridspec()
    if grid is tan_ax.get_subplotspec().get_gridspec() and grid.get_geometry() == (2, 1):
        grid.set_height_ratios((5, 3))
    gp_ax.set_title("Storage / loss modulus", loc="left", fontsize=11)
    tan_ax.set_title("Loss tangent", loc="left", fontsize=11)
    gp_ax.set_xlabel("")
    gp_ax.tick_params(axis="x", labelbottom=False)


def draw_unshifted_preview(gp_ax, tan_ax, data: dict[str, dict] | None, colors=None) -> None:
    """Draw cleaned, unshifted data actually used by the analysis."""
    gp_ax.clear()
    tan_ax.clear()
    tan_ax.set_visible(True)
    gp_ax.set_subplotspec(gp_ax.get_subplotspec().get_gridspec()[0, 0])
    if data and "response" in next(iter(data.values())):
        tan_ax.set_visible(False)
        gp_ax.set_subplotspec(gp_ax.get_subplotspec().get_gridspec()[:, 0])
        colors = colors or get_temperature_colors(data)
        for label, d in data.items():
            gp_ax.plot(d["time"], d["response"], color=colors[label], label=label,
                       marker="o", markersize=2, linewidth=0.9)
        gp_ax.set_xscale("log")
        gp_ax.set_yscale("log")
        gp_ax.set_xlabel(r"$t$ (s)")
        gp_ax.set_ylabel(rf"${d['response_name']}(t)$" + (" (Pa⁻¹)" if d["measurement"] == "creep" else " (Pa)"))
        gp_ax.set_title("Unshifted " + d["measurement"] + " data")
        gp_ax.legend(fontsize=8)
        set_equal_log_decade_aspect(gp_ax)
        return

    for ax in (gp_ax, tan_ax):
        ax.grid(False, which="both")

    if not data:
        gp_ax.set_xscale("log")
        gp_ax.set_yscale("log")
        gp_ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
        gp_ax.set_ylabel(r"$G^{\prime}, G^{\prime\prime}$ (Pa)")
        tan_ax.set_xscale("log")
        tan_ax.set_yscale("log")
        tan_ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
        tan_ax.set_ylabel(r"$\tan\delta$")
        balance_preview_axes(gp_ax, tan_ax)
        return

    colors = colors or get_temperature_colors(data)
    for temperature in sorted(data, key=temp_sort_value):
        d = data[temperature]
        color = colors.get(temperature, (0.5, 0.5, 0.5))
        omega = np.asarray(d["omega"], dtype=float)
        gp = np.asarray(d["Gp"], dtype=float)
        gpp = np.asarray(d["Gpp"], dtype=float)
        tan_delta = np.asarray(d["tan_delta"], dtype=float)

        gp_ax.plot(
            omega, gp, linestyle="-", linewidth=0.9, marker="o", markersize=3.0,
            markerfacecolor="none", markeredgecolor=color, color=color,
        )
        gp_ax.plot(
            omega, gpp, linestyle="-", linewidth=0.9, marker="o", markersize=3.0,
            markerfacecolor=color, markeredgecolor=color, color=color,
        )
        tan_ax.plot(
            omega, tan_delta, linestyle="-", linewidth=0.9, marker="^", markersize=3.0,
            markerfacecolor=color, markeredgecolor=color, color=color,
        )

    gp_ax.set_xscale("log")
    gp_ax.set_yscale("log")
    gp_ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
    gp_ax.set_ylabel(r"$G^{\prime}, G^{\prime\prime}$ (Pa)")

    tan_ax.set_xscale("log")
    tan_ax.set_yscale("log")
    tan_ax.set_xlabel(r"$\omega$ (rad s$^{-1}$)")
    tan_ax.set_ylabel(r"$\tan\delta$")

    for ax in (gp_ax, tan_ax):
        ax.relim()
        ax.autoscale_view()
    balance_preview_axes(gp_ax, tan_ax)


def condition_positions(labels, scale="linear"):
    """Return numerical conditions, or categorical positions on a linear axis."""
    if scale not in {"linear", "log"}:
        raise ValueError("Condition axis scale must be linear or log.")
    values = np.asarray([temp_sort_value(label) for label in labels], dtype=float)
    numeric = bool(np.all(np.isfinite(values)))
    if scale == "log" and (not numeric or np.any(values <= 0)):
        raise ValueError("A logarithmic Condition axis requires positive numeric conditions. Select linear for zero, negative values or text labels.")
    return (values if numeric else np.arange(len(values), dtype=float)), numeric


def configure_condition_axis(ax, labels, scale="linear", axis_label="Condition"):
    """Configure scale, ticks and padded limits without changing the data."""
    positions, numeric = condition_positions(labels, scale)
    # Reset locators too, allowing categorical/linear/log axes to be switched.
    ax.set_xscale(scale)
    ax.set_xlabel(axis_label)
    if len(positions):
        if scale == "log":
            limits = np.log10([np.min(positions), np.max(positions)])
            padding = max(float(np.diff(limits)[0]) * .08, .1)
            ax.set_xlim(10. ** (limits[0] - padding), 10. ** (limits[1] + padding))
        else:
            lower, upper = float(np.min(positions)), float(np.max(positions))
            padding = (upper - lower) * .08 if upper > lower else max(abs(lower)*.08, .5)
            ax.set_xlim(lower - padding, upper + padding)
        if not numeric:
            ax.set_xticks(positions, list(labels))
    return positions


def draw_template_curves(base_ax, region, data, template, colors, *, stage=None, shifts=None,
                         visible=None, selected=None, x_limits=None, unscaled_responses=()):
    """Use one subplot for each response unit, sharing the horizontal scale."""
    from collections import defaultdict
    from matplotlib.lines import Line2D

    figure = base_ax.figure
    for ax in list(figure.axes):
        if getattr(ax, "_template_base_axis", None) is base_ax:
            ax.remove()
    base_ax.clear()
    base_ax.set_box_aspect(None)
    base_ax.set_aspect("auto")
    groups = defaultdict(list)
    horizontal = stage == "horizontal"
    ratio = horizontal and template.dynamic
    names_to_plot = (template.horizontal,) if horizontal else template.y
    if ratio:
        groups[""].append(None)
    else:
        for name in names_to_plot:
            groups[template.variable(name).unit].append(name)
    grid = region.subgridspec(len(groups), 1, hspace=0.12) if len(groups) > 1 else None
    factors = shifts.set_index("T_label") if shifts is not None else None
    markers = ("o", "^", "s", "D", "v", "P", "X")

    for index, (unit, names) in enumerate(groups.items()):
        ax = base_ax if index == 0 else figure.add_subplot(grid[index], sharex=base_ax)
        if index:
            ax._template_base_axis = base_ax
        else:
            ax.set_subplotspec(grid[0] if grid is not None else region)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if x_limits:
            ax.set_xlim(*x_limits)
        if index == len(groups) - 1:
            ax.set_xlabel(template.variable(template.x).axis_label(r" $\times a_x$" if stage else ""))
        else:
            ax.tick_params(labelbottom=False)
        labels = [r"$\tan\delta$"] if ratio else [template.variable(name).label or name for name in names]
        y_label = ", ".join(labels)
        if stage == "vertical":
            y_label += r" $\times b_y$"
        ax.set_ylabel(y_label + (f" ({unit})" if unit else ""))
        if not stage or factors is not None:
            conditions = []
            for condition, block in data.items():
                if visible is not None and not visible.get(condition, True):
                    continue
                conditions.append(condition)
                a, b = (factors.loc[condition, ["aT", "bT"]] if factors is not None else (1.0, 1.0))
                x = block["values"][template.x] * a
                for offset, name in enumerate(names):
                    y = 10.0 ** block["log_horizontal"] if ratio else block["values"][name]
                    if stage in {"vertical", "reference"} and name not in unscaled_responses:
                        y = y * b
                    ax.plot(x, y, color=colors[condition], marker=markers[offset % len(markers)],
                            markersize=3, markevery=max(1, len(x) // 24),
                            linewidth=1.8 if condition == selected else 0.9)
            handles = []
            if index == 0:
                handles = [Line2D([], [], color=colors[c], label=c) for c in conditions]
            if len(names) > 1:
                handles.extend(Line2D([], [], marker=markers[i % len(markers)], color="gray",
                                      linestyle="none", label=label)
                               for i, label in enumerate(labels))
            if handles:
                ax.legend(handles=handles, fontsize=8)

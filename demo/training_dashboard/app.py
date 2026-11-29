"""Replay DeepQExpert trainings recorded by run_training.py: exploration guided by the expert vs. at random.

    python demo/training_dashboard/app.py            # then open http://127.0.0.1:8050

It reads the runs of ``local_data/<env>/DeepQExpert/*/run.json`` (see README.md).
"""
import os
import json
import bisect
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, Patch, ctx, no_update
import dash_bootstrap_components as dbc

# colours: categorical slots 1-4 of the reference palette, in their fixed order (validated together), for the
# variants, status palette for the line loads, neutral inks for the expert zone and the action on the grid
VARIANT_COLOR = {"expert": "#257de0", "baseline": "#f47230", "zone": "#00b894", "oracle": "#f2a600"}
VARIANT_FILL = {"expert": "rgba(37,125,224,0.15)", "baseline": "rgba(244,114,48,0.15)",
                "zone": "rgba(0,184,148,0.15)", "oracle": "rgba(242,166,0,0.15)"}
VARIANT_LABEL = {"expert": "Explores expert actions", "zone": "Explores in the expert zone",
                 "baseline": "Explores at random", "oracle": "Oracle: taught by all the actions"}
ZONE_COLOR = "#666666"
ACTION_COLOR = "#191919"
TEXT, TEXT2, GRIDLINE, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
LOAD_COLOR = {"normal": "#9c9c9c", "warning": "#fbb315", "critical": "#dc3c3d", "off": "#d0d0d0"}
SOURCE_LABEL = {"exploit": "exploited (highest Q-value)",
                "explore_random": "explored: random action",
                "explore_expert": "explored: action proposed by the expert",
                "explore_zone": "explored: random action in the expert zone"}
VARIANTS = ("expert", "zone", "baseline", "oracle")
TEACHER_LABEL = {"expert": "best expert action", "zone": "best action of the expert zone",
                 "oracle": "best of all the actions"}


# ---------------------------------------------------------------------------------------------- data
def find_runs(root):
    runs = {}
    if not os.path.isdir(root):
        return runs
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "run.json")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    info = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if info.get("variant") in VARIANTS:
                info["dir"] = os.path.join(root, name)
                runs[name] = info
    return runs


def _mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0.


@lru_cache(maxsize=256)
def _read_csv(path, mtime):
    return pd.read_csv(path) if mtime else pd.DataFrame()


def read_csv(run, name):
    path = os.path.join(run["dir"], name)
    return _read_csv(path, _mtime(path))


@lru_cache(maxsize=64)
def _read_decisions(path, mtime):
    rows = []
    if mtime:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:  # a line being written
                        pass
    rows.sort(key=lambda r: r["step"])
    return rows


def read_decisions(run):
    path = os.path.join(run["dir"], "decisions.jsonl")
    return _read_decisions(path, _mtime(path))


@lru_cache(maxsize=16)
def _read_grid(path, mtime):
    with open(path) as f:
        return json.load(f)


def read_grid(run):
    path = os.path.join(run["dir"], "grid.json")
    return _read_grid(path, _mtime(path))


def eval_curve(run, x_axis="step"):
    """Mean over the evaluation scenarios of the steps survived by the greedy policy, per evaluation."""
    df = read_csv(run, "eval.csv")
    if df.empty:
        return pd.DataFrame(columns=["x", "survived"])
    curve = df.groupby("step", as_index=False)["survived"].mean()
    if x_axis == "hours":
        windows = read_csv(run, "windows.csv")
        if windows.empty:
            return pd.DataFrame(columns=["x", "survived"])
        steps = np.concatenate([[0], windows["step"].to_numpy()])
        hours = np.concatenate([[0], windows["wall_time"].to_numpy() / 3600.])
        curve = curve[curve["step"] <= steps.max()]
        curve["x"] = np.interp(curve["step"], steps, hours)
    else:
        curve["x"] = curve["step"]
    return curve


def runs_of(runs, study, variant):
    return [r for r in runs.values() if r.get("study") == study and r.get("variant") == variant]


# ---------------------------------------------------------------------------------------------- figures
def base_layout(fig, height=320, **kwargs):
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=10, b=50), plot_bgcolor=SURFACE,
                      paper_bgcolor=SURFACE, font=dict(color=TEXT, size=13), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **kwargs)
    fig.update_xaxes(showgrid=False, linecolor=TEXT2, ticks="outside", tickcolor=TEXT2)
    fig.update_yaxes(gridcolor=GRIDLINE, zeroline=False, linecolor=TEXT2)
    return fig


def empty_figure(message, height=320):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=TEXT2, size=14), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base_layout(fig, height=height)


def convergence_figure(runs, study, x_axis):
    fig = go.Figure()
    reference, rules_reference, max_steps = None, None, None
    for variant in VARIANTS:
        curves = [eval_curve(r, x_axis) for r in runs_of(runs, study, variant)]
        curves = [c for c in curves if not c.empty]
        if not curves:
            continue
        max_steps = curves and runs_of(runs, study, variant)[0].get("eval_max_steps")
        table = pd.concat([c.set_index("step")[["x", "survived"]].rename(columns={"survived": i, "x": f"x{i}"})
                           for i, c in enumerate(curves)], axis=1)
        values = table[[i for i in range(len(curves))]]
        x = table[[f"x{i}" for i in range(len(curves))]].mean(axis=1)
        mean, low, high = values.mean(axis=1), values.min(axis=1), values.max(axis=1)
        n_runs = values.notna().sum(axis=1)
        x_title = "Training step" if x_axis == "step" else "Training time (hours)"
        if len(curves) > 1:
            fig.add_trace(go.Scatter(x=list(x) + list(x[::-1]), y=list(high) + list(low[::-1]), fill="toself",
                                     fillcolor=VARIANT_FILL[variant], line=dict(width=0), hoverinfo="skip",
                                     showlegend=False, legendgroup=variant))
        fig.add_trace(go.Scatter(
            x=x, y=mean, mode="lines+markers", name=f"{VARIANT_LABEL[variant]} ({len(curves)} runs)",
            legendgroup=variant, line=dict(color=VARIANT_COLOR[variant], width=2),
            marker=dict(size=8, color=VARIANT_COLOR[variant], line=dict(color=SURFACE, width=2)),
            customdata=np.stack([low, high, n_runs], axis=-1),
            hovertemplate="%{y:.0f} steps (min %{customdata[0]:.0f}, max %{customdata[1]:.0f},"
                          " %{customdata[2]} runs)<extra>" + VARIANT_LABEL[variant] + "</extra>"))
        if reference is None:
            do_nothing = read_csv(runs_of(runs, study, variant)[0], "eval_do_nothing.csv")
            if not do_nothing.empty:
                reference = float(do_nothing["survived"].mean())
        if rules_reference is None:
            rules_only = read_csv(runs_of(runs, study, variant)[0], "eval_rules.csv")
            if not rules_only.empty:
                rules_reference = float(rules_only["survived"].mean())
        fig.update_xaxes(title=x_title)
    if not fig.data:
        return empty_figure("No evaluation recorded yet for this study")
    if reference is not None:
        fig.add_hline(y=reference, line=dict(color=TEXT2, width=1.5, dash="dash"),
                      annotation_text=f"Do nothing: {reference:.0f}", annotation_position="top left",
                      annotation_font=dict(color=TEXT2))
    if rules_reference is not None:
        fig.add_hline(y=rules_reference, line=dict(color=TEXT2, width=1.5, dash="dot"),
                      annotation_text=f"Rules alone: {rules_reference:.0f}", annotation_position="top right",
                      annotation_font=dict(color=TEXT2))
    title = "Steps survived by the greedy policy"
    if max_steps:
        title += f"<br>(mean over the scenarios, at most {max_steps})"
    fig.update_yaxes(title=title, rangemode="tozero")
    return base_layout(fig, height=360)


def exploration_figure(runs, study):
    fig = go.Figure()
    series = [("expert", "n_explore_expert", "Expert actions: expert", "solid"),
              ("expert", "n_explore_random", "Expert actions: random", "dot"),
              ("zone", "n_explore_expert", "Expert zone: in the zone", "solid"),
              ("zone", "n_explore_random", "Expert zone: random", "dot"),
              ("baseline", "n_explore_random", "At random: random", "dot"),
              ("oracle", "n_explore_random", "Oracle: random", "dot")]
    for variant, column, label, dash in series:
        frames = [read_csv(r, "windows.csv") for r in runs_of(runs, study, variant)]
        frames = [f for f in frames if not f.empty]
        if not frames:
            continue
        table = pd.concat([f.set_index("step")[column].rename(i) for i, f in enumerate(frames)], axis=1)
        window = int(frames[0]["step"].iloc[0])
        mean = table.mean(axis=1)
        fig.add_trace(go.Scatter(x=mean.index, y=mean, mode="lines", name=label,
                                 line=dict(color=VARIANT_COLOR[variant], width=2, dash=dash),
                                 hovertemplate="%{y:.1f}<extra>" + label + "</extra>"))
    if not fig.data:
        return empty_figure("No training step recorded yet")
    fig.update_xaxes(title="Training step")
    fig.update_yaxes(title=f"Explorations per {window} steps<br>(mean over the runs)", rangemode="tozero")
    return base_layout(fig)


def window_figure(runs, study, value, message, y_title, y_range=None):
    """One line per variant (mean over the runs) of ``value(windows)``, a series indexed by the training step"""
    fig = go.Figure()
    for variant in VARIANTS:
        series = []
        for run in runs_of(runs, study, variant):
            windows = read_csv(run, "windows.csv")
            if windows.empty:
                continue
            values = value(windows)
            if values is not None and values.notna().any():
                series.append(values.rename(len(series)))
        if not series:
            continue
        mean = pd.concat(series, axis=1).mean(axis=1).dropna()
        fig.add_trace(go.Scatter(x=mean.index, y=mean, mode="lines", name=VARIANT_LABEL[variant],
                                 line=dict(color=VARIANT_COLOR[variant], width=2),
                                 hovertemplate="%{y:.3g}<extra>" + VARIANT_LABEL[variant] + "</extra>"))
    if not fig.data:
        return empty_figure(message)
    fig.update_xaxes(title="Training step")
    fig.update_yaxes(title=y_title, rangemode="tozero", range=y_range)
    return base_layout(fig)


def teacher_figure(runs, study):
    """Share of the greedy decisions that take the action of the teacher, in the states the rules do not solve"""
    def agreement(windows):
        if "n_teacher_agree" not in windows or not windows["n_exploit_teacher"].fillna(0).any():
            return None
        share = windows["n_teacher_agree"] / windows["n_exploit_teacher"].where(windows["n_exploit_teacher"] > 0)
        return (share * 100).set_axis(windows["step"])
    return window_figure(runs, study, agreement, "No teacher in the states the rules do not solve for this study",
                         "Greedy decisions taking<br>the teacher action (%)", y_range=[0, 105])


def unlabelled_figure(runs, study):
    """Explorations in the states the rules do not solve"""
    def explorations(windows):
        if "n_explore_unlabelled" not in windows or not windows["n_unlabelled"].fillna(0).any():
            return None
        return windows["n_explore_unlabelled"].set_axis(windows["step"])
    return window_figure(runs, study, explorations, "Not recorded for this study",
                         "Explorations per window<br>in the states without rule label")


def rules_figure(runs, study):
    """Share of the greedy decisions that take the action of the rules, when the rules give one"""
    def agreement(windows):
        if "n_rule_agree" not in windows or not windows["n_exploit_labelled"].fillna(0).any():
            return None
        share = windows["n_rule_agree"] / windows["n_exploit_labelled"].where(windows["n_exploit_labelled"] > 0)
        return (share * 100).set_axis(windows["step"])
    return window_figure(runs, study, agreement, "This study does not train with the rules as teacher",
                         "Greedy decisions taking<br>the rule action (%)", y_range=[0, 105])


def q_figure(runs, study):
    """Mean of the highest Q-value of the decisions: above the maximum return, the values have diverged"""
    def q_max(windows):
        if "q_max_mean" not in windows:
            return None
        return windows["q_max_mean"].set_axis(windows["step"])
    return window_figure(runs, study, q_max, "Not recorded for this study (older runs)",
                         "Mean highest Q-value<br>of the decisions")


def zone_figure(runs, study, n_bins=15):
    """Share of the sampled greedy decisions whose action is in the zone of interest of the expert."""
    fig = go.Figure()
    iterations = max([r.get("iterations") or 1 for r in runs.values() if r.get("study") == study] + [1])
    edges = np.linspace(0, iterations, n_bins + 1)
    for variant in VARIANTS:
        per_run = []
        for run in runs_of(runs, study, variant):
            rows = [d for d in read_decisions(run) if d["reason"] == "sample" and d["source"] == "exploit"
                    and d.get("in_zone") is not None]
            if not rows:
                continue
            df = pd.DataFrame({"step": [d["step"] for d in rows], "in_zone": [d["in_zone"] for d in rows]})
            df["bin"] = np.clip(np.digitize(df["step"], edges) - 1, 0, n_bins - 1)
            per_run.append(df.groupby("bin")["in_zone"].agg(["mean", "size"]))
        if not per_run:
            continue
        table = pd.concat([p["mean"].rename(i) for i, p in enumerate(per_run)], axis=1)
        counts = pd.concat([p["size"].rename(i) for i, p in enumerate(per_run)], axis=1).sum(axis=1)
        centers = (edges[:-1] + edges[1:]) / 2
        share = table.mean(axis=1) * 100
        fig.add_trace(go.Scatter(
            x=centers[share.index], y=share, mode="lines+markers", name=VARIANT_LABEL[variant],
            line=dict(color=VARIANT_COLOR[variant], width=2),
            marker=dict(size=8, color=VARIANT_COLOR[variant], line=dict(color=SURFACE, width=2)),
            customdata=counts.loc[share.index],
            hovertemplate="%{y:.0f}% of %{customdata} decisions<extra>" + VARIANT_LABEL[variant] + "</extra>"))
    if not fig.data:
        return empty_figure("No greedy decision on a stressed grid recorded yet")
    fig.update_xaxes(title="Training step")
    fig.update_yaxes(title="Greedy actions in the expert zone (%)", range=[0, 105])
    return base_layout(fig)


def _line_color(rho, status):
    if not status:
        return LOAD_COLOR["off"]
    if rho >= 1.:
        return LOAD_COLOR["critical"]
    if rho >= 0.8:
        return LOAD_COLOR["warning"]
    return LOAD_COLOR["normal"]


def grid_figure(grid, snap, height=430):
    if snap is None:
        return empty_figure("No decision recorded up to this step", height=height)
    layout = grid["sub_layout"]
    if any(p is None for p in layout):  # no layout: substations on a circle
        angles = np.linspace(0, 2 * np.pi, grid["n_sub"], endpoint=False)
        layout = [[float(np.cos(a)) * 300, float(np.sin(a)) * 300] for a in angles]
    xs, ys = np.array([p[0] for p in layout]), np.array([p[1] for p in layout])
    span = max(xs.max() - xs.min(), ys.max() - ys.min(), 1.)
    fig = go.Figure()

    # lines, parallel ones slightly apart
    seen = {}
    for line_id, (sub_or, sub_ex) in enumerate(zip(grid["line_or_to_subid"], grid["line_ex_to_subid"])):
        key = tuple(sorted((sub_or, sub_ex)))
        rank = seen.get(key, 0)
        seen[key] = rank + 1
        x0, y0, x1, y1 = xs[sub_or], ys[sub_or], xs[sub_ex], ys[sub_ex]
        if rank:
            dx, dy = y1 - y0, x0 - x1
            norm = np.hypot(dx, dy) or 1.
            off = 0.015 * span * rank
            x0, x1, y0, y1 = x0 + dx / norm * off, x1 + dx / norm * off, y0 + dy / norm * off, y1 + dy / norm * off
        rho, status = snap["rho"][line_id], snap["line_status"][line_id]
        color = _line_color(rho, status)
        width = 4 if status and rho >= 0.8 else 2
        hover = f"line {line_id} ({grid['name_line'][line_id]})<br>" + (f"load {rho:.0%}" if status else "disconnected")
        fig.add_trace(go.Scatter(x=[x0, (x0 + x1) / 2, x1], y=[y0, (y0 + y1) / 2, y1], mode="lines",
                                 line=dict(color=color, width=width, dash=None if status else "dot"),
                                 hoverinfo="text", hovertext=hover, showlegend=False))
        if status and rho >= 0.8:
            fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"<b>{rho:.0%}</b>", showarrow=False,
                               font=dict(size=11, color=TEXT), bgcolor="rgba(255,255,255,0.85)")

    zone, action = set(snap.get("zone") or []), set(snap.get("action_subs") or [])
    if zone:
        subs = sorted(zone)
        fig.add_trace(go.Scatter(x=xs[subs], y=ys[subs], mode="markers", name="Expert zone",
                                 marker=dict(size=40, color="rgba(102,102,102,0.14)",
                                             line=dict(color=ZONE_COLOR, width=3)),
                                 hoverinfo="text", hovertext=[f"substation {s}: expert zone" for s in subs]))
    others = [s for s in range(grid["n_sub"]) if s not in action]
    fig.add_trace(go.Scatter(x=xs[others], y=ys[others], mode="markers+text", showlegend=False,
                             marker=dict(size=24, color=SURFACE, line=dict(color=TEXT2, width=1.5)),
                             text=[str(s) for s in others], textfont=dict(size=11, color=TEXT),
                             hoverinfo="text", hovertext=[f"substation {s}" for s in others]))
    if action:
        subs = sorted(action)
        fig.add_trace(go.Scatter(x=xs[subs], y=ys[subs], mode="markers+text", name="Changed by the agent",
                                 marker=dict(size=26, color=ACTION_COLOR, line=dict(color=SURFACE, width=2)),
                                 text=[str(s) for s in subs], textfont=dict(size=11, color=SURFACE),
                                 hoverinfo="text", hovertext=[f"substation {s}: changed by the agent" for s in subs]))
    # legend entries for the line loads
    for label, key in (("Line load ≥ 100%", "critical"), ("Line load 80–100%", "warning")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=label,
                                 line=dict(color=LOAD_COLOR[key], width=4)))
    fig.update_xaxes(visible=False, range=[xs.min() - 0.08 * span, xs.max() + 0.08 * span])
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1,
                     range=[ys.min() - 0.08 * span, ys.max() + 0.08 * span])
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=5, b=5), plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                      font=dict(color=TEXT), hovermode="closest",
                      legend=dict(orientation="h", yanchor="top", y=-0.01, x=0.5, xanchor="center"))
    return fig


def decision_card(snap):
    if snap is None:
        return html.P("No decision recorded up to this step.", className="text-muted")
    subs = snap.get("action_subs") or []
    if subs:
        where = ("in the expert zone" if snap.get("in_zone") else
                 f"{snap['distance']} hop(s) from the expert zone" if snap.get("distance") is not None else
                 "the expert has no zone for this state")
        action = f"substation{'s' if len(subs) > 1 else ''} {', '.join(map(str, subs))} ({where})"
    else:
        action = "do nothing"
    before = max(r for r, s in zip(snap["rho"], snap["line_status"]) if s) if any(snap["line_status"]) else None
    after = snap.get("rho_after_max")
    outcome = "game over" if snap.get("done") and after is None else f"{after:.0%}" if after is not None else "?"
    zone_from = {"query": "queried for this decision", "shadow": "computed for the display only"}.get(
        snap.get("zone_from"), "not computed")
    source = snap["source"]
    if source == "explore_expert" and snap.get("guide") == "zone":
        source = "explore_zone"
    decision = SOURCE_LABEL.get(source, source)
    if snap.get("explore_candidates"):
        decision += f" (among {snap['explore_candidates']} actions)"
    items = [
        ("Training step", f"{snap['step']:,} (episode {snap['episode']:,})"),
        ("Scenario", f"{snap.get('chronic')}, time step {snap['t']}"),
        ("Decision", decision),
        ("Action", action),
        ("Max line load", f"{before:.0%} → {outcome}" if before is not None else outcome),
        ("Expert zone", f"{', '.join(map(str, snap['zone'])) or 'none'} ({zone_from})"),
        *([("Rules", rules_text(snap))] if "rule_label" in snap else []),
        ("Exploration", f"ε = {snap['epsilon']:.3f}, ε₂ = {snap['epsilon2']:.2f}"),
    ]
    return html.Dl([el for k, v in items for el in (html.Dt(k, className="col-4 fw-normal text-muted"),
                                                    html.Dd(v, className="col-8 mb-1"))],
                   className="row small mb-0")


def rules_text(snap):
    label, kind = snap.get("rule_label", -1), snap.get("rule_kind")
    if label is None or label < 0:
        text = "no label (the rules do not solve this state)"
    else:
        what = {"revert": "back to the reference topology", "do_nothing": "do nothing"}.get(kind)
        if what is None:
            what = f"the rules do not solve this state; teacher: {TEACHER_LABEL.get(kind, kind)} (action {label})"
        text = what + (", taken" if snap.get("action_id") == label else ", not taken")
    if snap.get("reconnected"):
        text += "; a line was reconnected"
    return text


# ---------------------------------------------------------------------------------------------- app
def make_app(root):
    app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], title="DeepQExpert training replay")

    def studies():
        runs = find_runs(root)
        return runs, sorted({r.get("study") for r in runs.values() if r.get("study")})

    runs0, studies0 = studies()

    def side(variant):
        return dbc.Col(id=f"col-{variant}", children=[
            html.H5(VARIANT_LABEL[variant], style={"color": TEXT, "borderLeft": f"6px solid {VARIANT_COLOR[variant]}",
                                                    "paddingLeft": "8px"}),
            dcc.Graph(id=f"grid-{variant}", config={"displayModeBar": False}),
            html.Div(id=f"card-{variant}"),
        ], md=True)

    filters = dbc.Row([
        dbc.Col([dbc.Label("Study", className="small text-muted mb-0"),
                 dcc.Dropdown(id="study", options=studies0, value=studies0[0] if studies0 else None,
                              clearable=False)], md=3),
        dbc.Col([dbc.Label("Seed to replay", className="small text-muted mb-0"),
                 dcc.Dropdown(id="seed", clearable=False)], md=2),
        dbc.Col([dbc.Label("Decisions shown in the replay", className="small text-muted mb-0"),
                 dcc.Dropdown(id="kinds", clearable=False, value="sample",
                              options=[{"label": "Sampled on a stressed grid (same rule for both)", "value": "sample"},
                                       {"label": "Sampled + every expert exploration", "value": "all"}])], md=4),
        dbc.Col([dbc.Label("Convergence against", className="small text-muted mb-0"),
                 dcc.RadioItems(id="x-axis", value="step", inline=True, inputClassName="me-1",
                                labelClassName="me-3",
                                options=[{"label": "training steps", "value": "step"},
                                         {"label": "training time", "value": "hours"}])], md=3),
    ], className="g-3 mb-3")

    app.layout = dbc.Container([
        html.H3("DeepQExpert: does exploring with the expert make the training converge faster?", className="mt-3"),
        html.P(["Trainings of the same agent on the same scenarios and seeds. When it explores on a stressed grid, "
                "with probability ε₂, ", html.B("the expert-actions agent"), " takes an action proposed by ExpertOp4Grid "
                "and ", html.B("the expert-zone agent"), " a random action among those that change one of the "
                "substations ranked first by the expert; ", html.B("the random agent"),
                " always takes a random action. In the studies with a teacher of the states the rules do not solve, "
                "the expert agents are taught the best action of the expert (or of its zone), ",
                html.B("the oracle"), " the best of all its actions, and the random agent nothing. ",
                html.Span(id="study-info")], className="text-muted"),
        filters,
        dbc.Row(id="tiles", className="g-3 mb-2"),
        html.H5("Convergence", className="mt-2"),
        html.P("The greedy policy (no exploration; with the reconnection of the lines when the study uses this "
               "rule) is evaluated regularly on fixed scenarios. Line: mean over the seeds; band: min–max.",
               className="small text-muted mb-0"),
        dcc.Graph(id="convergence", config={"displayModeBar": False}),
        dbc.Row([
            dbc.Col([html.H6("How the agents explore"),
                     dcc.Graph(id="exploration", config={"displayModeBar": False})], md=6),
            dbc.Col([html.H6("Does the learned policy act where the expert would?"),
                     html.P("Sampled greedy decisions on a stressed grid whose action changes a substation of the "
                            "expert zone.", className="small text-muted mb-0"),
                     dcc.Graph(id="zone", config={"displayModeBar": False})], md=6),
        ]),
        dbc.Row([
            dbc.Col([html.H6("Does the network learn the rules?"),
                     html.P("When the rules give an action (do nothing, or back to the reference topology), share "
                            "of the greedy decisions that take it.", className="small text-muted mb-0"),
                     dcc.Graph(id="rules", config={"displayModeBar": False})], md=6),
            dbc.Col([html.H6("Are the Q-values sound?"),
                     html.P("Values above the maximum return (100 with the margin reward) mean the training "
                            "diverged.", className="small text-muted mb-0"),
                     dcc.Graph(id="qvalues", config={"displayModeBar": False})], md=6),
        ]),
        dbc.Row([
            dbc.Col([html.H6("Where the rules stop: does the network take the teacher's action?"),
                     html.P("In the states the rules do not solve, share of the greedy decisions that take the action "
                            "of the teacher (expert, zone or all the actions).", className="small text-muted mb-0"),
                     dcc.Graph(id="teacher", config={"displayModeBar": False})], md=6),
            dbc.Col([html.H6("Where the rules stop: how much the agents explore"),
                     html.P("Explorations (random or guided) in the states without rule label, per window of steps.",
                            className="small text-muted mb-0"),
                     dcc.Graph(id="unlabelled", config={"displayModeBar": False})], md=6),
        ]),
        html.H5("Replay", className="mt-3"),
        dbc.Row([
            dbc.Col(dbc.Button("▶ Play", id="play", color="primary", size="sm", n_clicks=0), width="auto"),
            dbc.Col(dcc.Slider(id="step", min=0, max=1, value=0, step=1, updatemode="drag",
                               tooltip={"placement": "bottom", "always_visible": True}), className="pt-1"),
        ], className="align-items-center mb-2"),
        html.P("Each side shows the last recorded decision of its agent up to the selected training step.",
               className="small text-muted"),
        dbc.Row([side(v) for v in VARIANTS]),
        dcc.Interval(id="timer", interval=700, disabled=True),
        dcc.Interval(id="refresh", interval=60_000),
        html.Div(className="mb-5"),
    ], fluid=True, style={"maxWidth": "1500px"})

    @app.callback(Output("study", "options"), Output("study", "value"),
                  Input("refresh", "n_intervals"), State("study", "value"))
    def refresh_studies(_, current):
        _, names = studies()
        return names, current if current in names else (names[0] if names else None)

    @app.callback(Output("seed", "options"), Output("seed", "value"), Output("step", "max"), Output("step", "marks"),
                  Output("study-info", "children"), *[Output(f"col-{v}", "style") for v in VARIANTS],
                  Input("study", "value"), State("seed", "value"))
    def select_study(study, current_seed):
        runs, _ = studies()
        selected = [r for r in runs.values() if r.get("study") == study]
        seeds = sorted({r["seed"] for r in selected})
        present = [v for v in VARIANTS if any(r["variant"] == v for r in selected)]
        both = [s for s in seeds if all(any(r["seed"] == s and r["variant"] == v for r in selected) for v in present)]
        options = [{"label": f"seed {s}" + ("" if s in both else " (some variants missing)"), "value": s} for s in seeds]
        seed = current_seed if current_seed in seeds else (both or seeds or [None])[0]
        iterations = max([r.get("iterations") or 1 for r in selected] + [1])
        marks = {int(m): f"{int(m) // 1000}k" for m in np.linspace(0, iterations, 7)}
        unfinished = [r["run_name"] for r in selected if r.get("status") != "finished"]
        info = f"{len(selected)} runs, {iterations:,} training steps each."
        if unfinished:
            info += f" Not finished: {', '.join(unfinished)}."
        styles = [{} if v in present or not present else {"display": "none"} for v in VARIANTS]
        return (options, seed, iterations, marks, info, *styles)

    @app.callback(Output("convergence", "figure"), Output("exploration", "figure"), Output("zone", "figure"),
                  Output("rules", "figure"), Output("qvalues", "figure"),
                  Output("teacher", "figure"), Output("unlabelled", "figure"),
                  Output("tiles", "children"), Input("study", "value"), Input("x-axis", "value"),
                  Input("refresh", "n_intervals"))
    def update_charts(study, x_axis, _):
        runs, _ = studies()
        return (convergence_figure(runs, study, x_axis), exploration_figure(runs, study), zone_figure(runs, study),
                rules_figure(runs, study), q_figure(runs, study), teacher_figure(runs, study),
                unlabelled_figure(runs, study), tiles(runs, study))

    def tiles(runs, study):
        cols = []
        for variant in VARIANTS:
            selected = runs_of(runs, study, variant)
            if not selected:
                continue
            finals, experts, hours = [], [], []
            for run in selected:
                curve = eval_curve(run)
                if not curve.empty:
                    finals.append(curve["survived"].iloc[-1])
                windows = read_csv(run, "windows.csv")
                if not windows.empty:
                    experts.append(int(windows["n_explore_expert"].sum()))
                    hours.append(windows["wall_time"].iloc[-1] / 3600.)
            if not selected:
                continue
            final = f"{np.mean(finals):.0f}" if finals else "–"
            spread = f" ± {np.std(finals):.0f}" if len(finals) > 1 else ""
            body = [html.Div(VARIANT_LABEL[variant], className="small text-muted"),
                    html.Div([html.Span(final, className="fs-3 fw-semibold"),
                              html.Span(f"{spread} steps survived at the last evaluation", className="small ms-1")]),
                    html.Div(f"{np.mean(experts):,.0f} explorations guided by the expert per run · "
                             f"{np.mean(hours):.1f} h of training per run" if experts else "",
                             className="small text-muted")]
            cols.append(dbc.Col(dbc.Card(dbc.CardBody(body), style={
                "borderTop": f"4px solid {VARIANT_COLOR[variant]}"}, className="h-100"), md=True))
        return cols

    @app.callback(Output("convergence", "figure", allow_duplicate=True), Input("step", "value"),
                  State("x-axis", "value"), prevent_initial_call=True)
    def mark_step(step, x_axis):
        patch = Patch()
        patch["layout"]["shapes"] = [] if x_axis != "step" else [dict(
            type="line", x0=step, x1=step, y0=0, y1=1, yref="paper", line=dict(color=TEXT2, width=1, dash="dot"))]
        return patch

    def selected_runs(study, seed):
        runs, _ = studies()
        return {v: next((r for r in runs.values() if r.get("study") == study and r.get("variant") == v
                         and r.get("seed") == seed), None) for v in VARIANTS}

    def decisions(run, kinds):
        rows = read_decisions(run)
        return rows if kinds == "all" else [d for d in rows if d["reason"] == "sample"]

    @app.callback([Output(f"grid-{v}", "figure") for v in VARIANTS] + [Output(f"card-{v}", "children") for v in VARIANTS],
                  Input("study", "value"), Input("seed", "value"), Input("kinds", "value"), Input("step", "value"))
    def replay(study, seed, kinds, step):
        figures, cards = [], []
        for variant, run in selected_runs(study, seed).items():
            if run is None:
                figures.append(empty_figure("No run of this variant for this seed", height=430))
                cards.append(html.Div())
                continue
            rows = decisions(run, kinds)
            idx = bisect.bisect_right([d["step"] for d in rows], step or 0) - 1
            snap = rows[idx] if idx >= 0 else None
            figures.append(grid_figure(read_grid(run), snap))
            cards.append(decision_card(snap))
        return figures + cards

    @app.callback(Output("timer", "disabled"), Output("play", "children"), Input("play", "n_clicks"),
                  State("timer", "disabled"), prevent_initial_call=True)
    def toggle_play(_, disabled):
        return (False, "⏸ Pause") if disabled else (True, "▶ Play")

    @app.callback(Output("step", "value"), Output("timer", "disabled", allow_duplicate=True),
                  Output("play", "children", allow_duplicate=True), Input("timer", "n_intervals"),
                  State("step", "value"), State("step", "max"), State("study", "value"), State("seed", "value"),
                  State("kinds", "value"), prevent_initial_call=True)
    def advance(_, step, max_step, study, seed, kinds):
        steps = sorted({d["step"] for run in selected_runs(study, seed).values() if run is not None
                        for d in decisions(run, kinds)})
        idx = bisect.bisect_right(steps, step or 0)
        if idx >= len(steps):
            return no_update, True, "▶ Play"
        return steps[idx], no_update, no_update

    return app


def main():
    parser = argparse.ArgumentParser(description="Replay DeepQExpert trainings recorded by run_training.py")
    parser.add_argument("--env_name", default="l2rpn_case14_sandbox")
    parser.add_argument("--runs_dir", default=None,
                        help="default: local_data/<env_name>/DeepQExpert (see EXPERTAGENT_LOCAL_DATA)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    root = args.runs_dir
    if root is None:
        from ExpertAgent.utils.local_data import get_local_data_dir
        root = os.path.join(get_local_data_dir(create=False), args.env_name, "DeepQExpert")
    print(f"Runs read from {root}")
    make_app(root).run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()

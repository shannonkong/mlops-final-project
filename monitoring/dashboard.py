"""Monitoring dashboard (Streamlit): what the model saw, how it did, and what the alert rules said.

Reads what ``src.monitor`` writes (monitoring/reports/history.parquet, alerts.jsonl and one
summary.json per batch) and shows it live: the page re-reads the files every few seconds, so a batch
scored from the command line appears on its own. The sidebar also has demo controls that score the
holdout through the deployed API right here, clean or with one of the scenarios from
monitoring/corrupt.py, and run the monitor on the result.

Run locally (from the repo root, with the API up):
    streamlit run monitoring/dashboard.py
Under Docker Compose it is the ``monitoring`` service: http://localhost:8501

Chart conventions: one y-axis per chart; a legend plus direct labels whenever there is more than one
series; status colours (green, yellow, orange, red) are reserved for the alert tiers and always come
with an icon and a word, never colour alone.
"""

from __future__ import annotations

import json
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from monitoring import corrupt, validate_holdout
from src import alerts as alert_rules
from src import monitor
from src.ingest import REPO_ROOT

load_dotenv(REPO_ROOT / ".env")
API_URL = os.getenv("API_URL") or validate_holdout.default_api_url()
REFERENCE_META = monitor.REFERENCE_PATH.with_name("reference.meta.json")

# Colours (validated reference palette): three categorical slots and the fixed status set.
SERIES = {"batch": "#257de0", "validation": "#f47230", "baseline": "#00b894"}
STATUS = {"OK": "#0aac23", "NOTICE": "#fbb315", "WARNING": "#f18a59", "CRITICAL": "#dc3c3d"}
ICON = {"OK": "✅", "NOTICE": "ℹ️", "WARNING": "⚠️", "CRITICAL": "⛔"}
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
LEVEL_ORDER = ["OK", "NOTICE", "WARNING", "CRITICAL"]

st.set_page_config(page_title="Netflix Top 10 survival: monitoring", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------------------------
# Reading what the monitor wrote
# --------------------------------------------------------------------------------------------
def load_history() -> pd.DataFrame:
    if not monitor.HISTORY_PATH.exists():
        return pd.DataFrame()
    h = pd.read_parquet(monitor.HISTORY_PATH)
    h["monitored_at"] = pd.to_datetime(h["monitored_at"], utc=True)
    h["alert_level"] = h["alert_level"].fillna("OK")
    return h.sort_values("monitored_at").reset_index(drop=True)


def load_summary(batch_id: str) -> dict | None:
    path = monitor.REPORTS_DIR / batch_id / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_alerts() -> pd.DataFrame:
    if not monitor.ALERTS_PATH.exists():
        return pd.DataFrame()
    lines = [json.loads(line) for line in monitor.ALERTS_PATH.read_text().splitlines() if line.strip()]
    return pd.DataFrame(lines)


def reference_meta() -> dict:
    return json.loads(REFERENCE_META.read_text()) if REFERENCE_META.exists() else {}


@st.cache_data(ttl=10, show_spinner=False)
def api_status(url: str) -> dict:
    """Health and model info from the API; cached briefly so the page doesn't hammer the service."""
    try:
        health = requests.get(f"{url}/health", timeout=3).json()
        model = requests.get(f"{url}/model", timeout=3)
        return {"up": True, "model_loaded": health.get("model_loaded", False),
                "model": model.json() if model.status_code == 200 else None}
    except requests.RequestException as exc:
        return {"up": False, "error": str(exc)[:120]}


# --------------------------------------------------------------------------------------------
# Small building blocks
# --------------------------------------------------------------------------------------------
def badge(level: str) -> str:
    """The alert tier as icon + word on its status colour (never colour alone)."""
    fg = "#0b0b0b" if level == "NOTICE" else "#ffffff"
    return (f'<span style="background:{STATUS[level]};color:{fg};padding:4px 12px;border-radius:6px;'
            f'font-weight:600;font-size:1.05rem">{ICON[level]} {level}</span>')


def fmt(x, digits=4, default="n/a") -> str:
    return default if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{digits}f}"


def batch_label(row: pd.Series) -> str:
    return f"{row['scenario']} · {row['monitored_at']:%b %d %H:%M}"


def styled(chart):
    """Recessive chrome: hairline grid, grey axis text, no frame, grey legend text."""
    return (chart.configure_axis(gridColor=GRID, domainColor="#c2c2c2", labelColor=INK_2, titleColor=INK_2)
            .configure_view(strokeWidth=0).configure_legend(labelColor=INK_2, titleColor=INK_2))


def run_demo(scenario: str) -> None:
    """Score the holdout through the API (clean or corrupted) and monitor the result; never crash the page."""
    try:
        with st.spinner(f"Sending the holdout to {API_URL} as '{scenario}' and running the monitor..."):
            path, scoring = validate_holdout.run(scenario, API_URL)
            summary = monitor.monitor_batch(path)
        st.session_state["last_demo"] = {
            "batch_id": summary["batch_id"], "level": summary["alert_level"], "rejected": scoring["rejected_share"],
            "pr_auc": scoring["pr_auc"], "alerts": ", ".join(f"{a['rule']} {a['level']}" for a in summary["alerts"]) or "none",
        }
        st.session_state["selected_batch"] = summary["batch_id"]
    except FileNotFoundError as exc:
        st.session_state["last_demo"] = {"error": f"{exc}"}
    except requests.RequestException as exc:
        st.session_state["last_demo"] = {"error": f"The API at {API_URL} did not answer: {exc}"}
    except Exception as exc:  # noqa: BLE001  a demo click must never take the dashboard down
        st.session_state["last_demo"] = {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------------------------
# Sidebar: live status and demo controls
# --------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Demo controls")
    status = api_status(API_URL)
    if status["up"] and status.get("model"):
        m = status["model"]
        st.success(f"API up at {API_URL}\n\nServing **{m['name']}** v{m['version']} "
                   f"(semver {m.get('semver') or 'n/a'}, {m['source']})")
    elif status["up"]:
        st.warning(f"API up at {API_URL}, but no model is loaded yet")
    else:
        st.error(f"API not reachable at {API_URL}\n\n{status.get('error', '')}")

    st.caption("Each button sends the 20 holdout weeks (800 titles) to the deployed API, one request per week, "
               "then runs the Evidently reports and the alert rules on the answers.")
    if st.button("Send clean holdout", type="primary", width="stretch", disabled=not status["up"]):
        run_demo("clean")
        st.rerun()
    st.markdown("**Drift scenarios** (monitoring/corrupt.py)")
    for name in corrupt.SCENARIOS:
        if st.button(name, help=corrupt.DESCRIPTIONS[name], width="stretch", disabled=not status["up"]):
            run_demo(name)
            st.rerun()

    if "last_demo" in st.session_state:
        last = st.session_state["last_demo"]
        if "error" in last:
            st.error(last["error"])
        else:
            st.info(f"**{last['batch_id']}**\n\n{ICON[last['level']]} {last['level']} · rejected {last['rejected']:.0%} · "
                    f"PR-AUC {fmt(last['pr_auc'])}\n\nAlerts: {last['alerts']}")

    st.divider()
    live = st.toggle("Live refresh (every 5 s)", value=True)
    if st.button("Refresh now", width="stretch"):
        st.rerun()


# --------------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------------
st.title("Netflix Top 10 survival: model monitoring")
meta = reference_meta()
if meta:
    st.caption(f"Reference: {meta['rows']:,} training rows ({meta['weeks'][0]} to {meta['weeks'][1]}), champion v{meta['model_version']}, "
               f"out-of-fold PR-AUC {meta['oof_pr_auc']}. Drift is measured against the weeks since the June 2023 metric switch. "
               f"Thresholds: Wasserstein / Jensen-Shannon distance 0.1; see the rule table at the bottom.")
else:
    st.warning("No reference set yet: run `python -m monitoring.build_reference` (needs the MLflow server and a champion).")


# --------------------------------------------------------------------------------------------
# The live part: everything that reads the monitor's files
# --------------------------------------------------------------------------------------------
@st.fragment(run_every="5s" if live else None)
def live_panel() -> None:
    history = load_history()
    if history.empty:
        st.info("No monitored batch yet. Click **Send clean holdout** in the sidebar, or run "
                "`python -m monitoring.validate_holdout` and `python -m src.monitor`.")
        return

    # ---- batch selector (newest first; a demo click pre-selects its batch)
    history["label"] = history.apply(batch_label, axis=1)
    newest_first = history.iloc[::-1]
    options = list(newest_first["batch_id"])
    default = st.session_state.get("selected_batch", options[0])
    index = options.index(default) if default in options else 0
    selected = st.selectbox("Batch", options, index=index, format_func=lambda b: newest_first.set_index("batch_id").loc[b, "label"])
    st.session_state["selected_batch"] = selected
    summary = load_summary(selected) or {}
    row = history.set_index("batch_id").loc[selected]
    scenario = row["scenario"]
    st.markdown(f"**Scenario `{scenario}`**: {corrupt.DESCRIPTIONS.get(scenario, '')}")

    # ---- KPI tiles
    drift, pred, perf = (summary.get(k) or {} for k in ("drift", "prediction_drift", "performance"))
    level = summary.get("alert_level", "OK")
    val_ref = summary.get("val_pr_auc_reference")
    c = st.columns(7)
    c[0].markdown("**Alert level**")
    c[0].markdown(badge(level), unsafe_allow_html=True)
    c[1].metric("Rows accepted", f"{summary.get('rows_scored', 0):,} / {summary.get('rows', 0):,}",
                f"{summary.get('rejected_share', 0):.0%} rejected", delta_color="inverse" if summary.get("rejected_share") else "off")
    n_mon = len(drift.get("monitored_columns", monitor.MONITORED_COLUMNS))
    c[2].metric("Features drifted", f"{drift.get('drifted_count', 'n/a')} / {n_mon}",
                ", ".join(drift.get("drifted_columns", [])) or "none", delta_color="off")
    pr = perf.get("pr_auc")
    c[3].metric("PR-AUC (batch)", fmt(pr), None if pr is None or val_ref is None else f"{pr - val_ref:+.4f} vs validation",
                delta_color="normal")
    c[4].metric("Rank-rule baseline", fmt(perf.get("baseline_pr_auc")),
                None if pr is None else f"{perf.get('pr_auc_lift_over_baseline', 0):+.4f} model lift", delta_color="normal")
    c[5].metric("Prediction drift", fmt(pred.get("score")),
                f"mean shift {pred.get('mean_shift'):+.3f}" if pred.get("mean_shift") is not None else None, delta_color="off")
    c[6].metric("Calibration gap", fmt(perf.get("calibration_gap"), 3),
                f"survival rate {fmt(perf.get('survival_rate'), 3)}" if perf else None, delta_color="off")

    # ---- alerts for this batch
    st.subheader("Alerts for this batch")
    fired = summary.get("alerts") or []
    if fired:
        table = pd.DataFrame(fired)[["rule", "level", "message", "value", "threshold", "action"]]
        table.insert(1, "", table["level"].map(ICON))
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"value": st.column_config.TextColumn(width="small"),
                                    "threshold": st.column_config.TextColumn(width="small")})
    else:
        st.markdown(f"{ICON['OK']} No rule fired.")

    # ---- per-feature drift and the history, side by side
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Feature drift distance")
        cols = drift.get("columns") or {}
        if cols:
            fd = pd.DataFrame([{"feature": k, "distance": v["score"] or 0.0, "threshold": v["threshold"],
                                "state": "excluded" if k in drift.get("excluded_columns", []) else ("drifted" if v["drifted"] else "within threshold")}
                               for k, v in cols.items()])
            bars = alt.Chart(fd).mark_bar(cornerRadiusEnd=4, size=14).encode(
                y=alt.Y("feature:N", sort=list(cols), title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("distance:Q", title="distance to reference (Wasserstein / Jensen-Shannon)",
                        scale=alt.Scale(domainMin=0)),
                color=alt.Color("state:N", title=None,
                                scale=alt.Scale(domain=["within threshold", "drifted", "excluded"],
                                                range=[SERIES["batch"], STATUS["CRITICAL"], "#c2c2c2"]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["feature", alt.Tooltip("distance:Q", format=".3f"), "threshold", "state"],
            )
            rule = alt.Chart(pd.DataFrame({"t": [0.1]})).mark_rule(color=INK_2, strokeDash=[4, 4]).encode(x="t:Q")
            st.altair_chart(styled((bars + rule).properties(height=330)), width="stretch")
            st.caption("Dashed line: the 0.1 threshold. `week_of_year` is measured but excluded from the count "
                       "(a 20-week batch always drifts against the calendar).")
        else:
            st.markdown("No drift report: every request in this batch was rejected.")

    with right:
        st.subheader("Across batches")
        h = history.copy()
        h["order"] = range(len(h))
        # PR-AUC: batch vs the two fixed references (one axis, legend + direct labels)
        lines = pd.concat([
            pd.DataFrame({"order": h["order"], "label": h["label"], "series": "batch PR-AUC", "value": h["pr_auc"]}),
            pd.DataFrame({"order": h["order"], "label": h["label"], "series": "validation PR-AUC", "value": h["val_pr_auc_reference"]}),
            pd.DataFrame({"order": h["order"], "label": h["label"], "series": "rank-rule baseline", "value": h["baseline_pr_auc"]}),
        ]).dropna(subset=["value"])
        colour = alt.Color("series:N", title=None,
                           scale=alt.Scale(domain=["batch PR-AUC", "validation PR-AUC", "rank-rule baseline"],
                                           range=[SERIES["batch"], SERIES["validation"], SERIES["baseline"]]),
                           legend=alt.Legend(orient="top"))
        x = alt.X("order:O", title=None, axis=alt.Axis(labelExpr="''"))
        pr_lines = alt.Chart(lines).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60)).encode(
            x=x, y=alt.Y("value:Q", title="PR-AUC", scale=alt.Scale(zero=False)), color=colour,
            tooltip=["label", "series", alt.Tooltip("value:Q", format=".4f")])
        last = lines.groupby("series").tail(1)
        labels = alt.Chart(last).mark_text(align="left", dx=8, color=INK_2).encode(x=x, y="value:Q", text="series:N")
        st.altair_chart(styled((pr_lines + labels).properties(height=200)), width="stretch")

        # Drifted features per batch, coloured by the batch's alert tier (icon + word in the tooltip and the table below)
        h["tier"] = h["alert_level"].map(lambda lv: f"{ICON[lv]} {lv}")
        drift_bars = alt.Chart(h).mark_bar(cornerRadiusEnd=4, size=18).encode(
            x=alt.X("order:O", title="batches, oldest to newest", axis=alt.Axis(labelExpr="''")),
            y=alt.Y("drifted_count:Q", title="features drifted (of 11)"),
            color=alt.Color("alert_level:N", title="alert tier", scale=alt.Scale(domain=LEVEL_ORDER, range=[STATUS[k] for k in LEVEL_ORDER]),
                            legend=alt.Legend(orient="top")),
            tooltip=["label", "tier", "drifted_count", alt.Tooltip("rejected_share:Q", format=".0%"), "alert_rules"])
        st.altair_chart(styled(drift_bars.properties(height=170)), width="stretch")

    # ---- the batch table (the table view for the charts above)
    st.subheader("Batch history")
    show = history.iloc[::-1][["label", "alert_level", "rejected_share", "drifted_count", "drifted_columns", "prediction_drift_score",
                               "pr_auc", "val_pr_auc_reference", "baseline_pr_auc", "calibration_gap", "alert_rules"]].copy()
    show.insert(1, "", show["alert_level"].map(ICON))
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"rejected_share": st.column_config.NumberColumn("rejected", format="percent"),
                                "prediction_drift_score": st.column_config.NumberColumn("pred. drift", format="%.3f"),
                                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                                "val_pr_auc_reference": st.column_config.NumberColumn("validation", format="%.4f"),
                                "baseline_pr_auc": st.column_config.NumberColumn("baseline", format="%.4f"),
                                "calibration_gap": st.column_config.NumberColumn("calib. gap", format="%.3f")})


live_panel()


# --------------------------------------------------------------------------------------------
# Evidently reports for the selected batch (loaded on demand: each file is a few MB)
# --------------------------------------------------------------------------------------------
st.subheader("Evidently reports")
selected = st.session_state.get("selected_batch")
report_dir = monitor.REPORTS_DIR / selected if selected else None
available = {name: report_dir / f"{name}.html" for name in ("data_drift", "prediction_drift", "performance")} if report_dir else {}
available = {k: v for k, v in available.items() if v.exists()}
if available:
    which = st.radio("Report", list(available), horizontal=True, format_func=lambda k: k.replace("_", " "))
    if st.toggle("Show the report", value=False, help="Renders Evidently's full interactive report for the selected batch"):
        components.html(available[which].read_text(), height=1000, scrolling=True)
else:
    st.caption("No Evidently report for this batch (every request was rejected, or nothing has been monitored yet).")


# --------------------------------------------------------------------------------------------
# The rules, with their thresholds
# --------------------------------------------------------------------------------------------
with st.expander("Alert rules and thresholds"):
    rows = []
    for key, value in alert_rules.THRESHOLDS.items():
        rule, _, what = key.partition("_")
        rows.append({"rule": rule, "what": what.replace("_", " "), "threshold": str(value)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.markdown(
        "Tiers: ℹ️ **NOTICE** (any non-core feature drifted; shown here, no issue) · ⚠️ **WARNING** (3+ features, prediction "
        "drift, PR-AUC below validation, calibration, survival rate, pipeline checks) · ⛔ **CRITICAL** (core feature "
        f"{', '.join(alert_rules.CORE_FEATURES)}; 5+ features; broken invariants; PR-AUC below the rank-rule baseline; "
        "rejected requests). Thresholds were calibrated on the clean holdout: see monitoring/PLAN.md, section 7.2."
    )
    all_alerts = load_alerts()
    if not all_alerts.empty:
        st.markdown(f"**Alert log** ({len(all_alerts)} lines in `monitoring/reports/alerts.jsonl`)")
        st.dataframe(all_alerts.iloc[::-1][["batch_id", "scenario", "rule", "level", "message"]], hide_index=True, width="stretch")

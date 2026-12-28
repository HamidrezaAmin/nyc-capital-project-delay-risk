"""Dashboard for the NYC capital project watch list. Start with: streamlit run app.py"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from evaluate import score  # noqa: E402

BANDS = ["under 20%", "20 to 40%", "40 to 60%", "60 to 80%", "over 80%"]
MODELS = {"baseline": "Agency and phase rule", "schedule only": "XGBoost, schedule only",
          "schedule and budget": "XGBoost, schedule and budget"}

st.set_page_config(page_title="NYC project delay risk", layout="wide")


@st.cache_data
def load():
    projects = pd.read_csv(ROOT / "Data/watch_list.csv", dtype={"pid": str}, parse_dates=["finish", "data_date"])
    past = pd.read_csv(ROOT / "Data/final_predictions.csv", dtype={"pid": str, "snapshot": str})
    history = pd.read_csv(ROOT / "Data/history.csv", dtype={"pid": str}, parse_dates=["finish", "data_date"])
    return projects, past, history


projects, past, history = load()

st.title("Which NYC construction projects may be delayed?")
st.write("**Risk** is the predicted chance that a project's forecast finish moves more than 90 days later "
         "within about 12 months. Newest data: September 2026 snapshot.")

list_tab, trust_tab = st.tabs(["Watch list", "How reliable is it?"])

with list_tab:
    left, middle, right = st.columns([2, 2, 1])
    agencies = left.multiselect("Agency", sorted(projects["agency"].unique()), placeholder="All agencies")
    phases = middle.multiselect("Phase", ["Design", "Construction Procurement", "Construction"],
                                placeholder="All phases")
    lowest = right.slider("Lowest risk to show", 0, 100, 0, step=5, format="%d%%")

    shown = projects[projects["risk"] >= lowest / 100]
    if agencies:
        shown = shown[shown["agency"].isin(agencies)]
    if phases:
        shown = shown[shown["phase"].isin(phases)]

    if shown.empty:
        st.info("No project matches these filters.")
    else:
        a, b, c = st.columns(3)
        a.metric("Projects shown", f"{len(shown):,}")
        b.metric("Risk over 80%", f"{(shown['risk'] > 0.8).sum():,}")
        c.metric("Median risk", f"{shown['risk'].median():.0%}")

        view = shown.assign(risk=shown["risk"] * 100, slipped_before=shown["slipped_before"] * 100,
                            budget=shown["budget"] / 1e6)
        picked = st.dataframe(
            view[["name", "agency", "phase", "finish", "budget", "risk", "rank_in_agency", "slipped_before", "main_reasons"]],
            hide_index=True, height=390, on_select="rerun", selection_mode="single-row",
            column_config={
                "name": st.column_config.TextColumn("Project", width="medium"),
                "agency": "Agency", "phase": "Phase",
                "finish": st.column_config.DateColumn("Forecast finish", format="MMM YYYY"),
                "budget": st.column_config.NumberColumn(
                    "Budget", format="$%.1fM", help="Some projects share one budget line, so do not add these amounts"),
                "risk": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0, max_value=100),
                "rank_in_agency": st.column_config.NumberColumn(
                    "Rank in agency", help="1 is the highest risk among the projects of the same agency"),
                "slipped_before": st.column_config.NumberColumn(
                    "Really slipped before", format="%.0f%%",
                    help="Share of projects in the same risk band that really slipped in past tests"),
                "main_reasons": st.column_config.TextColumn(
                    "What else raises the risk", width="large",
                    help="Reasons besides agency and phase. They explain the prediction and are not proven causes."),
            })

        rows = picked.selection.rows
        project = shown.iloc[rows[0] if rows and rows[0] < len(shown) else 0]
        st.subheader(f"How the expected finish moved: {project['name']}")
        st.caption("Select a row in the table to see another project. If the line goes up, the finish moved later.")
        dates = history[history["pid"] == project["pid"]]
        steps = alt.Chart(dates).encode(
            x=alt.X("data_date:T", title="Date of the city data", axis=alt.Axis(format="%b %Y", tickCount=6)),
            y=alt.Y("finish:T", title="Expected finish", axis=alt.Axis(format="%b %Y", tickCount=5),
                    scale=alt.Scale(padding=20)),
            tooltip=[alt.Tooltip("data_date:T", title="City data from", format="%b %d, %Y"),
                     alt.Tooltip("finish:T", title="Expected finish", format="%b %d, %Y")])
        st.altair_chart((steps.mark_line(interpolate="step-after", strokeWidth=2, color="#257de0")
                         + steps.mark_point(filled=True, size=90, color="#257de0", opacity=1)).properties(height=260),
                        width="stretch")

with trust_tab:
    past["band"] = pd.cut(past["schedule and budget"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=BANDS)
    record = (past.groupby("band", observed=False)
                  .agg(cases=("slipped", "size"), predicted=("schedule and budget", "mean"), actual=("slipped", "mean"))
                  .reset_index().astype({"band": str}))
    average = past["slipped"].mean()

    st.subheader("Higher predicted risk meant more real delays")
    st.write(f"Share of projects that really slipped, by predicted risk. {len(past):,} past forecasts, "
             "each predicted with older data only.")

    base = alt.Chart(record).encode(x=alt.X("band:N", sort=BANDS, title="Predicted risk",
                                            axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(size=24, cornerRadiusEnd=4, color="#257de0").encode(
        y=alt.Y("actual:Q", title="Really slipped", axis=alt.Axis(format="%", tickCount=5),
                scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("band:N", title="Predicted risk"), alt.Tooltip("actual:Q", title="Really slipped", format=".1%"),
                 alt.Tooltip("predicted:Q", title="Average prediction", format=".1%"),
                 alt.Tooltip("cases:Q", title="Past forecasts", format=",")])
    labels = base.mark_text(dy=-9, color="#191919", fontSize=13).encode(
        y="actual:Q", text=alt.Text("actual:Q", format=".0%"))
    line_data = pd.DataFrame({"y": [average], "text": [f"All forecasts: {average:.0%}"]})
    line = alt.Chart(line_data).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color="#666666").encode(y="y:Q")
    line_text = alt.Chart(line_data).mark_text(align="left", dx=4, dy=-8, color="#666666", fontSize=12).encode(
        x=alt.value(0), y="y:Q", text="text:N")
    st.altair_chart((bars + line + labels + line_text).properties(height=320, width=760), width="content")
    st.caption("The model is too confident at both ends. Low-risk projects slipped more often than predicted, "
               "and high-risk projects slipped less often.")

    st.subheader("Comparison with a simple rule")
    table = pd.DataFrame({name: score(past, column).mean() for column, name in MODELS.items()}).T
    table = table[["brier", "auc_inside_agency", "hits_in_top"]].rename(columns={
        "brier": "Error (lower is better)", "auc_inside_agency": "Ranking inside one agency (0.5 = guessing)",
        "hits_in_top": "Real delays in the top 100"})
    st.dataframe(table.style.format({table.columns[0]: "{:.3f}", table.columns[1]: "{:.3f}", table.columns[2]: "{:.0f}"}))
    st.markdown("- The list helps to decide which project to check first. It does not explain why a project is late.\n"
                "- It was not shown to work for completely new projects.\n"
                "- This is an independent student project. It is not connected to the City of New York.")

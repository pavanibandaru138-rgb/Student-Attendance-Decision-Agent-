"""
Student Attendance Decision Agent (Streamlit)
---------------------------------------------
An interactive, local-only attendance analytics and decision-support app.
Combines exact threshold recovery math with a scikit-learn RandomForest risk
classifier to flag at-risk students and prescribe next-best interventions.
"""

import pandas as pd
import streamlit as st

from agent import AttendanceDecisionAgent
from data_generator import load_attendance_data

st.set_page_config(
    page_title="Student Attendance Decision Agent",
    page_icon="🎓",
    layout="wide",
)


def init_state() -> None:
    if "attendance_df" not in st.session_state:
        st.session_state.attendance_df = load_attendance_data()


def main() -> None:
    init_state()
    df: pd.DataFrame = st.session_state.attendance_df

    st.title("🎓 Student Attendance Decision Agent")
    st.caption("ML risk scoring + threshold recovery math for proactive attendance decisions.")

    with st.sidebar:
        st.header("Policy Settings")
        threshold_pct = st.slider("Required Attendance (%)", min_value=60, max_value=90, value=75, step=1)
        course_options = ["All"] + sorted(df["course"].unique().tolist())
        selected_course = st.selectbox("Filter by Course", course_options)

        st.divider()
        uploaded = st.file_uploader("Upload Custom CSV (optional)", type=["csv"])
        if uploaded is not None:
            try:
                custom_df = pd.read_csv(uploaded)
                required = {
                    "student_id", "name", "course", "total_classes",
                    "classes_attended", "classes_remaining",
                    "recent_absences_14d", "medical_leave_days", "avg_quiz_score",
                }
                if required.issubset(set(custom_df.columns)):
                    st.session_state.attendance_df = custom_df
                    df = custom_df
                    st.success("Loaded custom CSV dataset.")
                else:
                    st.error(f"Missing columns: {sorted(required - set(custom_df.columns))}")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    # Train & run decision agent
    agent = AttendanceDecisionAgent(target_threshold=threshold_pct / 100.0)
    agent.fit(df)
    evaluated = agent.evaluate_cohort(df)

    if selected_course != "All":
        view_df = evaluated[evaluated["course"] == selected_course].copy()
    else:
        view_df = evaluated.copy()

    # Summary KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students Analyzed", len(view_df))
    c2.metric("Average Attendance", f"{view_df['attendance_pct'].mean():.1f}%" if not view_df.empty else "0.0%")
    c3.metric("High Risk / Critical", int(view_df["risk_tier"].isin(["High Risk", "Critical"]).sum()))
    c4.metric("On Track", int((view_df["risk_tier"] == "On Track").sum()))

    tab_board, tab_sim, tab_charts = st.tabs(["📋 Action Dashboard", "🔮 What-If Simulator", "📊 Cohort Insights"])

    with tab_board:
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            options=["Critical", "High Risk", "Watchlist", "On Track"],
            default=["Critical", "High Risk", "Watchlist", "On Track"],
        )
        filtered = view_df[view_df["risk_tier"].isin(tier_filter)]

        display_cols = [
            "student_id", "name", "course", "attendance_pct",
            "risk_probability", "risk_tier", "classes_needed_for_target",
            "safe_skips_remaining", "recommended_action",
        ]
        st.dataframe(
            filtered[display_cols].round(1),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="⬇️ Download Decision Report (CSV)",
            data=filtered.to_csv(index=False),
            file_name="attendance_decision_report.csv",
            mime="text/csv",
        )

    with tab_sim:
        st.subheader("Simulate Future Attendance for a Student")
        if view_df.empty:
            st.info("No students match the selected filter.")
        else:
            student_label = st.selectbox(
                "Select Student",
                options=view_df["student_id"] + " — " + view_df["name"],
            )
            chosen_id = student_label.split(" — ")[0]
            srow = view_df[view_df["student_id"] == chosen_id].iloc[0]

            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Current Attendance", f"{srow['attendance_pct']:.1f}%")
            sc2.metric("Classes Remaining", int(srow["classes_remaining"]))
            sc3.metric("Current Tier", srow["risk_tier"])

            sim_col1, sim_col2 = st.columns(2)
            attend_next = sim_col1.slider("Plan to Attend Next X Classes", 0, int(srow["classes_remaining"]), min(5, int(srow["classes_remaining"])))
            miss_next = sim_col2.slider("Plan to Miss Next Y Classes", 0, max(0, int(srow["classes_remaining"]) - attend_next), 0)

            res = agent.simulate_scenario(
                attended=int(srow["classes_attended"]),
                total=int(srow["total_classes"]),
                attend_next=attend_next,
                miss_next=miss_next,
            )
            st.info(
                f"Projected Attendance: **{res['new_pct']:.2f}%** ({res['delta_pct']:+.2f}%) — "
                f"**{'Meets' if res['meets_target'] else 'Below'}** the {threshold_pct}% requirement."
            )
            st.write(f"**Agent Recommendation:** {srow['recommended_action']}")

    with tab_charts:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Risk Tier Distribution**")
            tier_counts = view_df["risk_tier"].value_counts()
            st.bar_chart(tier_counts)
        with col_b:
            st.markdown("**Average Attendance by Course (%)**")
            course_avg = view_df.groupby("course")["attendance_pct"].mean().round(1)
            st.bar_chart(course_avg)


if __name__ == "__main__":
    main()

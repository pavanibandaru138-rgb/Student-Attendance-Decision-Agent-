# Student Attendance Decision Agent

A local, zero-API-key attendance analytics and decision-support application built with Python, Streamlit, and scikit-learn. It combines deterministic threshold-recovery math with a RandomForest risk classifier to identify at-risk students and recommend actionable interventions.

## Features

- **Automated Risk Scoring**: Trains a `RandomForestClassifier` on attendance percentage, recent absences, medical leave, and quiz scores to estimate shortage risk.
- **Prescriptive Decisions**: Computes exact consecutive classes needed to reach a configurable threshold (e.g., 75%) or safe skips remaining.
- **What-If Simulator**: Model how attending or missing upcoming classes shifts a student's standing.
- **Custom CSV Support & Export**: Upload your own cohort CSV and download prioritized decision reports.

## Tech Stack

- **Python 3.11+**
- **Streamlit** — Interactive dashboard UI
- **scikit-learn** — RandomForest risk prediction
- **pandas & NumPy** — Data processing and synthetic cohort generation

## Project Structure

```text
student_attendance_decision_agent/
├── app.py                     # Streamlit UI and interactive workflows
├── agent.py                   # Risk classifier, recovery math, and decision logic
├── data_generator.py          # CSV loader and synthetic student generator
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
└── data/
    └── students_attendance.csv # Ready-to-run sample dataset (40 students)
```

## Setup & Run

```bash
cd student_attendance_decision_agent
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

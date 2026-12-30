"""Dataset loader and synthetic student attendance generator."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "students_attendance.csv"


def load_attendance_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load student attendance data from CSV, generating a synthetic fallback if missing."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = generate_synthetic_students(n_students=40)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)

    num_cols = [
        "total_classes",
        "classes_attended",
        "classes_remaining",
        "recent_absences_14d",
        "medical_leave_days",
        "avg_quiz_score",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def generate_synthetic_students(n_students: int = 20, seed: int = 123) -> pd.DataFrame:
    """Generate a synthetic cohort of student attendance records."""
    rng = np.random.default_rng(seed)
    courses = ["Data Science", "Computer Science", "Business Analytics", "Electronics"]
    rows = []
    for i in range(1, n_students + 1):
        total = int(rng.integers(38, 52))
        rate = rng.uniform(0.48, 0.96)
        attended = int(round(total * rate))
        rows.append({
            "student_id": f"SYN{i:03d}",
            "name": f"Student {i:02d}",
            "course": str(rng.choice(courses)),
            "total_classes": total,
            "classes_attended": attended,
            "classes_remaining": int(rng.integers(8, 22)),
            "recent_absences_14d": int(rng.integers(0, 6)),
            "medical_leave_days": int(rng.integers(0, 3)),
            "avg_quiz_score": round(float(rng.uniform(40, 94)), 1),
        })
    return pd.DataFrame(rows)

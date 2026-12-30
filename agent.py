"""Attendance Decision Agent combining deterministic threshold math and ML risk scoring."""

import math
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


class AttendanceDecisionAgent:
    """Evaluates student attendance risk and prescribes actionable recovery decisions."""

    def __init__(self, target_threshold: float = 0.75):
        self.target_threshold = target_threshold
        self.model = RandomForestClassifier(
            n_estimators=120, max_depth=5, random_state=42
        )
        self._is_trained = False

    def _compute_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        safe_total = out["total_classes"].replace(0, 1)
        out["attendance_pct"] = (out["classes_attended"] / safe_total) * 100.0
        out["projected_total"] = out["total_classes"] + out["classes_remaining"]
        out["max_possible_pct"] = (
            (out["classes_attended"] + out["classes_remaining"])
            / out["projected_total"].replace(0, 1)
        ) * 100.0

        t = self.target_threshold
        needed_list = []
        skippable_list = []
        for _, row in out.iterrows():
            attended = float(row["classes_attended"])
            total = float(row["total_classes"])
            remaining = int(row["classes_remaining"])

            # Minimum consecutive classes required to hit threshold t:
            # (attended + x) / (total + x) >= t  =>  x >= (t * total - attended) / (1 - t)
            if t < 1.0 and (attended / max(total, 1.0)) < t:
                x = math.ceil((t * total - attended) / (1.0 - t))
                needed_list.append(max(0, x))
            else:
                needed_list.append(0)

            # Maximum future classes skippable while still staying >= t
            if t > 0:
                max_total_allowed = attended / t
                can_skip = math.floor(max_total_allowed - total)
                skippable_list.append(max(0, min(can_skip, remaining)))
            else:
                skippable_list.append(remaining)

        out["classes_needed_for_target"] = needed_list
        out["safe_skips_remaining"] = skippable_list
        return out

    def fit(self, df: pd.DataFrame) -> "AttendanceDecisionAgent":
        """Train a RandomForest risk classifier using attendance & engagement features."""
        metrics = self._compute_metrics(df)
        features = metrics[
            ["attendance_pct", "recent_absences_14d", "medical_leave_days", "avg_quiz_score"]
        ]
        # Binary label: 1 = likely to finish below target threshold
        target = (
            (metrics["attendance_pct"] < self.target_threshold * 100)
            | (metrics["recent_absences_14d"] >= 4)
        ).astype(int)

        if target.nunique() > 1:
            self.model.fit(features, target)
            self._is_trained = True
        return self

    def evaluate_cohort(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return enriched dataframe with risk probability, risk tier, and recommended action."""
        enriched = self._compute_metrics(df)
        features = enriched[
            ["attendance_pct", "recent_absences_14d", "medical_leave_days", "avg_quiz_score"]
        ]

        if self._is_trained:
            probs = self.model.predict_proba(features)[:, 1]
        else:
            probs = np.clip((self.target_threshold * 100 - enriched["attendance_pct"]) / 30.0, 0.0, 1.0)

        enriched["risk_probability"] = np.round(probs * 100.0, 1)

        decisions = []
        tiers = []
        for _, row in enriched.iterrows():
            tier, action = self._decide_action(row)
            tiers.append(tier)
            decisions.append(action)

        enriched["risk_tier"] = tiers
        enriched["recommended_action"] = decisions
        return enriched.sort_values(by=["risk_probability", "attendance_pct"], ascending=[False, True])

    def _decide_action(self, row: pd.Series) -> tuple[str, str]:
        pct = float(row["attendance_pct"])
        target_pct = self.target_threshold * 100.0
        needed = int(row["classes_needed_for_target"])
        remaining = int(row["classes_remaining"])
        medical = int(row["medical_leave_days"])
        recent_abs = int(row["recent_absences_14d"])

        if pct < target_pct and needed > remaining:
            note = " Review medical condonation eligibility." if medical > 0 else ""
            return (
                "Critical",
                f"Cannot reach {target_pct:.0f}% via attendance alone (needs {needed}, {remaining} left). Escalate to advisor.{note}",
            )
        if pct < target_pct:
            return (
                "High Risk",
                f"Must attend {needed} consecutive class(es) out of {remaining} remaining to reach {target_pct:.0f}%.",
            )
        if pct < target_pct + 5.0 or recent_abs >= 3:
            return (
                "Watchlist",
                f"Borderline buffer. Send proactive reminder; max {int(row['safe_skips_remaining'])} safe absence(s) left.",
            )
        return (
            "On Track",
            f"Healthy attendance. Up to {int(row['safe_skips_remaining'])} safe absence(s) remaining this term.",
        )

    def simulate_scenario(
        self,
        attended: int,
        total: int,
        attend_next: int,
        miss_next: int,
    ) -> Dict[str, float]:
        """What-if simulator for a single student."""
        new_attended = attended + attend_next
        new_total = total + attend_next + miss_next
        new_pct = (new_attended / max(new_total, 1)) * 100.0
        delta = new_pct - ((attended / max(total, 1)) * 100.0)
        return {
            "new_attended": new_attended,
            "new_total": new_total,
            "new_pct": round(new_pct, 2),
            "delta_pct": round(delta, 2),
            "meets_target": new_pct >= self.target_threshold * 100.0,
        }

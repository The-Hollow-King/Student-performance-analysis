"""Generate a realistic fictitious dataset of student marks and study habits."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

SUBJECTS = (
    "maths",
    "physics",
    "chemistry",
    "biology",
    "english",
    "social_science",
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration options for synthetic student data generation."""

    num_students: int = 2056
    exception_rate: float = 0.06
    seed: int = 42


def _clipped_normal(
    base_z: np.ndarray,
    mean: float,
    std: float,
    low: float,
    high: float,
) -> np.ndarray:
    """Map standard-normal latent scores to a bounded range."""
    values = mean + std * base_z
    return np.clip(values, low, high)


def _generate_correlated_habits(
    rng: np.random.Generator,
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample positively correlated latent factors for habits and performance."""
    # Positive-definite correlation matrix across:
    # [study_hours, sleep_hours, attendance_pct, base_aptitude]
    corr = np.array(
        [
            [1.00, 0.38, 0.55, 0.68],
            [0.38, 1.00, 0.42, 0.50],
            [0.55, 0.42, 1.00, 0.62],
            [0.68, 0.50, 0.62, 1.00],
        ]
    )
    latent = rng.multivariate_normal(mean=np.zeros(4), cov=corr, size=n)

    study_hours = _clipped_normal(latent[:, 0], mean=4.2, std=1.55, low=0.5, high=9.5)
    sleep_hours = _clipped_normal(latent[:, 1], mean=7.1, std=0.95, low=4.5, high=9.5)
    attendance_pct = _clipped_normal(latent[:, 2], mean=82.0, std=9.5, low=45.0, high=100.0)
    base_aptitude = latent[:, 3]
    return study_hours, sleep_hours, attendance_pct, base_aptitude


def _generate_subject_marks(
    rng: np.random.Generator,
    base_aptitude: np.ndarray,
) -> dict[str, np.ndarray]:
    """Generate correlated subject marks out of 100 with domain-specific variation."""
    n = len(base_aptitude)
    stem_factor = rng.normal(0.0, 0.35, size=n)
    humanities_factor = rng.normal(0.0, 0.35, size=n)

    subject_configs = {
        "maths": (70.0, 14.5, 0.85 * base_aptitude + stem_factor),
        "physics": (68.0, 14.0, 0.82 * base_aptitude + 0.9 * stem_factor),
        "chemistry": (69.0, 13.5, 0.80 * base_aptitude + 0.7 * stem_factor),
        "biology": (71.0, 13.0, 0.78 * base_aptitude + 0.4 * stem_factor + 0.3 * humanities_factor),
        "english": (74.0, 11.5, 0.72 * base_aptitude + 0.9 * humanities_factor),
        "social_science": (72.0, 12.5, 0.75 * base_aptitude + humanities_factor),
    }

    marks: dict[str, np.ndarray] = {}
    for subject, (mean, std, signal) in subject_configs.items():
        noise = rng.normal(0.0, 0.42, size=n)
        raw = mean + std * (signal + noise)
        marks[subject] = np.rint(np.clip(raw, 15, 100)).astype(int)
    return marks


def _inject_exceptions(
    rng: np.random.Generator,
    study_hours: np.ndarray,
    sleep_hours: np.ndarray,
    attendance_pct: np.ndarray,
    marks: dict[str, np.ndarray],
    exception_rate: float,
) -> np.ndarray:
    """Inject realistic outlier profiles that break the general correlations."""
    n = len(study_hours)
    profile = np.full(n, "typical", dtype=object)
    num_exceptions = int(round(n * exception_rate))
    if num_exceptions <= 0:
        return profile

    chosen = rng.choice(n, size=min(num_exceptions, n), replace=False)
    archetypes = (
        "low_study_high_marks",
        "high_study_low_marks",
        "low_sleep_high_marks",
        "low_attendance_high_marks",
    )

    for idx, row_i in enumerate(chosen):
        kind = archetypes[idx % len(archetypes)]
        profile[row_i] = kind

        if kind == "low_study_high_marks":
            study_hours[row_i] = rng.uniform(0.8, 2.2)
            for subject in SUBJECTS:
                marks[subject][row_i] = int(rng.integers(83, 99))

        elif kind == "high_study_low_marks":
            study_hours[row_i] = rng.uniform(6.8, 9.2)
            attendance_pct[row_i] = rng.uniform(85.0, 99.0)
            for subject in SUBJECTS:
                marks[subject][row_i] = int(rng.integers(32, 56))

        elif kind == "low_sleep_high_marks":
            sleep_hours[row_i] = rng.uniform(4.0, 5.1)
            study_hours[row_i] = rng.uniform(5.8, 8.8)
            for subject in SUBJECTS:
                marks[subject][row_i] = int(rng.integers(80, 97))

        elif kind == "low_attendance_high_marks":
            attendance_pct[row_i] = rng.uniform(42.0, 62.0)
            for subject in SUBJECTS:
                marks[subject][row_i] = int(rng.integers(78, 96))

    return profile


def generate_student_dataset(
    config: GeneratorConfig | None = None,
    include_profile_tag: bool = False,
) -> pd.DataFrame:
    """Generate a DataFrame of fictitious students with correlated habits and marks."""
    cfg = config or GeneratorConfig()
    if cfg.num_students <= 0:
        raise ValueError("num_students must be positive.")
    if not 0.0 <= cfg.exception_rate <= 0.5:
        raise ValueError("exception_rate must be between 0.0 and 0.5.")

    rng = np.random.default_rng(cfg.seed)
    study_hours, sleep_hours, attendance_pct, base_aptitude = _generate_correlated_habits(
        rng, cfg.num_students
    )
    marks = _generate_subject_marks(rng, base_aptitude)
    profile = _inject_exceptions(
        rng,
        study_hours,
        sleep_hours,
        attendance_pct,
        marks,
        cfg.exception_rate,
    )

    data: dict[str, object] = {
        "student_id": [f"STU{i:04d}" for i in range(1, cfg.num_students + 1)],
        "study_hours_per_day": np.round(study_hours, 2),
        "sleep_hours_per_day": np.round(sleep_hours, 2),
        "attendance_pct": np.round(attendance_pct, 1),
    }
    for subject in SUBJECTS:
        data[subject] = marks[subject]

    df = pd.DataFrame(data)
    df["total_percentage"] = np.round(df[list(SUBJECTS)].sum(axis=1) / len(SUBJECTS), 2)

    if include_profile_tag:
        df["profile_type"] = profile

    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print dataset shape, correlation matrix with total_percentage, and exception samples."""
    numeric_cols = [
        "study_hours_per_day",
        "sleep_hours_per_day",
        "attendance_pct",
        *SUBJECTS,
        "total_percentage",
    ]
    corr = df[numeric_cols].corr(numeric_only=True)

    print(f"Generated {len(df)} student records.")
    print("\nPearson correlations with total_percentage:")
    print(corr["total_percentage"].round(3).to_string())

    print("\nHabit-to-habit correlations:")
    habit_cols = ["study_hours_per_day", "sleep_hours_per_day", "attendance_pct"]
    print(corr.loc[habit_cols, habit_cols].round(3).to_string())

    low_study_high_marks = df[
        (df["study_hours_per_day"] <= 2.2) & (df["total_percentage"] >= 82.0)
    ]
    high_study_low_marks = df[
        (df["study_hours_per_day"] >= 6.8) & (df["total_percentage"] <= 56.0)
    ]
    print(f"\nException examples found:")
    print(f"  - Low study (<=2.2h) & high marks (>=82%): {len(low_study_high_marks)} students")
    print(f"  - High study (>=6.8h) & low marks (<=56%): {len(high_study_low_marks)} students")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a fictitious student dataset with correlated habits, marks, and realistic exceptions."
    )
    parser.add_argument(
        "-n",
        "--num-students",
        type=int,
        default=2056,
        help="Number of student rows to generate (default: 2056).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("students_dataset.csv"),
        help="Output CSV path (default: students_dataset.csv).",
    )
    parser.add_argument(
        "--exception-rate",
        type=float,
        default=0.06,
        help="Fraction of students who act as realistic correlation exceptions (default: 0.06).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible generation (default: 42).",
    )
    parser.add_argument(
        "--include-profile-tag",
        action="store_true",
        help="Include a profile_type column labeling typical students vs exception types.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GeneratorConfig(
        num_students=args.num_students,
        exception_rate=args.exception_rate,
        seed=args.seed,
    )
    df = generate_student_dataset(cfg, include_profile_tag=args.include_profile_tag)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved dataset to: {args.output.resolve()}")
    print_summary(df)


if __name__ == "__main__":
    main()

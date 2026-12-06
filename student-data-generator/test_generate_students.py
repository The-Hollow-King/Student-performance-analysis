"""Unit tests for the student dataset generator."""

import unittest
import numpy as np

from generate_students import GeneratorConfig, SUBJECTS, generate_student_dataset


class TestStudentDatasetGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.df = generate_student_dataset(GeneratorConfig(), include_profile_tag=True)

    def test_row_count_and_columns(self) -> None:
        self.assertEqual(len(self.df), 2056)
        expected_cols = [
            "student_id",
            "study_hours_per_day",
            "sleep_hours_per_day",
            "attendance_pct",
            *SUBJECTS,
            "total_percentage",
            "profile_type",
        ]
        self.assertEqual(list(self.df.columns), expected_cols)

    def test_value_bounds_and_percentage_accuracy(self) -> None:
        for subject in SUBJECTS:
            self.assertTrue((self.df[subject] >= 0).all())
            self.assertTrue((self.df[subject] <= 100).all())

        expected_pct = np.round(self.df[list(SUBJECTS)].sum(axis=1) / len(SUBJECTS), 2)
        self.assertTrue(np.allclose(self.df["total_percentage"], expected_pct))
        self.assertTrue((self.df["attendance_pct"] >= 0).all())
        self.assertTrue((self.df["attendance_pct"] <= 100).all())
        self.assertTrue((self.df["study_hours_per_day"] > 0).all())
        self.assertTrue((self.df["sleep_hours_per_day"] >= 4.0).all())

    def test_positive_correlations(self) -> None:
        corr = self.df.corr(numeric_only=True)
        vars_to_check = [
            "study_hours_per_day",
            "sleep_hours_per_day",
            "attendance_pct",
            *SUBJECTS,
            "total_percentage",
        ]
        for a in vars_to_check:
            for b in vars_to_check:
                self.assertGreater(
                    corr.loc[a, b],
                    0.15,
                    msg=f"Expected positive correlation between {a} and {b}, got {corr.loc[a, b]:.3f}",
                )

    def test_realistic_exceptions_present(self) -> None:
        low_study_high_marks = self.df[
            (self.df["study_hours_per_day"] <= 2.2) & (self.df["total_percentage"] >= 82.0)
        ]
        high_study_low_marks = self.df[
            (self.df["study_hours_per_day"] >= 6.8) & (self.df["total_percentage"] <= 56.0)
        ]
        low_attendance_high_marks = self.df[
            (self.df["attendance_pct"] <= 62.0) & (self.df["total_percentage"] >= 78.0)
        ]

        self.assertGreater(len(low_study_high_marks), 10)
        self.assertGreater(len(high_study_low_marks), 10)
        self.assertGreater(len(low_attendance_high_marks), 10)


if __name__ == "__main__":
    unittest.main()

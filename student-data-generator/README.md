# Student Data Generator

Generates a realistic fictitious dataset of 2,056 students with subject marks, total percentage, daily study hours, sleep hours, and attendance percentage.

## Columns

- `student_id`: Unique student identifier (`STU0001`–`STU2056`)
- `study_hours_per_day`: Daily study duration in hours
- `sleep_hours_per_day`: Daily sleep duration in hours
- `attendance_pct`: Attendance percentage (`0–100`)
- `maths`, `physics`, `chemistry`, `biology`, `english`, `social_science`: Subject marks out of `100`
- `total_percentage`: Average percentage across all 6 subjects

## Statistical Properties

- **Positive correlations**: Study hours, sleep hours, attendance percentage, and all 6 subject marks are generated from positively correlated latent factors so higher study hours, better sleep, and higher attendance generally correspond to higher marks.
- **Realistic exceptions** (~6% by default): Includes realistic outlier students such as low-study high-scorers, high-study low-scorers, sleep-deprived high-scorers, and low-attendance high-scorers.

## Usage

```bash
python generate_students.py
```

Optional flags:

```bash
python generate_students.py --num-students 2056 --output students_dataset.csv --exception-rate 0.06 --seed 42
```

Add `--include-profile-tag` if you want an extra `profile_type` column indicating whether a student is `typical` or one of the exception archetypes.

## Run Tests

```bash
python -m unittest test_generate_students.py -v
```

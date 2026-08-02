# Troubleshooting log

Problems hit during this project and how they were fixed. Newest first.
Entry format: Symptom / Cause / Fix / Evidence.

## wc -l and pandas disagree on the MCQA dataset size

- Symptom: `wc -l` reports 9,158 data rows in dataset.csv; pandas loads 9,000.
- Cause: some question fields contain newlines inside quoted CSV strings, so
  line count and row count differ.
- Fix: count rows with the CSV parser, never with wc. The split is pinned at
  9,000 rows, train/val/test = 7,200/900/900 with random_state=42, and a test
  locks the hash of the sorted test question_ids (tests/test_mcqa_split.py,
  added in C2).
- Evidence: reproduced with pandas on 2026-08-02; test set answer counts are
  A=300, B=232, C=212, D=156.

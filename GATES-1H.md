# Gates: 1h regime/meta paper experiment

OWNS: **

Scope: Development strictly before November 1; one retrospective evaluation, frozen forward rules, verified paper worker, private Git push.

- [ ] H1: Causal prefix, boundary ordering, costs, purge and meta temporal isolation tests pass.
  CHECK: .venv\Scripts\python.exe test_hourly.py
  EXPECT: HOURLY_TESTS_OK
  EVIDENCE: pending
- [ ] H2: Frozen development selection and one retrospective comparison have reproducible records.
  CHECK: .venv\Scripts\python.exe hourly.py verify
  EXPECT: HOURLY_REPORT_OK
  EVIDENCE: pending
- [ ] H3: New 1h paper worker has a fresh heartbeat, correct freeze hash, readable models and clean current logs.
  CHECK: .venv\Scripts\python.exe hourly.py live
  EXPECT: HOURLY_LIVE_OK
  EVIDENCE: pending
- [ ] H4: All project Python files compile and installed requirements are consistent.
  CHECK: .venv\Scripts\python.exe hourly.py code
  EXPECT: HOURLY_CODE_OK
  EVIDENCE: pending
- [ ] H5: Private zalomiki repository contains the pushed current commit without data/models/logs.
  CHECK: .venv\Scripts\python.exe verify.py repository
  EXPECT: REPOSITORY_OK
  EVIDENCE: pending

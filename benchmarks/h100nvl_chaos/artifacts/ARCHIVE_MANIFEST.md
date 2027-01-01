# H100 NVL Gate-2 Raw Telemetry Cold Archive Manifest

- **Archived Date:** `2027-01-02`
- **Archive Contents:** `90` raw files (`161 MB`, verified with off-repo `SHA256SUMS.txt`: `sglang_metrics.jsonl`, `mesh_state.jsonl`, `mesh_metrics.jsonl`, `requests_{1a..4b}.jsonl`, `events.jsonl`, `lm_eval/*/*/samples*.jsonl`, engine logs)
- **Retained Lightweight Summaries in Git:**
  - `preflight_contract_check.json`, `preflight_model_probe.json`, `mesh_doctor.json`, `mesh_ready_state.json`, `mesh_validate.json`
  - `bench_gsp_*.jsonl`, `bench_sharegpt_*.jsonl`, `nvidia_smi.csv`
  - `lm_eval/<model>/<task>/results.json` (`9/9` official benchmark scores) and `lm_eval/<model>/task_status.jsonl`
- **Canonical Report:** [chaos_test_report.md](../chaos_test_report.md)

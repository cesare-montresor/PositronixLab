# `positronixlab/utils` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/utils_solved.md](../solved/utils_solved.md).

---

## Open Design Notes

- **Eager imports:** `utils/__init__.py` imports `telemetry` and `utils.py` eagerly (`torch`, `numpy`, `yaml`, `multiprocessing`) even for stdlib-only helpers.
- **API quirks:** `session_path(createDirectory=...)` camelCase; `set_best(min=...)` shadows the builtin; `assert_tensor` puts the raw tensor and stack into `ValueError.args`; `signature_settings` duplicates `BaseConfig.signature()`.

# `positronixlab/dataprovider` — Open Issues Analysis

> **Status (2026-12-06, v0.2.0):** trimmed to still-open items after re-checking the code. Resolved items: [solved/dataprovider_solved.md](../solved/dataprovider_solved.md).

---

## Open Design Notes

- **`fork` in multithreaded hosts:** `default_worker_start_method()` (`dataprovider.py`) still picks `fork` on Linux whenever CUDA is uninitialised; forking a multithreaded process (Dash UI, `parallelazy` workers) can still deadlock.
- **Metadata consistency:** not every provider populates `criterion`, `x_shape`, `y_shape` (defaults `None` in `DataProvider.__init__`).

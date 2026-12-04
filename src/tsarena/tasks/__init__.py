"""Task definitions, data fetching and builders.

- `fetch.fetch(names, raw_dir, from_dir=None)`: original files + sha256 (`fetch.MANIFEST`).
- `registry.PUBLIC_TASKS`, `registry.build(task_id, raw_dir, out_root)`: materialize a task with tsarena.store.
- Builders: `p3` (PhysioNet 2012, USHCN, Human Activity), `ltsf` (ETTh1, ETTm1, Weather), `bridge` (ETTh2).
"""

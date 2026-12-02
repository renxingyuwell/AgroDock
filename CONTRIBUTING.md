# Contributing to AgroDock

Thank you for your interest in contributing to AgroDock!

## Development Setup

1. Clone the repository and inspect the standalone environment requirements in [README.md](README.md).
2. Run the standalone verification suite before making any changes:

```bash
python3 scripts/verify_agrodock_standalone.py
```

3. For frontend changes:

```bash
cd frontend
npm ci
npx tsc --noEmit
npm run build
```

## Core Integrity & Compliance Rules

- **Frozen Core Modules (`core/` & `FREEZE_MANIFEST.json`)**:
  The four physics, consensus, and mutation core modules in `core/` mirror `backend/app/modules/analysis/` and are SHA-256 verified by `agrodock/runtime.py` and CI. Do not modify frozen physics thresholds, scoring weights, or consensus gates without an explicit versioned benchmark re-validation.
- **Subprocess Isolation for GPL/External Dependencies**:
  External tools with GPL or separate runtime licenses (e.g., PLIP, Vina/GNINA binaries, co-folding Python environments) must always execute via isolated CLI subprocesses and XML/SDF/JSON serialization—never via in-process Python `import plip` or direct library linking.
- **Zero Hardcoded Host Paths**:
  All paths must resolve dynamically via `backend/app/core/runtime_paths.py` and `AGRODOCK_*` environment variables.

## Submitting Pull Requests

1. Fork the repository and create a feature branch from `main`.
2. Keep changes focused, preserve existing documentation, and add tests for any new CLI flags or API routes.
3. Ensure `python3 scripts/verify_agrodock_standalone.py`, `python3 -m compileall -q agrodock core backend`, and `npx tsc --noEmit && npm run build` pass cleanly.
4. Open a Pull Request describing the motivation, changes, and verification steps.

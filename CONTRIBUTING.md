# Contributing to Kumiko Runtime (`krt`)

Thank you for your interest in **Kumiko Runtime (`krt`)**.

## Pull Request Policy

**External pull requests are disabled on this repository** (`pull_request_creation_policy: collaborators_only`).

To maintain strict mathematical provenance, Lean 4 formal-proof invariants, and license integrity under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE), code changes are developed and verified internally by the maintainers.

## How You Can Contribute

Community feedback and reproducible engineering evidence are welcome through **[GitHub Issues](https://github.com/Altena-Works/kumiko-runtime/issues)**:

1. **Bug Reports** — Use the [Bug Report](https://github.com/Altena-Works/kumiko-runtime/issues/new?template=bug_report.yml) form. Include your GPU model, CUDA/driver version, OS, commit SHA, exact CLI flags, and minimal reproduction steps or logs.
2. **Feature & Hardware Requests** — Use the [Feature Request](https://github.com/Altena-Works/kumiko-runtime/issues/new?template=feature_request.yml) form to propose architecture support, runtime flags, or integration workflows.
3. **Benchmark & Parity Reports** — Include exact hardware specifications, commit SHA, command line, and unedited raw metrics (including regressions or failed runs). Do not submit unverified or fabricated numbers.
4. **Security Vulnerabilities** — **Do not open a public issue.** Report security issues privately following [SECURITY.md](SECURITY.md).

## Verification Standards

When reporting numerical mismatches or kernel issues, please run the CPU and GPU parity suites where available and attach exact output:

```bash
python tests/test_krt_v2_cpu.py
python tests/test_krt_v3_cpu.py
python -m krt.serve_pclq_openai --selftest
```

## Code of Conduct & License

All interactions in this repository are governed by the [Code of Conduct](CODE_OF_CONDUCT.md). This project is distributed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE); see [NOTICE](NOTICE) for third-party model and SDK notices.

# Security Policy

## Supported Versions

Security fixes are applied to the latest release line on `main`:

| Version | Supported |
| :--- | :---: |
| `3.0.x` | Yes |
| `< 3.0` | No |

## Reporting a Vulnerability

Please report security vulnerabilities **privately** using GitHub Private Vulnerability Reporting:

- **Direct link:** [Report a vulnerability](https://github.com/Altena-Works/kumiko-runtime/security/advisories/new)
- Alternatively, open the repository **Security** tab and click **Report a vulnerability**.

Please include:
1. A clear description of the vulnerability and its potential impact.
2. Affected version or commit SHA, OS, GPU/CUDA environment, and exact CLI flags.
3. Minimal reproduction steps or proof-of-concept input.

Please do not disclose suspected vulnerabilities publicly until maintainers have investigated and coordinated a fix.

## Security Model & Scope

- **Local HTTP Server (`krt-serve`):** `krt-serve` provides an unauthenticated OpenAI-compatible HTTP endpoint intended for local or trusted-network use (default bind `127.0.0.1`). Do not bind to `0.0.0.0` or expose the server directly to untrusted networks without an authenticated reverse proxy and TLS termination.
- **Model Checkpoints & Native Plugins:** Loading `.safetensors`, `.pclq_rt` caches, or optional dynamic native libraries (`noesis_halo.{dll,so}`, `krt_optix_index.{dll,so}`) involves native memory operations or dynamic library execution. Only load checkpoints and plugins from trusted sources.
- **Out of Scope:** Denial-of-service caused by exposing an unauthenticated local inference server directly to the public internet, or issues solely within third-party pretrained model weights.

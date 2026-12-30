# Security Policy

## Threat Model & Deterministic Sandbox

`CGRM-Audio` is designed to execute untrusted LLM-generated JSON scores and mathematical audio formulas safely:

- **Zero `eval()` / Zero shell execution:** All math DSL expressions (`math_dsl.rs`) are parsed into a strictly bounded AST (`MAX_TOKENS`, `MAX_DEPTH`, `MAX_STMTS`, `MAX_CODE_LEN`) with no filesystem, network, or process access.
- **Resource bounds:** Duration (`0.25s..60.0s`), track count (`<= 24`), repeat count (`<= 32`), and sample rate (`22050 | 44100 | 48000 Hz`) are strictly clamped before buffer allocation to prevent memory exhaustion (DoS).

## Reporting Security Vulnerabilities

Xue Studios LLC takes the security of its software projects very seriously. If you discover a security vulnerability (such as an out-of-bounds panic, excessive memory allocation DoS, or parser flaw), **please do not open a public GitHub issue**.

### How to Report

Send a confidential report directly to:

- **Email:** [security@xuestudios.com](mailto:security@xuestudios.com)
- **Subject:** `[SECURITY DISCLOSURE] - CGRM-Audio - <Brief Description>`

Please include:
1. A clear description of the vulnerability and potential impact.
2. Minimal reproduction JSON input or CLI invocation (PoC).
3. The commit hash or release version tested.

### Response Timeline

- **Acknowledgment:** Within 48 hours of receipt.
- **Initial Assessment:** Within 5 business days.
- **Remediation:** Coordinated fix and release prior to public disclosure.

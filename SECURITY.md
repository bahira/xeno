# Security Policy

XENO ships a C codec/kernel library, Python bindings and a model loader. A
memory-safety bug in any of them matters, so please report one the way below.

## Supported versions

| Version | Supported |
|---|---|
| `0.9.x` (current: `0.9.1`) | Yes |
| `< 0.9` | No |

The project is pre-1.0: fixes land on the latest release, older versions are
not patched. Check `pyproject.toml` / `CHANGELOG.md` for the current version.

## Reporting a vulnerability

**Preferred:** open a private security advisory at
<https://github.com/bahira/xeno-2765/security/advisories/new>.

Please do **not** open a public issue for a vulnerability before a fix is
available. Include:

- the affected component (see scope below) and version/commit,
- the OS, compiler and CPU/ISA flags (AVX2? AVX-512? `-DXENO_WARNINGS_AS_ERRORS`?),
- a minimal reproduction (input file, command, or code snippet),
- what you observed (crash, ASAN/UBSAN report, wrong output, `memcmp != 0`),
- and your assessment of impact.

There is no published email address for this project; GitHub is the official
channel. You will get an acknowledgement, then a status update once the report
is triaged. Please allow time for a fix before disclosure; coordinated disclosure
is appreciated.

## Scope

In scope:

- **C kernel and library** (`core/`, `cli/`, `bin/`): the BF16 codec, tANS
  storage, XPv4 search, exact-arithmetic kernels and the CLI. Memory-safety
  issues (out-of-bounds read/write, integer overflow, use-after-free) in the
  decode path are the highest priority, because decoded input can be hostile.
- **Python bindings** (`bindings/python/`, `xeno_py/`): the ctypes/extension
  boundary, buffer handling, and anything that turns untrusted bytes into a
  crash or code execution.
- **`.xnt` loader** (`qwen4_xnt.py`): parsing of the container header and
  shards. A malformed `.xnt` file must fail cleanly, not corrupt memory.
- **Packaging**: malicious look-alike packages, or artifacts in the released
  PyPI sdist/wheel that differ from this repository.

Out of scope:

- Compression ratio, speed or benchmark numbers that do not match this machine
  (they are measurements, not security properties; see `README.md`).
- The intentionally lossy tiers (Q6/Q8, T0/T1) reporting lower accuracy.
- Theoretical weaknesses that need a defeated platform or physical access,
  unless the project's own claims depend on them.
- Anything already documented as an honest limit in `README.md`.

## Crashes are not automatically vulnerabilities

A crash on a **valid** file is a bug: please open a regular issue with the
`.github/ISSUE_TEMPLATE/bug_report.yml` template. A crash, hang or memory error
on a **malformed or hostile** file is a security report: use the private
advisory.

## Secrets

No secret (token, key, credential) should ever be committed to this repository
or included in a release artifact. If you find one in the history, report it
privately rather than opening an issue that quotes it.

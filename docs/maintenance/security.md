# Security checks

Report a suspected vulnerability through the [private reporting process](../../.github/SECURITY.md).
Keep credentials, private audio, checkpoints and local run logs out of issues and commits.

## Before a pull request

Use the [development environment](../../CONTRIBUTING.md) and run from the
repository root. Review any formatting changes before staging them.

```sh
python -m pre_commit run --all-files
git diff --check
git diff --cached --stat
```

The [hook configuration](../../.pre-commit-config.yaml) defines the versions
and scope of Bandit, Gitleaks, type checks and formatting hooks. The
[secret scan configuration](../../.gitleaks.toml) belongs to this repository.

## Check the merged revision

| Workflow | What to inspect |
| --- | --- |
| [CodeQL](../../.github/workflows/codeql.yml) | Python analysis with security and quality queries. Check the commit, analysis status and open findings on the target branch. |
| [Security Scan](../../.github/workflows/security-scan.yml) | Bandit, Safety, Semgrep and secret scanning. Inspect the job summaries and available reports. Some commands allow findings while the workflow continues. |

A passing pull request check covers its revision. After merging, compare
the analysis commit with the target branch and check open alerts again.
Record the scope, any skipped jobs and which reports were available.
Keep a regression test alongside each behavioral fix.

[Release checklist](release.md) · [Documentation](../README.md)

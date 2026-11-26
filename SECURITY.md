# Security policy

## Supported versions

Security fixes are applied to the latest version on the default branch. There are no separately maintained release branches yet.

## Reporting a vulnerability

Please do not publish exploit details in a public issue. Use GitHub's private vulnerability reporting for this repository when it is enabled. Otherwise, contact the repository owner privately through a verified contact method listed on the owner's GitHub profile. Include the affected version or commit, impact, and a minimal reproduction. Please allow time for investigation and a fix before public disclosure.

## Safe use

- Treat training text as untrusted input and ensure you have permission to use and redistribute it.
- Only load checkpoints from sources you trust. Checkpoints may consume substantial memory or disk space even when loaded with PyTorch's restricted `weights_only` mode.
- Keep credentials and private data out of source control, logs, prompts, and checkpoints.
- This project is an educational model, not a hardened service. Do not expose it directly to untrusted users or use its outputs for consequential decisions.

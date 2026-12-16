# Security

Found a vulnerability in minipeek? Please report it privately, not in a public issue:

- GitHub: **Security** > **Report a vulnerability** on this repository, or
- email info@mixpeek.com with "Security" in the subject.

Tell us the version or commit, what an attacker can do, and how to reproduce it. We'll tell you when a fixed release is
out, and credit you if you'd like.

Fixes go into the latest release. minipeek is a local tool with no login: it listens on 127.0.0.1 and refuses requests
from pages on other sites. Anyone who can reach it with `--host` set to another address can run code on that machine.

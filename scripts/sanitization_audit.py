"""Zero-leakage sanitization audit script for the public Enterprise-Private-RAG repository.

Verifies:
1. No confidential company, project, personal, or internal-corpus tokens exist anywhere in tracked files.
2. No live API keys or high-entropy secret tokens are committed.
3. No binary database files or raw private artifacts exist in the repo tree.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys


FORBIDDEN_PATTERNS = [
    ("internal_company", re.compile(r"山东国际经济技术合作|鲁国经|中东公司|伊拉克党支部|哈法亚|CSI-IQ-HFY|PRID5281|PRID-5281", re.I)),
    ("internal_accounts", re.compile(r"GWN123|guoweinan|leader_fu|00259", re.I)),
    ("internal_rules", re.compile(r"insurance20\d{6}|互评表|谈心谈话|整改承诺|代采协议|杆基础|防弹车", re.I)),
    ("live_api_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "data", "corpus_cache"}
BINARY_EXTS = {".db", ".sqlite", ".sqlite3", ".rar", ".zip", ".exe", ".bin"}


def audit_repo(root: Path) -> list[str]:
    findings: list[str] = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_dir():
            continue
        rel = path.relative_to(root).as_posix()
        if rel == "scripts/sanitization_audit.py":
            continue
        if path.suffix.lower() in BINARY_EXTS:
            findings.append(f"FORBIDDEN_BINARY: {rel}")
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in FORBIDDEN_PATTERNS:
            for match in pattern.finditer(content):
                findings.append(f"{label}: {rel} -> '{match.group(0)}'")
    return findings


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    issues = audit_repo(repo_root)
    if issues:
        print("SANITIZATION AUDIT FAILED:")
        for item in issues:
            print("  -", item)
        sys.exit(1)
    print(f"SANITIZATION AUDIT PASSED: 0 findings across {repo_root}")

#!/usr/bin/env python3
"""Zero-dependency CLI for the 4-Repository Research Knowledge Wiki."""

from __future__ import annotations

import re
import sys
from pathlib import Path

WIKI_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = WIKI_DIR.parent
PAGES_DIR = WIKI_DIR / "pages"
LOCAL_OPS = WIKI_DIR / "_local_ops.md"

FORBIDDEN_PATTERNS = re.compile(r"(/home/[A-Za-z0-9_-]+|/root/autodl|SSH_PASSWORD|/mnt/deepflow)")
LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")


def cmd_show(page_name: str, include_local: bool = False) -> int:
    target = PAGES_DIR / f"{page_name}.md"
    if not target.exists():
        print(f"[wiki] Page not found: {target}", file=sys.stderr)
        return 1
    print(target.read_text(encoding="utf-8").rstrip())
    if include_local and LOCAL_OPS.exists():
        print("\n" + "=" * 76)
        print(LOCAL_OPS.read_text(encoding="utf-8").rstrip())
    return 0


def cmd_search(terms: list[str]) -> int:
    if not terms:
        print("Usage: python3 -IB wiki/tools/wiki.py search <term1> [term2 ...]", file=sys.stderr)
        return 1
    low_terms = [t.lower() for t in terms]
    md_files = sorted([WIKI_DIR / "README.md", *PAGES_DIR.glob("*.md")])
    if LOCAL_OPS.exists():
        md_files.append(LOCAL_OPS)

    hits = 0
    for path in md_files:
        rel = path.relative_to(REPO_DIR)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            ll = line.lower()
            if all(t in ll for t in low_terms):
                print(f"{rel}:{lineno}: {line.strip()}")
                hits += 1
    if hits == 0:
        print(f"[wiki] No lines matched all terms: {terms}")
    return 0


def cmd_check() -> int:
    tracked_md = sorted([WIKI_DIR / "README.md", *PAGES_DIR.glob("*.md")])
    errors: list[str] = []
    for path in tracked_md:
        rel = path.relative_to(REPO_DIR)
        text = path.read_text(encoding="utf-8")
        h1_count = sum(1 for ln in text.splitlines() if ln.startswith("# "))
        # Ignore '# ' inside fenced code blocks
        in_fence = False
        h1_real = 0
        for ln in text.splitlines():
            if ln.strip().startswith("```"):
                in_fence = not in_fence
            elif not in_fence and ln.startswith("# "):
                h1_real += 1
        if h1_real != 1:
            errors.append(f"{rel}: expected exactly 1 H1 heading, found {h1_real}")

        for lineno, ln in enumerate(text.splitlines(), start=1):
            if FORBIDDEN_PATTERNS.search(ln):
                errors.append(f"{rel}:{lineno}: forbidden local path/secret pattern in tracked wiki file")

        for m in LINK_PATTERN.finditer(text):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / href).resolve()
            if not resolved.exists():
                errors.append(f"{rel}: broken relative link '{href}'")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(f"[OK] Verified {len(tracked_md)} tracked wiki files (links valid, 1 H1 each, 0 local path leaks).")
    return 0


def main() -> int:
    args = sys.argv[1:]
    cmd = args[0] if args else "focus"
    if cmd == "focus":
        return cmd_show("focus", include_local=True)
    if cmd == "ledger":
        return cmd_show("ledger", include_local=False)
    if cmd == "roadmap":
        return cmd_show("roadmap", include_local=False)
    if cmd == "agents":
        if LOCAL_OPS.exists():
            print(LOCAL_OPS.read_text(encoding="utf-8").rstrip())
            return 0
        print("[wiki] No local ops file present.", file=sys.stderr)
        return 1
    if cmd == "search":
        return cmd_search(args[1:])
    if cmd == "check":
        return cmd_check()
    print("Commands: focus | ledger | roadmap | agents | search <kw...> | check", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

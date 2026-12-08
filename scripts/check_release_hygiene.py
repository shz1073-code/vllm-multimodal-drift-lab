"""Verify zero host paths, secrets, or disallowed artifacts exist in the repo."""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = [
    re.compile(r'/home/[a-zA-Z0-9_-]+/'),
    re.compile(r'/media/'),
    re.compile(r'ghp_[A-Za-z0-9]{20,}'),
    re.compile(r'sk-[A-Za-z0-9]{20,}'),
]
TEXT_EXTS = {'.py', '.md', '.json', '.toml', '.yml', '.yaml', '.txt'}


def main() -> None:
    self_path = Path(__file__).resolve()
    violations = []
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or '.git' in path.parts or '__pycache__' in path.parts:
            continue
        if path.resolve() == self_path:
            continue
        if path.suffix.lower() in TEXT_EXTS:
            text = path.read_text(encoding='utf-8', errors='ignore')
            for pattern in FORBIDDEN:
                if pattern.search(text):
                    violations.append(f'{path.relative_to(ROOT)}: matched {pattern.pattern}')
    print(f'Hygiene check complete: {len(violations)} violations')
    if violations:
        print('\n'.join(violations))
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Static style gate for mm_drift_lab, tests, and scripts."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_errors(text: str, name: str) -> list[str]:
    errors = []
    tree = ast.parse(text, filename=name)
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            errors.append(f'{name}:{node.lineno}: bare except forbidden')
    for idx, line in enumerate(text.splitlines(), 1):
        if len(line) > 100:
            errors.append(f'{name}:{idx}: {len(line)} columns >100')
    return errors


def main() -> None:
    paths = [p for base in ('mm_drift_lab', 'tests', 'scripts')
             for p in sorted((ROOT / base).rglob('*.py'))]
    errors = [err for path in paths for err in source_errors(path.read_text('utf-8'), str(path))]
    print(f'Checked {len(paths)} Python files, {len(errors)} violations')
    if errors:
        print('\n'.join(errors))
        raise SystemExit(1)


if __name__ == '__main__':
    main()

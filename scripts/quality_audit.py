"""Analyze complexity and covered statements for every production function."""

import argparse
import json
from pathlib import Path

from radon.complexity import cc_visit
from radon.visitors import Class

ROOT = Path(__file__).resolve().parents[1]


def audit(coverage_path: Path, output: Path) -> dict:
    coverage = json.loads(coverage_path.read_text())["files"]
    records = []
    for path in sorted((ROOT / "src/adaptivetokstream").rglob("*.py")):
        relative = str(path.relative_to(ROOT))
        data = coverage.get(relative, coverage.get(str(path), {}))
        executed = set(data.get("executed_lines", []))
        missing = set(data.get("missing_lines", []))
        for block in cc_visit(path.read_text()):
            if isinstance(block, Class):
                continue
            lines = set(range(block.lineno, block.endline + 1))
            total = len((executed | missing) & lines)
            ratio = len(executed & lines) / total if total else 0.0
            complexity = block.complexity
            crap = complexity**2 * (1 - ratio) ** 3 + complexity
            records.append({"file": relative, "function": block.fullname, "line": block.lineno,
                            "complexity": complexity, "coverage": ratio, "crap": crap})
    result = {"formula": "CC^2*(1-coverage)^3+CC", "functions": records,
              "violations": [record for record in records if record["crap"] >= 10]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"functions": len(records), "max_complexity": max(r["complexity"] for r in records),
                      "max_crap": max(r["crap"] for r in records), "violations": len(result["violations"])},
                     indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(bool(audit(args.coverage, args.output)["violations"]))

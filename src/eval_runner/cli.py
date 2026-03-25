from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_runner.consensus import ConsensusEngine, round_confidence
from eval_runner.models import load_case


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval-runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="score a single candidate file")
    score.add_argument("path", help="path to a JSON case file")
    score.add_argument("--strategy", default="quality", choices=ConsensusEngine.STRATEGIES)
    score.add_argument("--format", default="text", choices=("text", "json"))

    batch = subparsers.add_parser("batch", help="score all JSON cases in a directory")
    batch.add_argument("path", help="directory or JSON file")
    batch.add_argument("--strategy", default="quality", choices=ConsensusEngine.STRATEGIES)
    batch.add_argument("--format", default="text", choices=("text", "json"))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "score":
        return run_score(args.path, args.strategy, args.format)
    return run_batch(args.path, args.strategy, args.format)


def run_score(path: str, strategy: str, output_format: str) -> int:
    case = load_case(path)
    engine = ConsensusEngine(strategy=strategy)
    result = engine.select_best(case.responses)
    scores = engine.score_breakdown(case.responses)

    if output_format == "json":
        print(
            json.dumps(
                {
                    "source": case.source,
                    "prompt": case.prompt,
                    "strategy": result.strategy,
                    "selected": result.selected_response.name,
                    "confidence": round_confidence(result.confidence),
                    "reasoning": result.reasoning,
                    "scores": [{"name": name, "quality_score": score} for name, score in scores],
                },
                indent=2,
            )
        )
        return 0

    print(f"Source: {case.source}")
    if case.prompt:
        print(f"Prompt: {case.prompt}")
    print(f"Strategy: {result.strategy}")
    print(f"Selected: {result.selected_response.name}")
    print(f"Confidence: {round_confidence(result.confidence)}")
    print(f"Reasoning: {result.reasoning}")
    print("\nQuality Scores:")
    for name, score in scores:
        marker = "*" if name == result.selected_response.name else " "
        print(f"{marker} {name}: {score:.2f}")
    return 0


def run_batch(path: str, strategy: str, output_format: str) -> int:
    files = list_case_files(path)
    engine = ConsensusEngine(strategy=strategy)
    results = []
    winner_counts: dict[str, int] = {}

    for file_path in files:
        case = load_case(file_path)
        result = engine.select_best(case.responses)
        results.append(
            {
                "source": case.source,
                "selected": result.selected_response.name,
                "confidence": round_confidence(result.confidence),
                "reasoning": result.reasoning,
            }
        )
        winner_counts[result.selected_response.name] = winner_counts.get(result.selected_response.name, 0) + 1

    average_confidence = (
        sum(item["confidence"] for item in results) / len(results) if results else 0.0
    )

    summary = {
        "strategy": strategy,
        "cases": len(results),
        "average_confidence": round_confidence(average_confidence),
        "winner_counts": winner_counts,
        "results": results,
    }

    if output_format == "json":
        print(json.dumps(summary, indent=2))
        return 0

    print(f"Strategy: {strategy}")
    print(f"Cases: {len(results)}")
    print(f"Average Confidence: {summary['average_confidence']}")
    print("Winner Counts:")
    if winner_counts:
        for name, count in sorted(winner_counts.items(), key=lambda item: (-item[1], item[0])):
            print(f"- {name}: {count}")
    else:
        print("- none")

    print("\nPer Case:")
    for item in results:
        print(f"- {item['source']}: {item['selected']} ({item['confidence']})")
    return 0


def list_case_files(path: str) -> list[Path]:
    root = Path(path)
    if root.is_file():
        return [root]
    return sorted(root.glob("*.json"))

"""Command-line runner: handles the human-in-the-loop pause by asking you the questions.

Usage:
    python main.py "Data Analyst" "Bangalore"
    python main.py "Engineer" "Texas" --out samples/ambiguous_request
        (writes samples/ambiguous_request.json and samples/ambiguous_request.md)
"""
import argparse
import json
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from src.graph import build_graph  # noqa: E402  (after load_dotenv so keys are available)


def run(role: str, location: str, details: str = "") -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # same thread_id = resume the same run

    result = graph.invoke({"role": role, "location": location, "details": details}, config)

    # While the graph is paused, it returns an "__interrupt__" entry with our questions.
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print("\nThe agent needs more information:")
        for i, q in enumerate(payload["questions"], 1):
            print(f"  {i}. {q}")
        answer = input("\nYour answer: ").strip()
        result = graph.invoke(Command(resume=answer), config)  # resume from the paused point

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("role")
    parser.add_argument("location")
    parser.add_argument("--details", default="")
    parser.add_argument("--out", help="path prefix for output files, e.g. samples/clear_request (.json and .md are added)")
    args = parser.parse_args()

    result = run(args.role, args.location, args.details)
    print("\n" + result["brief_markdown"])

    if args.out:
        with open(args.out + ".json", "w", encoding="utf-8") as f:
            json.dump(result["brief"], f, indent=2, ensure_ascii=False)
        with open(args.out + ".md", "w", encoding="utf-8") as f:
            f.write(result["brief_markdown"])
        print(f"Saved {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()

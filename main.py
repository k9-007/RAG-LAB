"""Apply and evaluate modern RAG approaches.

Examples:
    python main.py evaluate            # benchmark all pipelines
    python main.py ask "API slow"      # run one query through every pipeline
    python main.py ask "..." --pipeline "HyDE" --trace
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table

from rag_lab.corpus import DOCUMENTS
from rag_lab.evaluation import evaluate_all
from rag_lab.pipelines import ALL_PIPELINES
from rag_lab.providers import Provider

console = Console()


def cmd_evaluate(args: argparse.Namespace) -> None:
    provider = Provider.auto()
    console.print(f"[bold]Backend:[/bold] {provider.backend}  "
                  f"[dim](set OPENAI_API_KEY to use real models)[/dim]\n")

    reports = evaluate_all(ALL_PIPELINES, provider, top_k=args.top_k)

    metrics = ["Hit@k", "Precision", "Recall", "MRR", "Grounding",
               "LLM calls", "Latency (s)"]
    table = Table(title="RAG approach comparison", show_lines=False)
    table.add_column("Pipeline", style="bold cyan")
    for m in metrics:
        table.add_column(m, justify="right")

    for r in reports:
        s = r.summary
        table.add_row(r.name, *[f"{s[m]:.3f}" for m in metrics])
    console.print(table)

    best = max(reports, key=lambda r: r.summary["Recall"])
    console.print(f"\n[green]Best recall:[/green] {best.name} "
                  f"({best.summary['Recall']:.3f})")


def cmd_ask(args: argparse.Namespace) -> None:
    provider = Provider.auto()
    console.print(f"[bold]Backend:[/bold] {provider.backend}\n")
    console.print(f"[bold]Question:[/bold] {args.question}\n")

    classes = ALL_PIPELINES
    if args.pipeline:
        classes = [c for c in ALL_PIPELINES
                   if c.name.lower() == args.pipeline.lower()]
        if not classes:
            console.print(f"[red]Unknown pipeline:[/red] {args.pipeline}")
            console.print("Available: " +
                          ", ".join(c.name for c in ALL_PIPELINES))
            sys.exit(1)

    for cls in classes:
        pipe = cls(provider)
        pipe.index(DOCUMENTS)
        result = pipe.query(args.question, top_k=args.top_k)
        console.print(f"[bold cyan]{pipe.name}[/bold cyan] "
                      f"[dim]({pipe.description})[/dim]")
        console.print(f"  retrieved: {result.retrieved_doc_ids}")
        if args.trace:
            for step in result.trace:
                console.print(f"    [dim]· {step}[/dim]")
        console.print(f"  [bold]answer:[/bold] {result.answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="benchmark all pipelines")
    p_eval.add_argument("--top-k", type=int, default=4)
    p_eval.set_defaults(func=cmd_evaluate)

    p_ask = sub.add_parser("ask", help="run a query through pipelines")
    p_ask.add_argument("question")
    p_ask.add_argument("--pipeline", help="restrict to one pipeline by name")
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--trace", action="store_true",
                       help="show each pipeline's reasoning steps")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

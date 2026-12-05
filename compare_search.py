"""
compare_search.py  -  Stage 2 experiment

Runs your 4 questions through keyword, semantic and hybrid search and shows the
top-3 chunks for each. It also saves everything to comparison_output.md so you
can read it calmly and fill in the comparison table (good / okay / bad).

IMPORTANT: the questions below are written for the SAMPLE handbook.
If you use a different handbook, edit QUESTIONS so they match it.

Run:  python compare_search.py
"""

import retriever

QUESTIONS = [
    ("Q1 Exact-match",
     "How are courses numbered for research students?"),
    ("Q2 Conceptual / paraphrased",
     "What happens if I fail an exam?"),
    ("Q3 Mixed",
     "How can a student un happy with his grades appeal for a review?"),
    ("Q4 Standard factual",
     "What is the minimum grade required to apply for branch change?"),
]

MODES = ["keyword", "semantic", "hybrid"]


def short(text, width=110):
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width] + "..."


def main():
    lines = ["# Stage 2 raw output (top-3 chunks per method)\n"]
    for label, question in QUESTIONS:
        print("=" * 78)
        print(f"{label}: {question}")
        lines.append(f"\n## {label}\n**Question:** {question}\n")
        for mode in MODES:
            results = retriever.search(question, mode, k=3)
            print(f"\n  [{mode.upper()}]")
            lines.append(f"\n### {mode}\n")
            if not results:
                print("    (no results)")
                lines.append("(no results)\n")
            for r in results:
                print(f"    {r['id']:<9} {short(r['text'])}")
                lines.append(f"- **{r['id']}**: {' '.join(r['text'].split())}\n")
        print()

    lines.append("\n\n## Your comparison table (fill this in)\n")
    lines.append("| Question | Keyword | Semantic | Hybrid | Winner | One-line reason |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for label, _ in QUESTIONS:
        lines.append(f"| {label} |  |  |  |  |  |\n")

    with open("comparison_output.md", "w", encoding="utf-8") as f:
        f.writelines(lines)
    print("Saved full output to comparison_output.md")


if __name__ == "__main__":
    main()

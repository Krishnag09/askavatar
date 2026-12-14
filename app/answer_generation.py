"""Generates answers from a query and retrieved context."""

from collections.abc import Sequence


def generate_answer(query: str, context: Sequence[str]) -> str:
    """Format the query and its context as a placeholder answer."""
    context_text = "\n".join(context) or "No matching context."
    return f"Question: {query}\nContext: {context_text}"


def main() -> None:
    print(generate_answer("How do I extract text?", ["Run the PDF ingestion module."]))


if __name__ == "__main__":
    main()

"""Render accepted design observations for LLaMEA."""

def memory_note(capacity: int, mechanisms: tuple[str, ...]) -> str:
    """Render distinct, bounded proposal observations without counting labels."""
    if not capacity or not mechanisms:
        return ""
    entries = "\n".join(f"- {item[:360]}" for item in mechanisms[-capacity:])
    return (
        "\n\nACCEPTED DESIGN MEMORY\n"
        f"{entries}\n"
        "These entries were accepted in separate cohort comparisons. Use them as "
        "design hypotheses, not as directly comparable historical scores."
    )

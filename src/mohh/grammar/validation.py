"""Validation of grammar symbols before mapping."""

from mohh.grammar.parser import Grammar


def validate_grammar(grammar: Grammar) -> None:
    """Reject undefined nonterminals and an invalid start symbol."""
    if grammar.start not in grammar.productions:
        raise ValueError("grammar start symbol is not defined")
    for choices in grammar.productions.values():
        for choice in choices:
            for token in choice:
                if token.startswith("<") and token.endswith(">"):
                    if token[1:-1] not in grammar.productions:
                        raise ValueError(f"undefined nonterminal: {token}")

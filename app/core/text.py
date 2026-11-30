"""Small text helpers for user-facing messages."""


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    """'1 page', '3 pages', '0 pages' (English: only exactly 1 is singular)."""
    word = singular if count == 1 else (plural_form or f"{singular}s")
    return f"{count} {word}"

import pytest

from app.core.text import plural


@pytest.mark.parametrize("count, expected", [(0, "0 pages"), (1, "1 page"), (2, "2 pages"), (35, "35 pages")])
def test_plural(count, expected):
    assert plural(count, "page") == expected


def test_plural_with_irregular_form():
    assert plural(1, "query", "queries") == "1 query"
    assert plural(3, "query", "queries") == "3 queries"

"""Guard the Streamlit theme config: colours under plain [theme] break the light/dark switch."""
import tomllib
from pathlib import Path

CONFIG = Path(__file__).resolve().parent.parent / "ui" / ".streamlit" / "config.toml"


def load() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))


def test_no_theme_options_directly_under_theme():
    """Any plain [theme] option makes Streamlit build a single fixed 'Custom Theme',
    and the System / Light / Dark menu switch then does nothing."""
    theme = load().get("theme", {})
    plain = {k: v for k, v in theme.items() if not isinstance(v, dict)}
    assert plain == {}, f"move these into [theme.light] and [theme.dark]: {sorted(plain)}"


def test_light_and_dark_variants_are_both_defined():
    theme = load()["theme"]
    assert theme["light"].get("primaryColor")
    assert theme["dark"].get("primaryColor")


def test_usage_statistics_stay_disabled():
    assert load()["browser"]["gatherUsageStats"] is False

"""Project-local environment loading without overriding process-level secrets."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_project_env() -> bool:
    """Load the ignored project `.env`; explicit shell variables keep precedence."""
    return load_dotenv(PROJECT_ROOT / ".env", override=False)

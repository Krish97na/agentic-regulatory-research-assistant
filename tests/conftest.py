"""Use a clean isolated SQLite schema for each test."""
import os
from pathlib import Path
import pytest
Path("data").mkdir(exist_ok=True)
os.environ.setdefault("DATABASE_URL", "sqlite:///./data/test_assistant.db")
os.environ.setdefault("LLM_PROVIDER", "demo")


@pytest.fixture(autouse=True)
def create_test_schema():
    from app.database import Base, engine
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield

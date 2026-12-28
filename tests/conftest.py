import pytest

from compliance_rag.access import UserStore
from compliance_rag.config import Settings
from compliance_rag.pipeline import CompliancePipeline


@pytest.fixture
def settings(tmp_path):
    return Settings(audit_file=tmp_path / "audit.jsonl", audit_key="test-key")


@pytest.fixture
def pipe(settings):
    return CompliancePipeline(settings)


@pytest.fixture
def users(settings):
    store = UserStore(settings.users_file)
    return {k: store.authenticate(f"demo-{k}") for k in ("guest", "analyst", "officer")}

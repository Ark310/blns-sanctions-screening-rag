import pytest
from fastapi import HTTPException

from app.config import Settings
from app.deps import build_deps, require_api_key


def test_build_deps_constructs_components():
    s = Settings(_env_file=None)
    deps = build_deps(s)
    assert deps.settings is s
    assert deps.llm is not None and deps.store is not None


def test_require_api_key_noop_when_unset():
    s = Settings(_env_file=None, BLNS_API_KEY="")
    # should not raise
    require_api_key(x_api_key=None, settings=s)


def test_require_api_key_enforced_when_set():
    s = Settings(_env_file=None, BLNS_API_KEY="test-key")
    require_api_key(x_api_key="test-key", settings=s)  # ok
    with pytest.raises(HTTPException) as exc:
        require_api_key(x_api_key="wrong", settings=s)
    assert exc.value.status_code == 401
    with pytest.raises(HTTPException):
        require_api_key(x_api_key=None, settings=s)

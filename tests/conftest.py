"""Never run the test suite against a developer's shared service."""

import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_service(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.delenv("SPAWNFLOW_ENGINE_URL", raising=False)
        env.delenv("SPAWNFLOW_ENGINE_TOKEN", raising=False)
        env.setenv("SPAWNFLOW_DAEMON_HOME", str(tmp_path_factory.mktemp("engine")))
        yield

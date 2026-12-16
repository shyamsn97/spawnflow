"""CLI subpackage (`spawnflow` entrypoint)."""

# Shared by the managed Claude preset, plugin hook and Engine ingestion guard.
CLAUDE_DELEGATION_TOOLS = ("Agent", "Task", "TeamCreate", "TeamDelete", "SendMessage")


def main(argv=None):
    from .main import main as run

    return run(argv)

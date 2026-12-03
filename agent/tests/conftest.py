import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "agent", ROOT / "packer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture
def job():
    from agent_fakes import make_job

    return make_job()

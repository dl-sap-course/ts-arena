"""`tsarena --version` prints the installed kit version."""

import pytest

from tsarena import __version__
from tsarena.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f"tsarena {__version__}"

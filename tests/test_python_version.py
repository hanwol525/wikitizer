"""The project runs on Python 3.14 (README.md, "Running it" -> "0. Setup").

One guard, so a virtualenv built on an older interpreter fails the suite with a pointer to
the fix instead of an unrelated error somewhere else. It checks only the floor: 3.15 isn't
supported yet either, but some pinned compiled dependencies have no 3.15 wheels, so the
install step already stops there. Fully offline.
"""

import sys

MIN_PYTHON = (3, 14)


def test_python_is_at_least_3_14():
    running = ".".join(str(part) for part in sys.version_info[:3])
    assert sys.version_info >= MIN_PYTHON, (
        f"wikitizer needs Python 3.14, but these tests are running on Python {running}. "
        'Rebuild the virtualenv on Python 3.14: see README.md, "Running it" -> "0. Setup".'
    )

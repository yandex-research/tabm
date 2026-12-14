# `bin` package.
#
# The entry-point modules (`model.py`, `tune.py`, `evaluate.py`,
# `ensemble.py`, `go.py`) are **upstream** and are kept byte-identical
# for academic integrity. They rely on an upstream-style
# ``sys.path.append`` guard when run as a script; the presence of this
# ``__init__.py`` makes ``bin`` a legitimate sub-package so that
# ``python -m bin.model ...`` and ``python src/bin/model.py ...`` are
# both valid entry paths once ``src/`` is on ``sys.path`` (pytest's
# ``pythonpath = ["src"]`` covers the test run; users running from
# the repo root get it via the script-local guard in each upstream
# entry-point).

.PHONY: default clean doctest lint pre-commit typecheck

default:
	echo "Hello, World!"

clean:
	find . -type f -name "*.py[co]" -delete -o -type d -name __pycache__ -delete
	rm -rf .ipynb_checkpoints
	rm -rf .mypy_cache
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf dist

docs:
	uv run pdoc -d google --math --no-include-undocumented src/tabm.py

doctest:
	uv run xdoctest src/tabm.py
	uv run tests/test_code_blocks.py README.md

lint:
	uv run typos src/tabm.py
	uv run typos notebooks/example.ipynb
	uv run typos README.md
	uv run ruff check src/tabm.py
	uv run ruff format --check src/tabm.py

# The order is important.
pre-commit: clean lint doctest typecheck

typecheck:
	uv run mypy src/tabm.py

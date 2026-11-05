VENV := .venv
PY := $(VENV)/bin/python

.PHONY: test
test: $(VENV)/.installed
	$(PY) -m pytest -q

$(VENV)/.installed: pyproject.toml
	python3 -m venv $(VENV)
	$(PY) -m pip install -q -e '.[dev]'
	touch $@

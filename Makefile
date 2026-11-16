PY ?= .venv/bin/python
.PHONY: test smoke sync-up sync-down figures
test:
	$(PY) -m pytest -q
smoke:
	./scripts/smoke.sh
sync-up:
	./slurm/sync_up.sh
sync-down:
	./slurm/sync_down.sh
figures:
	$(PY) scripts/make_figures.py

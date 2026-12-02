# One target per step where one exists; later steps run their modules directly (README.md).
PY ?= $(HOME)/.venvs/lhybrid/bin/python
export PYTENSOR_FLAGS = cxx=
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: smoke S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11 S12 S13 S14 S15 S16 S17 S18 S19 S20 S21 S22 S23 S24

smoke:
	$(PY) -m src.common.smoke

S01:
	$(PY) -m src.fetch.inventory

S02:
	@echo 'S02 has no make target: run the modules named in README.md'

S03:
	@echo 'S03 not run (Taiwan validation deferred)'

S04:
	@echo 'S04 has no make target: run the modules named in README.md'

S05:
	$(PY) -m src.clean.rasters
	$(PY) -m src.clean.rain_qm
	$(PY) -m src.clean.inventory
	$(PY) -m src.clean.freeze

S06:
	$(PY) -m src.features.factors

S07:
	$(PY) -m src.graph.build

S08:
	$(PY) -m src.eval.leakage

S09:
	@echo 'S09 has no make target: run the modules named in README.md'

S10:
	@echo 'S10 has no make target: run the modules named in README.md'

S11:
	@echo 'S11 has no make target: run the modules named in README.md'

S12:
	@echo 'S12 has no make target: run the modules named in README.md'

S13:
	@echo 'S13 has no make target: run the modules named in README.md'

S14:
	@echo 'S14 has no make target: run the modules named in README.md'

S15:
	@echo 'S15 has no make target: run the modules named in README.md'

S16:
	@echo 'S16 has no make target: run the modules named in README.md'

S17:
	@echo 'S17 has no make target: run the modules named in README.md'

S18:
	@echo 'S18 deferred (Taiwan; README.md)'

S19:
	@echo 'S19 has no make target: run the modules named in README.md'

S20:
	@echo 'S20 has no make target: run the modules named in README.md'

S21:
	@echo 'S21 has no make target: run the modules named in README.md'

S22:
	@echo 'S22 has no make target: run the modules named in README.md'

S23:
	@echo 'S23 has no make target: run the modules named in README.md'

S24:
	@echo 'S24 has no make target: run the modules named in README.md'

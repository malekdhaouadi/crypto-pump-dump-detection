CONDA_ENV := pnd
RUN       := conda run -n $(CONDA_ENV) --no-capture-output
PY        := $(RUN) python

INTERVAL := 1h
START := 2020-10-01
END   := 2021-06-01

.PHONY: all setup data features eventstudy networks models figures report test clean

all: data features eventstudy networks models figures report

setup:
	conda env create -f environment.yml || conda env update -f environment.yml --prune
	$(RUN) pip install -e .
	$(RUN) nbstripout --install

data:
	$(PY) -m pnd.data klines --symbols-file data/symbols.txt \
		--interval $(INTERVAL) --start $(START) --end $(END)

features:
	$(PY) -m pnd.features build-ranking

eventstudy:
	$(PY) -m pnd.eventstudy run

networks:
	$(PY) -m pnd.networks run

models:
	$(PY) -m pnd.models run --seeds 0 1 2 3 4

figures:
	$(PY) -m pnd.eval figures

report:
	$(RUN) latexmk -pdf -cd report/main.tex

test:
	$(RUN) pytest -q

clean:
	rm -rf results/tmp .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
# crypto-pump-dump-detection

Target-coin prediction and coordination detection for Telegram pump-and-dump schemes.

Module Projet math et assurance - Specialite Infini, 2026-2027.

## Install
    conda env create -f environment.yml
    conda activate pnd
    pip install -e .

## Run
    make data features eventstudy networks models figures report

## Results
| Model | HR@1 | HR@10 | HR@30 |
|-------|------|-------|-------|
| Ours  | -    | -     | -     |

Paper reference (SNN_S): 0.277 / 0.623 / 0.823.

## Ethics
Upstream coordination-detection repo has no license: no code or data copied.
`make data` downloads public Binance data into a git-ignored folder.
Telegram channel IDs anonymised (C001, ...) in every output.
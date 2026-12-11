# Data

Nothing in `data/raw/` is committed. `make data` fills it.

## Binance klines
Automated via `python -m pnd.data klines`.

## Telegram pump announcements
MANUAL step. Upstream repo has no license, so we do not redistribute.
Place at `data/raw/telegram/pumps.parquet` with columns:
event_id, channel_id, announce_ts, pump_ts, exchange, symbol.
Anonymise channel_id before saving. Never commit this file.
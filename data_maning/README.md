# data_maning

Скрипты сбора корпуса судебных актов с sudact.ru.

- `sudact_download.py` / `sudact_download.ps1` — скачивание решений.

Результат складывается в `../data/raw/`:
- `sudact_decisions_restoration/` — споры о восстановлении на работе
- `sudact_nezakonnoe_uvolnenie_150/` — незаконное увольнение
- `plenums/` — постановления Пленума ВС РФ

Дальше корпус обрабатывается пайплайном из `../embedder_docker/`.

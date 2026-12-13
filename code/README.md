# ttc_replan (каталог `code/`)

Python-пакет замкнутого эксперимента по перепланированию D\* Lite по
порогу TTC: сравнение событийной политики (ET) с периодической базовой
линией PER-matched и config-driven протоколы воспроизведения.

Путь импорта: `ttc_replan`. Каталог в репозитории: `code/`.

Документация на уровне репозитория:

| Документ | Содержание |
|----------|------------|
| [`../docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) | Freeze, seeds, CSV, CLI, пересчёт без ре-сима |
| [`freeze/SEEDS.md`](freeze/SEEDS.md) | SHA-пины seed и идентификатор freeze |
| [`../docs/USAGE.md`](../docs/USAGE.md) | CLI, протоколы, конфиги |
| [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) | Модули и поток данных |

## Установка

Из корня репозитория:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

## Запуск

```powershell
python -m pytest -q
python run_all.py --list
python run_all.py --smoke --workers 2
python run_all.py
python run_all.py --recompute
```

`--recompute` пересобирает таблицы из `episodes.csv` без симулятора
(confirmatory → analysis in-place; H4 → TOST in-place в matching-run;
App. C/D → `dense_tau --from-episodes`). Флаги: `--results-dir`,
`--episodes`, `--matching-run` — см. [`../docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md).

Результаты записываются в `code/results/<run_id>/` (каталог в `.gitignore` пакета).
Замороженные периоды и gate: `freeze/` (см. [`freeze/SEEDS.md`](freeze/SEEDS.md)).

Лицензия — корневой [`LICENSE`](../LICENSE) (MIT).

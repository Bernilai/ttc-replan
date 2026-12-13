# Использование `ttc_replan`

Команды выполняются из **корня репозитория** после
`python -m pip install -e ".[dev]"`. Рабочий каталог пакета — `code/`.

## Установка

```powershell
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Зависимости: `numpy`, `pyyaml`, `pandas`, `matplotlib`, `scipy`, `pytest`.
Python ≥ 3.10.

## Воспроизведение

Точка входа — корневой `run_all.py`:

```powershell
python run_all.py                 # полный пайплайн
python run_all.py --smoke --workers 2
python run_all.py --list
python run_all.py --block h4_matched --workers 8
python run_all.py --recompute     # таблицы из episodes.csv, без симулятора
```

### Пересчёт таблиц (`--recompute`)

Симулятор не вызывается. Читаются только сохранённые `episodes.csv`
под `code/results/` (см. [REPRODUCIBILITY.md](REPRODUCIBILITY.md)):

- confirmatory → `ttc_replan.analysis` **in-place**;
- H4 → `ttc_replan.tost` **in-place** в каталог `--matching-run`
  (рядом с его `episodes.csv`);
- App. C/D → `dense_tau --from-episodes` по своим каталогам.

```powershell
python run_all.py --recompute
python run_all.py --recompute --results-dir code\results\run_main_confirmatory_20261213_154913
python run_all.py --recompute --episodes code\results\run_main_confirmatory_20261213_154913\episodes.csv
python run_all.py --recompute --matching-run code\results\h4_matched_20261213T124346Z
```

| Флаг | С `--recompute` |
|------|-----------------|
| `--results-dir` | Каталог confirmatory с `episodes.csv` |
| `--episodes` | Прямой путь к confirmatory CSV (перекрывает `--results-dir`) |
| `--matching-run` | Каталог H4 для TOST in-place |
| `--out` | Каталог вывода analysis (по умолчанию — confirmatory) |
| `--appendix` | Дополнительно App. C/D при явных путях (полный `--recompute` уже включает их при наличии CSV) |

### Полный прогон

Порядок: main_confirmatory → h4_matched → tost → appendix_c/d dense-τ →
et_ladder → perception → horizon → clearance → qualitative.
После `h4_matched` путь для TOST (`--matching-run`) берётся из
`code/results/LATEST_RUN.txt`.

Блок вне набора по умолчанию: `--block appendix_a_h4_rematch`.

Для confirmatory-блоков validation gate должен быть PASS.
Канон confirmatory: `--full --phase main --matching-cycle 3 --main-confirmatory`
(не `--phase all` без `--full`).

Docker:

```bash
docker build -t ttc-replan .
docker run --rm ttc-replan
docker run --rm ttc-replan python -m pytest -q
```

### Фиксация прогона

1. Версия Python и `pip freeze` (или окружение из `environment.yml`).
2. Коммит git и закреплённый `requirements.txt`.
3. Сиды и протоколы из `code/configs/`.
4. Каталог `code/results/<run_id>/` с таблицами и `run_manifest.json`.

## Тесты

```powershell
python -m pytest -q
```

## Модули пакета

Прямой вызов модуля — для отладки отдельного протокола:

```powershell
python -m ttc_replan.experiment --help
python -m ttc_replan.matching_protocol --protocol h4_matched --workers 8
python -m ttc_replan.dense_tau --protocol appendix_c_dense_tau --workers 8
python -m ttc_replan.sensitivity --protocol sensitivity_perception --workers 8
python -m ttc_replan.tost --protocol tost_h4_equivalence --matching-run <h4_run_dir> --out <h4_run_dir>
python -m ttc_replan.plot_scenarios --protocol qualitative_maps
```

Для воспроизведения статьи достаточно `python run_all.py`.
Для пересчёта таблиц из уже имеющихся CSV — `python run_all.py --recompute`.

### Флаги `ttc_replan.experiment`

| Флаг | Назначение |
|------|------------|
| `--config PATH` | YAML эксперимента |
| `--calibration-seeds` / `--validation-seeds` / `--main-seeds` | Переопределение seed-файлов |
| `--results-dir` | Корень каталогов вывода |
| `--run-dir` | Каталог фаз |
| `--phase` | `calibrate` \| `validate` \| `main` \| `all` |
| `--quick` / `--full` | Smoke либо полные C/V/M seed |
| `--matching-cycle {1,2,3}` | Волна PER-matching |
| `--main-confirmatory` | H1–H3 whitelist (14 ячеек) |
| `--workers N` | Число процессов эпизодов |
| `--force-main` | Обход gate (несовместим с `--main-confirmatory`; только отладка) |

Замороженные периоды и gate для main confirmatory:
`code/freeze/main_confirmatory/`.

## Протоколы (YAML)

Профили: `code/configs/protocols/*.yaml`.

Дополнительные seeds: `seeds_h4_*.txt`, `seeds_h4_rematch_*.txt`,
`seeds_clearance_match_*.txt`, `seeds_matching_wave{2,3}_*.txt`.
Периоды perception: `code/freeze/perception/periods.json`.

## Анализ и графики

```powershell
python -m ttc_replan.analysis --episodes code\results\<run>\episodes.csv --out code\results\<run>
python -m ttc_replan.analysis --results-dir code\results\<run> --out code\results\<run>
```

Параметры: `--exploratory-adjustment {none,fdr_bh}`,
`--bootstrap-resamples N`. Модуль `plotting.generate_all_plots(df, output_dir)`
строит кривые collision / compute / Pareto / success.

Для TOST на H4 предпочтительно писать таблицы **in-place** в каталог
matching-run (`--out` = `--matching-run`), как это делает `run_all.py --recompute`.

## Конфиги и seeds

### `configs/config.yaml`

Задаёт сетку, агента, симуляцию (10 Гц, горизонт 6 с), уровни
τ ∈ {0.3, 0.6, 1.0, 1.5, 2.5, 4.0}, список сценариев и полосу
matching 0.95–1.05.

### Сценарии

Описание: `configs/scenarios_v2.yaml`. Имена фабрики `get_scenario`:

- `open-crossing`
- `maze-office`
- `corridor-hard`
- `heldout-intersection-cut-in`

### Роли seed

| Файл | Роль |
|------|------|
| `seeds_calibration.txt` / `seeds_matching_wave2_calibration.txt` / `seeds_matching_wave3_calibration.txt` | Калибровка T_per |
| `seeds_validation.txt` / `seeds_matching_wave2_validation.txt` / `seeds_matching_wave3_validation.txt` | Validation gate |
| `seeds_main.txt` | Основной / main confirmatory прогон |
| `seeds_h4_*.txt` | H4 matched / App. C / App. B |
| `seeds_h4_rematch_*.txt` | App. A rematch |
| `seeds_pilot.txt`, `seeds.txt` | Вспомогательные / demos |

### Main confirmatory (H1–H3)

`code/freeze/main_confirmatory/`:

- `calibration_periods.yaml` — замороженные T_per
- `validation_gate.json` — результат gate
- `analysis_flags.json` — флаги анализа

Периоды **не** пересчитываются по collision/success основного прогона.
Идентификаторы freeze-прогонов, SHA seed и пересчёт таблиц без ре-сима —
в [REPRODUCIBILITY.md](REPRODUCIBILITY.md) и `code/freeze/SEEDS.md`.

## Артефакты запуска

В каталоге run под `code/results/<run_id>/`:

- `episodes.csv` / `episodes.jsonl`
- `calibration_periods.yaml`, калибровочные CSV
- `validation_gate.json`, matching-таблицы
- `run_manifest.json`
- после анализа: `tables/`, `figures/`

См. также [ARCHITECTURE.md](ARCHITECTURE.md).

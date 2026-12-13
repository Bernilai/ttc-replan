# Воспроизводимость эксперимента

Канон freeze: **2026-12-13**. Цифры статьи и таблицы ниже привязаны к этому снимку прогонов.

Команды — из **корня репозитория** после `python -m pip install -e ".[dev]"`.
При прямом вызове модулей без editable-install: `$env:PYTHONPATH = "code"` (PowerShell).

## Seed-наборы

| Роль | Файл | Назначение |
|------|------|------------|
| Основной (H1–H3, прил. D) | `code/configs/seeds_main.txt` | 100 seed подтверждающего прогона и dense-\(\tau\) App. D |
| H4 / прил. C | `code/configs/seeds_h4_*.txt` | matching H4 и exploratory dense-\(\tau\) App. C |
| Калибровка / validation | `code/configs/seeds_*.txt`, wave2/wave3 | периоды PER и gate |

Протоколы YAML: `code/configs/protocols/`. Замороженные периоды confirmatory:
`code/freeze/main_confirmatory/`. SHA-пины seed и идентификатор freeze —
в `code/freeze/SEEDS.md`.

## Где лежат CSV и манифесты

Выходы прогонов — только под `code/results/` (каталог в `.gitignore` пакета; локальные дампы не коммитятся).

| Блок | Каталог (freeze 2026-12-13) |
|------|-----------------------------|
| Confirmatory H1–H3 | `code/results/run_main_confirmatory_20261213_154913/` |
| H4 matching | `code/results/h4_matched_20261213T124346Z/` |
| TOST H4 (in-place) | `code/results/h4_matched_20261213T124346Z/` (`tables/tost_t1.csv`) |
| Прил. C | `code/results/appendix_c_dense_tau_20261213T131103Z/` |
| Прил. D | `code/results/appendix_d_dense_tau_20261213T131123Z/` |

Полный локальный прогон пишет `episodes.csv`, `run_manifest.json`, `tables/`.
Для **пересчёта таблиц** достаточно одних `episodes.csv` под соответствующими
каталогами. Указатель последнего matching/confirmatory run:
`code/results/LATEST_RUN.txt`.

## CLI: confirmatory и H4

```powershell
# Полный пайплайн статьи (оркестратор)
python run_all.py
python run_all.py --list
python run_all.py --block main_confirmatory --workers 8
python run_all.py --block h4_matched --workers 8

# Прямой confirmatory H1–H3 (14 ячеек) — канон
python -m ttc_replan.experiment --full --phase main --matching-cycle 3 --main-confirmatory --workers 8

# H4 matching
python -m ttc_replan.matching_protocol --protocol h4_matched --workers 8

# Прил. C / D (dense-τ)
python -m ttc_replan.dense_tau --protocol appendix_c_dense_tau --workers 8
python -m ttc_replan.dense_tau --protocol appendix_d_dense_tau --workers 8
```

Confirmatory требует связку `--full --phase main --matching-cycle 3 --main-confirmatory`
(не `--phase all` без `--full` и без этих ограничений).

## Одна команда: пересчёт по CSV без ре-сима

Симулятор **не** вызывается. Пересчёт читает только сохранённые `episodes.csv`
под `code/results/` (готовые таблицы и манифесты не обязательны).

```powershell
# По умолчанию: freeze-каталоги 2026-12-13, если их episodes.csv на месте
python run_all.py --recompute

# Явные пути
python run_all.py --recompute --results-dir code\results\run_main_confirmatory_20261213_154913
python run_all.py --recompute --episodes code\results\run_main_confirmatory_20261213_154913\episodes.csv
python run_all.py --recompute --matching-run code\results\h4_matched_20261213T124346Z
```

Релевантные флаги:

| Флаг | Назначение |
|------|------------|
| `--recompute` | Пересбор таблиц из `episodes.csv`, без симулятора |
| `--results-dir` | Каталог confirmatory-прогона с `episodes.csv` |
| `--episodes` | Прямой путь к confirmatory `episodes.csv` (перекрывает `--results-dir`) |
| `--matching-run` | Каталог H4 (`h4_matched_…`) с `episodes.csv` для TOST |
| `--out` | Куда писать analysis (по умолчанию — каталог confirmatory) |
| `--appendix` | При явных `--episodes` / `--results-dir` / `--matching-run` дополнительно пересобрать App. C/D |

Поведение блоков:

- **Confirmatory** → `ttc_replan.analysis` **in-place** (таблицы в том же каталоге, что и `episodes.csv`, либо в `--out`).
- **H4 / TOST** → `ttc_replan.tost` пишет **in-place** в каталог `--matching-run` рядом с его `episodes.csv` (`tables/tost_t1.csv`), а не в отдельный `tost_h4_equivalence_<stamp>/`.
- **App. C/D** → `ttc_replan.dense_tau --from-episodes` по своим каталогам с `episodes.csv` (на полном `--recompute` по умолчанию; при явных путях — с `--appendix`).

| Блок | Модуль | Вход |
|------|--------|------|
| Табл. 4–8 (H1–H3) | `ttc_replan.analysis` | confirmatory `episodes.csv` |
| Табл. 10 (H4) | `ttc_replan.tost` | H4 `episodes.csv` + `matched_cells` в `tost_h4_equivalence.yaml` |
| Прил. C/D | `ttc_replan.dense_tau --from-episodes` | dense-τ `episodes.csv` |

Эквивалент по модулям:

```powershell
python -m ttc_replan.analysis `
  --episodes code\results\run_main_confirmatory_20261213_154913\episodes.csv `
  --out code\results\run_main_confirmatory_20261213_154913

python -m ttc_replan.tost `
  --protocol tost_h4_equivalence `
  --matching-run code\results\h4_matched_20261213T124346Z `
  --out code\results\h4_matched_20261213T124346Z

python -m ttc_replan.dense_tau --from-episodes code\results\appendix_c_dense_tau_20261213T131103Z
python -m ttc_replan.dense_tau --from-episodes code\results\appendix_d_dense_tau_20261213T131123Z
```

## Соответствие таблицам статьи

| Табл. / блок | Откуда брать |
|--------------|--------------|
| Табл. 4–8 (H1–H3) | confirmatory `episodes.csv` → `ttc_replan.analysis` → `tables/summary_*`, `paper_summary` |
| Табл. 9 (main transfer) | полный confirmatory run: `matching_quality_main.csv` (не восстанавливается одним `episodes.csv`) |
| Табл. 10 (H4) | H4 `episodes.csv` → `ttc_replan.tost --out <h4_run_dir>` → `tables/tost_t1.csv` |
| Прил. C | `appendix_c_dense_tau_…/episodes.csv` → `--from-episodes` → `tables/summary_vs_tau.csv`, `knee_decision.json` |
| Прил. D | `appendix_d_dense_tau_…/episodes.csv` → `--from-episodes` → `tables/summary_vs_tau.csv`, `h1prime_decision.json` |

См. также `docs/USAGE.md` (общий CLI) и `code/README.md`.

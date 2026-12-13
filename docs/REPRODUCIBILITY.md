# Воспроизводимость эксперимента

Канон freeze: **2026-12-13**. Цифры статьи и таблицы ниже привязаны к этому снимку прогонов.
Подробный инвентарь и копии манифестов: `artifacts_teacher_review/`
(см. `artifacts_teacher_review/INDEX.md`, `artifacts_teacher_review/manifests/`).

Команды — из **корня репозитория** после `python -m pip install -e ".[dev]"`.
При прямом вызове модулей без editable-install: `$env:PYTHONPATH = "code"` (PowerShell).

## Seed-наборы

| Роль | Файл | Назначение |
|------|------|------------|
| Основной (H1–H3, прил. D) | `code/configs/seeds_main.txt` | 100 seed подтверждающего прогона и dense-\(\tau\) App. D |
| H4 / прил. C | `code/configs/seeds_h4_*.txt` | matching H4 и exploratory dense-\(\tau\) App. C |
| Калибровка / validation | `code/configs/seeds_*.txt`, wave2/wave3 | периоды PER и gate |

Протоколы YAML: `code/configs/protocols/`. Замороженные периоды confirmatory:
`code/configs/frozen/main_confirmatory/`.

## Где лежат CSV и манифесты

### Production-прогоны freeze (исходники)

| Блок | Каталог |
|------|---------|
| Confirmatory H1–H3 | `code/results/run_main_confirmatory_20261213_154913/` |
| H4 matching | `code/results/h4_matched_20261213T124346Z/` |
| TOST H4 | `code/results/tost_h4_equivalence_20261213T124859Z/` (или рядом в manifests) |
| Прил. C | `code/results/appendix_c_dense_tau_20261213T131103Z/` |
| Прил. D | `code/results/appendix_d_dense_tau_20261213T131123Z/` |

В каждом run обычно есть `episodes.csv`, `run_manifest.json`, каталог `tables/`.

### Копии для ревью / аудита

`artifacts_teacher_review/manifests/` — копии манифестов и указатели на run id.
Экспорт таблиц для статьи: `artifacts_teacher_review/tables_export/`.
Цифры одним файлом: `artifacts_teacher_review/ЦИФРЫ_ДЛЯ_СТАТЬИ.md`.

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
(не `--phase all` без этих ограничений).

## Одна команда: пересчёт по CSV без ре-сима

Симулятор **не** вызывается — только анализ сохранённых эпизодов:

```powershell
python -m ttc_replan.analysis `
  --episodes code\results\run_main_confirmatory_20261213_154913\episodes.csv `
  --out code\results\run_main_confirmatory_20261213_154913
```

TOST по каталогу matching-run:

```powershell
python -m ttc_replan.tost `
  --protocol tost_h4_equivalence `
  --matching-run code\results\h4_matched_20261213T124346Z
```

## Соответствие таблицам статьи

| Табл. / блок | Откуда брать |
|--------------|--------------|
| Табл. 4–8 (H1–H3) | confirmatory `episodes.csv` → `ttc_replan.analysis` → `tables/summary_*`, `paper_summary` |
| Табл. 9 (main transfer) | тот же confirmatory run + `matching_quality_main` / `artifacts_teacher_review/admission_confirmatory/` |
| Табл. 10 (H4) | `h4_matched_…` + admission / TOST |
| Прил. C | `appendix_c_dense_tau_…/tables/summary_vs_tau.csv`, `knee_decision.json` |
| Прил. D | `appendix_d_dense_tau_…/tables/summary_vs_tau.csv`, `h1prime_decision.json` |

См. также `docs/USAGE.md` (общий CLI) и `code/README.md`.

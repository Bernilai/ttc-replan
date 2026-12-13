# Архитектура `ttc_replan`

Пакет замкнутого эксперимента «порог TTC → перепланирование D\* Lite»
и стек протоколов (H1–H3 main confirmatory, H4 matched, dense-τ,
sensitivity, TOST, qualitative maps). Исходный код расположен в `code/`;
путь импорта: `ttc_replan`.

## Карта модулей

| Модуль | Ответственность |
|--------|-----------------|
| `scenarios` / `ttc` / `triggers` / `dstar_lite` / `simulator` | Ядро эпизода |
| `experiment` | Main confirmatory: calibrate → validate → main |
| `matching` | Отчёты частоты (main confirmatory gate) |
| `matching_exposure` | Shared-censored-exposure ρ (estimator A) |
| `matching_protocol` | H4: C→V→T→M по YAML |
| `dense_tau` | App. C/D + ET ladder holes |
| `sensitivity` | Perception / horizon / clearance |
| `tost` | TOST на matched episode sets |
| `plot_scenarios` | Качественные карты сценариев |
| `protocol` / `batch` | Загрузка YAML и общий батч эпизодов |
| `analysis` / `plotting` / `stats` | Таблицы и модели |

## Протоколы (`code/configs/protocols/`)

| YAML | Блок статьи |
|------|-------------|
| *(experiment CLI `--main-confirmatory`)* | H1–H3 main confirmatory |
| `h4_matched.yaml` | H4 (matched cells) |
| `appendix_a_h4_rematch.yaml` | App. A rematch |
| `appendix_c_dense_tau.yaml` | App. C exploratory dense-τ |
| `appendix_d_dense_tau.yaml` | App. D / H1′ dense-τ |
| `et_ladder_holes.yaml` | ET ladder holes (descriptive) |
| `sensitivity_perception.yaml` | §4.6 perception |
| `sensitivity_horizon.yaml` | App. B horizon |
| `ablation_clearance.yaml` | §4.7 Δclearance |
| `tost_h4_equivalence.yaml` | TOST on H4 cells |
| `qualitative_maps.yaml` | Scenario maps |

Замороженные периоды / gate confirmatory и perception: `code/freeze/`
(см. `code/freeze/SEEDS.md`). Seed-файлы и протоколы остаются в
`code/configs/`.

## Поток данных

```text
configs/protocols/*.yaml + seeds (+ freeze/ for confirmatory periods)
        │
        ▼
  protocol.load_protocol
        │
        ├─ experiment          → main confirmatory episodes → analysis/plotting
        ├─ matching_protocol   → C/V/T/M → h4 tables + figures
        ├─ dense_tau           → ET grid → knee / H1′ models
        ├─ sensitivity         → factor sweep → summary tables
        ├─ tost                → H4 episodes (+ matched_cells) → TOST table
        └─ plot_scenarios      → PNG/PDF maps
```

Результаты записываются в `code/results/<run_id>/`.

Точка входа: `python run_all.py` (`--list`, `--smoke`, `--workers N`,
`--recompute`).

### Пересчёт без симулятора

`python run_all.py --recompute` не вызывает симулятор и пересобирает таблицы
из уже сохранённых `episodes.csv`:

- confirmatory → `analysis` in-place;
- H4 → `tost` **in-place** в каталог matching-run;
- App. C/D → `dense_tau --from-episodes`.

Флаги: `--results-dir`, `--episodes`, `--matching-run` (подробности —
в [REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

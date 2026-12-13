# Freeze seed pins

Канон freeze: **2026-12-13** (`freeze_20261213_seeds_main_4eb17218`).

Seed-файлы и протоколы остаются в `code/configs/` (и `code/configs/protocols/`).
Этот каталог (`code/freeze/`) хранит замороженные периоды, gate и whitelist
confirmatory / perception — не сами списки seed.

## Seed-наборы (пути)

| Роль | Файл | Назначение |
|------|------|------------|
| Основной (H1–H3, прил. D) | `code/configs/seeds_main.txt` | 100 seed подтверждающего прогона и dense-τ App. D |
| H4 / прил. C | `code/configs/seeds_h4_*.txt` | matching H4 и exploratory dense-τ App. C |
| Калибровка / validation | `code/configs/seeds_*.txt`, wave2/wave3 | периоды PER и gate |

## Freeze-артефакты здесь

| Путь | Содержимое |
|------|------------|
| `main_confirmatory/calibration_periods.yaml` | замороженные T_per (не refit) |
| `main_confirmatory/validation_gate.json` | wave-3 gate; 24-cell main blocked |
| `main_confirmatory/analysis_flags.json` | whitelist 14 confirmatory cells |
| `perception/periods.json` | периоды sensitivity perception |

Подробности CLI и CSV-каталогов — в [`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md).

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

## SHA pins (freeze 2026-12-13)

| Файл | sha256 (полный) | Где закреплён |
|------|-----------------|---------------|
| `configs/seeds_main.txt` | `4eb17218706c2ec7b60662604399380dada45ea3c0e1739a2305aa6acd5254de` | `appendix_d_dense_tau.yaml`, `et_ladder_holes.yaml` |
| `configs/seeds_h4_main.txt` | `d72f55700ca9b8708a09a8fcee33a88f25b8c1901e55ce7544c2f361d5a10b25` | `appendix_c_dense_tau.yaml` |

`freeze_id`: `freeze_20261213_seeds_main_4eb17218`.  
Это **новый** канон на текущих файлах диска, не восстановление исторического
SHA `040c581e…` (`historical_seed_replay: false` в dense-τ YAML).

Проверка (PowerShell, из корня репозитория):

```powershell
Get-FileHash code\configs\seeds_main.txt -Algorithm SHA256
Get-FileHash code\configs\seeds_h4_main.txt -Algorithm SHA256
```

## Freeze-артефакты здесь

| Путь | Содержимое |
|------|------------|
| `main_confirmatory/calibration_periods.yaml` | замороженные T_per (не refit) |
| `main_confirmatory/validation_gate.json` | wave-3 gate; 24-cell main blocked |
| `main_confirmatory/analysis_flags.json` | whitelist 14 confirmatory cells |
| `perception/periods.json` | периоды sensitivity perception |

Подробности CLI и CSV-каталогов — в [`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md).

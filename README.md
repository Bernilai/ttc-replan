# Перепланирование по TTC с D\* Lite

Репозиторий программного обеспечения факторного эксперимента в замкнутом
контуре: исследуется, **когда** вызывать фиксированный сеточный планировщик.
Объект исследования — влияние порога \(\tau\) триггера time-to-collision
(TTC) на долю столкновений и вычислительную нагрузку D\* Lite при движении
среди динамических препятствий. Во всех научных условиях планировщик
зафиксирован; варьируется только порог триггера. Базовая линия —
периодическое перепланирование **PER-matched** с калибровкой средней
частоты вызовов.

## Авторы

- **И. Д. Болотов** (I. D. Bolotov)

## Состав

- Симулятор замкнутого контура с динамическими препятствиями и фиксированным планировщиком D\* Lite
- Событийная (ET) политика по TTC и периодическая базовая линия PER-matched
- Протоколы: H1–H3 main confirmatory, H4 matched, dense-\(\tau\), sensitivity, TOST, qualitative maps
- Протоколы и seed-файлы в `code/configs/`; freeze-артефакты в `code/freeze/`

## Установка

Требования: **Python 3.10+** (проверено на 3.12). Команды приведены для
Windows PowerShell и POSIX.

```powershell
git clone <repository-url>
cd <repo-root>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

Conda: [`environment.yml`](environment.yml).  
Docker:

```bash
docker build -t ttc-replan .
docker run --rm ttc-replan
```

Зависимости заданы в [`requirements.txt`](requirements.txt):
`numpy`, `PyYAML`, `pandas`, `matplotlib`, `scipy`, `pytest`.

## Воспроизведение

Полный пайплайн статьи:

```powershell
python -m pytest -q
python run_all.py
```

Проверочный (smoke) прогон и перечень блоков:

```powershell
python run_all.py --smoke --workers 2
python run_all.py --list
```

По умолчанию `run_all.py` выполняет scored-блоки в порядке:
main_confirmatory → h4_matched → tost → dense C/D → et_ladder → perception →
horizon → clearance → qualitative. После H4 каталог matching-run для TOST
подставляется автоматически. Отдельный блок:
`python run_all.py --block <id>`.

Пересчёт таблиц из сохранённых `episodes.csv` (без симулятора):

```powershell
python run_all.py --recompute
python run_all.py --recompute --results-dir code\results\run_main_confirmatory_20261213_154913
python run_all.py --recompute --matching-run code\results\h4_matched_20261213T124346Z
```

Confirmatory analysis и H4 TOST пишутся **in-place** в каталоги исходных
CSV; App. C/D — через `dense_tau --from-episodes`. Подробности и канон CLI
confirmatory (`--full --phase main --matching-cycle 3 --main-confirmatory`) —
в [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
Кратко: канон freeze 2026-12-13; все выходы прогонов — в `code/results/`;
freeze-артефакты — в `code/freeze/`.

## Структура репозитория

```
.
├── README.md
├── LICENSE                 # MIT
├── CITATION.cff
├── pyproject.toml          # pip install -e .  (пакет из code/)
├── requirements.txt
├── environment.yml
├── Dockerfile
├── run_all.py              # публичная точка входа
├── .github/workflows/ci.yml
├── docs/                   # USAGE, ARCHITECTURE, REPRODUCIBILITY
└── code/                   # код (import: ttc_replan)
    ├── ttc_replan/         # Python-пакет
    ├── configs/            # seeds, protocols, simulation config
    ├── freeze/             # frozen periods, gate, SEEDS.md
    ├── tests/
    └── results/            # выходы прогонов (gitignore)
```

Подробности: [`docs/USAGE.md`](docs/USAGE.md),
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

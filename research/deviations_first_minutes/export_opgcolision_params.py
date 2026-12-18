"""Параметри OPG•COLISION для бріджа: по одному CSV на сесію.

Рахує те саме, що OPG•COLISION.ipynb (код береться з його розділів 1-4), і пише для кожної сесії:
  params_<дата>.csv   всесвіт цього дня: бенчмарк, беті, сігми, рейтинг, tier, норму обсягу (станом на попередню сесію);
  bars_<дата>.csv.gz  хвилини 9:30-10:00 цього всесвіту і бенчмарків - з них сканер рахує угоди минулих днів.
Останній params - на наступну сесію після кінця final.parquet (для Sonar і Stream), барів у неї немає.

Запуск:  python export_opgcolision_params.py [з-якої-дати, типово перший день з рейтингом]
Запускати після оновлення final.parquet. Вихід локальний (_work), на GitHub не публікується.
"""
import glob
import json
import os
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_nb = nbformat.read("OPG•COLISION.ipynb", as_version=4)
for _c in _nb.cells:
    head = _c.source.split("\n")[0]
    if _c.cell_type == "code" and head.startswith(("# 1.", "# 2a.", "# 2b.")):
        exec(_c.source)
    elif _c.cell_type == "code" and head.startswith(("# 3.", "# 4.")):
        # лише функції: сам розрахунок робиться нижче, вже з наступною сесією в даних
        exec(_c.source.split("\nt0 = time.time()")[0])

DATE_FROM = sys.argv[1] if len(sys.argv) > 1 else None
DEST = ORION / "_work" / "opgcolision"
DEST.mkdir(parents=True, exist_ok=True)

# Наступна сесія: копія останнього дня як заповнювач. Усі вікна беруться зі shift(1), тож у її параметри
# значення заповнювача не потрапляють - він потрібен тільки щоб день існував у масивах.
nxt = str(pd.bdate_range(start=pd.Timestamp(str(DATES[-1])) + pd.Timedelta(days=1), periods=1)[0].date())
for k, v in DATA.items():
    DATA[k] = np.concatenate([v, v[:, -1:]], axis=1)
last_close = DATA["c1559"][:, -2]
DATA["prev_close"][:, -1] = np.where(np.isfinite(last_close), last_close, DATA["prev_close"][:, -2])
DATES = np.append(DATES, nxt)
D = len(DATES)

P = params(DATA, DATES)
RT = rating(DATA, P)

valid = np.isfinite(P["sig5"]) & (P["sig5"] > 0) & np.isfinite(P["dev"][:, :, 4])
event = valid & (np.abs(P["dev"][:, :, 4]) >= CFG["RATE_EVENT_Z"] * P["sig5"])
n_events = roll(event.astype(float), CFG["RATE_WIN"], 1, "sum")

cum = np.cumsum(np.nan_to_num(DATA["v"][:, :, :5]), axis=2).astype(np.float64)
norm = np.stack([roll(cum[:, :, k], CFG["CVN_WIN"], CFG["CVN_MIN"], "median") for k in range(5)], axis=2)

bench_names = np.array(BENCHES)
if DATE_FROM is None:
    DATE_FROM = str(DATES[np.where(np.isfinite(RT["R"]).any(0))[0][0]])
is_bench = np.isin(TICK, BENCHES)
written = 0
for d in range(D):
    date = str(DATES[d])
    if date < DATE_FROM:
        continue
    u = P["universe"][:, d]
    df = pd.DataFrame(dict(
        ticker=TICK[u], sector=LVL3[u], bench=bench_names[P["bench"][u, d]],
        beta_gap=P["beta_gap"][u, d], beta_intra=P["beta_intra"][u, d],
        sig_gap=P["sig_gap"][u, d], sig5=P["sig5"][u, d],
        rating=RT["R"][u, d], tier=RT["tier"][u, d], score=RT["score"][u, d],
        c_rate=RT["C"][u, d], events=n_events[u, d], r0_bps=1e4 * RT["R0"][u, d],
        med_dv=P["med_dv"][u, d],
        norm0=norm[u, d, 0], norm1=norm[u, d, 1], norm2=norm[u, d, 2], norm3=norm[u, d, 3],
    ))
    df.to_csv(DEST / f"params_{date}.csv", index=False, float_format="%.8g")
    written += 1
    if d == D - 1:
        continue
    b = u | is_bench
    cols = {"ticker": TICK[b], "prev_close": DATA["prev_close"][b, d], "c920": DATA["c920"][b, d],
            "has_pm": DATA["has_pm"][b, d].astype(int)}
    for f, width in (("o", 5), ("c", N_MIN), ("h", 15), ("l", 15), ("v", 5)):
        for k in range(width):
            cols[f"{f}{k}"] = DATA[f][b, d, k]
    pd.DataFrame(cols).to_csv(DEST / f"bars_{date}.csv.gz", index=False, float_format="%.7g",
                              compression={"method": "gzip", "compresslevel": 4})
print(f"записано {written} файлів, {DATE_FROM} .. {DATES[-1]}")

# SPY окремим рядком у стрічці немає: його ціна читається з Bench-колонок тікерів, у яких бенч SPY.
spy = int(np.where(TICK == "SPY")[0][0])
root = Path(os.environ["APPDATA"]) / "Axion" / "tape" / "intraday" / "v2"
proxies = None
for d in range(D - 2, max(D - 40, 0), -1):
    f = root / f"dateNy={DATES[d]}" / "minuteIdx=0575" / "part.parquet"
    spy_prev = DATA["prev_close"][spy, d]
    if not f.exists() or not np.isfinite(spy_prev):
        continue
    t = pq.ParquetFile(str(f)).read(columns=["Ticker", "BenchLstCls"]).to_pandas().dropna()
    hit = set(t.Ticker[np.abs(t.BenchLstCls / spy_prev - 1) < 0.002])
    if not hit:
        continue
    proxies = hit if proxies is None else (proxies & hit or proxies)
    if len(proxies) and d < D - 8:
        break
proxies = sorted(proxies or [])[:40]
json.dump({"spy_proxies": proxies, "data_through": str(DATES[-2]), "next_session": nxt},
          open(DEST / "meta.json", "w"), indent=1)
print(f"SPY-проксі: {len(proxies)} тікерів, напр. {proxies[:6]}; дані по {DATES[-2]}, наступна сесія {nxt}")

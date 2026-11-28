# -*- coding: utf-8 -*-
"""
build_dataset.py — сборка датасета для задачи обнаружения аномалий в выручке.

Как использовать:
  1. Положи этот файл в корень проекта рядом с online_retail_II.csv.
  2. Запусти:  python build_dataset.py
  3. В корне появится anomaly_dataset.xlsx (листы: dataset, candidates_for_labeling, data_dictionary)
     и папка figures с графиками EDA.

Скрипт сам найдёт CSV в корне (или в data/), ничего настраивать не нужно.
"""
import os
import glob
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Конфигурация — все решения пайплайна собраны здесь явно
# ----------------------------------------------------------------------
SERVICE_CODES = {          # служебные строки, не товары (учётные проводки)
    "B", "POST", "M", "BANK CHARGES", "ADJUST", "DOT", "C2",
}
Z_THRESHOLD = 2.5          # порог |z| для отбора кандидатов в аномалии
ROLL_WINDOW = 14           # окно скользящего среднего, дней
TRAIN_SHARE = 0.8          # доля первых дней (по времени) в train
OUT_XLSX = "anomaly_dataset.xlsx"
OUT_FIGDIR = "figures"


# ----------------------------------------------------------------------
# 1. Поиск и загрузка исходных данных
# ----------------------------------------------------------------------
def find_csv() -> str:
    """Ищет online_retail_II.csv в корне и в data/."""
    for pattern in ("online_retail_II.csv", "data/online_retail_II.csv",
                    "data/*.csv", "*.csv"):
        hits = glob.glob(pattern)
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "Не найден online_retail_II.csv — положи его рядом со скриптом "
        "или в папку data/"
    )


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        encoding="cp1252",  # кодировка исходника; при ошибке поменяй на utf-8
        parse_dates=["InvoiceDate"],
    )
    df["Invoice"] = df["Invoice"].astype(str)
    return df


# ----------------------------------------------------------------------
# 2. Флаги качества и предобработка
# ----------------------------------------------------------------------
def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_cancel"] = df["Invoice"].str.startswith("C")  # отмена заказа
    df["is_return"] = (df["Quantity"] < 0) & ~df["is_cancel"]  # возврат без C
    df["is_service"] = df["StockCode"].astype(str).str.strip().isin(SERVICE_CODES)
    df["is_nonpositive_price"] = df["Price"] <= 0
    # ВАЖНО: дубликаты удаляем до агрегации — иначе выручка завышена.
    # В исходных данных их 34 335 строк (3,2%).
    n_dup = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"[clean] удалено дубликатов строк: {n_dup}")
    return df


# ----------------------------------------------------------------------
# 3. Агрегация до дневного уровня
# ----------------------------------------------------------------------
def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["revenue"] = df["Quantity"] * df["Price"]
    df["date"] = df["InvoiceDate"].dt.normalize()

    # служебные проводки НЕ выбрасываем, а уносим в отдельную колонку:
    # они создают ложные "провалы" выручки (код B = списание bad debt)
    trade = df[~df["is_service"]]
    service = df[df["is_service"]]

    sales = trade.loc[trade["Quantity"] > 0].groupby("date")["revenue"].sum()
    rets = trade.loc[trade["Quantity"] < 0].groupby("date")["revenue"].sum()

    daily = pd.DataFrame({
        "revenue": trade.groupby("date")["revenue"].sum(),
        "sales_revenue": sales,
        "return_revenue": rets,
        "adj_revenue": service.groupby("date")["revenue"].sum(),
        "n_transactions": trade.groupby("date")["Invoice"].nunique(),
        "n_cancel": df[df["is_cancel"]].groupby("date")["Invoice"].nunique(),
        "n_return": df[df["is_return"]].groupby("date")["Invoice"].nunique(),
        "n_customers": trade.dropna(subset=["Customer ID"]).groupby("date")["Customer ID"].nunique(),
    }).fillna(0.0)

    daily.index.name = "date"
    return daily.sort_index()


def add_calendar_and_features(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["dow"] = d.index.day_of_week
    d["month"] = d.index.month

    # Лаги и скользящие считаем ТОЛЬКО по прошлому (shift(1)) —
    # иначе в признаки попадает сам день и возникает утечка будущего
    for col, lag in (("revenue", 1), ("revenue", 7)):
        d[f"rev_lag{lag}"] = d["revenue"].shift(lag)
    for w in (7, 14, 28):
        d[f"rev_ma{w}"] = d["revenue"].shift(1).rolling(w).mean()
        d[f"rev_std{w}"] = d["revenue"].shift(1).rolling(w).std()

    # аномал-скор: отклонение от 14-дневного скользящего среднего
    d["z_rolling"] = (d["revenue"] - d[f"rev_ma{ROLL_WINDOW}"]) / d[f"rev_std{ROLL_WINDOW}"]
    d["is_candidate"] = d["z_rolling"].abs() > Z_THRESHOLD

    # пустая колонка под ручную разметку (1 — аномалия, 0 — норма)
    d["label"] = np.nan
    return d


def add_split(d: pd.DataFrame) -> pd.DataFrame:
    n_train = int(len(d) * TRAIN_SHARE)
    d = d.copy()
    d["split"] = "train"
    d.iloc[n_train:, d.columns.get_loc("split")] = "test"
    print(f"[split] train: {n_train} дней (до {d.index[n_train-1].date()}), "
          f"test: {len(d) - n_train} дней (с {d.index[n_train].date()})")
    return d


# ----------------------------------------------------------------------
# 4. Сводка по качеству исходных данных (для отчёта)
# ----------------------------------------------------------------------
def data_quality_report(df_raw: pd.DataFrame) -> dict:
    q = {
        "rows_raw": len(df_raw),
        "duplicates": int(df_raw.duplicated().sum()),
        "na_customer": int(df_raw["Customer ID"].isna().sum()),
        "na_description": int(df_raw["Description"].isna().sum()),
        "cancels": int(df_raw["Invoice"].str.startswith("C").sum()),
        "negative_qty_no_c": int(((df_raw["Quantity"] < 0)
                                  & ~df_raw["Invoice"].str.startswith("C")).sum()),
        "price_le0": int((df_raw["Price"] <= 0).sum()),
    }
    b = df_raw[df_raw["StockCode"].astype(str).str.strip() == "B"]
    q["code_B_rows"] = len(b)
    q["code_B_revenue"] = float((b["Quantity"] * b["Price"]).sum())
    return q


# ----------------------------------------------------------------------
# 5. Графики EDA
# ----------------------------------------------------------------------
def make_figures(d: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT_FIGDIR, exist_ok=True)

    # fig1: дневная выручка
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(d.index, d["revenue"], lw=0.7, color="tab:blue")
    ax.set_title("Daily revenue (service codes excluded)")
    ax.set_ylabel("GBP")
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGDIR}/fig1_daily_revenue.png", dpi=150)
    plt.close(fig)

    # fig2: распределение
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(d["revenue"], bins=60, color="tab:blue", edgecolor="white")
    ax.axvline(d["revenue"].mean(), color="red", ls="--",
               label=f"mean = {d['revenue'].mean():,.0f}")
    ax.axvline(d["revenue"].median(), color="orange", ls="--",
               label=f"median = {d['revenue'].median():,.0f}")
    ax.set_title("Distribution of daily revenue")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGDIR}/fig2_hist.png", dpi=150)
    plt.close(fig)

    # fig3: месячная выручка
    m = d["revenue"].resample("MS").sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(m.index, m.values, width=20, color="tab:blue")
    ax.set_title("Monthly revenue, mln GBP")
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGDIR}/fig3_monthly.png", dpi=150)
    plt.close(fig)

    # fig4: по дням недели
    dow = d.groupby("dow")["revenue"].mean()
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([names[i] for i in dow.index], dow.values, color="tab:blue")
    ax.set_title("Mean daily revenue by weekday")
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGDIR}/fig4_dow.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------
# 6. Словарь данных
# ----------------------------------------------------------------------
def data_dictionary() -> pd.DataFrame:
    return pd.DataFrame([
        ("revenue", "Итоговая выручка дня: сумма Quantity*Price (включая возвраты), без служебных кодов"),
        ("sales_revenue", "Положительная часть выручки (продажи)"),
        ("return_revenue", "Отрицательная часть (возвраты и отмены, <= 0)"),
        ("adj_revenue", "Служебные проводки (B, POST, M, BANK CHARGES, ADJUST, DOT, C2) — вынесены из выручки"),
        ("n_transactions", "Число уникальных инвойсов за день"),
        ("n_cancel", "Число инвойсов-отмен (префикс C) за день"),
        ("n_return", "Число строк-возвратов без префикса C за день"),
        ("n_customers", "Число уникальных клиентов (гости без Customer ID не считаются)"),
        ("dow", "День недели 0-6 (пн-вс); суббот в данных практически нет"),
        ("month", "Месяц 1-12 (для сезонности)"),
        ("rev_lag1", "Выручка вчера"),
        ("rev_lag7", "Выручка неделю назад"),
        ("rev_ma7/14/28", "Скользящее среднее за окно, посчитано по shift(1) — без утечки"),
        ("rev_std7/14/28", "Скользящее std за окно, посчитано по shift(1)"),
        ("z_rolling", "Аномал-скор: (revenue - ma14) / std14"),
        ("is_candidate", "True, если |z_rolling| > 2.5 — кандидат на ручную разметку"),
        ("label", "Пустая колонка под ручную разметку: 1 — аномалия, 0 — норма"),
        ("split", "train — первые 80% дней по времени; test — последние 20%"),
    ], columns=["column", "description"])


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    path = find_csv()
    print(f"[load] {path}")

    df = load_data(path)
    q = data_quality_report(df)
    print("[quality] ДО чистки:",
          "; ".join(f"{k}={v}" for k, v in q.items()))

    df = add_flags(df)
    daily = build_daily(df)
    daily = add_calendar_and_features(daily)
    daily = add_split(daily)

    print(f"[daily] дней: {len(daily)}, кандидатов в аномалии: {int(daily['is_candidate'].sum())}")
    print(f"[daily] выручка min={daily['revenue'].min():,.0f} "
          f"max={daily['revenue'].max():,.0f} mean={daily['revenue'].mean():,.0f}")

    make_figures(daily)

    dd = data_dictionary()
    candidates = daily[daily["is_candidate"]][["revenue", "z_rolling"]].copy()
    candidates["date"] = candidates.index
    candidates = candidates.reset_index(drop=True)[["date", "revenue", "z_rolling"]]

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        daily.reset_index().to_excel(writer, sheet_name="dataset", index=False)
        candidates.to_excel(writer, sheet_name="candidates_for_labeling", index=False)
        dd.to_excel(writer, sheet_name="data_dictionary", index=False)

    print(f"[done] создан {OUT_XLSX} и папка {OUT_FIGDIR}/ с 4 графиками")


if __name__ == "__main__":
    main()

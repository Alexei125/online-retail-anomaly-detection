# -*- coding: utf-8 -*-
"""
build_dataset.py — пайплайн подготовки датасета для задачи обнаружения
аномалий в дневной выручке интернет-магазина (Online Retail II).

Запуск из корня проекта (рядом с online_retail_II.csv):
    python build_dataset.py

На выходе (создаются в той же папке):
    anomaly_dataset.xlsx           — датасет: листы dataset / candidates_for_labeling / data_dictionary
    anomaly_dataset.csv            — основной датасет (для ML-пайплайна)
    candidates_for_labeling.csv    — дни-кандидаты для ручной разметки
    data_dictionary.csv            — описание колонок
    figures/fig1..fig4.png         — графики EDA для отчёта
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------- конфигурация ---------------------------------

CSV_CANDIDATES = ["online_retail_II.csv", "data/online_retail_II.csv"]
OUT_XLSX = "anomaly_dataset.xlsx"
OUT_CSV = "anomaly_dataset.csv"
OUT_CAND_CSV = "candidates_for_labeling.csv"
OUT_DICT_CSV = "data_dictionary.csv"
FIG_DIR = "figures"

# Служебные коды StockCode: не товары. Их суммы НЕ включаем в выручку дня,
# но сохраняем отдельной колонкой adj_revenue (признак "админ-активности").
# Особый случай — код B ("Adjust bad debt"): бухгалтерские списания долгов,
# суммарно -147 614 GBP. Именно он создавал ложные отрицательные "провалы".
SERVICE_CODES = {"POST", "M", "BANK CHARGES", "ADJUST", "DOT", "C2", "B"}

Z_THRESHOLD = 2.5   # правило отбора кандидатов: |z| > 2.5 от 14-дневного среднего
TRAIN_SHARE = 0.8   # доля train в хронологическом сплите


# ----------------------------- загрузка и чистка -----------------------------

def find_csv():
    for p in CSV_CANDIDATES:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Не найден online_retail_II.csv — положите его рядом со скриптом или в data/")


def quality_report(df: pd.DataFrame) -> dict:
    inv = df["Invoice"].astype(str).str.upper()
    b = df[df["StockCode"] == "B"]
    return {
        "rows_raw": len(df),
        "duplicates": int(df.duplicated().sum()),
        "na_customer": int(df["Customer ID"].isna().sum()),
        "na_description": int(df["Description"].isna().sum()),
        "cancels": int(inv.str.startswith("C").sum()),
        "negative_qty_no_c": int(((df["Quantity"] < 0) & ~inv.str.startswith("C")).sum()),
        "price_le0": int((df["Price"] <= 0).sum()),
        "code_B_rows": len(b),
        "code_B_revenue": round(float((b["Quantity"] * b["Price"]).sum()), 2),
    }


# ----------------------------- дневная агрегация -----------------------------

def build_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегация транзакций до уровня дня + признаки без утечки будущего."""
    daily = pd.DataFrame(index=sorted(df["date"].unique()))
    daily.index.name = "date"

    ns = df[~df["is_service"]]  # торговые строки (без служебных кодов)

    daily["revenue"] = ns.groupby("date")["revenue_line"].sum()
    daily["sales_revenue"] = (
        ns.loc[ns["revenue_line"] > 0].groupby("date")["revenue_line"].sum()
        .reindex(daily.index, fill_value=0.0)
    )
    daily["return_revenue"] = (
        ns.loc[ns["revenue_line"] < 0].groupby("date")["revenue_line"].sum()
        .reindex(daily.index, fill_value=0.0)
    )
    daily["adj_revenue"] = (
        df.loc[df["is_service"]].groupby("date")["revenue_line"].sum()
        .reindex(daily.index, fill_value=0.0)
    )
    daily["n_transactions"] = ns.groupby("date").size()
    daily["n_invoices"] = ns.groupby("date")["Invoice"].nunique()
    daily["n_cancels"] = (
        ns.loc[ns["is_cancel"]].groupby("date").size().reindex(daily.index, fill_value=0)
    )
    daily["n_customers"] = ns.groupby("date")["Customer ID"].nunique()
    daily["n_items"] = ns.groupby("date")["StockCode"].nunique()
    daily["dow"] = daily.index.day_of_week
    daily["month"] = daily.index.month

    # Признаки считаем ТОЛЬКО по прошлому (shift(1)) — защита от утечки будущего.
    for lag in (1, 7):
        daily[f"lag_{lag}"] = daily["revenue"].shift(lag)
    for w in (7, 14, 28):
        daily[f"roll_mean_{w}"] = daily["revenue"].shift(1).rolling(w).mean()
        daily[f"roll_std_{w}"] = daily["revenue"].shift(1).rolling(w).std()

    # Аномал-скор: отклонение выручки от 14-дневного скользящего среднего.
    daily["z_rolling"] = (daily["revenue"] - daily["roll_mean_14"]) / daily["roll_std_14"]
    # Кандидаты в аномалии: |z| > порога; субботы исключаем (магазин не работал).
    daily["is_candidate"] = (daily["z_rolling"].abs() > Z_THRESHOLD) & (daily["dow"] != 5)

    # Хронологический сплит: первые 80% дней — train, последние — test.
    n_train = int(TRAIN_SHARE * len(daily))
    daily["split"] = "train"
    daily.iloc[n_train:, daily.columns.get_loc("split")] = "test"
    # Пустая колонка под ручную разметку (заполняется экспертами).
    daily["label"] = np.nan
    return daily


# ----------------------------- графики EDA -----------------------------------

def make_figures(daily: pd.DataFrame) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    idx = daily.index

    # fig1: дневная выручка за весь период
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(idx, daily["revenue"], lw=0.8, color="steelblue")
    cand = daily[daily["is_candidate"]]
    ax.scatter(cand.index, cand["revenue"], color="crimson", s=25, zorder=3, label="кандидаты (|z|>2.5)")
    ax.set_title("Дневная выручка, Online Retail II (без служебных кодов)")
    ax.set_ylabel("GBP"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig1_daily_revenue.png", dpi=130); plt.close(fig)

    # fig2: распределение дневной выручки
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(daily["revenue"], bins=40, color="steelblue", edgecolor="white")
    ax.axvline(daily["revenue"].mean(), color="crimson", ls="--", label=f"mean={daily['revenue'].mean():,.0f}")
    ax.axvline(daily["revenue"].median(), color="orange", ls="--", label=f"median={daily['revenue'].median():,.0f}")
    ax.set_title("Распределение дневной выручки"); ax.set_xlabel("GBP"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig2_hist.png", dpi=130); plt.close(fig)

    # fig3: помесячная выручка (сезонность)
    monthly = daily["revenue"].groupby(idx.to_period("M")).sum() / 1e6
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(monthly)), monthly.values, color="steelblue")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels([str(p) for p in monthly.index], rotation=60, ha="right", fontsize=8)
    ax.set_title("Помесячная выручка (млн GBP): пик ноябрь-декабрь")
    ax.set_ylabel("млн GBP"); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig3_monthly.png", dpi=130); plt.close(fig)

    # fig4: выручка по дням недели
    dow_names = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    by_dow = daily.groupby("dow")["revenue"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([dow_names[d] for d in by_dow.index], by_dow.values, color="steelblue")
    ax.set_title("Средняя выручка по дням недели (суббота — не рабочий день)")
    ax.set_ylabel("GBP"); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig4_dow.png", dpi=130); plt.close(fig)

    print(f"[fig] сохранено 4 графика в {FIG_DIR}/")


# ----------------------------- словарь данных --------------------------------

DATA_DICTIONARY = [
    ("date", "Дата торгового дня"),
    ("revenue", "Выручка дня: сумма Quantity*Price по торговым строкам (включая возвраты); служебные коды исключены"),
    ("sales_revenue", "Положительная часть выручки (продажи)"),
    ("return_revenue", "Отрицательная часть выручки (возвраты и отмены)"),
    ("adj_revenue", "Сумма служебных проводок дня (POST, M, BANK CHARGES, ADJUST, DOT, C2, B); в выручку не входит"),
    ("n_transactions", "Число торговых строк за день"),
    ("n_invoices", "Число уникальных инвойсов за день"),
    ("n_cancels", "Число строк-отмен (Invoice с префиксом C)"),
    ("n_customers", "Число уникальных клиентов за день"),
    ("n_items", "Число уникальных товаров за день"),
    ("dow", "День недели (0=пн ... 6=вс); суббот почти нет — магазин не работал"),
    ("month", "Месяц (1-12)"),
    ("lag_1", "Выручка предыдущего дня"),
    ("lag_7", "Выручка 7 дней назад"),
    ("roll_mean_7/14/28", "Скользящее среднее выручки за окно; считалось по прошлому (shift(1))"),
    ("roll_std_7/14/28", "Скользящее std выручки за окно; считалось по прошлому (shift(1))"),
    ("z_rolling", "Отклонение выручки от 14-дневного скользящего среднего в сигмах"),
    ("is_candidate", "Флаг кандидата в аномалии: |z_rolling|>2.5 и не суббота; отправляется на ручную разметку"),
    ("split", "Хронологический сплит: train = первые 80% дней, test = последние 20%"),
    ("label", "Целевая метка дня: 1 = аномалия, 0 = норма; заполняется вручную (этап 2 схемы разметки)"),
]


# ----------------------------- main -------------------------------------------

def main():
    path = find_csv()
    print(f"[load] {path}")
    df = pd.read_csv(path)

    q = quality_report(df)
    print("[quality] ДО чистки: " + "; ".join(f"{k}={v:,}" for k, v in q.items()))

    df = df.drop_duplicates()
    print(f"[clean] удалено дубликатов строк: {q['duplicates']:,}")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["date"] = df["InvoiceDate"].dt.normalize()
    df["revenue_line"] = df["Quantity"] * df["Price"]
    df["is_service"] = df["StockCode"].isin(SERVICE_CODES)
    df["is_cancel"] = df["Invoice"].astype(str).str.upper().str.startswith("C")

    daily = build_daily(df)
    n_train = int((daily["split"] == "train").sum())
    n_test = int((daily["split"] == "test").sum())
    boundary = daily.index[n_train - 1].date()
    print(f"[split] train: {n_train} дней (до {boundary}), test: {len(daily) - n_train} дней (с {daily.index[n_train].date()})")
    print(f"[daily] дней: {len(daily)}, кандидатов в аномалии: {int(daily['is_candidate'].sum())}")
    r = daily["revenue"]
    print(f"[daily] выручка min={r.min():,.0f} max={r.max():,.0f} mean={r.mean():,.0f}")

    make_figures(daily)

    out = daily.reset_index()
    out.to_csv(OUT_CSV, index=False)
    cand = out[out["is_candidate"]].copy()
    cand.to_csv(OUT_CAND_CSV, index=False)
    pd.DataFrame(DATA_DICTIONARY, columns=["column", "description"]).to_csv(OUT_DICT_CSV, index=False)
    print(f"[csv] сохранены {OUT_CSV}, {OUT_CAND_CSV}, {OUT_DICT_CSV}")

    try:
        import openpyxl  # noqa: F401
        with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
            out.to_excel(writer, sheet_name="dataset", index=False)
            cand.to_excel(writer, sheet_name="candidates_for_labeling", index=False)
            pd.DataFrame(DATA_DICTIONARY, columns=["column", "description"]).to_excel(
                writer, sheet_name="data_dictionary", index=False)
        print(f"[xlsx] сохранён {OUT_XLSX}")
    except ModuleNotFoundError:
        print(f"[xlsx] openpyxl не установлен — XLSX пропущен, CSV-файлы уже сохранены")

    print("[done] датасет готов.")


if __name__ == "__main__":
    main()

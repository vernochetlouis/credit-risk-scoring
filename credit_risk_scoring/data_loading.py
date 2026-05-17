"""Data loading layer.

Responsibilities:
    * Locate Home Credit Default Risk files in ``data/raw/``.
    * Attempt to download them via the Kaggle API (only if credentials exist).
    * Generate a small synthetic dataset that mimics the schema when no real
      data is available — used for end-to-end pipeline validation and tests.
    * Provide ``load_table`` helpers used by every downstream module.

Real-data fallback strategy:
    1. If the file is present locally -> use it.
    2. Else, try the Kaggle API.
    3. Else, optionally generate the synthetic sample.
    4. Else, raise ``DataNotFoundError`` with clear remediation instructions.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk_scoring import config
from credit_risk_scoring.utils import get_logger, set_global_seed

LOGGER = get_logger(__name__)


class DataNotFoundError(FileNotFoundError):
    """Raised when Home Credit data cannot be located or generated."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_table(name: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load one of the Home Credit CSV files by name.

    The ``.csv`` suffix is optional. Raises ``DataNotFoundError`` with a clear
    message if the file is missing — pointing the user to the manual download
    instructions in ``data/raw/DATA_README.md``.
    """
    raw_dir = raw_dir or config.PATHS.data_raw
    filename = name if name.endswith(".csv") else f"{name}.csv"
    path = raw_dir / filename
    if not path.exists():
        raise DataNotFoundError(_missing_file_message(path))
    LOGGER.info("Loading %s", path.name)
    return pd.read_csv(path, low_memory=False)


def list_available_tables(raw_dir: Path | None = None) -> list[str]:
    """Return the names of Home Credit CSVs present in ``raw_dir``."""
    raw_dir = raw_dir or config.PATHS.data_raw
    return sorted(
        p.name for p in raw_dir.glob("*.csv") if p.name in config.HOME_CREDIT_FILES
    )


def all_required_files_present(raw_dir: Path | None = None) -> bool:
    """True when every expected Home Credit file is available."""
    raw_dir = raw_dir or config.PATHS.data_raw
    return all((raw_dir / name).exists() for name in config.HOME_CREDIT_FILES)


# ---------------------------------------------------------------------------
# Kaggle download helper (best effort, never required)
# ---------------------------------------------------------------------------

def try_kaggle_download(raw_dir: Path | None = None) -> bool:
    """Attempt to download the Home Credit dataset via the Kaggle API.

    Returns ``True`` on success, ``False`` otherwise. Never raises.
    Credentials are read from ``~/.kaggle/kaggle.json`` — they are *not*
    embedded in the code.
    """
    raw_dir = raw_dir or config.PATHS.data_raw
    raw_dir.mkdir(parents=True, exist_ok=True)

    creds_path = Path.home() / ".kaggle" / "kaggle.json"
    if not creds_path.exists():
        LOGGER.warning(
            "Kaggle credentials not found at %s — skipping API download.",
            creds_path,
        )
        return False

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dep
        LOGGER.warning("Kaggle package not importable: %s", exc)
        return False

    try:
        api = KaggleApi()
        api.authenticate()
        LOGGER.info(
            "Downloading Kaggle competition %s -> %s",
            config.KAGGLE_COMPETITION,
            raw_dir,
        )
        api.competition_download_files(
            competition=config.KAGGLE_COMPETITION,
            path=str(raw_dir),
            quiet=False,
        )
    except Exception as exc:
        LOGGER.warning("Kaggle download failed: %s", exc)
        return False

    # Unzip the competition bundle if needed.
    for archive in raw_dir.glob("*.zip"):
        try:
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(raw_dir)
            archive.unlink()
        except Exception as exc:
            LOGGER.warning("Failed to extract %s: %s", archive, exc)

    return all_required_files_present(raw_dir)


# ---------------------------------------------------------------------------
# Synthetic dataset generation
# ---------------------------------------------------------------------------

def generate_synthetic_sample(
    raw_dir: Path | None = None,
    n_rows: int | None = None,
    seed: int | None = None,
) -> dict[str, Path]:
    """Generate a small but schema-compatible synthetic sample.

    The shape and column names mirror Home Credit so that every downstream
    transformation runs end-to-end. The defaulting logic embeds a small
    signal (high credit/income ratio -> higher default rate) so that models
    actually learn something measurable on this sample.

    Returns a mapping of ``logical_name -> file_path`` for each generated CSV.
    """
    raw_dir = raw_dir or config.PATHS.data_raw
    raw_dir.mkdir(parents=True, exist_ok=True)
    n_rows = n_rows or config.SAMPLE_ROWS
    seed = config.RANDOM_STATE if seed is None else seed
    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    LOGGER.info("Generating synthetic Home Credit-like sample (n=%d)", n_rows)

    contract_types = rng.choice(
        ["Cash loans", "Revolving loans"], size=n_rows, p=[0.9, 0.1]
    )
    education = rng.choice(
        [
            "Secondary / secondary special",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Academic degree",
        ],
        size=n_rows,
        p=[0.55, 0.30, 0.08, 0.05, 0.02],
    )
    family_status = rng.choice(
        ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        size=n_rows,
        p=[0.60, 0.20, 0.10, 0.07, 0.03],
    )
    income_type = rng.choice(
        ["Working", "Pensioner", "Commercial associate", "State servant", "Unemployed"],
        size=n_rows,
        p=[0.55, 0.20, 0.18, 0.06, 0.01],
    )
    code_gender = rng.choice(["M", "F"], size=n_rows, p=[0.35, 0.65])

    income = rng.lognormal(mean=10.8, sigma=0.5, size=n_rows)
    credit = income * rng.uniform(1.5, 6.0, size=n_rows)
    annuity = credit / rng.uniform(8, 40, size=n_rows)
    goods_price = credit * rng.uniform(0.85, 1.0, size=n_rows)
    days_birth = -rng.integers(7000, 25000, size=n_rows)  # negative = days before today
    days_employed = -rng.integers(0, 15000, size=n_rows)
    cnt_children = rng.integers(0, 5, size=n_rows)
    cnt_fam_members = cnt_children + rng.integers(1, 3, size=n_rows)

    # Inject signal so that the synthetic data is learnable.
    risk_score = (
        0.6 * (credit / income)
        + 0.4 * (annuity / income)
        - 0.2 * (-days_employed / 365)
        + 0.15 * (cnt_children / (cnt_fam_members + 1))
    )
    risk_score = (risk_score - risk_score.mean()) / risk_score.std()
    # logit(0.08) ≈ -2.44 -> shift the standardised score so the average client
    # has a probability of default around 8% (a realistic base rate).
    pd_true = 1.0 / (1.0 + np.exp(-(risk_score - 2.44)))
    target = rng.binomial(1, pd_true).astype(int)

    sk_id_curr = np.arange(100_000, 100_000 + n_rows)

    application_train = pd.DataFrame(
        {
            "SK_ID_CURR": sk_id_curr,
            "TARGET": target,
            "NAME_CONTRACT_TYPE": contract_types,
            "CODE_GENDER": code_gender,
            "NAME_EDUCATION_TYPE": education,
            "NAME_FAMILY_STATUS": family_status,
            "NAME_INCOME_TYPE": income_type,
            "CNT_CHILDREN": cnt_children,
            "CNT_FAM_MEMBERS": cnt_fam_members,
            "AMT_INCOME_TOTAL": np.round(income, 2),
            "AMT_CREDIT": np.round(credit, 2),
            "AMT_ANNUITY": np.round(annuity, 2),
            "AMT_GOODS_PRICE": np.round(goods_price, 2),
            "DAYS_BIRTH": days_birth,
            "DAYS_EMPLOYED": days_employed,
            "FLAG_OWN_CAR": rng.choice(["Y", "N"], size=n_rows, p=[0.35, 0.65]),
            "FLAG_OWN_REALTY": rng.choice(["Y", "N"], size=n_rows, p=[0.7, 0.3]),
            "REGION_RATING_CLIENT": rng.choice([1, 2, 3], size=n_rows, p=[0.2, 0.55, 0.25]),
            "EXT_SOURCE_1": np.clip(rng.normal(0.5, 0.18, size=n_rows), 0, 1),
            "EXT_SOURCE_2": np.clip(rng.normal(0.5, 0.18, size=n_rows), 0, 1),
            "EXT_SOURCE_3": np.clip(rng.normal(0.5, 0.18, size=n_rows), 0, 1),
        }
    )
    # Sprinkle realistic missing values
    for col, pct in [("AMT_ANNUITY", 0.001), ("EXT_SOURCE_1", 0.4), ("CNT_FAM_MEMBERS", 0.0005)]:
        mask = rng.random(n_rows) < pct
        application_train.loc[mask, col] = np.nan

    # application_test mirrors train minus the TARGET column.
    application_test = application_train.drop(columns=["TARGET"]).sample(
        n=min(2000, n_rows // 2), random_state=seed
    )
    application_test["SK_ID_CURR"] = np.arange(
        application_train["SK_ID_CURR"].max() + 1,
        application_train["SK_ID_CURR"].max() + 1 + len(application_test),
    )

    bureau, bureau_balance = _synth_bureau(sk_id_curr, rng)
    previous_application = _synth_previous_application(sk_id_curr, rng)
    installments_payments = _synth_installments(sk_id_curr, rng)
    credit_card_balance = _synth_credit_card(sk_id_curr, rng)
    pos_cash_balance = _synth_pos_cash(sk_id_curr, rng)
    columns_description = _synth_columns_description()

    paths: dict[str, Path] = {}
    for name, df in {
        "application_train.csv": application_train,
        "application_test.csv": application_test,
        "bureau.csv": bureau,
        "bureau_balance.csv": bureau_balance,
        "previous_application.csv": previous_application,
        "installments_payments.csv": installments_payments,
        "credit_card_balance.csv": credit_card_balance,
        "POS_CASH_balance.csv": pos_cash_balance,
        "HomeCredit_columns_description.csv": columns_description,
    }.items():
        out = raw_dir / name
        df.to_csv(out, index=False)
        paths[name] = out
        LOGGER.info("  wrote %s rows -> %s", len(df), out.name)

    return paths


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _synth_bureau(sk_id_curr: np.ndarray, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    balance_rows = []
    next_bureau_id = 5_000_000
    for cur in sk_id_curr:
        n_credits = rng.integers(0, 6)
        for _ in range(int(n_credits)):
            bureau_id = next_bureau_id
            next_bureau_id += 1
            status = rng.choice(["Active", "Closed", "Sold"], p=[0.5, 0.45, 0.05])
            amt = rng.uniform(1000, 200000)
            debt = amt * rng.uniform(0, 1) if status == "Active" else 0
            rows.append(
                (
                    cur,
                    bureau_id,
                    status,
                    int(-rng.integers(0, 3000)),  # DAYS_CREDIT
                    int(rng.integers(0, 200)),   # CREDIT_DAY_OVERDUE
                    round(amt, 2),               # AMT_CREDIT_SUM
                    round(debt, 2),              # AMT_CREDIT_SUM_DEBT
                    round(rng.uniform(0, 5000) if rng.random() < 0.1 else 0, 2),  # AMT_CREDIT_SUM_OVERDUE
                    rng.choice(["Consumer credit", "Credit card", "Car loan", "Mortgage"]),
                )
            )
            # ~3 months of balance per credit
            for m in range(rng.integers(0, 12)):
                balance_rows.append(
                    (bureau_id, -m, rng.choice(["C", "0", "1", "2", "X"], p=[0.6, 0.25, 0.08, 0.05, 0.02]))
                )
    bureau = pd.DataFrame(
        rows,
        columns=[
            "SK_ID_CURR",
            "SK_ID_BUREAU",
            "CREDIT_ACTIVE",
            "DAYS_CREDIT",
            "CREDIT_DAY_OVERDUE",
            "AMT_CREDIT_SUM",
            "AMT_CREDIT_SUM_DEBT",
            "AMT_CREDIT_SUM_OVERDUE",
            "CREDIT_TYPE",
        ],
    )
    balance = pd.DataFrame(balance_rows, columns=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"])
    return bureau, balance


def _synth_previous_application(sk_id_curr: np.ndarray, rng) -> pd.DataFrame:
    rows = []
    next_prev = 2_000_000
    for cur in sk_id_curr:
        n = rng.integers(0, 4)
        for _ in range(int(n)):
            asked = rng.uniform(5000, 300000)
            granted = asked * rng.uniform(0.5, 1.0)
            status = rng.choice(
                ["Approved", "Refused", "Canceled", "Unused offer"],
                p=[0.55, 0.25, 0.15, 0.05],
            )
            rows.append(
                (
                    cur,
                    next_prev,
                    status,
                    round(asked, 2),
                    round(granted if status == "Approved" else 0, 2),
                    int(-rng.integers(0, 2000)),
                    rng.choice(["Cash loans", "Consumer loans", "Revolving loans"]),
                )
            )
            next_prev += 1
    return pd.DataFrame(
        rows,
        columns=[
            "SK_ID_CURR",
            "SK_ID_PREV",
            "NAME_CONTRACT_STATUS",
            "AMT_APPLICATION",
            "AMT_CREDIT",
            "DAYS_DECISION",
            "NAME_CONTRACT_TYPE",
        ],
    )


def _synth_installments(sk_id_curr: np.ndarray, rng) -> pd.DataFrame:
    rows = []
    for cur in sk_id_curr:
        n = rng.integers(0, 12)
        for _ in range(int(n)):
            due = rng.uniform(50, 5000)
            paid = due * rng.uniform(0.5, 1.05)
            days_installment = -rng.integers(0, 2000)
            days_payment = days_installment + rng.integers(-30, 60)
            rows.append(
                (
                    cur,
                    int(rng.integers(2_000_000, 2_999_999)),
                    int(rng.integers(1, 24)),
                    days_installment,
                    days_payment,
                    round(due, 2),
                    round(paid, 2),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "SK_ID_CURR",
            "SK_ID_PREV",
            "NUM_INSTALMENT_NUMBER",
            "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT",
            "AMT_INSTALMENT",
            "AMT_PAYMENT",
        ],
    )


def _synth_credit_card(sk_id_curr: np.ndarray, rng) -> pd.DataFrame:
    rows = []
    for cur in sk_id_curr:
        if rng.random() < 0.25:
            for m in range(int(rng.integers(1, 12))):
                rows.append(
                    (
                        cur,
                        int(rng.integers(2_000_000, 2_999_999)),
                        -m,
                        round(rng.uniform(0, 5000), 2),
                        round(rng.uniform(0, 1) * 10000, 2),
                        rng.choice(["Active", "Completed"]),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "SK_ID_CURR",
            "SK_ID_PREV",
            "MONTHS_BALANCE",
            "AMT_BALANCE",
            "AMT_CREDIT_LIMIT_ACTUAL",
            "NAME_CONTRACT_STATUS",
        ],
    )


def _synth_pos_cash(sk_id_curr: np.ndarray, rng) -> pd.DataFrame:
    rows = []
    for cur in sk_id_curr:
        if rng.random() < 0.5:
            for m in range(int(rng.integers(1, 18))):
                rows.append(
                    (
                        cur,
                        int(rng.integers(2_000_000, 2_999_999)),
                        -m,
                        rng.choice(["Active", "Completed", "Signed"]),
                        int(rng.integers(0, 5)),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "SK_ID_CURR",
            "SK_ID_PREV",
            "MONTHS_BALANCE",
            "NAME_CONTRACT_STATUS",
            "SK_DPD",
        ],
    )


def _synth_columns_description() -> pd.DataFrame:
    cols = [
        ("application_{train|test}", "SK_ID_CURR", "ID of loan in our sample"),
        ("application_{train|test}", "TARGET", "1 = client with payment difficulties; 0 = all other cases"),
        ("application_{train|test}", "AMT_INCOME_TOTAL", "Income of the client"),
        ("application_{train|test}", "AMT_CREDIT", "Credit amount of the loan"),
        ("application_{train|test}", "AMT_ANNUITY", "Loan annuity"),
        ("application_{train|test}", "AMT_GOODS_PRICE", "Price of the goods for the loan"),
        ("application_{train|test}", "DAYS_BIRTH", "Client's age in days (negative)"),
        ("application_{train|test}", "DAYS_EMPLOYED", "How many days before the application the person started current employment (negative)"),
    ]
    return pd.DataFrame(cols, columns=["Table", "Row", "Description"])


def _missing_file_message(path: Path) -> str:
    return (
        f"Required file '{path.name}' not found in {path.parent}.\n"
        f"  • Real data: download from {config.KAGGLE_DATA_URL}\n"
        f"  • Manual setup: see data/raw/DATA_README.md\n"
        f"  • Or generate a synthetic sample with:\n"
        f"        python -m credit_risk_scoring.data_loading --generate-sample"
    )


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="data_loading",
        description="Locate, download or generate Home Credit Default Risk data.",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate a synthetic Home Credit-like sample in data/raw/.",
    )
    parser.add_argument(
        "--try-kaggle",
        action="store_true",
        help="Attempt to download the dataset via the Kaggle API.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Override the number of rows of the synthetic sample.",
    )
    args = parser.parse_args(argv)

    paths = config.PATHS
    paths.ensure()

    if args.try_kaggle:
        ok = try_kaggle_download(paths.data_raw)
        LOGGER.info("Kaggle download success: %s", ok)
        return 0 if ok else 1

    if args.generate_sample:
        generate_synthetic_sample(paths.data_raw, n_rows=args.rows)
        return 0

    # No flag: just report the current state.
    present = list_available_tables(paths.data_raw)
    LOGGER.info("Tables present in %s:", paths.data_raw)
    for name in config.HOME_CREDIT_FILES:
        flag = "OK " if name in present else "MISS"
        LOGGER.info("  [%s] %s", flag, name)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

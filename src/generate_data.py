"""Generate synthetic transactions for fraud detection experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

TRANSACTION_COUNT = 15_000
FRAUD_RATE = 0.025
RANDOM_SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "transactions.csv"


def generate_transactions() -> pd.DataFrame:
    """Return a reproducible dataset with overlapping fraud and legitimate cases."""
    rng = np.random.default_rng(RANDOM_SEED)

    hours = np.arange(24)
    overnight = hours < 6
    hour_weights = np.where(overnight, 0.22, np.where(hours < 9, 0.55, 1.0))
    hour = rng.choice(hours, size=TRANSACTION_COUNT, p=hour_weights / hour_weights.sum())
    international = rng.binomial(1, 0.12, size=TRANSACTION_COUNT)
    failed_attempts = np.minimum(rng.geometric(0.78, size=TRANSACTION_COUNT) - 1, 8)
    account_age = rng.lognormal(np.log(650), 1.25, size=TRANSACTION_COUNT)
    account_age = np.rint(account_age).clip(1, 9_125).astype(int)

    # Draw a prior spending average for the customer behind each transaction.
    customer_average = rng.lognormal(np.log(45_000), 0.9, size=TRANSACTION_COUNT)
    amount_factor = rng.lognormal(0, 0.8, size=TRANSACTION_COUNT)
    amount = np.rint(customer_average * amount_factor).clip(100, 25_000_000).astype(int)
    amount_ratio = amount / customer_average

    # Sample labels with increasing risk weights, so no indicator guarantees fraud.
    log_risk = (
        0.85 * (hour < 6)
        + 0.75 * international
        + 0.60 * np.minimum(failed_attempts, 4)
        + 0.85 * (account_age <= 90)
        + 1.10 * np.clip(np.log(amount_ratio), 0, 2)
        + 0.55 * (amount >= 300_000)
        + 0.50 * (international == 1) * (amount_ratio >= 2)
    )
    risk_weights = np.exp(log_risk)
    fraud_indices = rng.choice(
        TRANSACTION_COUNT,
        size=round(TRANSACTION_COUNT * FRAUD_RATE),
        replace=False,
        p=risk_weights / risk_weights.sum(),
    )
    fraud = np.zeros(TRANSACTION_COUNT, dtype=int)
    fraud[fraud_indices] = 1

    return pd.DataFrame(
        {
            "monto_clp": amount,
            "hora_transaccion": hour,
            "es_internacional": international,
            "intentos_fallidos_previos": failed_attempts,
            "antiguedad_cuenta_dias": account_age,
            "ratio_monto_vs_promedio_cliente": amount_ratio.round(4),
            "es_fraude": fraud,
        }
    )


def main() -> None:
    transactions = generate_transactions()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    transactions.to_csv(OUTPUT_PATH, index=False)
    fraud_count = transactions["es_fraude"].sum()
    print(f"{OUTPUT_PATH}: {len(transactions)} transactions, {fraud_count} fraud cases")


if __name__ == "__main__":
    main()

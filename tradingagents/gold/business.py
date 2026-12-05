"""Deterministic purchasing economics under the user-specified settlement floor."""

import math
from dataclasses import dataclass, replace
from datetime import date

from .config import GoldConfig


def purchase_economics(
    reference: float,
    premium: float,
    costs_per_gram: float = 0,
    grams: float = 1,
    peak_gain: float = 0,
) -> dict:
    numbers = [reference, premium, costs_per_gram, grams, peak_gain]
    if not all(math.isfinite(x) for x in numbers) or reference <= 0 or grams <= 0:
        raise ValueError("Prices and quantities must be finite and positive")
    if min(premium, costs_per_gram, peak_gain) < 0:
        raise ValueError("Premium, expenses and floor-protected gain cannot be negative")
    purchase = grams * (reference + premium)
    upfront = 0.9 * grams * reference
    costs = grams * costs_per_gram
    final_receipt = 0.1 * grams * reference + grams * peak_gain
    return {
        "reference_usd_per_gram": reference,
        "supplier_usd_per_gram": reference + premium,
        "premium_usd_per_gram": premium,
        "costs_usd_per_gram": costs_per_gram,
        "grams": grams,
        "purchase_cash_usd": purchase + costs,
        "upfront_receipt_usd": upfront,
        "cash_after_advance_usd": purchase + costs - upfront,
        "final_receipt_usd": final_receipt,
        "net_profit_usd": grams * (peak_gain - premium) - costs,
        "break_even_gain_usd_per_gram": premium + costs_per_gram,
        "maximum_price_related_loss_usd": grams * premium,
        "maximum_loss_with_specified_costs_usd": grams * premium + costs,
    }


@dataclass(frozen=True)
class Lot:
    lot_id: str
    buying_date: date
    delivery_date: date
    reference_price: float
    premium: float
    grams: float
    costs_per_gram: float = 0
    peak_price: float = 0
    last_observation: date | None = None

    def __post_init__(self):
        purchase_economics(self.reference_price, self.premium, self.costs_per_gram, self.grams)
        if self.delivery_date < self.buying_date:
            raise ValueError("Delivery precedes purchase")
        if not math.isfinite(self.peak_price) or self.peak_price < 0:
            raise ValueError("Invalid recorded peak")

    @property
    def end_date(self):
        return GoldConfig().end_date(self.buying_date)

    def observe(self, day: date, price: float, config: GoldConfig):
        if day < self.buying_date or day > self.end_date:
            raise ValueError("Observation is outside the original buying-date window")
        if not config.eligible_dates(day, day):
            raise ValueError("Not an eligible snapshot date")
        if self.last_observation and day <= self.last_observation:
            raise ValueError("Lot observations must move forward")
        if not math.isfinite(price) or price <= 0:
            raise ValueError("Invalid snapshot price")
        return replace(
            self, peak_price=max(self.reference_price, self.peak_price, price), last_observation=day
        )

    def economics(self):
        return purchase_economics(
            self.reference_price,
            self.premium,
            self.costs_per_gram,
            self.grams,
            max(self.peak_price - self.reference_price, 0),
        )


if __name__ == "__main__":
    result = purchase_economics(130, 2, grams=1000, peak_gain=10)
    assert result["net_profit_usd"] == 8000
    assert purchase_economics(130, 2, grams=1000)["net_profit_usd"] == -2000
    print(result)

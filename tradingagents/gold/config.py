"""The shared label contract; agents cannot change these rules."""

from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

TROY_OUNCE_GRAMS = 31.1034768


@dataclass(frozen=True)
class GoldConfig:
    timezone: str = "Africa/Addis_Ababa"
    snapshot_hour: int = 14
    horizon_days: int = 30
    quote: str = "mid"
    max_staleness_seconds: int = 60
    excluded_dates: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "excluded_dates", tuple(self.excluded_dates))
        if (self.timezone, self.snapshot_hour, self.horizon_days) != ("Africa/Addis_Ababa", 14, 30):
            raise ValueError("This product uses 14:00 Addis Ababa and 30 inclusive calendar dates.")
        if self.quote not in {"bid", "ask", "mid"}:
            raise ValueError("quote must be bid, ask, or mid")
        if self.max_staleness_seconds < 0:
            raise ValueError("max_staleness_seconds cannot be negative")
        for value in self.excluded_dates:
            date.fromisoformat(value)

    def cutoff(self, day: date | str) -> datetime:
        if isinstance(day, str):
            day = date.fromisoformat(day)
        return datetime.combine(day, time(self.snapshot_hour), ZoneInfo(self.timezone))

    def end_date(self, day: date) -> date:
        return day + timedelta(days=self.horizon_days - 1)

    def eligible_dates(self, start: date, end: date) -> list[date]:
        dates = []
        day = start
        while day <= end:
            if day.weekday() < 5 and day.isoformat() not in self.excluded_dates:
                dates.append(day)
            day += timedelta(days=1)
        return dates

    def to_dict(self):
        return asdict(self)


def gain_thresholds(custom: list[float] | None = None) -> list[float]:
    values = {round(1 + i * 0.2, 2) for i in range(36)} | {2.5}
    if custom:
        import math

        if any(not math.isfinite(x) or x < 0 for x in custom):
            raise ValueError("Gain thresholds must be finite and nonnegative")
        values.update(custom)
    return sorted(values)

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl


# Vietnam retail calendar events (2025-2027) known strictly in advance
TET_2026_DAY1 = date(2026, 2, 17)
TET_2025_DAY1 = date(2025, 1, 29)
TET_2027_DAY1 = date(2027, 2, 6)

VN_MAJOR_HOLIDAYS = {
    # 2025
    date(2025, 9, 2),   # National Day
    date(2025, 10, 20), # Vietnamese Women's Day
    date(2025, 11, 20), # Teachers' Day
    date(2025, 11, 28), # Black Friday 2025
    date(2025, 12, 24), # Christmas Eve
    date(2025, 12, 25), # Christmas
    # 2026
    date(2026, 1, 1),   # New Year
    date(2026, 2, 14),  # Valentine
    date(2026, 3, 8),   # International Women's Day
    date(2026, 4, 26),  # Hung Kings 2026
    date(2026, 4, 30),  # Reunification Day
    date(2026, 5, 1),   # Labor Day
    date(2026, 9, 2),   # National Day
    date(2026, 10, 20), # Vietnamese Women's Day
    date(2026, 11, 20), # Teachers' Day
    date(2026, 11, 27), # Black Friday 2026
    date(2026, 12, 24), # Christmas Eve
    date(2026, 12, 25), # Christmas
}


def build_vn_calendar(start_date: date, end_date: date) -> pl.DataFrame:
    dates = pl.date_range(start_date, end_date, interval="1d", eager=True)
    rows = []
    for d in dates.to_list():
        dow = d.isoweekday()  # 1=Mon .. 7=Sun
        dom = d.day
        month = d.month
        doy = d.timetuple().tm_yday

        is_weekend = int(dow >= 6)
        is_double_day = int(dom == month and month >= 3)
        is_mega_sale = int((month, dom) in {(9, 9), (10, 10), (11, 11), (12, 12), (6, 6)})
        is_payday = int(dom in {1, 15, 25, 26})
        is_holiday = int(d in VN_MAJOR_HOLIDAYS)

        # Signed distance to nearest Tet Day 1
        tet_dists = [(d - t).days for t in (TET_2025_DAY1, TET_2026_DAY1, TET_2027_DAY1)]
        days_to_tet = min(tet_dists, key=lambda x: abs(x))
        is_pre_tet_shopping = int(-21 <= days_to_tet <= -2)
        is_tet_holiday = int(-1 <= days_to_tet <= 5)

        # Known 1-day retail event spike indicator (strictly calendar-known in advance)
        is_event_day = int(is_double_day or is_mega_sale or is_holiday)

        rows.append(
            {
                "date": d,
                "dow": dow,
                "dom": dom,
                "month": month,
                "is_weekend": is_weekend,
                "is_double_day": is_double_day,
                "is_mega_sale": is_mega_sale,
                "is_payday": is_payday,
                "is_holiday": is_holiday,
                "days_to_tet": max(-60, min(60, days_to_tet)),
                "is_pre_tet_shopping": is_pre_tet_shopping,
                "is_tet_holiday": is_tet_holiday,
                "is_event_day": is_event_day,
                "sin_dow": float(np.sin(2.0 * np.pi * dow / 7.0)),
                "cos_dow": float(np.cos(2.0 * np.pi * dow / 7.0)),
                "sin_doy": float(np.sin(2.0 * np.pi * doy / 365.25)),
                "cos_doy": float(np.cos(2.0 * np.pi * doy / 365.25)),
            }
        )
    return pl.DataFrame(rows)

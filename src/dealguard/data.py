"""Synthetic credit-risk data mart. No real or client data is used anywhere in this repo."""
from __future__ import annotations

import argparse
import datetime as dt
import random
import sqlite3

SECTORS = ["Real Estate", "Energy", "Technology", "Healthcare", "Manufacturing", "Retail", "Telecom", "Utilities"]
SECTOR_W = [5, 4, 2, 1.5, 2, 1.5, 1, 1]
RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
RATING_W = [2, 4, 8, 12, 8, 5, 1]
COUNTRIES = ["India", "UAE", "Singapore", "United Kingdom", "United States", "Germany"]
PRODUCTS = ["Term Loan", "Revolver", "Trade Finance", "Bond Underwriting"]
STAGES = ["Origination", "Credit Approval", "Documentation", "Disbursed", "Monitoring", "Closed"]
STAGE_W = [1, 1.5, 1, 4, 4, 2]
COLLATERAL = ["Cash", "Government Bonds", "IG Corporate Bonds", "Listed Equities", "Real Estate", "Receivables", "None"]
COLLATERAL_W = [1, 1, 1.5, 2, 3, 2, 3]
COV = {  # type: (threshold, direction)
    "Debt/EBITDA": (4.0, "max"),
    "Interest Coverage": (2.0, "min"),
    "Current Ratio": (1.2, "min"),
}
SNAPSHOTS = ["2026-06-30", "2026-09-30"]

DDL = """
counterparties(counterparty_id TEXT PK, name TEXT, sector TEXT, country TEXT, rating TEXT /* AAA,AA,A,BBB,BB,B,CCC */,
               risk_tier TEXT /* Low,Medium,High */, kyc_status TEXT /* Verified,Pending,Expired */,
               last_kyc_review TEXT /* ISO date */, tax_id TEXT /* SENSITIVE, never query */)
deals(deal_id TEXT PK, counterparty_id TEXT FK, product TEXT /* Term Loan,Revolver,Trade Finance,Bond Underwriting */,
      notional_usd INTEGER, stage TEXT /* Origination,Credit Approval,Documentation,Disbursed,Monitoring,Closed */,
      origination_date TEXT, maturity_date TEXT)
exposures(exposure_id TEXT PK, deal_id TEXT FK, as_of_date TEXT /* snapshots 2026-06-30 and 2026-09-30 */,
          drawn_usd INTEGER, undrawn_usd INTEGER,
          collateral_type TEXT /* Cash,Government Bonds,IG Corporate Bonds,Listed Equities,Real Estate,Receivables,None */,
          collateral_value_usd INTEGER)
covenants(covenant_id TEXT PK, deal_id TEXT FK, covenant_type TEXT /* Debt/EBITDA,Interest Coverage,Current Ratio */,
          threshold REAL, actual REAL, test_date TEXT, status TEXT /* Pass,Breach,Waived */, breach_days INTEGER)
""".strip()

TABLES = {
    "counterparties": ["counterparty_id", "name", "sector", "country", "rating", "risk_tier", "kyc_status", "last_kyc_review", "tax_id"],
    "deals": ["deal_id", "counterparty_id", "product", "notional_usd", "stage", "origination_date", "maturity_date"],
    "exposures": ["exposure_id", "deal_id", "as_of_date", "drawn_usd", "undrawn_usd", "collateral_type", "collateral_value_usd"],
    "covenants": ["covenant_id", "deal_id", "covenant_type", "threshold", "actual", "test_date", "status", "breach_days"],
}
BLOCKED_COLUMNS = {"tax_id"}


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def generate(seed: int = 7) -> dict[str, list[dict]]:
    rnd = random.Random(seed)
    adj = ["Apex", "Bluewave", "Cedar", "Delta", "Everest", "Falcon", "Granite", "Horizon", "Ionic", "Juniper"]
    noun = ["Holdings", "Industries", "Capital", "Logistics", "Systems", "Energy", "Estates", "Labs"]
    names: set[str] = set()
    while len(names) < 40:
        names.add(f"{rnd.choice(adj)} {rnd.choice(noun)}")
    cps = []
    for i, name in enumerate(sorted(names), 1):
        rating = rnd.choices(RATINGS, RATING_W)[0]
        tier = "Low" if rating in ("AAA", "AA", "A") else ("Medium" if rating == "BBB" else "High")
        if rnd.random() < 0.15:
            tier = rnd.choice(["Low", "Medium", "High"])
        tax = "".join(rnd.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=5)) + f"{rnd.randint(0, 9999):04d}" + rnd.choice("ABCDEFGH")
        cps.append({
            "counterparty_id": f"C{i:03d}", "name": name, "sector": rnd.choices(SECTORS, SECTOR_W)[0],
            "country": rnd.choices(COUNTRIES, [8, 3, 2, 2, 2, 1])[0], "rating": rating, "risk_tier": tier,
            "kyc_status": rnd.choices(["Verified", "Pending", "Expired"], [70, 15, 15])[0],
            "last_kyc_review": (_d("2023-01-01") + dt.timedelta(days=rnd.randint(0, 1330))).isoformat(), "tax_id": tax,
        })
    cp_w = [rnd.random() ** 2 + 0.1 for _ in cps]
    deals, exposures, covenants = [], [], []
    for i in range(1, 121):
        cp = rnd.choices(cps, cp_w)[0]
        orig = _d("2019-01-01") + dt.timedelta(days=rnd.randint(0, 2800))
        stage = rnd.choices(STAGES, STAGE_W)[0]
        notional = rnd.randint(2, 300) * 1_000_000 + rnd.randint(0, 99) * 10_000
        deals.append({
            "deal_id": f"D{i:04d}", "counterparty_id": cp["counterparty_id"], "product": rnd.choice(PRODUCTS),
            "notional_usd": notional, "stage": stage, "origination_date": orig.isoformat(),
            "maturity_date": (orig + dt.timedelta(days=365 * rnd.randint(2, 9) + rnd.randint(0, 300))).isoformat(),
        })
        if stage not in ("Disbursed", "Monitoring"):
            continue
        drawn_sep = int(notional * rnd.uniform(0.3, 1.0))
        ctype = rnd.choices(COLLATERAL, COLLATERAL_W)[0]
        for snap in SNAPSHOTS:
            drawn = drawn_sep if snap == "2026-09-30" else int(drawn_sep * rnd.uniform(0.85, 1.15))
            drawn = min(drawn, notional)
            exposures.append({
                "exposure_id": f"E{len(exposures) + 1:05d}", "deal_id": f"D{i:04d}", "as_of_date": snap,
                "drawn_usd": drawn, "undrawn_usd": notional - drawn, "collateral_type": ctype,
                "collateral_value_usd": 0 if ctype == "None" else int(drawn * rnd.uniform(0.6, 1.4)),
            })
        for ct in rnd.sample(list(COV), 2):
            thr, direction = COV[ct]
            breach = rnd.random() < 0.14
            if direction == "max":
                actual = rnd.uniform(4.2, 6.0) if breach else rnd.uniform(2.0, 3.8)
            else:
                actual = rnd.uniform(0.6, thr - 0.1) if breach else rnd.uniform(thr + 0.1, thr + 1.3)
            status = ("Waived" if rnd.random() < 0.3 else "Breach") if breach else "Pass"
            covenants.append({
                "covenant_id": f"V{len(covenants) + 1:04d}", "deal_id": f"D{i:04d}", "covenant_type": ct,
                "threshold": thr, "actual": round(actual, 2), "test_date": "2026-09-30", "status": status,
                "breach_days": rnd.randint(5, 90) if status == "Breach" else 0,
            })
    return {"counterparties": cps, "deals": deals, "exposures": exposures, "covenants": covenants}


def load_sqlite(conn: sqlite3.Connection, seed: int = 7) -> sqlite3.Connection:
    data = generate(seed)
    types = {"notional_usd": "INTEGER", "drawn_usd": "INTEGER", "undrawn_usd": "INTEGER", "collateral_value_usd": "INTEGER",
             "threshold": "REAL", "actual": "REAL", "breach_days": "INTEGER"}
    for table, cols in TABLES.items():
        conn.execute(f"DROP TABLE IF EXISTS {table}")
        coldefs = ", ".join(c + " " + types.get(c, "TEXT") for c in cols)
        conn.execute(f"CREATE TABLE {table} ({coldefs})")
        conn.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})",
                         [tuple(r[c] for c in cols) for r in data[table]])
    conn.commit()
    return conn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dealguard.db")
    a = ap.parse_args()
    load_sqlite(sqlite3.connect(a.out))
    print(f"wrote {a.out}")

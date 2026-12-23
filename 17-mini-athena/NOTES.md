# Plain-Language Notes — Mini Athena (Integrated Platform)

This note explains why major investment banks and hedge funds spend billions
building platforms like **Athena** or **SecDB** instead of leaving 16 separate
scripts on individual desks.

## 1. The Problem with Siloed Tools

When every team builds its own script:
- The equities desk uses one stock price and the options desk uses another.
- One risk report calls a bond formula with flat compounding while another uses
  a spot curve.
- A trade executes on the exchange, but the compliance desk doesn't see it
  until the next morning.

## 2. How Mini Athena Fixes That (Three Layers)

1. **Shared Data Layer (`src/data_layer.py`):** One canonical store pulls
   outputs from Projects 1–16 read-only so every desk sees the same spot
   prices, holdings, loan exposures, cash forecasts, and fund NAV.
2. **Common Pricing & Risk Services (`src/services.py`):** One shared set of
   pricing and risk engines evaluates **equities, options, bonds, corporate
   DCF, credit loans, and fund NAV** together using **full revaluation** (re-running
   the exact Black-Scholes, DCF, and VaR math under the same market shock).
3. **One Front End (`src/app.py` + `platform.html`):** Five tabs sit on top of
   one backend:
   - *Cross-Asset Pricing & IB* (Projects 4, 13, 14)
   - *Trading, OMS & Exchange* (live flow: **Project 2 OMS → Project 3 Exchange
     → Project 11 Surveillance**)
   - *Enterprise Risk & Treasury* (Projects 1, 6, 7, 8, 9)
   - *Asset Mgmt, Wealth & Fund Ops* (Projects 5, 12, 15, 16)
   - *Shared Data Fabric* (Project 10 + full 16-module health registry)

## 3. Live Cross-Module Example

In the **Trading** tab, submitting a `SELL` from `ACC-ATHENA-PROP` and then
crossing it with a `BUY` from `ACC-ATHENA-DESK` (same firm beneficial owner)
automatically flows through **three separate projects in real time**:
Project 2 creates & tracks the order states, Project 3 matches it in the FIFO
order book, and Project 11 immediately raises a **`WASH_TRADE`** compliance
alert.

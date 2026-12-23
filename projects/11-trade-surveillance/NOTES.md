# NOTES — Plain-Language Guide to Trade Surveillance Rules

## 1. Wash Trades (Fake Volume)

A **wash trade** occurs when the same person or firm sits on *both* sides of a
trade — either directly (same account / shared beneficial owner across two
sub-accounts) or indirectly (Account A sells to Account B and buys it right
back seconds later at nearly the same price). Regulators ban it because it
manufactures fake volume and misleading price signals with zero real economic
transfer.

---

## 2. Spoofing & Layering (Bluffing the Order Book)

A **spoofer** places large orders they **never intend to fill** (e.g., stacking
`5,000` shares to sell) to scare other traders into pushing the price down.
Once a smaller genuine buy order fills cheaply on the opposite side (`300`
shares), the spoofer immediately **cancels** the fake `5,000`-share sell wall
seconds later. Our rule checks all three ingredients together: *large size*,
*opposite-side execution while resting*, and *rapid cancellation*.

---

## 3. Large Price Moves Ahead of News (Potential Insider Activity)

Stock prices routinely jump **after** a buyout or earnings headline hits the
tape — that is healthy price discovery. What draws compliance scrutiny is a
sharp move **strictly before** the public timestamp, paired with heavy
one-sided accumulation or selling by one account.

That is why the rule filters strictly to `window_start <= trade_time <
news_time`, completely ignoring post-news trades like the `GLD` control in our
sample dataset.

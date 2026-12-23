"""Project 8: Settlement and Reconciliation Engine.

Matches internal trade records against broker/custodian trade records by
``trade_id``, detects missing records, intra-file duplicate keys, and economic
or settlement field mismatches using exact ``Decimal`` arithmetic, classifies
every break by root cause, and calculates reconciliation match rates.

Uses Python standard library only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Context, Decimal, InvalidOperation, localcontext
from enum import Enum
from pathlib import Path
from typing import Sequence


REQUIRED_TRADE_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "trade_date",
    "settlement_date",
    "account",
    "symbol",
    "side",
    "quantity",
    "price",
    "net_amount",
    "currency",
)


class BreakType(str, Enum):
    """Root-cause classification for reconciliation breaks."""

    MISSING_AT_CUSTODIAN = "MISSING_AT_CUSTODIAN"
    MISSING_INTERNAL = "MISSING_INTERNAL"
    DUPLICATE_INTERNAL = "DUPLICATE_INTERNAL"
    DUPLICATE_CUSTODIAN = "DUPLICATE_CUSTODIAN"
    SIDE_OR_INSTRUMENT_MISMATCH = "SIDE_OR_INSTRUMENT_MISMATCH"
    QUANTITY_MISMATCH = "QUANTITY_MISMATCH"
    PRICE_MISMATCH = "PRICE_MISMATCH"
    NET_AMOUNT_MISMATCH = "NET_AMOUNT_MISMATCH"
    SETTLEMENT_DATE_MISMATCH = "SETTLEMENT_DATE_MISMATCH"
    MULTIPLE_FIELD_MISMATCH = "MULTIPLE_FIELD_MISMATCH"


@dataclass(frozen=True)
class TradeRecord:
    """Normalized post-trade record loaded from an internal or custodian file."""

    trade_id: str
    trade_date: str
    settlement_date: str
    account: str
    symbol: str
    side: str
    quantity: int
    price: Decimal
    net_amount: Decimal
    currency: str
    row_number: int


@dataclass(frozen=True)
class BreakRecord:
    """Single reconciliation break with root-cause classification and diff details."""

    break_id: str
    trade_id: str
    break_type: str
    mismatched_fields: str
    internal_value: str
    custodian_value: str
    amount_diff: str
    details: str

    def to_csv_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ReconciliationResult:
    """Full reconciliation outcome including match rates and classified breaks."""

    total_internal_records: int
    total_custodian_records: int
    matched_count: int
    break_count: int
    total_reconciled_items: int
    match_rate: float
    internal_match_rate: float
    custodian_match_rate: float
    breaks_by_type: dict[str, int]
    matched_trade_ids: tuple[str, ...]
    breaks: tuple[BreakRecord, ...]

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "total_internal_records": self.total_internal_records,
            "total_custodian_records": self.total_custodian_records,
            "matched_count": self.matched_count,
            "break_count": self.break_count,
            "total_reconciled_items": self.total_reconciled_items,
            "match_rate": round(self.match_rate, 6),
            "match_rate_pct": f"{self.match_rate * 100:.2f}%",
            "internal_match_rate": round(self.internal_match_rate, 6),
            "custodian_match_rate": round(self.custodian_match_rate, 6),
            "breaks_by_type": self.breaks_by_type,
            "matched_trade_ids": list(self.matched_trade_ids),
        }


def _parse_positive_decimal(raw: str, field_name: str, row_num: int) -> Decimal:
    text = raw.strip()
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Row {row_num}: invalid decimal for {field_name}: {raw!r}.") from exc
    if not dec.is_finite() or dec <= Decimal("0"):
        raise ValueError(f"Row {row_num}: {field_name} must be finite and > 0; got {raw!r}.")
    return dec


def _parse_positive_int(raw: str, field_name: str, row_num: int) -> int:
    text = raw.strip()
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"Row {row_num}: invalid integer for {field_name}: {raw!r}.") from exc
    if val <= 0 or str(val) != text:
        raise ValueError(f"Row {row_num}: {field_name} must be a positive integer; got {raw!r}.")
    return val


def _check_decimal(value, field, minimum):
    if (
        not isinstance(value, Decimal)
        or not value.is_finite()
        or value < minimum
        or value.adjusted() >= 100
        or value.as_tuple().exponent < -40
    ):
        raise ValueError(f"{field} requires a finite Decimal within supported range.")


def _validate_trade(record):
    if not isinstance(record, TradeRecord):
        raise ValueError("Expected TradeRecord.")
    for field in ("trade_id", "account", "symbol"):
        value = getattr(record, field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be nonempty.")
    if record.side not in ("BUY", "SELL"):
        raise ValueError("side must be BUY or SELL.")
    if (
        not isinstance(record.currency, str)
        or len(record.currency) != 3
        or not record.currency.isascii()
        or not record.currency.isalpha()
    ):
        raise ValueError("currency must be a three-letter code.")
    for field in ("quantity", "row_number"):
        v = getattr(record, field)
        if type(v) is not int or not 0 < v < 10**100:
            raise ValueError(f"{field} must be a positive integer of at most 100 digits.")
    for field in ("price", "net_amount"):
        v = getattr(record, field)
        _check_decimal(v, field, Decimal(0))
        if v == 0:
            raise ValueError(f"{field} must be positive.")
    dates = []
    for field in ("trade_date", "settlement_date"):
        value = getattr(record, field)
        try:
            parsed = date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a valid YYYY-MM-DD date.") from exc
        if value != parsed.isoformat():
            raise ValueError(f"{field} must use YYYY-MM-DD.")
        dates.append(parsed)
    if dates[1] < dates[0]:
        raise ValueError("Settlement date precedes trade date.")


def load_trades_csv(csv_path: str | Path) -> list[TradeRecord]:
    """Load and validate post-trade records from a CSV file."""
    if not isinstance(csv_path, (str, Path)) or not str(csv_path).strip():
        raise ValueError("Expected a nonempty trade CSV path.")
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Trade file not found: {path}")

    records: list[TradeRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames is None:
            raise ValueError(f"Trade CSV file has no header row: {path}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Duplicate trade CSV column in {path}.")
        missing = [col for col in REQUIRED_TRADE_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Trade CSV {path} missing required column(s): {missing}.")
        for row_num, row in enumerate(reader, start=1):
            if None in row or None in row.values():
                raise ValueError(f"Malformed row {row_num} in {path}.")
            trade_id = (row["trade_id"] or "").strip().upper()
            if not trade_id:
                raise ValueError(f"Row {row_num} in {path}: blank trade_id.")
            side = (row["side"] or "").strip().upper()
            if side not in ("BUY", "SELL"):
                raise ValueError(
                    f"Row {row_num} in {path}: side must be BUY or SELL; got {row['side']!r}."
                )
            currency = (row["currency"] or "").strip().upper()
            if len(currency) != 3:
                raise ValueError(
                    f"Row {row_num} in {path}: currency must be 3-letter ISO; got {row['currency']!r}."
                )
            records.append(
                TradeRecord(
                    trade_id=trade_id,
                    trade_date=(row["trade_date"] or "").strip(),
                    settlement_date=(row["settlement_date"] or "").strip(),
                    account=(row["account"] or "").strip().upper(),
                    symbol=(row["symbol"] or "").strip().upper(),
                    side=side,
                    quantity=_parse_positive_int(row["quantity"] or "", "quantity", row_num),
                    price=_parse_positive_decimal(row["price"] or "", "price", row_num),
                    net_amount=_parse_positive_decimal(
                        row["net_amount"] or "", "net_amount", row_num
                    ),
                    currency=currency,
                    row_number=row_num,
                )
            )
            try:
                _validate_trade(records[-1])
            except ValueError as exc:
                raise ValueError(f"Row {row_num} in {path}: {exc}") from exc

    if not records:
        raise ValueError(f"Trade CSV file contains no data rows: {path}")
    return records


def _classify_field_break(
    internal: TradeRecord,
    custodian: TradeRecord,
    *,
    price_tolerance: Decimal,
    amount_tolerance: Decimal,
) -> tuple[BreakType, list[str], list[str], list[str], str] | None:
    """Compare two matched-key trades and classify any break by root cause."""
    fields: list[str] = []
    int_vals: list[str] = []
    cus_vals: list[str] = []
    root_causes: set[str] = set()

    for attr in ("account", "symbol", "side", "currency"):
        iv = getattr(internal, attr)
        cv = getattr(custodian, attr)
        if iv != cv:
            fields.append(attr)
            int_vals.append(f"{attr}={iv}")
            cus_vals.append(f"{attr}={cv}")
            root_causes.add("identity")

    if internal.quantity != custodian.quantity:
        fields.append("quantity")
        int_vals.append(f"qty={internal.quantity}")
        cus_vals.append(f"qty={custodian.quantity}")
        root_causes.add("quantity")

    if abs(internal.price - custodian.price) > price_tolerance:
        fields.append("price")
        int_vals.append(f"px={internal.price:.4f}")
        cus_vals.append(f"px={custodian.price:.4f}")
        root_causes.add("price")

    for attr in ("trade_date", "settlement_date"):
        iv = getattr(internal, attr)
        cv = getattr(custodian, attr)
        if iv != cv:
            fields.append(attr)
            int_vals.append(f"{attr}={iv}")
            cus_vals.append(f"{attr}={cv}")
            root_causes.add("dates")

    net_diff = internal.net_amount - custodian.net_amount
    amount_diff_str = f"{net_diff:+.2f}"
    if abs(net_diff) > amount_tolerance:
        fields.append("net_amount")
        int_vals.append(f"net={internal.net_amount:.2f}")
        cus_vals.append(f"net={custodian.net_amount:.2f}")

    if "net_amount" in fields:
        same_currency = internal.currency == custodian.currency
        if same_currency:
            gross_diff = internal.quantity * internal.price - custodian.quantity * custodian.price
            if abs(net_diff - gross_diff) > amount_tolerance:
                root_causes.add("net_amount")
        # For different currencies the size of an independent fee difference
        # cannot be inferred. Both observed fields remain in the report.

    if not fields:
        return None

    # Root-cause classification avoids double-counting net_amount fallout when
    # quantity or price is the sole underlying driver.
    if len(root_causes) > 1:
        break_type = BreakType.MULTIPLE_FIELD_MISMATCH
    elif root_causes == {"identity"}:
        break_type = BreakType.SIDE_OR_INSTRUMENT_MISMATCH
    elif root_causes == {"quantity"}:
        break_type = BreakType.QUANTITY_MISMATCH
    elif root_causes == {"price"}:
        break_type = BreakType.PRICE_MISMATCH
    elif root_causes == {"dates"}:
        break_type = BreakType.SETTLEMENT_DATE_MISMATCH
    else:
        break_type = BreakType.NET_AMOUNT_MISMATCH

    return break_type, fields, int_vals, cus_vals, amount_diff_str


def reconcile_trades(
    internal_trades: Sequence[TradeRecord],
    custodian_trades: Sequence[TradeRecord],
    *,
    price_tolerance: Decimal = Decimal("0.0001"),
    amount_tolerance: Decimal = Decimal("0.01"),
) -> ReconciliationResult:
    """Reconcile internal vs. custodian trades on ``trade_id`` and classify breaks."""
    for label, records in (("Internal", internal_trades), ("Custodian", custodian_trades)):
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
            raise ValueError(f"{label} trades must be a nonempty sequence.")
        for i, record in enumerate(records, 1):
            try:
                _validate_trade(record)
            except ValueError as exc:
                raise ValueError(f"{label} row {i}: {exc}") from exc
    for tolerance, label in (
        (price_tolerance, "price_tolerance"),
        (amount_tolerance, "amount_tolerance"),
    ):
        _check_decimal(tolerance, label, Decimal(0))
    with localcontext(Context(prec=256)):
        return _reconcile(internal_trades, custodian_trades, price_tolerance, amount_tolerance)


def _reconcile(internal_trades, custodian_trades, price_tolerance, amount_tolerance):

    int_by_id: dict[str, list[TradeRecord]] = defaultdict(list)
    cus_by_id: dict[str, list[TradeRecord]] = defaultdict(list)
    ordered_keys: list[str] = []
    seen_keys: set[str] = set()

    for rec in internal_trades:
        int_by_id[rec.trade_id].append(rec)
        if rec.trade_id not in seen_keys:
            ordered_keys.append(rec.trade_id)
            seen_keys.add(rec.trade_id)

    for rec in custodian_trades:
        cus_by_id[rec.trade_id].append(rec)
        if rec.trade_id not in seen_keys:
            ordered_keys.append(rec.trade_id)
            seen_keys.add(rec.trade_id)

    matched_ids: list[str] = []
    breaks: list[BreakRecord] = []
    next_break_num = 1

    def add_break(
        trade_id: str,
        break_type: BreakType,
        mismatched_fields: str,
        internal_value: str,
        custodian_value: str,
        amount_diff: str,
        details: str,
    ) -> None:
        nonlocal next_break_num
        breaks.append(
            BreakRecord(
                break_id=f"BRK-{next_break_num:04d}",
                trade_id=trade_id,
                break_type=break_type.value,
                mismatched_fields=mismatched_fields,
                internal_value=internal_value,
                custodian_value=custodian_value,
                amount_diff=amount_diff,
                details=details,
            )
        )
        next_break_num += 1

    for trade_id in ordered_keys:
        int_list = int_by_id.get(trade_id, [])
        cus_list = cus_by_id.get(trade_id, [])

        # Flag intra-file duplicate keys rather than overwriting silently.
        for dup in int_list[1:]:
            add_break(
                trade_id=trade_id,
                break_type=BreakType.DUPLICATE_INTERNAL,
                mismatched_fields="duplicate_key",
                internal_value=f"row={dup.row_number} ({dup.side} {dup.quantity} {dup.symbol} @ {dup.price})",
                custodian_value="",
                amount_diff="",
                details=f"Duplicate internal trade_id row #{dup.row_number}.",
            )
        for dup in cus_list[1:]:
            add_break(
                trade_id=trade_id,
                break_type=BreakType.DUPLICATE_CUSTODIAN,
                mismatched_fields="duplicate_key",
                internal_value="",
                custodian_value=f"row={dup.row_number} ({dup.side} {dup.quantity} {dup.symbol} @ {dup.price})",
                amount_diff="",
                details=f"Duplicate custodian trade_id row #{dup.row_number}.",
            )

        if int_list and not cus_list:
            rec = int_list[0]
            add_break(
                trade_id=trade_id,
                break_type=BreakType.MISSING_AT_CUSTODIAN,
                mismatched_fields="record_missing",
                internal_value=f"{rec.side} {rec.quantity} {rec.symbol} @ {rec.price:.2f} (net={rec.net_amount:.2f})",
                custodian_value="MISSING",
                amount_diff="",
                details="Present internally but missing from custodian file.",
            )
            continue

        if cus_list and not int_list:
            rec = cus_list[0]
            add_break(
                trade_id=trade_id,
                break_type=BreakType.MISSING_INTERNAL,
                mismatched_fields="record_missing",
                internal_value="MISSING",
                custodian_value=f"{rec.side} {rec.quantity} {rec.symbol} @ {rec.price:.2f} (net={rec.net_amount:.2f})",
                amount_diff="",
                details="Present at custodian but unrecorded internally.",
            )
            continue

        comparison = _classify_field_break(
            int_list[0],
            cus_list[0],
            price_tolerance=price_tolerance,
            amount_tolerance=amount_tolerance,
        )
        if comparison is None:
            matched_ids.append(trade_id)
        else:
            break_type, fields, int_vals, cus_vals, amount_diff = comparison
            add_break(
                trade_id=trade_id,
                break_type=break_type,
                mismatched_fields=",".join(fields),
                internal_value="; ".join(int_vals),
                custodian_value="; ".join(cus_vals),
                amount_diff=amount_diff,
                details=f"{break_type.value} on field(s): {', '.join(fields)}.",
            )

    matched_count = len(matched_ids)
    break_count = len(breaks)
    total_items = matched_count + break_count
    counts = dict(sorted(Counter(b.break_type for b in breaks).items()))

    return ReconciliationResult(
        total_internal_records=len(internal_trades),
        total_custodian_records=len(custodian_trades),
        matched_count=matched_count,
        break_count=break_count,
        total_reconciled_items=total_items,
        match_rate=matched_count / total_items,
        internal_match_rate=matched_count / len(internal_trades),
        custodian_match_rate=matched_count / len(custodian_trades),
        breaks_by_type=counts,
        matched_trade_ids=tuple(matched_ids),
        breaks=tuple(breaks),
    )


def format_match_summary(result: ReconciliationResult) -> str:
    if not isinstance(result, ReconciliationResult):
        raise ValueError("Expected ReconciliationResult.")
    lines = [
        f"Internal records    : {result.total_internal_records}",
        f"Custodian records   : {result.total_custodian_records}",
        f"Matched trades      : {result.matched_count}",
        f"Total breaks        : {result.break_count}",
        f"Overall match rate  : {result.match_rate * 100:.2f}% "
        f"({result.matched_count} / {result.total_reconciled_items} reconciled items)",
        f"Internal match rate : {result.internal_match_rate * 100:.2f}%",
        f"Custodian match rate: {result.custodian_match_rate * 100:.2f}%",
    ]
    if result.breaks_by_type:
        lines.append("Breaks by type:")
        for btype, count in result.breaks_by_type.items():
            lines.append(f"  - {btype:<28} : {count}")
    return "\n".join(lines)


def format_break_table(result: ReconciliationResult) -> str:
    if not isinstance(result, ReconciliationResult):
        raise ValueError("Expected ReconciliationResult.")
    if not result.breaks:
        return "(no breaks — 100% matched)"
    header = (
        f"{'BREAK ID':<9} {'TRADE ID':<17} {'BREAK TYPE':<28} "
        f"{'DIFF($)':>10} {'FIELDS':<22} {'DETAILS'}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for b in result.breaks:
        lines.append(
            f"{b.break_id:<9} {b.trade_id:<17} {b.break_type:<28} "
            f"{(b.amount_diff or '-'):>10} {b.mismatched_fields:<22} "
            f"INT=[{b.internal_value or '-'}]  CUS=[{b.custodian_value or '-'}]"
        )
    return "\n".join(lines)

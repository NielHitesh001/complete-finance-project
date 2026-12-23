"""Project 2: Order Management System (OMS).

Stores and tracks trader orders from entry through partial/full execution or
cancellation, enforcing an explicit state machine and recording every state
change in an append-only audit log.

Core OMS uses Python standard library only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from decimal import Context, Decimal, InvalidOperation, localcontext
from enum import Enum


PRICE_CONTEXT = Context(prec=256)


class OrderSide(str, Enum):
    """Order direction."""

    BUY = "BUY"
    SELL = "SELL"

    @classmethod
    def parse(cls, value: str | OrderSide) -> OrderSide:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"Order side must be 'BUY' or 'SELL'; got {value!r}.")
        normalized = value.strip().upper()
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(f"Order side must be 'BUY' or 'SELL'; got {value!r}.") from exc


class OrderState(str, Enum):
    """Lifecycle states for a trader order."""

    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"

    @classmethod
    def parse(cls, value: str | OrderState) -> OrderState:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"Invalid order state: {value!r}.")
        normalized = value.strip().upper()
        try:
            return cls(normalized)
        except ValueError as exc:
            valid = ", ".join(s.value for s in cls)
            raise ValueError(f"Invalid order state {value!r}. Expected one of: {valid}.") from exc


class InvalidOrderTransitionError(ValueError):
    """Raised when an operation attempts an illegal order state transition."""


ALLOWED_TRANSITIONS: dict[OrderState, frozenset[OrderState]] = {
    OrderState.NEW: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.CANCELLED,
        }
    ),
    OrderState.PARTIALLY_FILLED: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.CANCELLED,
        }
    ),
    OrderState.FILLED: frozenset(),
    OrderState.CANCELLED: frozenset(),
}


def _validate_positive_int(value: int, field_name: str) -> int:
    if type(value) is not int or not 0 < value < 10**100:
        raise ValueError(f"{field_name} must be a positive integer of at most 100 digits.")
    return value


def _validate_positive_price(value, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise ValueError(f"{field_name} must be a finite positive decimal price.")
    try:
        numeric = Decimal(str(value))
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"Invalid {field_name}: expected a decimal price.") from exc
    if (
        not numeric.is_finite()
        or numeric <= 0
        or numeric.adjusted() >= 100
        or numeric.as_tuple().exponent < -40
    ):
        raise ValueError(
            f"{field_name} must be positive with at most 100 whole and 40 decimal digits."
        )
    return numeric


def _display_price(value: Decimal) -> Decimal:
    with localcontext(PRICE_CONTEXT):
        rounded = round(value, 4).normalize()
        return (
            rounded.quantize(Decimal("0.0"))
            if rounded == rounded.to_integral_value()
            else Decimal(format(rounded, "f"))
        )


def _text(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text.")
    return value


def _validate_symbol(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"symbol must be a non-empty string; got {value!r}.")
    return value.strip().upper()


@dataclass(frozen=True)
class Order:
    """Represents a single trader order tracked by the OMS."""

    order_id: str
    side: OrderSide
    symbol: str
    quantity: int
    price: Decimal
    state: OrderState = OrderState.NEW
    filled_quantity: int = 0
    total_fill_notional: Decimal = Decimal(0)
    created_at: str = ""
    updated_at: str = ""

    @property
    def remaining_quantity(self) -> int:
        return self.quantity - self.filled_quantity

    @property
    def avg_fill_price(self) -> Decimal | None:
        if self.filled_quantity == 0:
            return None
        with localcontext(PRICE_CONTEXT):
            return self.total_fill_notional / self.filled_quantity

    def to_blotter_row(self) -> dict[str, object]:
        avg = self.avg_fill_price
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "quantity": self.quantity,
            "limit_price": _display_price(self.price),
            "state": self.state.value,
            "filled_quantity": self.filled_quantity,
            "remaining_quantity": self.remaining_quantity,
            "avg_fill_price": _display_price(avg) if avg is not None else None,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class AuditEntry:
    """Immutable append-only audit log entry capturing an order state event."""

    seq_id: int
    timestamp: str
    order_id: str
    symbol: str
    side: str
    event_type: str
    previous_state: str | None
    new_state: str
    fill_quantity: int
    fill_price: Decimal | None
    filled_quantity: int
    remaining_quantity: int
    note: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class OrderManagementSystem:
    """In-memory Order Management System with strict state-machine enforcement."""

    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}
        self._audit_log: list[AuditEntry] = []
        self._next_order_num: int = 1
        self._next_seq_id: int = 1

    def _timestamp(self, timestamp):
        if timestamp is None:
            return f"SEQ-{self._next_seq_id:04d}"
        if not _text(timestamp, "timestamp").strip():
            raise ValueError("timestamp must be nonempty.")
        return timestamp

    def _allocate_order_id(self, requested_id: str | None) -> str:
        if requested_id is None:
            while True:
                candidate = f"ORD-{self._next_order_num:04d}"
                self._next_order_num += 1
                if candidate not in self._orders:
                    return candidate
        if not isinstance(requested_id, str) or not requested_id.strip():
            raise ValueError(f"order_id must be a non-empty string; got {requested_id!r}.")
        cleaned = requested_id.strip()
        if cleaned in self._orders:
            raise ValueError(f"Order ID already exists: {cleaned!r}.")
        return cleaned

    def _append_audit(
        self,
        *,
        order: Order,
        event_type: str,
        previous_state: OrderState | None,
        new_state: OrderState,
        timestamp: str,
        fill_quantity: int = 0,
        fill_price: Decimal | None = None,
        note: str = "",
    ) -> AuditEntry:
        entry = AuditEntry(
            seq_id=self._next_seq_id,
            timestamp=timestamp,
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side.value,
            event_type=event_type,
            previous_state=previous_state.value if previous_state is not None else None,
            new_state=new_state.value,
            fill_quantity=fill_quantity,
            fill_price=_display_price(fill_price) if fill_price is not None else None,
            filled_quantity=order.filled_quantity,
            remaining_quantity=order.remaining_quantity,
            note=note,
        )
        self._audit_log.append(entry)
        self._next_seq_id += 1
        return entry

    def submit_order(
        self,
        side: str | OrderSide,
        symbol: str,
        quantity: int,
        price: Decimal,
        *,
        order_id: str | None = None,
        timestamp: str | None = None,
        note: str = "",
    ) -> Order:
        """Create a new order in state NEW and record its creation in the audit log."""
        parsed_side = OrderSide.parse(side)
        cleaned_symbol = _validate_symbol(symbol)
        valid_qty = _validate_positive_int(quantity, "quantity")
        valid_price = _validate_positive_price(price, "price")
        ts = self._timestamp(timestamp)
        _text(note, "note")
        allocated_id = self._allocate_order_id(order_id)

        order = Order(
            order_id=allocated_id,
            side=parsed_side,
            symbol=cleaned_symbol,
            quantity=valid_qty,
            price=valid_price,
            state=OrderState.NEW,
            filled_quantity=0,
            total_fill_notional=Decimal(0),
            created_at=ts,
            updated_at=ts,
        )
        self._orders[order.order_id] = order
        self._append_audit(
            order=order,
            event_type="ORDER_CREATED",
            previous_state=None,
            new_state=OrderState.NEW,
            timestamp=ts,
            note=note or f"New {parsed_side.value} limit order @ {valid_price:.2f}",
        )
        return order

    def get_order(self, order_id: str) -> Order:
        """Return the tracked Order for ``order_id`` or raise KeyError."""
        _text(order_id, "order_id")
        if order_id not in self._orders:
            raise KeyError(f"Unknown order_id: {order_id!r}.")
        return self._orders[order_id]

    def record_fill(
        self,
        order_id: str,
        fill_quantity: int,
        fill_price: Decimal,
        *,
        timestamp: str | None = None,
        note: str = "",
    ) -> Order:
        """Apply a partial or full execution fill atomically.

        Validates all preconditions before mutating order state or appending to
        the audit log so failed fills leave OMS state untouched.
        """
        order = self.get_order(order_id)

        if order.state in (OrderState.FILLED, OrderState.CANCELLED):
            raise InvalidOrderTransitionError(
                f"Cannot fill order {order.order_id}: order is already in terminal "
                f"state {order.state.value}."
            )

        valid_fill_qty = _validate_positive_int(fill_quantity, "fill_quantity")
        valid_fill_price = _validate_positive_price(fill_price, "fill_price")

        if valid_fill_qty > order.remaining_quantity:
            raise ValueError(
                f"Overfill rejected for order {order.order_id}: fill_quantity "
                f"{valid_fill_qty} exceeds remaining_quantity {order.remaining_quantity}."
            )

        if order.side is OrderSide.BUY and valid_fill_price > order.price:
            raise ValueError(
                f"Limit price violation for BUY order {order.order_id}: fill_price "
                f"{valid_fill_price} exceeds limit price {order.price}."
            )
        if order.side is OrderSide.SELL and valid_fill_price < order.price:
            raise ValueError(
                f"Limit price violation for SELL order {order.order_id}: fill_price "
                f"{valid_fill_price} is below limit price {order.price}."
            )

        target_state = (
            OrderState.FILLED
            if valid_fill_qty == order.remaining_quantity
            else OrderState.PARTIALLY_FILLED
        )
        if target_state not in ALLOWED_TRANSITIONS[order.state]:
            raise InvalidOrderTransitionError(
                f"Illegal transition for order {order.order_id}: "
                f"{order.state.value} -> {target_state.value}."
            )

        previous_state = order.state
        ts = self._timestamp(timestamp)
        _text(note, "note")
        with localcontext(PRICE_CONTEXT):
            order = replace(
                order,
                filled_quantity=order.filled_quantity + valid_fill_qty,
                total_fill_notional=order.total_fill_notional + valid_fill_qty * valid_fill_price,
                state=target_state,
                updated_at=ts,
            )
        self._orders[order_id] = order

        event_type = (
            "ORDER_FILLED" if target_state is OrderState.FILLED else "ORDER_PARTIALLY_FILLED"
        )
        self._append_audit(
            order=order,
            event_type=event_type,
            previous_state=previous_state,
            new_state=target_state,
            timestamp=ts,
            fill_quantity=valid_fill_qty,
            fill_price=valid_fill_price,
            note=note or f"Executed {valid_fill_qty} @ {valid_fill_price:.2f}",
        )
        return order

    def cancel_order(
        self,
        order_id: str,
        *,
        reason: str = "",
        timestamp: str | None = None,
    ) -> Order:
        """Cancel an open (NEW or PARTIALLY_FILLED) order atomically."""
        order = self.get_order(order_id)

        if OrderState.CANCELLED not in ALLOWED_TRANSITIONS[order.state]:
            raise InvalidOrderTransitionError(
                f"Cannot cancel order {order.order_id}: order is already in terminal "
                f"state {order.state.value}."
            )

        previous_state = order.state
        ts = self._timestamp(timestamp)
        _text(reason, "reason")
        order = replace(order, state=OrderState.CANCELLED, updated_at=ts)
        self._orders[order_id] = order

        note = reason or (
            f"Cancelled remaining {order.remaining_quantity} shares"
            if order.filled_quantity > 0
            else "Cancelled before execution"
        )
        self._append_audit(
            order=order,
            event_type="ORDER_CANCELLED",
            previous_state=previous_state,
            new_state=OrderState.CANCELLED,
            timestamp=ts,
            note=note,
        )
        return order

    def get_blotter(
        self,
        *,
        state: str | OrderState | None = None,
        symbol: str | None = None,
    ) -> list[dict[str, object]]:
        """Return blotter rows optionally filtered by state and/or symbol."""
        state_filter = OrderState.parse(state) if state is not None else None
        symbol_filter = _validate_symbol(symbol) if symbol is not None else None

        rows: list[dict[str, object]] = []
        for order in self._orders.values():
            if state_filter is not None and order.state is not state_filter:
                continue
            if symbol_filter is not None and order.symbol != symbol_filter:
                continue
            rows.append(order.to_blotter_row())
        return rows

    def get_audit_log(self, *, order_id: str | None = None) -> list[AuditEntry]:
        """Return a shallow copy of immutable audit entries (optionally per order)."""
        if order_id is None:
            return list(self._audit_log)
        _text(order_id, "order_id")
        return [entry for entry in self._audit_log if entry.order_id == order_id]

    def format_blotter_table(self) -> str:
        """Format the current order blotter as a readable fixed-width table."""
        rows = self.get_blotter()
        if not rows:
            return "(blotter is empty)"

        header = (
            f"{'ORDER ID':<10} {'SYMBOL':<7} {'SIDE':<5} {'QTY':>6} "
            f"{'LIMIT':>9} {'FILLED':>7} {'REM':>6} {'AVG PX':>9} {'STATE':<17} {'UPDATED AT'}"
        )
        divider = "-" * len(header)
        lines = [header, divider]
        for row in rows:
            avg_px = f"{row['avg_fill_price']:.2f}" if row["avg_fill_price"] is not None else "-"
            lines.append(
                f"{row['order_id']:<10} {row['symbol']:<7} {row['side']:<5} "
                f"{int(row['quantity']):>6d} {row['limit_price']:>9.2f} "
                f"{int(row['filled_quantity']):>7d} {int(row['remaining_quantity']):>6d} "
                f"{avg_px:>9} {row['state']:<17} {row['updated_at']}"
            )
        return "\n".join(lines)

    def format_audit_table(self) -> str:
        """Format the append-only audit log as a readable fixed-width table."""
        entries = self.get_audit_log()
        if not entries:
            return "(audit log is empty)"

        header = (
            f"{'SEQ':>4} {'TIMESTAMP':<20} {'ORDER ID':<9} {'EVENT':<23} "
            f"{'TRANSITION':<37} {'FILL':>11} {'NOTE'}"
        )
        divider = "-" * len(header)
        lines = [header, divider]
        for entry in entries:
            prev = entry.previous_state if entry.previous_state is not None else "NONE"
            transition = f"{prev} -> {entry.new_state}"
            fill_str = (
                f"{entry.fill_quantity}@{entry.fill_price:.2f}"
                if entry.fill_quantity > 0 and entry.fill_price is not None
                else "-"
            )
            lines.append(
                f"{entry.seq_id:>4d} {entry.timestamp:<20} {entry.order_id:<9} "
                f"{entry.event_type:<23} {transition:<37} {fill_str:>11} {entry.note}"
            )
        return "\n".join(lines)

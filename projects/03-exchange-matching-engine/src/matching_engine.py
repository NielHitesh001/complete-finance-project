"""Project 3: Exchange Simulator and Matching Engine.

Implements an independent price-time priority (FIFO) limit order book from
scratch in Python, supporting LIMIT and MARKET orders, maker-price execution,
O(1) intrusive doubly-linked FIFO cancellations, multi-symbol routing, trade
report generation, and Level-2 order book snapshots.

Uses integer tick scaling internally (PRICE_SCALE = 10_000, i.e. $0.0001/tick)
to eliminate floating-point drift on price-level lookups.
"""

from __future__ import annotations

import bisect
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from typing import Callable, Iterator


PRICE_SCALE = 10_000
FLOAT_ROUND_TRIP_TOL = 1e-9


def price_to_ticks(price: float) -> int:
    """Convert a positive finite price to integer tick units ($0.0001/tick)."""
    if isinstance(price, bool):
        raise ValueError(f"price must be a finite positive number; got {price!r}.")
    try:
        numeric = float(price)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"price must be a finite positive number; got {price!r}."
        ) from exc
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"price must be a finite positive number; got {price!r}.")
    ticks = int(round(numeric * PRICE_SCALE))
    if ticks <= 0:
        raise ValueError(f"price {price!r} rounds to non-positive ticks.")
    if abs((ticks / PRICE_SCALE) - numeric) > FLOAT_ROUND_TRIP_TOL:
        raise ValueError(
            f"price {price!r} exceeds supported precision of 4 decimal places "
            f"(1 tick = ${1.0 / PRICE_SCALE:.4f})."
        )
    return ticks


def ticks_to_price(ticks: int) -> float:
    """Convert integer tick units back to a standard rounded float price."""
    return round(ticks / PRICE_SCALE, 4)


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer; got {value!r}.")
    return value


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"symbol must be a non-empty string; got {symbol!r}.")
    return symbol.strip().upper()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Side(str, Enum):
    """Order side."""

    BUY = "BUY"
    SELL = "SELL"

    @classmethod
    def parse(cls, value: str | Side) -> Side:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"side must be 'BUY' or 'SELL'; got {value!r}.")
        try:
            return cls(value.strip().upper())
        except ValueError as exc:
            raise ValueError(f"side must be 'BUY' or 'SELL'; got {value!r}.") from exc


class OrderType(str, Enum):
    """Supported exchange order types."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"

    @classmethod
    def parse(cls, value: str | OrderType) -> OrderType:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(f"order_type must be 'LIMIT' or 'MARKET'; got {value!r}.")
        try:
            return cls(value.strip().upper())
        except ValueError as exc:
            raise ValueError(
                f"order_type must be 'LIMIT' or 'MARKET'; got {value!r}."
            ) from exc


@dataclass
class BookOrder:
    """Intrusive doubly-linked node representing an order inside a PriceLevel."""

    order_id: str
    symbol: str
    side: Side
    order_type: OrderType
    price_ticks: int | None
    quantity: int
    remaining_quantity: int
    timestamp: str
    seq_num: int
    prev_order: BookOrder | None = field(default=None, repr=False, compare=False)
    next_order: BookOrder | None = field(default=None, repr=False, compare=False)


class PriceLevel:
    """FIFO queue of resting orders sharing the exact same integer tick price."""

    def __init__(self, price_ticks: int) -> None:
        self.price_ticks = price_ticks
        self.head: BookOrder | None = None
        self.tail: BookOrder | None = None
        self.total_quantity: int = 0
        self.order_count: int = 0

    def append(self, order: BookOrder) -> None:
        """Append a resting order at the back of the FIFO queue in O(1)."""
        order.prev_order = self.tail
        order.next_order = None
        if self.tail is not None:
            self.tail.next_order = order
        else:
            self.head = order
        self.tail = order
        self.total_quantity += order.remaining_quantity
        self.order_count += 1

    def remove(self, order: BookOrder) -> None:
        """Unlink an order from head, middle, or tail of the queue in O(1)."""
        prev_node = order.prev_order
        next_node = order.next_order
        if prev_node is not None:
            prev_node.next_order = next_node
        else:
            self.head = next_node
        if next_node is not None:
            next_node.prev_order = prev_node
        else:
            self.tail = prev_node
        order.prev_order = None
        order.next_order = None
        self.total_quantity -= order.remaining_quantity
        self.order_count -= 1

    def reduce_head_quantity(self, filled_qty: int) -> BookOrder | None:
        """Reduce head order quantity; unlink and return it if fully filled."""
        head = self.head
        if head is None:
            raise RuntimeError("Cannot fill from an empty PriceLevel.")
        if filled_qty <= 0 or filled_qty > head.remaining_quantity:
            raise ValueError(
                f"Invalid fill quantity {filled_qty} for head order with "
                f"remaining_quantity {head.remaining_quantity}."
            )
        head.remaining_quantity -= filled_qty
        self.total_quantity -= filled_qty
        if head.remaining_quantity == 0:
            self.remove(head)
            return head
        return None

    def iter_orders(self) -> Iterator[BookOrder]:
        """Iterate resting orders in strict FIFO arrival order (head to tail)."""
        current = self.head
        while current is not None:
            yield current
            current = current.next_order


@dataclass(frozen=True)
class Trade:
    """Immutable trade execution report emitted on every match."""

    trade_id: str
    timestamp: str
    symbol: str
    price: float
    quantity: int
    buy_order_id: str
    sell_order_id: str
    maker_order_id: str
    taker_order_id: str
    aggressor_side: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OrderSubmissionResult:
    """Summary returned when an order is processed by the matching engine."""

    order_id: str
    trades: tuple[Trade, ...]
    filled_quantity: int
    resting_quantity: int
    expired_quantity: int


class OrderBook:
    """Single-symbol price-time priority limit order book.

    Maintains:
    - ``_bid_prices`` sorted ascending so ``_bid_prices[-1]`` is the best bid.
    - ``_ask_neg_prices`` storing ``-price_ticks`` sorted ascending so
      ``-_ask_neg_prices[-1]`` is the best ask.
    - ``_orders_by_id`` for O(1) lookup and cancellation of any resting order.
    """

    def __init__(self, symbol: str) -> None:
        self.symbol = _validate_symbol(symbol)
        self._bids: dict[int, PriceLevel] = {}
        self._bid_prices: list[int] = []
        self._asks: dict[int, PriceLevel] = {}
        self._ask_neg_prices: list[int] = []
        self._orders_by_id: dict[str, BookOrder] = {}

    @property
    def best_bid_ticks(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask_ticks(self) -> int | None:
        return -self._ask_neg_prices[-1] if self._ask_neg_prices else None

    @property
    def best_bid(self) -> float | None:
        t = self.best_bid_ticks
        return ticks_to_price(t) if t is not None else None

    @property
    def best_ask(self) -> float | None:
        t = self.best_ask_ticks
        return ticks_to_price(t) if t is not None else None

    @property
    def spread(self) -> float | None:
        b = self.best_bid_ticks
        a = self.best_ask_ticks
        if b is None or a is None:
            return None
        return ticks_to_price(a - b)

    @property
    def mid_price(self) -> float | None:
        b = self.best_bid_ticks
        a = self.best_ask_ticks
        if b is None or a is None:
            return None
        return round((a + b) / (2.0 * PRICE_SCALE), 4)

    def _remove_empty_level(self, side: Side, price_ticks: int) -> None:
        if side is Side.BUY:
            del self._bids[price_ticks]
            if self._bid_prices and self._bid_prices[-1] == price_ticks:
                self._bid_prices.pop()
            else:
                idx = bisect.bisect_left(self._bid_prices, price_ticks)
                self._bid_prices.pop(idx)
        else:
            del self._asks[price_ticks]
            neg_ticks = -price_ticks
            if self._ask_neg_prices and self._ask_neg_prices[-1] == neg_ticks:
                self._ask_neg_prices.pop()
            else:
                idx = bisect.bisect_left(self._ask_neg_prices, neg_ticks)
                self._ask_neg_prices.pop(idx)

    def _rest_order(self, order: BookOrder) -> None:
        assert order.price_ticks is not None
        price_ticks = order.price_ticks
        if order.side is Side.BUY:
            level = self._bids.get(price_ticks)
            if level is None:
                level = PriceLevel(price_ticks)
                self._bids[price_ticks] = level
                bisect.insort(self._bid_prices, price_ticks)
        else:
            level = self._asks.get(price_ticks)
            if level is None:
                level = PriceLevel(price_ticks)
                self._asks[price_ticks] = level
                bisect.insort(self._ask_neg_prices, -price_ticks)
        level.append(order)
        self._orders_by_id[order.order_id] = order

    def process_order(
        self,
        order: BookOrder,
        trade_id_allocator: Callable[[], str],
    ) -> OrderSubmissionResult:
        """Match an incoming order against the opposite book side, then rest or expire."""
        trades: list[Trade] = []
        filled_total = 0

        if order.side is Side.BUY:
            while order.remaining_quantity > 0 and self._ask_neg_prices:
                best_ask = -self._ask_neg_prices[-1]
                if order.order_type is OrderType.LIMIT and (
                    order.price_ticks is None or best_ask > order.price_ticks
                ):
                    break
                level = self._asks[best_ask]
                while order.remaining_quantity > 0 and level.head is not None:
                    maker = level.head
                    fill_qty = min(order.remaining_quantity, maker.remaining_quantity)
                    order.remaining_quantity -= fill_qty
                    filled_total += fill_qty
                    removed = level.reduce_head_quantity(fill_qty)
                    if removed is not None:
                        del self._orders_by_id[removed.order_id]
                    trades.append(
                        Trade(
                            trade_id=trade_id_allocator(),
                            timestamp=order.timestamp,
                            symbol=self.symbol,
                            price=ticks_to_price(best_ask),
                            quantity=fill_qty,
                            buy_order_id=order.order_id,
                            sell_order_id=maker.order_id,
                            maker_order_id=maker.order_id,
                            taker_order_id=order.order_id,
                            aggressor_side=Side.BUY.value,
                        )
                    )
                if level.order_count == 0:
                    self._remove_empty_level(Side.SELL, best_ask)
        else:
            while order.remaining_quantity > 0 and self._bid_prices:
                best_bid = self._bid_prices[-1]
                if order.order_type is OrderType.LIMIT and (
                    order.price_ticks is None or best_bid < order.price_ticks
                ):
                    break
                level = self._bids[best_bid]
                while order.remaining_quantity > 0 and level.head is not None:
                    maker = level.head
                    fill_qty = min(order.remaining_quantity, maker.remaining_quantity)
                    order.remaining_quantity -= fill_qty
                    filled_total += fill_qty
                    removed = level.reduce_head_quantity(fill_qty)
                    if removed is not None:
                        del self._orders_by_id[removed.order_id]
                    trades.append(
                        Trade(
                            trade_id=trade_id_allocator(),
                            timestamp=order.timestamp,
                            symbol=self.symbol,
                            price=ticks_to_price(best_bid),
                            quantity=fill_qty,
                            buy_order_id=maker.order_id,
                            sell_order_id=order.order_id,
                            maker_order_id=maker.order_id,
                            taker_order_id=order.order_id,
                            aggressor_side=Side.SELL.value,
                        )
                    )
                if level.order_count == 0:
                    self._remove_empty_level(Side.BUY, best_bid)

        resting_qty = 0
        expired_qty = 0
        if order.remaining_quantity > 0:
            if order.order_type is OrderType.LIMIT:
                self._rest_order(order)
                resting_qty = order.remaining_quantity
            else:
                # Market orders never rest on the order book.
                expired_qty = order.remaining_quantity
                order.remaining_quantity = 0

        return OrderSubmissionResult(
            order_id=order.order_id,
            trades=tuple(trades),
            filled_quantity=filled_total,
            resting_quantity=resting_qty,
            expired_quantity=expired_qty,
        )

    def cancel_order(self, order_id: str) -> BookOrder:
        """Remove a resting order from the book in O(1) queue unlink time."""
        order = self._orders_by_id.pop(order_id, None)
        if order is None:
            raise KeyError(
                f"Order {order_id!r} is not currently resting on the {self.symbol} book."
            )
        assert order.price_ticks is not None
        levels = self._bids if order.side is Side.BUY else self._asks
        level = levels[order.price_ticks]
        level.remove(order)
        if level.order_count == 0:
            self._remove_empty_level(order.side, order.price_ticks)
        return order

    def get_resting_order(self, order_id: str) -> BookOrder | None:
        return self._orders_by_id.get(order_id)

    def get_depth_rows(self, max_levels: int | None = None) -> list[dict[str, object]]:
        """Return Level-2 book depth ordered high ask -> best ask, best bid -> low bid."""
        rows: list[dict[str, object]] = []

        ask_ticks_best_first = [-neg for neg in reversed(self._ask_neg_prices)]
        if max_levels is not None:
            ask_ticks_best_first = ask_ticks_best_first[:max_levels]
        # Display asks from highest price down to best ask (level 1).
        for level_num, price_ticks in reversed(list(enumerate(ask_ticks_best_first, start=1))):
            lvl = self._asks[price_ticks]
            queue = " | ".join(
                f"{o.order_id}({o.remaining_quantity})" for o in lvl.iter_orders()
            )
            rows.append(
                {
                    "symbol": self.symbol,
                    "side": Side.SELL.value,
                    "level": level_num,
                    "price": ticks_to_price(price_ticks),
                    "total_quantity": lvl.total_quantity,
                    "order_count": lvl.order_count,
                    "resting_orders": queue,
                }
            )

        bid_ticks_best_first = list(reversed(self._bid_prices))
        if max_levels is not None:
            bid_ticks_best_first = bid_ticks_best_first[:max_levels]
        for level_num, price_ticks in enumerate(bid_ticks_best_first, start=1):
            lvl = self._bids[price_ticks]
            queue = " | ".join(
                f"{o.order_id}({o.remaining_quantity})" for o in lvl.iter_orders()
            )
            rows.append(
                {
                    "symbol": self.symbol,
                    "side": Side.BUY.value,
                    "level": level_num,
                    "price": ticks_to_price(price_ticks),
                    "total_quantity": lvl.total_quantity,
                    "order_count": lvl.order_count,
                    "resting_orders": queue,
                }
            )

        return rows

    def format_book_view(self, max_levels: int = 10) -> str:
        """Render a clean Level-2 ladder view of the order book."""
        rows = self.get_depth_rows(max_levels=max_levels)
        ask_rows = [r for r in rows if r["side"] == Side.SELL.value]
        bid_rows = [r for r in rows if r["side"] == Side.BUY.value]

        header = f"{'SIDE':<6} {'LVL':>3} {'PRICE':>10} {'QTY':>7} {'ORD':>4}  {'FIFO QUEUE (head -> tail)'}"
        divider = "-" * max(len(header), 68)
        lines = [f"ORDER BOOK — {self.symbol}", header, divider]

        if ask_rows:
            for r in ask_rows:
                lines.append(
                    f"{'ASK':<6} {int(r['level']):>3d} {float(r['price']):>10.2f} "
                    f"{int(r['total_quantity']):>7d} {int(r['order_count']):>4d}  {r['resting_orders']}"
                )
        else:
            lines.append("  (no resting asks)")

        spread_str = f"${self.spread:.2f}" if self.spread is not None else "-"
        mid_str = f"${self.mid_price:.2f}" if self.mid_price is not None else "-"
        lines.append(f"{'--- SPREAD: ' + spread_str + '  |  MID: ' + mid_str + ' ---':^68}")

        if bid_rows:
            for r in bid_rows:
                lines.append(
                    f"{'BID':<6} {int(r['level']):>3d} {float(r['price']):>10.2f} "
                    f"{int(r['total_quantity']):>7d} {int(r['order_count']):>4d}  {r['resting_orders']}"
                )
        else:
            lines.append("  (no resting bids)")

        return "\n".join(lines)


class ExchangeSimulator:
    """Multi-symbol exchange simulator routing orders to per-symbol OrderBooks."""

    def __init__(self) -> None:
        self._books: dict[str, OrderBook] = {}
        self._trades: list[Trade] = []
        self._seen_order_ids: set[str] = set()
        self._next_order_num: int = 1
        self._next_trade_num: int = 1
        self._next_seq_num: int = 1

    def _allocate_order_id(self, requested_id: str | None) -> str:
        if requested_id is None:
            while True:
                candidate = f"ORD-{self._next_order_num:04d}"
                self._next_order_num += 1
                if candidate not in self._seen_order_ids:
                    return candidate
        if not isinstance(requested_id, str) or not requested_id.strip():
            raise ValueError(f"order_id must be a non-empty string; got {requested_id!r}.")
        cleaned = requested_id.strip()
        if cleaned in self._seen_order_ids:
            raise ValueError(f"Duplicate order_id: {cleaned!r}.")
        return cleaned

    def _allocate_trade_id(self) -> str:
        trade_id = f"TRD-{self._next_trade_num:04d}"
        self._next_trade_num += 1
        return trade_id

    def get_book(self, symbol: str) -> OrderBook:
        norm_symbol = _validate_symbol(symbol)
        book = self._books.get(norm_symbol)
        if book is None:
            book = OrderBook(norm_symbol)
            self._books[norm_symbol] = book
        return book

    def submit_order(
        self,
        side: str | Side,
        order_type: str | OrderType,
        symbol: str,
        quantity: int,
        price: float | None = None,
        *,
        order_id: str | None = None,
        timestamp: str | None = None,
    ) -> OrderSubmissionResult:
        """Validate and process an incoming LIMIT or MARKET order."""
        parsed_side = Side.parse(side)
        parsed_type = OrderType.parse(order_type)
        norm_symbol = _validate_symbol(symbol)
        valid_qty = _validate_positive_int(quantity, "quantity")

        if parsed_type is OrderType.LIMIT:
            if price is None:
                raise ValueError("LIMIT orders must specify a positive price.")
            price_ticks: int | None = price_to_ticks(price)
        else:
            if price is not None:
                raise ValueError(
                    f"MARKET orders must not specify a limit price; got {price!r}."
                )
            price_ticks = None

        allocated_id = self._allocate_order_id(order_id)
        ts = timestamp if timestamp is not None else _utc_now_iso()

        order = BookOrder(
            order_id=allocated_id,
            symbol=norm_symbol,
            side=parsed_side,
            order_type=parsed_type,
            price_ticks=price_ticks,
            quantity=valid_qty,
            remaining_quantity=valid_qty,
            timestamp=ts,
            seq_num=self._next_seq_num,
        )
        self._seen_order_ids.add(allocated_id)
        self._next_seq_num += 1

        book = self.get_book(norm_symbol)
        result = book.process_order(order, self._allocate_trade_id)
        if result.trades:
            self._trades.extend(result.trades)
        return result

    def cancel_order(self, symbol: str, order_id: str) -> BookOrder:
        """Cancel a resting order on ``symbol``."""
        book = self.get_book(symbol)
        return book.cancel_order(order_id)

    def get_trade_log(self, symbol: str | None = None) -> list[Trade]:
        if symbol is None:
            return list(self._trades)
        norm_symbol = _validate_symbol(symbol)
        return [t for t in self._trades if t.symbol == norm_symbol]

    def get_order_book_rows(
        self,
        symbol: str | None = None,
        max_levels: int | None = None,
    ) -> list[dict[str, object]]:
        if symbol is not None:
            return self.get_book(symbol).get_depth_rows(max_levels=max_levels)
        rows: list[dict[str, object]] = []
        for sym in sorted(self._books):
            rows.extend(self._books[sym].get_depth_rows(max_levels=max_levels))
        return rows

    def format_trade_log(self) -> str:
        if not self._trades:
            return "(no trades executed)"
        header = (
            f"{'TRADE ID':<9} {'TIMESTAMP':<20} {'SYM':<6} {'PRICE':>9} "
            f"{'QTY':>6} {'BUY ORD':<9} {'SELL ORD':<9} {'MAKER':<9} {'TAKER':<9} {'AGG'}"
        )
        divider = "-" * len(header)
        lines = [header, divider]
        for t in self._trades:
            lines.append(
                f"{t.trade_id:<9} {t.timestamp:<20} {t.symbol:<6} {t.price:>9.2f} "
                f"{t.quantity:>6d} {t.buy_order_id:<9} {t.sell_order_id:<9} "
                f"{t.maker_order_id:<9} {t.taker_order_id:<9} {t.aggressor_side}"
            )
        return "\n".join(lines)

    def format_all_books(self, max_levels: int = 10) -> str:
        if not self._books:
            return "(no active order books)"
        return "\n\n".join(
            self._books[sym].format_book_view(max_levels=max_levels)
            for sym in sorted(self._books)
        )

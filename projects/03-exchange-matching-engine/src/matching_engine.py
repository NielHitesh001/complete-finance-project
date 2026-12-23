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
from decimal import Decimal, InvalidOperation
from enum import Enum
import logging
from typing import Callable, Iterator


PRICE_SCALE = 10_000
Price = int | Decimal | str


def price_to_ticks(price: Price) -> int:
    """Convert an exact dollar price to ticks without rounding or context loss."""
    if isinstance(price, bool) or not isinstance(price, (int, str, Decimal)):
        raise ValueError("price must be integer dollars, Decimal or decimal text.")
    try:
        value = Decimal(price)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal price.") from exc
    if not value.is_finite() or value <= 0:
        raise ValueError("price must be finite and positive.")
    if value.adjusted() > 1000:
        raise ValueError("price exceeds the supported size.")
    if value.adjusted() < -4:
        raise ValueError("price exceeds supported precision of 4 decimal places.")
    numerator, denominator = value.as_integer_ratio()
    ticks, remainder = divmod(numerator * PRICE_SCALE, denominator)
    if remainder:
        raise ValueError("price exceeds supported precision of 4 decimal places.")
    return ticks


def ticks_to_price(ticks: int) -> Decimal:
    """Use exact integer division, including when Decimal precision is low."""
    whole, fraction = divmod(_validate_positive_int(ticks, "ticks"), PRICE_SCALE)
    digits = f"{fraction:04d}".rstrip("0") or "0"
    return Decimal(f"{whole}.{digits}")


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer; got {value!r}.")
    return value


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"symbol must be a non-empty string; got {symbol!r}.")
    return symbol.strip().upper()


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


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
            raise ValueError(f"order_type must be 'LIMIT' or 'MARKET'; got {value!r}.") from exc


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
    participant_id: str | None = None
    _level: PriceLevel | None = field(default=None, init=False, repr=False, compare=False)
    prev_order: BookOrder | None = field(default=None, repr=False, compare=False)
    next_order: BookOrder | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.order_id = _text(self.order_id, "order_id")
        self.symbol = _validate_symbol(self.symbol)
        self.side = Side.parse(self.side)
        self.order_type = OrderType.parse(self.order_type)
        self.timestamp = _text(self.timestamp, "timestamp")
        if self.participant_id is not None:
            self.participant_id = _text(self.participant_id, "participant_id")
        _validate_positive_int(self.seq_num, "seq_num")
        _validate_positive_int(self.quantity, "quantity")
        _validate_positive_int(self.remaining_quantity, "remaining_quantity")
        if self.remaining_quantity > self.quantity:
            raise ValueError("remaining_quantity exceeds quantity.")
        if self.order_type is OrderType.LIMIT:
            _validate_positive_int(self.price_ticks, "price_ticks")
        elif self.price_ticks is not None:
            raise ValueError("MARKET orders cannot have price_ticks.")


class PriceLevel:
    """FIFO queue of resting orders sharing the exact same integer tick price."""

    def __init__(self, price_ticks: int) -> None:
        self.price_ticks = _validate_positive_int(price_ticks, "price_ticks")
        self.head: BookOrder | None = None
        self.tail: BookOrder | None = None
        self.total_quantity: int = 0
        self.order_count: int = 0

    def append(self, order: BookOrder) -> None:
        """Append a resting order at the back of the FIFO queue in O(1)."""
        if (
            not isinstance(order, BookOrder)
            or order._level is not None
            or order.price_ticks != self.price_ticks
        ):
            raise ValueError("Expected an unlinked limit order at this price.")
        _validate_positive_int(order.remaining_quantity, "remaining_quantity")
        if self.tail and (
            self.tail.side != order.side
            or self.tail.symbol != order.symbol
            or self.tail.seq_num >= order.seq_num
        ):
            raise ValueError("Orders must share symbol and side and arrive in sequence.")
        order._level = self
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
        if not isinstance(order, BookOrder) or order._level is not self:
            raise ValueError("Order does not belong to this level.")
        order._level = None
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
        _validate_positive_int(filled_qty, "filled_qty")
        if filled_qty > head.remaining_quantity:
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
    price: Decimal
    quantity: int
    buy_order_id: str
    sell_order_id: str
    maker_order_id: str
    taker_order_id: str
    aggressor_side: str

    def __post_init__(self) -> None:
        if not isinstance(self.price, Decimal):
            raise ValueError("Trade price must be Decimal.")
        price_to_ticks(self.price)
        _validate_positive_int(self.quantity, "quantity")
        _text(self.trade_id, "trade_id")
        _text(self.timestamp, "timestamp")
        _validate_symbol(self.symbol)
        buy = _text(self.buy_order_id, "buy_order_id")
        sell = _text(self.sell_order_id, "sell_order_id")
        expected = (sell, buy) if Side.parse(self.aggressor_side) is Side.BUY else (buy, sell)
        if buy == sell or (self.maker_order_id, self.taker_order_id) != expected:
            raise ValueError("Trade order IDs do not agree with aggressor side.")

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
        self._last_seq = 0

    @property
    def best_bid_ticks(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask_ticks(self) -> int | None:
        return -self._ask_neg_prices[-1] if self._ask_neg_prices else None

    @property
    def best_bid(self) -> Decimal | None:
        t = self.best_bid_ticks
        return ticks_to_price(t) if t is not None else None

    @property
    def best_ask(self) -> Decimal | None:
        t = self.best_ask_ticks
        return ticks_to_price(t) if t is not None else None

    @property
    def spread(self) -> Decimal | None:
        b = self.best_bid_ticks
        a = self.best_ask_ticks
        if b is None or a is None:
            return None
        return ticks_to_price(a - b)

    @property
    def mid_price(self) -> Decimal | None:
        b = self.best_bid_ticks
        a = self.best_ask_ticks
        if b is None or a is None:
            return None
        # Half-ticks are valid midpoints even though they cannot trade.
        whole, fraction = divmod((a + b) * 5, 100_000)
        return Decimal(f"{whole}.{fraction:05d}")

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
        if not isinstance(order, BookOrder) or not callable(trade_id_allocator):
            raise ValueError("Expected a BookOrder and a trade ID allocator.")
        if (
            order.symbol != self.symbol
            or order._level is not None
            or order.order_id in self._orders_by_id
        ):
            raise ValueError("Expected a new order for this symbol.")
        if order.seq_num <= self._last_seq or order.remaining_quantity != order.quantity:
            raise ValueError("Expected a fresh order in increasing sequence.")
        trades: list[Trade] = []
        filled_total = 0
        buying = order.side is Side.BUY
        opposite = self._asks if buying else self._bids
        prevented = False
        while order.remaining_quantity:
            best = self.best_ask_ticks if buying else self.best_bid_ticks
            if best is None:
                break
            if order.price_ticks is not None and (
                best > order.price_ticks if buying else best < order.price_ticks
            ):
                break
            level = opposite[best]
            maker = level.head
            if maker is None:
                raise RuntimeError("Best price level has no resting orders.")
            if order.participant_id is not None and order.participant_id == maker.participant_id:
                prevented = True
                logging.warning(
                    "Self-cross prevented for %s against %s, expiring %d lots",
                    order.order_id,
                    maker.order_id,
                    order.remaining_quantity,
                )
                break

            fill_qty = min(order.remaining_quantity, maker.remaining_quantity)
            trade = Trade(
                trade_id=_text(trade_id_allocator(), "trade_id"),
                timestamp=order.timestamp,
                symbol=self.symbol,
                price=ticks_to_price(best),
                quantity=fill_qty,
                buy_order_id=order.order_id if buying else maker.order_id,
                sell_order_id=maker.order_id if buying else order.order_id,
                maker_order_id=maker.order_id,
                taker_order_id=order.order_id,
                aggressor_side=order.side.value,
            )
            self._last_seq = order.seq_num
            order.remaining_quantity -= fill_qty
            filled_total += fill_qty
            if level.reduce_head_quantity(fill_qty) is not None:
                del self._orders_by_id[maker.order_id]
            if level.order_count == 0:
                self._remove_empty_level(maker.side, best)
            trades.append(trade)

        resting_qty = 0
        expired_qty = 0
        if order.remaining_quantity > 0:
            if order.order_type is OrderType.LIMIT and not prevented:
                self._rest_order(order)
                resting_qty = order.remaining_quantity
            else:
                # Market and self-cross remainders never rest.
                expired_qty = order.remaining_quantity
                order.remaining_quantity = 0

        self._last_seq = order.seq_num
        return OrderSubmissionResult(
            order_id=order.order_id,
            trades=tuple(trades),
            filled_quantity=filled_total,
            resting_quantity=resting_qty,
            expired_quantity=expired_qty,
        )

    def cancel_order(self, order_id: str) -> BookOrder:
        """Remove a resting order from the book in O(1) queue unlink time."""
        order = self._orders_by_id.pop(_text(order_id, "order_id"), None)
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
        return self._orders_by_id.get(_text(order_id, "order_id"))

    def get_depth_rows(self, max_levels: int | None = None) -> list[dict[str, object]]:
        """Return Level-2 book depth ordered high ask -> best ask, best bid -> low bid."""
        if max_levels is not None:
            _validate_positive_int(max_levels, "max_levels")
        rows: list[dict[str, object]] = []

        ask_ticks_best_first = [-neg for neg in reversed(self._ask_neg_prices)]
        if max_levels is not None:
            ask_ticks_best_first = ask_ticks_best_first[:max_levels]
        # Display asks from highest price down to best ask (level 1).
        for level_num, price_ticks in reversed(list(enumerate(ask_ticks_best_first, start=1))):
            lvl = self._asks[price_ticks]
            queue = " | ".join(f"{o.order_id}({o.remaining_quantity})" for o in lvl.iter_orders())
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
            queue = " | ".join(f"{o.order_id}({o.remaining_quantity})" for o in lvl.iter_orders())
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
                    f"{'ASK':<6} {int(r['level']):>3d} {r['price']:>10.4f} "
                    f"{int(r['total_quantity']):>7d} {int(r['order_count']):>4d}  {r['resting_orders']}"
                )
        else:
            lines.append("  (no resting asks)")

        spread_str = f"${self.spread:.4f}" if self.spread is not None else "-"
        mid_str = f"${self.mid_price:.5f}" if self.mid_price is not None else "-"
        lines.append(f"{'--- SPREAD: ' + spread_str + '  |  MID: ' + mid_str + ' ---':^68}")

        if bid_rows:
            for r in bid_rows:
                lines.append(
                    f"{'BID':<6} {int(r['level']):>3d} {r['price']:>10.4f} "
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
        price: Price | None = None,
        *,
        order_id: str | None = None,
        timestamp: str | None = None,
        participant_id: str | None = None,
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
                raise ValueError(f"MARKET orders must not specify a limit price; got {price!r}.")
            price_ticks = None

        ts = (
            _text(timestamp, "timestamp")
            if timestamp is not None
            else f"SEQ-{self._next_seq_num:04d}"
        )
        if participant_id is not None:
            participant_id = _text(participant_id, "participant_id")
        allocated_id = self._allocate_order_id(order_id)

        order = BookOrder(
            order_id=allocated_id,
            symbol=norm_symbol,
            side=parsed_side,
            order_type=parsed_type,
            price_ticks=price_ticks,
            quantity=valid_qty,
            remaining_quantity=valid_qty,
            timestamp=ts,
            participant_id=participant_id,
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
        symbol = _validate_symbol(symbol)
        order_id = _text(order_id, "order_id")
        if symbol not in self._books:
            raise KeyError(f"Order {order_id!r} is not currently resting on the {symbol} book.")
        return self._books[symbol].cancel_order(order_id)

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
        if max_levels is not None:
            _validate_positive_int(max_levels, "max_levels")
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
                f"{t.trade_id:<9} {t.timestamp:<20} {t.symbol:<6} {t.price:>9.4f} "
                f"{t.quantity:>6d} {t.buy_order_id:<9} {t.sell_order_id:<9} "
                f"{t.maker_order_id:<9} {t.taker_order_id:<9} {t.aggressor_side}"
            )
        return "\n".join(lines)

    def format_all_books(self, max_levels: int = 10) -> str:
        _validate_positive_int(max_levels, "max_levels")
        if not self._books:
            return "(no active order books)"
        return "\n\n".join(
            self._books[sym].format_book_view(max_levels=max_levels) for sym in sorted(self._books)
        )

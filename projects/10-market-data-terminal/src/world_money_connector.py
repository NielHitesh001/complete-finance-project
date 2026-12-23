"""Read-only connector to the existing World Money Terminal workspace.

Safely reads cached JSON exports and JS seed datasets from
``/Volumes/Niel/World_money_updates`` (never modifying the source repo and
never reading ``.env*`` files or executing external JavaScript). Falls back
cleanly to ``data/world_money_fallback.json`` if the workspace is unavailable.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any


DEFAULT_WORLD_MONEY_PATH = Path("/Volumes/Niel/World_money_updates")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FALLBACK_PATH = PROJECT_ROOT / "data" / "world_money_fallback.json"


@dataclass(frozen=True)
class WorldMoneySnapshot:
    """Normalized read-only snapshot from World Money Terminal."""

    connection_mode: str
    source_path: str
    provenance_notice: str
    graph_summary: dict[str, object]
    fx_rates: dict[str, float]
    policy_rates: dict[str, dict[str, object]]
    central_banks: list[dict[str, object]]
    payment_rails: list[dict[str, object]]
    news_items: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _strip_js_comments_outside_strings(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    in_string: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_string is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_string = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _js_literal_to_json(raw_array: str) -> str:
    """Convert a JS object/array literal (bare keys, trailing commas) into strict JSON."""
    cleaned = _strip_js_comments_outside_strings(raw_array)
    tokens: list[str] = []
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if cleaned[i] == "\\":
                    i += 2
                    continue
                if cleaned[i] == '"':
                    i += 1
                    break
                i += 1
            tokens.append(cleaned[start:i])
            continue
        if ch == "'":
            # Convert single-quoted string to valid JSON double-quoted string.
            buf = ['"']
            i += 1
            while i < n:
                c = cleaned[i]
                if c == "\\" and i + 1 < n:
                    nxt = cleaned[i + 1]
                    buf.append("'" if nxt == "'" else "\\" + nxt)
                    i += 2
                    continue
                if c == '"':
                    buf.append('\\"')
                    i += 1
                    continue
                if c == "'":
                    buf.append('"')
                    i += 1
                    break
                buf.append(c)
                i += 1
            tokens.append("".join(buf))
            continue
        tokens.append(ch)
        i += 1

    # Reassemble and quote bare keys only in non-string segments.
    result_parts: list[str] = []
    key_pattern = re.compile(r"([\{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:")
    buf_non_str: list[str] = []

    def flush_non_str() -> None:
        if not buf_non_str:
            return
        chunk = "".join(buf_non_str)
        chunk = key_pattern.sub(r'\1"\2":', chunk)
        result_parts.append(chunk)
        buf_non_str.clear()

    for tok in tokens:
        if len(tok) >= 2 and tok[0] == '"' and tok[-1] == '"':
            flush_non_str()
            result_parts.append(tok)
        else:
            buf_non_str.append(tok)
    flush_non_str()

    json_candidate = "".join(result_parts)
    # Remove trailing commas outside strings.
    final_chars: list[str] = []
    in_str = False
    j = 0
    m = len(json_candidate)
    while j < m:
        c = json_candidate[j]
        if in_str:
            final_chars.append(c)
            if c == "\\" and j + 1 < m:
                final_chars.append(json_candidate[j + 1])
                j += 2
                continue
            if c == '"':
                in_str = False
            j += 1
            continue
        if c == '"':
            in_str = True
            final_chars.append(c)
            j += 1
            continue
        if c == ",":
            k = j + 1
            while k < m and json_candidate[k] in " \t\r\n":
                k += 1
            if k < m and json_candidate[k] in "}]":
                j += 1
                continue
        final_chars.append(c)
        j += 1
    return "".join(final_chars)


def parse_js_exported_array(js_text: str, export_name: str) -> list[dict[str, Any]]:
    """Extract and safely parse ``export const <export_name> = [...]`` without eval."""
    if (
        not isinstance(js_text, str)
        or not isinstance(export_name, str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", export_name)
    ):
        raise ValueError("Expected JavaScript source and a valid export name.")
    js_text = _strip_js_comments_outside_strings(js_text)
    pattern = re.compile(rf"export\s+const\s+{re.escape(export_name)}\s*=\s*\[")
    match = pattern.search(js_text)
    if match is None:
        raise ValueError(f"Exported array {export_name!r} not found in JS source.")

    start_idx = match.end() - 1
    depth = 0
    in_string: str | None = None
    i = start_idx
    n = len(js_text)
    end_idx: int | None = None
    while i < n:
        ch = js_text[i]
        if in_string is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_string = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                end_idx = i + 1
                break
        i += 1

    if end_idx is None:
        raise ValueError(f"Unclosed array literal for export {export_name!r}.")

    raw_array = js_text[start_idx:end_idx]
    json_str = _js_literal_to_json(raw_array)
    parsed = json.loads(json_str)
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise ValueError(f"Parsed export {export_name!r} is not a list.")
    return parsed


def _load_from_workspace(root: Path) -> WorldMoneySnapshot:
    graph_path = root / "FinanceVault" / "_system" / "exports" / "world-money-graph.v1.json"
    fx_path = root / "FinanceVault" / "_system" / "cache" / "fx_rates.json"
    policy_path = root / "FinanceVault" / "_system" / "cache" / "policy_rates.json"
    news_path = root / "src" / "services" / "newsService.js"
    banks_path = root / "data" / "centralBanksData.js"
    rails_path = root / "data" / "paymentRailsData.js"

    for path in (graph_path, fx_path, policy_path, news_path, banks_path, rails_path):
        if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or external World Money source {path.name}.")
    graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = graph_data.get("nodes", [])
    links = graph_data.get("links", [])
    counts = Counter(node.get("type", "unknown") for node in nodes)
    graph_summary: dict[str, object] = {
        "generated_at": str(graph_data.get("generated_at", "unknown")),
        "total_nodes": len(nodes),
        "total_links": len(links),
        "countries": int(counts.get("country", 0)),
        "central_banks": int(counts.get("central-bank", 0)),
        "currencies": int(counts.get("currency", 0)),
        "payment_rails": int(counts.get("payment-rail", 0)),
    }

    fx_raw = json.loads(fx_path.read_text(encoding="utf-8"))
    fx_rates: dict[str, float] = {
        str(code): float(rate) for code, rate in fx_raw.get("rates", {}).items()
    }

    policy_raw = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_rates: dict[str, dict[str, object]] = dict(policy_raw.get("rates", {}))

    central_banks = parse_js_exported_array(
        banks_path.read_text(encoding="utf-8"), "CENTRAL_BANKS_DATA"
    )
    payment_rails = parse_js_exported_array(
        rails_path.read_text(encoding="utf-8"), "PAYMENT_RAILS_DATA"
    )
    raw_news = parse_js_exported_array(news_path.read_text(encoding="utf-8"), "INITIAL_NEWS_ITEMS")
    news_items: list[dict[str, object]] = []
    for item in raw_news:
        enriched = dict(item)
        enriched["feed_source"] = "World Money Terminal (seed feed)"
        news_items.append(enriched)

    return WorldMoneySnapshot(
        connection_mode="WORLD_MONEY_CONNECTED",
        source_path=str(root),
        provenance_notice=(
            "World Money Terminal connected (read-only cached/seed snapshot) + "
            "Synthetic OHLCV market feed — not live broker execution data."
        ),
        graph_summary=graph_summary,
        fx_rates=fx_rates,
        policy_rates=policy_rates,
        central_banks=central_banks,
        payment_rails=payment_rails,
        news_items=news_items,
    )


def _load_from_fallback(fallback_path: Path) -> WorldMoneySnapshot:
    payload = json.loads(fallback_path.read_text(encoding="utf-8"))
    return WorldMoneySnapshot(
        connection_mode="FALLBACK_SNAPSHOT",
        source_path=str(fallback_path),
        provenance_notice=(
            "World Money Terminal path unavailable — using embedded fallback snapshot + "
            "Synthetic OHLCV market feed."
        ),
        graph_summary=dict(payload["graph_summary"]),
        fx_rates={str(k): float(v) for k, v in payload["fx_rates"].items()},
        policy_rates=dict(payload["policy_rates"]),
        central_banks=list(payload["central_banks"]),
        payment_rails=list(payload["payment_rails"]),
        news_items=list(payload["news_items"]),
    )


def _validate_snapshot(snapshot):
    for key in (
        "total_nodes",
        "total_links",
        "countries",
        "central_banks",
        "currencies",
        "payment_rails",
    ):
        count = snapshot.graph_summary.get(key)
        if type(count) is not int or count < 0:
            raise ValueError(f"Invalid World Money graph count {key}.")
    if not snapshot.fx_rates or any(
        not math.isfinite(value) or value <= 0 for value in snapshot.fx_rates.values()
    ):
        raise ValueError("World Money FX rates must be finite and positive.")
    for rows in (snapshot.news_items, snapshot.central_banks, snapshot.payment_rails):
        if any(not isinstance(item, dict) for item in rows):
            raise ValueError("Invalid World Money snapshot item.")
    json.dumps(snapshot.to_dict(), allow_nan=False)
    return snapshot


def load_world_money_snapshot(
    world_money_path: str | Path | None = None,
    fallback_path: str | Path | None = None,
) -> WorldMoneySnapshot:
    """Load read-only World Money Terminal data, falling back cleanly if absent."""
    env_path = os.environ.get("WORLD_MONEY_PATH")
    target = (
        Path(world_money_path)
        if world_money_path is not None
        else (Path(env_path) if env_path else DEFAULT_WORLD_MONEY_PATH)
    )
    fb_path = Path(fallback_path) if fallback_path is not None else DEFAULT_FALLBACK_PATH

    required = target / "FinanceVault" / "_system" / "exports" / "world-money-graph.v1.json"
    if target.exists() and required.exists():
        return _validate_snapshot(_load_from_workspace(target))

    if fb_path.exists():
        logging.warning("World Money workspace unavailable at %s, using %s", target, fb_path)
        return _validate_snapshot(_load_from_fallback(fb_path))

    raise FileNotFoundError(
        f"Neither World Money workspace ({target}) nor fallback snapshot ({fb_path}) was found."
    )

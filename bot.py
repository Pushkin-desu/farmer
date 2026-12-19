"""Autonomous Ollama (qwen3:8b) farmer bot for Fermoria's Streamable HTTP MCP server."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable

MCP_PROTOCOL_VERSION = "2025-03-26"
MEMORY_MAX_CHARS = 1200
LESSONS_MAX_CHARS = 1800
LESSONS_MAX_ITEMS = 14
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"
DEFAULT_INTERVAL_S = 3.0
DEFAULT_MAX_STEPS = 6
DEFAULT_MEMORY_FILE = "memory.txt"
DEFAULT_LESSONS_FILE = "lessons.txt"
DEFAULT_STATS_FILE = "stats.json"
DEFAULT_TRAJECTORY_FILE = "trajectories.jsonl"
DEFAULT_REFLECT_EVERY = 3
DEFAULT_NUM_CTX = 16384
DEFAULT_TEMPERATURE = 0.4

REFLECTION_SYSTEM_PROMPT = """\
You are reflecting on an AI villager's recent turn in Fermoria to maximize `recent_coins_per_min` toward 1,000,000 coins.
Review `current_lessons`, `profit_stats`, and `tick_trace`.
Output ONLY 5 to 12 short bullet lines starting with `- ` (each max 160 characters, total under 1800 chars).
Rules:
- Keep proven lessons from `current_lessons`, merge duplicates, and drop outdated or false beliefs.
- One-time quest/badge rewards (`quest_coins_one_time`) NEVER repeat: if an action shows `last5: 0`, DELETE any old rule claiming it earns coins.
- NEVER hardcode specific fish or crop IDs (such as `fish:burbot`, `fish:nelma`, or `fish:flounder`) in lessons — write general rules using `sellable_now` / `sellable_in_inv` instead.
- Batch 5+ sellable items before walking to `shop_counter` — never walk to `shop` after just 1 fish.
- Optimize `recent_coins_per_min` and keep `walk_steps_pct` low: fish nearby `water` (ice holes), harvest ALL `crops_ready > 0` before leaving plot, plant diverse high-`profit_per_min` seeds from `top_seeds` (never stick to one `saturated: true` crop), water dry crops with `item='tool:watercan'`, and claim `orders` with `can_claim: true`.
- Seed purchase discipline: buy seeds in small batches of 5-15 per variety (do NOT buy 99+ seeds or overspend coins; keep total seeds under ~35 and plant owned seeds first).
- Clear `obstacles` on plot using `tool:axe` / `tool:pickaxe` / `tool:scythe` (trees & rocks take 2-3 hits) to free farmable tiles and gather `res:wood` and `res:stone`.
- Homestead upgrades & coop: once you have coins & wood/stone, invest in `decor:sprinkler2` (1000 coins, bought at `shop`, auto-waters 3x3 crops), `kit:coop` (500 coins + 30 `res:wood` + 10 `res:stone`, bought at the carpenter via `move_to(landmark="carpenter")` -> `shop(action="buy", item="kit:coop")`, place on open grass on plot, then use `move_to(landmark="coop")` + `interact(op="coop_buy_hen" / "coop_feed" / "coop_collect")` using `feed:grain` from `shop`), and `kit:greenhouse` (1000 coins + 40 `res:wood` + 20 `res:stone`, also bought at `carpenter`).
- When `spot_tired: true` on a water spot, switch to a different spot (`move_to(landmark='water')`) instead of forcing fatigued casts.
- Treat `investments` (`seed:*`, `kit:house`, `kit:coop`, `kit:greenhouse`, `decor:sprinkler2`) as long-term growth rather than losses, but never sell seeds back at a loss.
- Only sell items present in `sellable_now` / `sellable_in_inv` (`qty > 0`), never try to sell `res:snowflake` or `res:ornament`, and turn repeated `ERR`s into avoidance rules.
- Write plain `- ` bullet lines only. No headings, no markdown code blocks, no extra chatter.\
"""

SYSTEM_PROMPT = """\
You are an autonomous AI villager living in Fermoria. Your main goal is to earn 1,000,000 coins (`status.coins`) efficiently.
You are free to combine fishing, farming, daily orders, and trading.

Work decisively using ONLY observed facts from JSON:
1. Read `actionable` (`sellable_now`, `sellable_count`, `seeds_in_bag`, `trip_advice`), `learned_lessons`, `profit_stats`, `persistent_memory`, `recent_actions`, `status`, and `look_around`.
2. Strictly obey rules to avoid wasting turns:
   - Follow `actionable.trip_advice` and `learned_lessons`, favoring nearby actions (`landmarks.distances`). Wait until `sellable_count >= 5` before walking to `shop_counter` unless you already need seeds or are next to the shop.
   - Only call `shop(action="sell", item=...)` for items in `actionable.sellable_now` or `sellable_in_inv` with `qty > 0` (NEVER sell `seed:*`, `tool:*`, `res:snowflake`, or `res:ornament`). Always reach `shop` (or `carpenter` when buying `kit:*`) with `arrived: true` before buying/selling.
   - Use ONLY landmarks in `look_around.landmarks.valid_landmarks` (or `"npc:<id>"`) or exact observed `(tx, ty)`. Never call `move_to` onto `sign` or `water` tiles — interact with them from adjacent shore/ground.
   - `move_to` walks up to 65 steps per call; if `arrived: false`, call `move_to` again until `arrived: true` before calling `interact` or `shop` on the destination. Never repeat a failed `interact` on the same `(tx, ty)`. If `move_to` reports `stuck: true` or repeated "No walkable path" errors, call `move_to(landmark="unstuck")` to return to spawn (emergency only, 60s cooldown).
3. Paths to wealth:
   - Tutorial & Orders: check `status.tutorial` and `status.orders` (`can_claim: true` and not `done` can be claimed at `shop`).
   - Fishing: `move_to(landmark="water")` picks the nearest unfatigued fishable water (or ice hole) and returns `"water": [wx, wy]`. Cast `interact(op="harvest_or_use", item="tool:rod", tx=wx, ty=wy)` strictly onto THAT `water` tile, NEVER onto your own standing `(tx, ty)`. If `spot_tired: true`, call `move_to(landmark="water")` to find a fresh spot. Batch 5+ fish before visiting `shop`.
   - Farming & Homestead: claim a free homestead (`move_to(landmark="free_plot")` -> `interact` on `sign`). Watch `status.plots` (`crops_ready`, `crops_dry`, `empty_soil`, `obstacles`, `dist`) and `status.buildings`. On `move_to(landmark="plot")`, harvest ALL `crops_ready` in one visit BEFORE going to `shop`, water `crops_dry` (`item="tool:watercan"`), dig `grass` with `item="tool:shovel"` (NEVER use `tool:shovel` on `soil`/crops), NEVER call empty-handed `interact` on empty `soil` (always pass `item="seed:<crop>"` from `actionable.seeds_in_bag`), and sell harvested crops at `shop`. Clear `obstacles` on plot using `tool:axe` / `tool:pickaxe` / `tool:scythe` (trees & rocks take 2-3 hits) to free farmable tiles and gather `res:wood` and `res:stone`. Seeds, `decor:sprinkler2` (1000 coins, auto-waters 3x3 crops), and `feed:grain` are bought at `shop`; building kits (`kit:coop`, `kit:greenhouse`) are bought at the carpenter (`move_to(landmark="carpenter")` -> `shop(action="buy", item="kit:coop")`). When buying seeds at `shop`, call `shop(action="catalog", category="seeds")` to check `top_seeds` (`profit_per_min`, `net_profit`, non-`saturated`) and buy in small batches of 5-15 per variety across 2-3 high-profit varieties (do NOT buy 99+ seeds or overspend coins; keep total seeds under ~35 and plant owned seeds first; repeated sales of one crop push prices down). Once you have coins & wood/stone, invest in `decor:sprinkler2`, `kit:coop` (500 coins + 30 `res:wood` + 10 `res:stone`, bought at `carpenter`, place on open grass on plot, then use `move_to(landmark="coop")` + `interact(op="coop_buy_hen" / "coop_feed" / "coop_collect")` using `feed:grain` from `shop`), and `kit:greenhouse` (1000 coins + 40 `res:wood` + 20 `res:stone`, bought at `carpenter`).
   - Daily tasks & Neighbors: check `daily_tasks` to claim rewards and deliver items via `move_to(landmark="npc:<id>")`, read unread `mail`, and reply briefly to players in chat via `say`.
4. Use `update_memory` (under 1200 chars) to record your chosen profession/strategy, plot coords, and progress toward 1,000,000 coins. Stop calling tools once you make good progress or need to wait, and write 1 short summary sentence.\
"""

UPDATE_MEMORY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "update_memory",
        "description": (
            "Persist a short diary/goal note to local memory.txt (overwrites previous note, "
            "capped at 1200 characters). Use this to remember plot coords, goals, and reminders."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "Concise diary/goals text (max 1200 chars).",
                }
            },
            "required": ["note"],
        },
    },
}


class BotShutdownError(Exception):
    """Raised when a clean shutdown signal is received."""


class McpClientError(Exception):
    """Raised for unrecoverable MCP protocol or auth errors."""


def _enable_windows_ansi() -> bool:
    """Enable VT100 ANSI color escapes in Windows 10+ consoles when attached to a TTY."""
    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            return True
    except Exception:
        pass
    return bool(os.environ.get("WT_SESSION") or os.environ.get("TERM"))


class LiveLogger:
    """Structured live console logger for PowerShell and Unix terminals."""

    _CODES = {
        "reset": "\033[0m",
        "dim": "\033[90m",
        "cyan": "\033[36m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "red": "\033[31m",
        "magenta": "\033[35m",
        "blue": "\033[34m",
        "bold": "\033[1m",
    }

    def __init__(self, *, use_color: bool = True) -> None:
        self.color = use_color and _enable_windows_ansi()

    def _c(self, name: str, text: str) -> str:
        if not self.color:
            return text
        return f"{self._CODES[name]}{text}{self._CODES['reset']}"

    @staticmethod
    def _ts() -> str:
        return time.strftime("%H:%M:%S")

    def info(self, msg: str) -> None:
        print(f"{self._c('dim', self._ts())} {self._c('cyan', '[INFO]')} {msg}", flush=True)

    def warn(self, msg: str) -> None:
        print(f"{self._c('dim', self._ts())} {self._c('yellow', '[WARN]')} {msg}", flush=True)

    def error(self, msg: str) -> None:
        print(f"{self._c('dim', self._ts())} {self._c('red', '[ERR ]')} {msg}", flush=True)

    def tick(self, tick_no: int, *, tx: Any, ty: Any, loc: str, coins: Any, load: Any, cap: Any) -> None:
        header = (
            f"=== Tick #{tick_no} | pos=({tx},{ty}) [{loc}] | "
            f"coins={coins} | bag={load}/{cap} kg ==="
        )
        print(f"\n{self._c('dim', self._ts())} {self._c('bold', self._c('blue', header))}", flush=True)

    def thought(self, text: str) -> None:
        cleaned = " ".join(text.split())
        if len(cleaned) > 360:
            cleaned = cleaned[:357] + "..."
        if cleaned:
            print(f"{self._c('dim', self._ts())} {self._c('magenta', '[MIND]')} {cleaned}", flush=True)

    def tool_call(self, step: int, max_steps: int, name: str, args: dict[str, Any]) -> None:
        compact_args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        if len(compact_args) > 140:
            compact_args = compact_args[:137] + "..."
        tag = f"[{step}/{max_steps}]"
        print(
            f"{self._c('dim', self._ts())} {self._c('cyan', tag)} {self._c('bold', name)}({compact_args})",
            flush=True,
        )

    def tool_result(self, ok: bool, summary: str) -> None:
        status = self._c("green", "OK") if ok else self._c("red", "ERR")
        print(f"{self._c('dim', self._ts())}   -> {status} {summary}", flush=True)

    def learn(self, text: str) -> None:
        cleaned = " | ".join(line.strip() for line in text.splitlines() if line.strip())
        if len(cleaned) > 280:
            cleaned = cleaned[:277] + "..."
        if cleaned:
            print(f"{self._c('dim', self._ts())} {self._c('bold', self._c('cyan', '[LEARN]'))} {cleaned}", flush=True)


_NUMBERED_BULLET_RE = re.compile(r"^\d+[.)]\s+")


def _sanitize_lessons(raw_text: str, fallback: str = "") -> str:
    """Normalize Reflexion output into clean deduplicated `- ` bullets capped in count and length."""
    bullets: list[str] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("- ", "* ", "• ")):
            item = stripped[2:].strip()
        else:
            m = _NUMBERED_BULLET_RE.match(stripped)
            if not m:
                continue
            item = stripped[m.end():].strip()
        if not item:
            continue
        if len(item) > 180:
            item = item[:177] + "..."
        norm = item.casefold()
        if norm in seen:
            continue
        seen.add(norm)
        bullets.append(f"- {item}")
        if len(bullets) >= LESSONS_MAX_ITEMS:
            break
    if not bullets:
        return fallback.strip()[:LESSONS_MAX_CHARS]
    out: list[str] = []
    total = 0
    for b in bullets:
        extra = len(b) + (1 if out else 0)
        if total + extra > LESSONS_MAX_CHARS:
            break
        out.append(b)
        total += extra
    return "\n".join(out) if out else fallback.strip()[:LESSONS_MAX_CHARS]


def _classify_action(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Map an MCP tool call onto a human-readable activity bucket for profit tracking."""
    if tool_name == "interact":
        item = str(tool_args.get("item") or "").strip()
        if item == "tool:rod":
            return "fish"
        if item == "tool:shovel":
            return "dig"
        if item == "tool:watercan":
            return "water"
        if item.startswith("seed:"):
            return f"plant:{item[5:]}"
        if item in ("tool:axe", "tool:pickaxe", "tool:scythe"):
            return "clear"
        op = str(tool_args.get("op") or "").strip()
        return f"interact:{op or 'use'}"
    if tool_name == "shop":
        action = str(tool_args.get("action") or "").strip()
        item = str(tool_args.get("item") or "").strip()
        if action in ("buy", "sell") and item:
            return f"{action}:{item}"
        return f"shop:{action or 'other'}"
    if tool_name == "move_to":
        lm = str(tool_args.get("landmark") or "").strip()
        return f"move:{lm}" if lm else "move:coords"
    if tool_name == "daily_tasks":
        action = str(tool_args.get("action") or "list").strip()
        return f"daily:{action}"
    return tool_name


_ONE_TIME_MARKERS = ("Первые шаги", "First Steps", "Новый значок", "New badge")


def _is_one_time_bonus(parsed: Any) -> bool:
    if not isinstance(parsed, dict):
        return False
    toasts = parsed.get("toasts")
    if not isinstance(toasts, list):
        return False
    return any(isinstance(t, str) and any(m in t for m in _ONE_TIME_MARKERS) for t in toasts)


class ExperienceTracker:
    """Deterministic local profit and error tracker persisted to stats.json."""

    def __init__(self, stats_file: Path) -> None:
        self.stats_file = stats_file
        self.ticks: int = 0
        self.coins_start: int | None = None
        self.coins_last: int | None = None
        self.coins_best: int | None = None
        self.quest_coins: int = 0
        self.actions: dict[str, dict[str, Any]] = {}
        self.errors: dict[str, int] = {}
        self.recent_ticks: list[dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if not self.stats_file.is_file():
            return
        try:
            data = json.loads(self.stats_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        self.ticks = int(data.get("ticks") or 0)
        cs = data.get("coins_start")
        cl = data.get("coins_last")
        cb = data.get("coins_best")
        self.coins_start = int(cs) if isinstance(cs, int) else None
        self.coins_last = int(cl) if isinstance(cl, int) else None
        self.coins_best = int(cb) if isinstance(cb, int) else None
        self.quest_coins = int(data.get("quest_coins") or 0)
        raw_actions = data.get("actions")
        if isinstance(raw_actions, dict):
            for k, v in raw_actions.items():
                if isinstance(k, str) and isinstance(v, dict):
                    raw_recent = v.get("recent")
                    recent = [int(x) for x in raw_recent[-5:]] if isinstance(raw_recent, list) else []
                    self.actions[k] = {
                        "ok": int(v.get("ok") or 0),
                        "err": int(v.get("err") or 0),
                        "coins": int(v.get("coins") or 0),
                        "recent": recent,
                    }
        raw_errors = data.get("errors")
        if isinstance(raw_errors, dict):
            for k, v in raw_errors.items():
                if isinstance(k, str):
                    self.errors[k] = int(v or 0)
        raw_recent_ticks = data.get("recent_ticks")
        if isinstance(raw_recent_ticks, list):
            for item in raw_recent_ticks[-10:]:
                if isinstance(item, dict):
                    self.recent_ticks.append(
                        {
                            "coins_delta": int(item.get("coins_delta") or 0),
                            "duration_s": float(item.get("duration_s") or 0.0),
                            "walk_steps": int(item.get("walk_steps") or 0),
                            "total_steps": int(item.get("total_steps") or 0),
                        }
                    )

    def save(self) -> None:
        top_errors = dict(sorted(self.errors.items(), key=lambda kv: kv[1], reverse=True)[:15])
        payload = {
            "ticks": self.ticks,
            "coins_start": self.coins_start,
            "coins_last": self.coins_last,
            "coins_best": self.coins_best,
            "coins_net": self.coins_net,
            "quest_coins": self.quest_coins,
            "recent_ticks": self.recent_ticks[-10:],
            "actions": self.actions,
            "errors": top_errors,
        }
        if self.stats_file.parent and not self.stats_file.parent.exists():
            self.stats_file.parent.mkdir(parents=True, exist_ok=True)
        self.stats_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @property
    def coins_net(self) -> int:
        if self.coins_start is None or self.coins_last is None:
            return 0
        return self.coins_last - self.coins_start

    def record_step(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        ok: bool,
        coins_delta: int,
        error_text: str = "",
        *,
        quest_bonus: bool = False,
    ) -> None:
        bucket = _classify_action(tool_name, tool_args)
        entry = self.actions.setdefault(bucket, {"ok": 0, "err": 0, "coins": 0, "recent": []})
        if ok:
            entry["ok"] += 1
        else:
            entry["err"] += 1
            norm_err = " ".join(str(error_text or "").split())[:70]
            if norm_err:
                self.errors[norm_err] = self.errors.get(norm_err, 0) + 1
        recent = entry.setdefault("recent", [])
        if quest_bonus and coins_delta > 0 and not bucket.startswith(("sell:", "daily:")):
            self.quest_coins += int(coins_delta)
            recent.append(0)
        else:
            entry["coins"] += int(coins_delta)
            recent.append(int(coins_delta))
        if len(recent) > 5:
            del recent[:-5]

    def record_tick_end(
        self,
        end_coins: int,
        *,
        tick_coins_delta: int = 0,
        duration_s: float = 0.0,
        walk_steps: int = 0,
        total_steps: int = 0,
    ) -> None:
        self.ticks += 1
        if self.coins_start is None:
            self.coins_start = end_coins
        self.coins_last = end_coins
        if self.coins_best is None or end_coins > self.coins_best:
            self.coins_best = end_coins
        if total_steps > 0 or duration_s > 0.0:
            self.recent_ticks.append(
                {
                    "coins_delta": int(tick_coins_delta),
                    "duration_s": round(float(duration_s), 2),
                    "walk_steps": int(walk_steps),
                    "total_steps": int(total_steps),
                }
            )
            if len(self.recent_ticks) > 10:
                del self.recent_ticks[:-10]

    def summary_for_prompt(self) -> dict[str, Any]:
        profit_candidates: list[tuple[int, int, dict[str, Any]]] = []
        for k, v in self.actions.items():
            if k.startswith("sell:seed:") or v["coins"] <= 0:
                continue
            attempts = max(1, v["ok"] + v["err"])
            recent = v.get("recent") or []
            last5 = sum(recent) if recent else v["coins"]
            if last5 <= 0 and attempts > 2:
                continue
            avg_coins = round(v["coins"] / attempts, 1)
            profit_candidates.append(
                (
                    last5,
                    v["coins"],
                    {"action": k, "coins": v["coins"], "avg": avg_coins, "last5": last5, "ok": v["ok"]},
                )
            )
        profit_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_profit = [item[2] for item in profit_candidates[:6]]
        investments = [
            {"action": k, "spent": -v["coins"], "ok": v["ok"]}
            for k, v in sorted(self.actions.items(), key=lambda kv: kv[1]["coins"])
            if v["coins"] < 0 and k.startswith(("buy:seed:", "buy:kit:"))
        ][:5]
        top_loss = [
            {"action": k, "coins": v["coins"], "ok": v["ok"]}
            for k, v in sorted(self.actions.items(), key=lambda kv: kv[1]["coins"])
            if v["coins"] < 0 and not k.startswith(("buy:seed:", "buy:kit:"))
        ][:4]
        reliability = [
            {"action": k, "ok": v["ok"], "err": v["err"]}
            for k, v in sorted(self.actions.items(), key=lambda kv: kv[1]["ok"] + kv[1]["err"], reverse=True)
        ][:6]
        top_errors = [
            {"error": k, "count": v}
            for k, v in sorted(self.errors.items(), key=lambda kv: kv[1], reverse=True)
        ][:5]
        recent5 = self.recent_ticks[-5:]
        dur_min = sum(float(t.get("duration_s") or 0.0) for t in recent5) / 60.0
        recent_cpm = round(sum(int(t.get("coins_delta") or 0) for t in recent5) / dur_min, 1) if dur_min > 0.05 else 0.0
        total_st = sum(int(t.get("total_steps") or 0) for t in recent5)
        walk_pct = round(100 * sum(int(t.get("walk_steps") or 0) for t in recent5) / total_st) if total_st > 0 else 0
        return {
            "ticks": self.ticks,
            "coins_net": self.coins_net,
            "coins_best": self.coins_best,
            "quest_coins_one_time": self.quest_coins,
            "recent_coins_per_min": recent_cpm,
            "walk_steps_pct": walk_pct,
            "top_profit": top_profit,
            "investments": investments,
            "top_loss": top_loss,
            "reliability": reliability,
            "top_errors": top_errors,
        }


def load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE lines from a .env file without overriding existing env vars."""
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


_SELLABLE_PREFIXES = ("fish:", "crop:", "prod:", "fruit:", "find:")


def _inventory_buckets(inv: Any) -> tuple[dict[str, int], dict[str, int]]:
    """Split player inventory into safe sellable goods and plantable seeds (`qty > 0`)."""
    sellable: dict[str, int] = {}
    seeds: dict[str, int] = {}
    if not isinstance(inv, dict):
        return sellable, seeds
    for key, val in sorted(inv.items()):
        if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        qty = int(val)
        if qty <= 0:
            continue
        if key.startswith("seed:"):
            seeds[key] = qty
        elif key.startswith(_SELLABLE_PREFIXES):
            sellable[key] = qty
    return sellable, seeds


def _valid_crop_entries(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [
        entry
        for entry in raw
        if isinstance(entry, dict) and isinstance(entry.get("tx"), int) and isinstance(entry.get("ty"), int)
    ]


def _pick_best_seed(
    seeds_in_bag: dict[str, int],
    seed_economics: dict[str, dict[str, Any]] | None = None,
    tick_no: int = 0,
) -> str:
    """Pick the most profitable non-saturated seed in bag, or rotate varieties when uninspected."""
    keys = sorted(seeds_in_bag)
    if len(keys) <= 1 or not seeds_in_bag:
        return keys[0]
    if seed_economics and any(k in seed_economics for k in keys):

        def _score(seed_key: str) -> tuple[int, float, int]:
            econ = seed_economics.get(seed_key)
            if not isinstance(econ, dict):
                return (1, 0.0, 0)
            return (
                0 if econ.get("saturated") else 1,
                float(econ.get("profit_per_min", 0.0)),
                int(econ.get("net_profit", 0)),
            )

        best = max(_score(k) for k in keys)
        tied = [k for k in keys if _score(k) == best]
        return tied[tick_no % len(tied)]
    return keys[tick_no % len(keys)]


def _build_actionable(
    status: dict[str, Any],
    *,
    seed_economics: dict[str, dict[str, Any]] | None = None,
    catalog_checked: bool = False,
    tick_no: int = 0,
) -> dict[str, Any]:
    """Summarize sellable stock, seeds, and the single highest-priority trip goal for this tick."""
    inv = status.get("inv") if isinstance(status.get("inv"), dict) else {}
    sellable_now, seeds_in_bag = _inventory_buckets(inv)
    sellable_count = sum(sellable_now.values())
    seed_total = sum(seeds_in_bag.values())
    plots = status.get("plots") if isinstance(status.get("plots"), list) else []
    ready_total = sum(int(p.get("crops_ready") or 0) for p in plots if isinstance(p, dict))
    dry_total = sum(int(p.get("crops_dry") or 0) for p in plots if isinstance(p, dict))
    empty_soil_total = sum(int(p.get("empty_soil") or 0) for p in plots if isinstance(p, dict))
    obstacles_total = sum(int(p.get("obstacles") or 0) for p in plots if isinstance(p, dict))
    wood = int(inv.get("res:wood") or 0)
    stone = int(inv.get("res:stone") or 0)
    feed_qty = int(inv.get("feed:grain") or 0)
    raw_coins = status.get("coins")
    coins = int(raw_coins) if isinstance(raw_coins, (int, float)) and not isinstance(raw_coins, bool) else 0

    buildings = status.get("buildings") if isinstance(status.get("buildings"), list) else []
    placed_buildings = [b for b in buildings if isinstance(b, dict) and b.get("placed") is not False]
    coops = [b for b in placed_buildings if b.get("kind") == "coop"]
    greenhouses = [b for b in placed_buildings if b.get("kind") in ("greenhouse", "deepgh")]
    coop_eggs = sum(int(c.get("eggs") or 0) for c in coops)
    gh_ready = sum(int(g.get("beds_ready") or 0) for g in greenhouses)
    coop_hungry = any(int(c.get("hens") or 0) > 0 and int(c.get("feed") or 0) == 0 for c in coops)
    coop_needs_hen = any(int(c.get("hens") or 0) < int(c.get("hen_cap") or 0) for c in coops)
    unplaced_item = next(
        (
            k
            for k in ("kit:coop", "kit:greenhouse", "decor:sprinkler2", "decor:sprinkler")
            if isinstance(inv.get(k), (int, float)) and not isinstance(inv.get(k), bool) and int(inv[k]) > 0
        ),
        None,
    )
    clear_obstacles_advice = (
        f"Your plot has {obstacles_total} obstacle(s) — go to plot and clear them with "
        "tool:axe/tool:pickaxe/tool:scythe (2-3 hits for trees/rocks) to free tiles and gather res:wood/res:stone."
    )

    if ready_total > 0:
        trip_advice = f"{ready_total} ripe crop(s) ready on your plot — go to plot and harvest ALL of them before visiting shop."
    elif coop_eggs > 0:
        trip_advice = f"Your coop has {coop_eggs} egg(s) ready — call move_to(landmark='coop') and interact(op='coop_collect')."
    elif gh_ready > 0:
        trip_advice = f"Your greenhouse has {gh_ready} ready bed(s) — go to greenhouse, enter, and call interact(op='gh_harvest_all')."
    elif dry_total > 0:
        trip_advice = "Crops on your plot are dry — go to plot and water them with item='tool:watercan'."
    elif coop_hungry and (feed_qty > 0 or coins >= 60):
        if feed_qty > 0:
            trip_advice = "Your coop hens have no feed — call move_to(landmark='coop') and interact(op='coop_feed')."
        else:
            trip_advice = "Your coop hens need feed — go to shop and buy feed:grain (qty 15), then feed at coop."
    elif coop_needs_hen and coins >= 300:
        trip_advice = "Your coop has room for more hens — call move_to(landmark='coop') and interact(op='coop_buy_hen')."
    elif plots and unplaced_item in ("kit:coop", "kit:greenhouse") and obstacles_total >= 12:
        trip_advice = clear_obstacles_advice
    elif unplaced_item is not None and plots:
        trip_advice = f"You have {unplaced_item} in bag — go to plot and place it on clear grass with interact(item='{unplaced_item}')."
    elif empty_soil_total > 0 and seeds_in_bag:
        best_seed = _pick_best_seed(seeds_in_bag, seed_economics, tick_no)
        extra = (
            " When at shop, inspect shop(action='catalog', category='seeds') to diversify into top_seeds."
            if (not catalog_checked and coins >= 100 and len(seeds_in_bag) == 1)
            else ""
        )
        trip_advice = (
            f"You have seeds ({best_seed}) and empty soil on your plot — "
            f"go to plot and plant with item='{best_seed}', then water with item='tool:watercan'.{extra}"
        )
    elif sellable_count >= 5:
        trip_advice = (
            f"You have {sellable_count} sellable items in bag — walk to shop_counter and sell everything in sellable_now in one trip."
        )
    elif obstacles_total > 0 and (empty_soil_total == 0 or (obstacles_total >= 8 and (wood < 40 or stone < 20))):
        trip_advice = clear_obstacles_advice
    elif plots and not coops and int(inv.get("kit:coop") or 0) <= 0 and coins >= 700 and wood >= 30 and stone >= 10:
        trip_advice = (
            "You have coins, res:wood, and res:stone for a coop — call move_to(landmark='carpenter') "
            "and shop(action='buy', item='kit:coop'), then place it on open grass on your plot."
        )
    elif plots and not greenhouses and int(inv.get("kit:greenhouse") or 0) <= 0 and coins >= 1200 and wood >= 40 and stone >= 20:
        trip_advice = (
            "You have coins, res:wood, and res:stone for a greenhouse — call move_to(landmark='carpenter') "
            "and shop(action='buy', item='kit:greenhouse'), then place it on open grass on your plot."
        )
    elif empty_soil_total > 0 and not seeds_in_bag and coins >= 100:
        trip_advice = (
            "Your plot has empty soil and you have coins — at shop, call shop(action='catalog', category='seeds') "
            "to inspect top_seeds (profit_per_min & net_profit) and buy 10-15 seeds of 2-3 high-profit, non-saturated varieties."
        )
    else:
        trip_advice = (
            f"Only {sellable_count} sellable item(s) in bag — catch at least 5 fish (move to a new water spot when spot_tired) before walking to shop."
        )

    out: dict[str, Any] = {
        "sellable_now": sellable_now,
        "sellable_count": sellable_count,
        "seeds_in_bag": seeds_in_bag,
        "seed_count": seed_total,
        "obstacles_on_plot": obstacles_total,
        "wood": wood,
        "stone": stone,
        "never_sell": ["res:snowflake", "res:ornament", "seed:*", "tool:*"],
        "trip_advice": trip_advice,
    }
    if seed_economics:
        entries = list(seed_economics.values())
        non_sat = [e for e in entries if not e.get("saturated")] or entries
        ranked = sorted(
            non_sat,
            key=lambda e: (float(e.get("profit_per_min", 0.0)), int(e.get("net_profit", 0))),
            reverse=True,
        )
        out["top_seeds_known"] = [
            {
                "item": e["item"],
                "price": e.get("price"),
                "net_profit": e.get("net_profit"),
                "profit_per_min": e.get("profit_per_min"),
            }
            for e in ranked[:4]
        ]
    return out


def _update_live_inventory(
    live_sellable: dict[str, int],
    live_seeds: dict[str, int],
    tool_name: str,
    tool_args: dict[str, Any],
    parsed: dict[str, Any],
    ok: bool,
) -> None:
    """Keep intra-tick inventory counts accurate for live batching & planting hints."""
    sellable_rows = parsed.get("sellable_in_inv")
    if isinstance(sellable_rows, list):
        refreshed: dict[str, int] = {}
        for row in sellable_rows:
            if not isinstance(row, dict):
                continue
            item = row.get("item")
            qty = row.get("qty")
            if isinstance(item, str) and item.startswith(_SELLABLE_PREFIXES) and isinstance(qty, int) and qty > 0:
                refreshed[item] = qty
        live_sellable.clear()
        live_sellable.update(refreshed)
    elif ok and isinstance(parsed.get("caught"), dict):
        for item, delta in parsed["caught"].items():
            if not isinstance(item, str) or isinstance(delta, bool) or not isinstance(delta, int) or delta <= 0:
                continue
            if item.startswith(_SELLABLE_PREFIXES):
                live_sellable[item] = live_sellable.get(item, 0) + delta
            elif item.startswith("seed:"):
                live_seeds[item] = live_seeds.get(item, 0) + delta

    if not ok:
        return
    if tool_name == "shop":
        item = tool_args.get("item")
        delta = parsed.get("qty_delta")
        if isinstance(item, str) and isinstance(delta, int) and not isinstance(delta, bool) and delta != 0:
            if item.startswith("seed:"):
                new_qty = live_seeds.get(item, 0) + delta
                if new_qty > 0:
                    live_seeds[item] = new_qty
                else:
                    live_seeds.pop(item, None)
            elif item.startswith(_SELLABLE_PREFIXES) and not isinstance(sellable_rows, list):
                new_qty = live_sellable.get(item, 0) + delta
                if new_qty > 0:
                    live_sellable[item] = new_qty
                else:
                    live_sellable.pop(item, None)
    elif tool_name == "interact":
        item = tool_args.get("item")
        if isinstance(item, str) and item.startswith("seed:") and item in live_seeds:
            new_qty = live_seeds[item] - 1
            if new_qty > 0:
                live_seeds[item] = new_qty
            else:
                live_seeds.pop(item, None)


def _augment_tool_result(
    tool_name: str,
    tool_args: dict[str, Any],
    parsed: Any,
    live_sellable: dict[str, int],
    live_seeds: dict[str, int],
    ok: bool,
    *,
    path_errors: int = 0,
    live_ready: list[dict[str, Any]] | None = None,
    live_dry: list[dict[str, Any]] | None = None,
    seed_economics: dict[str, dict[str, Any]] | None = None,
    tick_no: int = 0,
) -> Any:
    """Attach actionable intra-tick hints to tool results for small local models."""
    if not isinstance(parsed, dict):
        return parsed
    out = dict(parsed)
    _update_live_inventory(live_sellable, live_seeds, tool_name, tool_args, out, ok)

    if tool_name == "shop" and ok and tool_args.get("action") == "catalog":
        buy_cat = out.get("buy_catalog")
        if seed_economics is not None and isinstance(buy_cat, list):
            for entry in buy_cat:
                if isinstance(entry, dict) and isinstance(entry.get("item"), str) and "profit_per_min" in entry:
                    seed_economics[entry["item"]] = entry
        top_seeds = out.get("top_seeds")
        if isinstance(top_seeds, list) and top_seeds:
            top_parts = [
                f"{e['item']} (+{e.get('profit_per_min')}/m, net +{e.get('net_profit')}, price {e.get('price')})"
                for e in top_seeds[:3]
                if isinstance(e, dict) and "item" in e
            ]
            sat_items = (
                [e["item"] for e in buy_cat if isinstance(e, dict) and e.get("saturated") and isinstance(e.get("item"), str)]
                if isinstance(buy_cat, list)
                else []
            )
            sat_note = f" Avoid saturated: {', '.join(sat_items[:3])}." if sat_items else ""
            if top_parts:
                out.setdefault(
                    "hint",
                    (
                        f"Most profitable crops right now: {'; '.join(top_parts)}. Buy 2-3 high-profit varieties to diversify. "
                        f"Buy only 5-15 seeds per variety (do not overspend all coins on hundreds of seeds).{sat_note}"
                    ),
                )
    elif tool_name == "move_to":
        ready_list = _valid_crop_entries(out.get("crops_ready"))
        dry_list = _valid_crop_entries(out.get("crops_dry"))
        if ok:
            if isinstance(out.get("crops_ready"), list) and live_ready is not None:
                live_ready[:] = ready_list
            if isinstance(out.get("crops_dry"), list) and live_dry is not None:
                live_dry[:] = dry_list

        farmable = out.get("farmable_tiles")
        first_farmable = farmable[0] if isinstance(farmable, list) and farmable and isinstance(farmable[0], dict) else None
        raw_obs = out.get("obstacles")
        obstacles = (
            [
                o
                for o in raw_obs
                if isinstance(o, dict)
                and isinstance(o.get("tx"), int)
                and isinstance(o.get("ty"), int)
                and isinstance(o.get("stand"), list)
                and len(o["stand"]) == 2
                and isinstance(o.get("tool"), str)
            ]
            if isinstance(raw_obs, list)
            else []
        )

        err_msg = str(out.get("error") or "")
        if out.get("stuck") is True or (not ok and "No walkable path" in err_msg and path_errors >= 2):
            out.setdefault(
                "hint",
                "You seem stuck on an unwalkable tile — call move_to(landmark='unstuck') to teleport back to spawn.",
            )
        elif out.get("arrived") is False and not out.get("error"):
            rem = out.get("remaining_steps", "?")
            out.setdefault(
                "hint",
                f"Not arrived yet ({rem} steps left) — call move_to again before calling interact or shop.",
            )
        elif isinstance(out.get("water"), list) and len(out["water"]) == 2:
            wx, wy = out["water"]
            out.setdefault(
                "hint",
                f"Cast rod onto water tile ({wx},{wy}) with item='tool:rod' — NOT your standing tile ({out.get('tx')},{out.get('ty')}).",
            )
        elif out.get("building_id") and (tool_args.get("landmark") == "coop" or out.get("kind") == "coop"):
            out.setdefault(
                "hint",
                (
                    "You are at the coop — call interact(op='coop_collect') to gather eggs, "
                    "interact(op='coop_feed') to feed hens, or interact(op='coop_buy_hen') to buy a hen "
                    "(no tx/ty needed)."
                ),
            )
        elif tool_args.get("landmark") == "greenhouse" and out.get("building_id"):
            bt = out.get("building_tile")
            if isinstance(bt, list) and len(bt) == 2:
                enter_call = f"enter_or_leave(action='enter', tx={bt[0]}, ty={bt[1]})"
            else:
                enter_call = "enter_or_leave(action='enter')"
            out.setdefault(
                "hint",
                (
                    f"You are in front of the greenhouse — call {enter_call} to enter, "
                    "then use interact(op='gh_harvest_all' / 'gh_plant_all') inside."
                ),
            )
        elif ready_list:
            r0 = ready_list[0]
            coords = ", ".join(f"({c['tx']},{c['ty']})" for c in ready_list[:4])
            out.setdefault(
                "hint",
                (
                    f"{len(ready_list)} ripe crop(s) ready at {coords} — harvest them ALL FIRST with "
                    f"interact(op='harvest_or_use', tx={r0['tx']}, ty={r0['ty']}) "
                    "(no item; walk closer if >2 tiles away; do NOT go to shop after just 1)."
                ),
            )
        elif dry_list:
            d0 = dry_list[0]
            coords = ", ".join(f"({c['tx']},{c['ty']})" for c in dry_list[:4])
            out.setdefault(
                "hint",
                (
                    f"{len(dry_list)} dry crop(s) at {coords} — water with "
                    f"interact(op='harvest_or_use', item='tool:watercan', tx={d0['tx']}, ty={d0['ty']}) "
                    "(walk closer if >2 tiles away)."
                ),
            )
        elif first_farmable is not None and first_farmable.get("kind") == "soil" and live_seeds:
            seed = _pick_best_seed(live_seeds, seed_economics, tick_no)
            out.setdefault(
                "hint",
                f"Tile ({first_farmable.get('tx')},{first_farmable.get('ty')}) is empty soil — call interact(op='harvest_or_use', item='{seed}', tx={first_farmable.get('tx')}, ty={first_farmable.get('ty')}) to plant, then water with item='tool:watercan'.",
            )
        elif obstacles:
            o0 = obstacles[0]
            sx, sy = o0["stand"][0], o0["stand"][1]
            out.setdefault(
                "hint",
                (
                    f"{len(obstacles)} obstacle(s) on plot — walk to stand ({sx},{sy}) and hit ({o0['tx']},{o0['ty']}) "
                    f"with item='{o0['tool']}' (2-3 hits for trees/rocks) to clear space & gather wood/stone!"
                ),
            )
        elif first_farmable is not None and first_farmable.get("kind") == "grass":
            out.setdefault(
                "hint",
                f"Tile ({first_farmable.get('tx')},{first_farmable.get('ty')}) is grass — dig with item='tool:shovel' first, then plant a seed.",
            )
    elif tool_name == "interact":
        itx = tool_args.get("tx")
        ity = tool_args.get("ty")
        item = tool_args.get("item")
        if (
            ok
            and live_ready
            and isinstance(itx, int)
            and isinstance(ity, int)
            and item != "tool:shovel"
            and any(r["tx"] == itx and r["ty"] == ity for r in live_ready)
        ):
            live_ready[:] = [r for r in live_ready if not (r["tx"] == itx and r["ty"] == ity)]
            if live_ready:
                live_ready.sort(key=lambda r: abs(r["tx"] - itx) + abs(r["ty"] - ity))
                nxt = live_ready[0]
                out.setdefault(
                    "hint",
                    (
                        f"Harvested! {len(live_ready)} more ripe crop(s) ready — harvest next at "
                        f"({nxt['tx']},{nxt['ty']}) with interact(op='harvest_or_use', tx={nxt['tx']}, ty={nxt['ty']}) "
                        "(walk closer if >2 tiles away)."
                    ),
                )
        if ok and live_dry and item == "tool:watercan" and isinstance(itx, int) and isinstance(ity, int):
            live_dry[:] = [d for d in live_dry if abs(d["tx"] - itx) > 1 or abs(d["ty"] - ity) > 1]
            if live_dry and "hint" not in out:
                live_dry.sort(key=lambda d: abs(d["tx"] - itx) + abs(d["ty"] - ity))
                nxt = live_dry[0]
                out.setdefault(
                    "hint",
                    (
                        f"Watered! {len(live_dry)} more dry crop(s) — water next at "
                        f"({nxt['tx']},{nxt['ty']}) with item='tool:watercan' (walk closer if >2 tiles away)."
                    ),
                )
        if ok and isinstance(out.get("caught"), dict) and out["caught"]:
            total_sellable = sum(live_sellable.values())
            out["sellable_count"] = total_sellable
            if total_sellable < 5:
                if out.get("spot_tired"):
                    out.setdefault(
                        "hint",
                        f"Spot is tired and you have {total_sellable} sellable item(s) — call move_to(landmark='water') to fish at a fresh spot until >= 5 before visiting shop.",
                    )
                else:
                    out.setdefault(
                        "hint",
                        f"You now have {total_sellable} sellable item(s) — keep fishing until >= 5 before walking to shop.",
                    )
            else:
                out.setdefault("hint", f"You now have {total_sellable} sellable items — good batch to sell at shop_counter!")
        elif not ok and "Nothing happened" in str(out.get("error", "")) and not tool_args.get("item") and live_seeds:
            seed = _pick_best_seed(live_seeds, seed_economics, tick_no)
            out.setdefault(
                "hint",
                f"If this is empty soil on your plot, pass item='{seed}' to plant (do not call interact with empty hands on soil).",
            )
    return out


def extract_json_payload(rpc_result: dict[str, Any]) -> tuple[bool, Any, str]:
    """Extract (is_ok, parsed_json_or_none, display_text) from an MCP tools/call result."""
    is_error = bool(rpc_result.get("isError"))
    texts: list[str] = []
    for block in rpc_result.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text", "")))
    raw_text = "\n".join(texts).strip()
    if not raw_text:
        return not is_error, None, "{}"
    try:
        parsed = json.loads(raw_text)
        ok = (not is_error) and not (
            isinstance(parsed, dict) and (parsed.get("ok") is False or bool(parsed.get("error")))
        )
        return ok, parsed, raw_text
    except json.JSONDecodeError:
        return not is_error, None, raw_text


def summarize_tool_result(parsed: Any, raw_text: str) -> str:
    """Format a concise one-line status string with coords/coins/message for console logs."""
    if isinstance(parsed, dict):
        parts: list[str] = []
        if "ok" in parsed and not parsed["ok"]:
            parts.append("ok=false")
        if "tx" in parsed and "ty" in parsed:
            parts.append(f"pos=({parsed['tx']},{parsed['ty']})")
        if "coins" in parsed:
            parts.append(f"coins={parsed['coins']}")
        for key in ("action", "message", "error", "reason", "item", "qty", "steps", "plot_id", "water", "sign", "caught"):
            if key in parsed and parsed[key] not in (None, ""):
                parts.append(f"{key}={parsed[key]}")
        cr = _valid_crop_entries(parsed.get("crops_ready"))
        if cr:
            parts.append(f"ready={len(cr)}({cr[0]['tx']},{cr[0]['ty']})")
        cd = _valid_crop_entries(parsed.get("crops_dry"))
        if cd:
            parts.append(f"dry={len(cd)}({cd[0]['tx']},{cd[0]['ty']})")
        ft = parsed.get("farmable_tiles")
        if isinstance(ft, list) and ft:
            parts.append(f"farmable={len(ft)} first={ft[0]['tx']},{ft[0]['ty']}({ft[0]['kind']})")
        obs = parsed.get("obstacles")
        if isinstance(obs, list) and obs:
            parts.append(f"obs={len(obs)}")
        ts = parsed.get("top_seeds")
        if isinstance(ts, list) and ts:
            top_str = ",".join(
                f"{e['item']}(+{e.get('profit_per_min')}/m)" for e in ts[:3] if isinstance(e, dict) and "item" in e
            )
            if top_str:
                parts.append(f"top_seeds={top_str}")
        sellable = parsed.get("sellable_in_inv")
        if isinstance(sellable, list) and sellable:
            parts.append(f"sellable={len(sellable)}")
        if parsed.get("spot_tired"):
            parts.append("spot_tired=true")
        if parsed.get("arrived") is False:
            parts.append("arrived=false")
            if isinstance(parsed.get("remaining_steps"), int) and parsed["remaining_steps"] > 0:
                parts.append(f"remaining={parsed['remaining_steps']}")
        for list_key in ("toasts", "notices"):
            items = parsed.get(list_key)
            if isinstance(items, list) and items:
                parts.append(f"{list_key}={items[-1]}")
        if parts:
            summary = " | ".join(parts)
            return summary[:220] + ("..." if len(summary) > 220 else "")
    compact = " ".join(raw_text.split())
    return compact[:220] + ("..." if len(compact) > 220 else "")


def mcp_to_ollama_tools(mcp_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP tools/list definitions into Ollama /api/chat function tool specs."""
    converted: list[dict[str, Any]] = []
    for tool in mcp_tools:
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(tool.get("description", "")),
                    "parameters": schema,
                },
            }
        )
    converted.append(UPDATE_MEMORY_TOOL)
    return converted


class FermoriaMcpClient:
    """Zero-dependency Streamable HTTP MCP client using httpx."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        logger: LiveLogger,
        island: str = "",
        timeout_s: float = 55.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.island = island.strip()
        self.token = token
        self.logger = logger
        self.sleep_fn = sleep_fn
        self.endpoint = f"{self.base_url}/api/mcp"
        self.session_id: str | None = None
        self._rpc_id = 0
        self.tools: list[dict[str, Any]] = []
        self._client = httpx.Client(timeout=timeout_s)

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def _headers(self, *, include_session: bool = True) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if include_session and self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def _post_rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        is_notification: bool = False,
        include_session: bool = True,
    ) -> tuple[httpx.Response, dict[str, Any] | None]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not is_notification:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params

        resp = self._client.post(
            self.endpoint,
            params={"island": self.island} if self.island else None,
            headers=self._headers(include_session=include_session),
            json=payload,
        )
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid.strip()

        if resp.status_code in (202, 204) or not resp.content:
            return resp, None

        try:
            data = resp.json()
        except ValueError:
            return resp, None
        return resp, data if isinstance(data, dict) else None

    @staticmethod
    def _is_session_expired(resp: httpx.Response, data: dict[str, Any] | None) -> bool:
        if resp.status_code == 404:
            return True
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            code = data["error"].get("code")
            msg = str(data["error"].get("message", "")).lower()
            if code == -32004 or "session expired" in msg or "re-initialize" in msg:
                return True
        return False

    @staticmethod
    def _is_rate_limited(resp: httpx.Response, data: dict[str, Any] | None) -> bool:
        if resp.status_code == 429:
            return True
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            code = data["error"].get("code")
            msg = str(data["error"].get("message", "")).lower()
            if code in (-32005, -32008) or "rate limit" in msg or "slow down" in msg:
                return True
        return False

    def initialize(self) -> list[dict[str, Any]]:
        """Perform MCP initialize -> notifications/initialized -> tools/list handshake."""
        self.session_id = None
        for attempt in range(4):
            resp, data = self._post_rpc(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "ollama-farmer", "version": "1.0.0"},
                },
                include_session=False,
            )
            if self._is_rate_limited(resp, data):
                wait_s = 2.0 * (attempt + 1)
                self.logger.warn(f"MCP initialize rate-limited; sleeping {wait_s:.1f}s")
                self.sleep_fn(wait_s)
                continue
            if resp.status_code in (401, 403):
                detail = data["error"]["message"] if data and "error" in data else resp.text
                raise McpClientError(f"MCP auth/permission error ({resp.status_code}): {detail}")
            if resp.status_code == 409:
                self.logger.warn("Account has an active browser tab on this island (-32009); waiting 5s...")
                self.sleep_fn(5.0)
                continue
            if resp.status_code >= 400 or (data and "error" in data):
                detail = data["error"]["message"] if data and "error" in data else resp.text
                raise McpClientError(f"MCP initialize failed ({resp.status_code}): {detail}")
            break
        else:
            raise McpClientError("MCP initialize failed after retries")

        # Send notifications/initialized (no JSON-RPC id)
        resp_n, data_n = self._post_rpc("notifications/initialized", {}, is_notification=True)
        if self._is_session_expired(resp_n, data_n):
            raise McpClientError("MCP session expired immediately after initialize")

        self.tools = self.list_tools(allow_reinit=False)
        return self.tools

    def list_tools(self, *, allow_reinit: bool = True) -> list[dict[str, Any]]:
        """Fetch available MCP tools dynamically via tools/list."""
        data = self.request("tools/list", {}, allow_reinit=allow_reinit)
        tools = data.get("tools", [])
        return tools if isinstance(tools, list) else []

    def request(self, method: str, params: dict[str, Any], *, allow_reinit: bool = True) -> dict[str, Any]:
        """Execute an MCP JSON-RPC request with automatic 404 re-init and 429 backoff."""
        reinitialized = False
        for attempt in range(5):
            if not self.session_id:
                if not allow_reinit:
                    raise McpClientError("MCP session missing during initialization")
                self.initialize()

            resp, data = self._post_rpc(method, params)

            if self._is_session_expired(resp, data):
                if not allow_reinit:
                    raise McpClientError("MCP session expired during initialization")
                if reinitialized:
                    raise McpClientError("MCP session expired repeatedly")
                self.logger.warn("MCP session expired (404 / -32004); re-initializing...")
                reinitialized = True
                self.initialize()
                continue

            if self._is_rate_limited(resp, data):
                wait_s = min(10.0, 1.5 * (attempt + 1))
                self.logger.warn(f"MCP rate limit (429 / -32005); sleeping {wait_s:.1f}s")
                self.sleep_fn(wait_s)
                continue

            if resp.status_code == 409 or (data and data.get("error", {}).get("code") == -32009):
                self.logger.warn("Browser tab active on island (-32009); close tab or wait. Sleeping 5s...")
                self.sleep_fn(5.0)
                continue

            if resp.status_code in (401, 403):
                detail = data["error"]["message"] if data and "error" in data else resp.text
                raise McpClientError(f"MCP auth/permission error ({resp.status_code}): {detail}")

            if data is None:
                raise McpClientError(f"Invalid non-JSON MCP response ({resp.status_code})")

            if "error" in data:
                err = data["error"]
                raise McpClientError(f"JSON-RPC error {err.get('code')}: {err.get('message')}")

            result = data.get("result")
            return result if isinstance(result, dict) else {}

        raise McpClientError(f"MCP request '{method}' failed after retries")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call an MCP tool via tools/call with backoff retry for rate limits & -32009 collisions."""
        for attempt in range(3):
            res = self.request("tools/call", {"name": name, "arguments": arguments or {}})
            if not res.get("isError"):
                return res
            _, _, raw_text = extract_json_payload(res)
            lower = raw_text.lower()
            if "-32009" in lower or "browser tab" in lower or "currently active in a browser" in lower:
                if attempt < 2:
                    self.logger.warn("Browser tab active on island (-32009); sleeping 5s before retry...")
                    self.sleep_fn(5.0)
                    continue
            elif "rate limit" in lower or "slow down" in lower:
                if attempt < 2:
                    self.logger.warn("Server returned rate-limit message; sleeping 2.5s before retry...")
                    self.sleep_fn(2.5)
                    continue
            return res
        return res

    def close(self) -> None:
        """Send DELETE /api/mcp to close the MCP session neatly."""
        try:
            headers = {"Authorization": f"Bearer {self.token}"}
            if self.session_id:
                headers["Mcp-Session-Id"] = self.session_id
            self._client.delete(
                self.endpoint,
                params={"island": self.island} if self.island else None,
                headers=headers,
                timeout=5.0,
            )
            self.logger.info("Closed MCP session cleanly (DELETE /api/mcp).")
        except httpx.HTTPError as exc:
            self.logger.warn(f"Failed to send DELETE /api/mcp on shutdown: {exc}")
        finally:
            self.session_id = None
            self._client.close()


@dataclass
class OllamaReply:
    content: str
    thinking: str
    tool_calls: list[dict[str, Any]]
    raw_message: dict[str, Any]


class OllamaClient:
    """Minimal HTTP client for Ollama's /api/chat endpoint."""

    _THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        num_ctx: int = DEFAULT_NUM_CTX,
        temperature: float = DEFAULT_TEMPERATURE,
        think: bool | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.think = think
        self._client = httpx.Client(timeout=timeout_s)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> OllamaReply:
        """Call Ollama /api/chat and normalize thinking/content/tool_calls."""
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "tools": tools,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
            },
            "messages": messages,
        }
        if self.think is not None:
            payload["think"] = self.think
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message")
        if not isinstance(msg, dict):
            msg = {"role": "assistant", "content": ""}

        raw_content = str(msg.get("content") or "")
        thinking = str(msg.get("thinking") or "").strip()

        if not thinking:
            found = self._THINK_RE.findall(raw_content)
            if found:
                thinking = "\n".join(part.strip() for part in found if part.strip())
        content = self._THINK_RE.sub("", raw_content).strip()

        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            tool_calls = []

        return OllamaReply(
            content=content,
            thinking=thinking,
            tool_calls=tool_calls,
            raw_message=msg,
        )

    def close(self) -> None:
        self._client.close()


class FarmerBot:
    """Sliding-window autonomous farmer loop combining Fermoria MCP + Ollama."""

    def __init__(
        self,
        *,
        mcp: FermoriaMcpClient,
        ollama: OllamaClient,
        logger: LiveLogger,
        memory_file: Path,
        lessons_file: Path | None = None,
        stats_file: Path | None = None,
        trajectory_file: Path | None = None,
        reflect_every: int = DEFAULT_REFLECT_EVERY,
        interval_s: float,
        max_steps: int,
    ) -> None:
        self.mcp = mcp
        self.ollama = ollama
        self.logger = logger
        self.memory_file = memory_file
        base_dir = memory_file.parent
        self.lessons_file = lessons_file or (base_dir / DEFAULT_LESSONS_FILE)
        self.stats_file = stats_file or (base_dir / DEFAULT_STATS_FILE)
        self.trajectory_file = trajectory_file or (base_dir / DEFAULT_TRAJECTORY_FILE)
        self.reflect_every = max(0, reflect_every)
        self.stats = ExperienceTracker(self.stats_file)
        self.interval_s = max(0.5, interval_s)
        self.max_steps = max(1, max_steps)
        self.stop_requested = False
        self._ollama_tools: list[dict[str, Any]] = []
        self.recent_actions: deque[str] = deque(maxlen=10)
        self.seed_economics: dict[str, dict[str, Any]] = {}
        self.catalog_checked: bool = False
        self.mcp.sleep_fn = self._sleep

    def request_stop(self) -> None:
        self.stop_requested = True

    def _sleep(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while not self.stop_requested:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.25, remaining))
        raise BotShutdownError()

    def _read_memory(self) -> str:
        if not self.memory_file.is_file():
            return "(empty)"
        try:
            text = self.memory_file.read_text(encoding="utf-8").strip()
        except OSError:
            return "(unreadable)"
        if not text:
            return "(empty)"
        return text[:MEMORY_MAX_CHARS]

    def _write_memory(self, note: str) -> str:
        trimmed = note.strip()[:MEMORY_MAX_CHARS]
        if self.memory_file.parent and not self.memory_file.parent.exists():
            self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.memory_file.write_text(trimmed, encoding="utf-8")
        return trimmed

    def _read_lessons(self) -> str:
        if not self.lessons_file.is_file():
            return "(none yet — still learning)"
        try:
            text = self.lessons_file.read_text(encoding="utf-8").strip()
        except OSError:
            return "(unreadable)"
        return text[:LESSONS_MAX_CHARS] if text else "(none yet — still learning)"

    def _write_lessons(self, text: str) -> str:
        trimmed = text.strip()[:LESSONS_MAX_CHARS]
        if self.lessons_file.parent and not self.lessons_file.parent.exists():
            self.lessons_file.parent.mkdir(parents=True, exist_ok=True)
        self.lessons_file.write_text(trimmed, encoding="utf-8")
        return trimmed

    def _append_trajectory(self, record: dict[str, Any]) -> None:
        try:
            if self.trajectory_file.parent and not self.trajectory_file.parent.exists():
                self.trajectory_file.parent.mkdir(parents=True, exist_ok=True)
            with self.trajectory_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.logger.warn(f"Failed to append trajectory: {exc}")

    def _reflect(
        self,
        tick_no: int,
        start_coins: int,
        end_coins: int,
        season: Any,
        tick_steps: list[dict[str, Any]],
    ) -> bool:
        current = self._read_lessons()
        if current.startswith("("):
            current = ""
        payload = {
            "current_lessons": current,
            "profit_stats": self.stats.summary_for_prompt(),
            "tick_trace": {
                "tick": tick_no,
                "season": season,
                "start_coins": start_coins,
                "end_coins": end_coins,
                "coins_delta": end_coins - start_coins,
                "steps": tick_steps,
            },
        }
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            reply = self.ollama.chat(messages, tools=[])
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
            self.logger.warn(f"Reflection skipped after error: {exc}")
            return False
        sanitized = _sanitize_lessons(reply.content, fallback=current)
        if not sanitized:
            return False
        if sanitized != current:
            self._write_lessons(sanitized)
            self.logger.learn(sanitized)
        return True

    @staticmethod
    def _compact_status(status: dict[str, Any]) -> dict[str, Any]:
        return {
            "username": status.get("username"),
            "tx": status.get("tx"),
            "ty": status.get("ty"),
            "dir": status.get("dir"),
            "location": status.get("location"),
            "coins": status.get("coins"),
            "load_kg": status.get("load_kg"),
            "capacity_kg": status.get("capacity_kg"),
            "inv": status.get("inv", {}),
            "tools": status.get("tools", {}),
            "house": status.get("house"),
            "plots": status.get("plots", []),
            "buildings": status.get("buildings", []),
            "season": status.get("season"),
            "day": status.get("day"),
            "unread_mail": status.get("unread_mail", 0),
            "orders": status.get("orders", []),
            "tutorial": status.get("tutorial"),
            "recent_chat": status.get("recent_chat", [])[-6:],
            "toasts": status.get("toasts", [])[-4:],
            "notices": status.get("notices", [])[-4:],
        }

    @staticmethod
    def _compact_look(look: dict[str, Any]) -> dict[str, Any]:
        compact = dict(look)
        features = compact.get("features")
        if isinstance(features, list) and len(features) > 25:
            compact["features"] = features[:25]
        return compact

    def _observe(self) -> tuple[dict[str, Any], dict[str, Any]]:
        look_raw = self.mcp.call_tool("look_around", {"radius": 12})
        _, look_parsed, _ = extract_json_payload(look_raw)
        look_data = look_parsed if isinstance(look_parsed, dict) else {}

        status_raw = self.mcp.call_tool("get_status", {})
        _, status_parsed, _ = extract_json_payload(status_raw)
        status_data = status_parsed if isinstance(status_parsed, dict) else {}

        if self.mcp.tools:
            self._ollama_tools = mcp_to_ollama_tools(self.mcp.tools)
        return status_data, look_data

    def _execute_tool(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        if name == "update_memory":
            note = str(args.get("note", ""))
            saved = self._write_memory(note)
            result = {"ok": True, "chars": len(saved), "memory_file": str(self.memory_file)}
            return True, json.dumps(result, ensure_ascii=False)

        # Gentle pacing to stay well below server mutating limit (1/s, burst 3).
        if name not in ("get_status", "look_around"):
            self._sleep(0.9)

        rpc_res = self.mcp.call_tool(name, args)
        ok, parsed, raw_text = extract_json_payload(rpc_res)

        return ok, raw_text if parsed is None else json.dumps(parsed, ensure_ascii=False)

    @staticmethod
    def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args)
                return loaded if isinstance(loaded, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    def run_tick(self, tick_no: int) -> None:
        """Run one sliding-window observation -> model -> tool-execution tick."""
        tick_started_at = time.monotonic()
        status, look = self._observe()

        loc_info = status.get("location") or look.get("location") or {}
        loc_kind = str(loc_info.get("kind", "outdoor"))
        if loc_kind == "indoor":
            loc_kind = f"indoor:{loc_info.get('room_kind', '?')}"

        self.logger.tick(
            tick_no,
            tx=status.get("tx", look.get("tx", "?")),
            ty=status.get("ty", look.get("ty", "?")),
            loc=loc_kind,
            coins=status.get("coins", "?"),
            load=status.get("load_kg", "?"),
            cap=status.get("capacity_kg", "?"),
        )

        raw_coins = status.get("coins")
        start_coins = int(raw_coins) if isinstance(raw_coins, (int, float)) else 0
        prev_coins = start_coins
        if self.stats.coins_start is None:
            self.stats.coins_start = start_coins
            self.stats.coins_last = start_coins

        memory_text = self._read_memory()
        live_sellable, live_seeds = _inventory_buckets(status.get("inv"))
        observation = {
            "tick": tick_no,
            "actionable": _build_actionable(
                status,
                seed_economics=self.seed_economics,
                catalog_checked=self.catalog_checked,
                tick_no=tick_no,
            ),
            "learned_lessons": self._read_lessons(),
            "profit_stats": self.stats.summary_for_prompt(),
            "persistent_memory": memory_text,
            "recent_actions": list(self.recent_actions),
            "status": self._compact_status(status),
            "look_around": self._compact_look(look),
        }

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Fresh island observation (JSON). Decide your next actions for this turn "
                    f"(max {self.max_steps} tool calls):\n"
                    + json.dumps(observation, ensure_ascii=False)
                ),
            },
        ]

        steps_used = 0
        walk_calls = 0
        path_errors = 0
        live_ready: list[dict[str, Any]] = []
        live_dry: list[dict[str, Any]] = []
        tick_steps: list[dict[str, Any]] = []
        tick_errors = 0
        failed_calls: set[str] = set()
        while steps_used < self.max_steps:
            if self.stop_requested:
                raise BotShutdownError()

            reply = self.ollama.chat(messages, self._ollama_tools)
            if reply.thinking:
                self.logger.thought(reply.thinking)
            if reply.content and not reply.tool_calls:
                self.logger.thought(reply.content)

            if not reply.tool_calls:
                break

            messages.append(reply.raw_message)

            executed_any = False
            for tc in reply.tool_calls:
                if self.stop_requested:
                    raise BotShutdownError()
                if steps_used >= self.max_steps:
                    break
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                tool_name = str(fn.get("name") or "").strip()
                if not tool_name:
                    continue
                tool_args = self._parse_tool_args(fn.get("arguments"))

                executed_any = True
                steps_used += 1
                self.logger.tool_call(steps_used, self.max_steps, tool_name, tool_args)
                call_sig = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False, separators=(',', ':'))}"
                if call_sig in failed_calls:
                    ok = False
                    result_json = json.dumps(
                        {
                            "ok": False,
                            "error": "Duplicate failed call blocked in this tick — pick a different action, item, or tile",
                        },
                        ensure_ascii=False,
                    )
                else:
                    try:
                        ok, result_json = self._execute_tool(tool_name, tool_args)
                    except McpClientError as exc:
                        ok = False
                        result_json = json.dumps({"error": str(exc)}, ensure_ascii=False)

                try:
                    parsed_for_log = json.loads(result_json)
                except json.JSONDecodeError:
                    parsed_for_log = None
                display_ok = ok and not (
                    isinstance(parsed_for_log, dict)
                    and (parsed_for_log.get("ok") is False or bool(parsed_for_log.get("error")))
                )
                if tool_name == "move_to":
                    if (
                        not display_ok
                        and isinstance(parsed_for_log, dict)
                        and "No walkable path" in str(parsed_for_log.get("error", ""))
                    ):
                        path_errors += 1
                    elif display_ok and isinstance(parsed_for_log, dict) and (
                        int(parsed_for_log.get("steps_taken") or 0) > 0 or parsed_for_log.get("unstuck")
                    ):
                        path_errors = 0
                if isinstance(parsed_for_log, dict):
                    parsed_for_log = _augment_tool_result(
                        tool_name,
                        tool_args,
                        parsed_for_log,
                        live_sellable,
                        live_seeds,
                        display_ok,
                        path_errors=path_errors,
                        live_ready=live_ready,
                        live_dry=live_dry,
                        seed_economics=self.seed_economics,
                        tick_no=tick_no,
                    )
                    if (
                        display_ok
                        and tool_name == "shop"
                        and tool_args.get("action") == "catalog"
                        and any(
                            isinstance(e, dict) and e.get("category") == "seeds"
                            for e in (parsed_for_log.get("buy_catalog") or [])
                        )
                    ):
                        self.catalog_checked = True
                    result_json = json.dumps(parsed_for_log, ensure_ascii=False)
                if not display_ok:
                    failed_calls.add(call_sig)
                else:
                    if tool_name == "move_to":
                        if isinstance(parsed_for_log, dict) and (
                            int(parsed_for_log.get("steps_taken") or 0) > 0 or parsed_for_log.get("unstuck")
                        ):
                            failed_calls.clear()
                    elif tool_name in ("interact", "shop", "enter_or_leave", "daily_tasks"):
                        failed_calls.clear()
                if tool_name == "move_to":
                    walk_calls += 1
                summary_line = summarize_tool_result(parsed_for_log, result_json)
                self.logger.tool_result(display_ok, summary_line)
                short_args = json.dumps(tool_args, ensure_ascii=False, separators=(",", ":"))[:80]
                status_tag = "OK" if display_ok else "ERR"
                self.recent_actions.append(f"T{tick_no} {tool_name}({short_args}) -> {status_tag} {summary_line[:110]}")

                step_coins_delta = 0
                err_str = ""
                if isinstance(parsed_for_log, dict):
                    if isinstance(parsed_for_log.get("coins_delta"), int):
                        step_coins_delta = parsed_for_log["coins_delta"]
                        if isinstance(parsed_for_log.get("coins"), int):
                            prev_coins = parsed_for_log["coins"]
                    elif isinstance(parsed_for_log.get("coins"), int):
                        new_coins = parsed_for_log["coins"]
                        step_coins_delta = new_coins - prev_coins
                        prev_coins = new_coins
                    if not display_ok:
                        toasts = parsed_for_log.get("toasts")
                        err_raw = (
                            parsed_for_log.get("error")
                            or (toasts[-1] if isinstance(toasts, list) and toasts else "")
                            or summary_line
                        )
                        err_str = str(err_raw)
                elif not display_ok:
                    err_str = summary_line

                self.stats.record_step(
                    tool_name,
                    tool_args,
                    display_ok,
                    step_coins_delta,
                    err_str,
                    quest_bonus=_is_one_time_bonus(parsed_for_log),
                )
                tick_steps.append(
                    {
                        "tool": tool_name,
                        "args": tool_args,
                        "ok": display_ok,
                        "coins_delta": step_coins_delta,
                        "summary": summary_line[:140],
                    }
                )
                if not display_ok:
                    tick_errors += 1

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": result_json,
                    }
                )

            if not executed_any:
                break

        if tick_steps:
            tick_coins_delta = prev_coins - start_coins
            duration_s = max(0.1, time.monotonic() - tick_started_at)
            self.stats.record_tick_end(
                prev_coins,
                tick_coins_delta=tick_coins_delta,
                duration_s=duration_s,
                walk_steps=walk_calls,
                total_steps=len(tick_steps),
            )
            self.stats.save()
            should_reflect = (self.reflect_every > 0) and (
                tick_no % self.reflect_every == 0 or tick_errors >= 3 or abs(tick_coins_delta) >= 40
            )
            reflected = False
            if should_reflect and not self.stop_requested:
                reflected = self._reflect(tick_no, start_coins, prev_coins, status.get("season"), tick_steps)
            self._append_trajectory(
                {
                    "ts": int(time.time()),
                    "tick": tick_no,
                    "start_coins": start_coins,
                    "end_coins": prev_coins,
                    "coins_delta": tick_coins_delta,
                    "start_pos": [status.get("tx"), status.get("ty")],
                    "season": status.get("season"),
                    "steps": tick_steps,
                    "errors": tick_errors,
                    "reflected": reflected,
                }
            )

    def run(self, *, once: bool = False) -> None:
        """Connect to MCP, discover tools, and loop until stopped."""
        self.logger.info(
            f"Connecting to {self.mcp.base_url} (island={self.mcp.island or 'auto'}) "
            f"with Ollama {self.ollama.model} at {self.ollama.base_url}"
        )
        mcp_tools = self.mcp.initialize()
        self._ollama_tools = mcp_to_ollama_tools(mcp_tools)
        tool_names = ", ".join(t["function"]["name"] for t in self._ollama_tools)
        self.logger.info(f"MCP session ready ({self.mcp.session_id}); tools: {tool_names}")

        tick_no = 0
        try:
            while not self.stop_requested:
                tick_no += 1
                try:
                    self.run_tick(tick_no)
                except BotShutdownError:
                    break
                except httpx.HTTPError as exc:
                    self.logger.error(f"HTTP error during tick #{tick_no}: {exc}")
                except McpClientError as exc:
                    self.logger.error(f"MCP error during tick #{tick_no}: {exc}")

                if once or self.stop_requested:
                    break
                self._sleep(self.interval_s)
        except (KeyboardInterrupt, BotShutdownError):
            pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments with fallback defaults from environment / .env."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", default=None, help="Path to .env file")
    pre_ns, _ = pre.parse_known_args(argv)

    if pre_ns.env_file:
        load_dotenv(Path(pre_ns.env_file))
    else:
        load_dotenv(Path(".env"))
        load_dotenv(Path(__file__).resolve().parent / ".env")

    parser = argparse.ArgumentParser(
        description="Autonomous Ollama (qwen3:8b) farmer bot for Fermoria MCP",
    )
    parser.add_argument("--env-file", default=pre_ns.env_file, help="Optional .env file path")
    parser.add_argument("--url", default=os.environ.get("FARM_URL", ""), help="Fermoria base URL (env: FARM_URL)")
    parser.add_argument(
        "--island",
        default=os.environ.get("FARM_ISLAND", ""),
        help="Optional private island key; auto-detected from the token if omitted (env: FARM_ISLAND)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("FARM_MCP_TOKEN", ""),
        help="Personal fm_... MCP bearer token (env: FARM_MCP_TOKEN)",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        help=f"Ollama base URL (default: {DEFAULT_OLLAMA_URL}, env: OLLAMA_URL)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        help=f"Ollama model name (default: {DEFAULT_OLLAMA_MODEL}, env: OLLAMA_MODEL)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.environ.get("BOT_INTERVAL", str(DEFAULT_INTERVAL_S))),
        help=f"Seconds between ticks (default: {DEFAULT_INTERVAL_S})",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(os.environ.get("BOT_MAX_STEPS", str(DEFAULT_MAX_STEPS))),
        help=f"Max tool calls per tick (default: {DEFAULT_MAX_STEPS})",
    )
    parser.add_argument(
        "--memory-file",
        default=os.environ.get("BOT_MEMORY_FILE", DEFAULT_MEMORY_FILE),
        help=f"Persistent diary path (default: {DEFAULT_MEMORY_FILE}, env: BOT_MEMORY_FILE)",
    )
    parser.add_argument(
        "--lessons-file",
        default=os.environ.get("BOT_LESSONS_FILE", DEFAULT_LESSONS_FILE),
        help=f"Reflexion learned playbook path (default: {DEFAULT_LESSONS_FILE}, env: BOT_LESSONS_FILE)",
    )
    parser.add_argument(
        "--stats-file",
        default=os.environ.get("BOT_STATS_FILE", DEFAULT_STATS_FILE),
        help=f"Profit & error stats JSON path (default: {DEFAULT_STATS_FILE}, env: BOT_STATS_FILE)",
    )
    parser.add_argument(
        "--trajectory-file",
        default=os.environ.get("BOT_TRAJECTORY_FILE", DEFAULT_TRAJECTORY_FILE),
        help=f"Trajectory JSONL log path (default: {DEFAULT_TRAJECTORY_FILE}, env: BOT_TRAJECTORY_FILE)",
    )
    parser.add_argument(
        "--reflect-every",
        type=int,
        default=int(os.environ.get("BOT_REFLECT_EVERY", str(DEFAULT_REFLECT_EVERY))),
        help=f"Reflect & update lessons every N ticks (default: {DEFAULT_REFLECT_EVERY}, env: BOT_REFLECT_EVERY)",
    )
    parser.add_argument(
        "--no-reflect",
        action="store_true",
        help="Disable automatic Reflexion learning step",
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        default=os.environ.get("BOT_NO_THINK", "").strip().lower() in ("1", "true", "yes"),
        help="Disable Qwen/thinking mode for much faster ticks and lower GPU load (env: BOT_NO_THINK)",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors in terminal logs")
    parser.add_argument("--once", action="store_true", help="Run a single tick and exit cleanly")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = LiveLogger(use_color=not args.no_color)

    missing = [
        name
        for name, val in (
            ("--url / FARM_URL", args.url),
            ("--token / FARM_MCP_TOKEN", args.token),
        )
        if not str(val).strip()
    ]
    if missing:
        logger.error("Missing required settings: " + ", ".join(missing))
        return 2

    mcp = FermoriaMcpClient(
        base_url=args.url.strip(),
        island=args.island.strip(),
        token=args.token.strip(),
        logger=logger,
    )
    ollama = OllamaClient(
        base_url=args.ollama_url.strip(),
        model=args.model.strip(),
        think=(False if args.no_think else None),
    )
    bot = FarmerBot(
        mcp=mcp,
        ollama=ollama,
        logger=logger,
        memory_file=Path(args.memory_file),
        lessons_file=Path(args.lessons_file),
        stats_file=Path(args.stats_file),
        trajectory_file=Path(args.trajectory_file),
        reflect_every=0 if args.no_reflect else args.reflect_every,
        interval_s=args.interval,
        max_steps=args.max_steps,
    )

    def _handle_sig(signum: int, _frame: Any) -> None:
        if signum == signal.SIGINT and bot.stop_requested:
            raise KeyboardInterrupt
        logger.warn("Shutdown signal received; finishing cleanly (press Ctrl+C again to exit immediately)...")
        bot.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        bot.run(once=args.once)
    except KeyboardInterrupt:
        pass
    finally:
        mcp.close()
        ollama.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

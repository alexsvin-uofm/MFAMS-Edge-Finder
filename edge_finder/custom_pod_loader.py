# ╔══════════════════════════════════════════════════════════════════════════╗
# ║ ▓▒░· MFAMS EDGE FINDER // SAFE CUSTOM POD AUTO-LOADER (`DX-01`)     ·░▒▓ ║
# ║ ──── Drop-In `strategies_custom/*.py` Discovery · Circuit Breaker   ──── ║
# ╚══════════════════════════════════════════════════════════════════════════╝
"""
Drop-In Custom Strategy Pod Auto-Loader & Error-Containment Adapter (`DX-01`).

Allows MFAMS teammates to contribute self-contained strategy pods under
`strategies_custom/*.py` without modifying `edge_finder/__init__.py` (pinned at
`227` exports) or core engine modules:

  1. **Path & Size Sandboxing**:
     - Skips `_`-prefixed files (e.g., `__init__.py`, `_template_custom_pod.py`).
     - Rejects symlinks and any resolved path escaping `custom_pods_dir`.
     - Enforces a `512 KiB` maximum file size cap per pod module.
  2. **Namespace & Collision Guards**:
     - Requires non-empty `STRATEGY_ID: str` (`<= 64` chars, no whitespace).
     - Blocks collisions with core pods (`POD1..POD6`, `AL08_*`, `LIP_*`, etc.)
       and duplicate custom `STRATEGY_ID`s.
     - Respects `ENABLED: bool = True` (`False` skips instantiation cleanly).
     - Verifies `(broker, portfolio)` constructor signature via `inspect.signature`
       and always routes the `RiskGuardian`-wrapped `broker` (never unwrapped).
  3. **Per-Pod Exception Isolation & Circuit Breaker**:
     - `SafeCustomPodAdapter` handles both synchronous and `async def` `on_event`,
       isolating exceptions so a buggy custom pod never crashes `UnifiedEventBus`
       or core pods, and trips a circuit breaker after `max_consecutive_errors = 5`.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field
import importlib.util
import inspect
from pathlib import Path
import sys
from typing import Any, Deque, Dict, List, Optional, Set

from .bus import BookTopology, MarketEvent
from .maker_sim import BrokerPort
from .storage import PortfolioLedger

DEFAULT_CUSTOM_PODS_DIR: Path = Path(__file__).resolve().parent.parent / "strategies_custom"
MAX_CUSTOM_POD_FILE_BYTES: int = 512 * 1024
MAX_STRATEGY_ID_LENGTH: int = 64
DEFAULT_MAX_CONSECUTIVE_ERRORS: int = 5
MAX_RETAINED_POD_ERRORS: int = 50

CORE_RESERVED_STRATEGY_IDS: frozenset[str] = frozenset(
    {
        "POD1_COUNTER_SLATE",
        "POD2_NCAAB_PORTAL",
        "POD2_NCAAB_PORTAL_MAKER",
        "POD3_EARNINGS_MENTION",
        "POD4_WEATHER_ASOS",
        "POD5_TWAP_LADDER",
        "POD6_ALTDATA_CLIFF_MAKER",
        "POD_LIP_SHIELD_REBATE_MAKER",
        "LIP_QUEUE_SHIELDED_MAKER",
        "PHASE1_STATIC_GAP",
        "PHASE2_LEAD_LAG_IMPULSE",
        "SLATE_KELLY_PROBE",
        "RISK_RECYCLER_99C",
        "DESK_LIVE",
    }
)
RESERVED_STRATEGY_ID_PREFIXES: tuple[str, ...] = ("AL08_",)
_CORE_RESERVED_UPPER: frozenset[str] = frozenset(s.upper() for s in CORE_RESERVED_STRATEGY_IDS)


def _is_reserved_strategy_id(
    strategy_id: str,
    extra_reserved: Optional[Set[str]] = None,
) -> bool:
    sid_upper = strategy_id.upper()
    if sid_upper in _CORE_RESERVED_UPPER:
        return True
    if any(sid_upper.startswith(prefix) for prefix in RESERVED_STRATEGY_ID_PREFIXES):
        return True
    if extra_reserved and sid_upper in {str(s).strip().upper() for s in extra_reserved}:
        return True
    return False


def _validate_strategy_id(raw_sid: Any) -> Optional[str]:
    if not isinstance(raw_sid, str):
        return None
    if not raw_sid or raw_sid.strip() != raw_sid:
        return None
    if len(raw_sid) > MAX_STRATEGY_ID_LENGTH:
        return None
    if any(ch.isspace() for ch in raw_sid):
        return None
    return raw_sid


@dataclass(frozen=True)
class CustomPodLoadRecord:
    """Audit record for a single discovered custom strategy pod class or file error."""

    strategy_id: str
    module_name: str
    class_name: str
    file_path: str
    enabled: bool
    status: str  # "LOADED", "SKIPPED_DISABLED", "REJECTED_COLLISION", "ERROR"
    error: Optional[str] = None


class SafeCustomPodAdapter:
    """
    Error-contained `UnifiedEventBus` adapter wrapping a teammate custom strategy pod.

    Supports both synchronous `def on_event(event, state)` and coroutine
    `async def on_event(event, state)` pod methods, captures exceptions per event,
    and latches `circuit_open = True` after `max_consecutive_errors` consecutive failures.
    """

    def __init__(
        self,
        pod: Any,
        strategy_id: str,
        *,
        module_name: str = "",
        class_name: str = "",
        file_path: str = "",
        max_consecutive_errors: int = DEFAULT_MAX_CONSECUTIVE_ERRORS,
    ) -> None:
        if (
            isinstance(max_consecutive_errors, bool)
            or not isinstance(max_consecutive_errors, int)
            or max_consecutive_errors < 1
        ):
            raise ValueError(
                f"max_consecutive_errors must be an int >= 1, got {max_consecutive_errors!r}"
            )
        on_ev = getattr(pod, "on_event", None)
        if not callable(on_ev):
            raise TypeError(f"Custom pod {strategy_id!r} must define a callable on_event(event, state)")

        self.pod = pod
        self.STRATEGY_ID = strategy_id
        self.strategy_id = strategy_id
        self.module_name = module_name
        self.class_name = class_name or type(pod).__name__
        self.file_path = file_path
        self.max_consecutive_errors = int(max_consecutive_errors)

        self.error_count: int = 0
        self.consecutive_errors: int = 0
        self.events_processed: int = 0
        self.circuit_open: bool = False
        self.last_error: Optional[str] = None
        self._recent_errors: Deque[str] = deque(maxlen=MAX_RETAINED_POD_ERRORS)

    @property
    def errors(self) -> List[str]:
        return list(self._recent_errors)

    def reset_circuit(self) -> None:
        """Manually resets the per-pod circuit breaker after operator inspection."""
        self.consecutive_errors = 0
        self.circuit_open = False

    async def on_event(self, event: MarketEvent, state: BookTopology) -> None:
        """Dispatches `(event, state)` to the wrapped pod with exception isolation."""
        if self.circuit_open:
            return
        try:
            fn = getattr(self.pod, "on_event")
            if inspect.iscoroutinefunction(fn):
                await fn(event, state)
            else:
                res = fn(event, state)
                if inspect.isawaitable(res):
                    await res
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self.error_count += 1
            self.consecutive_errors += 1
            self.last_error = err_msg
            self._recent_errors.append(err_msg)
            if self.consecutive_errors >= self.max_consecutive_errors:
                self.circuit_open = True
            return

        self.consecutive_errors = 0
        self.events_processed += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "module_name": self.module_name,
            "class_name": self.class_name,
            "file_path": self.file_path,
            "events_processed": self.events_processed,
            "error_count": self.error_count,
            "consecutive_errors": self.consecutive_errors,
            "max_consecutive_errors": self.max_consecutive_errors,
            "circuit_open": self.circuit_open,
            "last_error": self.last_error,
        }


@dataclass
class CustomPodDiscoveryResult:
    """Aggregated outcome of `discover_and_instantiate_custom_pods`."""

    directory: str
    records: List[CustomPodLoadRecord] = field(default_factory=list)
    adapters: List[SafeCustomPodAdapter] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def _bind_pod_constructor(
    cls: type,
    broker: BrokerPort,
    portfolio: PortfolioLedger,
) -> inspect.BoundArguments:
    """
    Validates `(broker, portfolio)` instantiation via `inspect.signature` before calling `cls`.
    Supports positional, keyword, and keyword-only `(broker, portfolio)` signatures.
    """
    sig = inspect.signature(cls)
    params = sig.parameters
    has_named = (
        "broker" in params
        and "portfolio" in params
        and params["broker"].kind != inspect.Parameter.POSITIONAL_ONLY
        and params["portfolio"].kind != inspect.Parameter.POSITIONAL_ONLY
    )
    if has_named:
        try:
            return sig.bind(broker=broker, portfolio=portfolio)
        except TypeError:
            pass
    return sig.bind(broker, portfolio)


def _validate_on_event_signature(cls: type) -> None:
    on_ev = getattr(cls, "on_event", None)
    if not callable(on_ev):
        raise TypeError(f"{cls.__name__}.on_event must be callable")
    sig = inspect.signature(on_ev)
    is_static = isinstance(inspect.getattr_static(cls, "on_event", None), staticmethod)
    if is_static:
        sig.bind(None, None)
    else:
        sig.bind(None, None, None)


def discover_and_instantiate_custom_pods(
    broker: BrokerPort,
    portfolio: PortfolioLedger,
    custom_pods_dir: Optional[Path] = None,
    *,
    reserved_strategy_ids: Optional[Set[str]] = None,
) -> CustomPodDiscoveryResult:
    """
    Safely discovers, validates, and instantiates custom strategy pods from `strategies_custom/*.py`.

    Always passes `broker` as provided (must be `RiskGuardian`-wrapped in production/shadow
    runners) and `portfolio` to each enabled pod class.
    """
    raw_dir = DEFAULT_CUSTOM_PODS_DIR if custom_pods_dir is None else Path(custom_pods_dir)
    if raw_dir.is_symlink():
        msg = f"Rejected custom pods directory symlink: {raw_dir}"
        return CustomPodDiscoveryResult(directory=str(raw_dir), errors=[msg])

    custom_dir = raw_dir.resolve()
    if not raw_dir.exists() or not custom_dir.is_dir():
        return CustomPodDiscoveryResult(directory=str(custom_dir))

    records: List[CustomPodLoadRecord] = []
    adapters: List[SafeCustomPodAdapter] = []
    errors: List[str] = []
    seen_strategy_ids: Set[str] = set()

    for entry in sorted(custom_dir.glob("*.py")):
        if entry.name.startswith("_") or entry.stem.startswith("_"):
            continue

        mod_name = f"mfams_custom_pod_{entry.stem}"

        if entry.is_symlink():
            msg = f"Rejected symlink custom pod file: {entry}"
            errors.append(msg)
            records.append(
                CustomPodLoadRecord(
                    strategy_id="",
                    module_name=mod_name,
                    class_name="",
                    file_path=str(entry),
                    enabled=False,
                    status="ERROR",
                    error=msg,
                )
            )
            continue

        try:
            resolved_file = entry.resolve()
        except OSError as exc:
            msg = f"Failed to resolve custom pod path {entry}: {exc}"
            errors.append(msg)
            records.append(
                CustomPodLoadRecord(
                    strategy_id="",
                    module_name=mod_name,
                    class_name="",
                    file_path=str(entry),
                    enabled=False,
                    status="ERROR",
                    error=msg,
                )
            )
            continue

        if not resolved_file.is_relative_to(custom_dir):
            msg = f"Rejected path traversal outside custom_pods_dir: {entry} -> {resolved_file}"
            errors.append(msg)
            records.append(
                CustomPodLoadRecord(
                    strategy_id="",
                    module_name=mod_name,
                    class_name="",
                    file_path=str(entry),
                    enabled=False,
                    status="ERROR",
                    error=msg,
                )
            )
            continue

        if not resolved_file.is_file():
            continue

        try:
            file_size = resolved_file.stat().st_size
        except OSError as exc:
            msg = f"Failed to stat custom pod {entry.name}: {exc}"
            errors.append(msg)
            records.append(
                CustomPodLoadRecord(
                    strategy_id="",
                    module_name=mod_name,
                    class_name="",
                    file_path=str(resolved_file),
                    enabled=False,
                    status="ERROR",
                    error=msg,
                )
            )
            continue

        if file_size > MAX_CUSTOM_POD_FILE_BYTES:
            msg = (
                f"Rejected custom pod {entry.name}: size {file_size} bytes exceeds "
                f"{MAX_CUSTOM_POD_FILE_BYTES} byte limit"
            )
            errors.append(msg)
            records.append(
                CustomPodLoadRecord(
                    strategy_id="",
                    module_name=mod_name,
                    class_name="",
                    file_path=str(resolved_file),
                    enabled=False,
                    status="ERROR",
                    error=msg,
                )
            )
            continue

        try:
            spec = importlib.util.spec_from_file_location(mod_name, resolved_file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create module spec for {resolved_file}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        except Exception as exc:
            sys.modules.pop(mod_name, None)
            msg = f"Failed importing custom pod {entry.name}: {type(exc).__name__}: {exc}"
            errors.append(msg)
            records.append(
                CustomPodLoadRecord(
                    strategy_id="",
                    module_name=mod_name,
                    class_name="",
                    file_path=str(resolved_file),
                    enabled=False,
                    status="ERROR",
                    error=msg,
                )
            )
            continue

        for obj in list(vars(mod).values()):
            if not isinstance(obj, type) or obj.__module__ != mod.__name__:
                continue

            has_sid_attr = "STRATEGY_ID" in obj.__dict__ or hasattr(obj, "STRATEGY_ID")
            has_on_event_attr = callable(getattr(obj, "on_event", None))
            if not has_sid_attr and not has_on_event_attr:
                continue

            raw_sid = getattr(obj, "STRATEGY_ID", None)
            sid = _validate_strategy_id(raw_sid)
            raw_enabled = getattr(obj, "ENABLED", True)
            enabled = False if raw_enabled is False else bool(raw_enabled)

            if sid is None:
                msg = (
                    f"{entry.name}:{obj.__name__} invalid STRATEGY_ID {raw_sid!r} "
                    f"(must be non-empty str <= {MAX_STRATEGY_ID_LENGTH} chars with no whitespace)"
                )
                errors.append(msg)
                records.append(
                    CustomPodLoadRecord(
                        strategy_id=str(raw_sid or ""),
                        module_name=mod_name,
                        class_name=obj.__name__,
                        file_path=str(resolved_file),
                        enabled=enabled,
                        status="ERROR",
                        error=msg,
                    )
                )
                continue

            if not enabled:
                records.append(
                    CustomPodLoadRecord(
                        strategy_id=sid,
                        module_name=mod_name,
                        class_name=obj.__name__,
                        file_path=str(resolved_file),
                        enabled=False,
                        status="SKIPPED_DISABLED",
                        error=None,
                    )
                )
                continue

            sid_upper = sid.upper()
            if _is_reserved_strategy_id(sid, extra_reserved=reserved_strategy_ids):
                msg = f"{entry.name}:{obj.__name__} STRATEGY_ID {sid!r} collides with reserved core ID"
                errors.append(msg)
                records.append(
                    CustomPodLoadRecord(
                        strategy_id=sid,
                        module_name=mod_name,
                        class_name=obj.__name__,
                        file_path=str(resolved_file),
                        enabled=True,
                        status="REJECTED_COLLISION",
                        error=msg,
                    )
                )
                continue

            if sid_upper in seen_strategy_ids:
                msg = f"{entry.name}:{obj.__name__} duplicate custom STRATEGY_ID {sid!r}"
                errors.append(msg)
                records.append(
                    CustomPodLoadRecord(
                        strategy_id=sid,
                        module_name=mod_name,
                        class_name=obj.__name__,
                        file_path=str(resolved_file),
                        enabled=True,
                        status="REJECTED_COLLISION",
                        error=msg,
                    )
                )
                continue

            try:
                _validate_on_event_signature(obj)
                bound = _bind_pod_constructor(obj, broker, portfolio)
                pod_instance = obj(*bound.args, **bound.kwargs)
                adapter = SafeCustomPodAdapter(
                    pod_instance,
                    sid,
                    module_name=mod_name,
                    class_name=obj.__name__,
                    file_path=str(resolved_file),
                )
            except Exception as exc:
                msg = (
                    f"{entry.name}:{obj.__name__} ({sid}) instantiation failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                errors.append(msg)
                records.append(
                    CustomPodLoadRecord(
                        strategy_id=sid,
                        module_name=mod_name,
                        class_name=obj.__name__,
                        file_path=str(resolved_file),
                        enabled=True,
                        status="ERROR",
                        error=msg,
                    )
                )
                continue

            seen_strategy_ids.add(sid_upper)
            adapters.append(adapter)
            records.append(
                CustomPodLoadRecord(
                    strategy_id=sid,
                    module_name=mod_name,
                    class_name=obj.__name__,
                    file_path=str(resolved_file),
                    enabled=True,
                    status="LOADED",
                    error=None,
                )
            )

    return CustomPodDiscoveryResult(
        directory=str(custom_dir),
        records=records,
        adapters=adapters,
        errors=errors,
    )


def _extract_class_metadata_ast(node: ast.ClassDef) -> Optional[Dict[str, Any]]:
    """Extracts `STRATEGY_ID`, `ENABLED`, and `on_event` metadata from a ClassDef AST node."""
    has_sid = False
    raw_sid: Any = None
    enabled: bool = True
    has_on_event = False
    is_async = False

    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if target.id == "STRATEGY_ID":
                        has_sid = True
                        if isinstance(stmt.value, ast.Constant):
                            raw_sid = stmt.value.value
                    elif target.id == "ENABLED" and isinstance(stmt.value, ast.Constant):
                        if isinstance(stmt.value.value, bool):
                            enabled = stmt.value.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == "STRATEGY_ID":
                has_sid = True
                if isinstance(stmt.value, ast.Constant):
                    raw_sid = stmt.value.value
            elif stmt.target.id == "ENABLED" and isinstance(stmt.value, ast.Constant):
                if isinstance(stmt.value.value, bool):
                    enabled = stmt.value.value
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "on_event":
            has_on_event = True
            is_async = isinstance(stmt, ast.AsyncFunctionDef)

    if not has_sid and not has_on_event:
        return None

    return {
        "class_name": node.name,
        "raw_sid": raw_sid,
        "enabled": enabled,
        "has_on_event": has_on_event,
        "is_async": is_async,
        "docstring": (ast.get_docstring(node) or "").splitlines()[0] if ast.get_docstring(node) else "",
    }


def inspect_custom_pods_metadata(
    custom_pods_dir: Optional[Path] = None,
    *,
    reserved_strategy_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Pure AST metadata inspector for `strategies_custom/*.py` (zero code execution).
    Used by `run_cockpit.py shadow --list-custom-pods` without instantiating brokers.
    """
    raw_dir = DEFAULT_CUSTOM_PODS_DIR if custom_pods_dir is None else Path(custom_pods_dir)
    if raw_dir.is_symlink() or not raw_dir.exists():
        return []
    custom_dir = raw_dir.resolve()
    if not custom_dir.is_dir():
        return []

    results: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    for entry in sorted(custom_dir.glob("*.py")):
        if entry.name.startswith("_") or entry.stem.startswith("_"):
            continue
        mod_name = f"mfams_custom_pod_{entry.stem}"

        if entry.is_symlink():
            results.append(
                {
                    "strategy_id": "",
                    "class_name": "",
                    "module_name": mod_name,
                    "file_name": entry.name,
                    "file_path": str(entry),
                    "enabled": False,
                    "has_on_event": False,
                    "is_async": False,
                    "status": "ERROR",
                    "error": f"Rejected symlink custom pod file: {entry}",
                    "docstring": "",
                }
            )
            continue

        try:
            resolved_file = entry.resolve()
        except OSError as exc:
            results.append(
                {
                    "strategy_id": "",
                    "class_name": "",
                    "module_name": mod_name,
                    "file_name": entry.name,
                    "file_path": str(entry),
                    "enabled": False,
                    "has_on_event": False,
                    "is_async": False,
                    "status": "ERROR",
                    "error": f"Path resolution failed: {exc}",
                    "docstring": "",
                }
            )
            continue

        if not resolved_file.is_relative_to(custom_dir):
            results.append(
                {
                    "strategy_id": "",
                    "class_name": "",
                    "module_name": mod_name,
                    "file_name": entry.name,
                    "file_path": str(entry),
                    "enabled": False,
                    "has_on_event": False,
                    "is_async": False,
                    "status": "ERROR",
                    "error": f"Rejected path traversal outside custom_pods_dir: {entry}",
                    "docstring": "",
                }
            )
            continue

        if not resolved_file.is_file():
            continue

        try:
            file_size = resolved_file.stat().st_size
            if file_size > MAX_CUSTOM_POD_FILE_BYTES:
                results.append(
                    {
                        "strategy_id": "",
                        "class_name": "",
                        "module_name": mod_name,
                        "file_name": entry.name,
                        "file_path": str(resolved_file),
                        "enabled": False,
                        "has_on_event": False,
                        "is_async": False,
                        "status": "ERROR",
                        "error": f"File size {file_size} exceeds {MAX_CUSTOM_POD_FILE_BYTES} bytes",
                        "docstring": "",
                    }
                )
                continue
            source = resolved_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(resolved_file))
        except Exception as exc:
            results.append(
                {
                    "strategy_id": "",
                    "class_name": "",
                    "module_name": mod_name,
                    "file_name": entry.name,
                    "file_path": str(resolved_file),
                    "enabled": False,
                    "has_on_event": False,
                    "is_async": False,
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                    "docstring": "",
                }
            )
            continue

        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            meta = _extract_class_metadata_ast(node)
            if meta is None:
                continue

            sid = _validate_strategy_id(meta["raw_sid"])
            enabled = bool(meta["enabled"])
            has_on_event = bool(meta["has_on_event"])
            err: Optional[str] = None

            if sid is None:
                status = "ERROR"
                err = (
                    f"Invalid STRATEGY_ID {meta['raw_sid']!r} "
                    f"(must be non-empty str <= {MAX_STRATEGY_ID_LENGTH} chars with no whitespace)"
                )
            elif not enabled:
                status = "SKIPPED_DISABLED"
            elif _is_reserved_strategy_id(sid, extra_reserved=reserved_strategy_ids):
                status = "REJECTED_COLLISION"
                err = f"STRATEGY_ID {sid!r} collides with reserved core ID"
            elif sid.upper() in seen_ids:
                status = "REJECTED_COLLISION"
                err = f"Duplicate STRATEGY_ID {sid!r}"
            elif not has_on_event:
                status = "ERROR"
                err = f"{node.name} missing on_event(self, event, state)"
            else:
                status = "READY"
                seen_ids.add(sid.upper())

            results.append(
                {
                    "strategy_id": sid or str(meta["raw_sid"] or ""),
                    "class_name": meta["class_name"],
                    "module_name": mod_name,
                    "file_name": entry.name,
                    "file_path": str(resolved_file),
                    "enabled": enabled,
                    "has_on_event": has_on_event,
                    "is_async": bool(meta["is_async"]),
                    "status": status,
                    "error": err,
                    "docstring": meta["docstring"],
                }
            )

    return results

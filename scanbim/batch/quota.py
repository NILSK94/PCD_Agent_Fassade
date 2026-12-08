"""Translate provider diagnostics into a retry deadline for a batch attempt."""
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
import json
import re
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


LIMIT = re.compile(
    r"usage[_ ]limit(?:[_ ](?:reached|exceeded))?|hit your [^\n]{0,40}limit|"
    r"rate[_ -]?limit(?:ed)?|too many requests|account_quota|tokens per minute|"
    r"(?:http|api error)\s*429|\bquota (?:exceeded|exhausted)\b",
    re.I,
)
PERMANENT = re.compile(
    r"insufficient[_ ](?:quota|balance|credits)|billing(?:_hard_limit| error)|"
    r"payment required|credit balance is too low|model_not_found|invalid_api_key|http\s*402", re.I,
)
RESET = re.compile(
    r"(?:resets?|try again)\s+(?:at\s+)?(?:(?P<date>[A-Za-z]{3,9}\s+\d{1,2}),?\s+)?"
    r"(?P<h>\d{1,2})(?::(?P<m>\d\d))?\s*(?P<ampm>am|pm)?\s*(?:\((?P<tz>[^)]+)\))?", re.I,
)


def _reset_time(value):
    if isinstance(value, str) and not value.replace(".", "", 1).isdigit():
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            try:
                return parsedate_to_datetime(value).timestamp()
            except (ValueError, OverflowError, TypeError):
                return None
    if isinstance(value, (int, float, str)):
        stamp = float(value)
        return stamp / 1000 if stamp >= 10**12 else stamp
    return None


class QuotaSignal:
    def __init__(self):
        self.limited = False
        self.permanent = False
        self.reset_at = None
        self.structured_reset = False

    def _set_reset(self, stamp):
        if stamp is not None and stamp > time.time():
            self.reset_at = max(stamp, self.reset_at or 0)

    def diagnostic(self, value):
        if isinstance(value, list):
            for item in value:
                self.diagnostic(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                key = key.replace("-", "_").lower()
                if key in {"resetsat", "resets_at", "reset_at", "retry_at", "rate_limit_reset"}:
                    self._set_reset(_reset_time(item))
                elif key in {"retryafter", "retry_after", "retry_after_seconds", "resets_in_seconds"}:
                    if str(item).replace(".", "", 1).isdigit():
                        self._set_reset(time.time() + float(item))
                    else:
                        self._set_reset(_reset_time(item))
                elif key in {"status", "status_code", "http_status", "code"} and str(item) == "429":
                    self.limited = True
                else:
                    self.diagnostic(item)
        elif isinstance(value, str):
            if value.lstrip().startswith("{"):
                try:
                    decoded = json.loads(value)
                except ValueError:
                    pass
                else:
                    self.diagnostic(decoded)
                    return
            self.permanent |= bool(PERMANENT.search(value))
            self.limited |= bool(LIMIT.search(value))
            match = RESET.search(value)
            if not self.structured_reset and match and (match["m"] or match["ampm"]):
                try:
                    zone = ZoneInfo(match["tz"]) if match["tz"] else None
                    now = datetime.now(zone)
                    hour = int(match["h"])
                    if match["ampm"]:
                        hour = hour % 12 + 12 * (match["ampm"].lower() == "pm")
                    target = now.replace(hour=hour, minute=int(match["m"] or 0), second=0, microsecond=0)
                    if match["date"]:
                        month, day = match["date"].split()
                        date = datetime.strptime(f"{month[:3]} {day} {now.year}", "%b %d %Y")
                        target = target.replace(month=date.month, day=date.day)
                        if target <= now and target.month < now.month:
                            target = target.replace(year=now.year + 1)
                    elif now - timedelta(hours=1) < target <= now:
                        # The provider still names the reset time a few seconds after it: retry shortly, not tomorrow.
                        target = now + timedelta(seconds=60)
                    elif target <= now:
                        target += timedelta(days=1)
                    self._set_reset(target.timestamp())
                except (ValueError, ZoneInfoNotFoundError):
                    pass

    def event(self, event):
        kind = event.get("type")
        if kind == "rate_limit_event":
            info = event.get("rate_limit_info") or {}
            if info.get("status") == "rejected":
                self.limited = True
                # A rejection can include longer windows with quota still available.
                windows = info.get("unifiedWindows") or {}
                resets = [info.get("resetsAt")]
                resets.extend(window.get("resetsAt") for window in windows.values()
                              if isinstance(window, dict) and window.get("status") == "rejected")
                stamps = [stamp for reset in resets if (stamp := _reset_time(reset)) is not None]
                if stamps:
                    if not self.structured_reset:
                        self.reset_at = None
                        self.structured_reset = True
                    for stamp in stamps:
                        self._set_reset(stamp)
        elif kind in ("error", "turn.failed"):
            self.diagnostic(event)
        elif kind in ("final", "turn_end"):
            self.diagnostic(event.get("reason"))
        elif kind == "assistant" and event.get("error"):
            self.diagnostic(event["error"])
            self.diagnostic((event.get("message") or {}).get("content"))
        elif kind == "result" and (event.get("is_error") or event.get("subtype") != "success"):
            self.diagnostic(event.get("errors"))
            self.diagnostic(event.get("result"))

    def retry_at(self, attempt):
        if self.limited and not self.permanent:
            now = time.time()
            return max(self.reset_at + 5, now + 5) if self.reset_at else now + min(900, 60 * 2**min(attempt, 4))
        return None

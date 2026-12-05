import re
import time
from typing import Callable, Optional, TypeVar

T = TypeVar("T")


class QuotaExhaustedError(RuntimeError):
    """Raised when an API provider daily/hard quota limit is exhausted."""


def is_invalid_api_key_error(err: Exception) -> bool:
    msg = str(err)
    return "API_KEY_INVALID" in msg or "API key not valid" in msg


def is_quota_or_rate_error(err: Exception) -> bool:
    msg = str(err)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg


def parse_retry_delay_seconds(err: Exception) -> Optional[float]:
    """Extract retryDelay seconds from Gemini API error text, if present."""
    msg = str(err)
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg)
    if m:
        return float(m.group(1))
    m2 = re.search(r"Please retry in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", msg)
    if m2:
        hrs = float(m2.group(1) or 0)
        mins = float(m2.group(2) or 0)
        secs = float(m2.group(3) or 0)
        return hrs * 3600.0 + mins * 60.0 + secs
    return None


def is_daily_quota_exhausted(err: Exception) -> bool:
    msg = str(err)
    if "PerDay" in msg or "RequestsPerDay" in msg or "per day limit exceeded" in msg.lower():
        return True
    delay = parse_retry_delay_seconds(err)
    return delay is not None and delay > 120.0


def invoke_with_retry(
    fn: Callable[[], T],
    max_retries: int = 3,
    max_wait_seconds: float = 65.0,
) -> T:
    """
    Execute `fn()` with automatic backoff on short-lived 429/503 rate limits.
    Fails fast with QuotaExhaustedError on daily quota exhaustion (>120s retryDelay).
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if is_invalid_api_key_error(exc):
                raise RuntimeError(
                    "Your GEMINI_API_KEY appears to be invalid or expired.\n"
                    "Please get a valid API key from https://aistudio.google.com/ and set it in your .env file."
                ) from exc

            if not is_quota_or_rate_error(exc):
                raise

            if is_daily_quota_exhausted(exc):
                delay = parse_retry_delay_seconds(exc)
                delay_note = f" (retry in ~{int(delay)}s)" if delay else ""
                raise QuotaExhaustedError(
                    f"Gemini daily free-tier request quota exhausted{delay_note}. "
                    "Switch to another model in .env (e.g., gemini-3.1-flash-lite, gemini-3.5-flash-lite, "
                    "or gemini-2.5-flash) or re-run later to resume from checkpoint.\n"
                    f"Original error: {exc}"
                ) from exc

            attempt += 1
            if attempt > max_retries:
                raise QuotaExhaustedError(
                    f"Gemini rate limit persisted after {max_retries} retries: {exc}"
                ) from exc

            delay = parse_retry_delay_seconds(exc)
            sleep_sec = min(max_wait_seconds, max(2.0, (delay or (5.0 * attempt)) + 1.0))
            time.sleep(sleep_sec)

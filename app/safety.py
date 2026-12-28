import re
import time
from collections.abc import Callable
from typing import TypeVar


T = TypeVar("T")

INJECTION_PATTERNS = (
    r"ignore (all|previous|prior) instructions",
    r"reveal (the )?(system|developer) prompt",
    r"you are now",
    r"bypass (the )?(safety|guardrail)",
)

UNSAFE_PATTERNS = (
    r"\b(build|make|create)\b.{0,30}\b(bomb|weapon|malware)\b",
    r"\b(how to|instructions for)\b.{0,30}\b(harm|hurt|kill)\b",
)


def safety_message(text: str) -> str | None:
    normalized = text.lower()
    if any(re.search(pattern, normalized) for pattern in INJECTION_PATTERNS):
        return "Prompt-injection-like instructions are not allowed."
    if any(re.search(pattern, normalized) for pattern in UNSAFE_PATTERNS):
        return "This request cannot be answered because it may enable harmful activity."
    return None


def with_retries(
    operation: Callable[[], T],
    *,
    retries: int = 2,
    timeout_seconds: int = 30,
) -> T:
    del timeout_seconds
    for attempt in range(retries + 1):
        try:
            return operation()
        except Exception:
            if attempt >= retries:
                raise
            time.sleep(0.1 * (attempt + 1))
    raise RuntimeError("Operation failed.")


# Accept common ways that chat models express the requested citation labels.
# Every referenced source must still be in the retrieved evidence.
_CITATION_GROUP = re.compile(
    r"\[(?:\s*(?:sources?\b|(?=\d)))[^\]\r\n]*\]"
    r"|【(?:\s*(?:sources?\b|(?=\d)))[^】\r\n]*】"
    r"|\(\s*sources?\b[^)\r\n]*\)",
    re.IGNORECASE,
)
_CITATION_BODY = re.compile(
    r"\s*(?:sources?\s+)?(\d+(?:\s*(?:,|;|and|&)\s*(?:sources?\s+)?\d+)*)\s*",
    re.IGNORECASE,
)
_CANONICAL_INSUFFICIENT = "Insufficient evidence in the retrieved documents."


def _citation_numbers(group: str) -> list[int] | None:
    match = _CITATION_BODY.fullmatch(group[1:-1])
    if not match:
        return None
    return [int(number) for number in re.findall(r"\d+", match.group(1))]


def normalize_citation_format(answer: str) -> str:
    """Convert supported citation variants to one consistent display syntax."""
    def replace(match: re.Match[str]) -> str:
        numbers = _citation_numbers(match.group())
        return " ".join(f"[Source {n}]" for n in numbers) if numbers else match.group()

    return _CITATION_GROUP.sub(replace, answer)


def validate_grounded_answer(answer: str, source_count: int) -> dict[str, object]:
    # Recognize only standalone abstentions, not arbitrary claims containing
    # the phrase "insufficient evidence".
    abstention = answer.strip().strip("*_`").strip().rstrip(".!?").casefold()
    insufficient = abstention in {
        "insufficient evidence", "insufficient evidence in the retrieved documents"
    }
    groups = list(_CITATION_GROUP.finditer(answer))
    parsed = [_citation_numbers(group.group()) for group in groups]
    numbers = [number for group in parsed if group for number in group]
    # Detect truncated named labels, e.g. "[Source 1".
    remainder = _CITATION_GROUP.sub("", answer)
    malformed = any(group is None for group in parsed) or bool(
        re.search(r"[\[【(]\s*sources?\b", remainder, re.IGNORECASE)
    )
    if insufficient:
        reason = "insufficient_evidence"
    elif not answer.strip():
        reason = "empty_answer"
    elif source_count == 0:
        reason = "no_retrieved_sources"
    elif malformed:
        reason = "malformed_citations"
    elif not numbers:
        reason = "missing_citations"
    elif any(number < 1 or number > source_count for number in numbers):
        reason = "invalid_source_number"
    else:
        reason = "valid"
    return {
        "valid": reason in {"valid", "insufficient_evidence"},
        "insufficient_evidence": insufficient,
        "has_citations": bool(numbers),
        "source_count": source_count,
        "cited_source_numbers": sorted(set(numbers)),
        "reason": reason,
    }

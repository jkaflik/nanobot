"""State and Block Kit projection for one Slack turn."""

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from html import escape
from typing import Any, Literal

from nanobot.bus.events import OutboundMessage
from nanobot.bus.outbound_events import ProgressEvent
from nanobot.events import AgentEvent, RetryStatusEvent

SHOW_PROGRESS_AFTER = 2.0
COALESCE_PROGRESS_FOR = 0.35

_ToolStatus = Literal["running", "complete", "error", "interrupted"]
_TOOL_PHASES: dict[str, _ToolStatus] = {
    "start": "running", "end": "complete", "error": "error",
}


@dataclass(frozen=True)
class ProgressFlush(AgentEvent):
    """Deliver a batched update in the same queue as the answer."""


@dataclass(frozen=True)
class ProgressSummary:
    title: str
    rows: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(escape(line, quote=False) for line in (self.title, *self.rows))

    def block(self, *, collapsible: bool) -> dict[str, Any]:
        if not self.rows or not collapsible:
            return {
                "type": "section",
                "text": {"type": "plain_text", "text": "\n".join((self.title, *self.rows))[:3000]},
            }
        return {
            "type": "container",
            "title": {"type": "plain_text", "text": self.title},
            "is_collapsible": True,
            "default_collapsed": True,
            "child_blocks": [{
                "type": "rich_text",
                "elements": [{
                    "type": "rich_text_list",
                    "style": "bullet",
                    "elements": [{
                        "type": "rich_text_section",
                        "elements": [{"type": "text", "text": row}],
                    } for row in self.rows],
                }],
            }],
        }


def _status_counts(counts: Counter[_ToolStatus]) -> str:
    return " · ".join(
        f"{count} {'errors' if status == 'error' and count > 1 else status}"
        for status, count in counts.items()
    )


@dataclass
class SlackTurn:
    thread_ts: str | None
    channel_type: str
    visible_at: float
    initiator_user_id: str | None = None
    calls: dict[str, tuple[str, _ToolStatus]] = field(default_factory=dict)
    message_ts: str | None = None
    last_progress: tuple[ProgressSummary, str] | None = None
    use_container: bool = True
    flush_task: asyncio.Task[None] | None = None
    flush_event: ProgressFlush | None = None
    narration: str = ""
    retrying: bool = False
    recovered: bool = False
    waiting_for_reply: bool = False
    waiting_message: tuple[OutboundMessage, ProgressSummary | None] | None = None
    response_sent: bool = False
    response_merged: bool = False
    native_processing: bool = False
    native_stop_requested: bool = False
    outcome: str | None = None

    def cancel_flush(self) -> None:
        if self.flush_task is not None:
            self.flush_task.cancel()
        self.flush_task = None
        self.flush_event = None

    def observe(self, event: ProgressEvent | RetryStatusEvent) -> bool:
        """Record delivered facts and return whether the first error should show immediately."""
        if isinstance(event, RetryStatusEvent):
            self.retrying = event.state == "waiting"
            self.recovered |= event.state == "recovered"
            return False
        if event.content:
            self.narration = event.content
        new_error = False
        for item in event.tool_events or ():
            call_id, name, phase = item.get("call_id"), item.get("name"), item.get("phase")
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                continue
            if not isinstance(phase, str) or (status := _TOOL_PHASES.get(phase)) is None:
                continue
            previous = self.calls.get(call_id)
            if previous is not None and status == "running":
                continue
            new_error |= status == "error" and previous != (name, status)
            self.calls[call_id] = (name, status)
        return new_error

    def interrupt_running_calls(self) -> None:
        for call_id, (name, status) in self.calls.items():
            if status == "running":
                self.calls[call_id] = (name, "interrupted")

    def summarize(self, *, outcome: str | None = None, asks_for_reply: bool = False) -> ProgressSummary:
        counts: Counter[_ToolStatus] = Counter()
        by_name: dict[str, Counter[_ToolStatus]] = {}
        for name, status in self.calls.values():
            counts[status] += 1
            by_name.setdefault(name, Counter())[status] += 1

        rows: list[str] = []
        size = 0
        for name, tool_counts in by_name.items():
            row = f"{name[:120]} ×{tool_counts.total()} — {_status_counts(tool_counts)}"
            size += len(escape(row, quote=False)) + 1
            if size > 2600:
                rows.append(f"+{len(by_name) - len(rows)} more tools")
                break
            rows.append(row)

        headings: list[str] = []
        if counts:
            total = counts.total()
            headings.append(f"Tools · {total} {'call' if total == 1 else 'calls'} · {_status_counts(counts)}")
        if outcome == "cancelled":
            headings.append("Stopped")
        elif outcome == "failed":
            headings.append("Turn failed")
        elif self.waiting_for_reply or asks_for_reply:
            headings.append("Waiting for your reply")
        elif outcome == "completed" and self.recovered:
            headings.append("Completed after retry")
        elif not outcome and self.retrying:
            headings.append("Retrying…")
        return ProgressSummary(" · ".join(headings) or ("Completed" if outcome else "Working…"), tuple(rows))

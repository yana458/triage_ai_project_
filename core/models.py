"""Modelos de dominio.

Define estructuras (dataclasses) y enums: Paciente, prioridades y utilidades relacionadas."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from enum import Enum
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
import re
import uuid


# -----------------------------
# Priority / Triage levels
# -----------------------------
class Priority(str, Enum):
    EMERGENCY = "EMERGENCY"        # 🟥
    VERY_URGENT = "VERY_URGENT"    # 🟧
    URGENT = "URGENT"              # 🟨
    LOW = "LOW"                    # 🟩

    @property
    def label_es(self) -> str:
        return {
            Priority.EMERGENCY: "Emergencia",
            Priority.VERY_URGENT: "Muy urgente",
            Priority.URGENT: "Urgente",
            Priority.LOW: "Poco urgente",
        }[self]

    @property
    def emoji(self) -> str:
        return {
            Priority.EMERGENCY: "🟥",
            Priority.VERY_URGENT: "🟧",
            Priority.URGENT: "🟨",
            Priority.LOW: "🟩",
        }[self]

    @property
    def color_hex(self) -> str:
        return {
            Priority.EMERGENCY: "#E53935",
            Priority.VERY_URGENT: "#FB8C00",
            Priority.URGENT: "#FDD835",
            Priority.LOW: "#43A047",
        }[self]

    @property
    def rank(self) -> int:
        # Lower rank => higher priority
        return {
            Priority.EMERGENCY: 0,
            Priority.VERY_URGENT: 1,
            Priority.URGENT: 2,
            Priority.LOW: 3,
        }[self]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_optional_float(value: str) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip().replace(",", ".")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_optional_int(value: str) -> Optional[int]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


_DURATION_RE = re.compile(r"^\s*(\d+)\s*([mhdMHD]?)\s*$")


def parse_duration_to_minutes(value: str) -> Optional[int]:
    """
    Accepts:
      - "45" -> 45 minutes
      - "30m" -> 30 minutes
      - "2h" -> 120 minutes
      - "1d" -> 1440 minutes
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    m = _DURATION_RE.match(s)
    if not m:
        return None
    n = int(m.group(1))
    unit = (m.group(2) or "m").lower()
    if unit == "m":
        return n
    if unit == "h":
        return n * 60
    if unit == "d":
        return n * 1440
    return None


def make_patient_id() -> str:
    # Short readable code
    return uuid.uuid4().hex[:8].upper()


@dataclass
class Patient:
    patient_id: str
    name_or_code: str
    age: int
    sex: Optional[str]
    symptoms: str

    temperature: Optional[float] = None
    heart_rate: Optional[int] = None
    sat_o2: Optional[int] = None
    pain: Optional[int] = None  # 0-10
    onset_minutes: Optional[int] = None

    created_at: str = field(default_factory=now_iso)

    suggested_priority: Optional[str] = None  # Priority.value
    final_priority: Optional[str] = None      # Priority.value
    confidence: Optional[float] = None        # 0..1 (approx)
    explanation: List[str] = field(default_factory=list)

    status: str = "WAITING"  # WAITING / ATTENDED
    attended_at: Optional[str] = None
    outcome_note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Patient":
        """Create a Patient from a dict.

        Filters unknown keys to keep compatibility with older saved data.
        """
        allowed = {f.name for f in fields(Patient)}
        clean = {k: v for k, v in d.items() if k in allowed}
        return Patient(**clean)

    def created_datetime(self) -> datetime:
        return datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))

    def attended_datetime(self) -> Optional[datetime]:
        if not self.attended_at:
            return None
        return datetime.fromisoformat(self.attended_at.replace("Z", "+00:00"))

    def wait_seconds(self, now: Optional[datetime] = None) -> int:
        now_dt = now or datetime.now(timezone.utc)
        delta = now_dt - self.created_datetime()
        return max(0, int(delta.total_seconds()))

    def duration_seconds(self) -> Optional[int]:
        if not self.attended_at:
            return None
        end = self.attended_datetime()
        if not end:
            return None
        return max(0, int((end - self.created_datetime()).total_seconds()))


def fmt_hhmmss(seconds: int) -> str:
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

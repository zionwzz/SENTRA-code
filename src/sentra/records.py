# src/sentra/records.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ChannelRecord:
    name: str
    sensor: str
    hz: float
    path: str


@dataclass
class LabelRecord:
    name: str
    hz: float
    aggregation: str
    path: str


@dataclass
class SessionRecord:
    session_id: str
    channels: List[ChannelRecord] = field(default_factory=list)
    labels: List[LabelRecord] = field(default_factory=list)


@dataclass
class SubjectRecord:
    subject_id: int
    channels: List[ChannelRecord] = field(default_factory=list)
    labels: List[LabelRecord] = field(default_factory=list)
    sessions: List[SessionRecord] = field(default_factory=list)

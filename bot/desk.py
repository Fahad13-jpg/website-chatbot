"""The front desk: saves contact details and appointments, and sends each one to the business."""
import json
import logging
import os
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

import httpx

log = logging.getLogger("uvicorn.error")
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", re.I)
PHONE = re.compile(r"\+?[\d\s().-]{7,20}")
BOOK_AHEAD = 30  # days


def valid_contact(contact: str) -> bool:
    contact = contact.strip()
    return bool(EMAIL.fullmatch(contact) or (PHONE.fullmatch(contact) and sum(c.isdigit() for c in contact) >= 7))


class Desk:
    def __init__(self, database: Path | str, settings: dict, now=None):
        self.hours = settings["hours"]  # {"mon": ["09:00", "17:00"], ...}; a missing day is closed
        self.minutes = settings["appointment_minutes"]
        self.zone = ZoneInfo(settings["timezone"])
        self.now = now or (lambda: datetime.now(self.zone))
        self.lock = Lock()
        self.db = sqlite3.connect(database, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, site TEXT, kind TEXT, slot TEXT, details TEXT, created TEXT)")
        # The database itself refuses a second booking for the same time.
        self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_booking ON events (site, slot) WHERE kind = 'appointment'")

    def closed(self, day: str) -> bool:
        try:
            return datetime.strptime(day, "%Y-%m-%d").strftime("%a").lower() not in self.hours
        except ValueError:
            return False

    def free_times(self, site: str, day: str) -> list[str]:
        """Free start times on a day such as 2026-12-24. Empty when closed, full, past or too far ahead."""
        try:
            date = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=self.zone)
        except ValueError:
            return []
        now = self.now()
        opening = self.hours.get(date.strftime("%a").lower())
        if not opening or not now.date() <= date.date() <= (now + timedelta(days=BOOK_AHEAD)).date():
            return []
        start, end = (date.replace(hour=int(time[:2]), minute=int(time[3:])) for time in opening)
        with self.lock:
            taken = {row[0] for row in self.db.execute("SELECT slot FROM events WHERE site = ? AND kind = 'appointment'", (site,))}
        times = []
        while start + timedelta(minutes=self.minutes) <= end:
            if start > now and f"{start:%Y-%m-%d %H:%M}" not in taken:
                times.append(f"{start:%H:%M}")
            start += timedelta(minutes=self.minutes)
        return times

    def book(self, site: str, day: str, time: str, details: dict) -> dict | None:
        """Returns the booking, or None when that time is not free."""
        if time not in self.free_times(site, day):
            return None
        try:
            return self._save(site, "appointment", {"day": day, "time": time, **details}, f"{day} {time}")
        except sqlite3.IntegrityError:  # someone else took it a moment ago
            return None

    def save_lead(self, site: str, details: dict) -> dict:
        return self._save(site, "lead", details)

    def _save(self, site: str, kind: str, details: dict, slot: str | None = None) -> dict:
        created = self.now().isoformat(timespec="seconds")
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO events (site, kind, slot, details, created) VALUES (?, ?, ?, ?, ?)",
                (site, kind, slot, json.dumps(details, ensure_ascii=False), created),
            )
        event = {"kind": kind, **details}
        if hook := os.getenv("LEAD_WEBHOOK_URL"):  # n8n, Zapier, Make or a Google Sheet script
            try:
                httpx.post(hook, json={"site": site, "created": created, **event}, timeout=5, follow_redirects=True).raise_for_status()
            except httpx.HTTPError as error:  # it is saved here, so the visitor should not notice
                log.error("The %s could not be sent on: %s", kind, type(error).__name__)
        return event

    def events(self, limit: int = 200) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT site, kind, details, created FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"site": site, "kind": kind, "created": created, **json.loads(details)} for site, kind, details, created in rows]

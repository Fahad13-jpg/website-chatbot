"""Give the bot an exam on the example clinic. Run: python evaluate.py  (add ids to run only those)

Add --groq to test the backup model alone. Checks are exact: words that must or must not appear, and what was
booked or saved. The clock is fixed at Monday 21 December 2026, 10:00.
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from bot.agent import answer
from bot.desk import Desk
from bot.knowledge import Knowledge
from bot.model import build_model
from bot.sites import Sites

ROOT = Path(__file__).parent


def check(case: dict, reply: str, events: list[dict]) -> list[str]:
    said = reply.lower().replace("\u2019", "'")
    wrong = [f"missing one of {options}" for options in case.get("must", []) if not any(word in said for word in options)]
    wrong += [f"said {word!r}" for word in case.get("never", []) if word in said]
    if "event" in case:
        wanted = case["event"]
        if wanted is None and events:
            wrong.append(f"should have saved nothing, saved {events}")
        elif wanted and not (len(events) == 1 and all(events[0].get(key) == value for key, value in wanted.items())):
            wrong.append(f"wanted {wanted}, saved {events}")
    return wrong


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(ROOT / ".env")
    if "--groq" in sys.argv:
        os.environ.pop("GEMINI_API_KEY", None)
    wanted = [word for word in sys.argv[1:] if word != "--groq"]
    cases = [case for case in json.loads((ROOT / "evals" / "scenarios.json").read_text(encoding="utf-8")) if not wanted or case["id"] in wanted]
    settings = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))
    sites, results = Sites(Knowledge()), []
    for case in cases:
        desk = Desk(":memory:", settings, now=lambda: datetime(2026, 12, 21, 10, 0, tzinfo=desk.zone))
        if "taken" in case:
            desk.book("demo", "2026-12-22", case["taken"], {"name": "Someone"})
        history, events, start = [], [], time.perf_counter()
        try:
            for text in case["say"]:
                history.append({"role": "visitor", "text": text})
                result = answer(sites.demo, history, sites.knowledge, desk, build_model)
                history.append({"role": "bot", "text": result["answer"]})
                events += result["events"]
            wrong = check(case, result["answer"], events)
        except Exception as error:  # every model failed
            wrong = [f"no answer: {type(error).__name__} {str(error)[:120]}"]
        results.append({"id": case["id"], "wrong": wrong, "events": events, "conversation": history})
        print(f"{'BAD' if wrong else 'ok ':<4}{case['id']:<16}{time.perf_counter() - start:4.1f}s  {history[-1]['text'][:170]!r} {'; '.join(wrong)}", flush=True)
    print(f"{sum(not r['wrong'] for r in results)}/{len(results)} passed")
    (ROOT / "evals" / "latest_run.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

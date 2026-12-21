"""Everything here runs offline: a real in-memory Qdrant, with small stand-ins for the AI models."""
import socket
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

import app as web
from bot import agent, crawl, desk, knowledge, model
from bot.crawl import CannotRead, Page
from bot.sites import Sites

WORDS = ["price", "refund", "parking", "visit", "shoes"]
ZONE = ZoneInfo("Europe/London")
SETTINGS = {"timezone": "Europe/London", "appointment_minutes": 60, "hours": {"mon": ["09:00", "12:00"], "tue": ["09:00", "12:00"]}}
MONDAY = "2026-12-21"


class FakeDense(Embeddings):
    def embed_query(self, text):
        return [0.01 + text.lower().count(word) for word in WORDS] + [0.01] * (knowledge.DIMENSIONS - len(WORDS))

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class FakeSparse(SparseEmbeddings):
    def embed_query(self, text):
        found = [i for i, word in enumerate(WORDS) if word in text.lower()]
        return SparseVector(indices=found, values=[1.0] * len(found))

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def library():
    return knowledge.Knowledge(QdrantClient(":memory:"), FakeDense(), FakeSparse())


@pytest.fixture
def front_desk():
    return desk.Desk(":memory:", SETTINGS, now=lambda: datetime(2026, 12, 21, 9, 30, tzinfo=ZONE))


def call(tool, **args):
    return AIMessage("", tool_calls=[{"name": tool, "args": args, "id": "1"}])


def scripted(*replies, seen=None):
    """A model that gives these replies in order."""
    replies = list(replies)

    def respond(messages):
        if seen is not None:
            seen.append(messages)
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        return reply.model_copy(update={"id": None})  # LangGraph replaces messages that have the same id
    return lambda tools=None: RunnableLambda(respond)


# Reading websites

def fake_site(pages, status=200):
    def respond(request):
        path = request.url.path
        if path not in pages:
            return httpx.Response(404)
        return httpx.Response(status, html=pages[path])
    return httpx.Client(transport=httpx.MockTransport(respond))


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("93.184.216.34", 0))])


LONG = "Our visits cost 40 pounds. " * 20


def test_reads_the_useful_pages_and_skips_menus(public):
    home = f"<title>Shop</title><nav>Menu</nav><p>{LONG}</p><a href='/news'>News</a><a href='/prices#top'>Prices</a><a href='https://other.com/x'>Other</a><a href='/a.pdf'>PDF</a><script>bad()</script>"
    pages = crawl.crawl("shop.com", fake_site({"/": home, "/prices": f"<title>Prices</title>{LONG} parking", "/news": f"<title>News</title>{LONG} news"}))
    assert [page.title for page in pages] == ["Shop", "Prices", "News"]
    assert "Menu" not in pages[0].text and "bad()" not in pages[0].text


def test_robots_txt_is_respected(public):
    site = {"/": f"<p>{LONG}</p><a href='/private'>Prices</a>", "/private": f"<p>{LONG} secret</p>"}
    assert len(crawl.crawl("shop.com", fake_site({**site, "/robots.txt": "User-agent: *\nDisallow: /private"}))) == 1
    with pytest.raises(CannotRead, match="robots"):
        crawl.crawl("shop.com", fake_site({**site, "/robots.txt": "User-agent: *\nDisallow: /"}))


def test_a_site_without_text_is_explained(public):
    with pytest.raises(CannotRead, match="almost no text"):
        crawl.crawl("shop.com", fake_site({"/": "<div id=app></div>"}))


@pytest.mark.parametrize("address", ["localhost", "ftp://a.com", "http://a.com:8080", "http://user@a.com", "http://", "http://[1", "a.com:x"])
def test_strange_addresses_are_refused(address):
    with pytest.raises(CannotRead):
        crawl.tidy_url(address)


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1", "100.64.0.1", "::ffff:127.0.0.1"])
def test_private_machines_cannot_be_reached(monkeypatch, ip):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", (ip, 0))])
    with pytest.raises(CannotRead, match="not a public"):
        crawl.crawl("innocent.com", fake_site({"/": LONG}))


def test_a_redirect_to_a_private_machine_is_refused(monkeypatch):
    places = {"shop.com": "93.184.216.34", "inside.com": "10.0.0.5"}
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: [(0, 0, 0, "", (places[host], 0))])
    asked = []

    def respond(request):
        asked.append(request.url.host)
        return httpx.Response(302, headers={"location": "http://inside.com/"})
    with pytest.raises(CannotRead, match="not a public"):
        crawl.crawl("shop.com", httpx.Client(transport=httpx.MockTransport(respond)))
    assert set(asked) == {"93.184.216.34"}


# Storing and searching

def test_a_site_never_answers_from_another(library):
    library.learn("a", [Page("/a", "A", "The price is 10.")])
    library.learn("b", [Page("/b", "B", "The price is 99.")])
    assert [piece.metadata["site"] for piece in library.search("a", "price")] == ["a"]


def test_learning_again_replaces_the_old_text(library):
    library.learn("a", [Page("/a", "A", "Old price.")])
    library.learn("a", [Page("/a", "A", "New price.")])
    assert [piece.page_content for piece in library.search("a", "price")] == ["A\nNew price."]


# Leads and appointments

def test_free_times_leave_out_the_past_closed_days_and_nonsense(front_desk):
    assert front_desk.free_times("a", MONDAY) == ["10:00", "11:00"]  # it is 9:30
    assert front_desk.free_times("a", "2026-12-22") == ["09:00", "10:00", "11:00"]
    for day in ("2026-12-23", "2026-12-15", "2027-06-07", "tomorrow"):
        assert front_desk.free_times("a", day) == []
    assert front_desk.closed("2026-12-23") and not front_desk.closed(MONDAY) and not front_desk.closed("tomorrow")


def test_a_time_is_booked_only_once(front_desk):
    assert front_desk.book("a", MONDAY, "10:00", {"name": "Ana"})
    assert front_desk.book("a", MONDAY, "10:00", {"name": "Bo"}) is None
    assert front_desk.book("a", MONDAY, "10:30", {"name": "Bo"}) is None
    assert front_desk.book("b", MONDAY, "10:00", {"name": "Bo"})  # another business
    assert front_desk.free_times("a", MONDAY) == ["11:00"]


@pytest.mark.parametrize("contact, good", [("ana@mail.com", True), ("+44 117 496 0123", True), ("ana@mail", False), ("12345", False), ("call me", False)])
def test_contacts_are_checked(contact, good):
    assert desk.valid_contact(contact) is good


def test_leads_are_sent_on_and_a_broken_receiver_is_no_problem(front_desk, monkeypatch):
    monkeypatch.setenv("LEAD_WEBHOOK_URL", "https://hook.example")
    sent = []
    monkeypatch.setattr(desk.httpx, "post", lambda url, json, **k: sent.append(json) or httpx.Response(500, request=httpx.Request("POST", url)))
    front_desk.save_lead("a", {"name": "Ana", "contact": "ana@mail.com", "need": "A quote"})
    assert sent[0]["name"] == "Ana" and front_desk.events()[0]["name"] == "Ana"


# The agent

SITE = {"id": "a", "name": "Clinic"}


def ask(library, front_desk, model_for, text="Hello"):
    return agent.answer(SITE, [{"role": "visitor", "text": text}], library, front_desk, model_for)


def test_answers_from_the_website_with_its_source(library, front_desk):
    library.learn("a", [Page("/prices", "Prices", "The price is 40.")])
    seen = []
    result = ask(library, front_desk, scripted(call("search_website", query="price"), AIMessage("It is **40**."), seen=seen))
    assert result == {"answer": "It is 40.", "sources": [{"url": "/prices", "title": "Prices"}], "events": []}
    assert "The price is 40." in seen[1][-1].content
    assert "Monday 2026-12-21" in seen[0][0].content


def test_books_and_reports_it(library, front_desk):
    booking = {"day": MONDAY, "time": "10:00", "name": "Ana", "contact": "ana@mail.com", "reason": "Knee"}
    result = ask(library, front_desk, scripted(call("book_appointment", **booking), AIMessage("Booked.")))
    assert result["events"][0]["kind"] == "appointment" and len(front_desk.events()) == 1


@pytest.mark.parametrize("change, reason", [({"contact": "none"}, "complete email"), ({"time": "03:00"}, "not free")])
def test_a_wrong_booking_is_refused_by_the_tool(library, front_desk, change, reason):
    booking = {"day": MONDAY, "time": "10:00", "name": "Ana", "contact": "ana@mail.com", "reason": "Knee", **change}
    seen = []
    result = ask(library, front_desk, scripted(call("book_appointment", **booking), AIMessage("Sorry."), seen=seen))
    assert result["events"] == [] and isinstance(seen[1][-1], ToolMessage) and reason in seen[1][-1].content


def test_wrong_tools_and_endless_loops_end_politely(library, front_desk):
    seen = []
    result = ask(library, front_desk, scripted(call("delete_everything"), call("free_times"), call("free_times", day=MONDAY), seen=seen))
    assert result["answer"] == agent.GIVE_UP and len(seen) == agent.MAX_STEPS


def test_strange_characters_do_not_break_dates():
    reply = model.clean(AIMessage("At\u202f**10:00**", tool_calls=[{"name": "free_times", "args": {"day": "2026\u201112\u201121"}, "id": "1"}]))
    assert reply.text == "At 10:00" and reply.tool_calls[0]["args"] == {"day": MONDAY}


# The web app

@pytest.fixture
def client(library, front_desk, monkeypatch):
    model_for = scripted(AIMessage("Shop\nWhat is the price?\nIs there parking?\nDo you refund?"))
    read = []
    sites = Sites(library, lambda url: read.append(url) or [Page(url, "Shop | Home", "The price is 40.")], model_for)
    web.recent.clear()
    monkeypatch.setattr(web, "answer", lambda site, history, *rest: {"answer": f"{site['name']}: {history[-1]['text']}", "sources": [], "events": []})
    client = TestClient(web.app)  # without "with", so the real start-up does not run
    web.app.state.sites, web.app.state.desk = sites, front_desk
    client.read = read
    return client


def say(client, site="demo", role="visitor", text="Hi"):
    return client.post("/api/chat", json={"site": site, "messages": [{"role": role, "text": text}]})


def test_learns_a_website_once(client):
    first = client.post("/api/learn", json={"url": "Shop.com"}).json()
    assert first["name"] == "Shop" and len(first["questions"]) == 3 and first["id"] == "https://shop.com/"
    assert client.get("/api/site", params={"url": "shop.com"}).json() == first
    assert say(client, first["id"]).json()["answer"] == "Shop: Hi" and client.read == ["https://shop.com/"]


def test_a_forgotten_website_is_read_again(client):
    assert client.get("/api/site", params={"url": "shop.com"}).status_code == 404 and client.read == []
    assert say(client, "https://shop.com/").status_code == 200 and client.read == ["https://shop.com/"]


def test_old_websites_make_room(client, library, monkeypatch):
    monkeypatch.setattr("bot.sites.MAX_SITES", 1)
    client.post("/api/learn", json={"url": "a.com"})
    client.post("/api/learn", json={"url": "b.com"})
    assert library.search("https://a.com/", "price") == [] and library.search("https://b.com/", "price")


def test_pages_are_served(client):
    for path in ("/", "/chat", "/widget.js", "/demo/prices.html", "/demo/demo.css", "/api/health"):
        assert client.get(path).status_code == 200
    for path in ("/demo/..%2Findex.html", "/demo/%2e%2e%2fapp.py", "/demo/none.html"):
        assert client.get(path).status_code == 404


def test_bad_requests_are_refused(client):
    assert say(client, role="bot").status_code == 422
    assert say(client, text="").status_code == 422
    assert client.post("/api/learn", json={"url": "http://localhost/"}).status_code == 422


def test_too_many_questions(client):
    codes = [say(client).status_code for _ in range(web.LIMITS["chat"][0] + 1)]
    assert codes[-2:] == [200, 429]


def test_model_problems_are_explained(client, monkeypatch):
    def fail(*arguments):
        raise ValueError("all models failed")
    monkeypatch.setattr(web, "answer", fail)
    assert say(client).status_code == 503


def test_only_the_owner_sees_the_leads(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.get("/api/events", headers={"Authorization": "Bearer "}).status_code == 401
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.get("/api/events", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/events", headers={"Authorization": "Bearer secret"}).status_code == 200

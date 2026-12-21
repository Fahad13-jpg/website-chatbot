"""READ: visit a business's website and keep the text of its most useful pages.

Visitors choose the address, so every request is checked first: public addresses only, a size
limit, and the site's robots.txt is respected.
"""
import ipaddress
import re
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

AGENT = "WebsiteChatbotDemo/1.0"
MAX_PAGES = 12
MAX_BYTES = 2_000_000
SECONDS = 25  # for the whole visit
USEFUL = re.compile(r"pric|cost|servic|product|faq|help|about|contact|hour|ship|deliver|return|refund|book|treat|menu|plan", re.I)
SKIP = re.compile(r"\.(pdf|jpe?g|png|gif|webp|svg|zip|mp4|css|js|xml|ico)$|/(cart|login|account|wp-admin|tag|author)\b", re.I)


class CannotRead(RuntimeError):
    """The site could not be used. The message is shown to the visitor."""


@dataclass
class Page:
    url: str
    title: str
    text: str


def tidy_url(address: str) -> str:
    """A clean address without query or fragment."""
    address = address.strip()
    if "://" not in address:
        address = f"https://{address}"
    try:
        parts = urlsplit(address)
        port = parts.port
    except ValueError:
        raise CannotRead("Please enter a normal website address, such as example.com.")
    if parts.scheme not in ("http", "https") or "." not in (parts.hostname or "") or parts.username or port not in (None, 80, 443):
        raise CannotRead("Please enter a normal website address, such as example.com.")
    return f"{parts.scheme}://{parts.hostname}{parts.path or '/'}"


def public_ip(host: str) -> str:
    """The server must never be used to reach private machines, so every address must be public."""
    try:
        found = {entry[4][0] for entry in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)}
    except (socket.gaierror, UnicodeError):
        raise CannotRead("That website could not be found. Check the address.")
    addresses = [ipaddress.ip_address(ip) for ip in found]
    if not addresses or not all(ip.is_global and not ip.is_multicast for ip in addresses):
        raise CannotRead("That address is not a public website.")
    return str(min(addresses, key=lambda ip: ip.version))


def fetch(client: httpx.Client, url: str) -> tuple[str, str]:
    """Get one page. Returns its final address and its text."""
    for _ in range(4):
        query = urlsplit(url).query
        url = tidy_url(url) + (f"?{query}" if query else "")
        host = urlsplit(url).hostname
        # Connect to the address that was checked. A second lookup could give a different, private one.
        target = httpx.URL(url).copy_with(host=public_ip(host))
        with client.stream("GET", target, headers={"Host": host}, extensions={"sni_hostname": host}) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers.get("location", ""))
                continue
            response.raise_for_status()
            if not re.match(r"text/(html|plain)", response.headers.get("content-type", "")):
                raise CannotRead("That address is not a web page.")
            body = b""
            for part in response.iter_bytes():
                body += part
                if len(body) > MAX_BYTES:
                    break
            return url, body.decode(response.encoding or "utf-8", errors="replace")
    raise CannotRead("That website redirects too many times.")


def read_html(url: str, html: str, first: bool = False) -> Page:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else urlsplit(url).path
    # Menus repeat on every page. The footer often holds the address and hours, so it is kept once.
    for tag in soup(["script", "style", "noscript", "svg", "nav", "form", "iframe", "template"] + ([] if first else ["footer"])):
        tag.decompose()
    lines = (re.sub(r"\s+", " ", line).strip() for line in (soup.body or soup).get_text("\n").splitlines())
    return Page(url, title[:150], "\n".join(line for line in lines if line))


def links(url: str, html: str) -> list[str]:
    """Links to the same website. Pages about prices, services or help come first."""
    host = urlsplit(url).hostname.removeprefix("www.")
    found = {}
    for tag in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        try:
            link = urldefrag(urljoin(url, tag["href"]))[0]
            parts = urlsplit(link)
            if parts.scheme in ("http", "https") and (parts.hostname or "").removeprefix("www.") == host and not SKIP.search(parts.path):
                found[link.split("?")[0]] = bool(USEFUL.search(parts.path + tag.get_text()))
        except ValueError:  # a broken link on the page
            continue
    return sorted(
        (link for link in found if link.rstrip("/") != url.rstrip("/")),
        key=lambda link: (not found[link], link.count("/"), len(link)),
    )


def crawl(address: str, client: httpx.Client | None = None) -> list[Page]:
    deadline = time.monotonic() + SECONDS
    client = client or httpx.Client(timeout=8, headers={"User-Agent": AGENT, "Accept": "text/html"})
    with client:
        start = tidy_url(address)
        robots = RobotFileParser()
        try:
            robots.parse(fetch(client, urljoin(start, "/robots.txt"))[1].splitlines())
        except (httpx.HTTPError, CannotRead):  # no robots.txt means no wishes
            robots.allow_all = True
        if not robots.can_fetch(AGENT, start):
            raise CannotRead("That website asks robots not to read it, so this demo will not.")
        try:
            home, html = fetch(client, start)
        except httpx.HTTPStatusError as error:
            raise CannotRead(f"That website refused the visit (error {error.response.status_code}).")
        except httpx.HTTPError:
            raise CannotRead("That website did not answer. Check the address or try another one.")
        pages = [read_html(home, html, first=True)]
        wanted = [link for link in links(home, html) if robots.can_fetch(AGENT, link)]

        def visit(link: str) -> Page | None:
            if time.monotonic() > deadline:
                return None
            try:
                return read_html(*fetch(client, link))
            except (httpx.HTTPError, CannotRead):
                return None  # one missing page should not stop the rest

        with ThreadPoolExecutor(4) as pool:
            pages += [page for page in pool.map(visit, wanted[:MAX_PAGES - 1]) if page]
    unique = {}
    for page in pages:  # the same page is often linked under two addresses
        if len(page.text) > 60:
            unique.setdefault(page.text, page)
    if sum(len(text) for text in unique) < 300:
        raise CannotRead("There was almost no text to read. Some websites only show their text to a full browser.")
    return list(unique.values())

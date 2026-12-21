# Website Chatbot

**Live demo: https://website-chatbot-wheat.vercel.app**

Enter a website address and talk to a chatbot that has read it. It answers customers from the
site's own pages, takes their contact details and books appointments. One line of code adds it to
any website. The first visit after a quiet spell takes longer, and the demo runs on free quotas.

```
once:      website -> up to 12 useful pages -> LangChain splits the text -> Qdrant (meaning + words)

question:  LangGraph agent -> needs something? -> tools -> agent -> ... -> answer with page links
                               |- search this website only
                               |- save a name and contact for the team
                               |- look up free times
                               |- book one of them
```

## What the business gets

- **Leads and bookings anywhere.** Each one can be sent as JSON to n8n, Make, Zapier or a Google Sheet
  script (`LEAD_WEBHOOK_URL`), and is saved in a database too.
- **No double bookings.** Code decides which times are free, and the database refuses a second booking
  for the same time. The AI can only ask.
- **A backup AI.** Gemini answers first. When it is slow, down or out of free quota, Groq takes over.
- **Privacy.** The server does not store conversations, only leads and bookings.

## Safety

| Risk | What stops it |
|---|---|
| A visitor makes the server open private machines | Every address is checked, also after redirects, and the connection goes to the checked address |
| A bot answers from another business's pages | The server limits each search to one website, never the AI |
| A website contains hidden instructions for the AI | The tools can only search, save a contact or book a free time |
| Reading sites that do not want it | `robots.txt` is respected |
| One visitor uses up the quota | Limited messages and websites per visitor |

## Results

20 scenarios on the made-up clinic in `web/demo`, December 2026, with exact checks for prices, bookings
and words that must not appear: **19 of 20 passed.**
The other one got no reply because the internet connection dropped, and passed when repeated.

- They cover discounts, closed days, taken times, incomplete contact details, a medical question,
  an attempt to change its rules, and questions in Spanish and Arabic.
- The first run passed 18. One miss was a real one (it named a discount without working out the price),
  fixed with one instruction. The other was the checker not knowing a curly apostrophe. Because of
  that, expect some misses on new questions.

## Limits

- Websites that build their text with JavaScript cannot be read, and only 12 pages are used.
- Without a Qdrant server (`QDRANT_URL`), websites are kept in memory and read again after a restart.
- On the free demo server, leads and bookings are erased regularly. A real installation needs a lasting
  database, and would connect to the client's own calendar.
- Opening hours come from `settings.json`, not from the website, and are the same for every bot.

## Run it (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env       # paste a free Gemini key, a free Groq key, or both
.venv\Scripts\python -m uvicorn app:app
```

Open http://127.0.0.1:8000. The first start downloads a small search model (about 70 MB).

```powershell
.venv\Scripts\python -m pytest      # no AI calls
.venv\Scripts\python evaluate.py    # 20 scenarios with the real models
```

## Built with

Python, LangChain, LangGraph, Qdrant, FastAPI, Gemini and Groq (free tiers), bge-small embeddings on the CPU, BM25.

"""
Founder Opener Drafter
======================

Paste a software company's website and get:
  1. a fit check   - is this a small software company with paid self-serve plans?
  2. an opener     - 3 lines for a cold email to the founder, based only on the site
  3. a fact check  - every phrase the AI relied on, checked against the real site text
  4. the cost      - per run, per session, and projected at 1,000 runs a day

Who does what
-------------
CODE (free, fast, predictable):
  - fetches the homepage and the pricing page, strips menus/scripts, trims the text
  - runs the fit check with simple keyword and price rules
  - checks the AI's answer has exactly 3 lines (retries once if not)
  - verifies each quoted fact against the site text
  - caches results so the same site never costs twice, and counts the cost

MODEL (paid per token, the only "creative" step):
  - reads the trimmed text and writes the 3 lines plus the phrases it used

Run locally:  streamlit run app.py   (needs GEMINI_API_KEY, see README.md)
"""

import os
import re
import time
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup


# =============================================================================
# SETTINGS - everything you might want to change lives here
# =============================================================================

# Gemini model. "gemini-flash-latest" always points to Google's newest Flash model.
# If Google ever removes a name, the app asks the API which Flash models your key
# can use and picks the newest one automatically (see pick_available_model below).
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Price in US dollars per 1 million tokens. Check the current numbers on
# https://ai.google.dev/gemini-api/docs/pricing and update before you quote costs.
PRICE_INPUT_PER_M = float(os.environ.get("PRICE_INPUT_PER_M", "0.30"))
PRICE_OUTPUT_PER_M = float(os.environ.get("PRICE_OUTPUT_PER_M", "2.50"))

HOME_CHARS = 3500        # max homepage characters sent to the model (keeps cost low)
PRICING_CHARS = 1500     # max pricing-page characters sent to the model
FETCH_TIMEOUT = 10       # seconds to wait for a website
AI_TIMEOUT = 60          # seconds to wait for the model
BULK_LIMIT = 20          # max websites in one bulk run
BULK_DELAY_SECONDS = 4   # pause between new sites so the free tier isn't rate-limited

# What your email is about. Line 3 of the opener bridges towards this.
DEFAULT_TOPIC = "helping small software companies track the numbers that run their business"

# A normal browser identity: some sites block requests that don't look like a browser.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Common words ignored when comparing a fact with the site text.
STOPWORDS = set(
    "the a an and or of to for in on with by at from is are be our your we you it its "
    "this that as into all more than not can will just how what who".split()
)


def get_api_key() -> str:
    """Read the Gemini key from Streamlit secrets (online) or an environment variable (local)."""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY", "")


# =============================================================================
# STEP 1 (CODE): fetch the website and keep only the useful text
# =============================================================================

def normalise_url(url: str) -> str:
    """Turn 'acme.io' or ' https://acme.io/ ' into a clean, full address."""
    url = url.strip()
    if not url:
        raise ValueError("Please enter a website address.")
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    if not urlparse(url).netloc or "." not in urlparse(url).netloc:
        raise ValueError(f"'{url}' doesn't look like a website address.")
    return url


def cache_key(url: str) -> str:
    """'https://www.Acme.io/about' -> 'acme.io', so small differences share one cache entry."""
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def get_soup(url: str):
    """Download one page. Returns (parsed page, final address after redirects)."""
    resp = requests.get(url, headers=HEADERS, timeout=FETCH_TIMEOUT)
    resp.raise_for_status()
    if "html" not in resp.headers.get("Content-Type", "html").lower():
        raise ValueError(f"{url} is not a web page.")
    return BeautifulSoup(resp.text, "html.parser"), resp.url


def page_text(soup, limit: int) -> str:
    """Keep the title, description, headings and real sentences; drop menus, scripts, footers."""
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form", "iframe"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""
    meta = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    description = meta.get("content", "").strip() if meta else ""

    parts = []
    if title:
        parts.append(f"TITLE: {title}")
    if description:
        parts.append(f"DESCRIPTION: {description}")
    parts += [
        f"HEADING: {h.get_text(' ', strip=True)}"
        for h in soup.find_all(["h1", "h2", "h3"])
        if len(h.get_text(strip=True)) > 3
    ]
    parts += [
        p.get_text(" ", strip=True)
        for p in soup.find_all(["p", "li", "td"])
        if len(p.get_text(strip=True)) > 25
    ]

    # Remove duplicates but keep the original order, then trim to the limit.
    unique = list(dict.fromkeys(parts))
    return "\n".join(unique)[:limit]


def find_pricing_url(soup, base_url: str) -> str:
    """Find a 'Pricing' or 'Plans' link on the same website; otherwise guess /pricing."""
    base_host = cache_key(base_url)
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        label = (a.get_text(" ", strip=True) + " " + href).lower()
        if "pricing" in label or re.search(r"\bplans\b", label):
            full = urljoin(base_url, href)
            if cache_key(full) == base_host:  # ignore links to other websites
                return full
    return urljoin(base_url, "/pricing")


def fetch_site(url: str) -> dict:
    """Fetch the homepage (required) and the pricing page (optional)."""
    home_soup, final_url = get_soup(url)
    pricing_url = find_pricing_url(home_soup, final_url)

    # Full lowercase text, used only by the fit check (taken before cleaning removes menus).
    home_raw = home_soup.get_text(" ", strip=True).lower()
    home = page_text(home_soup, HOME_CHARS)
    if len(home) < 100:
        raise ValueError(
            "Couldn't read enough text from this site. It may be built with JavaScript "
            "only, or it may block automated visitors."
        )

    pricing, pricing_raw = "", ""
    try:
        p_soup, _ = get_soup(pricing_url)
        pricing_raw = p_soup.get_text(" ", strip=True).lower()
        pricing = page_text(p_soup, PRICING_CHARS)
    except Exception:
        pricing_url = ""  # No pricing page is fine: we just work with the homepage.

    return {
        "home": home,
        "pricing": pricing,
        "pricing_url": pricing_url,
        "raw": home_raw + " " + pricing_raw,
    }


# =============================================================================
# STEP 2 (CODE): fit check - is this the kind of company we want? (costs nothing)
# =============================================================================

SOFTWARE_WORDS = [
    "sign up", "signup", "free trial", "start free", "try free", "log in", "login",
    "dashboard", "api", "integrations", "saas", "get started", "book a demo",
]
# Matches prices like "$9/mo", "€29 per month", "₹999 / month", "$12 per user".
PRICE_PATTERN = re.compile(
    r"([$€£₹]\s?\d[\d,]*(?:\.\d+)?)\s*(?:usd|eur|gbp|inr)?\s*(?:/|per)\s*"
    r"(?:mo\b|month|user|seat|yr\b|year)",
    re.I,
)
BIG_COMPANY_WORDS = [
    "fortune 500", "investor relations", "nasdaq:", "nyse:", "10,000 employees",
]


def fit_check(site: dict) -> dict:
    """Score the company out of 3 using simple, explainable rules."""
    raw = site["raw"]

    software_hits = [w for w in SOFTWARE_WORDS if re.search(r"\b" + re.escape(w) + r"\b", raw)]
    is_software = len(software_hits) >= 2

    price_examples = list(dict.fromkeys(m.group(1).replace(" ", "") for m in PRICE_PATTERN.finditer(raw)))
    self_serve = bool(price_examples)

    big_hits = [w for w in BIG_COMPANY_WORDS if w in raw]
    looks_small = not big_hits

    score = int(is_software) + int(self_serve) + int(looks_small)
    label = {3: "Strong fit", 2: "Possible fit"}.get(score, "Weak fit")

    return {
        "score": score,
        "label": label,
        "checks": [
            (is_software, "Sells software",
             f"found: {', '.join(software_hits[:4])}" if software_hits else "no product signals found"),
            (self_serve, "Has paid self-serve plans",
             f"prices: {', '.join(price_examples[:3])}" if self_serve else "no public monthly prices found"),
            (looks_small, "Looks like a small company",
             "no big-company signals" if looks_small else f"found: {', '.join(big_hits)}"),
        ],
    }


# =============================================================================
# STEP 3 (MODEL): write the opener
# =============================================================================

PROMPT = """You write cold email openers to founders of small software companies.

Below is text taken from a company's website (homepage, and pricing page if found).
Write a 3-line opener for a cold email to the founder.

Rules:
- Exactly 3 lines. Each line is one short sentence. No labels like "Line 1:".
- Line 1: mention something specific the company does or says on its site.
- Line 2: a sharp, honest observation or question about it. No flattery ("love what you're doing").
- Line 3: a soft bridge to why you're writing, which is: {topic}. Do not pitch or ask for a meeting.
- Use only facts found in the website text. Never invent numbers, names or customers.
- No greeting, no sign-off, no emojis, no exclamation marks.

Then write a line containing only ---
After it, list 1-3 short phrases you relied on, each COPIED EXACTLY from the website text, one per line.

HOMEPAGE TEXT:
{home}

PRICING PAGE TEXT:
{pricing}
"""


@st.cache_resource
def model_choice() -> dict:
    """Remembers which model actually works, so we only look it up once."""
    return {"name": MODEL}


def pick_available_model(api_key: str) -> str:
    """Ask Google which models this key can use and pick the newest plain Flash model."""
    resp = requests.get(f"{API_BASE}/models", headers={"x-goog-api-key": api_key},
                        params={"pageSize": 200}, timeout=AI_TIMEOUT)
    if resp.status_code in (401, 403):
        raise RuntimeError("The Gemini API key was rejected. Check GEMINI_API_KEY in your secrets.")
    resp.raise_for_status()

    candidates = []
    for m in resp.json().get("models", []):
        name = m.get("name", "").replace("models/", "")
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        # Plain text Flash models only, e.g. "gemini-3.6-flash" or "gemini-2.5-flash-lite".
        match = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?", name)
        if match:
            version = float(match.group(1))
            is_full_flash = match.group(2) is None
            candidates.append(((is_full_flash, version), name))
    if not candidates:
        raise RuntimeError("No Gemini Flash model is available for this key.")
    return max(candidates)[1]  # newest full Flash, else newest Flash-Lite


def _gemini_request(prompt: str, api_key: str, no_thinking: bool) -> requests.Response:
    """One raw call to the Gemini API."""
    config = {"temperature": 0.7, "maxOutputTokens": 2048}
    if no_thinking:
        # Flash models can skip "thinking": faster and cheaper, and plenty for 3 lines.
        config["thinkingConfig"] = {"thinkingBudget": 0}
    return requests.post(
        f"{API_BASE}/models/{model_choice()['name']}:generateContent",
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config},
        timeout=AI_TIMEOUT,
    )


def call_gemini(site: dict, topic: str, api_key: str) -> dict:
    """Ask the model for the opener. Returns its text and the tokens used."""
    prompt = PROMPT.format(
        topic=topic,
        home=site["home"],
        pricing=site["pricing"] or "(no pricing page found)",
    )

    resp = _gemini_request(prompt, api_key, no_thinking=True)
    if resp.status_code == 404:
        # The model name no longer exists: find one that does, then try again.
        model_choice()["name"] = pick_available_model(api_key)
        resp = _gemini_request(prompt, api_key, no_thinking=True)
    if resp.status_code == 400:
        # Some models don't allow switching thinking off: try again with defaults.
        resp = _gemini_request(prompt, api_key, no_thinking=False)

    # Turn API errors into messages a person can act on.
    if resp.status_code in (401, 403):
        raise RuntimeError("The Gemini API key was rejected. Check GEMINI_API_KEY in your secrets.")
    if resp.status_code == 404:
        raise RuntimeError(f"Model '{model_choice()['name']}' wasn't found. Set GEMINI_MODEL in your secrets.")
    if resp.status_code == 429:
        raise RuntimeError("Free-tier limit reached. Wait a minute and try again.")
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini error {resp.status_code}: {resp.text[:200]}")

    data = resp.json()
    candidates = data.get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        reason = candidates[0].get("finishReason", "unknown") if candidates else "blocked"
        raise RuntimeError(f"The model returned no text (reason: {reason}). Try again.")

    usage = data.get("usageMetadata", {})
    return {
        "text": text,
        "model": model_choice()["name"],
        "input_tokens": usage.get("promptTokenCount", 0),
        # On Gemini 2.5 models, "thinking" tokens are billed as output too.
        "output_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
    }


# =============================================================================
# STEP 4 (CODE): check the answer, verify the facts, count the cost
# =============================================================================

def split_output(text: str):
    """Split the model's reply into the 3 opener lines and the quoted facts."""
    opener_part, _, facts_part = text.partition("---")

    def clean(line: str) -> str:
        line = re.sub(r"^\s*(line\s*\d\s*[:.-]|\d\s*[.)]|[-•*])\s*", "", line, flags=re.I)
        return line.strip().strip("\"'“”").strip()

    lines = [clean(l) for l in opener_part.splitlines() if clean(l)]
    facts = [clean(l) for l in facts_part.splitlines() if clean(l)]
    # The model sometimes repeats the labels we added to the text; drop them.
    facts = [re.sub(r"^(TITLE|DESCRIPTION|HEADING):\s*", "", f) for f in facts]
    return lines, facts


def words(s: str):
    """Meaningful words in a string (lowercase, no stopwords)."""
    return [w for w in re.findall(r"[a-z0-9$€£₹%]+", s.lower()) if w not in STOPWORDS and len(w) > 2]


def verify_fact(fact: str, site_text: str) -> str:
    """Is this phrase really on the site? Returns 'found', 'partial' or 'not found'."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    if norm(fact) and norm(fact) in norm(site_text):
        return "found"  # exact match
    fact_words = words(fact)
    if not fact_words:
        return "not found"
    site_words = set(words(site_text))
    share = sum(w in site_words for w in fact_words) / len(fact_words)
    return "found" if share >= 0.8 else "partial" if share >= 0.5 else "not found"


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return input_tokens / 1e6 * PRICE_INPUT_PER_M + output_tokens / 1e6 * PRICE_OUTPUT_PER_M


# =============================================================================
# STEP 5: the full pipeline, with a cache so repeat sites cost nothing
# =============================================================================

@st.cache_resource
def get_cache() -> dict:
    """Shared memory of past results. It lasts until the app restarts."""
    return {}


def run(url_in: str, topic: str, api_key: str) -> dict:
    """Fetch -> fit check -> model -> verify. Uses the cache when it can."""
    url = normalise_url(url_in)
    key = f"{cache_key(url)}|{topic}"
    cache = get_cache()
    if key in cache:
        return {**cache[key], "cached": True, "seconds": 0.0}

    started = time.time()
    site = fetch_site(url)
    fit = fit_check(site)

    lines, facts, ai_text, model_used = [], [], "", MODEL
    in_tok = out_tok = 0
    for _ in range(2):  # retry once if the model doesn't return exactly 3 lines
        ai = call_gemini(site, topic, api_key)
        in_tok += ai["input_tokens"]
        out_tok += ai["output_tokens"]
        ai_text = ai["text"]
        model_used = ai["model"]
        lines, facts = split_output(ai_text)
        if len(lines) == 3:
            break

    site_text = site["home"] + "\n" + site["pricing"]
    result = {
        "url": url,
        "lines": lines,
        "raw_output": ai_text,
        "model": model_used,
        "facts": [(f, verify_fact(f, site_text)) for f in facts],
        "fit": fit,
        "pricing_url": site["pricing_url"],
        "site_text": site_text,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost": cost_usd(in_tok, out_tok),
    }
    if len(lines) == 3:  # only remember good results
        cache[key] = result
    return {**result, "cached": False, "seconds": time.time() - started}


def record_cost(result: dict):
    """Add this run to the running totals shown in the sidebar."""
    s = st.session_state
    s["runs"] = s.get("runs", 0) + 1
    s["paid_runs"] = s.get("paid_runs", 0) + (0 if result["cached"] else 1)
    s["spent"] = s.get("spent", 0.0) + (0.0 if result["cached"] else result["cost"])


# =============================================================================
# STEP 6: the web page
# =============================================================================

ICON = {"found": "✅", "partial": "🟡", "not found": "⚠️"}


def show_result(r: dict):
    """Draw one result: fit check, opener, fact check, cost."""
    fit = r["fit"]
    st.subheader(f"Fit check: {fit['label']} ({fit['score']}/3)")
    for ok, name, detail in fit["checks"]:
        st.markdown(f"{'✅' if ok else '❌'} **{name}** · {detail}")

    st.subheader("Opener")
    if len(r["lines"]) == 3:
        st.info("\n\n".join(r["lines"]))
        st.code("\n".join(r["lines"]), language=None)  # has a copy button
    else:
        st.warning("The model didn't return exactly 3 lines. Here's what it wrote:")
        st.markdown(r["raw_output"])

    if r["facts"]:
        st.subheader("Fact check")
        for fact, status in r["facts"]:
            st.markdown(f"{ICON[status]} \"{fact}\" · *{status} on the site*")

    if r["cached"]:
        st.caption("♻️ From cache: no AI call, cost $0.")
    else:
        st.caption(
            f"Model: {r['model']} · {r['input_tokens']:,} input + {r['output_tokens']:,} output tokens · "
            f"${r['cost']:.5f} this run · {r['seconds']:.1f}s"
        )

    with st.expander("What the model read"):
        if r["pricing_url"]:
            st.caption(f"Pricing page used: {r['pricing_url']}")
        st.text(r["site_text"])


def friendly_error(e: Exception) -> str:
    """Short, human error messages."""
    if isinstance(e, requests.exceptions.Timeout):
        return "The website took too long to respond."
    if isinstance(e, requests.exceptions.HTTPError):
        return f"The website refused the request ({e.response.status_code})."
    if isinstance(e, requests.exceptions.RequestException):
        return "Couldn't open that website. Check the address."
    return str(e)


st.set_page_config(page_title="Founder Opener Drafter", page_icon="✉️", layout="centered")
st.title("✉️ Founder Opener Drafter")
st.caption(
    "Paste a software company's website. Get a fit check and a 3-line cold email "
    "opener for its founder, with every fact checked against the site."
)

api_key = get_api_key()
if not api_key:
    st.error("No GEMINI_API_KEY found. Add it in Streamlit → Settings → Secrets (see README).")
    st.stop()

topic = st.text_input("What is your email about?", value=DEFAULT_TOPIC,
                      help="Line 3 of the opener bridges towards this.")

tab_one, tab_many = st.tabs(["One website", "Many websites"])

with tab_one:
    with st.form("one"):
        url_in = st.text_input("Company website", placeholder="e.g. plausible.io")
        go = st.form_submit_button("Draft opener", type="primary")
    if go:
        try:
            with st.spinner("Reading the site and writing the opener..."):
                result = run(url_in, topic, api_key)
            record_cost(result)
            show_result(result)
        except Exception as e:
            st.error(friendly_error(e))

with tab_many:
    with st.form("many"):
        urls_in = st.text_area(f"One website per line (up to {BULK_LIMIT})", height=180,
                               placeholder="plausible.io\nfathom.video\nbuttondown.com")
        go_many = st.form_submit_button("Draft all", type="primary")
    if go_many:
        urls = list(dict.fromkeys(u.strip() for u in urls_in.splitlines() if u.strip()))[:BULK_LIMIT]
        if not urls:
            st.warning("Add at least one website.")
        rows, bar = [], st.progress(0.0) if urls else None
        for i, u in enumerate(urls):
            try:
                r = run(u, topic, api_key)
                record_cost(r)
                verified = sum(status == "found" for _, status in r["facts"])
                rows.append({
                    "website": u,
                    "fit": f"{r['fit']['label']} ({r['fit']['score']}/3)",
                    "opener": "\n".join(r["lines"]),
                    "facts verified": f"{verified}/{len(r['facts'])}",
                    "cost (USD)": 0.0 if r["cached"] else round(r["cost"], 5),
                    "error": "",
                })
                if not r["cached"] and i < len(urls) - 1:
                    time.sleep(BULK_DELAY_SECONDS)
            except Exception as e:
                rows.append({"website": u, "fit": "", "opener": "", "facts verified": "",
                             "cost (USD)": 0.0, "error": friendly_error(e)[:150]})
            bar.progress((i + 1) / len(urls))
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True)
            st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8"),
                               file_name="openers.csv", mime="text/csv")

# ---------- Sidebar: what this is costing ----------
with st.sidebar:
    st.header("💰 Cost")
    runs = st.session_state.get("runs", 0)
    if not runs:
        st.caption("Draft an opener to see costs here.")
    else:
        paid = st.session_state.get("paid_runs", 0)
        spent = st.session_state.get("spent", 0.0)
        avg = spent / paid if paid else 0.0
        st.metric("Spent this session", f"${spent:.4f}")
        st.metric("Average per new site", f"${avg:.5f}")
        st.metric("Served from cache", f"{runs - paid} of {runs}")
        st.metric("At 1,000 new sites a day", f"${avg * 1000:.2f}/day")
        st.caption(f"≈ ${avg * 1000 * 30:,.0f} a month, before cache savings.")
    st.caption(f"Prices used: ${PRICE_INPUT_PER_M}/M input, ${PRICE_OUTPUT_PER_M}/M output tokens.")

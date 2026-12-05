# Founder Opener Drafter

Paste a software company's website. Get a fit check and a 3-line cold email opener for its founder, with every fact checked against the site.

## What it does
| Feature | Runs in | Cost |
|---|---|---|
| Fetch homepage + pricing page, strip menus and scripts, trim text | Code | Free |
| Fit check: sells software? paid self-serve plans? looks small? (score /3) | Code | Free |
| Write the 3-line opener and quote the phrases it used | Model (Gemini Flash) | Per token |
| Check the reply has 3 lines, retry once if not | Code | Free |
| Fact check every quoted phrase against the real site (✅ / 🟡 / ⚠️) | Code | Free |
| Cache: the same site twice costs $0 | Code | Free |
| Cost panel: per run, per session, projected at 1,000 runs a day | Code | Free |
| Bulk mode: up to 20 sites, download as CSV | Code + model | Per token |

## Run it online (free)
1. Get a free Gemini API key at https://aistudio.google.com/apikey
2. Upload `app.py`, `requirements.txt` and `README.md` to a public GitHub repo.
3. At https://share.streamlit.io click **Create app**, choose the repo and `app.py`.
4. Under **Advanced settings → Secrets** paste: `GEMINI_API_KEY = "your-key"` and deploy.

## Run it on your computer
```
pip install -r requirements.txt
export GEMINI_API_KEY=your-key        # Windows: set GEMINI_API_KEY=your-key
streamlit run app.py
```

## Settings
Model name, prices per million tokens and text limits are at the top of `app.py`. Check Google's current model names and prices before quoting costs.

"""shared helpers: endpoints, polite GET with retry, paths."""
import time, pathlib, requests

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
GAMMA = "https://gamma-api.polymarket.com"   # polymarket market metadata
CLOB = "https://clob.polymarket.com"         # polymarket prices + order books
PMDATA = "https://data-api.polymarket.com/v2"  # polymarket trades

K_SERIES = "KXNCAAMBGAME"   # kalshi: men's college basketball game winner
PM_SERIES = 10470           # polymarket: "cbb" college basketball

DATA = pathlib.Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)

_s = requests.Session()
_s.headers["User-Agent"] = "mfams-edge-finder/0.1 (student research)"

def get(url, params=None, tries=8, quiet=False):
    """GET -> json. backs off on 429 / 5xx. returns None on other errors."""
    for i in range(tries):
        try:
            r = _s.get(url, params=params, timeout=30)
        except requests.RequestException as e:
            time.sleep(2 + 2 * i); continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(1 + 2 * i); continue
        if r.status_code >= 400:
            if not quiet: print("ERR", r.status_code, r.url, r.text[:200])
            return None
        return r.json()
    if not quiet: print("gave up:", url)
    return None

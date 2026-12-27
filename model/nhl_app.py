#!/usr/bin/env python3
"""
nhl_app.py - lokalna databaza NHL hracov + odhad fair kurzov (bez marze), ukladanie tipov a vyhodnotenie.
Model deli asistencie/goly/body na cast v rovnovahe a cast na presilovke (PP).

Instalacia:   pip install requests
(volitelne)   pip install streamlit pandas     # pre graficke rozhranie nhl_ui.py

 1) update:   python nhl_app.py update --seasons now 20252026      (zapasy + PP minuty)
              python nhl_app.py update --pp-only --seasons now 20252026   (len PP minuty, rychle)
 2) pp:       python nhl_app.py pp NYR NYI            (kto hra presilovky)
 3) backtest: python nhl_app.py backtest --stat assists --line 0.5
              (casovy test na novsej casti dat + ulozi finalnu kalibraciu do calib.json)
 4) predict:  python nhl_app.py predict "Adam Fox=1.74/1.95" "Barzal#3.1=2.15/1.61" --stat assists --line 0.5
      format hraca:  Meno[@SUPER][#PPminuty][=over/under]
      klavesy: ENTER/medzera = dalsi hrac, q = koniec;  --no-pause, --sort edge, --no-log
      predikcie s kurzami sa AUTOMATICKY ULOZIA do databazy (vsetky, aj bez edge)
 5) settle:   python nhl_app.py settle                (po zapasoch: stiahne vysledky a vyhodnoti tipy)
 6) report:   python nhl_app.py report [--min-edge 0.04]   (model vs Tipsport, ROI podla pasma edge)
"""
import argparse
import datetime as dt
import json
import math
import os
import sqlite3
import sys
import time
import unicodedata

import requests

BASE = "https://api-web.nhle.com/v1"
STATS_REST = "https://api.nhle.com/stats/rest/en/skater/timeonice"
DB_PATH = "nhl.db"
CALIB_PATH = "calib.json"
STATS = ("goals", "assists", "points", "shots")
PP_COL = {"goals": "pp_goals", "assists": "pp_assists", "points": "pp_points"}

PRIOR_MINUTES = 100     # sila priorov pre rovnovahu (v minutach)
PP_PRIOR_MIN = 60       # sila priorov pre presilovku (v PP minutach)
HALF_LIFE = 15          # polcas rozpadu vahy zapasov
TOI_N = 10              # kolko poslednych zapasov na odhad casu na lade
OPP_SHRINK_MIN = 3000
KELLY_FRACTION = 0.25
TIER_CUTS = {"F": (14.0, 18.0), "D": (18.0, 22.0)}   # priemerny TOI (min)
PP_CUTS = (0.8, 2.5)                                  # PP minuty/zapas: bez PP | PP2 | PP1
PP_ROLE = ("bez PP", "PP2", "PP1")

_session = requests.Session()


# ---------------------------------------------------------------- API / DB
def get(path):
    for attempt in range(3):
        try:
            r = _session.get(BASE + path, timeout=15)
            r.raise_for_status()
            time.sleep(0.15)
            return r.json()
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1.5)


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS players(
            id INTEGER PRIMARY KEY, name TEXT, team TEXT, pos TEXT);
        CREATE TABLE IF NOT EXISTS games(
            player_id INTEGER, game_id INTEGER, date TEXT, opp TEXT, home INTEGER,
            toi REAL, goals INTEGER, assists INTEGER, points INTEGER, shots INTEGER,
            pp_goals INTEGER DEFAULT 0, pp_assists INTEGER DEFAULT 0, pp_points INTEGER DEFAULT 0,
            PRIMARY KEY(player_id, game_id));
        CREATE TABLE IF NOT EXISTS pp_usage(
            player_id INTEGER, season INTEGER, pp_toi REAL, PRIMARY KEY(player_id, season));
        CREATE TABLE IF NOT EXISTS bets(
            player_id INTEGER, name TEXT, team TEXT, opp TEXT, game_date TEXT, stat TEXT, line REAL,
            odds_over REAL, odds_under REAL, p_model REAL, p_book REAL, lam REAL, pp_min REAL,
            edge_over REAL, edge_under REAL, side TEXT, best_edge REAL, logged_at TEXT,
            status TEXT DEFAULT 'open', actual INTEGER, y_over INTEGER, profit REAL, settled_at TEXT,
            PRIMARY KEY(player_id, game_date, stat, line));
    """)
    cols = {r["name"] for r in con.execute("PRAGMA table_info(games)")}
    for c in ("pp_goals", "pp_assists", "pp_points"):   # migracia starej databazy
        if c not in cols:
            con.execute(f"ALTER TABLE games ADD COLUMN {c} INTEGER DEFAULT 0")
    con.commit()
    return con


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def toi_min(s):
    m, sec = s.split(":")
    return int(m) + int(sec) / 60


def season_id(today=None):
    t = today or dt.date.today()
    return t.year * 10000 + t.year + 1 if t.month >= 9 else (t.year - 1) * 10000 + t.year


def season_of(date_s):
    y, m = int(date_s[:4]), int(date_s[5:7])
    return y * 10000 + y + 1 if m >= 9 else (y - 1) * 10000 + y


def teams_list():
    return [t["teamAbbrev"]["default"] for t in get("/standings/now")["standings"]]


def roster(team):
    data = get(f"/roster/{team}/current")
    out = []
    for group, pos in (("forwards", "F"), ("defensemen", "D")):
        for p in data.get(group, []):
            out.append({"id": p["id"], "pos": pos, "team": team,
                        "name": f'{p["firstName"]["default"]} {p["lastName"]["default"]}'})
    return out


PP_REPORTS = ("timeonice", "powerplay")


def _rest_variants(sid):
    """Rozne tvary dopytu - API je vyberave na parametre, preto skusame viac moznosti."""
    both = f"gameTypeId=2 and seasonId<={sid} and seasonId>={sid}"
    flags = {"isAggregate": "false", "isGame": "false"}
    return [
        {"cayenneExp": f"seasonId={sid} and gameTypeId=2"},
        {"cayenneExp": f"gameTypeId=2 and seasonId={sid}"},
        {"cayenneExp": both},
        {**flags, "cayenneExp": both},
        {**flags, "cayenneExp": both, "factCayenneExp": "gamesPlayed>=1",
         "sort": '[{"property":"playerId","direction":"ASC"}]'},
    ]


def _rest_rows(report, sid):
    """Stiahne riadky z NHL stats REST API po strankach (100 riadkov), pre prvy tvar dopytu, ktory server prijme."""
    base = f"https://api.nhle.com/stats/rest/en/skater/{report}"
    errors = []
    for vi, variant in enumerate(_rest_variants(sid), 1):
        rows, start = [], 0
        try:
            while True:
                params = dict(variant, start=start, limit=100)
                r = _session.get(base, params=params, timeout=40)
                if r.status_code != 200:
                    raise requests.RequestException(f"{r.status_code}: {r.text[:120]}")
                data = r.json().get("data", [])
                rows += data
                if len(data) < 100:
                    return rows
                start += 100
        except (requests.RequestException, ValueError) as e:
            errors.append(f"tvar {vi}: {e}")
    raise requests.RequestException(" | ".join(errors))


def fetch_pp_usage(con, season):
    """PP minuty na zapas pre kazdeho hraca za sezonu (NHL stats REST API)."""
    sid = season_id() if season == "now" else int(season)
    vals = []
    for report in PP_REPORTS:
        try:
            data = _rest_rows(report, sid)
        except (requests.RequestException, ValueError) as e:
            print(f"VAROVANIE: report '{report}' pre {sid} zlyhal: {e}")
            continue
        for d in data:
            v = d.get("ppTimeOnIcePerGame")
            if v is None and d.get("ppTimeOnIce") and d.get("gamesPlayed"):
                v = d["ppTimeOnIce"] / d["gamesPlayed"]
            if v is not None:
                vals.append((d["playerId"], float(v)))
        if vals:
            break
        print(f"VAROVANIE: report '{report}' nema PP minuty (kluce: {sorted(data[0].keys()) if data else 'ziadne data'})")
    if not vals:
        print(f"VAROVANIE: PP minuty pre {sid} sa nepodarilo ziskat.")
        return
    scale = 60.0 if max(v for _, v in vals) > 30 else 1.0   # sekundy -> minuty
    con.executemany("INSERT OR REPLACE INTO pp_usage VALUES(?,?,?)",
                    [(pid, sid, v / scale) for pid, v in vals])
    con.commit()
    print(f"PP vyuzitie {sid}: {len(vals)} hracov")


def store_player_games(con, pid, season="now"):
    """Stiahne zapasovy log jedneho hraca a ulozi ho do databazy. Vrati pocet riadkov."""
    path = (f"/player/{pid}/game-log/now" if season == "now"
            else f"/player/{pid}/game-log/{season}/2")
    try:
        log = get(path).get("gameLog", [])
    except requests.RequestException:
        return 0
    rows = []
    for g in log:
        if not g.get("toi"):
            continue
        ppg, ppp = g.get("powerPlayGoals", 0), g.get("powerPlayPoints", 0)
        rows.append((pid, g["gameId"], g["gameDate"], g["opponentAbbrev"],
                     1 if g.get("homeRoadFlag") == "H" else 0, toi_min(g["toi"]),
                     g.get("goals", 0), g.get("assists", 0), g.get("points", 0),
                     g.get("shots", 0), ppg, max(ppp - ppg, 0), ppp))
    con.executemany(
        "INSERT OR REPLACE INTO games(player_id,game_id,date,opp,home,toi,goals,assists,"
        "points,shots,pp_goals,pp_assists,pp_points) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def update(con, seasons=("now",), teams=None):
    for team in teams or teams_list():
        n = 0
        for p in roster(team):
            con.execute("INSERT OR REPLACE INTO players VALUES(?,?,?,?)",
                        (p["id"], p["name"], p["team"], p["pos"]))
            for season in seasons:
                n += store_player_games(con, p["id"], season)
        con.commit()
        print(f"{team}: spracovane ({n} zapasovych riadkov)")
    for season in seasons:
        fetch_pp_usage(con, season)


# ------------------------------------------------------------------ model
def tier(pos, toi):
    lo, hi = TIER_CUTS[pos]
    return 0 if toi < lo else (1 if toi < hi else 2)


def pp_tier(m):
    return 0 if m < PP_CUTS[0] else (1 if m < PP_CUTS[1] else 2)


def load_usage(con):
    return {(r["player_id"], r["season"]): r["pp_toi"] for r in con.execute("SELECT * FROM pp_usage")}


def with_pp(rows, pid, usage):
    """Prida ku kazdemu zapasu 'pp_t' = priemerne PP minuty hraca v danej sezone."""
    return [dict(r, pp_t=usage.get((pid, season_of(r["date"])), 0.0)) for r in rows]


def priors(con, usage, before=None):
    """Miery na minutu: ('es'|'pp', stat, pozicia, tier); tier -1 = cela pozicia."""
    per = {}
    q = "SELECT g.*, p.pos pos FROM games g JOIN players p ON p.id = g.player_id"
    args = ()
    if before:
        q += " WHERE g.date < ?"
        args = (before,)
    for r in con.execute(q, args):
        pp_t = usage.get((r["player_id"], season_of(r["date"])), 0.0)
        d = per.setdefault(r["player_id"], {"pos": r["pos"], "n": 0, "toi": 0.0, "pp": 0.0,
                                            "es_min": 0.0, "ev": {s: [0.0, 0.0] for s in STATS}})
        d["n"] += 1
        d["toi"] += r["toi"]
        d["pp"] += pp_t
        d["es_min"] += max(r["toi"] - pp_t, 1.0)
        for s in STATS:
            col = PP_COL.get(s)
            ppv = r[col] if col else 0
            d["ev"][s][0] += r[s] - ppv
            d["ev"][s][1] += ppv
    acc = {}

    def add(key, ev, mins):
        a = acc.setdefault(key, [0.0, 0.0])
        a[0] += ev
        a[1] += mins

    for d in per.values():
        t_es, t_pp = tier(d["pos"], d["toi"] / d["n"]), pp_tier(d["pp"] / d["n"])
        for s in STATS:
            has = PP_COL.get(s) is not None
            mins = d["es_min"] if has else d["toi"]
            for t in (t_es, -1):
                add(("es", s, d["pos"], t), d["ev"][s][0], mins)
            if has:
                for t in (t_pp, -1):
                    add(("pp", s, d["pos"], t), d["ev"][s][1], d["pp"])
    out = {k: v[0] / v[1] for k, v in acc.items() if v[1] > 0}
    out["has_pp"] = bool(usage)
    return out


def opp_factors(con, stat, before=None):
    w, args = (" WHERE date < ?", (before,)) if before else ("", ())
    t = con.execute(f"SELECT SUM({stat}) s, SUM(toi) m FROM games{w}", args).fetchone()
    if not t["m"]:
        return {}
    league = t["s"] / t["m"]
    out = {}
    for r in con.execute(f"SELECT opp, SUM({stat}) s, SUM(toi) m FROM games{w} GROUP BY opp", args):
        out[r["opp"]] = (r["s"] + league * OPP_SHRINK_MIN) / (r["m"] + OPP_SHRINK_MIN) / league
    return out


def expected(hist, stat, pri, pos, opp_f=1.0, pp_exp=None):
    """hist = zapasy hraca (dict s 'pp_t'), NAJNOVSIE PRVE.
    Vrati (lambda, ocakavany TOI, ocakavane PP minuty) alebo None."""
    if len(hist) < 5:
        return None
    recent = hist[:TOI_N]
    toi = sum(g["toi"] for g in recent) / len(recent)
    col = PP_COL.get(stat) if pri.get("has_pp") else None
    pp_m = 0.0
    if col:
        pp_m = min(hist[0]["pp_t"] if pp_exp is None else pp_exp, toi * 0.5)
    prior_es = pri.get(("es", stat, pos, tier(pos, toi)), pri.get(("es", stat, pos, -1), 0.0))
    wa_es = wm_es = wa_pp = wm_pp = 0.0
    for i, g in enumerate(hist):
        w = 0.5 ** (i / HALF_LIFE)
        if col:
            wa_es += w * (g[stat] - g[col])
            wm_es += w * max(g["toi"] - g["pp_t"], 1.0)
            wa_pp += w * g[col]
            wm_pp += w * g["pp_t"]
        else:
            wa_es += w * g[stat]
            wm_es += w * g["toi"]
    es_rate = (wa_es + prior_es * PRIOR_MINUTES) / (wm_es + PRIOR_MINUTES)
    lam = es_rate * (toi - pp_m)
    if col:
        prior_pp = pri.get(("pp", stat, pos, pp_tier(pp_m)), pri.get(("pp", stat, pos, -1), 0.0))
        pp_rate = (wa_pp + prior_pp * PP_PRIOR_MIN) / (wm_pp + PP_PRIOR_MIN)
        lam += pp_rate * pp_m
    return lam * opp_f, toi, pp_m


def p_over(lam, line):
    k = int(math.floor(line)) + 1  # line 0.5 -> aspon 1, line 1.5 -> aspon 2
    cdf = sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k))
    return 1 - cdf


def no_vig(over, under):
    io, iu = 1 / over, 1 / under
    s = io + iu
    return io / s, iu / s, s - 1


def kelly(p, odds):
    b = odds - 1
    return max(0.0, (p * b - (1 - p)) / b) * KELLY_FRACTION


# ------------------------------------------------------------ kalibracia
def _logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def fit_platt(ps, ys, iters=50):
    """Logisticka kalibracia p' = sigmoid(a*logit(p)+b), Newtonova metoda."""
    xs = [_logit(p) for p in ps]
    a, b = 1.0, 0.0
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            q = 1 / (1 + math.exp(-(a * x + b)))
            e, w = q - y, q * (1 - q)
            ga += e * x
            gb += e
            haa += w * x * x
            hab += w * x
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db_ = (-hab * ga + haa * gb) / det
        a -= da
        b -= db_
        if abs(da) + abs(db_) < 1e-8:
            break
    return a, b


def load_calib():
    if os.path.exists(CALIB_PATH):
        with open(CALIB_PATH) as f:
            return json.load(f)
    return {}


def apply_calib(p, calib, stat, line):
    ab = calib.get(f"{stat}|{line}")
    if not ab:
        return p
    return 1 / (1 + math.exp(-(ab[0] * _logit(p) + ab[1])))


# ------------------------------------------------------------- predikcia
def _today():
    return dt.date.today()


def history(con, pid):
    return con.execute("SELECT * FROM games WHERE player_id=? ORDER BY date DESC", (pid,)).fetchall()


def find_player(con, q):
    q = norm(q)
    allp = con.execute("SELECT * FROM players").fetchall()
    exact = [p for p in allp if norm(p["name"]) == q]
    return exact or [p for p in allp if q in norm(p["name"])]


def next_opponents():
    out = {}
    try:
        data = get("/schedule/now")
    except requests.RequestException:
        return out
    today = dt.date.today().isoformat()
    for day in data.get("gameWeek", []):
        if day["date"] < today:
            continue
        for g in day.get("games", []):
            a, h = g["awayTeam"]["abbrev"], g["homeTeam"]["abbrev"]
            out.setdefault(a, (h, day["date"]))
            out.setdefault(h, (a, day["date"]))
    return out


def predict_rows(con, specs, stat="assists", line=0.5):
    """specs: 'Meno[@SUPER][#PPminuty][=over/under]'."""
    usage = load_usage(con)
    pri, of, nxt = priors(con, usage), opp_factors(con, stat), next_opponents()
    calib = load_calib()
    rows = []
    for spec in specs:
        left, _, odds_s = spec.partition("=")
        left, _, pp_s = left.partition("#")
        name, _, opp = left.partition("@")
        name, opp = name.strip(), opp.strip().upper() or None
        pp_override = float(pp_s.replace(",", ".")) if pp_s.strip() else None
        found = find_player(con, name)
        if len(found) != 1:
            msg = "nenajdeny" if not found else "viac hracov: " + ", ".join(
                f'{p["name"]} ({p["team"]})' for p in found[:5])
            rows.append({"name": name, "error": msg})
            continue
        p = found[0]
        nx = nxt.get(p["team"])
        opp = opp or (nx[0] if nx else None)
        game_date = nx[1] if nx else _today().isoformat()
        hist = with_pp(history(con, p["id"]), p["id"], usage)
        est = expected(hist, stat, pri, p["pos"], of.get(opp, 1.0), pp_override)
        if not est:
            rows.append({"name": p["name"], "error": "malo dat"})
            continue
        lam, toi, pp_m = est
        prob = apply_calib(p_over(lam, line), calib, stat, line)
        row = {"name": p["name"], "team": p["team"], "opp": opp or "?", "toi": round(toi, 1),
               "pp_min": round(pp_m, 1), "pp_role": PP_ROLE[pp_tier(pp_m)],
               "player_id": p["id"], "game_date": game_date, "lambda": round(lam, 3), "stat": stat, "line": line, "p_over": prob, "fair_over": 1 / prob,
               "fair_under": 1 / (1 - prob)}
        if odds_s:
            o, u = (float(x) for x in odds_s.split("/"))
            pb, _, margin = no_vig(o, u)
            row.update({"odds_over": o, "odds_under": u, "p_book": pb, "margin": margin,
                        "edge_over": prob * o - 1, "edge_under": (1 - prob) * u - 1,
                        "kelly_over": kelly(prob, o), "kelly_under": kelly(1 - prob, u)})
        rows.append(row)
    return rows


def show_pp(con, teams):
    """Vypise, kto hra presilovky: PP minuty/zapas, PP body v sezone a za poslednych 10 zapasov."""
    usage = load_usage(con)
    last = con.execute("SELECT MAX(date) d FROM games").fetchone()["d"]
    if not last:
        print("Prazdna databaza - spusti update.")
        return
    cur = season_of(last)
    if not any(k[1] == cur for k in usage):
        print("VAROVANIE: chybaju PP minuty pre aktualnu sezonu - spusti update.")
    for team in teams:
        print(f"\n=== {team} ===")
        out = []
        for p in con.execute("SELECT * FROM players WHERE team=?", (team,)).fetchall():
            hist = [g for g in history(con, p["id"]) if season_of(g["date"]) == cur]
            if not hist:
                continue
            u = usage.get((p["id"], cur), 0.0)
            out.append((u, p, len(hist), sum(g["pp_points"] for g in hist),
                        sum(g["pp_points"] for g in hist[:10])))
        for u, p, n, ppp, ppp10 in sorted(out, key=lambda x: -x[0]):
            print(f'{p["name"][:24]:25}{p["pos"]}  {PP_ROLE[pp_tier(u)]:7} {u:4.1f} min/zapas   '
                  f'PP body: {ppp:3d} za {n:2d} zapasov, poslednych 10: {ppp10}')
    print("\nPP1 >= 2.5 min/zapas, PP2 0.8-2.5, ostatni bez PP. Zmeny v zostave over rucne.")


# --------------------------------------------------------------- backtest
def _samples(con, stat, line, usage, pri, of, min_hist=10):
    """Predikcia pre kazdy hracsky zapas z historie PRED nim: (datum, p_model, p_frekvencia, y)."""
    out = []
    for p in con.execute("SELECT * FROM players").fetchall():
        rows = with_pp(con.execute("SELECT * FROM games WHERE player_id=? ORDER BY date ASC",
                                   (p["id"],)).fetchall(), p["id"], usage)
        hits = 0
        for i, g in enumerate(rows):
            y = 1 if g[stat] > line else 0
            if i >= min_hist:
                est = expected(rows[:i][::-1], stat, pri, p["pos"], of.get(g["opp"], 1.0))
                if est:
                    out.append((g["date"], p_over(est[0], line), (hits + 1) / (i + 2), y))
            hits += y
    return out


def _ll_br(ps, ys):
    eps, ll, br = 1e-6, 0.0, 0.0
    for p, y in zip(ps, ys):
        p = min(max(p, eps), 1 - eps)
        ll -= y * math.log(p) + (1 - y) * math.log(1 - p)
        br += (p - y) ** 2
    return ll / len(ys), br / len(ys)


def backtest(con, stat="assists", line=0.5, test_frac=0.3, min_hist=10):
    """Casovy backtest: priory, faktory supera aj kalibracia sa uci len z DAT PRED hranicou (cutoff),
    vyhodnocuje sa na novsej casti. Potom sa finalna kalibracia ulozi z vsetkych dat."""
    usage = load_usage(con)
    if not usage:
        print("VAROVANIE: v databaze nie su PP minuty - model bezi bez presilovkoveho rozdelenia. Spusti update.")
    dates = [r["d"] for r in con.execute("SELECT DISTINCT date d FROM games ORDER BY date")]
    if len(dates) < 20:
        print("Malo dat na backtest - spusti update (idealne aj s minulou sezonou).")
        return
    cutoff = dates[int(len(dates) * (1 - test_frac))]

    pri_t, of_t = priors(con, usage, before=cutoff), opp_factors(con, stat, before=cutoff)
    smp = _samples(con, stat, line, usage, pri_t, of_t, min_hist)
    train = [x for x in smp if x[0] < cutoff]
    test = [x for x in smp if x[0] >= cutoff]
    if len(train) < 500 or len(test) < 500:
        print(f"Malo dat na rozdelenie (trenovacia {len(train)}, testovacia {len(test)}).")
        return
    a, b = fit_platt([x[1] for x in train], [x[3] for x in train])

    def cal(p):
        return 1 / (1 + math.exp(-(a * _logit(p) + b)))

    ys = [x[3] for x in test]
    base_tr = sum(x[3] for x in train) / len(train)
    print(f"POCTIVY TEST: ucenie z dat pred {cutoff} ({len(train)} zapasov), "
          f"vyhodnotenie po {cutoff} ({len(test)} zapasov)")
    print(f"stat={stat}, line={line}, skutocna frekvencia v testovacej casti {sum(ys)/len(ys)*100:.1f} %\n")
    print(f'{"Model (testovacia cast)":38}{"LogLoss":>10}{"Brier":>9}')
    for label, ps in (("Model po kalibracii", [cal(x[1]) for x in test]),
                      ("Model pred kalibraciou", [x[1] for x in test]),
                      ("Frekvencia hraca (naivne)", [x[2] for x in test]),
                      ("Konstanta (liga z trenovacej casti)", [base_tr] * len(test))):
        ll, br = _ll_br(ps, ys)
        print(f"{label:38}{ll:10.4f}{br:9.4f}")
    print("\nKalibracia na testovacej casti: predikcia po kalibracii | realita")
    for k in range(10):
        lo, hi = k / 10, (k + 1) / 10
        sel = [x for x in test if lo <= cal(x[1]) < hi]
        if len(sel) >= 30:
            print(f"  {lo:.1f}-{hi:.1f}: n={len(sel):6d}  {sum(cal(x[1]) for x in sel)/len(sel)*100:5.1f} % | "
                  f"{sum(x[3] for x in sel)/len(sel)*100:5.1f} %")

    # finalna kalibracia z vsetkych dat (pouziva predict)
    pri, of = priors(con, usage), opp_factors(con, stat)
    allsmp = _samples(con, stat, line, usage, pri, of, min_hist)
    a2, b2 = fit_platt([x[1] for x in allsmp], [x[3] for x in allsmp])
    calib = load_calib()
    calib[f"{stat}|{line}"] = [a2, b2]
    with open(CALIB_PATH, "w") as f:
        json.dump(calib, f)
    print(f"\nFinalna kalibracia z vsetkych dat: a={a2:.3f}, b={b2:.3f} (ulozena do {CALIB_PATH}; predict ju pouzije)")
    print("Zostavajuci leak: PP minuty su priemer za celu sezonu (aj z buducnosti). Testuje sa proti naivnym "
          "odhadom, NIE proti trhu - na to sluzi 'report' z tvojich ulozenych tipov.")


# ----------------------------------------------------------- ukladanie tipov
def log_bets(con, rows):
    """Ulozi vsetky predikcie s kurzami (aj bez edge - na poctive vyhodnotenie)."""
    now = dt.datetime.now().isoformat(timespec="seconds")
    n = 0
    for r in rows:
        if "odds_over" not in r:
            continue
        ex = con.execute("SELECT status FROM bets WHERE player_id=? AND game_date=? AND stat=? AND line=?",
                         (r["player_id"], r["game_date"], r["stat"], r["line"])).fetchone()
        if ex and ex["status"] != "open":
            continue
        side, e, _odds, _fair, _k = _best(r)
        con.execute(
            "INSERT OR REPLACE INTO bets(player_id,name,team,opp,game_date,stat,line,odds_over,odds_under,"
            "p_model,p_book,lam,pp_min,edge_over,edge_under,side,best_edge,logged_at,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open')",
            (r["player_id"], r["name"], r["team"], r["opp"], r["game_date"], r["stat"], r["line"],
             r["odds_over"], r["odds_under"], r["p_over"], r["p_book"], r["lambda"], r["pp_min"],
             r["edge_over"], r["edge_under"], side, e, now))
        n += 1
    con.commit()
    return n


def settle(con):
    """Stiahne vysledky hracov z otvorenych tipov a vyhodnoti ich."""
    open_ = con.execute("SELECT * FROM bets WHERE status='open'").fetchall()
    if not open_:
        print("Ziadne otvorene tipy.")
        return
    today = _today()
    for pid in {b["player_id"] for b in open_}:
        store_player_games(con, pid, "now")
    con.commit()
    ok = void = wait = 0
    for b in open_:
        d0 = dt.date.fromisoformat(b["game_date"])
        d1 = (d0 + dt.timedelta(days=1)).isoformat()
        cands = con.execute("SELECT * FROM games WHERE player_id=? AND date>=? AND date<=? ORDER BY date",
                            (b["player_id"], b["game_date"], d1)).fetchall()
        g = next((c for c in cands if b["opp"] in (None, "?") or c["opp"] == b["opp"]), None)
        if g:
            y = 1 if g[b["stat"]] > b["line"] else 0
            if b["side"] == "over":
                profit = (b["odds_over"] - 1) if y else -1.0
            else:
                profit = (b["odds_under"] - 1) if not y else -1.0
            con.execute("UPDATE bets SET status='settled', actual=?, y_over=?, profit=?, settled_at=? "
                        "WHERE player_id=? AND game_date=? AND stat=? AND line=?",
                        (g[b["stat"]], y, profit, today.isoformat(),
                         b["player_id"], b["game_date"], b["stat"], b["line"]))
            ok += 1
        elif d0 <= today - dt.timedelta(days=3):
            con.execute("UPDATE bets SET status='void' WHERE player_id=? AND game_date=? AND stat=? AND line=?",
                        (b["player_id"], b["game_date"], b["stat"], b["line"]))
            void += 1
        else:
            wait += 1
    con.commit()
    print(f"Vyhodnotene: {ok} | zrusene (hrac nehral): {void} | caka na zapas: {wait}")
    print("Prehlad: python nhl_app.py report")


def report(con, min_edge=0.04):
    cnt = {r["status"]: r["c"] for r in con.execute("SELECT status, COUNT(*) c FROM bets GROUP BY status")}
    print(f"Tipy spolu: {sum(cnt.values())} | vyhodnotene {cnt.get('settled', 0)} | "
          f"otvorene {cnt.get('open', 0)} | zrusene {cnt.get('void', 0)}")
    rows = con.execute("SELECT * FROM bets WHERE status='settled'").fetchall()
    if rows:
        ys = [r["y_over"] for r in rows]
        llm, brm = _ll_br([r["p_model"] for r in rows], ys)
        llb, brb = _ll_br([r["p_book"] for r in rows], ys)
        print(f"\nMODEL vs TIPSPORT (bez marze) na {len(rows)} vyhodnotenych tipoch:")
        print(f"  Model     LogLoss {llm:.4f}   Brier {brm:.4f}")
        print(f"  Tipsport  LogLoss {llb:.4f}   Brier {brb:.4f}")
        print("  >> Model je presnejsi nez Tipsport." if llm < llb else
              "  >> Tipsport je zatial presnejsi nez model.")
        print("\nVYSLEDKY PODLA EDGE (vzdy strana s najvyssim edge, vklad 1 jednotka):")
        print(f'{"Edge tipu":14}{"pocet":>7}{"vyhry":>7}{"ROI":>9}{"+-95 %":>9}{"ocak. edge":>12}')
        for lo, hi, label in ((-9, 0, "pod 0 %"), (0, 0.04, "0 az 4 %"), (0.04, 0.08, "4 az 8 %"), (0.08, 9, "8 % a viac")):
            sel = [r for r in rows if lo <= r["best_edge"] < hi]
            if not sel:
                continue
            pr = [r["profit"] for r in sel]
            n, m = len(pr), sum(pr) / len(pr)
            sd = math.sqrt(sum((x - m) ** 2 for x in pr) / (n - 1)) if n > 1 else 0.0
            ci = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
            print(f'{label:14}{n:>7}{sum(1 for x in pr if x > 0):>7}{m*100:>+8.1f}%{ci*100:>8.1f}%'
                  f'{sum(r["best_edge"] for r in sel)/n*100:>+11.1f}%')
        print("\nPozor: ROI z malej vzorky je sum. Interval +- ukazuje, o kolko sa moze mylit; "
              "pri pocte pod ~300 tipov v pasme nerob zavery.")
    op = [r for r in con.execute("SELECT * FROM bets WHERE status='open' ORDER BY best_edge DESC")
          if r["best_edge"] >= min_edge]
    if op:
        print(f"\nOTVORENE tipy s edge >= {min_edge*100:.0f} %:")
        for r in op:
            odds = r["odds_over"] if r["side"] == "over" else r["odds_under"]
            lbl = ("Viac" if r["side"] == "over" else "Menej") + f' {r["line"]}'
            print(f'  {r["name"][:22]:23}{r["game_date"]}  {lbl:11} @ {odds:.2f}  edge {r["best_edge"]*100:+.1f} %')


# -------------------------------------------------------------------- CLI
STAT_SK = {"goals": "góly", "assists": "asistencie", "points": "body", "shots": "strely"}
RESET, BOLD, GREEN, YELLOW, RED = "\033[0m", "\033[1m", "\033[92m", "\033[93m", "\033[91m"
STRONG_EDGE, WEAK_EDGE = 0.08, 0.04
W = 66


def _getkey():
    """Jedna klavesa bez cakania na Enter (Windows); inde zalozne input()."""
    try:
        import msvcrt
    except ImportError:
        t = input()
        return t[:1] or "\r"
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):   # specialne klavesy (sipky a pod.)
        msvcrt.getwch()
        return ""
    if ch == "\x03":
        raise KeyboardInterrupt
    return ch


def _wait():
    print("\n  [ENTER alebo medzera = dalsi hrac,  q = koniec]", end="", flush=True)
    while True:
        k = _getkey()
        if k in ("\r", "\n", " "):
            print()
            return True
        if k.lower() == "q":
            print()
            return False


def _best(r):
    if "edge_over" not in r:
        return None
    if r["edge_over"] >= r["edge_under"]:
        return "over", r["edge_over"], r["odds_over"], r["fair_over"], r["kelly_over"]
    return "under", r["edge_under"], r["odds_under"], r["fair_under"], r["kelly_under"]


def _paint(e, text, color):
    if not color:
        return text
    code = GREEN if e >= STRONG_EDGE else (YELLOW if e >= WEAK_EDGE else RED)
    return f"{code}{text}{RESET}"


def print_card(r, color=True):
    line = r["line"]
    ov, un = f"Viac ako {line}", f"Menej ako {line}"
    po = r["p_over"]
    name = f"{BOLD}{r['name']}{RESET}" if color else r["name"]
    print("=" * W)
    print(f'{name}   {r["team"]} vs {r["opp"]}')
    print(f'TOI {r["toi"]:.1f} min | presilovka: {r["pp_role"]} ({r["pp_min"]:.1f} min) | '
          f'očakávané {STAT_SK[r["stat"]]}: {r["lambda"]:.2f}')
    print("-" * W)
    print(f'{"":24}{ov:>21}{un:>21}')
    has = "odds_over" in r
    if has:
        print(f'{"Tipsport kurz":24}{r["odds_over"]:>21.2f}{r["odds_under"]:>21.2f}')
        print(f'{"Tipsport bez marže":24}{r["p_book"]*100:>20.1f}%{(1-r["p_book"])*100:>20.1f}%')
    print(f'{"Náš model (šanca)":24}{po*100:>20.1f}%{(1-po)*100:>20.1f}%')
    print(f'{"Náš fér kurz":24}{r["fair_over"]:>21.2f}{r["fair_under"]:>21.2f}')
    if not has:
        return
    eo, eu = r["edge_over"], r["edge_under"]
    print(f'{"Edge (očak. zisk)":24}' + _paint(eo, f"{eo*100:>+20.1f}%", color)
          + _paint(eu, f"{eu*100:>+20.1f}%", color))
    print("-" * W)
    side, e, odds, fair, k = _best(r)
    label = ov if side == "over" else un
    if e >= STRONG_EDGE:
        print(_paint(e, f">> SILNÝ SIGNÁL: {label} @ {odds:.2f}  (edge {e*100:+.1f} %, náš fér kurz {fair:.2f})", color))
    elif e >= WEAK_EDGE:
        print(_paint(e, f">> Slabý signál: {label} @ {odds:.2f}  (edge {e*100:+.1f} %, náš fér kurz {fair:.2f})", color))
    else:
        print(_paint(e, ">> Bez hodnoty: žiadna strana nie je nad +4 %", color))
    if e >= WEAK_EDGE:
        print(f"   Kelly (1/4): {k*100:.1f} % banku | marža Tipsportu {r['margin']*100:.1f} %")
    else:
        print(f"   marža Tipsportu {r['margin']*100:.1f} %")


def print_rows(rows, pause=False, sort="input"):
    color = sys.stdout.isatty()
    if sort == "edge":
        rows = sorted(rows, key=lambda r: -_best(r)[1] if _best(r) else 1)
    for i, r in enumerate(rows):
        if "error" in r:
            print(f'\n{r["name"]}: CHYBA - {r["error"]}')
            continue
        print()
        print_card(r, color)
        if pause and i < len(rows) - 1 and not _wait():
            break
    ranked = sorted((r for r in rows if "edge_over" in r), key=lambda r: -_best(r)[1])
    if ranked:
        print("\n" + "=" * W)
        print("SÚHRN (zoradené podľa najlepšieho edge)")
        print(f'{"Hráč":24}{"Strana":>14}{"Kurz":>8}{"Náš fér":>9}{"Edge":>11}')
        for r in ranked:
            side, e, odds, fair, k = _best(r)
            sd = ("Viac" if side == "over" else "Menej") + f' {r["line"]}'
            print(f'{r["name"][:23]:24}{sd:>14}{odds:>8.2f}{fair:>9.2f}' + _paint(e, f"{e*100:>+10.1f}%", color))
    print("\nEdge je len očakávanie modelu (chyba pár percentuálnych bodov). Over zostavy, zranenia a PP (#minúty).")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update")
    u.add_argument("--seasons", nargs="+", default=["now"])
    u.add_argument("--teams", nargs="+")
    u.add_argument("--pp-only", action="store_true", help="stiahne len PP minuty (rychle)")
    pp = sub.add_parser("pp")
    pp.add_argument("teams", nargs="+")
    pr = sub.add_parser("predict")
    pr.add_argument("players", nargs="+")
    pr.add_argument("--stat", choices=STATS, default="assists")
    pr.add_argument("--line", type=float, default=0.5)
    pr.add_argument("--no-pause", action="store_true", help="vypise vsetkych hracov naraz")
    pr.add_argument("--no-log", action="store_true", help="neuklada tipy do databazy")
    pr.add_argument("--sort", choices=("input", "edge"), default="input",
                    help="poradie hracov: ako ich zadas, alebo podla najlepsieho edge")
    bt = sub.add_parser("backtest")
    bt.add_argument("--stat", choices=STATS, default="assists")
    bt.add_argument("--line", type=float, default=0.5)
    bt.add_argument("--test-frac", type=float, default=0.3, help="podiel najnovsich dni na testovanie")
    sub.add_parser("settle")
    rp = sub.add_parser("report")
    rp.add_argument("--min-edge", type=float, default=0.04)
    a = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if os.name == "nt":
        os.system("")   # zapne farby v termináli Windows
    con = db()
    if a.cmd == "update":
        if a.pp_only:
            for season in a.seasons:
                fetch_pp_usage(con, season)
        else:
            update(con, a.seasons, a.teams)
    elif a.cmd == "pp":
        show_pp(con, [t.upper() for t in a.teams])
    elif a.cmd == "predict":
        rows = predict_rows(con, a.players, a.stat, a.line)
        print_rows(rows, pause=sys.stdin.isatty() and not a.no_pause, sort=a.sort)
        if not a.no_log:
            n = log_bets(con, rows)
            if n:
                print(f"\nUlozenych tipov: {n}. Po zapasoch spusti: python nhl_app.py settle")
    elif a.cmd == "settle":
        settle(con)
    elif a.cmd == "report":
        report(con, a.min_edge)
    else:
        backtest(con, a.stat, a.line, a.test_frac)


if __name__ == "__main__":
    main()

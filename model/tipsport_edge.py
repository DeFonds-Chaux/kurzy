#!/usr/bin/env python3
"""
tipsport_edge.py - precita skopirovanu stranku zapasu NHL z Tipsportu a spocita edge
naraz pre goly, asistencie, body a strely hracov, strely timov a dvojminutove tresty.

Musi byt v tom istom priecinku ako nhl_app.py, nhl.db, tymy.csv a presilovky.csv.
Instalacia:  pip install requests numpy

  python tipsport_edge.py              spusti a nechaj bezat. V prehliadaci otvor zapas, Ctrl+A, Ctrl+C.
  python tipsport_edge.py file x.txt   to iste zo suboru
  python tipsport_edge.py tips         otvorene tipy zo vsetkych zapasov, zoradene podla edge
  python tipsport_edge.py settle       po zapasoch: stiahne vysledky a vyhodnoti tipy
  python tipsport_edge.py report       model vs Tipsport a ROI, kazdy trh zvlast
  python tipsport_edge.py test         test presnosti modelu na novsich zapasoch

Tipy sa ukladaju do vlastnej databazy edge_tips.db. Statistika v nhl_app.py sa nemeni.
"""
import argparse
import base64
import collections
import csv
import datetime as dt
import math
import os
import re
import sqlite3
import sys
import time
import zlib

import numpy as np
import requests

import nhl_app as n

TIPS_DB = "edge_tips.db"
MIN_EDGE = 0.04          # od akeho edge sa tip ukaze ako signal
SUSPICIOUS = 0.15        # nad tymto skor chyba modelu / nova informacia nez dar
FRESH_HOURS = 8          # ako dlho povazujeme stiahnute zapasy hraca za cerstve
MIN_GAMES = 10
K_SHRINK = 300.0         # minuty, sila stiahnutia k priemeru
HL_LONG, HL_SHORT, HL_PP = 60, 10, 8
STATS = ("goals", "assists", "points", "shots")
TSTATS = ("tshots", "tpens")            # strely timov/zapasu, dvojminutove tresty (zakladna hracia doba)
ALL = STATS + TSTATS
SK = {"goals": "góly", "assists": "asistencie", "points": "body", "shots": "strely",
      "tshots": "strely tímu", "tpens": "tresty 2min"}
TEAMS_CSV = "tymy.csv"
PP_CSV = "presilovky.csv"
MODEL_VER = 2            # 2 = presilovky len z odohranych zapasov, strely na 60 minut
DERBY = 1.25             # o kolko viac trestov nez model musi padat vo vzajomnych zapasoch, aby sme tip vynechali

TEAMS = {
    "Anaheim Ducks": "ANA", "Boston Bruins": "BOS", "Buffalo Sabres": "BUF", "Calgary Flames": "CGY",
    "Carolina Hurricanes": "CAR", "Chicago Blackhawks": "CHI", "Colorado Avalanche": "COL",
    "Columbus Blue Jackets": "CBJ", "Dallas Stars": "DAL", "Detroit Red Wings": "DET",
    "Edmonton Oilers": "EDM", "Florida Panthers": "FLA", "Los Angeles Kings": "LAK",
    "Minnesota Wild": "MIN", "Montreal Canadiens": "MTL", "Nashville Predators": "NSH",
    "New Jersey Devils": "NJD", "New York Islanders": "NYI", "New York Rangers": "NYR",
    "Ottawa Senators": "OTT", "Philadelphia Flyers": "PHI", "Pittsburgh Penguins": "PIT",
    "San Jose Sharks": "SJS", "Seattle Kraken": "SEA", "St. Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL", "Toronto Maple Leafs": "TOR", "Utah Mammoth": "UTA",
    "Utah Hockey Club": "UTA", "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH", "Winnipeg Jets": "WPG",
}


class PageError(Exception):
    pass


def key(s):
    return re.sub(r"[^a-z0-9]+", " ", n.norm(s)).strip()


TEAM_KEYS = {key(k): v for k, v in TEAMS.items()}
NICKS = {k.split()[-1]: v for k, v in TEAM_KEYS.items() if k.split()[-1] != "club"}


def team_of(line):
    """Skratka timu; zvladne aj iny zapis mesta ('St.Louis Blues', 'NY Rangers')."""
    k = key(line)
    if k in TEAM_KEYS:
        return TEAM_KEYS[k]
    w = k.split()
    return NICKS.get(w[-1]) if 1 <= len(w) <= 4 else None


# ----------------------------------------------------------- citanie stranky
def parse_date(s, now):
    """'Zajtra | 0:07' -> datum zapasu podla NHL (vychodne pobrezie USA)."""
    t = re.search(r"\b(\d{1,2}):(\d{2})\b", s)
    if not t or len(s) > 40:
        return None
    k = key(s)
    if "pozajtra" in k:
        day = now.date() + dt.timedelta(days=2)
    elif "zajtra" in k:
        day = now.date() + dt.timedelta(days=1)
    elif "dnes" in k:
        day = now.date()
    else:
        m = re.search(r"\b(\d{1,2})\.\s*(\d{1,2})\.", s)
        if not m:
            return None
        try:
            day = dt.date(now.year, int(m[2]), int(m[1]))
        except ValueError:
            return None
        if day < now.date() - dt.timedelta(days=180):
            day = day.replace(year=now.year + 1)
    start = dt.datetime.combine(day, dt.time(int(t[1]), int(t[2])))
    return start, (start - dt.timedelta(hours=6)).date().isoformat()


def is_match_page(text):
    k = key(text)
    return (("da gol" in k or "ziska bod" in k or "menej ako" in k)
            and len({team_of(x) for x in text.splitlines()} - {None}) >= 2)


def parse_page(text, now=None):
    now = now or dt.datetime.now()
    lines = [x.strip() for x in text.replace("\xa0", " ").splitlines() if x.strip()]
    home = away = when = None
    for i in range(1, len(lines) - 1):
        a, b = team_of(lines[i - 1]), team_of(lines[i + 1])
        w = parse_date(lines[i], now) if a and b and a != b else None
        if w:
            home, away, when = a, b, w
            break
    if not when:
        raise PageError("nenasiel som hlavicku zapasu (tim, cas, tim). Skopiruj celu stranku jedneho "
                        "zapasu NHL, ktory este nezacal.")
    props, dup = parse_props(lines)
    return dict(home=home, away=away, start=when[0], date=when[1], props=props, dup=dup,
                tprops=parse_team_props(lines))


def num_at(lines, j):
    if j < len(lines) and re.fullmatch(r"\d+[.,]\d+", lines[j]):
        return float(lines[j].replace(",", "."))
    return None


def parse_props(lines):
    """Kurzy na hracov: riadok s menom a pod nim dve strany stavky."""
    num = lambda j: num_at(lines, j)
    props, dup, seen = [], 0, {}
    for i, name in enumerate(lines[:-2]):
        name = re.sub(r"\s*\(\d{4}\)$", "", name)       # "Aho Sebastian (1997)": rok narodenia pri menovcoch
        if key(name) in TEAM_KEYS or "," in name or re.search(r"\d", name) or " " not in name:
            continue
        lab, k3 = key(lines[i + 1]), key(lines[i + 3]) if i + 3 < len(lines) else ""
        o1, o2 = num(i + 2), num(i + 4)
        stat = line = over = under = None
        if lab == "da gol":
            if k3 != "neda gol" or o1 is None or o2 is None:
                continue                          # bez kurzu na "Neda gol" sa neda odstranit marza
            stat, line, over, under = "goals", 0.5, o1, o2
        elif lab == "ziska bod":
            if k3 != "neziska bod" or o1 is None or o2 is None:
                continue
            stat, line, over, under = "points", 0.5, o1, o2
        else:
            m = re.fullmatch(r"(Menej|Viac) ako (\d+\.5)", lines[i + 1])
            m2 = re.fullmatch(r"(Menej|Viac) ako (\d+\.5)", lines[i + 3]) if i + 3 < len(lines) else None
            if not (m and m2) or m[2] != m2[2] or m[1] == m2[1] or o1 is None or o2 is None:
                continue
            line = float(m[2])
            stat = "assists" if line == 0.5 else "shots"
            under, over = (o1, o2) if m[1] == "Menej" else (o2, o1)
        if (name, stat, line) in seen:
            dup += seen[name, stat, line] != (over, under)
            continue
        seen[name, stat, line] = (over, under)
        props.append(dict(raw=name, stat=stat, line=line, over=over, under=under))
    return props, dup


def parse_team_props(lines):
    """Strely a tresty: za kurzami 'Obaja rovnako' idu hranice na cely zapas, potom domaci a hostia."""
    num = lambda j: num_at(lines, j)
    out = []
    for i, x in enumerate(lines):
        if key(x) != "obaja rovnako" or num(i + 1) is None or not team_of(lines[min(i + 2, len(lines) - 1)]):
            continue
        run, j = [], i + 4
        while j + 3 < len(lines):
            a, b = (re.fullmatch(r"(Menej|Viac) ako (\d+\.5)", lines[q]) for q in (j, j + 2))
            o1, o2 = num(j + 1), num(j + 3)
            if not (a and b) or a[2] != b[2] or a[1] == b[1] or o1 is None or o2 is None:
                break
            run.append((float(a[2]),) + ((o2, o1) if a[1] == "Menej" else (o1, o2)))
            j += 4
        if not run:
            continue
        stat = "tshots" if run[0][0] >= 35 else "tpens"
        cut = next((q for q in range(1, len(run)) if run[q][0] <= run[q - 1][0]), len(run))
        total, rest = run[:cut], run[cut:]
        if len(rest) != 2 or max(r[0] for r in rest) >= total[0][0]:
            rest = []                                    # nevieme, ktora hranica patri ktoremu timu
        out += [dict(who="total", stat=stat, line=l, over=o, under=u) for l, o, u in total]
        out += [dict(who=w, stat=stat, line=l, over=o, under=u) for w, (l, o, u) in zip(("home", "away"), rest)]
    return out


def match_player(raw, players):
    """'Moser Janis' / 'Tkachuk Brady' -> zoznam hracov z databazy (bezne jeden, pri menovcoch viac)."""
    toks = key(raw).split()
    exact = [p for p in players if sorted(key(p["name"]).split()) == sorted(toks)]
    if exact:
        return exact
    best = []
    for p in players:
        pt = key(p["name"]).split()
        for cut in range(1, len(toks)):
            sur, first = toks[:cut], toks[cut:]
            if len(pt) > len(sur) and pt[-len(sur):] == sur:
                f = pt[:-len(sur)]
                if f[0] == first[0] or f[0].startswith(first[0][:3]) or first[0].startswith(f[0][:3]):
                    best.append((2, p))
                elif f[0][0] == first[0][0]:
                    best.append((1, p))
    if not best:
        return []
    top = max(s for s, _ in best)
    c = {p["id"]: p for s, p in best if s == top}
    return list(c.values())


# ------------------------------------------------------------------- model
class Model:
    """Poissonova regresia. Kazdy zapas sa predpoveda len z toho, co bolo zname PRED nim."""

    def __init__(self, con, tdb, cutoff=None):
        # minuty na presilovke v kazdom zapase; do odhadu ide len to, co hrac odohral PRED danym zapasom
        self.pp = {(r["player_id"], r["date"]): r["sec"] / 60 for r in tdb.execute("SELECT * FROM pp")}
        self.ppdays = {r["date"] for r in tdb.execute("SELECT * FROM ppdays")}
        self.P, self.T = {}, {}
        self.L = {p: {s: [1e-9, 1e-9] for s in STATS} for p in "FD"}
        rows = con.execute("SELECT g.*, p.pos pos FROM games g JOIN players p ON p.id=g.player_id "
                           "ORDER BY g.date, g.game_id").fetchall()
        opps, days = collections.defaultdict(set), collections.OrderedDict()
        for r in rows:
            opps[r["game_id"]].add(r["opp"])
            days.setdefault(r["date"], []).append(r)
        X, Y, D = [], [], []
        for d, rs in days.items():
            teams = [next((o for o in opps[r["game_id"]] if o != r["opp"]), None) for r in rs]
            for r, team in zip(rs, teams):
                f = self.features(r["player_id"], r["pos"], d, team, r["opp"], r["home"])
                if f:
                    X.append(f)
                    Y.append([r[s] for s in STATS])
                    D.append(d)
            self._learn(rs, teams)
        if len(X) < 3000:
            raise PageError("v nhl.db je malo zapasov. Spusti: python nhl_app.py update --seasons now 20252026")
        self.X, self.Y, self.D = np.array(X, float), np.array(Y, float), np.array(D)
        self.train = self.D < cutoff if cutoff else np.ones(len(D), bool)
        self.beta = {s: self._poisson(self.X[self.train], self.Y[self.train, i]) for i, s in enumerate(STATS)}
        self._cal = {}

    def _learn(self, rs, teams):
        a, b = 0.5 ** (1 / HL_LONG), 0.5 ** (1 / HL_SHORT)
        tg = collections.defaultdict(lambda: [0, 0])
        for r, team in zip(rs, teams):
            st = self.P.setdefault(r["player_id"], dict(
                n=0, l=dict.fromkeys(STATS, 0.0), s=dict.fromkeys(STATS, 0.0), lm=0.0, sm=0.0,
                t10=r["toi"], t3=r["toi"], pp=0.3, ppw=0.3))
            if r["date"] in self.ppdays or (r["player_id"], r["date"]) in self.pp:
                w = 0.5 ** (1 / HL_PP)
                st["pp"] = st["pp"] * w + self.pp.get((r["player_id"], r["date"]), 0.0)
                st["ppw"] = st["ppw"] * w + 1
            for s in STATS:
                st["l"][s] = st["l"][s] * a + r[s]
                st["s"][s] = st["s"][s] * b + r[s]
                self.L[r["pos"]][s][0] += r[s]
                self.L[r["pos"]][s][1] += r["toi"]
            st["lm"], st["sm"], st["n"] = st["lm"] * a + r["toi"], st["sm"] * b + r["toi"], st["n"] + 1
            st["t10"] += (r["toi"] - st["t10"]) * max(0.12, 1 / st["n"])
            st["t3"] += (r["toi"] - st["t3"]) * max(0.35, 1 / st["n"])
            if team:
                tg[team, r["opp"]][0] += r["goals"]
                tg[team, r["opp"]][1] += r["shots"]
        for (t, o), (g, sh) in tg.items():
            x = self.T.setdefault(t, dict(ga=3.0, sa=28.0, gf=3.0))
            y = self.T.setdefault(o, dict(ga=3.0, sa=28.0, gf=3.0))
            x["gf"] += 0.04 * (g - x["gf"])
            y["ga"] += 0.04 * (g - y["ga"])
            y["sa"] += 0.04 * (sh - y["sa"])

    def features(self, pid, pos, date, team, opp, home):
        st = self.P.get(pid)
        if not st or st["n"] < MIN_GAMES:
            return None
        f = [1.0, float(pos == "D")]
        for s in ("goals", "assists", "shots"):
            lg = self.L[pos][s][0] / self.L[pos][s][1]
            lr = (st["l"][s] + K_SHRINK * lg) / (st["lm"] + K_SHRINK)
            sr = (st["s"][s] + K_SHRINK * lr) / (st["sm"] + K_SHRINK)
            f += [math.log(lr), math.log(sr / lr)]
        pp = st["pp"] / st["ppw"]
        o, t = self.T.get(opp, {}), self.T.get(team, {})
        return f + [math.log(max(st["t10"], 1)), math.log(max(st["t3"], 1) / max(st["t10"], 1)),
                    pp, min(pp, 1.0), float(home), math.log(o.get("ga", 3) / 3),
                    math.log(o.get("sa", 28) / 28), math.log(t.get("gf", 3) / 3)]

    @staticmethod
    def _poisson(X, y, l2=5.0):
        b = np.zeros(X.shape[1])
        b[0] = math.log(y.mean())
        R = l2 * np.eye(len(b))
        R[0, 0] = 0
        for _ in range(40):
            m = np.exp(np.clip(X @ b, -8, 3))
            step = np.linalg.solve((X * m[:, None]).T @ X + R, X.T @ (y - m) - R @ b)
            b += step
            if abs(step).max() < 1e-7:
                break
        return b

    @staticmethod
    def _raw(mu, line):
        k, term, cdf = int(line) + 1, np.exp(-mu), 0.0
        for i in range(k):
            cdf = cdf + term
            term = term * mu / (i + 1)
        q = np.clip(1 - cdf, 1e-6, 1 - 1e-6)
        return np.log(q / (1 - q))

    def _calib(self, stat, line):
        if (stat, line) not in self._cal:
            z = self._raw(np.exp(self.X[self.train] @ self.beta[stat]), line)
            y = (self.Y[self.train, STATS.index(stat)] > line) * 1.0
            Z, w = np.column_stack([z, np.ones(len(z))]), np.array([1.0, 0.0])
            for _ in range(30):
                p = 1 / (1 + np.exp(-(Z @ w)))
                step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + 1e-6 * np.eye(2), Z.T @ (y - p))
                w = w + step
                if abs(step).max() < 1e-8:
                    break
            self._cal[stat, line] = w
        return self._cal[stat, line]

    def prob(self, X, stat, line, reg60=False):
        """Sanca, ze hrac prekona hranicu."""
        mu = np.exp(np.atleast_2d(X) @ self.beta[stat])
        if reg60:                    # bez predlzenia; hviezdy v nom strielaju castejsie, preto ich znizuje viac
            mu = mu * np.clip(1 - 0.0105 * mu, 0.965, 1)
        a, b = self._calib(stat, line)
        return 1 / (1 + np.exp(-(a * self._raw(mu, line) + b))), mu


# ------------------------------------------------- strely timov a tresty
def count_game(pbp):
    """Zo zapisu zapasu NHL spocita strely a dvojminutove tresty za 3 tretiny. Trest 2+2 = dva (pravidlo Tipsportu)."""
    h = pbp["homeTeam"]["id"]
    c = [0, 0, 0, 0]
    for p in pbp.get("plays", []):
        if p["periodDescriptor"]["number"] > 3:
            continue
        d = p.get("details", {})
        side = 0 if d.get("eventOwnerTeamId") == h else 1
        if p["typeDescKey"] in ("shot-on-goal", "goal"):
            c[side] += 1
        elif p["typeDescKey"] == "penalty" and d.get("typeCode") in ("MIN", "BEN") and d.get("duration") in (2, 4):
            c[2 + side] += d["duration"] // 2
    return (pbp["id"], pbp["gameDate"], pbp["homeTeam"]["abbrev"], pbp["awayTeam"]["abbrev"], *c)


def update_teams(tdb, today=None):
    """Doplni do databazy zapasy, ktore pribudli od posledneho stiahnutia."""
    today = today or dt.date.today()
    day = dt.date.fromisoformat(tdb.execute("SELECT MAX(date) d FROM tg").fetchone()["d"])
    have = {r["game_id"] for r in tdb.execute("SELECT game_id FROM tg")}
    ids = {}
    while day <= today:
        week = n.get(f"/schedule/{day.isoformat()}")
        for w in week.get("gameWeek", []):
            for g in w.get("games", []):
                if g.get("gameType") == 2 and g.get("gameState") in ("OFF", "FINAL") and g["id"] not in have:
                    ids[g["id"]] = 1
        day += dt.timedelta(days=7)
    if len(ids) > 30:
        print(f"  sťahujem {len(ids)} zápasov (strely a tresty), chvíľu to potrvá ...", flush=True)
    for gid in ids:
        row = count_game(n.get(f"/gamecenter/{gid}/play-by-play"))
        if sum(row[4:6]) > 10:                             # prazdny zapis neukladaj
            tdb.execute("INSERT OR REPLACE INTO tg VALUES(?,?,?,?,?,?,?,?)", row)
            tdb.commit()
    return len(ids)


class TeamModel:
    """Sila timu a supera (klzavy priemer), domace prostredie a vzajomne zapasy -> negativne binomicke rozdelenie."""
    CFG = {"tshots": dict(col=4, a=0.04, cap=99, lg=(31.0, 30.0)), "tpens": dict(col=6, a=0.04, cap=8, lg=(3.4, 3.5))}

    def __init__(self, tdb, stat, cutoff=None):
        self.c = self.CFG[stat]
        self.F, self.A, self.H = {}, {}, {}
        self.lg, self.season = list(self.c["lg"]), None
        X, Y, D = [], [], []
        k = self.c["col"]
        for r in tdb.execute("SELECT * FROM tg ORDER BY date, game_id"):
            X.append(self.features(r["date"], r["home"], r["away"]))
            Y.append((r[k], r[k + 1]))
            D.append(r["date"])
            self._learn(r["home"], r["away"], r[k], r[k + 1])
        self.X, self.Y, self.D = np.array(X, float), np.array(Y, float), np.array(D)
        tr = (self.D >= "2023-01") & (self.D < (cutoff or "9999"))
        x, y = self.X[tr].reshape(-1, 5), self.Y[tr].reshape(-1)
        b, R = np.zeros(4), 3.0 * np.eye(4)
        for _ in range(40):
            m = np.exp(x[:, 1:] @ b + x[:, 0])
            b += np.linalg.solve((x[:, 1:] * m[:, None]).T @ x[:, 1:] + R, x[:, 1:].T @ (y - m) - R @ b)
        self.b = b
        mu = self.mean(self.X[tr])
        self.alpha = {"team": self._alpha(y, mu.reshape(-1)), "total": self._alpha(self.Y[tr].sum(1), mu.sum(1))}

    @staticmethod
    def _alpha(y, mu):
        return max(float(((y - mu) ** 2 - mu).mean() / (mu ** 2).mean()), 1e-4)

    def features(self, date, h, w):
        s = n.season_of(date)
        if s != self.season:                      # nova sezona: stara sila timu plati len ciastocne
            self.season = s
            for q in (self.F, self.A):
                for t in q:
                    q[t] = 1 + (q[t] - 1) * 0.6
        g = lambda q, t: q.get(t, 1.0)
        self.m = (self.lg[0] * g(self.F, h) * g(self.A, w), self.lg[1] * g(self.F, w) * g(self.A, h))
        ratio = math.log(self.derby(h, w))
        return ([math.log(self.lg[0]), math.log(g(self.F, h)), math.log(g(self.A, w)), ratio, 1.0],
                [math.log(self.lg[1]), math.log(g(self.F, w)), math.log(g(self.A, h)), ratio, 0.0])

    def derby(self, h, w):
        """Kolkokrat viac nez obvykle padalo vo vzajomnych zapasoch (1 = normal)."""
        o, e = self.H.get(tuple(sorted((h, w))), (0.0, 0.0))
        p = 3.0 * sum(self.m)
        return (o + p) / (e + p)

    def _learn(self, h, w, yh, yw):
        a, cap, lg = self.c["a"], self.c["cap"], self.lg
        k = tuple(sorted((h, w)))
        o, e = self.H.get(k, (0.0, 0.0))
        self.H[k] = (o * 0.8 + min(yh + yw, 2 * cap), e * 0.8 + sum(self.m))
        for q, t, v in ((self.F, h, min(yh, cap) / lg[0]), (self.F, w, min(yw, cap) / lg[1]),
                        (self.A, h, min(yw, cap) / lg[1]), (self.A, w, min(yh, cap) / lg[0])):
            q[t] = q.get(t, 1.0) + a * (v - q.get(t, 1.0))
        lg[0] += 0.004 * (yh - lg[0])
        lg[1] += 0.004 * (yw - lg[1])

    def mean(self, X):
        X = np.asarray(X, float)
        return np.exp(X[..., 1:] @ self.b + X[..., 0])

    def over(self, mu, line, kind):
        a = self.alpha[kind]
        mu = np.asarray(mu, float)
        p, cdf = (1 + a * mu) ** (-1 / a), 0.0
        for k in range(int(line) + 1):
            cdf = cdf + p
            p = p * (k + 1 / a) / (k + 1) * a * mu / (1 + a * mu)
        return np.clip(1 - cdf, 1e-6, 1 - 1e-6)


def evaluate_teams(tdb, page):
    out, skipped, models = [], collections.defaultdict(list), {}
    h, w, abb = page["home"], page["away"], sorted(set(TEAMS.values()))
    for pr in page["tprops"]:
        stat = pr["stat"]
        if stat not in models:
            m = models[stat] = TeamModel(tdb, stat)
            m.now = m.mean(m.features(page["date"], h, w))
        m = models[stat]
        if stat == "tpens" and m.derby(h, w) > DERBY:
            skipped["derby s oveľa viac trestami než zvyčajne, tu model neplatí"] = ["tresty 2min"]
            continue
        i = {"home": 0, "away": 1}.get(pr["who"])
        mu, kind = (m.now.sum(), "total") if i is None else (m.now[i], "team")
        prob = float(m.over(mu, pr["line"], kind))
        book, _, margin = n.no_vig(pr["over"], pr["under"])
        what = f'{SK[stat]} {pr["line"]}'
        if not 0 <= margin <= 0.2 or abs(prob - book) > 0.25:
            skipped["kurz nesedí s trhom, asi iný typ stávky"].append(what)
            continue
        team, opp = (w, h) if i == 1 else (h, w)
        eo, eu = prob * pr["over"] - 1, (1 - prob) * pr["under"] - 1
        # zaporne id: tim alebo cely zapas, aby sa to nemiesalo s hracmi
        pid = -(abb.index(team) + 1) - (1000 if i is None else 0)
        out.append(dict(player_id=pid, name="spolu obaja" if i is None else f"tím {team}", team=team, opp=opp,
                        game_date=page["date"], stat=stat, line=pr["line"], odds_over=pr["over"],
                        odds_under=pr["under"], p_model=prob, p_book=book, side="over" if eo >= eu else "under",
                        edge=max(eo, eu), start=page["start"].isoformat(timespec="minutes")))
    return out, skipped


def fetch_pp_totals():
    """Sezonne sucty minut na presilovke. NHL od decembra 2026 prijima len tento presny tvar dopytu."""
    sid, rows = n.season_id(), []
    while True:
        r = n._session.get("https://api.nhle.com/stats/rest/en/skater/timeonice", timeout=40, params=dict(
            isAggregate="false", isGame="false", sort='[{"property":"playerId","direction":"ASC"}]',
            start=len(rows), limit=100, cayenneExp=f"gameTypeId=2 and seasonId<={sid} and seasonId>={sid}"))
        r.raise_for_status()
        page = r.json()["data"]
        rows += [(x["playerId"], x["gamesPlayed"], round((x["ppTimeOnIcePerGame"] or 0) * x["gamesPlayed"])) for x in page]
        if len(page) < 100:
            break
        time.sleep(0.2)
    if len(rows) < 300 or sum(x[2] for x in rows) == 0:
        raise ValueError(f"neuplne data ({len(rows)} hracov)")
    return rows


def update_pp(con, tdb):
    """Minuty z novych zapasov = rozdiel dvoch sezonnych suctov, rozdeleny na zapasy medzi nimi."""
    if stale(tdb, "ppnow", 6):
        rows = fetch_pp_totals()
        tdb.executemany("INSERT OR REPLACE INTO ppnow VALUES(?,?,?)", rows)
        mark(tdb, "ppnow")
    base = {r["player_id"]: r for r in tdb.execute("SELECT * FROM ppsnap")}
    since = f"{n.season_id() // 10000}-09-01"
    done = 0
    for r in tdb.execute("SELECT * FROM ppnow").fetchall():
        b = base.get(r["player_id"])
        gp0, sec0, day0 = (b["gp"], b["sec"], b["date"]) if b else (0, 0, since)
        if day0 < since:                                    # nova sezona: sucty zacinaju od nuly
            gp0, sec0, day0 = 0, 0, since
        k = r["gp"] - gp0
        if k <= 0:
            continue
        days = [x["date"] for x in con.execute("SELECT date FROM games WHERE player_id=? AND date>? ORDER BY date",
                                               (r["player_id"], day0))]
        if len(days) != k:
            continue                                        # jeho zapasy este nemame stiahnute, skusi sa nabuduce
        avg = round(max(r["sec"] - sec0, 0) / k)
        tdb.executemany("INSERT OR REPLACE INTO pp VALUES(?,?,?)", [(r["player_id"], d, avg) for d in days])
        tdb.execute("INSERT OR REPLACE INTO ppsnap VALUES(?,?,?,?)", (r["player_id"], r["gp"], r["sec"], days[-1]))
        done += k
    tdb.commit()
    return done


def shots_60min(tdb, game_id, player_id):
    """Strely hraca za 3 tretiny. Tipsport: 'v zapase' = zakladna hracia doba."""
    if not tdb.execute("SELECT 1 FROM shots60 WHERE game_id=? LIMIT 1", (game_id,)).fetchone():
        cnt = collections.Counter()
        for p in n.get(f"/gamecenter/{game_id}/play-by-play").get("plays", []):
            d = p.get("details", {})
            pid = d.get("shootingPlayerId") if p["typeDescKey"] == "shot-on-goal" else (
                d.get("scoringPlayerId") if p["typeDescKey"] == "goal" else None)
            if pid and p["periodDescriptor"]["number"] <= 3:
                cnt[pid] += 1
        if sum(cnt.values()) < 10:                         # neuplny zapis
            return None
        tdb.executemany("INSERT OR REPLACE INTO shots60 VALUES(?,?,?)", [(game_id, k, v) for k, v in cnt.items()])
        tdb.commit()
    r = tdb.execute("SELECT shots FROM shots60 WHERE game_id=? AND player_id=?", (game_id, player_id)).fetchone()
    return r["shots"] if r else 0


def team_result(tdb, b):
    g = tdb.execute("SELECT * FROM tg WHERE date=? AND ((home=? AND away=?) OR (home=? AND away=?))",
                    (b["game_date"], b["team"], b["opp"], b["opp"], b["team"])).fetchone()
    if not g:
        return None
    k = TeamModel.CFG[b["stat"]]["col"]
    if b["player_id"] < -1000:
        return g[k] + g[k + 1]
    return g[k] if g["home"] == b["team"] else g[k + 1]


# ------------------------------------------------------------- databaza tipov
def tips_db():
    con = sqlite3.connect(TIPS_DB)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS tips(
            player_id INTEGER, name TEXT, team TEXT, opp TEXT, game_date TEXT, stat TEXT, line REAL,
            odds_over REAL, odds_under REAL, p_model REAL, p_book REAL, side TEXT, edge REAL, start TEXT,
            logged_at TEXT, last_over REAL, last_under REAL, last_at TEXT,
            status TEXT DEFAULT 'open', actual INTEGER, y_over INTEGER, profit REAL,
            PRIMARY KEY(player_id, game_date, stat, line));
        CREATE TABLE IF NOT EXISTS fresh(what TEXT PRIMARY KEY, at REAL);
        CREATE TABLE IF NOT EXISTS pp(player_id INTEGER, date TEXT, sec INTEGER, PRIMARY KEY(player_id, date));
        CREATE TABLE IF NOT EXISTS ppdays(date TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS ppnow(player_id INTEGER PRIMARY KEY, gp INTEGER, sec INTEGER);
        CREATE TABLE IF NOT EXISTS ppsnap(player_id INTEGER PRIMARY KEY, gp INTEGER, sec INTEGER, date TEXT);
        CREATE TABLE IF NOT EXISTS shots60(game_id INTEGER, player_id INTEGER, shots INTEGER,
            PRIMARY KEY(game_id, player_id));
        CREATE TABLE IF NOT EXISTS tg(game_id INTEGER PRIMARY KEY, date TEXT, home TEXT, away TEXT,
            sh INTEGER, sa INTEGER, ph INTEGER, pa INTEGER);
    """)
    if not con.execute("SELECT 1 FROM ppsnap LIMIT 1").fetchone():
        base = zlib.decompress(base64.b85decode(PP_BASE)).decode().split(";")
        con.executemany("INSERT INTO ppsnap VALUES(?,?,?,?)",
                        [tuple(map(int, x.split(","))) + ("2026-12-22",) for x in base])
        con.commit()
    if "ver" not in {r["name"] for r in con.execute("PRAGMA table_info(tips)")}:
        con.execute("ALTER TABLE tips ADD COLUMN ver INTEGER DEFAULT 1")
    if not con.execute("SELECT 1 FROM ppdays LIMIT 1").fetchone():
        if not os.path.exists(PP_CSV):
            sys.exit(f"Chyba subor {PP_CSV}. Uloz ho do priecinka k tipsport_edge.py.")
        with open(PP_CSV, encoding="utf-8") as f:
            rows = [tuple(r.values()) for r in csv.DictReader(f)]
        con.executemany("INSERT OR REPLACE INTO pp VALUES(?,?,?)", rows)
        con.executemany("INSERT OR IGNORE INTO ppdays VALUES(?)", {(r[1],) for r in rows})
        con.commit()
    if not con.execute("SELECT 1 FROM tg LIMIT 1").fetchone() and os.path.exists(TEAMS_CSV):
        with open(TEAMS_CSV, encoding="utf-8") as f:
            rows = [tuple(r.values()) for r in csv.DictReader(f)]
        con.executemany("INSERT OR REPLACE INTO tg VALUES(?,?,?,?,?,?,?,?)", rows)
        con.commit()
    return con


def has_teams(tdb):
    return tdb.execute("SELECT COUNT(*) c FROM tg").fetchone()["c"] > 1000


def open_dbs():
    con, tdb = n.db(), tips_db()
    for c in (con, tdb):
        c.execute("PRAGMA busy_timeout=60000")     # druhy program moze prave zapisovat
    return con, tdb


def stale(tdb, what, hours=FRESH_HOURS):
    r = tdb.execute("SELECT at FROM fresh WHERE what=?", (what,)).fetchone()
    return not r or time.time() - r["at"] > hours * 3600


def mark(tdb, what):
    tdb.execute("INSERT OR REPLACE INTO fresh VALUES(?,?)", (what, time.time()))
    tdb.commit()


def refresh(con, tdb, teams):
    """Dotiahne supisky a posledne zapasy hracov tychto timov. Vrati False, ak NHL API neodpoveda."""
    for team in teams:
        if not stale(tdb, f"team:{team}"):
            continue
        print(f"  sťahujem posledné zápasy {team} ...", flush=True)
        try:
            players = n.roster(team)
        except requests.RequestException as e:
            print(f"  POZOR: NHL API neodpovedá ({type(e).__name__}). Rátam zo starších dát v nhl.db.")
            return False
        got = 0
        for p in players:
            con.execute("INSERT OR REPLACE INTO players VALUES(?,?,?,?)", (p["id"], p["name"], p["team"], p["pos"]))
            con.commit()
            got += n.store_player_games(con, p["id"], "now")
            con.commit()
            have = con.execute("SELECT COUNT(*) c FROM games WHERE player_id=?", (p["id"],)).fetchone()["c"]
            if have < 60 and stale(tdb, f"prev:{p['id']}", 24 * 30):
                s = n.season_id()
                n.store_player_games(con, p["id"], str(s - 10001))
                mark(tdb, f"prev:{p['id']}")
        con.commit()
        if got:
            mark(tdb, f"team:{team}")
        else:
            print(f"  POZOR: pre {team} neprišli žiadne zápasy, rátam zo starších dát.")
    if has_teams(tdb) and stale(tdb, "tg"):
        try:
            update_teams(tdb)
            mark(tdb, "tg")
        except (requests.RequestException, KeyError) as e:
            print(f"  POZOR: strely a tresty tímov sa nepodarilo doplniť ({type(e).__name__}), rátam zo starších.")
    try:
        update_pp(con, tdb)
    except (requests.RequestException, KeyError, ValueError, TypeError) as e:
        print(f"  POZOR: nové minúty na presilovke sa nepodarilo stiahnuť ({type(e).__name__}: {str(e)[:40]}), "
              "rátam zo starších.")
    if stale(tdb, "pp", 24):
        n.fetch_pp_usage(con, "now")
        mark(tdb, "pp")
    return True


# ------------------------------------------------------------------- vypocet
def evaluate(con, page, model):
    allp = con.execute("SELECT * FROM players").fetchall()
    two = [p for p in allp if p["team"] in (page["home"], page["away"])]
    out, skipped = [], collections.defaultdict(list)
    for pr in page["props"]:
        found = match_player(pr["raw"], two)
        if not found:
            skipped["nenašiel som v súpiskách"].append(pr["raw"])
            continue
        book, _, margin = n.no_vig(pr["over"], pr["under"])
        cands = []
        for p in found:
            home = p["team"] == page["home"]
            opp = page["away"] if home else page["home"]
            f = model.features(p["id"], p["pos"], page["date"], p["team"], opp, home)
            if f:
                cands.append((float(model.prob(f, pr["stat"], pr["line"], reg60=pr["stat"] == "shots")[0][0]), p, opp))
        if len(cands) < len(found):          # aj menovec bez dat znamena, ze nevieme, o koho ide
            skipped[f"menej ako {MIN_GAMES} zápasov v databáze"].append(found[0]["name"])
            continue
        # menovci (Elias Pettersson, VAN: utocnik aj obranca): berieme toho, komu kurz zodpoveda
        prob, p, opp = min(cands, key=lambda c: abs(c[0] - book))
        if not 0 <= margin <= 0.2 or abs(prob - book) > 0.25:
            skipped["kurz nesedí s trhom, asi iný typ stávky"].append(
                f'{p["name"]} ({SK[pr["stat"]]} {pr["line"]})')
            continue
        eo, eu = prob * pr["over"] - 1, (1 - prob) * pr["under"] - 1
        side = "over" if eo >= eu else "under"
        out.append(dict(player_id=p["id"], name=p["name"], team=p["team"], opp=opp, game_date=page["date"],
                        stat=pr["stat"], line=pr["line"], odds_over=pr["over"], odds_under=pr["under"],
                        p_model=prob, p_book=book, side=side, edge=max(eo, eu),
                        start=page["start"].isoformat(timespec="minutes")))
    return out, skipped


def log(tdb, rows):
    """Prvy videny kurz ostava ako tip. Pri dalsom skopirovani sa ulozi len novy kurz (na sledovanie pohybu)."""
    now = dt.datetime.now().isoformat(timespec="seconds")
    new = 0
    for r in rows:
        k = (r["player_id"], r["game_date"], r["stat"], r["line"])
        ex = tdb.execute("SELECT * FROM tips WHERE player_id=? AND game_date=? AND stat=? AND line=?", k).fetchone()
        if ex:
            if ex["status"] == "open" and ex["ver"] < MODEL_VER:
                # tip zo starsej verzie modelu: prvy kurz ostava, odhad sa prepocita
                eo, eu = r["p_model"] * ex["odds_over"] - 1, (1 - r["p_model"]) * ex["odds_under"] - 1
                tdb.execute("UPDATE tips SET p_model=?, side=?, edge=?, ver=? WHERE player_id=? AND game_date=? "
                            "AND stat=? AND line=?",
                            (r["p_model"], "over" if eo >= eu else "under", max(eo, eu), MODEL_VER) + k)
            tdb.execute("UPDATE tips SET last_over=?, last_under=?, last_at=? WHERE player_id=? AND game_date=? "
                        "AND stat=? AND line=? AND status='open'", (r["odds_over"], r["odds_under"], now) + k)
        else:
            c = list(r) + ["logged_at", "ver"]
            tdb.execute(f"INSERT INTO tips({','.join(c)}) VALUES({','.join('?' * len(c))})", list(r.values()) + [now, MODEL_VER])
            new += 1
    tdb.commit()
    return new


def label(r):
    ov = r["side"] == "over"
    if r["stat"] == "goals":
        return "Dá gól" if ov else "Nedá gól"
    if r["stat"] == "points":
        return "Získa bod" if ov else "Nezíska bod"
    return f'{"Viac" if ov else "Menej"} ako {r["line"]}'


def odds_of(r):
    return r["odds_over"] if r["side"] == "over" else r["odds_under"]


def p_side(r, k):
    return r[k] if r["side"] == "over" else 1 - r[k]


def cautious(r):
    """Edge, ak pravdu maju napol model a napol Tipsport."""
    return (p_side(r, "p_model") + p_side(r, "p_book")) / 2 * odds_of(r) - 1


def record(con, r):
    """V kolkych zapasoch tejto sezony by tip vysiel, napr. 13/37 (strely vratane predlzenia)."""
    if r["player_id"] < 0:
        return "-"
    since = f'{n.season_of(r["game_date"]) // 10000}-09-01'
    v = [x[0] > r["line"] for x in con.execute(
        f'SELECT {r["stat"]} FROM games WHERE player_id=? AND date>=? AND date<?', (r["player_id"], since, r["game_date"]))]
    return f'{sum(x == (r["side"] == "over") for x in v)}/{len(v)}'


def print_table(con, rows, dates=False):
    """Zoradene podla opatrneho edge; zelene su len tipy, kde je aj ten kladny."""
    color = sys.stdout.isatty()
    print(f'{"Hráč":23}{"Tím":5}{"Trh":12}{"Tip":15}{"Kurz":>6}{"Náš fér":>9}{"Edge":>8}{"Opatrný":>9}{"Sezóna":>8}'
          + ("  Zápas" if dates else ""))
    print("-" * (95 + (12 if dates else 0)))
    for r in sorted(rows, key=lambda r: -cautious(r)):
        c = cautious(r)
        s = (f'{r["name"][:22]:23}{r["team"]:5}{SK[r["stat"]]:12}{label(r):15}{odds_of(r):>6.2f}'
             f'{1 / p_side(r, "p_model"):>9.2f}{r["edge"] * 100:>+7.1f}%{c * 100:>+8.1f}%{record(con, r):>8}')
        if dates:
            s += f'  {r["game_date"]}'
        if r["edge"] >= SUSPICIOUS:
            s += " !"
        print(f"{n.GREEN if c > 0 else n.YELLOW}{s}{n.RESET}" if color else s)


def process(con, tdb, text, offline=False):
    page = parse_page(text)
    print("\n" + "=" * 87)
    print(f'{page["home"]} - {page["away"]}   {page["start"]:%d.%m. %H:%M}   prečítaných kurzov: '
          f'{len(page["props"]) + len(page["tprops"])}')
    if page["start"] < dt.datetime.now():
        raise PageError("zapas uz zacal. Model rata len kurzy pred zapasom.")
    if not page["props"]:
        raise PageError("na stranke nie su hracske stavky. Rozbal ich (zalozka so vsetkymi kurzami) a skopiruj znova.")
    if not offline:
        refresh(con, tdb, (page["home"], page["away"]))
    rows, skipped = evaluate(con, page, Model(con, tdb))
    if page["tprops"] and has_teams(tdb):
        r2, s2 = evaluate_teams(tdb, page)
        rows += r2
        skipped.update(s2)
    elif page["tprops"]:
        print(f"  POZOR: chýba {TEAMS_CSV}, strely tímov a tresty preto nerátam.")
    new = log(tdb, rows)
    cnt = collections.Counter(r["stat"] for r in rows)
    print("  " + ", ".join(f"{SK[s]} {cnt[s]}" for s in ALL) + f"   (nové {new}, aktualizované {len(rows) - new})")
    for why, names in skipped.items():
        print(f'  vynechané - {why}: {", ".join(sorted(set(names)))}')
    if page["dup"]:
        print(f'  POZOR: {page["dup"]}x mal hráč dva rôzne kurzy na ten istý riadok, použil som prvý.')
    sig = [r for r in rows if r["edge"] >= MIN_EDGE]
    print()
    if sig:
        print_table(con, sig)
    else:
        print(f"Žiadny tip nemá edge aspoň {MIN_EDGE * 100:.0f} %.")
    return rows


# ------------------------------------------------------------------- prikazy
def watch(con, tdb, handler=None, accept=is_match_page):
    handler = handler or process
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
    except Exception as e:
        sys.exit(f"Schranka nie je dostupna ({e}). Pouzi: python tipsport_edge.py file zapas.txt")

    def clip():
        try:
            root.update()
            return root.clipboard_get()
        except tkinter.TclError:
            return ""

    if handler is process:
        print("Beží. V prehliadači otvor zápas NHL na Tipsporte, stlač Ctrl+A a Ctrl+C. Koniec: Ctrl+C v tomto okne.")
    last = None
    while True:
        text = clip()
        if text and text != last:
            last = text
            if accept(text):
                try:
                    handler(con, tdb, text)
                except PageError as e:
                    print(f"  CHYBA: {e}")
                except Exception as e:                  # jedna zla stranka nesmie zhodit program
                    print(f"  NEČAKANÁ CHYBA: {type(e).__name__}: {e}")
                print("\nČakám na ďalší zápas...")
        time.sleep(0.7)


def tips(con, tdb, min_edge):
    now = dt.datetime.now().isoformat(timespec="minutes")
    rows = [r for r in tdb.execute("SELECT * FROM tips WHERE status='open' AND start>? ORDER BY edge DESC", (now,))
            if r["edge"] >= min_edge]
    print_table(con, rows, dates=True) if rows else print("Žiadne otvorené tipy s takým edge.")


def settle(con, tdb):
    # az ked je zapas isto dohrany (4 hodiny od zaciatku)
    lim = (dt.datetime.now() - dt.timedelta(hours=4)).isoformat(timespec="minutes")
    op = tdb.execute("SELECT * FROM tips WHERE status='open' AND start<?", (lim,)).fetchall()
    if not op:
        print("Žiadne dohrané tipy na vyhodnotenie.")
        return
    pids = {b["player_id"] for b in op if b["player_id"] > 0}
    if any(b["player_id"] < 0 for b in op):
        try:
            update_teams(tdb)
        except (requests.RequestException, KeyError) as e:
            print(f"POZOR: výsledky tímov sa nepodarilo stiahnuť ({type(e).__name__}).")
    print(f"Sťahujem výsledky {len(pids)} hráčov ...", flush=True)
    for pid in pids:
        n.store_player_games(con, pid, "now")
    con.commit()
    done = void = wait = 0
    for b in op:
        k = (b["player_id"], b["game_date"], b["stat"], b["line"])
        where = " WHERE player_id=? AND game_date=? AND stat=? AND line=?"
        if b["player_id"] < 0:
            res = team_result(tdb, b)
        else:
            g = con.execute("SELECT * FROM games WHERE player_id=? AND date=? AND opp=?",
                            (b["player_id"], b["game_date"], b["opp"])).fetchone()
            res = g[b["stat"]] if g else None
            if g and b["stat"] == "shots":
                try:
                    res = shots_60min(tdb, g["game_id"], b["player_id"])
                except (requests.RequestException, KeyError):
                    res = None                             # skusi sa znova pri dalsom settle
        if res is not None:
            y = int(res > b["line"])
            won = y == (b["side"] == "over")
            tdb.execute("UPDATE tips SET status='settled', actual=?, y_over=?, profit=?" + where,
                        (res, y, odds_of(b) - 1 if won else -1.0) + k)
            done += 1
        elif not (b["player_id"] > 0 and g) and b["start"] < (dt.datetime.now() - dt.timedelta(days=3)).isoformat():
            tdb.execute("UPDATE tips SET status='void'" + where, k)
            void += 1
        else:
            wait += 1
    tdb.commit()
    print(f"Vyhodnotené: {done} | zrušené (hráč nehral): {void} | výsledok ešte chýba: {wait}")


def report(tdb):
    rows = tdb.execute("SELECT * FROM tips WHERE status='settled' AND (ver>=? OR player_id<0)", (MODEL_VER,)).fetchall()
    old = tdb.execute("SELECT COUNT(*) c FROM tips WHERE status='settled' AND ver<? AND player_id>0", (MODEL_VER,)).fetchone()["c"]
    if old:
        print(f"({old} tipov je zo staršej verzie modelu, do štatistiky ich nerátam.)")
    moved = [r for r in tdb.execute("SELECT * FROM tips WHERE last_over IS NOT NULL AND edge>=?", (MIN_EDGE,))]
    if not rows:
        print("Zatiaľ nič vyhodnotené. Po zápasoch spusti: python tipsport_edge.py settle")
    for stat in ALL:
        sel = [r for r in rows if r["stat"] == stat]
        if not sel:
            continue
        ys = [r["y_over"] for r in sel]
        m, b = (n._ll_br([r[c] for r in sel], ys)[0] for c in ("p_model", "p_book"))
        print(f'\n{SK[stat].upper()}: {len(sel)} tipov | LogLoss model {m:.4f}, Tipsport {b:.4f} '
              f'(presnejší je {"model" if m < b else "Tipsport"})')
        print(f'  {"Edge":12}{"počet":>7}{"výhry":>7}{"ROI":>9}{"±95 %":>9}{"očak.":>8}')
        for lo, hi, lab in ((-9, 0.04, "pod 4 %"), (0.04, 0.08, "4 až 8 %"), (0.08, 0.15, "8 až 15 %"),
                            (0.15, 9, "nad 15 %"), (0.04, 9, "SPOLU 4 %+")):
            s = [r for r in sel if lo <= r["edge"] < hi]
            if s:
                pr = np.array([r["profit"] for r in s])
                ci = f"{196 * pr.std(ddof=1) / math.sqrt(len(pr)):>8.1f}%" if len(pr) > 1 else f'{"-":>9}'
                print(f'  {lab:12}{len(s):>7}{int((pr > 0).sum()):>7}{pr.mean() * 100:>+8.1f}%{ci}'
                      f'{np.mean([r["edge"] for r in s]) * 100:>+7.1f}%')
    if moved:
        v = []
        for r in moved:
            po = n.no_vig(r["last_over"], r["last_under"])[0]
            v.append((po if r["side"] == "over" else 1 - po) * odds_of(r) - 1)
        print(f"\nPOHYB KURZU: {len(v)} signálov, ktoré si skopíroval aj neskôr. Tvoj prvý kurz bol voči "
              f"neskoršiemu férovému kurzu v priemere {np.mean(v) * 100:+.1f} %.")
        print("Keď sa kurz nepohne, vyjde to okolo -8 % (marža). Čím vyššie nad tým, tým viac sa trh pohol k modelu; nad 0 % je výborné.")
    print("\nPri menej ako ~300 tipoch v pásme je ROI hlavne náhoda.")


def test(con, tdb):
    days = [r["d"] for r in con.execute("SELECT DISTINCT date d FROM games ORDER BY date")]
    cut = days[int(len(days) * 0.7)]
    m = Model(con, tdb, cut)
    te = ~m.train
    print(f"Učenie na zápasoch pred {cut} ({m.train.sum()}), test na novších ({te.sum()}). Menší LogLoss = lepšie.\n")
    print(f'{"Trh":12}{"Hranica":>8}{"model":>9}{"konštanta":>11}   predpoveď / realita podľa pásma')
    for stat, line in (("goals", .5), ("assists", .5), ("points", .5), ("shots", 1.5), ("shots", 2.5), ("shots", 3.5)):
        y = (m.Y[:, STATS.index(stat)] > line) * 1.0
        p, base = m.prob(m.X[te], stat, line)[0], y[m.train].mean()
        yt = y[te]
        ll = -(yt * np.log(p) + (1 - yt) * np.log(1 - p)).mean()
        l0 = -(yt * math.log(base) + (1 - yt) * math.log(1 - base)).mean()
        bins = [f"{p[k].mean() * 100:.0f}/{yt[k].mean() * 100:.0f}" for lo in np.arange(0, 1, .1)
                for k in [(p >= lo) & (p < lo + .1)] if k.sum() >= 100]
        print(f"{SK[stat]:12}{line:>8}{ll:>9.4f}{l0:>11.4f}   {'  '.join(bins)}")
    if not has_teams(tdb):
        return
    cut = "2025-09"
    print(f"\nStrely a tresty celého zápasu (učenie pred {cut}, konštanta = priemer od začiatku testu):")
    for stat, lines in (("tshots", (51.5, 54.5, 57.5)), ("tpens", (5.5, 6.5, 8.5))):
        t = TeamModel(tdb, stat, cut)
        te = t.D >= cut
        for line in lines:
            y = (t.Y[te].sum(1) > line) * 1.0
            p, base = t.over(t.mean(t.X[te]).sum(1), line, "total"), y.mean()
            ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            l0 = -(base * math.log(base) + (1 - base) * math.log(1 - base))
            bins = [f"{p[k].mean() * 100:.0f}/{y[k].mean() * 100:.0f}" for lo in np.arange(0, 1, .1)
                    for k in [(p >= lo) & (p < lo + .1)] if k.sum() >= 100]
            print(f"{SK[stat]:12}{line:>8}{ll:>9.4f}{l0:>11.4f}   {'  '.join(bins)}")


# sezonne sucty presiloviek k 22.12.2026 (hrac, zapasy, sekundy), z nich sa rataju rozdiely
PP_BASE = (
    'c-l=`SFYqZ47`v(lmqtu_u5M8H^2bX^(@O0#ZV-5#xAS&udlD({|-^BU)w-KxVAdJKE7FY37%iC-?+02uMNDv-I~YmHi&z<8sA5~'
    'A6}_tUgOrj*1uJSW^G?T-`vxqXYU^d)auprd)C)4{?xni9b9WGMemRD)~?~B7EE5gQ=8$aoNcVujc3v5GXpD^THn)izmApm;JG??'
    'UeBJv+S%#eDe&gnZw)$>+sM0nd=2Z)oBLQsBX4q7>zl1^<6HFnWLK*cf5|eVlp)ZsuC|CL7Y-Trb6c?Izik_@#jlUGM=(|jspbr4'
    '-I^a8dbo0@ch|ti<!#I#d?oa5bOvSI)(;<wVS8yfnQxSDPRkhhNT|yzX;mvd<rs1z>W@*^dAynU8f5A%wh6`fyxg{RP*4uTvkBWc'
    'ez8+yA^Xw&YNtl#)jqnk(;pnro{=YGPA;W-Q&1V{q0zb&{^xTC!ZV;{3z!?LoS9`eKP$BcOMkJ3;4yXbcX@4CJ*^{x$NIFoT2HXF'
    'eL$~`mv>fg#;^Iox_Z=LLj^f}zUiQ5kVTtOn|&qiI)h~BZJ!;C$sy$Owsq%EIQ#01&suNnr9kjO!BdNlY8OlB3`xPZ0Cf1-Nbgoz'
    ')m~RqEqwo@%Q1jxX_4a?_sTQyB36fbKwq}s>sHdbf(B>lc}7cy{=?vmIW7J)GV8Tr@Ap)rdp}z5qQ}DHRXiCTR^3@XklmSIg^JM`'
    'R{NWUgOXydAPEiHT8(+Sg}R^TlV?LOkg2D1W2~FmCcxL;s^;d?Rf05kFZ0cP?P2;cUWI$2`wgzrockWj?ZV|{k1J;JAb)?6-dHy9'
    '@&vMEemES%-8pq_57K2~Ko&|{rOgMP!UNqc>o__I9GFEic@71^!H#mRCWX(j9-ah_e9pkdgW1IbIutKX=4MZa#-p?GTxVTxDgr%J'
    'p!Vg<hr3{88V?V;*j9pQHn6M*kNoM*%-AEgoX=v1*wQFb;d81?=d7&y=(BA`E6&lW*ZmtW*`I_o;QQ}FV6^pnzhx|rvv5&T#dSuY'
    '9Zk!z+@g?kS`Dr{uEvnYLvN9{n=PdD8$7w_C>O$vP9-1iQmtxVxh^~!wx8c}NGFplYq0luH^Vv>F!LVd1lzKM*@Y|vkp%h@%t-L9'
    'Wh7IFY24sl{zAou^3WGJ0BwbsL6;)f0pn11r@HJ1hCKCM83)%2Ay`*{U`wAT>^R^=BJht!IrZaB0E;4kJJsO*NlW*`Hq&x5o>7I0'
    'R6O@^xPW5qV2$tV%|Eac?#@~ZykuSWAb?^dqu0C+zC(ZIXbY&58f9hm)3jpF%(hqJM_%7LzW&gq4uB10Er|OK|B9tP7!@lXudD@5'
    '7KaG;{;+uBxjC0{mtw>^nf_86A&s2rV94Ql1j!0&RyIkH=z{XGS){&gmK8jB=zadiPp)<DNCM+{^5ea|Ev8{u#jfC%y|c+EiN$-}'
    'APsav0sF^FHiICPYx<?bV|-7B^vtG)Al$W4uk==Nt2o4cX=NnX_O-xr%=mK)mP5SN%o12q9dTR0hnBFS5VtF|A;{)2s2SxjR$fP-'
    '#_)P~riVT?lKm*q9Xf>CqrXsWIk)4`0E$q=84@~yxiQe2o9|D>hI!}1Q;ej%?^6Tmv?AQQ<UFD7nV*D*JIcA<rD)P}QXs6PFqX1X'
    '1^DO|3%*D0riJYTJIt@RlnVtT_0m%?Z+-c6yQjm%0+KoA7pKr|C<Yq#Fs&Or<cdKVPH=ye5Wk^ou(E(HZxm{Mievs<8H*qfBl2NF'
    'p$6&Q43JlYt_Ig1Jv)_Ja>62k<P@yjr_v|%81aGeYFh!vBq6JAI!Y!uf_*JTa-S^}S_a$AZUD^@=I^m5Yj*_ur~-#AbnVDjo)d~('
    '#(S<UKp`I9Ns&A~sXD#Qcu<Nl;uwz{Db90b_NLR^iT%Jz1gnh>5IXj~q59CNj_qf3x$yW*KqV}*IF15erB;0fj}nW>_@RWfzo#<S'
    ')62tC{(GN%%({^y9Yelg)tS*#e0^onb69nP?3?S!*rn8V&7B>S;T7_k_q<aL>fC{t7ydIq1aD+b%QimW8n;gBCy=czjVLf<MpbHR'
    'c(nc7Vi=496hP}a)_WA?d$vJG&Xi<1iU7Bt;m|FU?xk`7e6%IcG^-Axm+0dh$_J3_1=BUbwZLH;F9|oJk4a0UafaMjb&&y#Oq4C3'
    '6_331S?{T1_B@%&)I0nKJWn|r{tKqX!LdX?#4E{xSMU)NKP4XnzYCK*u#GRy4S%ju|Gag#3mGjVS%ZPsFQ)h4dh~mK^(q}ko*3T*'
    'Y(pJ39fX!{!Z|X&iTV1#fK={T)d2|cXuSi%Z@B=}kE-$Lrn=|hsVF?&Tx2VboQPXhk;A72m|9ClTBh$IlkqQeLUDOiYi145T`0-Q'
    '-j;oQ#xgvN6k%>R-_L7wedCz}qNZ0`OCB@fhkC3`MBhgL<FAY&T7~-2!*a2!nMd7Gt$M?(?#dg1_3f7DWHL!10j4aZ)C?XmH;<jI'
    'IBErjM0uIidDgeOjs8v=<4vIk<hziG=S?Wq2<f=%)#OZ%?qZBZD&!Od@Jbp%%c()lyIZc*IoMV8uhT}oo6WR?AN3NjW%(@6bV;4c'
    '+c=muq8mJ-k^RUh8M?RheLEjOtTvN<Nc+yg-XkC5=m#`mK_$PXpgZgctfVPQoRjBw>0EbKbXBYRA#?Aoy_`~tEEU9|1<Tbng>FJv'
    '!uNhFjYX6n#t<&T42~<$U7-RSeR!%`c*n!aFV}jQ`Ocf$<~pwgN4#CEEBRJ)z`Bwgu}ng$3PiqWN<kp@h4M{y*v0UX(Pf82O!YkE'
    'qRPx*`?+>TW~L$1WV4K=xsaR(Z<mF;d;>8{SMQmaSp7Xig^|@If%+=E&5N!>_5ud)Wz{2-KqX@ZyXrFE^Q#h)CsQ?&-nRN-vvpM`'
    'P{2b9(X02==!PQq=KOR#be*Vq2aUC~4D3w!$efH6b6^42%j?t2ZT_GVKBej2o!AGH+2M&*LrNtLX!<N8)7`eSKR?|=T7x}!A$ut~'
    'tr5hgvX4}|3AbZL&hr$-z~jI~tQ;G3U<G@&o9RxG)uB>Qg0<}jY`)R|^Q*J+_jZ+iWL}lYVf)zyxRR*bJXr@N((C|<EWVn_RMms&'
    '7mJU9ocT;%9je^TlEJJ)LYD8LWZBl+-?SgLqMW6QZ@)p)f<9Rz!tee~ga8jPB9{H)BY&Tib^>2Yh~L-sxSe(1E(cNKTbNhXSO;BS'
    'PyG?-D)W6W-mAb>O&L#p{g9!e7%^+#H6YcrX=zotiugMqaw~^f0y#Sr`M2>9ecYLd6ll8k3bay-RK{@_RsOzN-R=ossHpbhKnyI!'
    '0s+vYwu1IEJk-L)xBQ?nav{EWh9;u!#F~kY@^o7g>OIvoR%o(<n+a!gk@-Amk*%GfN)Bq>@3B(W8sMtg2y$VxZEt*bWz+5UK*yye'
    '>O?GJb>3iW@~|2KAJ?=>@NmXC-#U_Fwvwd`Iq%wzB}2Xo*D&(biFY?;Ax<ZuWwyC(y(3$h%GOTr8NcNE>-*R;70+Pz8D<G&kbknp'
    '87P=VmM(^N7m0|gvzC$JM~#B0)r702uZw`LGpYAXNi7&zw(E2g>-LwH-4%$(33df&N26A;dEff5=Bw@ZzAJUV$M?6VRktHfG;3As'
    'd)wB+<&NiEUiTWN>RHEB<#=Z3ln>5Ci2te!J)v)t{P6_KwjW!ia|K@ami(Q~G=hmlka8CA=n_mC)be{drS&2<ZM%Q%O*^%G=PRrU'
    'IBy@<6Vb1eGkM9U{TU|xX}o$X_MTj_@p5-Y)i6SQ-ZgB1twPy)sL@;4vjTNn#SVn9BD^NQf(YD96IyXsbtQNMUl(EC%ty7B=pLYp'
    '_HNb?JD6@!S>T%hce4fhWR|_(_^Wo!&BtBNbU~8PRr^HKhD1U~JMY7)XU~(@S<Rt!_nqgpxMyj@01oMH8E?Oi;M{_jQ!Oh4uzPH8'
    'IuXVUZT3ounZW9cpqIRY=Q~pT{zWeoUfSQ^os?`B0f^lXsP+iJs=dJh&fsGjGqXGgTf84kbz%MXWc)OfadC-Q;+gKS058_uU4<l)'
    '?4w(3cB{|xhW?^#V_%z<+)TRJnaBowYXRko_sqoa?QidYXhvh9jDg3f6-AcjRsr#4o@M5MeoOy-zYU#wD|s}<iAREU8}5zU4jZfU'
    '_1P1dUJC^#p?iG_0H*%m%x{&G5Ftmf4ZW9)J!z-<3)4!4aP_b%dQR;L&!-x8o<cA9uGhM_<1fc07q^}TFH_o4GcvjR&DpI~rfR;r'
    ')}MgZdR?kFRvz!f<j`)0WM>qWnJ0s<vvT5BeCO}+&u=Nus^%G}nG7dx4kZn}FE(@XMP_*<Ho-fF+k;Y$j}&%Mm$1eqx1BCq_m_5x'
    'lnF|}lP=l>tI=Ug5V3K(We)IOcNejn;pf2h*EAsVy_hlIXmv}_i^^!1A=i#SLg(mv8ncrzC36EtL*ZN5?{r=E1f|gNhAIJC`R3xB'
    'ng5?d<Sm5um*N1gmkBprNoX!`0`2M6$HP3C=rZ#Q<pC#94sV*DG)AH4jFenF+6tt)9ug+6?4;)yjZ$@Pr8)=5n)Xu^*5Y73>!B@U'
    'O_VxUv@<7rS$yd4G}tzIld#2c-|v+q*XS}aumeW{c>4g&I(sK^FRoM(k)F={cJePdbTsQe@p~iJ=92Do){a^VDnz`8;{F>@mzQF~'
    '6|5RW`pm??6U6WN&u<rEG7Btyu_6$}8ai{cK&3@!q-RPtH(2)QnabUv>TW3UbV0Xd!S?#NfD*iPIp8UIXU&?_V+W~ndfv-8$s6P8'
    'ys*Fs`h>RBnyl;XbywvbZ&Q0Y8olqry}KQN-(aZE(|7q#vYHinpBV~~7mwOCt^^ahV&sA~aB{UC>0PZN{H+h)LK)#3T@6w)nwF1U'
    '7L;0fFZ&)vk1SI-A4$)d)0wb4+3f6avK!WCp3}3Vmg5A|_wF9e0ut3Rc>sF%rTBX~#kmi=UU8$iv;7lc`^??H-ZF2Sb|<Fvz*Ocu'
    'W2^DY-+guCjnb{A-ZO5yF_$mE=by*A`Z9|GleNfHjm*l|7DHOo`4zBBKM&~+OGLen^Vw(<uY2j@&V!EPt^;;D=960|K)CL}ZpaB*'
    'j}oJ9SRR+^+pV;DZ{SId62E=-u9=9SF6{<kH0&@%=&w=>><roqJH9r^&>?)uFimg<n}95a*trc6I8u$7$Gk|u!%^dvScGi5QAMoV'
    'jK~6d@O|+F^hMQI5aYb-+C7`O!EQL@OY`^!XU)t@is;%n;gDNew(=o1hlNg`1@JG)7-VHk_h+E$+ZlG)&vILvNNE;tP6pG!YqmnF'
    'K7Q1Ekj|+nF#|iPv&%W?8x}P^t4(^aV2HsFRM#y{NPy|^`<sZjK??&@Mw1YaxE7${{#?l_Xk}l1JDAt@W*W|#6FY#LXkU^hL;<?*'
    'k%v>H@{BxNO$C$8bbe)!(Tn`)HQxZ#{YR&*2p;7{1OyJ<YHLBhkqb6ggHwOD4**ssGIL1mq>x|SlZlySz1(xK>sw<9gQ1S%boFiw'
    '(P}S_{acDX=gUa<wlT~K@v_gFZu6}i^|bGG$#nNnw>W3CLiN$f&hH6!Sz||0Hg6Si->xjPr|qk(J?|fd<_x|{YLQIk;gu`IG0)({'
    '|Mi}$5t{z3s@|$sbhS5CxK=;>N$R*ijv_=4o{waW<GWpZWU5ww5@2;zls~GYYHDnT)Trvtpy86&TZvCYH{u4lxy8eaZExC3n>nFi'
    'gUv}@I0*FRh#E=o5*X8c6EZY_2c1;Rn;jac=gzcu$P|5doY<}COf`8)BhFy5fk-CqC%mh`PS40lHuQRK9TOe5a=ZrIGL%LSH`$2Y'
    'e_2k<rW$;7w611MURD@vPPtSthXsy0SU2_^dH9=Vtk%}fZ{2hA1BKnn1i^3)XIw_yJsVVhai`z(wuJ89r%Kd+IxDvgTY3Q~Z|T~d'
    '7rcruaL(zoTh+z-9afBv?YqNvc-!Ee>#Dvc>PrKFTaIV@f*9~o_4VBGKSqVkfB'
)


def main():
    ap = argparse.ArgumentParser(description="Edge z Tipsportu pre goly, asistencie, body a strely")
    sub = ap.add_subparsers(dest="cmd")
    f = sub.add_parser("file")
    f.add_argument("path")
    f.add_argument("--offline", action="store_true", help="nestahuj nove zapasy, rataj z nhl.db")
    t = sub.add_parser("tips")
    t.add_argument("--min-edge", type=float, default=MIN_EDGE)
    for c in ("watch", "settle", "report", "test"):
        sub.add_parser(c)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if os.name == "nt":
        os.system("")
    if not os.path.exists(n.DB_PATH):
        sys.exit("Nevidim nhl.db. Daj tento subor do priecinka, kde mas nhl_app.py a nhl.db, a spusti ho odtial.")
    con, tdb = open_dbs()
    try:
        if a.cmd in (None, "watch"):
            watch(con, tdb)
        elif a.cmd == "file":
            with open(a.path, encoding="utf-8-sig") as fh:
                process(con, tdb, fh.read(), a.offline)
        elif a.cmd == "tips":
            tips(con, tdb, a.min_edge)
        elif a.cmd == "settle":
            settle(con, tdb)
        elif a.cmd == "report":
            report(tdb)
        else:
            test(con, tdb)
    except PageError as e:
        sys.exit(f"CHYBA: {e}")
    except KeyboardInterrupt:
        print("\nKoniec.")


if __name__ == "__main__":
    main()

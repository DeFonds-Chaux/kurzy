#!/usr/bin/env python3
"""priprav.py - spocita odhady na najblizsie zapasy NHL pre mobilnu stranku (data.json).
Data berie z verejnych suborov sportsdataverse na GitHube, notebook ani NHL API netreba."""
import collections
import csv
import datetime as dt
import gzip
import json
import os

import pandas as pd
import requests

import nhl_app as n
import tipsport_edge as t

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {"box": "nhl_player_boxscores/player_box_{}.parquet", "pbp": "nhl_pbp_full/play_by_play_{}.parquet",
         "sched": "nhl_schedules/nhl_schedule_{}.parquet", "ros": "nhl_rosters/rosters_{}.parquet"}
DAYS = 2                                    # na kolko dni dopredu
PP_SCALE = 0.933                            # sucet zo striedani -> oficialny cas presiloviek


def base_db(con):
    """Zaklad so zapasmi minulej sezony; kazdy beh zacina odznova, nic sa nehromadi."""
    if con.execute("SELECT 1 FROM games LIMIT 1").fetchone():
        return
    for tab in ("players", "games", "pp_usage"):
        with gzip.open(f"zaklad_{tab}.csv.gz", "rt", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        con.executemany(f"INSERT INTO {tab}({','.join(rows[0])}) VALUES({','.join('?' * len(rows[0]))})", rows[1:])
    con.commit()


def results(con, src, days=12):
    """Vysledky hracov z poslednych dni na vyhodnotenie ulozenych tipov: [gol, asist, bod, strely za 60 min]."""
    last = dt.date.fromisoformat(con.execute("SELECT MAX(date) FROM games").fetchone()[0])
    since = (last - dt.timedelta(days=days)).isoformat()
    p = src["pbp"]
    p = p[(p.period <= 3) & p.event_type.isin(["SHOT", "GOAL"]) & (p.game_date.astype(str).str[:10] >= since)]
    s60 = p.groupby(["game_id", "event_player_1_id"]).size().to_dict()
    out = collections.defaultdict(dict)
    for r in con.execute("SELECT g.*, p.name FROM games g JOIN players p ON p.id=g.player_id WHERE date>=?", (since,)):
        out[r["date"]][r["name"]] = [r["goals"], r["assists"], r["points"], int(s60.get((r["game_id"], r["player_id"]), 0))]
    return out


def load(season):
    out = {}
    for k, path in FILES.items():
        f = f"cache_{k}.parquet"
        r = requests.get(f"{BASE}/{path.format(season)}", timeout=180)
        r.raise_for_status()
        with open(f, "wb") as fh:
            fh.write(r.content)
        out[k] = pd.read_parquet(f)
    return out


def pp_seconds(d):
    """Sekundy na presilovke pre (hrac, zapas) zo striedani v zapise zapasu."""
    d = d[d.period_type != "SHOOTOUT"].reset_index(drop=True)
    d["dur"] = (d.groupby("game_id").game_seconds.shift(-1) - d.game_seconds).clip(0, 120).fillna(0)
    acc = collections.Counter()
    for s, o in (("home", "away"), ("away", "home")):
        q = d[(d[f"{s}_skaters"] > d[f"{o}_skaters"]) & (d.dur > 0) & d[f"{o}_skaters"].isin([3, 4])
              & (d[f"{s}_skaters"] <= 5)]
        m = q.melt(id_vars=["game_id", "dur"], value_vars=[f"{s}_on_{i}_id" for i in range(1, 8)],
                   value_name="pid").dropna(subset=["pid"])
        for (g, p), v in m.groupby(["game_id", "pid"]).dur.sum().items():
            acc[int(p), int(g)] += v
    return acc


def update(con, tdb, src):
    """Doplni do databaz vsetky odohrane zapasy zakladnej casti, ktore v nich este nie su."""
    box = src["box"][src["box"].game_id.astype(str).str[4:6] == "02"].copy()
    box["date"] = box.game_date.astype(str).str[:10]
    sk = box[box.position.isin(["C", "L", "R", "D"]) & box.toi.notna() & (box.toi != "00:00")]
    have = {(r[0], r[1]) for r in con.execute("SELECT player_id, game_id FROM games")}
    new = sk[[(p, g) not in have for p, g in zip(sk.player_id, sk.game_id)]]
    pbp = src["pbp"]
    newg = set(new.game_id) | (set(box.game_id) - {r[0] for r in tdb.execute("SELECT game_id FROM tg")})
    pb = pbp[pbp.game_id.isin(newg)]
    goals = pb[(pb.event_type == "GOAL") & (pb.period_type != "SHOOTOUT")]
    ppa = collections.Counter()
    for r in goals.itertuples():
        team_sk, opp_sk = ((r.home_skaters, r.away_skaters) if r.event_team_type == "home"
                           else (r.away_skaters, r.home_skaters))
        if str(getattr(r, "strength_code", "")).upper() == "PP" or (team_sk > opp_sk and opp_sk in (3, 4) and team_sk <= 5):
            for p in (r.event_player_2_id, r.event_player_3_id):
                if p == p and p is not None:
                    ppa[int(p), int(r.game_id)] += 1
    teams = {g: sorted(set(x)) for g, x in box.groupby("game_id").team_abbrev}
    last = sk.sort_values("date").groupby("player_id").tail(1)
    names = dict(zip(src["ros"].player_id, src["ros"].full_name))
    for r in last.itertuples():
        old = con.execute("SELECT name FROM players WHERE id=?", (r.player_id,)).fetchone()
        con.execute("INSERT OR REPLACE INTO players VALUES(?,?,?,?)",
                    (r.player_id, old["name"] if old else names.get(r.player_id, r.player_name), r.team_abbrev, "D" if r.position == "D" else "F"))
    for r in new.itertuples():
        opp = next(x for x in teams[r.game_id] if x != r.team_abbrev)
        a = min(ppa[r.player_id, r.game_id], r.assists)
        con.execute("INSERT INTO games(player_id,game_id,date,opp,home,toi,goals,assists,points,shots,pp_goals,pp_assists,"
                    "pp_points) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r.player_id, r.game_id, r.date, opp, int(r.home_away == "home"), n.toi_min(r.toi), int(r.goals),
                     int(r.assists), int(r.points), int(r.shots_on_goal), int(r.power_play_goals), int(a),
                     int(r.power_play_goals + a)))
    # presilovky po zapasoch
    days = {r[0] for r in tdb.execute("SELECT date FROM ppdays")}
    need = box[~box.date.isin(days)]
    pp = pp_seconds(pbp[pbp.game_id.isin(set(need.game_id))])
    date = dict(zip(need.game_id, need.date))
    tdb.executemany("INSERT OR REPLACE INTO pp VALUES(?,?,?)",
                    [(p, date[g], round(v * PP_SCALE)) for (p, g), v in pp.items()])
    tdb.executemany("INSERT OR IGNORE INTO ppdays VALUES(?)", [(d,) for d in set(date.values())])
    # sezonny priemer presiloviek pre stary model
    sid = int(box.season.max()) if box.season.max() > 9999 else None
    sid = sid or n.season_of(box.date.max())
    since = f"{sid // 10000}-09-01"
    tot = {r[0]: r[1] for r in tdb.execute("SELECT player_id, SUM(sec) FROM pp WHERE date>=? GROUP BY 1", (since,))}
    for pid, gp in sk.groupby("player_id").game_id.nunique().items():
        con.execute("INSERT OR REPLACE INTO pp_usage VALUES(?,?,?)", (int(pid), sid, tot.get(pid, 0) / 60 / gp))
    # strely a tresty timov (3 tretiny)
    known = {r[0] for r in tdb.execute("SELECT game_id FROM tg")}
    for gid, g in pb[~pb.game_id.isin(known) & (pb.period <= 3)].groupby("game_id"):
        sh = g[g.event_type.isin(["SHOT", "GOAL"])].event_team_type.value_counts()
        pn = g[(g.event_type == "PENALTY") & (g.penalty_severity == "Minor")]
        pn = (pn.penalty_minutes / 2).groupby(pn.event_team_type).sum()
        b = box[box.game_id == gid]
        h, a = (b[b.home_away == s].team_abbrev.iloc[0] for s in ("home", "away"))
        tdb.execute("INSERT OR REPLACE INTO tg VALUES(?,?,?,?,?,?,?,?)",
                    (int(gid), b.date.iloc[0], h, a, int(sh.get("home", 0)), int(sh.get("away", 0)),
                     int(pn.get("home", 0)), int(pn.get("away", 0))))
    con.commit()
    tdb.commit()
    return len(new), box.date.max()


def old_assist(con, game, plist):
    """Asistencie povodnym modelom z nhl_app.py."""
    usage, calib = n.load_usage(con), n.load_calib()
    pri, of = n.priors(con, usage), n.opp_factors(con, "assists")
    out = {}
    for p in plist:
        opp = game["away"] if p["team"] == game["home"] else game["home"]
        est = n.expected(n.with_pp(n.history(con, p["id"]), p["id"], usage), "assists", pri, p["pos"], of.get(opp, 1.0))
        if est:
            out[p["id"]] = n.apply_calib(n.p_over(est[0], 0.5), calib, "assists", 0.5)
    return out


def build(con, tdb, src, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    model = t.Model(con, tdb)
    games = []
    for r in src["sched"].itertuples():
        if r.game_type not in (2, "2", "R"):
            continue
        start = pd.Timestamp(r.game_time)
        start = (start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")).to_pydatetime()
        if now < start < now + dt.timedelta(days=DAYS, hours=12):
            games.append(dict(home=r.home_team_abbr, away=r.away_team_abbr, date=str(r.game_date)[:10], start=start))
    out = []
    since = f"{n.season_id(now.date()) // 10000}-09-01"
    for g in sorted(games, key=lambda g: g["start"]):
        pl = []
        for team in (g["home"], g["away"]):
            last = con.execute("SELECT MAX(date) FROM games WHERE player_id IN (SELECT id FROM players WHERE team=?)",
                               (team,)).fetchone()[0]
            for p in con.execute("SELECT * FROM players WHERE team=?", (team,)).fetchall():
                h = con.execute("SELECT * FROM games WHERE player_id=? AND date>=? ORDER BY date DESC",
                                (p["id"], since)).fetchall()
                if h and (dt.date.fromisoformat(last) - dt.date.fromisoformat(h[0]["date"])).days <= 14:
                    pl.append((p, h, h[0]["date"] == last))
        olda = old_assist(con, g, [p for p, _, _ in pl])
        rows = []
        for p, h, played in pl:
            home = p["team"] == g["home"]
            f = model.features(p["id"], p["pos"], g["date"], p["team"], g["away"] if home else g["home"], home)
            if not f:
                continue
            q = lambda s, l: round(float(model.prob(f, s, l, reg60=s == "shots")[0][0]), 4)
            rows.append(dict(n=p["name"], t=p["team"], d=int(p["pos"] == "D"), last=int(played), gp=len(h),
                             g=q("goals", .5), a=q("assists", .5), o=round(olda.get(p["id"], 0), 4), p=q("points", .5),
                             s={str(l): q("shots", l) for l in (.5, 1.5, 2.5, 3.5, 4.5)},
                             h=[sum(x[s] > 0 for x in h) for s in ("goals", "assists", "points")],
                             hs={str(l): sum(x["shots"] > l for x in h) for l in (.5, 1.5, 2.5, 3.5, 4.5)}))
        out.append(dict(h=g["home"], a=g["away"], date=g["date"], start=g["start"].isoformat(), players=rows))
    return out


def main():
    con, tdb = t.open_dbs()
    base_db(con)
    season = n.season_id() % 10000
    src = load(season)
    added, last = update(con, tdb, src)
    games = build(con, tdb, src)
    bad = [g for g in games if len(g["players"]) < 20]
    if not games or bad or (dt.date.today() - dt.date.fromisoformat(last)).days > 14:
        raise SystemExit(f"Podozrive data: zapasov {len(games)}, neuplnych {len(bad)}, posledny den {last}. Stara stranka ostava.")
    with open("../web/results.json", "w", encoding="utf-8") as f:
        json.dump(results(con, src), f, ensure_ascii=False, separators=(",", ":"))
    data = dict(made=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), last=last, games=games)
    with open("../web/data.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"nove riadky {added}, posledny den {last}, zapasov {len(games)}, hracov {sum(len(g['players']) for g in games)}")


if __name__ == "__main__":
    main()

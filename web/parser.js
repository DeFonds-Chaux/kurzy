// Čítanie skopírovaných kurzov Tipsportu a porovnanie s odhadmi. Rovnaké pravidlá ako tipsport_edge.py.
const NHL = (() => {
  const key = s => s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const LAB = /^(.*?(?:(?:Menej|Viac) ako \d+\.5|Dá gól|Nedá gól|Získa bod|Nezíska bod))[\s:]+(\d+[.,]\d+)$/;

  function toLines(text) {
    const out = [];
    for (let x of text.replace(/\u00a0/g, ' ').split(/[\n\r\t]+/)) {
      x = x.trim();
      if (!x) continue;
      const m = x.match(LAB);                       // na mobile môže byť popis aj kurz v jednom riadku
      if (m) out.push(m[1].trim(), m[2]); else out.push(x);
    }
    return out;
  }

  function parse(text) {
    const L = toLines(text), props = [], seen = new Set();
    const num = j => /^\d+[.,]\d+$/.test(L[j] || '') ? +L[j].replace(',', '.') : null;
    for (let i = 0; i + 4 < L.length; i++) {
      const name = L[i].replace(/\s*\(\d{4}\)$/, '');
      if (name.includes(',') || /\d/.test(name) || !name.includes(' ')) continue;
      const a = key(L[i + 1]), b = key(L[i + 3]), x = num(i + 2), y = num(i + 4);
      if (x === null || y === null) continue;
      let k, line = 0.5, o = x, u = y;
      if (a === 'da gol' && b === 'neda gol') k = 'g';
      else if (a === 'ziska bod' && b === 'neziska bod') k = 'p';
      else {
        const m = L[i + 1].match(/^(Menej|Viac) ako (\d+\.5)$/), n = L[i + 3].match(/^(Menej|Viac) ako (\d+\.5)$/);
        if (!m || !n || m[2] !== n[2] || m[1] === n[1]) continue;
        line = +m[2]; k = line === 0.5 ? 'a' : 's';
        if (m[1] === 'Menej') { o = y; u = x; }
      }
      const id = [name, k, line].join('|');
      if (!seen.has(id)) { seen.add(id); props.push({ name, k, line, o, u }); }
    }
    return props;
  }

  function match(raw, players) {
    const T = key(raw).split(' '), S = [...T].sort().join(' ');
    const exact = players.filter(p => key(p.n).split(' ').sort().join(' ') === S);
    if (exact.length) return exact;
    let best = [], top = 0;
    for (const p of players) {
      const pt = key(p.n).split(' ');
      for (let c = 1; c < T.length; c++) {
        const sur = T.slice(0, c), f = T[c];
        if (pt.length <= c || pt.slice(-c).join(' ') !== sur.join(' ')) continue;
        const g = pt[0], sc = g.startsWith(f.slice(0, 3)) || f.startsWith(g.slice(0, 3)) ? 2 : g[0] === f[0] ? 1 : 0;
        if (sc > top) { top = sc; best = []; }
        if (sc && sc === top && !best.includes(p)) best.push(p);
      }
    }
    return best;
  }

  function analyze(text, games, now) {
    const props = parse(text), open = games.filter(g => new Date(g.start) > now), names = [...new Set(props.map(p => p.name))];
    // Koľko mien sedí na ktorý tím. Hráč sa ráta raz, aj keď tím hrá v najbližších dňoch viackrát.
    const roster = {}, cnt = {};
    for (const g of open) for (const t of [g.h, g.a]) roster[t] ||= g.players.filter(p => p.t === t);
    const all = Object.values(roster).flat(), who = {};
    for (const x of names) for (const t of new Set(match(x, all).map(p => p.t))) { cnt[t] = (cnt[t] || 0) + 1; (who[t] ||= []).push(x); }
    const strong = Object.keys(cnt).filter(t => cnt[t] >= 2);
    // Oba tímy v texte: berieme ich spoločný zápas. Len jeden tím (skopírovaná časť): jeho najbližší zápas.
    // Dva tímy, ktoré spolu nehrajú, odmietneme (odohraný zápas).
    const both = (g, l) => {
      const has = t => (who[t] || []).filter(x => l.includes(x)).length;
      if (has(g.h) >= 2 && has(g.a) >= 2) return true;
      const rest = strong.filter(t => has(t) >= 2);
      return rest.length ? rest.length === 1 && (g.h === rest[0] || g.a === rest[0]) : l.length <= 3 && has(g.h) + has(g.a) > 0;
    };
    const used = [], rows = [];
    let left = names;
    while (left.length) {
      // zápas, v ktorom spoznáme najviac hráčov; pri zhode ten skorší
      const c = open.filter(g => !used.includes(g) && both(g, left)).map(g => [g, left.filter(x => match(x, g.players).length).length]).sort((a, b) => b[1] - a[1] || new Date(a[0].start) - new Date(b[0].start))[0];
      if (!c || !c[1] || (used.length && c[1] < 3)) break;
      const g = c[0]; used.push(g);
      for (const q of props.filter(p => left.includes(p.name))) {
        const m = match(q.name, g.players);
        if (!m.length) continue;
        const io = 1 / q.o, iu = 1 / q.u, book = io / (io + iu), marg = io + iu - 1;
        const val = p => {
          const pNew = q.k === 's' ? p.s[q.line.toFixed(1)] : p[q.k], pOld = q.k === 'a' && p.o ? p.o : null;
          return { p, pNew, pOld, q: pOld ?? pNew };   // asistencie: rozhoduje starý model, nový sa len zobrazuje
        };
        const v = m.map(val).filter(z => z.pNew != null).sort((a, b) => Math.abs(a.q - book) - Math.abs(b.q - book))[0];
        if (!v || marg < 0 || marg > 0.2 || Math.abs(v.q - book) > 0.25) continue;
        const over = v.q * q.o >= (1 - v.q) * q.u, odds = over ? q.o : q.u, side = z => over ? z : 1 - z;
        const pr = side(v.q), h = q.k === 's' ? v.p.hs[q.line.toFixed(1)] : v.p.h['gap'.indexOf(q.k)];
        rows.push({ g, date: g.date, start: g.start, name: v.p.n, team: v.p.t, last: v.p.last, k: q.k, line: q.line, o: q.o, u: q.u, over, odds,
          p: pr, edge: pr * odds - 1, care: (pr + side(book)) / 2 * odds - 1, pNew: v.pNew, pOld: v.pOld,
          eNew: side(v.pNew) * odds - 1, eOld: v.pOld ? side(v.pOld) * odds - 1 : null, tally: `${over ? h : v.p.gp - h}/${v.p.gp}` });
      }
      left = left.filter(x => !match(x, g.players).length);
    }
    return { rows, games: used, missing: used.length ? left : [], parsed: props.length, teams: strong };
  }
  return { parse, match, analyze, key };
})();
if (typeof module !== 'undefined') module.exports = NHL;

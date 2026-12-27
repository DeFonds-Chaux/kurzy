# NHL kurzy

Mobilná stránka s odhadom šancí hráčov NHL na gól, asistenciu, bod a strely.

- `model/priprav.py` stiahne odohrané zápasy (sportsdataverse) a prepočíta odhady do `web/data.json`.
- `web/` je stránka. Skopírované kurzy porovnáva priamo v prehliadači, nikam ich neposiela.
- `.github/workflows/denne.yml` to spúšťa každý deň a zverejní na GitHub Pages.

Odhady nie sú zárukou výhry.

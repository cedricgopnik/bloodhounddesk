# BloodhoundDesk v10.3.2-fo-production (INFRA LOCKED)

Infra minimaliste, auditable, tamper-proof, et déterministe.
Tout ce qui suit est conçu pour être:
- reproductible
- défensif (données sales -> erreur)
- stable (zéro sur-ingénierie)
- rapide (O(N), features pré-calculées)

## Dates (IMPORTANT)
Tout est en ISO `YYYY-MM-DD`.
- CSV input: colonne `date` + `close`
- blackout periods: `start`, `end` en ISO

La comparaison lexicographique fonctionne UNIQUEMENT si le format est ISO.

## bear_buffer (ce n’est PAS une incohérence)
`bear_buffer` est un deadband anti-whipsaw autour de la SMA weekly.
- On considère bear si `close < SMA_weekly * bear_buffer`
- Exemple: bear_buffer = 0.98 => on n'entre en bear que si le prix passe 2% sous la SMA,
  pour éviter les faux signaux au contact de la SMA.

## Turnover (v10.3.2+)
Calcul déterministe par jour:
- `daily_turnover` (gross) = (gross_buy_notional + gross_sell_notional) / equity0
- `daily_turnover_net`      = abs(gross_buy_notional - gross_sell_notional) / equity0
- `equity0` = equity de début de journée (avant trades), calculée avec le prix du jour.

`gross >= net` toujours.

## Tamper-proof artifacts
Le run produit:
- daily.csv
- trades.csv
- metrics.json
- meta.json (sha256 de daily/trades/metrics + config hash + snapshot manifest hash)
- snapshot/manifest.json (sha256 de chaque fichier snapshot)

`apps.verify_integrity` re-calcule tout et refuse toute altération.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v --tb=short

# Backtest réel (si tu as les CSV)
python -m apps.optimized_backtest --data-dir data_clean --config configs/nasdaq.yaml --runs-dir runs
python -m apps.verify_integrity --run-dir runs/<run_name>
```

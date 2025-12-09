from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import yfinance as yf


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch daily close prices from Yahoo via yfinance.")
    ap.add_argument("--symbol", required=True, help="Ticker symbol, e.g. QQQ")
    ap.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="End date YYYY-MM-DD (exclusive-ish, per yfinance)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    # Keep exactly this behavior: default True, and the negation flag disables it.
    ap.add_argument("--auto-adjust", dest="auto_adjust", action="store_true", default=True, help="Enable auto-adjust (default: True)")
    ap.add_argument("--no-auto-adjust", dest="auto_adjust", action="store_false", help="Disable auto-adjust")
    args = ap.parse_args()

    sym = args.symbol.upper().strip()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = yf.download(sym, start=args.start, end=args.end, auto_adjust=bool(args.auto_adjust), progress=False)
    if df is None or df.empty:
        print("No data returned.", file=sys.stderr)
        return 2

    # Normalize schema: date, close
    df = df.reset_index()
    if "Date" not in df.columns:
        # yfinance sometimes uses lowercase depending on version
        for c in df.columns:
            if str(c).lower() == "date":
                df.rename(columns={c: "Date"}, inplace=True)
                break

    close_col = "Close"
    if close_col not in df.columns:
        # MultiIndex columns sometimes appear for single symbol
        if isinstance(df.columns, pd.MultiIndex):
            if ("Close", sym) in df.columns:
                df[close_col] = df[("Close", sym)]
            else:
                raise SystemExit(f"Could not find Close column in yfinance output: {df.columns}")
        else:
            raise SystemExit(f"Could not find Close column in yfinance output: {df.columns}")

    out_df = pd.DataFrame(
        {
            "date": pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d"),
            "close": df[close_col].astype("float64"),
        }
    )
    out_df.to_csv(out, index=False)
    print(f"Wrote {len(out_df)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

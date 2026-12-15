"""Download historical NFL game results and per-game team stats.

Sources (public, no login needed):
  * nflverse games.csv      -> scores, home/away, rest days, location, divisional flag
  * nflverse stats_team_week -> passing/rushing yards, interceptions, fumbles lost

Usage:
    python src/fetch_data.py                 # 1999 through the current season
    python src/fetch_data.py --start 2005    # a shorter history
"""
import argparse
import datetime as dt
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
TEAM_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "stats_team/stats_team_week_{season}.csv"
)


def download(url: str, dest: Path) -> bool:
    resp = requests.get(url, timeout=60)
    if resp.status_code != 200:
        print(f"  skipped {url} (HTTP {resp.status_code})")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    print(f"  saved {dest.relative_to(ROOT)} ({len(resp.content) / 1024:.0f} KB)")
    return True


def main() -> None:
    today = dt.date.today()
    # The NFL season that starts in September belongs to that calendar year.
    current = today.year if today.month >= 9 else today.year - 1

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1999)
    parser.add_argument("--end", type=int, default=current)
    args = parser.parse_args()

    print("Downloading game results...")
    download(GAMES_URL, RAW / "games.csv")

    print("Downloading team stats...")
    for season in range(args.start, args.end + 1):
        download(TEAM_URL.format(season=season), RAW / "team_stats" / f"stats_team_week_{season}.csv")


if __name__ == "__main__":
    main()

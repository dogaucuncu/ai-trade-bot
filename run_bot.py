"""
AI Trade Bot — eski başlatma betiği (geriye dönük uyumluluk).

Bu betik artık yalnızca ``main.py``'ye yönlendirir. Eskiden kendi motorunu
``dry_run=False`` ile kuruyordu: canlı emir gönderiyor, ``CONFIRM_LIVE_TRADING``
korumasını, kalıcı kaydı ve ücret/risk ayarlarını atlıyordu. Tek giriş noktası
``main.py``'dir; mod ``TRADING_MODE`` / ``--mode`` ile seçilir.

Kullanım:
    python run_bot.py              # = python main.py (varsayılan paper)
    python run_bot.py --dry-run    # = python main.py --mode paper (her zaman)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _translate(argv: list[str]) -> list[str]:
    """Map legacy flags onto main.py's CLI. ``--dry-run`` always wins over any
    ``--mode`` spelling (``--mode live`` or ``--mode=live``)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mode", choices=["paper", "live"], default=None)
    known, rest = p.parse_known_args(argv)
    mode = "paper" if known.dry_run else known.mode
    return (["--mode", mode] if mode else []) + rest


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *_translate(sys.argv[1:])]

    import main

    main.main()

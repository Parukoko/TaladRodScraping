import argparse
import logging

from taladrod.config import DEFAULT_LIMIT


def main() -> None:
    p = argparse.ArgumentParser(prog="taladrod")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scrape", help="scrape listings + download images")
    s.add_argument("--limit", type=int, default=DEFAULT_LIMIT)

    q = sub.add_parser("score", help="score downloaded images")
    q.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    q.add_argument(
        "--aesthetic",
        action="store_true",
        help="blend in topiq_iaa at 25%% (off by default: rho=-0.04 vs human ratings)",
    )
    q.add_argument(
        "--no-ocr",
        action="store_true",
        help="skip EasyOCR dealer text-overlay detection (has_text_overlay = null)",
    )
    q.add_argument(
        "--overlay-penalty",
        type=float,
        default=2.0,
        help="points taken off photos with a dealer text overlay (0 = flag only)",
    )

    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    if args.cmd == "scrape":
        from taladrod.pipeline import scrape

        scrape(limit=args.limit)
    elif args.cmd == "score":
        from taladrod.quality import score_listings

        score_listings(
            device=args.device,
            aesthetic=args.aesthetic,
            ocr=not args.no_ocr,
            overlay_penalty=args.overlay_penalty,
        )


if __name__ == "__main__":
    main()

"""Download the FinanceBench PDFs listed in eval/docs.txt into data/raw/.

Run:  python -m src.download   (after python -m src.build_eval)
"""
import urllib.request

from src import config


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    names = (config.EVAL_DIR / "docs.txt").read_text(encoding="utf-8").split()
    for name in names:
        out = config.RAW_DIR / f"{name}.pdf"
        if out.exists():
            continue
        urllib.request.urlretrieve(config.PDF_RAW_URL.format(name=name), out)
        print(f"{name}.pdf  {out.stat().st_size / 1e6:.1f} MB")
    print(f"{len(names)} PDFs in {config.RAW_DIR}")


if __name__ == "__main__":
    main()

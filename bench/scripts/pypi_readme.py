"""Prepare the GitHub README for PyPI. Run with --check before packaging."""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "crates/gatherelay-py"


def description():
    manifest = (PACKAGE / "Cargo.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', manifest, re.M)[1]
    repo = "dieidos/Gatherelay"
    code = f"https://github.com/{repo}/blob/v{version}/"
    assets = f"https://raw.githubusercontent.com/{repo}/v{version}/"
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    # PyPI strips responsive picture sources and does not render GitHub math.
    text = re.sub(r'<picture>.*?<img src="([^"]+)"[^>]*alt="([^"]+)".*?</picture>',
                  r'![\2](\1)', text, flags=re.S)
    text = re.sub(r'<summary>(.*?)</summary>', r'**\1**', text)
    text = text.replace("<details>\n", "").replace("</details>\n", "")
    text = text.replace(r"$$v_{i+1} = \operatorname{round}\left(v_i e^{-0.2 d_i^2}\right)$$",
                        "`v_next = round(v × exp(−0.2 × d²))`")
    text = text.replace(r"$255 e^{-0.2 \cdot 6^2}$", "`255 × exp(−0.2 × 6²)`")
    text = text.replace("$v$", "`v`").replace("$d$", "`d`")

    def absolute(match):
        label, target = match.groups()
        if target.startswith("https://"):
            return match[0]
        if target.startswith("#"):
            target = "README.md" + target
        if not (ROOT / target.split("#")[0]).is_file():
            raise ValueError(f"Unknown README target: {target}")
        return label + (assets if label.startswith("!") else code) + target + ")"

    return re.sub(r"(!?\[[^\]\n]+\]\()([^)]+)\)", absolute, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = PACKAGE / "README.pypi.md"
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8") != description():
            raise SystemExit("Run python bench/scripts/pypi_readme.py and commit the result.")
    else:
        path.write_text(description(), encoding="utf-8")

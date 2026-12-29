"""Local replay catalogue. Frames stay in their original files."""
import html
import json
import os
import sys
import tempfile
import webbrowser
from importlib import resources
from pathlib import Path


def display_model(model):
    """Hide local paths without shortening provider/model identifiers."""
    if isinstance(model, str) and (model.startswith(("/", "~", ".", chr(92))) or model[1:2] == ":"):
        return model.replace(chr(92), "/").rstrip("/").split("/")[-1]
    return model


def registry():
    return Path(os.environ.get("GATHERELAY_HOME") or Path.home() / ".gatherelay") / "replay-dirs.txt"


def folders():
    try:
        return {Path(line) for line in registry().read_text(encoding="utf-8").splitlines()
                if Path(line).is_absolute()}
    except (OSError, ValueError, RuntimeError):
        return set()


def remember(folder):
    """A read-only home should never prevent recording a game."""
    try:
        folder = Path(folder).resolve()
        if folder in folders() or len(str(folder).splitlines()) != 1:
            return
        dest = registry()
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dest.open("a", encoding="utf-8") as stream:
            print(folder, file=stream)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Could not remember replay directory: {exc}", file=sys.stderr)


def card(path):
    try:
        answer = json.loads(path.read_text(encoding="utf-8"))["answer"]
        return answer if isinstance(answer, dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _invalid_number(value):
    raise ValueError(f"Invalid JSON number: {value}")


def replays(paths, label_for):
    """Identity is the file, never the model, cell or seed."""
    found = {}
    for entry in paths:
        try:
            root = Path(entry).resolve()
            for path in root.glob("*.json") if root.is_dir() else [root]:
                if path.name.endswith((".scorecard.json", ".lesson.json")) or not path.is_file():
                    continue
                found[path] = path.stat().st_mtime_ns
        except (OSError, RuntimeError, ValueError):
            continue
    for path in sorted(found, key=lambda p: (found[p], str(p)), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_invalid_number)
            if not isinstance(data, list) or len(data) < 2 or not all(isinstance(x, dict) for x in data):
                continue
            header = data[0]
            if not header.get("width") or not header.get("height") or not all(isinstance(frame.get("agents"), list) for frame in data[1:]):
                continue
            info = card(path.with_suffix(".scorecard.json"))
            # Imported films may not have a scorecard. Only a recorded end
            # status can distinguish a stopped game from a completed loss.
            if info.get("end") == "stopped" and info.get("track") == "duo":
                header["budget_stopped"] = True
            elif info.get("end") == "refused":
                header["plan_refused"] = True
            elif info.get("end") not in (None, "done"):
                continue
            label = label_for(str(path), header, info)
            if "player" in header:
                header["player"] = display_model(header["player"])
            cell = header.get("cell") or info.get("cell") or (path.stem.split("_") + ["?"])[1]
            if not isinstance(cell, str):
                continue
            yield {"label": html.escape(label), "data": data, "model": label.split(" · ")[0],
                   "cell": cell, "seed": header.get("seed", info.get("seed")), "name": path.name,
                   "time": found[path] // 1_000_000}
        except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
            print(f"Skipping unreadable replay: {path.name}", file=sys.stderr)


def render(games, no_open):
    assets = resources.files("gatherelay").joinpath("assets")
    player = assets.joinpath("arena_player.html").read_text(encoding="utf-8")
    controls = assets.joinpath("history.html").read_text(encoding="utf-8")
    # Keep one copy of the frames. Do not embed paths, scorecards or transcripts.
    payload = json.dumps(games, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    player = player.replace("</body>", controls + "</body>")
    player = player.replace("</head>", "<script>window.grHistory=" + payload + "</script></head>")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="gatherelay_viz_",
                                     suffix=".html", delete=False) as handle:
        handle.write(player)
        out = Path(handle.name)
    print(out)
    if not no_open:
        webbrowser.open(out.as_uri())

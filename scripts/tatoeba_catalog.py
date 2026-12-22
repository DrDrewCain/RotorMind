"""Recreate the speech audit manifest from the two pinned Tatoeba exports.

Use the Dec 19 English sentence and multilingual audio exports from
https://tatoeba.org/en/downloads. The local audio filenames must be the audio ID
followed by .mp3. Use the individual source and license from each catalog row.
This module never downloads, shares or trains on the recordings.
"""

from __future__ import annotations

import argparse
import bz2
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

from .command_audio import phrases
from .recorded_words import digest
from .tatoeba_trial import SELECTION, SOURCES, normalize

EXACT = {normalize(text): label for label, text in phrases()}
COLORS = set("red blue green yellow purple orange".split())
KEYWORDS = set("stop pause hover continue resume survey patrol go home".split())
PREFIX = re.compile(
    r"^(I |I'|We |Tom |He |She |Mary |They |It |The |A |My |You |What |Where |Do |When |Why |Who |Is |This |That |There |Does |Did )"
)


def classify(text: str) -> str | None:
    norm = normalize(text)
    if norm in EXACT:
        return "exact"
    tokens = norm.split()
    words = set(tokens)
    if words & COLORS and words & {"parcel", "package", "box"}:
        return "object"
    if words & {"survey", "patrol"}:
        return "survey"
    if not PREFIX.match(text):
        return None
    if words & KEYWORDS and 2 <= len(tokens) <= 7:
        if re.search(r"\b(stop|go home|pause|resume|continue|keep going)\b", text.lower()):
            return "collision"
        return None
    if words & COLORS and len(tokens) <= 8:
        return "color"
    return None


def select(folder: Path) -> list[dict]:
    if any(digest(folder / name) != h for name, h in SOURCES.items()):
        raise ValueError("English or audio catalog version changed")
    by_id = {}
    with bz2.open(folder / "eng_sentences.tsv.bz2", "rt", encoding="utf-8") as f:
        for line in f:
            sid, lang, text = line.rstrip("\n").split("\t", 2)
            if lang != "eng":
                raise ValueError("Expected English catalog")
            if group := classify(text):
                by_id[sid] = (group, text, EXACT.get(normalize(text), 0))
    groups: dict[str, list[dict]] = defaultdict(list)
    with tarfile.open(folder / "sentences_with_audio.tar.bz2", "r:bz2") as archive:
        index = archive.extractfile("sentences_with_audio.csv")
        if index is None:
            raise ValueError("Missing audio index")
        for raw in index:
            sid, aid, speaker, license_id, url = raw.decode().rstrip("\n").split("\t")
            if sid in by_id and speaker and license_id and aid.isdigit():
                group, text, target = by_id[sid]
                groups[group].append(
                    dict(
                        sid=sid,
                        aid=aid,
                        speaker=speaker,
                        license=license_id,
                        url=url,
                        tag=group,
                        text=text,
                        label=target,
                    )
                )
    selected = []
    for tag in ("exact", "object", "survey", "collision", "color"):
        rank = sorted(
            groups[tag], key=lambda r: sha256(("rotormind-v1" + r["aid"]).encode()).digest()
        )
        selected.extend(rank[:100])
    if sha256(json.dumps(selected, indent=2).encode()).hexdigest() != SELECTION:
        raise ValueError("Selection differs from the preregistered sample")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index-local-audio", action="store_true")
    args = parser.parse_args()
    items = select(args.folder)
    with (args.folder / "selected.json").open("x") as output:
        output.write(json.dumps(items, indent=2))
    if args.index_local_audio:
        manifest = [dict(**r, sha=digest(args.folder / (r["aid"] + ".mp3"))) for r in items]
        with (args.folder / "audio.json").open("x") as output:
            output.write(json.dumps(manifest, indent=2))

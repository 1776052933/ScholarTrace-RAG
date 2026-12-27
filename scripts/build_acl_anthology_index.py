"""Build the local ACL Anthology index from an official repository ZIP or XML directory."""

import argparse
from contextlib import closing
from datetime import date
from pathlib import Path, PurePosixPath
import re
import sqlite3
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from app.research.search.tools.acl_anthology import index_path


def build_index(source: Path, output: Path) -> tuple[int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".acl-anthology-", suffix=".sqlite3", delete=False) as temporary:
        staged = Path(temporary.name)
    catalogs = total = 0
    try:
        with closing(sqlite3.connect(staged)) as connection, connection:
            connection.execute("""
                CREATE VIRTUAL TABLE anthology USING fts5(
                    paper_id UNINDEXED, title, abstract, authors UNINDEXED, year UNINDEXED,
                    venue UNINDEXED, doi UNINDEXED, collection UNINDEXED,
                    available_date UNINDEXED, tokenize='unicode61'
                )
            """)
            seen: set[str] = set()
            for catalog, content in _catalogs(source):
                rows = [row for row in _rows(catalog, ET.fromstring(content)) if row[0] not in seen]
                seen.update(row[0] for row in rows)
                connection.executemany("INSERT INTO anthology VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
                total += len(rows)
                catalogs += 1
            if not total:
                raise ValueError("No ACL Anthology papers found in the supplied metadata")
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return catalogs, total


def _catalogs(source: Path):
    if source.is_dir():
        for item in sorted(source.glob("*.xml")):
            yield item.stem, item.read_bytes()
        return
    with ZipFile(source) as archive:
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.suffix == ".xml" and path.parts[-3:-1] == ("data", "xml"):
                yield path.stem, archive.read(name)


def _rows(catalog: str, root: ET.Element):
    year_catalog, _, collection = catalog.partition(".")
    for volume in root.findall("volume"):
        year = (volume.findtext("meta/year") or year_catalog).strip()
        if not year.isdecimal() or len(year) != 4:
            continue
        volume_id = volume.get("id", "")
        volume_venue = (volume.findtext("meta/venue") or "").casefold()
        if collection == "findings":
            venue = volume_id.casefold()
        else:
            venue = collection.casefold() or volume_venue or {"J": "cl", "Q": "tacl"}.get(catalog[:1], "")
        for paper in volume.findall("paper"):
            number = paper.get("id", "")
            title = _text(paper.find("title"))
            if not number.isdecimal() or int(number) == 0 or not title:
                continue
            if collection:
                paper_id = f"{catalog}-{volume_id}.{number}"
            else:
                paper_id = f"{catalog}-{volume_id}{int(number):03d}"
            if not re.fullmatch(r"[a-zA-Z0-9_.-]+", paper_id):
                continue
            authors = "\n".join(filter(None, (
                " ".join(filter(None, [_text(author.find("first")), _text(author.find("last"))]))
                for author in paper.findall("author")
            )))
            ingested = paper.get("ingest-date") or volume.get("ingest-date") or ""
            try:
                available = date.fromisoformat(ingested).isoformat()
            except ValueError:
                available = f"{year}-12-31"
            yield (paper_id, title, _text(paper.find("abstract")), authors, int(year), venue,
                   paper.findtext("doi", ""), collection, available)


def _text(node: ET.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=index_path())
    args = parser.parse_args()
    count, papers = build_index(args.source, args.output)
    print(f"Indexed {papers:,} papers from {count:,} catalog files in {args.output}")

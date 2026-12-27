"""Apply the selected publication range to normalized paper metadata."""

from datetime import date

from .schema import PaperMetadata


def within_publication_range(paper: PaperMetadata, start: date | None, end: date | None) -> bool:
    if start is None and end is None:
        return True
    if paper.publication_date:
        try:
            published = date.fromisoformat(paper.publication_date[:10])
        except ValueError:
            pass
        else:
            return (start is None or published >= start) and (end is None or published <= end)
    return (
        paper.year is not None
        and (start is None or paper.year >= start.year)
        and (end is None or paper.year <= end.year)
    )

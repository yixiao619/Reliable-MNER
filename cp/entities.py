from __future__ import annotations


def extract_entities(label_seq: list[str]) -> list[tuple[int, int, str]]:
    """Extract permissive IOB spans as (start, end_inclusive, type).

    A contiguous same-type segment is one entity. B-X always starts a new
    segment. I-X starts a segment when there is no active X segment.
    """
    entities: list[tuple[int, int, str]] = []
    start: int | None = None
    current_type: str | None = None

    def close(end_exclusive: int) -> None:
        nonlocal start, current_type
        if start is not None and current_type is not None:
            entities.append((start, end_exclusive - 1, current_type))
        start = None
        current_type = None

    for idx, label in enumerate(label_seq):
        if label == "O" or label in {"X", "[CLS]", "[SEP]", "PAD"}:
            close(idx)
            continue
        if "-" not in label:
            close(idx)
            continue

        prefix, ent_type = label.split("-", 1)
        if prefix == "B":
            close(idx)
            start = idx
            current_type = ent_type
        elif prefix == "I":
            if start is None or current_type != ent_type:
                close(idx)
                start = idx
                current_type = ent_type
        else:
            close(idx)

    close(len(label_seq))
    return entities

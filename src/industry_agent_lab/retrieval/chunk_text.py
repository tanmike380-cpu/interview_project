from industry_agent_lab.data.domain_notes import DomainNote


def split_domain_notes(notes: list[DomainNote]) -> list[dict[str, str]]:
    """Split source notes into retrievable chunks.

    Args:
        notes: short domain notes

    Returns:
        chunk dictionaries with text and source metadata
    """
    chunk_list: list[dict[str, str]] = []
    for note in notes:
        chunk_list.append(
            {
                "source_id": note.source_id,
                "title": note.title,
                "text": f"{note.title}. {note.text}",
            }
        )
    return chunk_list

from quietscribe.stitch import stitch_transcripts, trim_overlapping_prefix


def test_trim_overlapping_prefix_removes_repeated_overlap() -> None:
    previous = "The project starts with intake, validation, and a final report."
    next_text = "validation, and a final report. The next section covers pricing."

    assert trim_overlapping_prefix(previous, next_text) == "The next section covers pricing."


def test_trim_overlapping_prefix_keeps_non_overlap() -> None:
    previous = "The first section is done."
    next_text = "The second section starts now."

    assert trim_overlapping_prefix(previous, next_text) == next_text


def test_stitch_transcripts_joins_and_deduplicates() -> None:
    stitched = stitch_transcripts(
        [
            "We reviewed the source file and request parameters.",
            "source file and request parameters. Then we wrote outputs.",
        ]
    )

    assert stitched == "We reviewed the source file and request parameters. Then we wrote outputs."

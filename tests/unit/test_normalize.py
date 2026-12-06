from hypothesis import given
from hypothesis import strategies as st

from voiceguard.detection.normalize import normalize


def test_zero_width_case_and_whitespace_are_normalised() -> None:
    n = normalize("  Please   read me the O\u200bT\u200bP\u00a0now ")
    assert n.text == "please read me the otp now"


def test_fullwidth_and_lookalike_characters_are_folded() -> None:
    assert normalize("ｏｔｐ").text == "otp"
    assert normalize("p\u0430ssword").text == "password"  # Cyrillic 'а'
    assert normalize("it\u2019s").text == "it's"


def test_spoken_digit_runs_become_digits_but_short_runs_do_not() -> None:
    assert normalize("four five three nine one four eight eight").text == "45391488"
    assert normalize("zero, one - two").text == "012"
    assert normalize("one moment please").text == "one moment please"
    assert normalize("your one time password").text == "your one time password"
    assert normalize("four five").text == "four five"


def test_spoken_digits_map_back_to_the_original_words() -> None:
    original = "Card: four five three nine one."
    n = normalize(original)
    i = n.text.index("45391")
    start, end = n.original_span(i, i + 5)
    assert original[start:end] == "four five three nine one"


def test_original_span_covers_removed_characters_between_kept_ones() -> None:
    original = "O\u200bT\u200bP"
    n = normalize(original)
    assert n.text == "otp"
    start, end = n.original_span(0, 3)
    assert original[start:end] == original


@given(st.text(max_size=200))
def test_offset_maps_are_always_consistent(original: str) -> None:
    n = normalize(original)
    assert len(n.text) == len(n.starts) == len(n.ends)
    for s, e in zip(n.starts, n.ends, strict=True):
        assert 0 <= s < e <= len(original)
    assert list(n.starts) == sorted(n.starts)
    if n.text:
        s, e = n.original_span(0, len(n.text))
        assert 0 <= s < e <= len(original)


@given(
    st.text(alphabet="abc xyz0123456789 ", min_size=1, max_size=80),
    st.integers(0, 79),
    st.integers(1, 20),
)
def test_any_normalised_substring_maps_to_a_real_original_span(
    original: str, a: int, width: int
) -> None:
    n = normalize(original)
    if not n.text:
        return
    a %= len(n.text)
    b = min(len(n.text), a + width)
    start, end = n.original_span(a, b)
    assert 0 <= start < end <= len(original)

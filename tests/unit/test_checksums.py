import pytest
from hypothesis import given
from hypothesis import strategies as st

from voiceguard.checksums import (
    luhn_check_digit,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)

digits = st.text(alphabet="0123456789", min_size=2, max_size=18)


def test_known_vectors() -> None:
    assert luhn_valid("4539148803436467")  # widely published valid test number
    assert not luhn_valid("4539148803436468")
    assert verhoeff_check_digit("236") == "3"  # Wikipedia reference example
    assert verhoeff_valid("2363")


@pytest.mark.parametrize("bad", ["", "12a4", "١٢٣٤"])
def test_non_ascii_digit_input_is_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        luhn_valid(bad)
    with pytest.raises(ValueError):
        verhoeff_valid(bad)


@given(digits)
def test_check_digit_round_trips(partial: str) -> None:
    assert luhn_valid(partial + luhn_check_digit(partial))
    assert verhoeff_valid(partial + verhoeff_check_digit(partial))


@given(digits, st.integers(min_value=0, max_value=100), st.integers(min_value=1, max_value=9))
def test_verhoeff_detects_every_single_digit_error(partial: str, pos: int, delta: int) -> None:
    full = partial + verhoeff_check_digit(partial)
    i = pos % len(full)
    corrupted = full[:i] + str((int(full[i]) + delta) % 10) + full[i + 1 :]
    assert not verhoeff_valid(corrupted)


@given(digits, st.integers(min_value=0, max_value=100))
def test_verhoeff_detects_adjacent_transpositions(partial: str, pos: int) -> None:
    full = partial + verhoeff_check_digit(partial)
    i = pos % (len(full) - 1)
    if full[i] == full[i + 1]:
        return  # swapping equal digits changes nothing
    swapped = full[:i] + full[i + 1] + full[i] + full[i + 2 :]
    assert not verhoeff_valid(swapped)

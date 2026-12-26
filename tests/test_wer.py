import pytest

from bench.wer import error_rate, errors, words


@pytest.mark.parametrize(
    "said", ["Nummer vier sieben eins eins.", "Nummer 4 7 1 1", "nummer 4711!"]
)
def test_digits_read_out_equal_the_number(said: str) -> None:
    assert words(said) == ["nummer", "4711"]


def test_numbers_and_spelling() -> None:
    assert words("Um achtzehn Uhr, einunddreißig Straßen") == ["um", "18", "uhr", "31", "strassen"]
    assert words("Ein Paket, 18 Uhr") == ["ein", "paket", "18", "uhr"], "articles stay words"


def test_errors_are_the_edit_distance() -> None:
    assert errors(["a", "b", "c", "d"], ["a", "x", "c"]) == 2
    assert errors([], ["a"]) == 1 and errors(["a"], []) == 1
    assert error_rate(["a b c", "d"], ["a b c", "e"]) == 0.25

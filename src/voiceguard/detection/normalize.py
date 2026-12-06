"""Text normalisation WITH offset tracking.

Detection runs on a normalised view (lower-cased, zero-width characters removed, look-alike
characters folded, spoken digit sequences turned into digits). Evidence must nevertheless
quote the ORIGINAL transcript, so every normalised character remembers the span of original
characters it came from. `NormalizedText.original_span` converts a match back.

Evidence integrity invariant: snippet == original_text[start:end] (checked by
domain.validation for every stored finding).
"""

import re
import unicodedata
from dataclasses import dataclass

# Characters outside NFKC's reach that are common obfuscation / typography substitutions.
_FOLD = {
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
    # Cyrillic and Greek look-alikes of Latin letters
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x",
    "\u0443": "y", "\u0456": "i", "\u0455": "s", "\u03bf": "o", "\u03b1": "a",
}  # fmt: skip

_DIGIT_WORDS = "zero|one|two|three|four|five|six|seven|eight|nine"
_WORD_TO_DIGIT = {w: str(i) for i, w in enumerate(_DIGIT_WORDS.split("|"))}
# A run of >= 3 digit words ("four five three nine ..."). Shorter runs are left alone so
# ordinary prose such as "one moment" or "one time password" is not corrupted.
_SPOKEN_RUN = re.compile(
    rf"(?<![a-z])(?:{_DIGIT_WORDS})(?:[ ,\-]+(?:{_DIGIT_WORDS})){{2,}}(?![a-z])"
)

_Triple = tuple[str, int, int]  # (char, original_start, original_end)


@dataclass(frozen=True)
class NormalizedText:
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        """Original [start, end) covering normalised [start, end). Requires start < end."""
        return self.starts[start], self.ends[end - 1]


def _char_pass(original: str) -> list[_Triple]:
    out: list[_Triple] = []
    for i, ch in enumerate(original):
        if unicodedata.category(ch) == "Cf":  # zero-width, soft hyphen, bidi marks, BOM
            continue
        folded = _FOLD.get(ch)
        if folded is None:
            folded = unicodedata.normalize("NFKC", ch).lower()
        for piece in folded:
            out.append((" " if piece.isspace() else piece, i, i + 1))
    return out


def _collapse_whitespace(items: list[_Triple]) -> list[_Triple]:
    out: list[_Triple] = []
    for ch, s, e in items:
        if ch == " " and out and out[-1][0] == " ":
            out[-1] = (" ", out[-1][1], e)
        else:
            out.append((ch, s, e))
    while out and out[0][0] == " ":
        out.pop(0)
    while out and out[-1][0] == " ":
        out.pop()
    return out


def _spoken_digits(items: list[_Triple]) -> list[_Triple]:
    text = "".join(ch for ch, _, _ in items)
    out: list[_Triple] = []
    cursor = 0
    for match in _SPOKEN_RUN.finditer(text):
        out.extend(items[cursor : match.start()])
        for word in re.finditer(rf"{_DIGIT_WORDS}", match.group()):
            a, b = match.start() + word.start(), match.start() + word.end()
            out.append((_WORD_TO_DIGIT[word.group()], items[a][1], items[b - 1][2]))
        cursor = match.end()
    out.extend(items[cursor:])
    return out


def normalize(original: str) -> NormalizedText:
    items = _spoken_digits(_collapse_whitespace(_char_pass(original)))
    return NormalizedText(
        text="".join(ch for ch, _, _ in items),
        starts=tuple(s for _, s, _ in items),
        ends=tuple(e for _, _, e in items),
    )

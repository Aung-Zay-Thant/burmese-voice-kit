"""Burmese + English script chunking and normalized CER comparison for Raj/Howard QA."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    paragraph_end: bool


# Punctuation & whitespace stripped during Howard/Raj round-trip QA checks
_STRIP_RE = re.compile(
    r"[\s\u200b\u200c\u200d\ufeff"
    r"\u104a\u104b"  # Burmese ၊ and ။
    r".,!?;:'\"`~@#$%^&*()_+\-=\[\]{}<>/\\|…–—‘’“”]+"
)

# Split sentences on Burmese ။ (U+104B) or English . ! ? followed by whitespace/end
_SENT_SPLIT_RE = re.compile(r"(?<=[။!?])\s*|(?<=\.)(?=\s+|$)")
# Secondary clause split on Burmese ၊ (U+104A), comma, semicolon, colon
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[၊,;:])\s*")


def _starts_syllable(text: str, i: int) -> bool:
    """True if text[i] is a Myanmar consonant opening a syllable, not a final (န်, င့်) or stacked one."""
    if not "\u1000" <= text[i] <= "\u1021" or text[i - 1] == "\u1039":
        return False
    following = text[i + 1 : i + 3]
    return not (following.startswith(("\u1039", "\u103a")) or following == "\u1037\u103a")


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Split an overlong span at spaces when possible without breaking Myanmar clusters."""
    words = text.split(" ")
    out: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            out.append(cur.strip())
            cur = w
    if cur:
        out.append(cur.strip())

    # If a single space-free Burmese run still exceeds max_chars, split safely before consonant bases
    final: list[str] = []
    for seg in out:
        if len(seg) <= max_chars:
            final.append(seg)
            continue
        start = 0
        while start < len(seg):
            end = min(len(seg), start + max_chars)
            if end < len(seg):
                # Walk back to the start of a Myanmar syllable
                cut = end
                while cut > start + max_chars // 2:
                    if _starts_syllable(seg, cut):
                        break
                    cut -= 1
                end = cut if cut > start + max_chars // 2 else end
            final.append(seg[start:end].strip())
            start = end
    return [s for s in final if s]


def split_script(text: str, max_chars: int = 150) -> list[TextChunk]:
    """
    Split Burmese + English text into natural TTS chunks <= max_chars.

    Preserves paragraph boundaries so audio stitching can insert slightly
    longer pauses between paragraphs than between sentences.
    """
    text = unicodedata.normalize("NFC", text).strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: list[TextChunk] = []

    for para in paragraphs:
        # Collapse single newlines inside a paragraph to spaces
        clean_para = re.sub(r"\s*\n\s*", " ", para).strip()
        raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean_para) if s.strip()]

        para_pieces: list[str] = []
        for sent in raw_sents:
            if len(sent) <= max_chars:
                para_pieces.append(sent)
                continue
            # Try clause-level split first
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c.strip()]
            buf = ""
            for clause in clauses:
                if len(clause) > max_chars:
                    if buf:
                        para_pieces.append(buf)
                        buf = ""
                    para_pieces.extend(_hard_split(clause, max_chars))
                elif not buf:
                    buf = clause
                elif len(buf) + 1 + len(clause) <= max_chars:
                    buf = f"{buf} {clause}"
                else:
                    para_pieces.append(buf)
                    buf = clause
            if buf:
                para_pieces.append(buf)

        # Merge tiny adjacent fragments inside the same paragraph if under max_chars
        merged: list[str] = []
        for piece in para_pieces:
            if merged and len(merged[-1]) < 30 and len(merged[-1]) + 1 + len(piece) <= max_chars:
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)

        for i, piece in enumerate(merged):
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=piece,
                    paragraph_end=(i == len(merged) - 1),
                )
            )

    return chunks


_MYANMAR_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")


_DIGIT_WORDS = ("သုည", "တစ်", "နှစ်", "သုံး", "လေး", "ငါး", "ခြောက်", "ခုနစ်", "ရှစ်", "ကိုး")
# (value, word, word when a smaller amount follows)
_UNITS = (
    (1_000_000, "သန်း", "သန်း"),
    (100_000, "သိန်း", "သိန်း"),
    (10_000, "သောင်း", "သောင်း"),
    (1_000, "ထောင်", "ထောင့်"),
    (100, "ရာ", "ရာ့"),
    (10, "ဆယ်", "ဆယ့်"),
)


def burmese_number(digits: str) -> str:
    """Spell a run of Western digits as spoken Burmese. Leading zeros mean a code or phone number."""
    if digits.startswith("0"):
        words = "".join(_DIGIT_WORDS[int(d)] for d in digits)
    else:
        words = _spell(int(digits))
    return unicodedata.normalize("NFC", words)


def _spell(n: int) -> str:
    for value, word, word_before_more in _UNITS:
        if n >= value:
            count, rest = divmod(n, value)
            prefix = "" if value == 10 and count == 1 else _spell(count)
            return prefix + (word_before_more + _spell(rest) if rest else word)
    return _DIGIT_WORDS[n]


_DIGIT = "[0-9၀-၉]"
_NUMBER_RE = re.compile(
    rf"(?P<phone>[0၀]{_DIGIT}+(?:[- ]{_DIGIT}+)*)"
    rf"|(?P<whole>{_DIGIT}{{1,3}}(?:,{_DIGIT}{{3}})+(?!{_DIGIT})|{_DIGIT}+)(?:\.(?P<fraction>{_DIGIT}+))?(?P<percent>%)?"
)
_BEFORE_ENGLISH_RE = re.compile(r"[\s-]*[A-Za-z]")
_AFTER_ENGLISH_RE = re.compile(r"[A-Za-z][\s-]*$")


def _spoken_number(m: re.Match[str]) -> str:
    if m["phone"]:
        groups = re.split("[- ]", m["phone"].translate(_MYANMAR_DIGITS))
        return " ".join("".join(_DIGIT_WORDS[int(d)] for d in group) for group in groups)
    words = burmese_number(m["whole"].translate(_MYANMAR_DIGITS).replace(",", ""))
    if m["fraction"]:
        words += "ဒသမ" + "".join(_DIGIT_WORDS[int(d)] for d in m["fraction"].translate(_MYANMAR_DIGITS))
    return words + ("ရာခိုင်နှုန်း" if m["percent"] else "")


def speak_numbers(text: str) -> str:
    """
    Spell numbers as Burmese words for synthesis, because Howard garbles digits.

    Western digits beside an English word ("iPhone 15") or in text with no Burmese are left alone.
    """
    has_burmese = re.search("[\u1000-\u103f]", text) is not None

    def replace(m: re.Match[str]) -> str:
        beside_english = _BEFORE_ENGLISH_RE.match(text, m.end()) or _AFTER_ENGLISH_RE.search(text[: m.start()])
        if re.search("[၀-၉]", m.group()) or (has_burmese and not beside_english):
            return _spoken_number(m)
        return m.group()

    return unicodedata.normalize("NFC", _NUMBER_RE.sub(replace, text))


def normalize_for_qa(text: str) -> str:
    """
    Reduce text to what is comparable between a script and a transcript of its audio: NFC, lowercase,
    no whitespace/punctuation, and numbers spelled out, since Raj may write either digits or words.
    """
    s = unicodedata.normalize("NFC", _NUMBER_RE.sub(_spoken_number, text)).lower()
    return _STRIP_RE.sub("", s)


def edit_distance(a: str, b: str) -> int:
    """Standard Levenshtein edit distance (O(min(len(a), len(b))) memory)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def normalized_cer(reference: str, hypothesis: str) -> tuple[int, int, float]:
    """Return (edit_distance, ref_len, cer) after NFC/lowercase/punctuation normalization."""
    ref_n = normalize_for_qa(reference)
    hyp_n = normalize_for_qa(hypothesis)
    dist = edit_distance(ref_n, hyp_n)
    denom = max(1, len(ref_n))
    return dist, len(ref_n), dist / denom

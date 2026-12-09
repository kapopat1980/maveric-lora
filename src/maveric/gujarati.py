"""Gujarati script utilities: akshara (orthographic syllable) segmentation,
Gujarati->Devanagari mapping D(t), and morphological suffix inventory.

All code-point facts follow the Unicode Standard blocks
Gujarati (U+0A80-U+0AFF) and Devanagari (U+0900-U+097F).
"""
from __future__ import annotations
import regex

GU_START, GU_END = 0x0A80, 0x0AFF
DEV_OFFSET = 0x180  # U+0A80 - U+0900

# Gujarati code points that are unassigned in Unicode, or whose Devanagari
# counterpart at the same offset is a different letter / unassigned.
# Policy: map to the Devanagari character with the same phonetic value where one
# exists; otherwise keep the Gujarati character unchanged (documented in Appendix C).
# Verified against Unicode 15.1 character names (audit/appendixC_mapping.csv):
# 82 of 91 assigned Gujarati code points have a same-named Devanagari
# counterpart at -0x180; CANDRA E/O differ only in the VOWEL/LETTER label and are
# mapped; the 7 below have a different character at the offset and are kept.
GU_EXCEPTIONS = {
    0x0AF1: None,    # GUJARATI RUPEE SIGN (offset -> DEVANAGARI SIGN HIGH SPACING DOT)
    0x0AFA: None, 0x0AFB: None, 0x0AFC: None,  # SUKUN, SHADDA, MADDAH (Arabic-script signs)
    0x0AFD: None, 0x0AFE: None, 0x0AFF: None,  # nukta-above variants
}

VIRAMA = "્"
NUKTA = "઼"
CONSONANTS = "[ક-હૹ]"
INDEP_VOWELS = "[અ-ઔૠૡ]"
MATRAS = "[ા-ૌૢૣ]"
MODIFIERS = "[ઁ-ઃ]"  # chandrabindu, anusvara, visarga
# Akshara: (C nukta? virama)* C nukta? (matra|virama)? modifier*  | V modifier*
AKSHARA = regex.compile(
    rf"(?:{CONSONANTS}{NUKTA}?{VIRAMA}‍?)*{CONSONANTS}{NUKTA}?(?:{MATRAS}|{VIRAMA})?{MODIFIERS}*"
    rf"|{INDEP_VOWELS}{MODIFIERS}*"
)


def to_devanagari(text: str) -> str:
    """D(t): map Gujarati code points to Devanagari by the 0x180 offset."""
    out = []
    for ch in text:
        cp = ord(ch)
        if GU_START <= cp <= GU_END:
            if cp in GU_EXCEPTIONS:
                tgt = GU_EXCEPTIONS[cp]
                out.append(ch if tgt is None else chr(tgt))
            else:
                tgt = cp - DEV_OFFSET
                # unassigned Gujarati slots never appear in valid text; keep as is
                out.append(chr(tgt))
        else:
            out.append(ch)
    return "".join(out)


def akshara_spans(text: str):
    """Return (start, end) character spans of multi-codepoint Gujarati aksharas."""
    return [(m.start(), m.end()) for m in AKSHARA.finditer(text) if m.end() - m.start() > 1]


def is_grapheme_safe(piece: str) -> bool:
    """A candidate is grapheme-safe if it does not start with a dependent sign
    (matra, virama, nukta, modifier) and does not end with a virama
    (which would detach a conjunct's second consonant)."""
    core = piece.lstrip("▁ ")
    if not core:
        return False
    if regex.match(rf"{MATRAS}|{VIRAMA}|{NUKTA}|{MODIFIERS}", core):
        return False
    if core.endswith(VIRAMA) or core.endswith(NUKTA):
        return False
    return True


# Inflectional / postpositional suffixes (Appendix B). Genitive set agrees
# with noun class; plural -ઓ; locative -માં; ablative/instrumental -થી;
# ergative/instrumental -એ; dative/accusative -ને; others are frequent clitics.
SUFFIXES = [
    "નો", "ની", "નું", "ના", "નાં", "માં", "થી", "એ", "ને", "ઓ", "ઓનો", "ઓની", "ઓનું", "ઓના",
    "ઓમાં", "ઓથી", "ઓને", "પર", "પણ", "માટે", "સાથે", "વડે", "તરફ", "સુધી", "ું", "ે", "ો", "ી",
    "વું", "વાનું", "વાની", "વાના", "તાં", "તો", "તી", "તું", "યો", "યા", "યું", "યાં", "શે", "શો", "શું",
    "ીશ", "ીએ", "ે છે",
]

"""Component B: grapheme-safe candidate generation.

1. Train a SentencePiece unigram model on Gujarati text (IndicCorp v2 gu / Sangraha gu).
2. Keep pieces that (i) contain at least one Gujarati letter, (ii) are grapheme-safe
   (never begin with a dependent sign, never end with virama/nukta, never split an
   akshara), (iii) are not already a single token of the base tokenizer.
"""
from __future__ import annotations
import math, os
from dataclasses import dataclass
import sentencepiece as spm
from .gujarati import AKSHARA, is_grapheme_safe

GU_LETTER = lambda ch: 0x0A85 <= ord(ch) <= 0x0AB9 or ch in "ૠૡૹ"


@dataclass
class Candidate:
    text: str            # surface form, word-initial marked with a leading space
    sp_logp: float       # unigram log-probability from the SentencePiece model
    aksharas: int        # length in aksharas


def train_unigram(corpus_path: str, out_prefix: str, vocab_size: int = 32000,
                  input_sentence_size: int = 5_000_000, seed: int = 13) -> str:
    """Train a Gujarati unigram LM tokenizer; returns path of the .model file."""
    if hasattr(spm, "set_random_generator_seed"):
        spm.set_random_generator_seed(seed)
    spm.SentencePieceTrainer.train(
        input=corpus_path, model_prefix=out_prefix, model_type="unigram",
        vocab_size=vocab_size, character_coverage=0.9999, byte_fallback=False,
        input_sentence_size=input_sentence_size, shuffle_input_sentence=True,
        split_digits=True, max_sentencepiece_length=16, normalization_rule_name="identity",
        num_threads=os.cpu_count() or 4)
    return out_prefix + ".model"


def akshara_len(s: str) -> int:
    n, i = 0, 0
    while i < len(s):
        m = AKSHARA.match(s, i)
        i = m.end() if m and m.end() > i else i + 1
        n += 1
    return n


def spans_whole_aksharas(s: str) -> bool:
    """True iff s is a concatenation of complete aksharas (and non-Gujarati chars)."""
    i = 0
    while i < len(s):
        m = AKSHARA.match(s, i)
        if m and m.end() > i:
            i = m.end()
        elif 0x0A80 <= ord(s[i]) <= 0x0AFF:
            return False  # a dependent sign not attached to a base
        else:
            i += 1
    return True


def generate_candidates(sp_model: str, base_single_tokens: set[str], grapheme_filter: bool = True) -> list[Candidate]:
    sp = spm.SentencePieceProcessor(model_file=sp_model)
    out = []
    for i in range(sp.get_piece_size()):
        if sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i):
            continue
        piece = sp.id_to_piece(i)
        text = piece.replace("▁", " ")
        core = text.strip()
        if not core or not any(GU_LETTER(c) for c in core):
            continue
        if grapheme_filter and (not is_grapheme_safe(core) or not spans_whole_aksharas(core)):
            continue
        if text in base_single_tokens:
            continue  # duplicate of an existing token
        out.append(Candidate(text=text, sp_logp=sp.get_score(i), aksharas=akshara_len(core)))
    return out

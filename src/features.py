"""Text preprocessing, tokenizer setup, and label scaling for LLM-Prop (paper §2.1 & Eq. 1-3).

Implements:
  - Stopword removal preserving digits, element symbols (In, As, Be, He...), and number words
  - Bond length replacement with [NUM] and bond angle replacement with [ANG]
  - Complete numerical removal ("w/o Numbers" strategy from paper Table 2)
  - [CLS] token prepending for sequence-level pooling
  - Pretrained T5 tokenizer or corpus-trained 32k Unigram tokenizer
  - Label scaling (z_norm, mm_norm, log_norm, none) and inverse transform
"""
import json
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import UnigramTrainer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

CLS_TOKEN = "[CLS]"
NUM_TOKEN = "[NUM]"
ANG_TOKEN = "[ANG]"
SPECIAL_TOKENS = [CLS_TOKEN, NUM_TOKEN, ANG_TOKEN]

# Standard English stopwords excluding number words (one..ten, zero) and crystal terminology.
# Stopword matching is lowercase-only (except explicit sentence starters below) so capitalized
# chemical symbols such as In, As, Be, He, At, No, I, Am are never stripped.
ENGLISH_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "cannot", "could", "couldn't", "did", "didn't",
    "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "either", "else",
    "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "however", "i", "if", "in", "into", "is", "isn't", "it", "its", "itself", "just",
    "least", "less", "many", "may", "me", "might", "more", "most", "must", "mustn't", "my",
    "myself", "neither", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shall",
    "shan't", "she", "should", "shouldn't", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "were", "weren't", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "won't", "would", "wouldn't", "you", "your", "yours", "yourself",
    "yourselves",
})
SENTENCE_STARTER_STOPWORDS = frozenset({"the", "there", "this", "that", "these", "those", "it", "its"})

BOND_LEN_RE = re.compile(r"\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?\s*Å")
BOND_ANG_RE = re.compile(
    r"\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?\s*(?:°|(?:degrees?|deg\.?)(?!\w))",
    flags=re.IGNORECASE,
)

STRATEGY_ALIASES = {
    "w_numbers": "no_stopwords",
    "wo_numbers": "no_stopwords_without_numbers",
    "w_num_ang": "no_stopwords_and_lengths_and_angles_replaced",
}


def canonical_strategy(strategy: str) -> str:
    return STRATEGY_ALIASES.get(strategy, strategy)


def remove_stopwords(text: str) -> str:
    kept = []
    for tok in text.split():
        bare = tok.strip(".,;:()[]{}")
        if bare in ENGLISH_STOPWORDS:
            continue
        if bare and bare[0].isupper() and bare.lower() in SENTENCE_STARTER_STOPWORDS:
            continue
        kept.append(tok)
    return " ".join(kept)


def replace_bond_lengths(text: str, repl: str = NUM_TOKEN) -> str:
    return BOND_LEN_RE.sub(repl, text)


def replace_bond_angles(text: str, repl: str = ANG_TOKEN) -> str:
    return BOND_ANG_RE.sub(repl, text)


def preprocess_text(
    text: str,
    strategy: str = "no_stopwords_without_numbers",
    prepend_cls: bool = True,
) -> str:
    """Apply paper §2.1 preprocessing to a crystal text description."""
    s = str(text).strip()
    strat = canonical_strategy(strategy)

    if strat == "none":
        pass
    elif strat == "no_stopwords":
        s = remove_stopwords(s)
    elif strat == "bond_lengths_replaced_with_num":
        s = replace_bond_lengths(s, NUM_TOKEN)
    elif strat == "bond_angles_replaced_with_ang":
        s = replace_bond_angles(s, ANG_TOKEN)
    elif strat == "no_stopwords_and_lengths_and_angles_replaced":
        s = replace_bond_lengths(s, NUM_TOKEN)
        s = replace_bond_angles(s, ANG_TOKEN)
        s = remove_stopwords(s)
    elif strat == "no_stopwords_without_numbers":
        s = replace_bond_lengths(s, "")
        s = replace_bond_angles(s, "")
        s = remove_stopwords(s)
    else:
        raise ValueError(f"Unknown preprocessing_strategy='{strategy}'")

    s = re.sub(r"\s+([.,;:])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    if prepend_cls and not s.startswith(CLS_TOKEN):
        s = f"{CLS_TOKEN} {s}".strip()
    return s


def build_tokenizer(
    mode: str = "pretrained",
    backbone: str = "t5-small",
    texts: list[str] | None = None,
    vocab_size: int = 32000,
):
    """Load pretrained T5 tokenizer or train a Unigram tokenizer on crystal descriptions."""
    if mode == "pretrained":
        tok = AutoTokenizer.from_pretrained(backbone)
        tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        return tok

    if mode == "train_unigram":
        if not texts:
            raise ValueError("texts must be non-empty when tokenizer_mode='train_unigram'")
        raw_tok = Tokenizer(Unigram())
        raw_tok.pre_tokenizer = Whitespace()
        trainer = UnigramTrainer(
            vocab_size=int(vocab_size),
            unk_token="<unk>",
            special_tokens=["<pad>", "</s>", "<unk>", *SPECIAL_TOKENS],
        )
        raw_tok.train_from_iterator(texts, trainer=trainer)
        return PreTrainedTokenizerFast(
            tokenizer_object=raw_tok,
            pad_token="<pad>",
            eos_token="</s>",
            unk_token="<unk>",
            additional_special_tokens=SPECIAL_TOKENS,
        )

    raise ValueError(f"Unknown tokenizer_mode='{mode}'. Expected pretrained | train_unigram.")


class LabelScaler:
    """Target scaling for regression tasks (paper Eq. 1-3: z_norm, mm_norm, log_norm, none)."""

    def __init__(
        self,
        strategy: str = "z_norm",
        mean: float = 0.0,
        std: float = 1.0,
        vmin: float = 0.0,
        vmax: float = 1.0,
    ):
        self.strategy = strategy
        self.mean = float(mean)
        self.std = float(std) if abs(std) > 1e-12 else 1.0
        self.vmin = float(vmin)
        self.vmax = float(vmax) if abs(vmax - vmin) > 1e-12 else float(vmin) + 1.0

    @classmethod
    def fit(cls, values, strategy: str = "z_norm") -> "LabelScaler":
        arr = np.asarray(values, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std())
        vmin = float(arr.min())
        vmax = float(arr.max())
        return cls(strategy=strategy, mean=mean, std=std, vmin=vmin, vmax=vmax)

    def transform(self, values) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.strategy == "z_norm":
            return (arr - self.mean) / self.std
        if self.strategy == "mm_norm":
            return (arr - self.vmin) / (self.vmax - self.vmin)
        if self.strategy == "log_norm":
            return np.log(np.clip(arr, a_min=-0.999999, a_max=None) + 1.0)
        if self.strategy == "none":
            return arr
        raise ValueError(f"Unknown label_norm='{self.strategy}'")

    def inverse_transform(self, values) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.strategy == "z_norm":
            return arr * self.std + self.mean
        if self.strategy == "mm_norm":
            return arr * (self.vmax - self.vmin) + self.vmin
        if self.strategy == "log_norm":
            return np.exp(np.clip(arr, a_min=-20.0, a_max=20.0)) - 1.0
        if self.strategy == "none":
            return arr
        raise ValueError(f"Unknown label_norm='{self.strategy}'")

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "mean": self.mean,
            "std": self.std,
            "vmin": self.vmin,
            "vmax": self.vmax,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "LabelScaler":
        d = json.loads(Path(path).read_text())
        return cls(**d)

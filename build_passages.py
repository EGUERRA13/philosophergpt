"""Build train.jsonl and val.jsonl from hand-prepared text files in data/raw/.

No downloading and no sources.csv: the only metadata the script needs is each
file's tradition and author tag, which live in the BOOKS table below.

Usage:
    python build_passages.py

Expected layout:
    data/raw/<the .txt files listed in BOOKS>   (prefaces, indexes, notes already removed)
Outputs:
    data/train.jsonl, data/val.jsonl

Validation split:
  - Books whose name is in VAL_BOOKS are held out entirely.
  - Every other book has its final VAL_FRACTION of passages (a contiguous
    block at the end) held out, so every author stays in training.
A book's name is its filename in snake_case, e.g. TheTwilightOfTheIdols.txt
-> the_twilight_of_the_idols.
"""
import json, math, pathlib, re, unicodedata
from collections import defaultdict

RAW = pathlib.Path("data/raw")
TRAIN_OUT = pathlib.Path("data/train.jsonl")
VAL_OUT = pathlib.Path("data/val.jsonl")
MIN_CHARS, MAX_CHARS = 40, 1000
VAL_FRACTION = 0.10

# Books where a leading "The Master said, '...'" style attribution is stripped from
# single-speaker passages (asked/replied/multi-speaker passages are left untouched).
STRIP_ATTRIBUTION_BOOKS = {"the_analects_of_confucius"}

# Books where every numbered verse/chapter ("1.", "2." ...) becomes its own passage,
# even if the file has no usable blank lines (short, saying-like texts such as the Tao Teh King).
SPLIT_ON_VERSES_BOOKS = {"the_tao_teh_king"}

# Whole books to hold out entirely (names are the snake_case filename stems).
VAL_BOOKS = {"the_twilight_of_the_idols"}

# filename: (tradition, author_tag). Use None where a tag does not apply.
# Translator / year are noted for your README's provenance section only.
BOOKS = {
    "ThoughtsOfMarcusAurelius.txt": ("stoic", "marcus_aurelius"),                                   # Long
    "ASelectionFromTheDiscoursesOfEpictetusWithTheEncheiridion.txt": ("stoic", "epictetus"),        # Long
    "MoralLettersToLucilius.txt": ("stoic", "seneca"),                                              # Gummere
    "TheAnalectsOfConfucius.txt": ("confucian", None),                                              # Legge
    "TheWorksOfMencius.txt": ("confucian", None),                                                   # Legge
    "TheTaoTehKing.txt": ("daoist", None),                                                          # Legge
    "ChuangTzu.txt": ("daoist", "zhuangzi"),                                                        # Giles
    "ThusSpakeZarathustra.txt": (None, "nietzsche"),                                                # Common
    "BeyondGoodAndEvil.txt": (None, "nietzsche"),                                                   # Zimmern
    "HumanAllTooHuman.txt": (None, "nietzsche"),
    "TheJoyfulWisdom.txt": (None, "nietzsche"),                                                     # Common
    "TheTwilightOfTheIdols.txt": (None, "nietzsche"),                                               # Ludovici
    "TheEssaysStudiesInPessimism.txt": (None, "schopenhauer"),                                      # Saunders
    "TheEssaysTheWisdomOfLife.txt": (None, "schopenhauer"),                                         # Saunders
}


def book_name(filename):
    stem = pathlib.Path(filename).stem
    return re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower()


def strip_gutenberg(text):
    """Safety net: removes Gutenberg header/footer if they were left in a file."""
    m = re.search(r"\*\*\* ?START OF.*?\*\*\*", text)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* ?END OF", text)
    if m:
        text = text[:m.start()]
    return text


# CJK symbols/punctuation, CJK ideographs (+ extension A, compatibility), fullwidth forms
CJK = re.compile("[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


ROMAN_LINE = re.compile(r"^\s*[IVXLC]+\.?\s*$")                      # a line that is just "VIII." / "II"
LETTER_LINE = re.compile(r"^\s*Letter\s+[IVXLC]+\.?\s*$")             # Seneca: "Letter VIII"
STRUCT_PREFIX = re.compile(r"^\s*(?:CHAP(?:TER)?\.?|BOOK|PART)\s+[IVXLC\d]+\.?\s*")  # "CHAP. II. 1. text"
FOOT_REF = re.compile(r"(?<=[a-z][,;:.!?])\d{1,3}(?=\s)")             # "evolved,4 that" -> "evolved, that"


def strip_heading_lines(text):
    """Turn heading lines into paragraph breaks (so passages never absorb them)."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        letters = [c for c in s if c.isalpha()]
        all_caps = len(letters) >= 3 and all(c.isupper() for c in letters) and len(s) <= 120
        if all_caps or ROMAN_LINE.match(line) or LETTER_LINE.match(line):
            out.append("")  # the heading line becomes a blank line
            continue
        m = STRUCT_PREFIX.match(line)
        if m:
            out.append("")  # "CHAP. II. 1. text" starts a new passage
            line = line[m.end():]
        out.append(line)
    return "\n".join(out)


def normalize(text):
    text = text.replace("\r\n", "\n")
    for a, b in {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                 "\u2014": " - ", "\u2013": "-", "\u2026": "..."}.items():
        text = text.replace(a, b)
    text = re.sub(r"\[\d+\]", "", text)  # numeric footnote markers like [12]
    text = re.sub(r"\[Footnote[^\]]{0,3000}\]|\{Footnote[^}]{0,3000}\}", "", text)  # [Footnote ...] and {Footnote ...}
    text = re.sub(r"(?m)^\s*\d+\s*\(return\)\s*$", "", text)  # "3 (return)" back-links
    text = CJK.sub("", text)  # Chinese characters and CJK / fullwidth punctuation
    text = "".join(c for c in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(c))  # Tzŭ -> Tzu, Ch'üeh -> Ch'ueh
    text = re.sub("[\u200b\u200c\u200d\u2060\ufeff\u00ad]", "", text)  # zero-width / soft-hyphen characters
    text = FOOT_REF.sub("", text)  # footnote numbers glued to punctuation
    text = re.sub(r"[ \t]+", " ", text)
    return strip_heading_lines(text)


LEADING_NUM = re.compile(r"^(?:(?:Ch\.|CHAP(?:TER)?\.)\s*)?(?:\d+|[IVXLC]+)\.\s*(?:\d+\.\s*)?")
CAPS_TITLE_DASH = re.compile(r"^[A-Z][A-Z0-9 .,;:'()\-]{5,}?\s-\s+")   # "OF PROGRESS. - text"
NUM_TITLE_DASH = re.compile(r"^\d+\s+[^.!?]{2,150}?[.?!]\s+-\s+")        # "2 The Title. - text"
TERMINAL_CHARS = ".!?'\")]:;"  # a passage normally ends with one of these
INLINE_VERSE = re.compile(r"(?<=[.?!'\"])\s+\d{1,3}\.\s+(?=['\"A-Za-z(\[])")  # "...?' 2. 'Is it..."


def chunk(p):
    """Split an overlong paragraph into roughly equal pieces of at most MAX_CHARS,
    cutting only at sentence ends."""
    if len(p) <= MAX_CHARS:
        return [p]
    n = math.ceil(len(p) / MAX_CHARS)
    target = len(p) / n
    chunks, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", p):
        joined = f"{cur} {s}".strip()
        if cur and (len(joined) > MAX_CHARS or abs(len(joined) - target) > abs(len(cur) - target)):
            chunks.append(cur)
            cur = s
        else:
            cur = joined
    if cur:
        chunks.append(cur)
    return chunks


ATTRIBUTION = re.compile(
    r"^[A-Z][\w'.\-]*(?:\s+[\w'.\-]+){0,5}?\s+(?:said|observed|remarked|says)\s*,\s*(['\"])")
NOT_A_STATEMENT = re.compile(r"\b(?:asked|replied|answered|inquired|enquired|saying)\b")
INNER_SPEECH = re.compile(r"\b(?:said|asked|replied|answered|inquired|enquired|saying|observed|remarked)\b\s*,")


def strip_attribution(p):
    """'The Master said, 'X.'' -> 'X.' for single-speaker statements only."""
    m = ATTRIBUTION.match(p)
    if not m or NOT_A_STATEMENT.search(p[:m.start(1)]):
        return p
    rest = p[m.end():]
    if INNER_SPEECH.search(rest):
        return p  # several speakers: leave the passage as written
    if rest[-1:] in ("'", '"'):
        rest = rest[:-1]  # closing quote of the outer speech
    rest = re.sub(r"(?<=[.?!])['\"]\s+['\"](?=[A-Z])", " ", rest)  # "...?' 'Is he" -> "...? Is he"
    rest = re.sub(r"(?<=[.?!])\s+['\"](?=[A-Z])", " ", rest)         # "...? 'Is it" -> "...? Is it"
    return rest.strip()


def split_passages(text, strip_attr=False, split_verses=False):
    if split_verses:
        # every numbered line, and every number that follows a sentence end, starts a passage
        text = re.sub(r"(?m)^(?=[ \t]*\d{1,3}\.\s)", "\n\n", text)
        text = re.sub(r"(?<=[.?!])[ \t]+(?=\d{1,3}\.\s)", "\n\n", text)
    # Numbered sections ("12." on its own line) if the book uses them, else paragraphs.
    if not split_verses and len(re.findall(r"(?m)^\s*\d+\.\s*$", text)) > 20:
        parts = re.split(r"(?m)^\s*\d+\.\s*$", text)
    else:
        parts = re.split(r"\n\s*\n", text)
    for p in parts:
        p = re.sub(r"\s*\n\s*", " ", p).strip()
        p = CAPS_TITLE_DASH.sub("", p, count=1)   # leading ALL-CAPS title before an em dash
        p = NUM_TITLE_DASH.sub("", p, count=1)    # leading "2 Title. -" before the text
        p = LEADING_NUM.sub("", p)  # "12. Text..." / "VIII. Text..." / "Ch. 1. 1. Text..." -> "Text..."
        p = INLINE_VERSE.sub(" ", p)              # verse numbers inside a passage
        if strip_attr:
            p = strip_attribution(p)
        if p.isupper():
            continue  # headings like "CHAPTER II"
        if (p.startswith("[") and p.endswith("]")) or (p.startswith("{") and p.endswith("}")):
            continue  # whole-paragraph bracketed notes
        if len(p) < 100 and p[-1:] not in TERMINAL_CHARS:
            continue  # short line with no sentence ending: a title, not a passage
        for c in chunk(p):
            if MIN_CHARS <= len(c) <= MAX_CHARS:
                yield c


def main():
    TRAIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    missing = [f for f in BOOKS if not (RAW / f).exists()]
    for f in missing:
        print(f"WARNING: {RAW / f} not found, skipping")
    extra = sorted(p.name for p in RAW.glob("*.txt") if p.name not in BOOKS)
    for f in extra:
        print(f"WARNING: {f} is in {RAW}/ but not listed in BOOKS, ignoring")

    chars = defaultdict(int)  # (split, label) -> characters
    counts = {"train": 0, "val": 0}
    with open(TRAIN_OUT, "w", encoding="utf-8") as train_f, \
         open(VAL_OUT, "w", encoding="utf-8") as val_f:
        outs = {"train": train_f, "val": val_f}
        for filename, (tradition, author) in BOOKS.items():
            path = RAW / filename
            if not path.exists():
                continue
            text = normalize(strip_gutenberg(path.read_text(encoding="utf-8-sig", errors="replace")))
            book = book_name(filename)
            passages = list(split_passages(text, strip_attr=book in STRIP_ATTRIBUTION_BOOKS,
                                           split_verses=book in SPLIT_ON_VERSES_BOOKS))
            if passages and len(passages) < 1.3 * len(text) / MAX_CHARS:
                print(f"  WARNING: {book} has only {len(passages)} passages for {len(text):,} characters; "
                      "paragraph breaks may be missing from the file")
            n_val = len(passages) if book in VAL_BOOKS else (
                math.ceil(len(passages) * VAL_FRACTION) if passages else 0)
            cutoff = len(passages) - n_val
            for i, p in enumerate(passages):
                split = "val" if i >= cutoff else "train"
                rec = {"tradition": tradition, "author": author,
                       "book": book, "split": split, "text": p}
                outs[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
                chars[(split, author or tradition or book)] += len(p)
                counts[split] += 1
            print(f"{book}: {len(passages) - n_val} train / {n_val} val")
    odd = defaultdict(int)
    for path in (TRAIN_OUT, VAL_OUT):
        for line in open(path, encoding="utf-8"):
            for ch in json.loads(line)["text"]:
                if ord(ch) > 126:
                    odd[ch] += 1
    if odd:
        top = sorted(odd.items(), key=lambda kv: -kv[1])[:20]
        print("\nnon-ASCII characters in output (check for leftovers):",
              " ".join(f"{c!r}x{n}" for c, n in top))
    print(f"\ntotal: {counts['train']} train, {counts['val']} val passages")
    print("characters per tag (check every tag appears in both splits):")
    for label in sorted({l for _, l in chars}):
        print(f"  {label:20s} train={chars[('train', label)]:>9,}  val={chars[('val', label)]:>9,}")


if __name__ == "__main__":
    main()
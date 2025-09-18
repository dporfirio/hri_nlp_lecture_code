"""
pos_and_syntax.py

Accepts a sentence and outputs:
(a) POS tags
(b) A simple constituency syntax tree (chunk tree) using NLTK's RegexpParser.

Usage:
  python pos_and_syntax.py "The friendly robot quickly delivered the package to the nurse."
"""

import sys
import nltk
from nltk import word_tokenize, pos_tag
from nltk.tree import Tree
from nltk.chunk import RegexpParser

# --- Ensure NLTK data is available ---
def ensure_nltk_data():
    try:
        word_tokenize("test")  # will raise if 'punkt' missing
    except LookupError:
        nltk.download("punkt")
    # Newer NLTK versions use 'averaged_perceptron_tagger_eng'
    try:
        pos_tag(["test"])
    except LookupError:
        try:
            nltk.download("averaged_perceptron_tagger_eng")
        except:
            nltk.download("averaged_perceptron_tagger")

ensure_nltk_data()

# --- Simple chunk grammar for a readable “syntax tree” ---
# You can tweak these rules to be more/less permissive.
CHUNK_GRAMMAR = r"""
  NP:     {<DT|PRP\$>?<JJ.*>*<NN.*>+}           # Noun Phrase
  PP:     {<IN><NP>}                             # Prepositional Phrase
  VP:     {<MD>?<VB.*><RB.*>*<NP|PP|CLAUSE>*}    # Verb Phrase (very simple)
  CLAUSE: {<NP><VP>}                              # Clause
"""

chunk_parser = RegexpParser(CHUNK_GRAMMAR)

def analyze_sentence(sentence: str):
    # Tokenize and POS-tag
    tokens = word_tokenize(sentence)
    tags = pos_tag(tokens)

    # Chunk into a simple constituency tree
    tree: Tree = chunk_parser.parse(tags)

    return tags, tree

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pos_and_syntax.py \"Your sentence here\"")
        sys.exit(1)

    sent = sys.argv[1]
    tags, tree = analyze_sentence(sent)

    print("\n--- POS Key ---")
    print("""
    1.	CC	Coordinating conjunction
    2.	CD	Cardinal number
    3.	DT	Determiner
    4.	EX	Existential there
    5.	FW	Foreign word
    6.	IN	Preposition or subordinating conjunction
    7.	JJ	Adjective
    8.	JJR	Adjective, comparative
    9.	JJS	Adjective, superlative
    10.	LS	List item marker
    11.	MD	Modal
    12.	NN	Noun, singular or mass
    13.	NNS	Noun, plural
    14.	NNP	Proper noun, singular
    15.	NNPS	Proper noun, plural
    16.	PDT	Predeterminer
    17.	POS	Possessive ending
    18.	PRP	Personal pronoun
    19.	PRP$	Possessive pronoun
    20.	RB	Adverb
    21.	RBR	Adverb, comparative
    22.	RBS	Adverb, superlative
    23.	RP	Particle
    24.	SYM	Symbol
    25.	TO	to
    26.	UH	Interjection
    27.	VB	Verb, base form
    28.	VBD	Verb, past tense
    29.	VBG	Verb, gerund or present participle
    30.	VBN	Verb, past participle
    31.	VBP	Verb, non-3rd person singular present
    32.	VBZ	Verb, 3rd person singular present
    33.	WDT	Wh-determiner
    34.	WP	Wh-pronoun
    35.	WP$	Possessive wh-pronoun
    36.	WRB	Wh-adverb
          
    NP: Noun Phrase
    VP: Verb Phrase
    PP: Prepositional Phrase
    S: Simple declarative clause 
    """)

    print("\n--- POS Tags ---")
    print(tags)

    print("\n--- Syntax Tree (pretty print) ---")
    tree.pretty_print()

    # If you want a GUI tree viewer, uncomment:
    # tree.draw()

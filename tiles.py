# Tile vocabulary, using merge option B with 8 classes

# Maps each raw VGLC tile to its merged tile
MERGE = {
    "-": "-",  # empty
    "E": "-",  # enemy becomes empty since the checker ignores enemies
    "o": "-",  # coin becomes empty
    "X": "X",  # ground
    "B": "X",  # cannon top becomes ground
    "b": "X",  # cannon bottom becomes ground
    "S": "S",  # brick
    "?": "?",  # question block with a powerup
    "Q": "?",  # question block with a coin
    "<": "<",  # pipe top left
    ">": ">",  # pipe top right
    "[": "[",  # pipe body left
    "]": "]",  # pipe body right
}

# Merged classes. The position in the list is the class id.
CLASSES = ["-", "X", "S", "?", "<", ">", "[", "]"]
NUM_CLASSES = len(CLASSES)

CHAR_TO_ID = {ch: i for i, ch in enumerate(CLASSES)}
ID_TO_CHAR = {i: ch for i, ch in enumerate(CLASSES)}

EMPTY = CHAR_TO_ID["-"]

# Tiles Mario can stand on, which is everything except empty
SOLID_IDS = {CHAR_TO_ID[c] for c in ["X", "S", "?", "<", ">", "[", "]"]}

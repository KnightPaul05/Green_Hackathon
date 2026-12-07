"""Detection grossiere de la langue d'un texte par comptage de mots outils.

Suffisant pour estimer une accuracy par langue, pas pour une etiquette fiable.
Les langues du challenge : anglais, allemand, espagnol, francais, italien, neerlandais.
"""

import re

MOTS_OUTILS = {
    "anglais": {"the", "and", "you", "what", "how", "with", "for", "is", "are", "can", "this", "that", "my", "your"},
    "francais": {"le", "la", "les", "des", "est", "une", "pour", "et", "vous", "je", "pas", "dans"},
    "espagnol": {"el", "los", "las", "una", "para", "que", "por", "como", "del", "es", "se", "mi"},
    "italien": {"il", "gli", "della", "che", "per", "una", "non", "sono", "come", "di", "mi", "ho"},
    "allemand": {"der", "die", "das", "und", "ist", "nicht", "ein", "sie", "mit", "ich", "zu", "wie"},
    "neerlandais": {"de", "het", "een", "en", "van", "ik", "niet", "je", "dat", "zijn", "wat", "voor"},
}

# Textes sans mot outil reconnu (code, textes tres courts) : classes avec l'anglais
LANGUES_ANGLAIS = {"anglais", "inconnue"}

# Proportion de textes non anglais annoncee pour le test (slides d'ouverture)
PART_NON_ANGLAIS_TEST = 0.30


def langue_probable(texte):
    mots = set(re.findall(r"\w+", texte.lower()))
    scores = {langue: len(mots & outils) for langue, outils in MOTS_OUTILS.items()}
    meilleure = max(scores, key=scores.get)
    return meilleure if scores[meilleure] > 0 else "inconnue"


def est_anglais(texte):
    return langue_probable(texte) in LANGUES_ANGLAIS

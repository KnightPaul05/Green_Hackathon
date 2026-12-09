"""Detection grossiere de la langue d'un texte.

- Ecritures non latines (v2) : reconnues par plages Unicode (chinois, japonais, coreen,
  thai, arabe, hindi). Le japonais se distingue du chinois par ses kanas.
- Langues latines : comptage de mots outils (anglais, allemand, espagnol, francais,
  italien, neerlandais).
Suffisant pour estimer une accuracy par langue, pas pour une etiquette fiable.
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

# Plages Unicode des ecritures non latines de v2
ECRITURES = {
    "japonais": re.compile(r"[぀-ヿ]"),  # hiragana et katakana
    "coreen": re.compile(r"[가-힯ᄀ-ᇿ]"),
    "thai": re.compile(r"[฀-๿]"),
    "arabe": re.compile(r"[؀-ۿݐ-ݿ]"),
    "hindi": re.compile(r"[ऀ-ॿ]"),
    "chinois": re.compile(r"[一-鿿㐀-䶿]"),  # teste apres le japonais (kanjis communs)
}
SEUIL_ECRITURE = 0.2  # part minimale de caracteres de l'ecriture parmi les lettres

LANGUES_V1 = ["anglais", "francais", "espagnol", "italien", "allemand", "neerlandais"]
LANGUES_V2 = LANGUES_V1 + ["chinois", "japonais", "coreen", "thai", "arabe", "hindi"]

# Textes sans mot outil reconnu (code, textes tres courts) : classes avec l'anglais
LANGUES_ANGLAIS = {"anglais", "inconnue"}

# Proportion de textes non anglais annoncee pour le test v1 (slides d'ouverture)
PART_NON_ANGLAIS_TEST = 0.30
# Test v2 : 40 % d'anglais, 60 % reparti a egalite entre les 11 autres langues
PART_ANGLAIS_TEST_V2 = 0.40


def langue_probable(texte):
    lettres = sum(caractere.isalpha() for caractere in texte) or 1
    for langue, motif in ECRITURES.items():
        if len(motif.findall(texte)) / lettres >= SEUIL_ECRITURE:
            return langue
    mots = set(re.findall(r"\w+", texte.lower()))
    scores = {langue: len(mots & outils) for langue, outils in MOTS_OUTILS.items()}
    meilleure = max(scores, key=scores.get)
    return meilleure if scores[meilleure] > 0 else "inconnue"


def est_anglais(texte):
    return langue_probable(texte) in LANGUES_ANGLAIS


def estimation_test_v2(correct, langues):
    """Accuracy attendue sur le test v2 : 40 % anglais + 60 % moyenne egale des 11 autres langues.

    correct : tableau de booleens ; langues : langue de chaque texte (meme ordre).
    Les langues absentes de la validation sont ignorees dans la moyenne.
    Renvoie (estimation, dictionnaire langue -> (accuracy, effectif)).
    """
    par_langue = {}
    for langue in LANGUES_V2:
        cible = {"anglais", "inconnue"} if langue == "anglais" else {langue}
        indices = [i for i, l in enumerate(langues) if l in cible]
        if indices:
            par_langue[langue] = (sum(bool(correct[i]) for i in indices) / len(indices), len(indices))
    autres = [acc for langue, (acc, _) in par_langue.items() if langue != "anglais"]
    acc_anglais = par_langue.get("anglais", (0.0, 0))[0]
    moyenne_autres = sum(autres) / len(autres) if autres else acc_anglais
    return PART_ANGLAIS_TEST_V2 * acc_anglais + (1 - PART_ANGLAIS_TEST_V2) * moyenne_autres, par_langue

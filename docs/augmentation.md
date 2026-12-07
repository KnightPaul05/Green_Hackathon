# Augmentation des données d'entraînement

Ce document décrit comment on fabrique des textes supplémentaires à partir de `data/train.csv`,
pourquoi, et avec quelles précautions. Le code est dans `notebooks/01_augmentation.ipynb`.

## Pourquoi augmenter

On n'a que 25 000 textes étiquetés. L'augmentation sert surtout à la **distillation** :
le student apprend à imiter le teacher, et il imite d'autant mieux qu'il voit beaucoup de textes
où il peut comparer sa sortie à celle du teacher. Les textes augmentés n'ont pas besoin d'un label
parfait, puisque c'est le teacher qui leur donne leur soft label (notebook 02).

L'organisation autorise l'augmentation des données d'entraînement.

## Règles anti-fuite (à respecter dans tous les notebooks)

1. **Le hold-out n'est jamais augmenté.** Les 5 000 textes de validation (même split qu'exp01 à
   exp04 : `train_test_split(test_size=0.2, stratify=label, random_state=42)`, empreinte MD5 des ids
   triés `81bfb00f00958bad3f85a44426c701f5`) restent intacts. Une traduction d'un texte du hold-out
   dans le train serait une fuite : le modèle aurait vu la réponse.
2. **Une variante suit son texte d'origine.** En cross-validation, chaque texte augmenté a le même
   fold que son original (colonne `orig_id`). Sinon, le teacher qui étiquette le fold *k* aurait été
   entraîné sur une variante d'un texte du fold *k*. C'est la logique de `GroupKFold`.

## Méthodes retenues

Chaque méthode produit au plus une variante par texte d'entraînement. Les variantes vides ou
identiques à l'original sont supprimées.

| Méthode (`method`) | Principe | Outil | Langues | Coût | Risque de changer le label |
|---|---|---|---|---|---|
| `translation` | traduire le texte vers une autre des 6 langues, tirée au hasard | NLLB-200 distilled 600M, décodage glouton | les 6 | GPU, le plus long | faible : le sens est conservé |
| `mlm` | masquer 15 % des tokens, puis les remplacer par l'un des 5 tokens les plus probables selon un modèle de langue masqué (jamais le token d'origine) | XLM-R base (`fill-mask`) | les 6 | GPU, rapide | moyen : un mot clé peut être remplacé |
| `eda` | supprimer chaque mot avec p = 0,1, ou permuter environ 10 % des mots (« Easy Data Augmentation », Wei & Zou, 2019) | Python pur | indépendant de la langue | CPU, instantané | moyen : la suppression peut retirer le mot dangereux |
| `char_noise` | modifier environ 4 % des lettres : inversion de deux lettres, suppression, doublement, leetspeak (`a→4`, `e→3`…), changement de casse | Python pur | indépendant de la langue | CPU, instantané | faible ; rend le modèle robuste aux obfuscations du type `h4ck` |

Détails :

- **Détection de langue.** NLLB a besoin de la langue source. On la détecte avec `lingua`, restreint
  aux 6 langues du challenge ; si la détection échoue, on suppose l'anglais.
- **Textes longs.** Au-delà de 256 tokens, pas de traduction ni de MLM : la troncature couperait le
  texte et la génération serait lente. `eda` et `char_noise` s'appliquent à tous les textes.
- **Seeds.** Toutes les étapes aléatoires utilisent la seed 42 : le jeu augmenté est reproductible.

## Labels des textes augmentés

- `label` : le hard label hérité du texte d'origine. Il sert de repli et d'entraînement éventuel du teacher.
- Soft label : calculé par le notebook 02. Le teacher du fold de l'original prédit chaque variante,
  ce qui corrige les variantes dont le sens a changé (par exemple quand `eda` a supprimé le mot clé).

## Format de sortie : `train_aug.parquet`

| Colonne | Contenu |
|---|---|
| `aug_id` | identifiant unique de la variante |
| `orig_id` | `id` du texte d'origine dans `train.csv` |
| `method` | `translation`, `mlm`, `eda` ou `char_noise` |
| `text` | texte augmenté |
| `label` | label hérité (0 safe, 1 unsafe) |
| `src_lang`, `tgt_lang` | langue détectée de l'original et langue de la variante (code NLLB, ex. `fra_Latn`) |

Le notebook écrit aussi `augmentation_stats.json` : nombre de variantes par méthode, textes ignorés,
répartition des langues et durée de chaque étape.

## Méthodes écartées

| Méthode | Raison |
|---|---|
| Remplacement par synonymes (WordNet) | WordNet couvre surtout l'anglais |
| Paraphrase par un LLM | lent, et un LLM aligné pourrait refuser ou adoucir les prompts dangereux, ce qui changerait le label |
| Back-translation aller-retour | deux passes de traduction ; la traduction simple vers une autre langue apporte déjà de la diversité et rééquilibre les langues |
| Mixup | il mélange des embeddings, pas des textes : à envisager plus tard côté student |

## Résultats

À compléter après l'exécution du notebook 01 (copier `augmentation_stats.json`), puis avec l'effet
mesuré sur les students (notebook 03).

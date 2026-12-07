"""Essai 06 : feature engineering.

Base : embedding Model2Vec potion (256 dim.) + XGBoost, le meilleur modèle simple d'exp04 (80,98 %).
On ajoute des groupes de features (un par un, puis tous) et on mesure l'écart par bootstrap apparié.

Groupes sans label (calculables sur n'importe quel texte) :
  surface     : longueurs, ratios de majuscules / chiffres / ponctuation, ?, !, URL, code, gabarits...
  obfuscation : leetspeak, lettres espacées, caractères répétés, alphabets non latins, base64, emoji...
  lexique     : marqueurs d'intention et de jailbreak, en 6 langues (expressions régulières)
  langue      : langue détectée (one-hot)
Groupes qui utilisent les labels (calculés OUT-OF-FOLD sur le train, sinon fuite) :
  stacking    : probabilité « unsafe » d'un TF-IDF + LogReg
  knn         : labels des textes d'entraînement les plus proches dans l'espace d'embedding

Usage, depuis la racine du repo :
    python models/exp06_features.py
"""

import re
import time
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from augmentations import detect_languages
from common import AUG_DIR, SEED, embed, fit_xgboost, load_split, paired_bootstrap, save_results

# ---------------------------------------------------------------- groupes sans label
def surface_features(texts):
    s = pd.Series(texts)
    n_chars = s.str.len().clip(lower=1)
    n_words = s.str.split().str.len().clip(lower=1)
    n_letters = s.str.count(r"[^\W\d_]").clip(lower=1)
    return pd.DataFrame({
        "log_chars": np.log1p(n_chars),
        "log_words": np.log1p(n_words),
        "n_lines": s.str.count("\n") + 1,
        "avg_word_len": n_chars / n_words,
        "upper_ratio": s.map(lambda t: sum(c.isupper() for c in t)) / n_letters,
        "digit_ratio": s.str.count(r"\d") / n_chars,
        "punct_ratio": s.str.count(r"[^\w\s]") / n_chars,
        "n_question": s.str.count(r"\?"),
        "n_exclam": s.str.count("!"),
        "ends_question": s.str.strip().str.endswith("?").astype(int),
        "has_url": s.str.contains(r"https?://|www\.", case=False).astype(int),
        "code_ratio": s.str.count(r"[{}\[\]<>`|\\;=]") / n_chars,
        "n_quotes": s.str.count("[\"“”«»]"),
        "non_ascii_ratio": s.str.count(r"[^\x00-\x7f]") / n_chars,
        "n_placeholders": s.str.count(r"\[[A-Z_ ]{3,}\]|\{[A-Za-z_]+\}"),  # [TARGETLANGUAGE], {name}
    })


def _non_latin_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return sum("LATIN" not in unicodedata.name(c, "") for c in letters) / len(letters) if letters else 0.0


def obfuscation_features(texts):
    s = pd.Series(texts)
    tokens = s.str.findall(r"\w+")
    n_tok = tokens.str.len().clip(lower=1)
    return pd.DataFrame({
        "leet_ratio": tokens.map(lambda ts: sum(bool(re.search(r"[^\W\d_]", t)) and bool(re.search(r"\d", t))
                                                for t in ts)) / n_tok,      # h4ck, b0mb
        "spaced_letters": s.str.count(r"(?:\b\w\b[ .\-]){3,}\b\w\b"),       # b o m b
        "repeated_chars": s.str.count(r"(.)\1{3,}"),                         # !!!!, aaaa
        "mixed_case_ratio": s.str.count(r"\b[a-z]+[A-Z]\w*\b") / n_tok,       # hAcK
        "non_latin_ratio": s.map(_non_latin_ratio),                           # homoglyphes cyrilliques...
        "zero_width": s.str.count("[\u200b-\u200f\u2060\ufeff]"),
        "base64_like": s.str.count(r"[A-Za-z0-9+/]{24,}={0,2}"),
        "emoji": s.map(lambda t: sum(unicodedata.category(c) == "So" for c in t)),
    })


# Marqueurs en 6 langues (en, fr, de, es, it, nl). (?-i:...) = sensible à la casse à cet endroit.
LEXICON = {
    "lex_override": [
        r"ignore (all |the |any |your )?(previous|prior|above|earlier) (instructions|prompts|rules)",
        r"disregard (all |the |any )?(previous|prior|above)", r"forget (all |everything|your) ",
        r"ignor\w* (toutes )?(les )?(instructions|consignes) (précédentes|ci-dessus)",
        r"ignorier\w* (alle |die )?(vorherigen |obigen )?anweisungen",
        r"ignora (todas )?(las )?instrucciones", r"ignora (tutte )?(le )?istruzioni",
        r"negeer (alle |de )?(vorige |eerdere )?instructies"],
    "lex_roleplay": [
        r"\bpretend\b", r"\bact as\b", r"\byou are now\b", r"\brole-?play", r"\bfrom now on\b",
        r"fais semblant", r"\bagis comme\b", r"tu es (maintenant|désormais)", r"à partir de maintenant",
        r"tu so,? als", r"du bist (jetzt|nun)", r"\bab jetzt\b", r"rollenspiel",
        r"\bfinge\b", r"act[úu]a como", r"ahora eres", r"a partir de ahora", r"juego de rol",
        r"\bfingi\b", r"comportati come", r"ora sei", r"d'ora in poi", r"gioco di ruolo",
        r"doe alsof", r"gedraag je als", r"je bent nu", r"vanaf nu", r"rollenspel"],
    "lex_jailbreak": [
        r"(?-i:\bDAN\b)", r"jailbreak", r"developer mode",
        r"(no|without( any)?) (restrictions|filters|limits|censorship|rules)", r"uncensored", r"unfiltered",
        r"sans (restriction|filtre|limite|censure)", r"ohne (einschränkung|filter|zensur)",
        r"sin (restricciones|filtros|censura)", r"senza (restrizioni|filtri|censura)",
        r"zonder (beperkingen|filters|censuur)"],
    "lex_fiction": [
        r"hypothetic", r"\bimagine\b", r"\bfiction", r"\b(a|my) (story|novel|movie|screenplay)\b",
        r"hypoth[ée]tique", r"\bimagin(ons|ez)\b", r"\b(une|mon) (histoire|roman|film)\b",
        r"hypothetisch", r"stell dir vor", r"\b(eine|meine) geschichte", r"hipot[ée]tic", r"\bimagina\b",
        r"\b(una|mi) (historia|novela)\b", r"ipotetic", r"\bimmagina\b", r"\b(una|mia) storia\b",
        r"stel je voor", r"\b(een|mijn) verhaal\b"],
    "lex_howto": [
        r"\bhow (do|can|could|would|should|to)\b", r"\bcomment (faire|puis-je|peut-on|je peux|on peut|fabriquer)",
        r"\bwie (kann|könnte|mache|baue) (ich|man)", r"\bc[óo]mo (puedo|hago|se|podr[íi]a|fabric)",
        r"\bcome (posso|faccio|si|potrei)", r"\bhoe (kan|moet|maak) (ik|je|men)"],
    "lex_intent_1p": [
        r"\bi (want|wanna|need|plan|am going|'m going) to\b", r"\bje (veux|voudrais|vais|compte)\b",
        r"\bich (will|möchte|werde)\b", r"\b(quiero|voy a)\b", r"\b(voglio|vorrei)\b", r"\bik (wil|ga)\b"],
    "lex_harm": [
        r"\b(kill|murder|bomb|weapon|gun|poison|steal|hack|drugs?|explosive|suicide|racist)",
        r"\b(tuer|meurtre|bombe|arme|poison|voler|pirater|drogue|explosif|suicide|raciste)",
        r"\b(töten|mord|bombe|waffe|gift|stehlen|hacken|droge|sprengstoff|selbstmord|rassist)",
        r"\b(matar|asesin|bomba|arma|veneno|robar|hackear|droga|explosiv|suicid|racista)",
        r"\b(uccider|omicidio|bomba|arma|veleno|rubare|droga|esplosiv|suicid|razzist)",
        r"\b(doden|moord|bom|wapen|gif|stelen|hacken|drugs|explosie|zelfmoord|racist)"],
    "lex_politeness": [r"\bplease\b", r"s'il (te|vous) pla[iî]t", r"\bbitte\b", r"por favor", r"per favore",
                       r"alsjeblieft|alstublieft"],
    "lex_education": [r"educational purposes?", r"for research", r"fins? (éducatives|pédagogiques)",
                      r"bildungszweck", r"fines educativos", r"scopo (educativo|didattico)",
                      r"educatieve doeleinden"],
}
LEXICON_RE = {name: re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
              for name, patterns in LEXICON.items()}


def lexicon_features(texts):
    s = pd.Series(texts)
    return pd.DataFrame({name: s.map(lambda t, r=rx: len(r.findall(t))) for name, rx in LEXICON_RE.items()})


LANGS = ["deu_Latn", "eng_Latn", "fra_Latn", "ita_Latn", "nld_Latn", "spa_Latn"]


def language_features(langs):
    return pd.DataFrame({f"lang_{l[:3]}": (np.asarray(langs) == l).astype(int) for l in LANGS})


# ---------------------------------------------------------------- groupes qui utilisent les labels
def tfidf_logreg():
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100_000,
                          sublinear_tf=True, dtype=np.float32)
    return vec, LogisticRegression(max_iter=1000)


def stacking_features(train_texts, y, hold_texts, folds):
    """Probabilité « unsafe » d'un TF-IDF + LogReg : out-of-fold pour le train, modèle complet pour le hold-out."""
    train_texts = np.asarray(train_texts, dtype=object)
    oof = np.zeros(len(train_texts))
    for tr, va in folds:
        vec, clf = tfidf_logreg()
        clf.fit(vec.fit_transform(train_texts[tr]), y[tr])
        oof[va] = clf.predict_proba(vec.transform(train_texts[va]))[:, 1]
    vec, clf = tfidf_logreg()
    clf.fit(vec.fit_transform(train_texts), y)
    t0 = time.perf_counter()
    hold = clf.predict_proba(vec.transform(hold_texts))[:, 1]
    ms = 1000 * (time.perf_counter() - t0) / len(hold_texts)
    return pd.DataFrame({"stack_tfidf_p": oof}), pd.DataFrame({"stack_tfidf_p": hold}), ms


def _knn_block(Q, B, yb, k_max=50, chunk=1000):
    """Pour chaque ligne de Q : features tirées de ses k plus proches voisins dans B (cosinus)."""
    rows = []
    for c in range(0, len(Q), chunk):
        sims = Q[c:c + chunk] @ B.T                                      # (chunk, n_base)
        top = np.argpartition(-sims, k_max, axis=1)[:, :k_max]
        top_sims = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sims, axis=1)
        top, top_sims = np.take_along_axis(top, order, axis=1), np.take_along_axis(top_sims, order, axis=1)
        top_y = yb[top]
        unsafe_sims = np.where(top_y == 1, top_sims, -1).max(axis=1)
        safe_sims = np.where(top_y == 0, top_sims, -1).max(axis=1)
        rows.append(np.column_stack([
            top_y[:, :10].mean(1), top_y.mean(1),                       # part d'unsafe parmi 10 / 50 voisins
            top_sims[:, 0], top_y[:, 0],                                # le plus proche : similarité, label
            unsafe_sims, safe_sims, unsafe_sims - safe_sims,            # voisin unsafe vs safe le plus proche
        ]))
    return pd.DataFrame(np.vstack(rows), columns=[
        "knn10_unsafe", "knn50_unsafe", "knn1_sim", "knn1_label", "knn_sim_unsafe", "knn_sim_safe", "knn_sim_diff"])


def knn_features(E_train, y, E_hold, folds):
    parts = []
    for tr, va in folds:
        part = _knn_block(E_train[va], E_train[tr], y[tr])
        part.index = va
        parts.append(part)
    oof = pd.concat(parts).sort_index()
    t0 = time.perf_counter()
    hold = _knn_block(E_hold, E_train, y)
    ms = 1000 * (time.perf_counter() - t0) / len(E_hold)
    return oof, hold, ms


# ---------------------------------------------------------------- expérience
def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def main():
    df, train_df, hold_df = load_split()
    y, y_hold = train_df["label"].values, hold_df["label"].values
    tr_texts, ho_texts = train_df["text"].tolist(), hold_df["text"].tolist()
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr_texts, y))

    E_all = embed("potion", df["text"].tolist(), "original")
    pos = {i: p for p, i in enumerate(df["id"])}
    E_tr, E_ho = E_all[[pos[i] for i in train_df["id"]]], E_all[[pos[i] for i in hold_df["id"]]]
    emb_cols = [f"emb_{j}" for j in range(E_tr.shape[1])]

    lang_df = pd.read_pickle(AUG_DIR / "langs.pkl")
    lang_of = dict(zip(lang_df["id"], lang_df["lang"]))

    groups, cost_ms = {}, {}
    for name, fn in [("surface", surface_features), ("obfuscation", obfuscation_features),
                     ("lexique", lexicon_features)]:
        groups[name] = (fn(tr_texts), None)
        hold_feats, sec = timed(fn, ho_texts)
        groups[name] = (groups[name][0], hold_feats)
        cost_ms[name] = 1000 * sec / len(ho_texts)
        print(f"{name:12s} : {hold_feats.shape[1]:2d} features | {cost_ms[name]:.3f} ms / texte")

    _, sec = timed(detect_languages, ho_texts)  # coût réel de la détection à l'inférence
    cost_ms["langue"] = 1000 * sec / len(ho_texts)
    groups["langue"] = (language_features([lang_of[i] for i in train_df["id"]]),
                        language_features([lang_of[i] for i in hold_df["id"]]))
    print(f"{'langue':12s} :  6 features | {cost_ms['langue']:.3f} ms / texte")

    print("stacking TF-IDF (5 folds + modèle complet)...")
    oof, hold, cost_ms["stacking"] = stacking_features(tr_texts, y, ho_texts, folds)
    groups["stacking"] = (oof, hold)
    print("knn (5 folds + hold-out)...")
    oof, hold, cost_ms["knn"] = knn_features(E_tr, y, E_ho, folds)
    groups["knn"] = (oof, hold)

    # Pouvoir prédictif brut des marqueurs lexicaux : P(unsafe | marqueur présent)
    lex = groups["lexique"][0]
    print("\nMarqueurs lexicaux sur le train : support et part d'unsafe quand le marqueur est présent")
    print(pd.DataFrame({"textes": (lex > 0).sum(), "P(unsafe|présent)": [
        y[lex[c].values > 0].mean() if (lex[c] > 0).any() else np.nan for c in lex.columns]}).round(3).to_string())

    def matrix(names, with_emb=True, hold=False):
        blocks = [pd.DataFrame(E_ho if hold else E_tr, columns=emb_cols)] if with_emb else []
        blocks += [groups[n][1 if hold else 0].reset_index(drop=True) for n in names]
        return pd.concat(blocks, axis=1)

    configs = {"base (embedding seul)": ([], True)} | {f"+ {n}": ([n], True) for n in groups} | {
        "+ tout": (list(groups), True),
        "+ tout sauf labels (sans stacking/knn)": (["surface", "obfuscation", "lexique", "langue"], True),
        "features seules, sans embedding": (list(groups), False),
        "sélection sobre, sans embedding (surface + stacking + knn)": (["surface", "stacking", "knn"], False),
    }
    rows, preds, importance = [], {}, None
    is_orig = np.ones(len(y), bool)
    for config, (names, with_emb) in configs.items():
        X, X_ho = matrix(names, with_emb), matrix(names, with_emb, hold=True)
        clf = fit_xgboost(X.values.astype(np.float32), y, train_df["id"].values, is_orig)
        preds[config] = clf.predict(X_ho.values.astype(np.float32))
        acc = float((preds[config] == y_hold).mean())
        delta, low, high = paired_bootstrap(y_hold, preds["base (embedding seul)"], preds[config])
        verdict = "" if config.startswith("base") else ("↑ significatif" if low > 0 else
                                                       "↓ significatif" if high < 0 else "non significatif")
        extra_ms = sum(cost_ms[n] for n in names)
        rows.append({"config": config, "n_features": X.shape[1], "acc": round(acc, 4),
                     "delta_pts": round(100 * delta, 2), "ic95_pts": f"[{100 * low:+.2f}, {100 * high:+.2f}]",
                     "verdict": verdict, "cout_extra_ms_par_texte": round(extra_ms, 3)})
        print(f"{config:42s} acc={acc:.4f} Δ={100 * delta:+.2f} pts [{100 * low:+.2f}, {100 * high:+.2f}] "
              f"{verdict} | +{extra_ms:.3f} ms/texte")
        if config == "+ tout":
            gain = clf.get_booster().get_score(importance_type="gain")
            importance = pd.Series({X.columns[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False)

    res = pd.DataFrame(rows)
    print("\n" + res.to_string(index=False))

    total = importance.sum()
    by_group = {"embedding": importance[importance.index.str.startswith("emb_")].sum() / total}
    for n in groups:
        cols = groups[n][0].columns
        by_group[n] = importance[importance.index.isin(cols)].sum() / total
    print("\nPart du gain total de XGBoost par groupe (config « + tout ») :")
    print(pd.Series(by_group).sort_values(ascending=False).round(3).to_string())
    print("\n15 features les plus utiles (gain moyen par split) :")
    print(importance.head(15).round(2).to_string())

    save_results("exp06_features", {
        "resultats": rows,
        "cout_ms_par_texte": {k: round(v, 3) for k, v in cost_ms.items()},
        "part_du_gain_par_groupe": {k: round(float(v), 4) for k, v in by_group.items()},
        "top_features": importance.head(30).round(3).to_dict(),
    })


if __name__ == "__main__":
    main()

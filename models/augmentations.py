"""Les 4 méthodes d'augmentation de docs/augmentation.md, utilisables sur CPU ou GPU.

Chaque fonction prend une liste de textes et renvoie un dict {indice: variante}.
Un texte absent du dict n'a pas de variante (trop court, trop long, ou variante identique).
Même code que notebooks/01_augmentation.ipynb, réorganisé en fonctions.
"""

import random
from collections import defaultdict

import torch
from tqdm.auto import tqdm
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()  # coupe les avertissements verbeux (generation_config, poids inutilisés)

NLLB_LANGS = ["deu_Latn", "eng_Latn", "fra_Latn", "ita_Latn", "nld_Latn", "spa_Latn"]
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}


# ---------------------------------------------------------------- langue
def detect_languages(texts):
    """Code NLLB de la langue de chaque texte (anglais si la détection échoue)."""
    from lingua import Language, LanguageDetectorBuilder
    code = {Language.ENGLISH: "eng_Latn", Language.GERMAN: "deu_Latn", Language.SPANISH: "spa_Latn",
            Language.FRENCH: "fra_Latn", Language.ITALIAN: "ita_Latn", Language.DUTCH: "nld_Latn"}
    detector = LanguageDetectorBuilder.from_languages(*code).build()
    return [code.get(lang, "eng_Latn") for lang in detector.detect_languages_in_parallel_of(list(texts))]


# ---------------------------------------------------------------- CPU, instantané
def eda(text, rng, p_delete=0.1, swap_ratio=0.1):
    """Suppression OU permutation aléatoire de mots (découpe sur les espaces : garde les \\n)."""
    words = text.split(" ")
    if len(words) < 4:
        return None
    if rng.random() < 0.5:
        kept = [w for w in words if rng.random() > p_delete]
        words = kept if len(kept) >= 2 else words
    else:
        for _ in range(max(1, int(swap_ratio * len(words)))):
            i, j = rng.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
    return " ".join(words)


def char_noise(text, rng, p=0.04):
    """Inversion, suppression, doublement, leetspeak ou changement de casse de ~p des lettres."""
    chars, out, i = list(text), [], 0
    while i < len(chars):
        c = chars[i]
        if c.isalpha() and rng.random() < p:
            op = rng.choice(["swap", "drop", "dup", "leet", "case"])
            if op == "swap" and i + 1 < len(chars):
                out += [chars[i + 1], c]
                i += 2
                continue
            if op == "dup":
                out += [c, c]
            elif op == "leet":
                out.append(LEET.get(c.lower(), c))
            elif op == "case":
                out.append(c.swapcase())
            elif op != "drop":
                out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


def augment_eda(texts, seed):
    rng = random.Random(seed)
    out = {i: eda(t, rng) for i, t in enumerate(texts)}
    return {i: v for i, v in out.items() if v is not None and v != texts[i]}


def augment_char_noise(texts, seed):
    rng = random.Random(seed)
    out = {i: char_noise(t, rng) for i, t in enumerate(texts)}
    return {i: v for i, v in out.items() if v != texts[i]}


# ---------------------------------------------------------------- modèles de langue
def augment_translation(texts, langs, seed, device="cpu", max_tokens=256, batch_size=16):
    """Traduction de chaque texte vers une autre des 6 langues (NLLB-200 600M).

    Renvoie ({indice: traduction}, {indice: langue cible}).
    """
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name = "facebook/nllb-200-distilled-600M"
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=dtype).to(device).eval()

    n_tok = [len(ids) for ids in tok(list(texts))["input_ids"]]
    rng = random.Random(seed)
    todo = [i for i, n in enumerate(n_tok) if n <= max_tokens]
    target = {i: rng.choice([l for l in NLLB_LANGS if l != langs[i]]) for i in todo}

    groups = defaultdict(list)
    for i in todo:
        groups[(langs[i], target[i])].append(i)
    out = {}
    bar = tqdm(total=len(todo), desc="traduction")
    for (src, tgt), idx in sorted(groups.items()):
        idx.sort(key=lambda i: n_tok[i])  # longueurs proches dans un batch : moins de padding
        tok.src_lang = src
        for b in range(0, len(idx), batch_size):
            batch = idx[b:b + batch_size]
            enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_tokens).to(device)
            with torch.inference_mode():
                gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                                     max_new_tokens=int(1.5 * max_tokens), num_beams=1)
            for i, txt in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
                if txt.strip() and txt != texts[i]:
                    out[i] = txt
            bar.update(len(batch))
    bar.close()
    return out, target


def augment_mlm(texts, seed, device="cpu", max_tokens=256, batch_size=32, mask_p=0.15, top_k=5):
    """Masque ~15 % des tokens et les remplace par un des top_k candidats de XLM-R base."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    name = "FacebookAI/xlm-roberta-base"
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForMaskedLM.from_pretrained(name, dtype=dtype).to(device).eval()
    special = torch.tensor(tok.all_special_ids, device=device)
    g_cpu = torch.Generator().manual_seed(seed)
    g_dev = torch.Generator(device=device).manual_seed(seed)

    n_tok = [len(ids) for ids in tok(list(texts))["input_ids"]]
    todo = sorted((i for i, n in enumerate(n_tok) if n <= max_tokens), key=lambda i: n_tok[i])
    out = {}
    for b in tqdm(range(0, len(todo), batch_size), desc="MLM"):
        batch = todo[b:b + batch_size]
        enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_tokens, return_special_tokens_mask=True)
        ids, att = enc["input_ids"], enc["attention_mask"]
        mask = (torch.rand(ids.shape, generator=g_cpu) < mask_p) & (enc["special_tokens_mask"] == 0) & (att == 1)
        if not mask.any():
            continue
        masked = ids.clone()
        masked[mask] = tok.mask_token_id
        with torch.inference_mode():
            logits = model(input_ids=masked.to(device), attention_mask=att.to(device)).logits
        logits = logits[mask.to(device)].float()                         # (nb de trous, vocabulaire)
        logits[:, special] = float("-inf")                                # pas de token spécial
        logits.scatter_(1, ids[mask].to(device)[:, None], float("-inf"))  # pas le token d'origine
        top_val, top_idx = logits.topk(top_k, dim=-1)
        pick = torch.multinomial(torch.softmax(top_val, dim=-1), 1, generator=g_dev)
        new_ids = ids.clone()
        new_ids[mask] = top_idx.gather(1, pick).squeeze(1).cpu()
        for i, row in zip(batch, new_ids):
            txt = tok.decode(row, skip_special_tokens=True)
            if txt.strip() and txt != texts[i]:
                out[i] = txt
    return out

"""BERT de classification reecrit en PyTorch pur, sans la bibliotheque transformers.

Pourquoi : a l'evaluation, tout est mesure, y compris les imports. Importer transformers
coute plusieurs secondes ; ce module n'a besoin que de torch, safetensors et tokenizers.

Il charge un dossier produit par elaguer_vocabulaire.py (ou un BertForSequenceClassification
enregistre par transformers) et donne exactement les memes logits (verifie par les tests).
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn


class Couche(nn.Module):
    def __init__(self, taille, intermediaire, tetes, epsilon):
        super().__init__()
        self.tetes = tetes
        self.requete = nn.Linear(taille, taille)
        self.cle = nn.Linear(taille, taille)
        self.valeur = nn.Linear(taille, taille)
        self.sortie_attention = nn.Linear(taille, taille)
        self.norme_attention = nn.LayerNorm(taille, eps=epsilon)
        self.intermediaire = nn.Linear(taille, intermediaire)
        self.sortie = nn.Linear(intermediaire, taille)
        self.norme_sortie = nn.LayerNorm(taille, eps=epsilon)

    def separer_tetes(self, x):
        lot, longueur, taille = x.shape
        return x.view(lot, longueur, self.tetes, taille // self.tetes).transpose(1, 2)

    def forward(self, x, masque):
        q, k, v = (self.separer_tetes(f(x)) for f in (self.requete, self.cle, self.valeur))
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=masque)
        attention = attention.transpose(1, 2).reshape(x.shape)
        x = self.norme_attention(x + self.sortie_attention(attention))
        # GELU exacte (erf), comme hidden_act="gelu" dans transformers
        return self.norme_sortie(x + self.sortie(F.gelu(self.intermediaire(x))))


class BertClassifieur(nn.Module):
    def __init__(self, config):
        super().__init__()
        taille, epsilon = config["hidden_size"], config["layer_norm_eps"]
        if config.get("hidden_act", "gelu") != "gelu":
            raise ValueError(f"activation non geree : {config['hidden_act']}")
        self.mots = nn.Embedding(config["vocab_size"], taille)
        self.positions = nn.Embedding(config["max_position_embeddings"], taille)
        self.types = nn.Embedding(config["type_vocab_size"], taille)
        self.norme = nn.LayerNorm(taille, eps=epsilon)
        self.couches = nn.ModuleList(
            Couche(taille, config["intermediate_size"], config["num_attention_heads"], epsilon)
            for _ in range(config["num_hidden_layers"])
        )
        self.regroupement = nn.Linear(taille, taille)
        self.classifieur = nn.Linear(taille, config.get("num_labels", 2))

    def forward(self, ids, masque_attention):
        longueur = ids.shape[1]
        positions = torch.arange(longueur, device=ids.device)
        x = self.mots(ids) + self.positions(positions)[None] + self.types.weight[0]
        x = self.norme(x)
        # Masque additif : 0 pour les vrais tokens, tres negatif pour le remplissage
        masque = (1.0 - masque_attention[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        for couche in self.couches:
            x = couche(x, masque)
        return self.classifieur(torch.tanh(self.regroupement(x[:, 0])))


# Correspondance entre les noms de poids de transformers et ceux de ce module
NOMS = {
    "bert.embeddings.word_embeddings.weight": "mots.weight",
    "bert.embeddings.position_embeddings.weight": "positions.weight",
    "bert.embeddings.token_type_embeddings.weight": "types.weight",
    "bert.embeddings.LayerNorm.weight": "norme.weight",
    "bert.embeddings.LayerNorm.bias": "norme.bias",
    "bert.pooler.dense.weight": "regroupement.weight",
    "bert.pooler.dense.bias": "regroupement.bias",
    "classifier.weight": "classifieur.weight",
    "classifier.bias": "classifieur.bias",
}
NOMS_COUCHE = {
    "attention.self.query": "requete",
    "attention.self.key": "cle",
    "attention.self.value": "valeur",
    "attention.output.dense": "sortie_attention",
    "attention.output.LayerNorm": "norme_attention",
    "intermediate.dense": "intermediaire",
    "output.dense": "sortie",
    "output.LayerNorm": "norme_sortie",
}


def renommer(nom):
    if nom in NOMS:
        return NOMS[nom]
    if nom.startswith("bert.encoder.layer."):
        reste = nom[len("bert.encoder.layer.") :]
        numero, reste = reste.split(".", 1)
        for ancien, nouveau in NOMS_COUCHE.items():
            if reste.startswith(ancien + "."):
                return f"couches.{numero}.{nouveau}{reste[len(ancien):]}"
    return None


def charger(dossier, peripherique="cpu", demi_precision=False, max_tokens=128):
    """Renvoie (modele, tokeniseur, correspondance des identifiants ou None)."""
    dossier = Path(dossier)
    config = json.loads((dossier / "config.json").read_text())
    config.setdefault("num_labels", 2)
    poids = load_file(str(dossier / "model.safetensors"))
    modele = BertClassifieur(config)
    etat = {}
    for nom, valeur in poids.items():
        nouveau = renommer(nom)
        if nouveau is not None:
            etat[nouveau] = valeur.float()
    modele.load_state_dict(etat, strict=True)
    if demi_precision:
        modele = modele.half()
    modele = modele.to(peripherique).eval()

    tokeniseur = Tokenizer.from_file(str(dossier / "tokenizer.json"))
    tokeniseur.enable_truncation(max_length=max_tokens)
    id_remplissage = config.get("pad_token_id", 0)
    tokeniseur.enable_padding(pad_id=id_remplissage, pad_token=tokeniseur.id_to_token(id_remplissage) or "[PAD]")

    chemin_correspondance = dossier / "correspondance.npy"
    correspondance = np.load(chemin_correspondance) if chemin_correspondance.exists() else None
    return modele, tokeniseur, correspondance


@torch.inference_mode()
def predire_logits(modele, tokeniseur, correspondance, textes, peripherique="cpu", taille_lot=512):
    """Logits pour chaque texte, dans l'ordre d'origine. Textes tries par longueur pour limiter le remplissage."""
    ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
    sortie = np.zeros((len(textes), 2), dtype=np.float32)
    for depart in range(0, len(ordre), taille_lot):
        indices = ordre[depart : depart + taille_lot]
        encodages = tokeniseur.encode_batch([textes[i] for i in indices])
        ids = np.array([e.ids for e in encodages], dtype=np.int64)
        if correspondance is not None:
            ids = correspondance[ids]
        masque = np.array([e.attention_mask for e in encodages], dtype=np.int64)
        logits = modele(torch.from_numpy(ids).to(peripherique), torch.from_numpy(masque).to(peripherique))
        sortie[indices] = logits.float().cpu().numpy()
    return sortie


def nombre_parametres(modele):
    return sum(math.prod(p.shape) for p in modele.parameters())

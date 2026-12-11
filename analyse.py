"""Risque de crédit : score d'octroi, probabilité de défaut (PD), capital Bâle IRB et provision IFRS 9.

Données : German Credit (UCI, 1 000 crédits à la consommation, 30 % de mauvais payeurs).
Premier lancement : téléchargement puis copie figée dans donnees/german.data.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ICI = Path(__file__).parent
DONNEES, SORTIES = ICI / "donnees", ICI / "sorties"
SORTIES.mkdir(exist_ok=True)
BLEU, VERT, GRIS, ROUGE = "#1F5A8C", "#2E8B57", "#9AA5B1", "firebrick"
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
COLONNES = ["statut_compte", "duree_mois", "historique_credit", "objet", "montant", "epargne",
            "anciennete_emploi", "taux_effort", "situation_sexe", "garants", "anciennete_residence",
            "patrimoine", "age", "autres_credits", "logement", "nb_credits", "emploi",
            "personnes_a_charge", "telephone", "etranger", "cible"]
# Exclues : le sexe et la nationalité ne peuvent pas fonder un refus de crédit (non-discrimination)
EXCLUES = ["situation_sexe", "etranger"]
LGD = 0.45  # perte en cas de défaut, valeur réglementaire de l'approche IRB fondation


def charger():
    f = DONNEES / "german.data"
    if not f.exists():
        import requests
        DONNEES.mkdir(exist_ok=True)
        f.write_bytes(requests.get(URL, timeout=60).content)
    df = pd.read_csv(f, sep=" ", header=None, names=COLONNES)
    df["defaut"] = (df.pop("cible") == 2).astype(int)
    return df.drop(columns=EXCLUES)


def ks(y, p):
    """Kolmogorov-Smirnov : écart maximal entre les distributions de score des bons et des mauvais."""
    fpr, tpr, _ = roc_curve(y, p)
    return (tpr - fpr).max()


def points(pd_, base=600, pdo=20, cote_base=50):
    """Score en points : 600 points = cote 50 bons pour 1 mauvais ; +20 points = cote doublée (PDO)."""
    facteur = pdo / np.log(2)
    return base + facteur * (np.log((1 - pd_) / pd_) - np.log(cote_base))


def capital_irb_retail(pd_, lgd=LGD):
    """Bâle III, IRB clientèle de détail « autre » (CRR art. 154) : exigence de fonds propres K par euro exposé."""
    pd_ = np.clip(pd_, 0.0005, 0.9999)  # plancher de PD à 0,05 %
    e = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    rho = 0.03 * e + 0.16 * (1 - e)
    return lgd * (norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(0.999)) / np.sqrt(1 - rho)) - pd_)


if __name__ == "__main__":
    df = charger()
    X = pd.get_dummies(df.drop(columns="defaut"), drop_first=True, dtype=float)
    y = df["defaut"]
    X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    moy, et = X_app.mean(), X_app.std().replace(0, 1)
    modele = LogisticRegression(max_iter=2000, C=0.5).fit((X_app - moy) / et, y_app)
    pd_test = modele.predict_proba((X_test - moy) / et)[:, 1]
    pd_app = modele.predict_proba((X_app - moy) / et)[:, 1]
    auc_test, auc_app = roc_auc_score(y_test, pd_test), roc_auc_score(y_app, pd_app)

    # 1. Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, pd_test)
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot(fpr, tpr, color=BLEU, lw=2, label=f"Modèle (AUC {auc_test:.2f}, Gini {2*auc_test-1:.2f})")
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", label="Hasard")
    ax.set(xlabel="Bons payeurs refusés à tort", ylabel="Mauvais payeurs détectés", title="Courbe ROC (échantillon de test)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(SORTIES / "1_roc.png", dpi=300); plt.close(fig)

    # 2. Grille de score : 5 classes de risque, taux de défaut observé par classe sur le test
    score = points(pd_test)
    classes = pd.qcut(score, 5, labels=["E (risqué)", "D", "C", "B", "A (sûr)"])
    grille = pd.DataFrame({"classe": classes, "defaut": y_test.values, "pd": pd_test, "montant": X_test["montant"].values})
    grille = grille.groupby("classe", observed=True).agg(n=("defaut", "size"), taux_observe=("defaut", "mean"),
                                                         pd_moyenne=("pd", "mean"), encours=("montant", "sum"))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(grille))
    ax.bar(x - 0.2, grille["taux_observe"] * 100, 0.4, color=BLEU, label="Défaut observé")
    ax.bar(x + 0.2, grille["pd_moyenne"] * 100, 0.4, color=GRIS, label="PD prédite")
    ax.set_xticks(x, grille.index); ax.set(ylabel="%", title="Le score classe bien les dossiers (test)")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(SORTIES / "2_classes_de_risque.png", dpi=300); plt.close(fig)

    # 3. Capital et provisions par classe (EAD = montant du crédit, LGD 45 %)
    grille["k_irb"] = capital_irb_retail(grille["pd_moyenne"].values)
    grille["rwa"] = 12.5 * grille["k_irb"] * grille["encours"]
    grille["ecl_12_mois"] = grille["pd_moyenne"] * LGD * grille["encours"]
    grille.round(4).to_csv(SORTIES / "grille_capital_provisions.csv", sep=";")

    # 4. Seuil d'octroi : marge de 4 % par an sur la durée du crédit pour les bons, perte LGD x montant sur les mauvais
    # ponytail: profit sur un an, sans coût du capital ni durée ; suffisant pour montrer l'arbitrage
    seuils = np.linspace(0.01, 0.8, 80)
    m = X_test["montant"].values
    marge = 0.04 * X_test["duree_mois"].values / 12 * m
    profit = [((pd_test < s) * np.where(y_test == 1, -LGD * m, marge)).sum() for s in seuils]
    s_opt = seuils[int(np.argmax(profit))]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(seuils * 100, np.array(profit) / 1e3, color=VERT, lw=2)
    ax.axvline(s_opt * 100, color=ROUGE, ls="--")
    ax.set(xlabel="On accepte les dossiers dont la PD est sous ce seuil (%)", ylabel="Résultat (k€)",
           title=f"Seuil d'octroi optimal : PD < {s_opt:.0%}")
    fig.tight_layout(); fig.savefig(SORTIES / "3_seuil_octroi.png", dpi=300); plt.close(fig)

    coefs = pd.Series(modele.coef_[0], index=X.columns).sort_values()

    # Contrôles
    assert abs(points(np.array([1 / 51]))[0] - 600) < 1e-9, "cote 50:1 = 600 points"
    assert abs(points(np.array([1 / 101]))[0] - 620) < 1e-9, "cote doublée = +20 points"
    k = capital_irb_retail(np.array([0.01, 0.05, 0.20]))
    assert np.all(np.diff(k) > 0), "le capital croît avec la PD dans cette zone"
    assert 0.5 < auc_test < 1

    print(f"{len(df)} dossiers, {y.mean():.0%} de défauts ; {X.shape[1]} variables après encodage")
    print(f"AUC apprentissage {auc_app:.3f}, test {auc_test:.3f} ; Gini test {2*auc_test-1:.3f} ; KS {ks(y_test, pd_test):.3f}")
    print("Variables qui augmentent le risque :", list(coefs.index[-4:]))
    print("Variables qui le réduisent :", list(coefs.index[:4]))
    print(grille.round(3))
    print(f"Total test : RWA {grille['rwa'].sum()/1e3:.0f} k€ pour {grille['encours'].sum()/1e3:.0f} k€ d'encours "
          f"(densité {grille['rwa'].sum()/grille['encours'].sum():.0%}) ; ECL 12 mois {grille['ecl_12_mois'].sum()/1e3:.0f} k€")
    print(f"Seuil d'octroi optimal PD < {s_opt:.0%} : acceptation {np.mean(pd_test < s_opt):.0%} des dossiers")

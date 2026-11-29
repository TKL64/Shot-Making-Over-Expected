"""
étape 8 - évaluation finale sur le jeu test (une seule fois)
projet SMOE

entrées : data/procesed/shots_plit.parquet, modeles/*.joblib (réglages retenus aux étapes 7a à 7c)
sorties : resultats/test.csv            (scores de tous les modèles sur le test)
          resultats/test_bootstrap.csv  (intervalles de confiance par rééchantillonage des matchs)
          figures/16_roc_test.png
          figures/17_matrice_confusion_test.png
          figures/18_calibration_test.png
          modeles/boosting_final.joblib (boosting entraîné su entraînement + validation)

le modèle final (gradient boosting) a été CHOISI sur la validation. ici, chaque modèle est
réentraîné avec ses réglages retenus sur l'entraînement + la validation (90% des matchs),
puis évalué une seule fois sur le test (10% des matchs jamais utilisés jusqu'ici).
"""

from pathlib import Path
 
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, log_loss, roc_auc_score, roc_curve
 
import modele_boosting as boost
import modele_foret as foret
import modele_logistique as logit
from modele_reference import reference_moyenne, reference_zone
from preparation import CIBLE, charger_donnees, evaluer, separer
 
RES_DIR, FIG_DIR, MOD_DIR = Path("resultats"), Path("figures"), Path("modeles")
BLEU, ORANGE, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#999999"
N_BOOTSTRAP = 500
GRAINE = 42
 
 
# ---------------------------------------------------------------- entraînement final
def entrainer_et_predire(trainval: pd.DataFrame, test: pd.DataFrame) -> dict:
    preds = {}
 
    print("  Références A et B (calculées sur entraînement + validation)")
    preds["A. Moyenne de la ligue"] = reference_moyenne(trainval, test).to_numpy()
    preds["B. Modèle 0 : taux par zone"] = reference_zone(trainval, test).to_numpy()
 
    print("  Régression logistique")
    C = joblib.load(MOD_DIR / "logistique.joblib").named_steps["modele"].C
    m = logit.construire_modele(True, C).fit(trainval[logit.colonnes(True)], trainval[CIBLE])
    preds["Régression logistique"] = m.predict_proba(test[logit.colonnes(True)])[:, 1]
 
    print("  Forêt aléatoire (300 arbres)")
    params_f = joblib.load(MOD_DIR / "foret.joblib")["params"]
    m = foret.construire_modele(True, 300, **params_f).fit(trainval[foret.colonnes(True)],
                                                           trainval[CIBLE])
    preds["Forêt aléatoire"] = m.predict_proba(test[foret.colonnes(True)])[:, 1]
 
    print("  Gradient boosting — modèle final (avec et sans fatigue)")
    sauve = joblib.load(MOD_DIR / "boosting.joblib")
    params_b, n_arbres = sauve["params"], sauve["n_arbres"]
    final = boost.construire_modele(True, n_arbres, False, **params_b).fit(
        trainval[boost.colonnes(True)], trainval[CIBLE])
    preds["Gradient boosting (final)"] = final.predict_proba(test[boost.colonnes(True)])[:, 1]
    sf = boost.construire_modele(False, n_arbres, False, **params_b).fit(
        trainval[boost.colonnes(False)], trainval[CIBLE])
    preds["Gradient boosting (sans fatigue)"] = sf.predict_proba(test[boost.colonnes(False)])[:, 1]
 
    joblib.dump({"boosting": final, "params": params_b, "n_arbres": n_arbres},
                MOD_DIR / "boosting_final.joblib", compress=3)
    return preds
 
 
# ---------------------------------------------------------------- bootstrap par match
def bootstrap(test: pd.DataFrame, p_final: np.ndarray, p_ref: np.ndarray,
              p_sf: np.ndarray) -> pd.DataFrame:
    """
    Rééchantillonne les MATCHS du test avec remise (500 fois) et recalcule les métriques.
    Donne un intervalle de confiance à 95 % qui respecte la dépendance entre tirs d'un match.
    """
    rng = np.random.default_rng(GRAINE)
    y = test[CIBLE].to_numpy()
    codes, matchs = pd.factorize(test["GAME_ID"])
    index_par_match = [np.flatnonzero(codes == k) for k in range(len(matchs))]
 
    lignes = []
    for _ in range(N_BOOTSTRAP):
        tirage = rng.integers(0, len(matchs), len(matchs))
        idx = np.concatenate([index_par_match[k] for k in tirage])
        ll_final = log_loss(y[idx], p_final[idx], labels=[0, 1])
        lignes.append({
            "log_loss": ll_final,
            "auc": roc_auc_score(y[idx], p_final[idx]),
            "gain_vs_modele0": log_loss(y[idx], p_ref[idx], labels=[0, 1]) - ll_final,
            "gain_fatigue": log_loss(y[idx], p_sf[idx], labels=[0, 1]) - ll_final,
        })
    b = pd.DataFrame(lignes)
    resume = pd.DataFrame({
        "moyenne": b.mean(),
        "borne_inf_95": b.quantile(0.025),
        "borne_sup_95": b.quantile(0.975),
    })
    return resume
 
 
# ---------------------------------------------------------------- figures
def figure_roc(y, preds: dict, chemin: Path) -> None:
    a_tracer = [("Gradient boosting (final)", BLEU), ("Forêt aléatoire", ORANGE),
                ("Régression logistique", AQUA), ("B. Modèle 0 : taux par zone", GRIS)]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], ls="--", color="#666666", lw=1, label="Hasard (AUC = 0,500)")
    for nom, couleur in a_tracer:
        fpr, tpr, _ = roc_curve(y, preds[nom])
        auc = roc_auc_score(y, preds[nom])
        ax.plot(fpr, tpr, color=couleur, lw=2, label=f"{nom} (AUC = {auc:.3f})".replace(f"{auc:.3f}", f"{auc:.3f}".replace(".", ",")))
    ax.set_xlabel("Taux de faux positifs (tirs ratés prédits réussis)")
    ax.set_ylabel("Taux de vrais positifs (tirs réussis détectés)")
    ax.set_title("Courbe ROC — jeu test", loc="left", fontweight="bold")
    ax.grid(color="#e5e5e5")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_confusion(y, p, chemin: Path) -> None:
    pred = (p >= 0.5).astype(int)
    mc = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    affichage = ConfusionMatrixDisplay(mc, display_labels=["Raté", "Réussi"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=",d")
    total = mc.sum()
    for (i, j), v in np.ndenumerate(mc):
        ax.text(j, i + 0.22, f"({v / total:.1%})", ha="center", va="center", fontsize=9,
                color=affichage.text_[i, j].get_color())
    ax.set_xlabel("Prédiction (seuil de 50 %)")
    ax.set_ylabel("Résultat réel")
    ax.set_title("Matrice de confusion — gradient boosting, test", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
    vn, fp, fn, vp = mc.ravel()
    print(f"  Vrais négatifs {vn:,} | faux positifs {fp:,} | faux négatifs {fn:,} | vrais positifs {vp:,}")
    print(f"  Précision (tirs prédits réussis qui le sont) : {vp / (vp + fp):.3f} ; "
          f"rappel (tirs réussis détectés) : {vp / (vp + fn):.3f}")
 
 
def figure_calibration(y, preds: dict, chemin: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], ls="--", color="#666666", lw=1, label="Calibration parfaite")
    for nom, couleur in (("B. Modèle 0 : taux par zone", ORANGE),
                         ("Gradient boosting (final)", BLEU)):
        frac, moy = calibration_curve(y, preds[nom], n_bins=10, strategy="quantile")
        ax.plot(moy, frac, marker="o", lw=2, color=couleur, label=nom)
    ax.set_xlabel("Probabilité prédite (moyenne du groupe)")
    ax.set_ylabel("Fréquence réelle de réussite")
    ax.set_title("Courbe de calibration — jeu test", loc="left", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#e5e5e5")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
# ---------------------------------------------------------------- programme
def main() -> None:
    for d in (RES_DIR, FIG_DIR, MOD_DIR):
        d.mkdir(exist_ok=True)
 
    tirs = charger_donnees()
    train, val, test = separer(tirs)
    trainval = pd.concat([train, val])
    print(f"Entraînement + validation : {len(trainval):,} tirs ({trainval['GAME_ID'].nunique()} matchs)"
          f" | test : {len(test):,} tirs ({test['GAME_ID'].nunique()} matchs)")
 
    print("\n1. Entraînement final et prédictions sur le test")
    preds = entrainer_et_predire(trainval, test)
 
    print("\n2. Scores sur le jeu test")
    y, valeur = test[CIBLE], test["VALEUR_TIR"]
    resultats = pd.DataFrame([evaluer(y, p, valeur, nom) for nom, p in preds.items()])
    print(resultats.round(4).to_string(index=False))
 
    val_scores = pd.read_csv(RES_DIR / "boosting.csv").set_index("modele")
    v = val_scores.loc["Boosting brut (avec fatigue)"]
    t = resultats.set_index("modele").loc["Gradient boosting (final)"]
    print("\n  Gradient boosting : validation → test")
    for m in ("log_loss", "auc", "brier", "rmse_xpts"):
        print(f"    {m:<10} {v[m]:.4f} → {t[m]:.4f}  ({t[m] - v[m]:+.4f})")
    print(f"    xPts moyen {t['xpts_moyen']:.4f} vs points réels {t['points_moyens']:.4f}")
 
    print(f"\n3. Intervalles de confiance à 95 % ({N_BOOTSTRAP} rééchantillonnages des matchs du test)")
    ic = bootstrap(test, preds["Gradient boosting (final)"], preds["B. Modèle 0 : taux par zone"],
                   preds["Gradient boosting (sans fatigue)"])
    print(ic.round(5).to_string())
 
    print("\n4. Figures")
    figure_roc(y, preds, FIG_DIR / "16_roc_test.png")
    figure_confusion(y.to_numpy(), preds["Gradient boosting (final)"],
                     FIG_DIR / "17_matrice_confusion_test.png")
    figure_calibration(y, preds, FIG_DIR / "18_calibration_test.png")
 
    resultats.to_csv(RES_DIR / "test.csv", index=False)
    ic.to_csv(RES_DIR / "test_bootstrap.csv")
    print(f"\nSauvegardé : {RES_DIR / 'test.csv'}, {RES_DIR / 'test_bootstrap.csv'}, "
          f"{MOD_DIR / 'boosting_final.joblib'}")
 
 
if __name__ == "__main__":
    main()
"""
étape 7b - modèle gradient boosting
projet SMOE

entrée  : data/processed/shots_split.parquet    (étape 5), via preparation.py
sorties : resultats/boosting.csv                (tableau comparatif de tous les modèles)
          resultats/boosting_ablation.csv, resultats/boosting_importance.csv
          figures/12_courbe_apprentissage_boosting.png
          figures/13_importance_boosting.png
          figures/14_dependance_fatigue_boosting.png
          figures/15_calibration_boosting.png
          modeles/boosting.joblib

utilisation :
    python src/modele_boosting.py           # version complète
    python src/modele_boosting.py --rapide  # moins de combinaisons et d'itérations, pour tester

1. réglage des hyperparamètres (recherche aléatoire, validation croisée PAR MATCH).
2. choix du nombre d'arbres (arrêt précoce) avec 5 plis par match -> cours d'appretissage.
3. prédictions hors pli -> calibration isotonique et ablation de la fatigue.
4. modèle final, évaluation sur la validation.
5. importance des variables, dépendance partielle de la fatigue, calibration.
le jeu test n'est pas utilisé ici.
"""

import argparse
import time
from pathlib import Path
 
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
 
from preparation import (CIBLE, FATIGUE, charger_donnees, construire_preprocesseur,
                         evaluer, separer, variables)
 
RES_DIR, FIG_DIR, MOD_DIR = Path("resultats"), Path("figures"), Path("modeles")
BLEU, ORANGE, AQUA, VIOLET, GRIS = "#257de0", "#f47230", "#00b894", "#8e44ad", "#666666"
GRAINE = 42
N_PLIS = 5
TAUX_APPRENTISSAGE = 0.05
 
GRILLE = {
    "modele__max_leaf_nodes": [15, 31, 63],
    "modele__min_samples_leaf": [50, 100, 200, 400],
    "modele__l2_regularization": [0.0, 1.0, 10.0],
}
 
 
# ---------------------------------------------------------------- modèle
def colonnes(avec_fatigue: bool) -> list[str]:
    num, cat = variables("arbres", avec_fatigue)
    return num + cat
 
 
def construire_modele(avec_fatigue: bool, max_iter: int, arret_precoce: bool,
                      **params) -> Pipeline:
    boosting = HistGradientBoostingClassifier(
        learning_rate=TAUX_APPRENTISSAGE,
        max_iter=max_iter,
        early_stopping=arret_precoce,   # pendant le réglage seulement (division interne de 10 %)
        validation_fraction=0.1,
        n_iter_no_change=30,
        scoring="loss",
        random_state=GRAINE,
    )
    modele = Pipeline([("prep", construire_preprocesseur("arbres", avec_fatigue)),
                       ("modele", boosting)])
    return modele.set_params(**params)
 
 
# ---------------------------------------------------------------- 1. réglage
def regler(train: pd.DataFrame, n_iter: int, max_iter: int) -> dict:
    recherche = RandomizedSearchCV(
        construire_modele(True, max_iter, arret_precoce=True),
        param_distributions=GRILLE,
        n_iter=n_iter,
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=3),
        random_state=GRAINE,
        n_jobs=1,               # le boosting utilise déjà tous les cœurs
        verbose=1,
    )
    recherche.fit(train[colonnes(True)], train[CIBLE], groups=train["GAME_ID"])
    res = pd.DataFrame(recherche.cv_results_).sort_values("rank_test_score")
    print("  max_leaf_nodes  min_samples_leaf  l2_regularization   log loss (3 plis)")
    for _, r in res.iterrows():
        print(f"  {r['param_modele__max_leaf_nodes']:<15} {r['param_modele__min_samples_leaf']:<17} "
              f"{r['param_modele__l2_regularization']:<19} {-r['mean_test_score']:.5f}")
    print(f"  → Retenu : {recherche.best_params_}")
    return recherche.best_params_
 
 
# ---------------------------------------------------------------- 2. nombre d'arbres
def choisir_iterations(train: pd.DataFrame, params: dict, max_iter: int):
    """
    Pour chaque pli (par match), entraîne max_iter arbres SANS arrêt précoce, puis mesure
    la log loss après chaque arbre sur le pli mis de côté. Le meilleur nombre d'arbres est
    celui qui minimise la moyenne des 5 courbes. Les prédictions hors pli à ce nombre
    d'arbres servent ensuite à la calibration et à l'ablation.
    """
    X, y = train[colonnes(True)], train[CIBLE].to_numpy()
    plis = list(GroupKFold(n_splits=N_PLIS).split(X, groups=train["GAME_ID"]))
    courbes_val, courbes_ent, modeles = [], [], []
    for i, (a, b) in enumerate(plis):
        m = construire_modele(True, max_iter, arret_precoce=False, **params)
        m.fit(X.iloc[a], y[a])
        boost, prep = m.named_steps["modele"], m.named_steps["prep"]
        Xb = prep.transform(X.iloc[b])
        ech = np.random.default_rng(GRAINE).choice(a, size=min(20000, len(a)), replace=False)
        Xa = prep.transform(X.iloc[ech])
        courbes_val.append([log_loss(y[b], p[:, 1]) for p in boost.staged_predict_proba(Xb)])
        courbes_ent.append([log_loss(y[ech], p[:, 1]) for p in boost.staged_predict_proba(Xa)])
        modeles.append(m)
        print(f"  pli {i} : meilleure log loss {min(courbes_val[-1]):.5f} "
              f"après {int(np.argmin(courbes_val[-1])) + 1} arbres")
 
    moy_val = np.mean(courbes_val, axis=0)
    moy_ent = np.mean(courbes_ent, axis=0)
    meilleur = int(np.argmin(moy_val)) + 1
    print(f"  → Nombre d'arbres retenu : {meilleur} (log loss moyenne {moy_val[meilleur - 1]:.5f})")
    if meilleur == max_iter:
        print("  ⚠️ Le meilleur nombre d'arbres est la limite : la log loss baissait encore. "
              "Augmente max_iter dans main() et relance.")
 
    # Prédictions hors pli au meilleur nombre d'arbres
    p_oof = np.zeros(len(train))
    pli = np.zeros(len(train), dtype=int)
    for i, ((_, b), m) in enumerate(zip(plis, modeles)):
        Xb = m.named_steps["prep"].transform(X.iloc[b])
        for k, p in enumerate(m.named_steps["modele"].staged_predict_proba(Xb), start=1):
            if k == meilleur:
                p_oof[b] = p[:, 1]
                break
        pli[b] = i
    return meilleur, moy_val, moy_ent, p_oof, pli, plis
 
 
def figure_apprentissage(moy_val, moy_ent, meilleur: int, chemin: Path) -> None:
    x = np.arange(1, len(moy_val) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, moy_ent, color=ORANGE, lw=2, label="Entraînement (plis d'apprentissage)")
    ax.plot(x, moy_val, color=BLEU, lw=2, label="Validation croisée (plis mis de côté)")
    ax.axvline(meilleur, color=GRIS, ls="--", lw=1)
    ax.text(meilleur, ax.get_ylim()[1], f" {meilleur} arbres", va="top", color=GRIS, fontsize=9)
    ax.set_xlabel("Nombre d'arbres")
    ax.set_ylabel("Log loss")
    ax.set_title("Courbe d'apprentissage — gradient boosting", loc="left", fontweight="bold")
    ax.grid(color="#e5e5e5")
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
# ---------------------------------------------------------------- 3. ablation
def hors_pli_sans_fatigue(train: pd.DataFrame, params: dict, n_arbres: int, plis) -> np.ndarray:
    X, y = train[colonnes(False)], train[CIBLE]
    p = np.zeros(len(train))
    for a, b in plis:
        m = construire_modele(False, n_arbres, arret_precoce=False, **params)
        p[b] = m.fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
    return p
 
 
def calibrateur(p, y) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
 
 
# ---------------------------------------------------------------- 5. interprétation
def importance(modele: Pipeline, val: pd.DataFrame, n_echantillon: int) -> pd.DataFrame:
    cols = colonnes(True)
    ech = val.sample(min(n_echantillon, len(val)), random_state=GRAINE)
    perm = permutation_importance(modele, ech[cols], ech[CIBLE], scoring="neg_log_loss",
                                  n_repeats=5, random_state=GRAINE, n_jobs=1)
    t = pd.DataFrame({"variable": cols, "permutation": perm.importances_mean,
                      "permutation_ecart_type": perm.importances_std})
    t["fatigue"] = t["variable"].isin(FATIGUE)
    return t.sort_values("permutation", ascending=False).reset_index(drop=True)
 
 
def figure_importance(t: pd.DataFrame, chemin: Path) -> None:
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(t) + 1.5))
    ax.barh(t["variable"], t["permutation"], xerr=t["permutation_ecart_type"],
            color=[ORANGE if f else BLEU for f in t["fatigue"]], height=0.65,
            error_kw={"ecolor": GRIS, "lw": 1, "capsize": 2})
    ax.axvline(0, color=GRIS, lw=1)
    ax.set_xlabel("Hausse de la log loss quand la variable est mélangée (validation)")
    ax.set_title("Importance par permutation — gradient boosting", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#e5e5e5")
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLEU),
                       plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["Contexte du tir", "Fatigue"], frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_dependance(modele: Pipeline, train: pd.DataFrame, chemin: Path,
                      n_echantillon: int) -> None:
    cols = colonnes(True)
    ech = train.sample(min(n_echantillon, len(train)), random_state=GRAINE)[cols].copy()
    num, _ = variables("arbres", True)
    ech[num] = ech[num].astype(float)
    a_tracer = [("MINUTES_JOUEES", "Minutes jouées avant le tir"),
                ("JOURS_REPOS", "Jours de repos"),
                ("MATCHS_7J", "Matchs dans les 7 jours précédents")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (var, titre) in zip(axes, a_tracer):
        r = partial_dependence(modele, ech, [var], kind="average", grid_resolution=25,
                               percentiles=(0.01, 0.99))
        x, y = r["grid_values"][0], r["average"][0]
        ax.plot(x, y, color=ORANGE, lw=2, marker="o", ms=4)
        print(f"  {var:<15} : de {y.min():.4f} à {y.max():.4f} "
              f"(écart de {(y.max() - y.min()) * 100:.2f} points de %)")
        ax.set_title(titre, loc="left", fontsize=10, fontweight="bold")
        ax.grid(color="#e5e5e5")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
    axes[0].set_ylabel("Probabilité moyenne prédite")
    fig.suptitle("Dépendance partielle des variables de fatigue — gradient boosting",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_calibration(y, courbes, chemin: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], ls="--", color=GRIS, lw=1, label="Calibration parfaite")
    for p, nom, couleur in courbes:
        frac, moy = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(moy, frac, marker="o", lw=2, color=couleur, label=nom)
    ax.set_xlabel("Probabilité prédite (moyenne du groupe)")
    ax.set_ylabel("Fréquence réelle de réussite")
    ax.set_title("Courbe de calibration — validation", loc="left", fontweight="bold")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapide", action="store_true", help="version courte pour tester")
    args = parser.parse_args()
    n_iter, max_iter, n_ech = (3, 300, 3000) if args.rapide else (10, 1000, 10000)
 
    for d in (RES_DIR, FIG_DIR, MOD_DIR):
        d.mkdir(exist_ok=True)
    debut = time.time()
 
    tirs = charger_donnees()
    train, val, _ = separer(tirs)
    print(f"Entraînement : {len(train):,} tirs | validation : {len(val):,} tirs"
          f"{'  [mode rapide]' if args.rapide else ''}")
 
    print(f"\n1. Réglage ({n_iter} combinaisons × 3 plis par match, taux d'apprentissage "
          f"{TAUX_APPRENTISSAGE}, arrêt précoce interne)")
    params = regler(train, n_iter, max_iter)
 
    print(f"\n2. Choix du nombre d'arbres ({N_PLIS} plis par match, jusqu'à {max_iter} arbres)")
    n_arbres, moy_val, moy_ent, p_oof, pli, plis = choisir_iterations(train, params, max_iter)
    figure_apprentissage(moy_val, moy_ent, n_arbres, FIG_DIR / "12_courbe_apprentissage_boosting.png")
 
    print(f"\n3. Ablation de la fatigue ({N_PLIS} plis par match, {n_arbres} arbres)")
    p_oof_sf = hors_pli_sans_fatigue(train, params, n_arbres, plis)
    y_train = train[CIBLE].to_numpy()
    abl = pd.DataFrame([{"pli": i,
                         "avec_fatigue": log_loss(y_train[pli == i], p_oof[pli == i]),
                         "sans_fatigue": log_loss(y_train[pli == i], p_oof_sf[pli == i])}
                        for i in range(N_PLIS)])
    abl["gain"] = abl["sans_fatigue"] - abl["avec_fatigue"]
    print(abl.round(5).to_string(index=False))
    print(f"  Gain moyen : {abl['gain'].mean():+.5f} (écart-type {abl['gain'].std():.5f}) ; "
          f"gain positif sur {(abl['gain'] > 0).sum()} pli(s) sur {N_PLIS}")
 
    print(f"\n4. Modèle final ({n_arbres} arbres) et évaluation")
    modele = construire_modele(True, n_arbres, False, **params).fit(train[colonnes(True)], y_train)
    modele_sf = construire_modele(False, n_arbres, False, **params).fit(train[colonnes(False)], y_train)
    iso, iso_sf = calibrateur(p_oof, y_train), calibrateur(p_oof_sf, y_train)
    p_train = modele.predict_proba(train[colonnes(True)])[:, 1]
    p_val = modele.predict_proba(val[colonnes(True)])[:, 1]
    p_val_sf = modele_sf.predict_proba(val[colonnes(False)])[:, 1]
 
    precedents = pd.read_csv(RES_DIR / "foret.csv")
    precedents = precedents[~precedents["modele"].str.contains("ENTRAÎNEMENT")]
    resultats = pd.concat([precedents, pd.DataFrame([
        evaluer(train[CIBLE], p_train, train["VALEUR_TIR"], "Boosting — ENTRAÎNEMENT (vu)"),
        evaluer(train[CIBLE], p_oof, train["VALEUR_TIR"], "Boosting — ENTRAÎNEMENT (hors pli)"),
        evaluer(val[CIBLE], p_val, val["VALEUR_TIR"], "Boosting brut (avec fatigue)"),
        evaluer(val[CIBLE], iso.predict(p_val), val["VALEUR_TIR"], "Boosting calibré (avec fatigue)"),
        evaluer(val[CIBLE], p_val_sf, val["VALEUR_TIR"], "Boosting brut (sans fatigue)"),
    ])], ignore_index=True)
    print(resultats.round(4).to_string(index=False))
    ll = resultats.set_index("modele")["log_loss"]
    print(f"\n  Gain de la fatigue sur la validation (brut) : "
          f"{ll['Boosting brut (sans fatigue)'] - ll['Boosting brut (avec fatigue)']:+.5f}")
 
    print("\n5a. Importance des variables (permutation sur un échantillon de la validation)")
    imp = importance(modele, val, n_ech)
    print(imp.round(5).to_string(index=False))
    figure_importance(imp, FIG_DIR / "13_importance_boosting.png")
 
    print("\n5b. Dépendance partielle des variables de fatigue")
    figure_dependance(modele, train, FIG_DIR / "14_dependance_fatigue_boosting.png", n_ech // 2)
 
    print("\n5c. Calibration")
    courbes = [(p_val, "Gradient boosting", BLEU)]
    if (MOD_DIR / "foret.joblib").exists():
        foret = joblib.load(MOD_DIR / "foret.joblib")["foret"]
        courbes.append((foret.predict_proba(val[colonnes(True)])[:, 1], "Forêt aléatoire", ORANGE))
    if (MOD_DIR / "logistique.joblib").exists():
        logit = joblib.load(MOD_DIR / "logistique.joblib")
        num, cat = variables("logistique", True)
        courbes.append((logit.predict_proba(val[num + cat])[:, 1], "Régression logistique", AQUA))
    figure_calibration(val[CIBLE], courbes, FIG_DIR / "15_calibration_boosting.png")
 
    resultats.to_csv(RES_DIR / "boosting.csv", index=False)
    abl.to_csv(RES_DIR / "boosting_ablation.csv", index=False)
    imp.to_csv(RES_DIR / "boosting_importance.csv", index=False)
    joblib.dump({"boosting": modele, "calibration": iso, "params": params, "n_arbres": n_arbres},
                MOD_DIR / "boosting.joblib", compress=3)
    print(f"\nSauvegardé : {RES_DIR / 'boosting.csv'}, {RES_DIR / 'boosting_ablation.csv'}, "
          f"{RES_DIR / 'boosting_importance.csv'}, {MOD_DIR / 'boosting.joblib'}")
    print(f"Durée totale : {(time.time() - debut) / 60:.1f} min")
 
 
if __name__ == "__main__":
    main()
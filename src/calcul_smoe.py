"""
étape 9 - calcul du SMOE (Shot Making Over Expected)
projet SMOE

entrées : data/processed/shots_split.parquet            (étape 5, colonne PLI)
          data/raw/shots_2025_26.parquet                (noms des joueurs et équipes)
          data/raw/playergamelogs_2025_26.parquet       (minutes par match)
          modeles/boosting.joblib                       (réglages du modèle final)
sorties : data/processed/shots_smoe.parquet             (chaque tir avec xPts et SMOE)
          resultats/smoe_joueurs.csv                    (classement complet)
          resultats/smoe_stabilite.csv
          figures/19_top_bottom_smoe.png
          figures/20_qualite_vs_execution.png
          figures/21_stabilite_smoe.png
          figures/22_smoe_avec_sans_fatigue.png
          figures/23_effet_fatigue_xpts.png

xPts = P(réussite) x valeur du tir, prédit HORS PLI : chaque tir est prédit par un modèle
entraîné sur les 4 autres plis (par match), donc qui n'a jamais vus son match.
SMOE = points réels - xPts.
"""

from pathlib import Path
 
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import log_loss
 
import modele_boosting as boost
from preparation import CIBLE, charger_donnees
 
RAW_SHOTS = Path("data/raw/shots_2025_26.parquet")
RAW_LOGS = Path("data/raw/playergamelogs_2025_26.parquet")
OUT_TIRS = Path("data/processed/shots_smoe.parquet")
RES_DIR, FIG_DIR, MOD_DIR = Path("resultats"), Path("figures"), Path("modeles")
 
MIN_TIRS = 300            # minimum de tirs pour le classement
MIN_TIRS_MOITIE = 150     # minimum de tirs dans CHAQUE moitié pour le test de stabilité
N_PLIS = 5
BLEU, ORANGE, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#666666"
 
 
# ================================================================ 1. xPts hors pli
def xpts_hors_pli(tirs: pd.DataFrame, avec_fatigue: bool, params: dict, n_arbres: int) -> np.ndarray:
    cols = boost.colonnes(avec_fatigue)
    p = np.full(len(tirs), np.nan)
    for k in range(N_PLIS):
        dedans, dehors = tirs["PLI"] != k, tirs["PLI"] == k
        m = boost.construire_modele(avec_fatigue, n_arbres, False, **params)
        m.fit(tirs.loc[dedans, cols], tirs.loc[dedans, CIBLE])
        p[dehors.to_numpy()] = m.predict_proba(tirs.loc[dehors, cols])[:, 1]
        print(f"    pli {k} : {dehors.sum():,} tirs prédits, log loss "
              f"{log_loss(tirs.loc[dehors, CIBLE], p[dehors.to_numpy()]):.5f}")
    return p
 
 
# ================================================================ 3. agrégation par joueur
def par_joueur(tirs: pd.DataFrame, suffixe: str = "") -> pd.DataFrame:
    """Statistiques par joueur pour une version du xPts (suffixe '' ou '_SF')."""
    g = tirs.groupby("PLAYER_ID")
    t = pd.DataFrame({
        "tirs": g.size(),
        "fg": g[CIBLE].mean(),
        "xfg": g["P" + suffixe].mean(),
        "part_3pts": g["VALEUR_TIR"].apply(lambda v: (v == 3).mean()),
        "pts_tir": g["POINTS"].mean(),
        "xpts_tir": g["XPTS" + suffixe].mean(),
        "smoe_tir": g["SMOE" + suffixe].mean(),
        "smoe_total": g["SMOE" + suffixe].sum(),
        "smoe_ecart_type": g["SMOE" + suffixe].std(),
    })
    t["smoe_ic"] = 1.96 * t["smoe_ecart_type"] / np.sqrt(t["tirs"])
    return t
 
 
def ajouter_noms(t: pd.DataFrame) -> pd.DataFrame:
    if not RAW_SHOTS.exists():
        t["nom"], t["equipe"] = t.index.astype(str), ""
        return t
    brut = pd.read_parquet(RAW_SHOTS, columns=["PLAYER_ID", "PLAYER_NAME", "TEAM_NAME"])
    brut["PLAYER_ID"] = brut["PLAYER_ID"].astype(int)
    noms = brut.groupby("PLAYER_ID")["PLAYER_NAME"].first()
    # Équipe principale : celle où le joueur a pris le plus de tirs (joueurs échangés)
    equipes = brut.groupby("PLAYER_ID")["TEAM_NAME"].agg(lambda s: s.value_counts().index[0])
    t["nom"] = noms.reindex(t.index).fillna(pd.Series(t.index.astype(str), index=t.index))
    t["equipe"] = equipes.reindex(t.index).fillna("")
    if RAW_LOGS.exists():
        logs = pd.read_parquet(RAW_LOGS, columns=["PLAYER_ID", "MIN"])
        logs["PLAYER_ID"] = logs["PLAYER_ID"].astype(int)
        t["min_par_match"] = logs.groupby("PLAYER_ID")["MIN"].mean().reindex(t.index)
    return t
 
 
def afficher_classement(j: pd.DataFrame, titre: str, n: int = 15, croissant: bool = False,
                        colonne: str = "smoe_tir") -> None:
    print(f"\n  {titre}")
    sel = j.sort_values(colonne, ascending=croissant).head(n)
    print(f"  {'Joueur':<26}{'Équipe':<24}{'Tirs':>6}{'FG%':>7}{'xFG%':>7}"
          f"{'Pts/tir':>9}{'xPts/tir':>10}{'SMOE/tir':>10}{'± IC95':>8}{'SMOE tot.':>11}")
    for _, r in sel.iterrows():
        print(f"  {str(r['nom'])[:25]:<26}{str(r['equipe'])[:23]:<24}{r['tirs']:>6.0f}"
              f"{r['fg']:>7.1%}{r['xfg']:>7.1%}{r['pts_tir']:>9.3f}{r['xpts_tir']:>10.3f}"
              f"{r['smoe_tir']:>+10.3f}{r['smoe_ic']:>8.3f}{r['smoe_total']:>+11.1f}")
 
 
# ================================================================ 4. stabilité
def stabilite(tirs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    coupure = tirs["GAME_DATE"].median()
    moities = {}
    for nom, masque in (("m1", tirs["GAME_DATE"] < coupure), ("m2", tirs["GAME_DATE"] >= coupure)):
        g = tirs[masque].groupby("PLAYER_ID")
        moities[nom] = pd.DataFrame({"tirs": g.size(), "smoe_tir": g["SMOE"].mean(),
                                     "fg": g[CIBLE].mean(), "xpts_tir": g["XPTS"].mean(),
                                     "pts_tir": g["POINTS"].mean()})
    d = moities["m1"].join(moities["m2"], lsuffix="_1", rsuffix="_2", how="inner")
    d = d[(d["tirs_1"] >= MIN_TIRS_MOITIE) & (d["tirs_2"] >= MIN_TIRS_MOITIE)]
 
    lignes = []
    for var, nom in (("smoe_tir", "SMOE par tir"), ("fg", "FG %"),
                     ("pts_tir", "Points par tir"), ("xpts_tir", "xPts par tir (sélection)")):
        r, p = pearsonr(d[f"{var}_1"], d[f"{var}_2"])
        rho, _ = spearmanr(d[f"{var}_1"], d[f"{var}_2"])
        lignes.append({"statistique": nom, "pearson": r, "p_valeur": p, "spearman": rho})
    return d, pd.DataFrame(lignes), coupure
 
 
# ================================================================ figures
def _style(ax):
    ax.grid(color="#e5e5e5")
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
 
 
def figure_top_bottom(j: pd.DataFrame, chemin: Path, n: int = 15) -> None:
    haut = j.sort_values("smoe_tir", ascending=False).head(n)
    bas = j.sort_values("smoe_tir").head(n).iloc[::-1]
    sel = pd.concat([haut, bas]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(sel) + 1.5))
    couleurs = [BLEU if v > 0 else ORANGE for v in sel["smoe_tir"]]
    y = np.arange(len(sel))
    ax.barh(y, sel["smoe_tir"], xerr=sel["smoe_ic"], color=couleurs, height=0.7,
            error_kw={"ecolor": GRIS, "lw": 1, "capsize": 2})
    ax.set_yticks(y, [f"{nm} ({int(t)} tirs)" for nm, t in zip(sel["nom"], sel["tirs"])], fontsize=8)
    ax.axvline(0, color=GRIS, lw=1)
    ax.axhline(n - 0.5, color=GRIS, lw=0.8, ls=":")
    ax.set_xlabel("SMOE par tir (points au-dessus d'un joueur moyen, par tir) — barres : IC à 95 %")
    ax.set_title(f"Top {n} et bottom {n} du SMOE par tir (minimum {MIN_TIRS} tirs)",
                 loc="left", fontweight="bold")
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_qualite_execution(j: pd.DataFrame, chemin: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(j["xpts_tir"], j["smoe_tir"], s=j["tirs"] / 12, color=BLEU, alpha=0.55,
               edgecolor="white", linewidth=0.5)
    ax.axhline(0, color=GRIS, lw=1)
    ax.axvline(j["xpts_tir"].mean(), color=GRIS, lw=1, ls="--")
    a_nommer = pd.concat([j.nlargest(6, "smoe_tir"), j.nsmallest(4, "smoe_tir"),
                          j.nlargest(3, "xpts_tir"), j.nsmallest(3, "xpts_tir")]).drop_duplicates()
    for _, r in a_nommer.iterrows():
        ax.annotate(r["nom"], (r["xpts_tir"], r["smoe_tir"]), fontsize=7.5, color="#191919",
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("xPts par tir — qualité des tirs choisis (sélection)")
    ax.set_ylabel("SMOE par tir — qualité de l'exécution")
    ax.set_title(f"Sélection de tirs contre exécution (minimum {MIN_TIRS} tirs ; "
                 f"taille = nombre de tirs)", loc="left", fontweight="bold")
    kw = dict(transform=ax.transAxes, fontsize=8.5, color=GRIS)
    ax.text(0.99, 0.98, "Bons tirs, bien exécutés", ha="right", va="top", **kw)
    ax.text(0.01, 0.98, "Tirs difficiles, bien exécutés", ha="left", va="top", **kw)
    ax.text(0.99, 0.02, "Bons tirs, mal exécutés", ha="right", va="bottom", **kw)
    ax.text(0.01, 0.02, "Tirs difficiles, mal exécutés", ha="left", va="bottom", **kw)
    _style(ax)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_stabilite(d: pd.DataFrame, res: pd.DataFrame, coupure, chemin: Path) -> None:
    a_tracer = [("smoe_tir", "SMOE par tir"), ("fg", "FG %"), ("xpts_tir", "xPts par tir (sélection)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    r_par = res.set_index("statistique")["pearson"]
    for ax, (var, nom) in zip(axes, a_tracer):
        x, y = d[f"{var}_1"], d[f"{var}_2"]
        ax.scatter(x, y, s=18, color=BLEU, alpha=0.6, edgecolor="white", linewidth=0.4)
        lim = (min(x.min(), y.min()), max(x.max(), y.max()))
        ax.plot(lim, lim, ls="--", color=GRIS, lw=1)
        pente, ordonnee = np.polyfit(x, y, 1)
        xs = np.linspace(*lim, 50)
        ax.plot(xs, pente * xs + ordonnee, color=ORANGE, lw=2)
        ax.set_title(f"{nom}  (r = {r_par[nom]:.2f})".replace(".", ","), loc="left",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel(f"1re moitié (avant le {coupure.date()})")
        ax.set_ylabel("2e moitié")
        _style(ax)
    fig.suptitle(f"Stabilité d'une moitié de saison à l'autre ({len(d)} joueurs, "
                 f"au moins {MIN_TIRS_MOITIE} tirs par moitié)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_avec_sans(j: pd.DataFrame, chemin: Path, rho: float) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(j["smoe_tir_sf"], j["smoe_tir"], s=18, color=BLEU, alpha=0.6,
               edgecolor="white", linewidth=0.4)
    lim = (min(j["smoe_tir_sf"].min(), j["smoe_tir"].min()),
           max(j["smoe_tir_sf"].max(), j["smoe_tir"].max()))
    ax.plot(lim, lim, ls="--", color=GRIS, lw=1)
    ax.set_xlabel("SMOE par tir — modèle SANS fatigue")
    ax.set_ylabel("SMOE par tir — modèle AVEC fatigue")
    ax.set_title(f"SMOE avec et sans fatigue (ρ de Spearman = {rho:.3f})".replace(".", ","),
                 loc="left", fontweight="bold")
    _style(ax)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_effet_fatigue(tirs: pd.DataFrame, chemin: Path) -> None:
    """Ajustement du xPts dû aux variables de fatigue : xPts(avec) − xPts(sans)."""
    t = tirs.assign(AJUST=tirs["XPTS"] - tirs["XPTS_SF"])
    t["MINUTES_TRANCHE"] = pd.cut(t["MINUTES_JOUEES"], [0, 6, 12, 18, 24, 30, 36, 60],
                                  labels=["0-6", "6-12", "12-18", "18-24", "24-30", "30-36", "36+"],
                                  include_lowest=True)
    t["B2B"] = t["BACK_TO_BACK"].map({0: "Non", 1: "Oui"})
    panneaux = [("MINUTES_TRANCHE", "Minutes jouées avant le tir"),
                ("JOURS_REPOS_CAT", "Jours de repos"), ("B2B", "Back-to-back")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (col, titre) in zip(axes, panneaux):
        g = t.groupby(col, observed=True)["AJUST"].agg(["mean", "std", "size"])
        ic = 1.96 * g["std"] / np.sqrt(g["size"])
        x = np.arange(len(g))
        ax.bar(x, g["mean"], yerr=ic, color=ORANGE, width=0.6,
               error_kw={"ecolor": GRIS, "lw": 1, "capsize": 3})
        ax.set_xticks(x, g.index.astype(str))
        ax.axhline(0, color=GRIS, lw=1)
        ax.set_title(titre, loc="left", fontsize=10, fontweight="bold")
        _style(ax)
        ax.grid(axis="x", visible=False)
        print(f"  {titre} : " + ", ".join(f"{i} {v:+.4f}" for i, v in g["mean"].items()))
    axes[0].set_ylabel("Ajustement moyen du xPts (points par tir)")
    fig.suptitle("Effet des variables de fatigue sur le xPts : xPts (avec fatigue) − xPts (sans fatigue)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
# ================================================================ programme
def main() -> None:
    for d in (RES_DIR, FIG_DIR):
        d.mkdir(exist_ok=True)
 
    tirs = charger_donnees()
    tirs["PLAYER_ID"] = tirs["PLAYER_ID"].astype(int)
    sauve = joblib.load(MOD_DIR / "boosting.joblib")
    params, n_arbres = sauve["params"], sauve["n_arbres"]
    print(f"{len(tirs):,} tirs, {tirs['GAME_ID'].nunique()} matchs, "
          f"{tirs['PLAYER_ID'].nunique()} joueurs | boosting : {n_arbres} arbres, {params}")
 
    print(f"\n1. xPts hors pli ({N_PLIS} plis par match)")
    print("  Avec fatigue :")
    tirs["P"] = xpts_hors_pli(tirs, True, params, n_arbres)
    print("  Sans fatigue :")
    tirs["P_SF"] = xpts_hors_pli(tirs, False, params, n_arbres)
 
    print("\n2. SMOE par tir")
    for s in ("", "_SF"):
        tirs["XPTS" + s] = tirs["P" + s] * tirs["VALEUR_TIR"]
        tirs["SMOE" + s] = tirs["POINTS"] - tirs["XPTS" + s]
    print(f"  Points moyens par tir : {tirs['POINTS'].mean():.4f}")
    print(f"  xPts moyen par tir    : {tirs['XPTS'].mean():.4f} (avec fatigue) | "
          f"{tirs['XPTS_SF'].mean():.4f} (sans fatigue)")
    print(f"  SMOE moyen de la ligue : {tirs['SMOE'].mean():+.4f} (attendu ≈ 0) ; "
          f"écart-type par tir : {tirs['SMOE'].std():.3f}")
    print(f"  Log loss hors pli globale : {log_loss(tirs[CIBLE], tirs['P']):.5f} (avec) | "
          f"{log_loss(tirs[CIBLE], tirs['P_SF']):.5f} (sans)")
    OUT_TIRS.parent.mkdir(parents=True, exist_ok=True)
    tirs.to_parquet(OUT_TIRS, index=False)
    print(f"  Sauvegardé : {OUT_TIRS}")
 
    print("\n3. Classement des joueurs")
    joueurs = par_joueur(tirs)
    sf = par_joueur(tirs, "_SF")[["xpts_tir", "smoe_tir", "smoe_total", "smoe_ic"]]
    joueurs = joueurs.join(sf.add_suffix("_sf"))
    joueurs = ajouter_noms(joueurs)
    joueurs["qualifie"] = joueurs["tirs"] >= MIN_TIRS
    q = joueurs[joueurs["qualifie"]].copy()
    ecart = (joueurs["pts_tir"] - joueurs["xpts_tir"] - joueurs["smoe_tir"]).abs().max()
    print(f"  {len(joueurs)} joueurs, dont {len(q)} avec au moins {MIN_TIRS} tirs "
          f"(contrôle pts/tir = xPts/tir + SMOE/tir : écart max {ecart:.1e})")
    print(f"  Joueurs qualifiés significativement AU-DESSUS de 0 (IC à 95 %) : "
          f"{((q['smoe_tir'] - q['smoe_ic']) > 0).sum()} ; EN DESSOUS : "
          f"{((q['smoe_tir'] + q['smoe_ic']) < 0).sum()} ; "
          f"attendus par hasard seul : ≈ {0.025 * len(q):.0f} de chaque côté")
    afficher_classement(q, f"TOP 15 — SMOE par tir (min. {MIN_TIRS} tirs)")
    afficher_classement(q, f"BOTTOM 15 — SMOE par tir (min. {MIN_TIRS} tirs)", croissant=True)
    afficher_classement(q, "TOP 10 — SMOE total sur la saison", n=10, colonne="smoe_total")
    r_sel, _ = pearsonr(q["xpts_tir"], q["smoe_tir"])
    print(f"\n  Corrélation entre sélection (xPts/tir) et exécution (SMOE/tir) : r = {r_sel:.2f}")
 
    print("\n4. Stabilité d'une moitié de saison à l'autre")
    d, res_stab, coupure = stabilite(tirs)
    print(f"  Coupure : {coupure.date()} ; {len(d)} joueurs avec au moins "
          f"{MIN_TIRS_MOITIE} tirs dans chaque moitié")
    print(res_stab.round(3).to_string(index=False))
 
    print("\n5. Avec ou sans fatigue")
    rho, _ = spearmanr(q["smoe_tir"], q["smoe_tir_sf"])
    q["diff_fatigue"] = q["smoe_tir"] - q["smoe_tir_sf"]
    print(f"  Corrélation de rang (Spearman) entre les deux classements : {rho:.4f}")
    print(f"  Différence de SMOE/tir (avec − sans) : moyenne {q['diff_fatigue'].mean():+.4f}, "
          f"écart-type {q['diff_fatigue'].std():.4f}, max |diff| {q['diff_fatigue'].abs().max():.4f}")
    top20_a = set(q.nlargest(20, "smoe_tir").index)
    top20_s = set(q.nlargest(20, "smoe_tir_sf").index)
    print(f"  Joueurs communs aux deux top 20 : {len(top20_a & top20_s)} / 20")
    if "min_par_match" in q:
        r_min, p_min = pearsonr(q["min_par_match"].fillna(q["min_par_match"].mean()),
                                q["diff_fatigue"])
        print(f"  Corrélation entre la différence et les minutes par match : r = {r_min:.2f} "
              f"(p = {p_min:.3g}) — négatif = la fatigue avantage les joueurs à faible temps de jeu")
    print("  Plus grands changements :")
    for _, r in q.reindex(q["diff_fatigue"].abs().sort_values(ascending=False).index).head(8).iterrows():
        mpm = f"{r['min_par_match']:.1f} min/match" if "min_par_match" in r else ""
        print(f"    {str(r['nom']):<26} avec {r['smoe_tir']:+.3f} | sans {r['smoe_tir_sf']:+.3f} "
              f"| diff {r['diff_fatigue']:+.3f}  {mpm}")
 
    print("\n6. Figures")
    figure_top_bottom(q, FIG_DIR / "19_top_bottom_smoe.png")
    figure_qualite_execution(q, FIG_DIR / "20_qualite_vs_execution.png")
    figure_stabilite(d, res_stab, coupure, FIG_DIR / "21_stabilite_smoe.png")
    figure_avec_sans(q, FIG_DIR / "22_smoe_avec_sans_fatigue.png", rho)
    figure_effet_fatigue(tirs, FIG_DIR / "23_effet_fatigue_xpts.png")
 
    joueurs.sort_values("smoe_tir", ascending=False).to_csv(RES_DIR / "smoe_joueurs.csv")
    res_stab.to_csv(RES_DIR / "smoe_stabilite.csv", index=False)
    print(f"\nSauvegardé : {RES_DIR / 'smoe_joueurs.csv'}, {RES_DIR / 'smoe_stabilite.csv'}")
 
 
if __name__ == "__main__":
    main()
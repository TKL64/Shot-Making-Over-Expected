"""
partie 9b - carte de tirs SMOE de joueurs choisis
projet SMOE

entrées : data/processed/shots_smoe.parquet     (étape 9)
          data/raw/shots_2025_26.parquet        (noms des joueurs)
          resultats/smoe_joueurs.csv            (rang de chaque joueur)
sorties : figures/24_carte_smoe_<joueur>.png    (une figure par joueur)
          figures/25_cartes_smoe_joueurs.png    (vue d'ensemble des joueurs)
          resultats/smoe_zone_joueurs.csv       (SMOE par zone et par famille de tirs)

utilisation :
    python src/carte_smoe.py
    python src/carte_smoe.py "Victor Wembanyama" "Stephen Curry"    # d'autre joueurs


Version du SMOE : AVEC fatigue par défaut (colonnes P, XPTS, SMOE), comme promis dans le
rapport préliminaire. L'option --sans-fatigue utilise les colonnes *_SF ; ses fichiers ont
le suffixe « _sf » pour ne pas écraser ceux de la version avec fatigue.
"""

import argparse
 
import unicodedata
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
 
TIRS_FILE = Path("data/processed/shots_smoe.parquet")
RAW_SHOTS = Path("data/raw/shots_2025_26.parquet")
JOUEURS_FILE = Path("resultats/smoe_joueurs.csv")
RES_DIR, FIG_DIR = Path("resultats"), Path("figures")
 
VERSION = ""             # "" = avec fatigue (défaut) ; "_SF" = sans fatigue (--sans-fatigue)
AUTRE = "_SF"            # l'autre version, affichée pour comparaison
LIBELLE = "avec fatigue"
SUFFIXE = ""             # suffixe des fichiers de sortie
JOUEURS_DEFAUT = ["Victor Wembanyama", "Dylan Harper", "Stephen Curry",
                  "Bilal Coulibaly", "Scottie Barnes", "Kawhi Leonard"]
MIN_TIRS_CLASSEMENT = 300
K_LISSAGE = 15           # lissage des hexagones : SMOE moyen tiré vers 0 quand il y a peu de tirs
TAILLE_GRILLE = 18       # hexagones d'environ 2,8 pi
MIN_TIRS_HEX = 5
BORNE_SMOE = 0.6         # échelle de couleur : de −0,6 à +0,6 point par tir
 
BLEU, ORANGE, GRIS, GRIS_CLAIR = "#257de0", "#f47230", "#666666", "#efefef"
CMAP_DIV = LinearSegmentedColormap.from_list("div", [ORANGE, GRIS_CLAIR, BLEU])
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", ["#eaf3fd", BLEU, "#0b3d7a"])
 
ZONES = {  # SHOT_ZONE_BASIC → libellé français (les deux coins sont regroupés)
    "Restricted Area": "Zone restreinte",
    "In The Paint (Non-RA)": "Raquette (hors zone restreinte)",
    "Mid-Range": "Mi-distance",
    "Left Corner 3": "3 pts de coin",
    "Right Corner 3": "3 pts de coin",
    "Above the Break 3": "3 pts au-dessus de l'arc",
}
ORDRE_ZONES = ["Zone restreinte", "Raquette (hors zone restreinte)", "Mi-distance",
               "3 pts de coin", "3 pts au-dessus de l'arc"]
 
 
# ================================================================ données
def normaliser(texte: str) -> str:
    """Minuscules sans accents, pour retrouver « Jokic » comme « Jokić »."""
    return unicodedata.normalize("NFKD", str(texte)).encode("ascii", "ignore").decode().lower()
 
 
def charger() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    tirs = pd.read_parquet(TIRS_FILE)
    tirs["PLAYER_ID"] = tirs["PLAYER_ID"].astype(int)
    tirs["ZONE"] = tirs["SHOT_ZONE_BASIC"].map(ZONES)
    brut = pd.read_parquet(RAW_SHOTS, columns=["PLAYER_ID", "PLAYER_NAME"])
    noms = brut.assign(PLAYER_ID=brut["PLAYER_ID"].astype(int)).groupby("PLAYER_ID")["PLAYER_NAME"].first()
    classement = pd.read_csv(JOUEURS_FILE, index_col=0) if JOUEURS_FILE.exists() else pd.DataFrame()
    return tirs, noms, classement
 
 
def trouver_joueur(requete: str, noms: pd.Series) -> int | None:
    mots = normaliser(requete).split()
    trouves = [pid for pid, nom in noms.items() if all(m in normaliser(nom) for m in mots)]
    if len(trouves) == 1:
        return trouves[0]
    if not trouves:
        print(f"  ⚠️ Aucun joueur trouvé pour « {requete} »")
    else:
        print(f"  ⚠️ Plusieurs joueurs pour « {requete} » : {[noms[p] for p in trouves]} — précise le nom")
    return None
 
 
# ================================================================ résumés
def resume_par(t: pd.DataFrame, colonne: str, ordre: list[str] | None = None) -> pd.DataFrame:
    g = t.groupby(colonne)
    r = pd.DataFrame({
        "tirs": g.size(),
        "fg": g["SHOT_MADE_FLAG"].mean(),
        "xfg": g["P" + VERSION].mean(),
        "smoe_tir": g["SMOE" + VERSION].mean(),
        "smoe_total": g["SMOE" + VERSION].sum(),
        "ecart_type": g["SMOE" + VERSION].std(),
    })
    r["part"] = r["tirs"] / r["tirs"].sum()
    r["ic95"] = 1.96 * r["ecart_type"].fillna(0) / np.sqrt(r["tirs"])
    if ordre:
        r = r.reindex([z for z in ordre if z in r.index])
    else:
        r = r.sort_values("tirs", ascending=False)
    return r[["tirs", "part", "fg", "xfg", "smoe_tir", "ic95", "smoe_total"]]
 
 
def afficher_resume(nom: str, t: pd.DataFrame, classement: pd.DataFrame, pid: int) -> None:
    smoe, ic = t["SMOE" + VERSION].mean(), 1.96 * t["SMOE" + VERSION].std() / np.sqrt(len(t))
    print(f"\n=== {nom} — {len(t):,} tirs (SMOE {LIBELLE}) ===")
    print(f"  FG % {t['SHOT_MADE_FLAG'].mean():.1%} | xFG % {t['P' + VERSION].mean():.1%} | "
          f"pts/tir {t['POINTS'].mean():.3f} | xPts/tir {t['XPTS' + VERSION].mean():.3f} | "
          f"SMOE/tir {smoe:+.3f} ± {ic:.3f} | SMOE total {t['SMOE' + VERSION].sum():+.1f}")
    autre = "sans fatigue" if VERSION == "" else "avec fatigue"
    print(f"  (comparaison : SMOE/tir {autre} = {t['SMOE' + AUTRE].mean():+.3f})")
    col_smoe, col_xpts = "smoe_tir" + VERSION.lower(), "xpts_tir" + VERSION.lower()
    if not classement.empty and col_smoe in classement:
        q = classement[classement["tirs"] >= MIN_TIRS_CLASSEMENT]
        if pid in q.index:
            rang = int((q[col_smoe] > q.loc[pid, col_smoe]).sum()) + 1
            rang_sel = int((q[col_xpts] > q.loc[pid, col_xpts]).sum()) + 1
            print(f"  Rang SMOE/tir : {rang} / {len(q)} | rang de la qualité des tirs (xPts/tir) : "
                  f"{rang_sel} / {len(q)}")
        else:
            print(f"  (moins de {MIN_TIRS_CLASSEMENT} tirs : hors classement)")
    for titre, r in (("Par zone", resume_par(t, "ZONE", ORDRE_ZONES)),
                     ("Par famille de tirs", resume_par(t, "FAMILLE_TIR"))):
        print(f"  {titre} :")
        for idx, x in r.iterrows():
            print(f"    {idx:<34}{x['tirs']:>5.0f} tirs ({x['part']:>5.1%})  FG {x['fg']:>5.1%}  "
                  f"xFG {x['xfg']:>5.1%}  SMOE/tir {x['smoe_tir']:>+6.3f} ± {x['ic95']:.3f}  "
                  f"total {x['smoe_total']:>+6.1f}")
 
 
# ================================================================ figures
def dessiner_terrain(ax, couleur="#999999", lw=1):
    """Demi-terrain NBA, coordonnées en dixièmes de pied, panier à l'origine."""
    for e in [
        patches.Circle((0, 0), radius=7.5, lw=lw, color=couleur, fill=False),
        patches.Rectangle((-30, -10), 60, 0, lw=lw, color=couleur),
        patches.Rectangle((-80, -47.5), 160, 190, lw=lw, color=couleur, fill=False),
        patches.Arc((0, 142.5), 120, 120, theta1=0, theta2=180, lw=lw, color=couleur),
        patches.Arc((0, 0), 80, 80, theta1=0, theta2=180, lw=lw, color=couleur),
        patches.Rectangle((-220, -47.5), 0, 140, lw=lw, color=couleur),
        patches.Rectangle((220, -47.5), 0, 140, lw=lw, color=couleur),
        patches.Arc((0, 0), 475, 475, theta1=22, theta2=158, lw=lw, color=couleur),
        patches.Rectangle((-250, -47.5), 500, 470, lw=lw, color=couleur, fill=False),
    ]:
        ax.add_patch(e)
    ax.set_xlim(-250, 250)
    ax.set_ylim(-47.5, 350)
    ax.set_aspect("equal")
    ax.axis("off")
 
 
def hex_frequence(ax, t: pd.DataFrame):
    return ax.hexbin(t["LOC_X"], t["LOC_Y"], gridsize=TAILLE_GRILLE, mincnt=1, bins="log",
                     extent=(-250, 250, -47.5, 422.5), cmap=CMAP_SEQ,
                     edgecolors="white", linewidths=0.4)
 
 
def hex_smoe(ax, t: pd.DataFrame):
    """SMOE moyen lissé par hexagone : somme / (n + K), donc tiré vers 0 quand n est petit."""
    return ax.hexbin(t["LOC_X"], t["LOC_Y"], C=t["SMOE" + VERSION],
                     reduce_C_function=lambda v: np.sum(v) / (len(v) + K_LISSAGE),
                     gridsize=TAILLE_GRILLE, mincnt=MIN_TIRS_HEX,
                     extent=(-250, 250, -47.5, 422.5), cmap=CMAP_DIV,
                     norm=TwoSlopeNorm(vmin=-BORNE_SMOE, vcenter=0, vmax=BORNE_SMOE),
                     edgecolors="white", linewidths=0.4)
 
 
def figure_joueur(nom: str, t: pd.DataFrame, chemin: Path) -> None:
    fig = plt.figure(figsize=(16, 5.6))
    grille = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.08)
 
    ax1 = fig.add_subplot(grille[0])
    hb1 = hex_frequence(ax1, t)
    dessiner_terrain(ax1)
    ax1.set_title("Où il tire (sélection)", loc="left", fontsize=11, fontweight="bold")
    cb1 = fig.colorbar(hb1, ax=ax1, orientation="horizontal", fraction=0.05, pad=0.02)
    cb1.set_label("Nombre de tirs (échelle log)", fontsize=8)
    cb1.outline.set_visible(False)
 
    ax2 = fig.add_subplot(grille[1])
    hb2 = hex_smoe(ax2, t)
    dessiner_terrain(ax2)
    ax2.set_title("Ce qu'il en fait (SMOE par tir, lissé)", loc="left", fontsize=11,
                  fontweight="bold")
    cb2 = fig.colorbar(hb2, ax=ax2, orientation="horizontal", fraction=0.05, pad=0.02)
    cb2.set_label("SMOE par tir : orange = sous un joueur moyen, bleu = au-dessus", fontsize=8)
    cb2.outline.set_visible(False)
 
    ax3 = fig.add_subplot(grille[2])
    r = resume_par(t, "ZONE", ORDRE_ZONES).iloc[::-1]
    y = np.arange(len(r))
    ax3.barh(y, r["smoe_tir"], xerr=r["ic95"], height=0.6,
             color=[BLEU if v > 0 else ORANGE for v in r["smoe_tir"]],
             error_kw={"ecolor": GRIS, "lw": 1, "capsize": 3})
    ax3.set_yticks(y, [f"{z}\n{int(n)} tirs ({p:.0%}) — FG {fg:.0%} / xFG {xfg:.0%}"
                       for z, n, p, fg, xfg in zip(r.index, r["tirs"], r["part"], r["fg"], r["xfg"])],
                   fontsize=8)
    ax3.axvline(0, color=GRIS, lw=1)
    ax3.set_xlabel("SMOE par tir (barres : IC à 95 %)", fontsize=9)
    ax3.set_title("SMOE par zone", loc="left", fontsize=11, fontweight="bold")
    ax3.yaxis.tick_right()
    ax3.grid(axis="x", color="#e5e5e5")
    ax3.set_axisbelow(True)
    for cote in ("top", "left"):
        ax3.spines[cote].set_visible(False)
 
    smoe = t["SMOE" + VERSION].mean()
    ic = 1.96 * t["SMOE" + VERSION].std() / np.sqrt(len(t))
    fig.suptitle(f"{nom} — {len(t):,} tirs | FG {t['SHOT_MADE_FLAG'].mean():.1%} | "
                 f"xPts/tir {t['XPTS' + VERSION].mean():.3f} | SMOE/tir {smoe:+.3f} ± {ic:.3f} | "
                 f"SMOE total {t['SMOE' + VERSION].sum():+.1f}  (modèle {LIBELLE})",
                 x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.savefig(chemin, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure sauvegardée : {chemin}")
 
 
def figure_ensemble(selection: list[tuple[str, pd.DataFrame]], chemin: Path) -> None:
    n = len(selection)
    colonnes = 3
    lignes = int(np.ceil(n / colonnes))
    fig, axes = plt.subplots(lignes, colonnes, figsize=(5.2 * colonnes, 4.6 * lignes))
    axes = np.atleast_1d(axes).ravel()
    hb = None
    for ax, (nom, t) in zip(axes, selection):
        hb = hex_smoe(ax, t)
        dessiner_terrain(ax)
        ax.set_title(f"{nom}\n{len(t):,} tirs, SMOE/tir {t['SMOE' + VERSION].mean():+.3f}",
                     loc="left", fontsize=10, fontweight="bold")
    for ax in axes[n:]:
        ax.axis("off")
    if hb is not None:
        cb = fig.colorbar(hb, ax=axes.tolist(), orientation="horizontal", fraction=0.03, pad=0.03)
        cb.set_label("SMOE par tir (lissé) : orange = sous un joueur moyen, bleu = au-dessus")
        cb.outline.set_visible(False)
    fig.suptitle(f"Cartes de tirs SMOE (modèle {LIBELLE})", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.savefig(chemin, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure sauvegardée : {chemin}")
 
 
# ================================================================ programme
def slug(nom: str) -> str:
    return "_".join(normaliser(nom).replace(".", "").replace("'", "").split())
 
 
def main() -> None:
    global VERSION, AUTRE, LIBELLE, SUFFIXE
    parseur = argparse.ArgumentParser(description="Cartes de tirs SMOE")
    parseur.add_argument("joueurs", nargs="*", help="noms de joueurs (défaut : les 6 du rapport)")
    parseur.add_argument("--sans-fatigue", action="store_true",
                         help="utiliser le SMOE du modèle sans fatigue (colonnes *_SF)")
    args = parseur.parse_args()
    if args.sans_fatigue:
        VERSION, AUTRE, LIBELLE, SUFFIXE = "_SF", "", "sans fatigue", "_sf"
    print(f"Version du SMOE : {LIBELLE}")
 
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    requetes = args.joueurs or JOUEURS_DEFAUT
    tirs, noms, classement = charger()
 
    selection, lignes_csv = [], []
    for requete in requetes:
        pid = trouver_joueur(requete, noms)
        if pid is None:
            continue
        t = tirs[tirs["PLAYER_ID"] == pid]
        nom = noms[pid]
        if len(t) < 100:
            print(f"  ⚠️ {nom} n'a que {len(t)} tirs : la carte sera très bruitée")
        afficher_resume(nom, t, classement, pid)
        figure_joueur(nom, t, FIG_DIR / f"24_carte_smoe_{slug(nom)}{SUFFIXE}.png")
        selection.append((nom, t))
        for type_, col, ordre in (("zone", "ZONE", ORDRE_ZONES), ("famille", "FAMILLE_TIR", None)):
            r = resume_par(t, col, ordre).reset_index().rename(columns={col: "categorie"})
            r.insert(0, "type", type_)
            r.insert(0, "joueur", nom)
            lignes_csv.append(r)
 
    if selection:
        figure_ensemble(selection, FIG_DIR / f"25_cartes_smoe_joueurs{SUFFIXE}.png")
        chemin_csv = RES_DIR / f"smoe_zones_joueurs{SUFFIXE}.csv"
        pd.concat(lignes_csv).to_csv(chemin_csv, index=False)
        print(f"Sauvegardé : {chemin_csv}")
 
 
if __name__ == "__main__":
    main()
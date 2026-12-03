# Planifier, puis apprendre : recharge V2G sous la limite du transformateur

Projet final IFT6162 (Université de Montréal / Mila). Un parking de 10 bornes bidirectionnelles partage un
transformateur de 50 kW avec le bâtiment et des panneaux solaires. Toutes les 15 minutes, un contrôleur choisit la
puissance de chaque voiture (charge, attente ou revente au réseau) : il paie l'électricité et l'usure des batteries,
chaque conducteur doit partir avec son énergie, et la limite du transformateur doit tenir.

Ce dépôt contient trois approches sur le même simulateur (EV2Gym, `config_rl.yaml`) :

- **MPC souple avec usure** (`ml_empc.py`) : programme mixte en nombres entiers qui planifie 6 h 15 à l'avance avec
  les seules prévisions et l'heure de départ annoncée des voitures branchées (sans voir les arrivées futures).
  Échéances et limite du transformateur sont des contraintes souples : le problème a toujours une solution.
- **MPC amorti** (`amortize.py`) : deux réseaux de neurones (un classifieur pour le mode charge / attente / revente,
  un régresseur pour la puissance) entraînés à imiter le MPC, suivis d'une couche de sécurité à base de règles qui
  fait respecter la limite du transformateur et les départs, sans optimisation en ligne.
- **PPO** (`train_ppo_*.py`, détaillé plus bas) : apprentissage par essais et erreurs avec couche de sécurité.

## Résultats (journées 1000–1099)

Moyenne par journée sur 100 journées de test (fichiers de `results/mpc/` et `eval_rl.py`) :

| Contrôleur | Coût €/jour | Électricité € | Usure € | Non livré kWh/jour | Au-dessus de la limite kWh/jour | Temps de décision (P95) |
|---|---|---|---|---|---|---|
| Charge au plus vite + couche de sécurité | 28,52 | 19,21 | 9,31 | 1,13 | 0,00 | < 1 ms |
| MPC natif d'EV2Gym (voit les arrivées futures) | 41,91 | 9,13 | 32,79 | 18,54 | 0,00 | 828 ms |
| PPO v3 + couche de sécurité | 28,39 | 15,28 | 13,10 | 5,94 | 0,00 | – |
| **MPC souple avec usure** | **26,14** | 15,53 | 10,62 | **0,00** | 0,00 | 47 ms |
| **MPC amorti + couche de sécurité** | **26,60** | 16,83 | 9,76 | 0,23 | 0,00 | 4,6 ms |
| MPC amorti sans couche | 24,14 | 14,68 | 9,46 | 8,19 | 13,31 | 4,3 ms |

Coût = électricité achetée − revendue + usure des batteries (modèle de dégradation d'EV2Gym, 120 €/kWh de capacité,
fin de vie à 20 % de capacité perdue). Le MPC souple coûte 2,38 €/jour de moins que la charge au plus vite avec couche
(intervalle de confiance à 95 % : ± 0,77 €) ; la politique amortie garde 81 % de cette économie. Les poids du MPC ont
été réglés sur ces journées ; sur les journées 2000–2099, jamais vues, son économie face à la charge au plus vite
sans couche est la même (3,19 contre 3,23 €/jour). La politique
amortie est entraînée sur les journées 0–89 et validée sur 90–99.

## Reproduction de l'article EV2Gym (version 1.0)

Avant de changer quoi que ce soit, nous avons reproduit la Table VII de l'article EV2Gym (Orfanoudakis et al.,
[arXiv 2404.01849](https://arxiv.org/abs/2404.01849), « V2G profit maximization with loads ») avec le code de la
version 1.0 d'EV2Gym, dans le dépôt
[RoyannLee/EV-charging-and-vehicle-to-grid-1.0-](https://github.com/RoyannLee/EV-charging-and-vehicle-to-grid-1.0-)
(config `V2GProfitPlusLoads.yaml` de la 1.0 : 10 bornes, transformateur de 50 kW, revente ×1,2). Depuis la racine de ce dépôt :

```bash
python evaluator.py --config_file ev2gym/example_config_files/V2GProfitPlusLoads.yaml --n_test_cycles 50
```

Moyenne ± écart-type par journée (article : 100 journées ; nous : 50 journées tirées au hasard, donc pas les mêmes) :

| Algorithme | Source | Profit (€) | Satisfaction (%) | Chargé (kWh) | Déchargé (kWh) | Surcharge transfo | Qlost (×10⁻³) |
|---|---|---|---|---|---|---|---|
| AFAP (charge au plus vite) | article | −23,4 ± 6,4 | 100 | 109 ± 29 | 0 | 138 ± 86 | 0,40 ± 0,09 |
| | nous | −23,1 ± 6,3 | 100 | 107 ± 29 | 0 | 167 ± 107 | 0,46 ± 0,12 |
| ALAP (charge au plus tard) | article | −25,2 ± 7,1 | 100 | 109 ± 29 | 0 | 106 ± 78 | 0,38 ± 0,09 |
| | nous | −24,8 ± 6,8 | 100 | 107 ± 29 | 0 | 124 ± 77 | 0,44 ± 0,12 |
| Optimal (Gurobi, connaît toute la journée) | article | +3,7 ± 6,1 | 100 | 578 ± 135 | 469 ± 117 | 4 ± 12 | 1,45 ± 0,35 |
| | nous | +4,1 ± 5,5 | 100 | 587 ± 130 | 480 ± 109 | 2 ± 6 | 1,78 ± 0,41 |

## MPC et politique amortie : utilisation

Installation comme plus bas, puis `pip install scikit-learn joblib gurobipy` (le MPC demande une licence Gurobi,
gratuite pour les universitaires). Depuis la racine du dépôt :

```bash
# MPC souple, MPC natif et charge au plus vite sur les journées 1000-1099
python evaluation2.py --start-seed 1000 --n-seeds 100 --controllers afap,native,proposed

# politique amortie, avec et sans couche de sécurité
python evaluation2.py --start-seed 1000 --n-seeds 100 --controllers amortized,amortized_raw --model models/policy_r0.joblib

# réentraîner la politique : décisions du MPC sur 0-99, validation sur 90-99
python amortize.py collect --seeds 0-99 --out data/round0
python amortize.py train --data data/round0 --val-seeds 90-99 --out models/policy_r0.joblib
```

Autres options de `evaluation2.py` : `--seeds 1079,1012` pour une liste de journées, `--horizons 1,6,12,25` pour
l'étude d'horizon, `--save-traj` pour enregistrer les trajectoires pas à pas.

| Fichier | Rôle |
|---|---|
| `ml_empc.py` | MPC souple avec usure (`DegradationAware_eMPC_V2G`) |
| `amortize.py` | variables d'entrée, entraînement et couche de sécurité de la politique amortie (`AmortizedPolicy`) |
| `evaluation2.py` | banc d'essai : mêmes journées pour tous les contrôleurs, comparaisons appariées |
| `models/policy_r0.joblib` | politique amortie utilisée pour les résultats |
| `results/mpc/` | résultats par journée (`_episodes`), résumés et comparaisons appariées, journées 1000–1099 |

---

## Partie PPO : recharge de véhicules électriques avec usure de la batterie

Projet basé sur [EV2Gym](https://github.com/StavrosOrf/EV2Gym) 2.0 (Orfanoudakis et al., [arXiv 2404.01849](https://arxiv.org/abs/2404.01849)).
Des agents PPO gèrent la recharge d'un parking de 10 bornes : coût de l'électricité + usure des batteries,
sous la limite du transformateur. La documentation d'origine d'EV2Gym est dans `README_EV2Gym.md`.

## Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| `ev2gym/example_config_files/config_rl.yaml` | configuration du projet |
| `ev2gym/rl_agent/reward.py` | récompenses `recompense_v2g`, `recompense_v2g_dense`, `recompense_v4` |
| `ev2gym/rl_agent/degradation.py` | usure de la batterie en euros |
| `ev2gym/rl_agent/etat.py` | observation de l'agent |
| `ev2gym/securite.py` | couche de sécurité (transformateur + départs) |
| `train_ppo_*.py` | un script d'entraînement par agent |
| `eval_rl.py` | évaluation de tous les agents |

Corrections du simulateur : `get_how_overloaded()` dans `transformer.py`, graine des charges dans `ev2gym_env.py`.

## Les agents

| Script | Agent | Description |
|---|---|---|
| `train_ppo_court.py` | `ppo_court` | essai court, sans couche |
| `train_ppo_sans_couche.py` | `ppo_sans_safety` | sans couche de sécurité |
| `train_ppo_v1.py` | `ppo_safe` | avec couche |
| `train_ppo_v2.py` | `ppo_safe_v2` | avec couche, réglages PPO stabilisés |
| `train_ppo_v3.py` | `ppo_safe_v3` | comme v2, usure payée à chaque pas |
| `train_ppo_v4.py` | `ppo_safe_v4` | avec couche, nouveaux poids de la récompense |
| `train_ppo_g2v.py` | `ppo_g2v` | comme v4, sans revente (recharge seule) |

## Installation

```bash
pip install -e . --no-deps
pip install numpy pandas pyyaml gymnasium matplotlib networkx pandapower multicopula stable-baselines3
```

## Lancer

Depuis la racine du dépôt :

```bash
python train_ppo_g2v.py   # entraîne un agent -> results/ppo_g2v.zip
python eval_rl.py         # évalue tous les agents sur 100 journées -> results/eval_rl_revente_1.0.csv
```

Pour tester une revente plus chère, mettre `discharge_price_factor: 1.2` dans `config_rl.yaml` et relancer `eval_rl.py`.

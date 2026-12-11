# Risque de crédit : score d'octroi, capital Bâle et provisions IFRS 9

Ce projet suit la chaîne complète du risque de crédit dans une banque de détail : estimer la probabilité de défaut de chaque emprunteur, classer les dossiers, fixer un seuil d'acceptation, puis calculer le capital réglementaire et la provision comptable. Il s'appuie sur le jeu public German Credit (UCI), qui décrit 1 000 crédits à la consommation dont 30 % ont fait défaut.

**Outils** : Python (pandas, scikit-learn, scipy, matplotlib).

## Le modèle de score

Une régression logistique estime la probabilité de défaut (PD) à partir de 18 caractéristiques : solde du compte courant, durée et montant du crédit, historique de remboursement, épargne, ancienneté dans l'emploi, etc. Le sexe et la nationalité ont été écartés, car ils ne peuvent légalement fonder un refus de crédit. Le modèle est estimé sur 70 % des dossiers et évalué sur les 30 % restants, qu'il n'a jamais vus.

Sur cet échantillon de test, l'AUC atteint 0,79, soit un Gini de 0,59 et un KS de 0,49, des valeurs habituelles pour un score de crédit à la consommation. L'écart avec l'échantillon d'apprentissage (AUC de 0,82) reste faible, ce qui indique que le modèle ne surapprend pas. Les durées longues et les taux d'effort élevés augmentent le risque, alors qu'un compte courant bien tenu et un bon historique le réduisent.

![ROC](sorties/1_roc.png)

## La grille de score

Chaque PD est convertie en points, selon la convention des banques : 600 points pour une cote de 50 bons payeurs pour un mauvais, et 20 points de plus chaque fois que la cote double. Les dossiers sont ensuite répartis en cinq classes. Le taux de défaut observé passe de 68 % dans la classe la plus risquée à environ 10 % dans les deux meilleures, ce qui montre que les PD prédites sont bien calibrées. Avec 60 dossiers par classe, l'inversion entre les classes A et B relève du hasard de l'échantillon.

![Classes de risque](sorties/2_classes_de_risque.png)

## Le seuil d'octroi

En supposant une marge de 4 % par an sur les bons dossiers et une perte de 45 % du montant sur les mauvais, le résultat est maximal quand la banque accepte les dossiers dont la PD est inférieure à 21 %, soit 45 % des demandes. L'échantillon German Credit surreprésente les défauts, ce qui explique ce taux d'acceptation bas.

![Seuil d'octroi](sorties/3_seuil_octroi.png)

## Capital et provisions

La formule de Bâle III pour la clientèle de détail (approche IRB, CRR article 154) donne l'exigence de fonds propres par euro prêté, à partir de la PD et d'une perte en cas de défaut de 45 %. Pour les crédits de l'échantillon de test, les actifs pondérés atteignent 95 % de l'encours. Le capital exigé baisse pour la classe la plus risquée, ce qui peut surprendre mais suit la logique de Bâle : le capital couvre la perte inattendue, alors que la perte attendue, très élevée dans cette classe, relève de la provision. La provision IFRS 9 à un an (PD × LGD × exposition) s'élève à 162 k€, dont plus de la moitié pour la seule classe E.

Le détail se trouve dans `sorties/grille_capital_provisions.csv`.

## Limites

Le jeu de données est ancien (Allemagne, années 1990) et petit. Un modèle bancaire réel regrouperait les variables en classes (WoE), validerait la stabilité du score dans le temps et distinguerait les stades IFRS 9 (perte à un an en stade 1, à maturité en stade 2).

## Reproduire

```
pip install -r requirements.txt
python analyse.py
```

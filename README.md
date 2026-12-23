# Prédire les réactions lors des questions au gouvernement à l'assemblée nationale

Texte d'une question au gouvernement (autrement dit, sans connaitre le nom ou le groupe du député) => quels groupes politiques réagiront positivement (e.g. applaudissements) ou négativement (e.g. exclamations, protestations, huées)

## Tâches

### 1. Pré-traitement de Données

L'archive des comptes rendus de la 17e législature depuis juillet 2024. Chaque question au gouvernement est un `<point>` de niveau 2 (`code_grammaire="QG_1_1"`).

Il y a 11 groupes (Dem, DR, EcoS, EPR, GDR, HOR, LFI-NFP, LIOT, RN, SOC, UDR), deux labels binaires pour chaque groupe (réaction positive et réaction négative), soit 22 labels par question.

Il faut parser le XML pour extraire, pour chauque exemple :

- Du texte de la première intervention du député, sans les didascalies ni les interruptions d'autres députés (passages en `<italique>` ).

- Des didascalies placées dans cette intervention ou juste après. Par exemple la didascalie `<italique>(Applaudissements sur les bancs du groupe HOR. – Huées sur plusieurs bancs du groupe RN.)<\italique>`.

- Les identifieurs, orateurs, dates, etc, données qui semblent utiles.

Vérifier et traiter/discuter avec le groupe les cas :
- Didascalies manquantes ou ambiguës.
- Exemples en double.
- Enregistrements XML mal formés ou incomplets.

Les données avant septembre 2026 sont utilisées pour l'entraînement et la validation, le reste pour le test.

Vérifier pas de data leakage.

Documentation les traitements/décisions fait et les résultats de cette étape pour les prochaines étapes. Rédiger cette partie dans le rapport.

### 2.1 Des didascalies aux labels

Il faut définir d'abord :
- Comment identifier les réactions positives et négatives.
- Comment traiter plusieurs réactions d'un même groupe.
- Choisir des modèles HuggingFace.

Créer automatiquement les labels d'entraînement avec un décodeur qui convertit chaque didascalie des comptes rendus en labels. Deux approches doivent être testées :
- une approche générative (i.e. générer directement le dictionnaire JSON des labels) ;
- une approche sans génération exploitant uniquement la distribution prédite pour le prochain token (le label) (e.g. un prompt avec une amorce de réponse). Décider sur le threshold et traiter les cas labels multi-token (s'il existe).

Pour ces 2 approches, des stratégies de prompting 0-shot et few-shot doivent être évaluées et comparées. Différentes configurations peuvent être testés sur l'ensemble d'entrainement.

Parser, valider, et traiter les sorties des modèles. Un exemple est formé :

- Du texte de la première intervention du député, sans les didascalies ni les interruptions d'autres députés (passages en `<italique>` ).

- Des labels déduits des didascalies placées dans cette intervention ou juste après. Par exemple la didascalie `<italique>(Applaudissements sur les bancs du groupe HOR. – Huées sur plusieurs bancs du groupe RN.)<\italique>` donne les labels {"HOR" : "réaction positive", "RN" : "réaction négative, "Dem" : "aucune réaction" ...}.

Documentation les traitements/décisions fait et les résultats de cette étape pour les prochaines étapes. Rédiger cette partie dans le rapport.

### 2.2 Évaluation des labels

Évaluer les 4 approches (Précision, recall, F1) avec un sous-ensemble de réference annoté manuellement. Comparer, analyser des erreurs et choisir le meilleur. Tout sur l'ensemble validation.

Vérifier des labels :
- Valider des labels (validité, 22 labels par question, ).
- Classes équilibrées ?

Output le jeu de données labelisé finale.

Documentation les traitements/décisions fait et les résultats de cette étape pour les prochaines étapes. Rédiger cette partie dans le rapport.

### 3.1 Classification multi-labels
Choisir 2 encodeurs HuggingFace français (compatible avec LoRA et constraintes de notebook), dont CamemBERTav2 (almanach/camembertav2-base), sont spécialisés pour prédire les 22 labels à partir du texte de la question, avec les labels produits.

La spécialisation doit être réalisée avec LoRA. Leurs performances doivent être évaluées et comparées selon
plusieurs indicateurs adaptés à la tâche.

Il faut :
- Traiter l'équilibrité des classes si nécessaire.
- Tokenizer les questions,
- 22 labels -> vecteurs.
- Ajouter un tête de classification multi-label avec sigmoid et BCE.
- LoRA.
- Hyperparamètre tuning : Padding, truncation, batch size, learning rate, num epochs, optimizer, LoRA (`r, alpha, dropout, target modules`).
- Choisir le meilleur et le sauvegarder.

Documentation les traitements/décisions fait, bref descriptions des architectures, paramètres des modèles et les résultats de cette étape pour les prochaines étapes. Rédiger cette partie dans le rapport.

### 3.2 Évaluations des modèles

Évaluer les modèles sous les même conditions, comparer temps d'entrainement, GPU, latence d'inference, classification performance (Micro/Macro F1, per-label/per-group Précision, Recall, F1) sur le test set.

Il faut identifier les étiquettes fréquemment mal classées, les faux positifs et les faux négatifs, l'impact du déséquilibre des classes, les groupes pour lesquels les prédictions sont les plus difficiles, les relations entre les thématiques des questions et les réactions, les questions ambiguës et complexes. Conclusion sur la comparaison des modèles.

Documentation les traitements/décisions fait et les résultats de cette étape. Rédiger cette partie dans le rapport.


## Livrables et Constraintes
Modèles téléchargés depuis HuggingFace et exécutés dans le notebook, sans aucune API externe.

Livrables. Un notebook structuré mêlant cellules de textes et cellules de tout le code, pré-exécuté avec toutes les sorties visibles ; les labels de l'étape 1 sérialisés ; un rapport de 4 pages maximum (intro et objective, conclusion, limites, et amélioration potentielle,...).

## Random shit

- Set up Google Colab notebook with an NVIDIA T4 GPU (15 GB VRAM).
- [ ] Install required Python libraries.
  - [ ] `transformers`
  - [ ] `datasets`
  - [ ] `peft`
  - [ ] `torch`
  - [ ] `accelerate`
  - [ ] `lxml`
  - [ ] `scikit-learn`
  - [ ] `evaluate`
- [ ] Verify Hugging Face model access.
- [ ] Define a common data format for all pipeline stages.


1. **Stage 1 terminology:** The description seems to mix two tasks: generating labels from stage directions and specializing an encoder from question text. I interpret the first as weak-label generation and the second as the actual predictive task.
2. **Next-token probabilities:** This approach needs careful implementation because group names and reaction labels may consist of multiple tokens. You cannot necessarily compare the probability of just one token.
3. **Training labels:** The project explicitly requires labels generated by the decoder. Keep a manually annotated subset for evaluation, rather than treating the decoder's own output as ground truth when measuring its performance.

**One important distinction:** Stage 1 is about extracting reactions from historical records; Stage 2 is about predicting reactions to unseen questions. The final system's main purpose is Stage 2.
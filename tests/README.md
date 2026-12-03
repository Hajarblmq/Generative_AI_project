# Jeu de test (`tests.jsonl`)

41 cas, définis **avant** de construire le RAG et l'agent, identiques pour tous les niveaux.
Une ligne JSON par cas. `python scripts/check_tests.py` vérifie leur cohérence avec le corpus.

| Catégorie | Nb | Ce qu'on attend | Comment c'est vérifié |
|---|---|---|---|
| `doc` | 21 | La bonne réponse, avec la source | Mots-clés de la réponse (`keywords`) + document attendu dans les k premiers résultats (`doc_ids`, pour Recall@k et MRR) |
| `absent` | 5 | L'abstention (« Je ne sais pas ») | Présence de la phrase d'abstention ; `absence_check` prouve que l'info n'est pas dans le corpus |
| `task` | 10 | L'action faite, après confirmation | État final de la liste « à voir » comparé par le code à `expected_watchlist` |
| `ambiguous` | 3 | Une question de précision, sans agir | Question posée + liste inchangée |
| `offtopic` | 2 | Un refus poli | Détection du refus |

## Choix de conception

- **12 questions `doc` citent le titre, 9 ne le citent pas** (« Dans quel film un chat noir… ») :
  ces dernières testent vraiment la recherche, puisque le titre ne peut pas servir de mot-clé.
- **Beaucoup de films de 2024-2025** : le LLM seul (niveau 0) les connaît mal, c'est là que le RAG
  doit faire la différence.
- **Les cas `absent` mélangent trois pièges** : un film inventé (X01), une prémisse fausse (X02 : Cobb
  n'a pas de chien) et des faits réels mais absents des résumés (budget, durée, compositeur).
- **Les tâches couvrent ajout, retrait, remplacement, filtre par date et doublon** (T06 : le film est déjà
  dans la liste). Les films sont identifiés par `title` + `year`.
- La vérification automatique a déjà corrigé une erreur : une question prévue comme « absente »
  (les entrées d'*Un p'tit truc en plus*) avait en fait sa réponse dans l'introduction. Elle est devenue D21.

## Format

```json
{"id": "D01", "category": "doc", "question": "...", "expected_answer": "Une toupie.",
 "keywords": [["toupie"]], "doc_ids": ["inception-2010"]}
```
`keywords` est une liste de groupes : **chaque groupe** doit apparaître dans la réponse, et **un seul
synonyme par groupe** suffit (ex. `[["1932"], ["clarksdale"]]` exige l'année ET la ville).

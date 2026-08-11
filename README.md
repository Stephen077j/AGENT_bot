# 📚 Chatbot RAG — questions/réponses ancrées dans vos documents

Un chatbot qui répond **uniquement** à partir des documents que vous lui
fournissez (PDF, `.txt`, `.md`), **cite les passages exacts** sur lesquels il
s'appuie, et **dit clairement qu'il ne sait pas** quand l'information n'est
pas dans le corpus.

Tourne intégralement en local avec [Ollama](https://ollama.com) (aucun coût,
aucune donnée qui sort de la machine), ou bascule sur l'API Anthropic en
changeant une ligne du `.env`.

---

## Démo

<!-- ▶︎ PLACEZ VOTRE CAPTURE ICI : enregistrez un GIF ou un PNG dans docs/
     puis décommentez la ligne ci-dessous (le dossier docs/ existe déjà). -->
<!-- ![Démo du chatbot RAG](docs/demo.gif) -->

_Capture à ajouter : `docs/demo.gif`._

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                # Windows : copy .env.example .env
python ingest.py                                    # indexe tout ce qui est dans data/
streamlit run app.py
```

Un document d'exemple (`data/exemple.md`) est fourni : après ces cinq lignes,
essayez « _Combien de jours de télétravail par semaine ?_ » puis une question
hors-sujet pour vérifier que le bot refuse honnêtement de répondre.

Prérequis Ollama (mode par défaut) : `ollama pull llama3.1:8b` puis
`ollama serve`. Pour utiliser Claude à la place, mettez `LLM_PROVIDER=anthropic`
et `ANTHROPIC_API_KEY=...` dans `.env` — aucun serveur local n'est alors requis
pour la génération (les embeddings, eux, restent locaux).

---

## Choix d'architecture

### LangChain plutôt que LlamaIndex

LlamaIndex démarre plus vite (`VectorStoreIndex.from_documents()` en trois
lignes) mais c'est précisément ce qui pose problème ici : ses abstractions
masquent l'étape de retrieval, et dès qu'on veut **seuiller la pertinence** et
**remonter le texte exact des passages cités**, on doit descendre dans ses
internals. LangChain expose ces primitives directement
(`similarity_search_with_relevance_scores`), et son découpage en petits
paquets indépendants (`langchain-core`, `langchain-chroma`,
`langchain-anthropic`, `langchain-ollama`) permet de changer de provider sans
toucher au reste — exactement ce qu'il faut pour un projet qui doit tourner
aussi bien en local qu'avec une API.

### ChromaDB

Persistance sur simple dossier, aucun serveur à administrer, aucun compte à
créer. `pip install` et c'est opérationnel. La collection est créée en
**distance cosinus** (`hnsw:space=cosine`) et non en L2 par défaut : c'est ce
qui rend les scores de similarité interprétables dans `[0, 1]` et donc
comparables à un seuil fixe. Avec la métrique L2, `RELEVANCE_THRESHOLD`
n'aurait aucun sens.

### Chunking : 1000 caractères, overlap 150

Le comptage se fait en **caractères et non en tokens**, pour ne pas dépendre
du tokenizer d'un modèle particulier (le projet doit fonctionner avec Llama
comme avec Claude). 1000 caractères ≈ 250 tokens : assez large pour qu'un
paragraphe garde son sens, assez court pour qu'un passage cité reste lisible
tel quel dans l'interface.

L'overlap de 150 (~15 %) couvre le cas d'une réponse à cheval sur deux
chunks. En dessous de 10 % on perd ces réponses ; au-delà de 25 % on gonfle
l'index sans gain mesurable. Les deux valeurs sont dans
[`rag/config.py`](rag/config.py) et surchargeables par `.env` — jamais en dur
ailleurs dans le code.

### Comment le bot évite d'inventer

Trois garde-fous empilés, du moins au plus coûteux :

1. **Seuil de pertinence.** Les passages sous `RELEVANCE_THRESHOLD` sont
   écartés. Si tous le sont, le pipeline répond « je ne trouve pas » **sans
   même appeler le LLM** : le refus est déterministe et ne coûte rien.
2. **Jeton sentinelle.** Si du contexte existe mais ne répond pas à la
   question, le prompt impose au modèle de renvoyer exactement
   `INFORMATION_ABSENTE`. Le pipeline détecte ce jeton et le remplace par un
   message lisible, sans source.
3. **Citations obligatoires.** Les extraits sont numérotés `[1] [2] …` dans le
   prompt ; la réponse est reparsée pour n'afficher que les passages
   réellement cités. Si le modèle a oublié de citer, on affiche l'ensemble des
   passages retenus — une réponse n'est jamais présentée sans ses sources.

### Un piège d'API à connaître (Claude)

`temperature`, `top_p` et `top_k` ont été **retirés** sur Claude Opus 5 : les
envoyer renvoie une **erreur 400**. Beaucoup d'exemples RAG écrivent pourtant
`ChatAnthropic(..., temperature=0)`. Le code ne les passe donc pas et le
comportement est piloté par le prompt — voir le commentaire dans
[`rag/llm.py`](rag/llm.py).

Corollaire : le raisonnement étendu étant actif par défaut sur ce modèle, la
réponse arrive sous forme de **liste de blocs typés** et non de chaîne. Un
`str(response.content)` renverrait la représentation Python de la liste ;
`message_text()` extrait proprement les blocs `text`.

### Embeddings toujours locaux

Anthropic ne propose pas d'API d'embeddings. Cette couche est donc locale quel
que soit le LLM : **FastEmbed** par défaut (ONNX, ni PyTorch ni serveur, modèle
téléchargé une fois puis mis en cache) ou **Ollama** si vous préférez tout
centraliser. Le modèle par défaut est multilingue, car les modèles `-en-`
usuels dégradent nettement le rappel sur un corpus francophone.

### Réindexation idempotente

Chaque chunk reçoit un identifiant `sha256(source | position | contenu)`.
Relancer `python ingest.py` sur un fichier inchangé réécrit les mêmes
identifiants (upsert) au lieu de dupliquer les chunks. Si le contenu change,
l'identifiant change et le chunk est remplacé.

---

## Structure

```
├── ingest.py          # CLI d'indexation (data/ → chunks → embeddings → Chroma)
├── app.py             # UI Streamlit — zéro logique RAG, appelle rag/
├── rag/
│   ├── config.py      # toutes les constantes réglables
│   ├── loaders.py     # lecture PDF/txt/md, un try/except par fichier
│   ├── chunking.py    # découpage + identifiants déterministes
│   ├── embeddings.py  # FastEmbed | Ollama
│   ├── vectorstore.py # ChromaDB persistant, métrique cosinus
│   ├── llm.py         # Ollama | Anthropic + extraction du texte
│   ├── prompts.py     # consigne d'ancrage et de citation
│   └── pipeline.py    # retrieval → filtrage → génération → Answer
└── tests/             # chunking, retrieval, format de réponse
```

## Utilisation

```bash
python ingest.py                       # indexe tout data/
python ingest.py --reset               # vide l'index puis réindexe
python ingest.py --path mes/notes.md   # un fichier précis (répétable)
python ingest.py --chunk-size 1500 --chunk-overlap 200
pytest                                 # lance les tests
```

L'interface permet aussi de déposer des fichiers directement : ils sont
enregistrés dans `data/` puis indexés.

---

## Limites connues

- **Tableaux dans les PDF.** L'extraction (`pypdf`) linéarise le texte : un
  tableau devient une suite de cellules sans structure, et les colonnes se
  mélangent. Un corpus principalement tabulaire donnera de mauvaises réponses.
  Il faudrait `pdfplumber` ou `unstructured` pour ce cas.
- **Aucune OCR.** Un PDF scanné (image sans couche texte) est détecté et
  rejeté avec un message explicite, mais pas traité.
- **Recherche purement vectorielle.** Pas de BM25 ni de recherche hybride, pas
  de reranking. Conséquence directe : les requêtes portant sur des termes
  rares et littéraux (référence produit, numéro de facture, nom propre peu
  fréquent) sont mal servies, là où une recherche lexicale les trouverait.
- **Le seuil de pertinence est à calibrer.** `RELEVANCE_THRESHOLD=0.25` est un
  point de départ, pas une vérité : la bonne valeur dépend du modèle
  d'embeddings et du corpus. Trop haut, le bot refuse de répondre alors que
  l'information existe ; trop bas, il cite des passages hors-sujet.
- **Citations vérifiées structurellement, pas sémantiquement.** On garantit que
  le passage cité existe et est affiché *verbatim*, donc vérifiable d'un coup
  d'œil. On ne garantit pas qu'il *soutient* réellement l'affirmation : il n'y
  a pas d'étape de vérification de fidélité.
- **Pas de mémoire conversationnelle.** Chaque question est traitée isolément ;
  une relance du type « et pour l'autre contrat ? » ne fonctionnera pas.
- **Suppression de documents.** Retirer un fichier de `data/` ne retire pas ses
  chunks de l'index. Il faut `python ingest.py --reset`.
- **Ingestion synchrone.** Mono-thread et bloquante : plusieurs centaines de
  pages figent l'interface le temps du traitement.
- **Mono-utilisateur.** Chroma tourne en mode fichier local, sans gestion de
  la concurrence en écriture.
- **Qualité très dépendante du modèle local.** `llama3.1:8b` respecte
  moyennement la consigne de citation et produit parfois des `[1]` mal
  attribués. Un modèle plus gros, ou Claude, est nettement plus fiable sur ce
  point — c'est la principale raison de garder les deux providers.
- **Chunking non structurel.** Le découpage ignore la hiérarchie des titres
  Markdown et les sections de PDF ; un chunk peut chevaucher deux sections
  sans rapport.

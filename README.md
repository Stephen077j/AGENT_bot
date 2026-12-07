# 📚 Chatbot RAG — questions/réponses ancrées dans vos documents

Un chatbot qui répond **uniquement** à partir des documents que vous lui
fournissez (PDF, `.txt`, `.md`), **cite les passages exacts** sur lesquels il
s'appuie, et **dit clairement qu'il ne sait pas** quand l'information n'est
pas dans le corpus.

Tourne intégralement en local avec [Ollama](https://ollama.com) (aucun coût,
aucune donnée qui sort de la machine), ou bascule sur l'API Anthropic en
changeant une ligne du `.env`.

---

> **In English.** A RAG chatbot that answers only from the documents you give
> it, quotes the exact passages it relies on, and says so when the answer is
> not there. The hosted demo is preloaded with the author's CV and projects:
> ask it a question, or upload your own PDF. LangChain, ChromaDB, FastEmbed
> (ONNX), hybrid search (BM25 + embeddings), a local LLM on CPU (llama.cpp),
> Streamlit, Docker, 71 automated tests.

## Démo en ligne

La démo hébergée (Streamlit Community Cloud) est préchargée avec le CV et les
projets de l'auteur, en français et en anglais. Posez-lui une question
(« _Quelle est son expérience en RAG ?_ »), puis une question dont la réponse
n'est pas dans les documents (« _Quel est son salaire ?_ ») pour voir le refus.

Ce que la démo ajoute à l'application locale :

- **Vos documents restent à vous.** Sur une démo publique, un index partagé
  montrerait le PDF d'un visiteur à tous les autres. Chaque session a donc son
  propre index, supprimé au bout de deux heures
  ([`rag/sessions.py`](rag/sessions.py)).
- **Aucune API payante.** Les réponses sont rédigées par un petit modèle
  (Qwen 2.5, 1,5 milliard de paramètres, quantifié en 4 bits) exécuté sur le
  processeur du serveur par llama.cpp ([`rag/local_chat.py`](rag/local_chat.py)).
  L'API d'inférence de Hugging Face n'offre plus de crédits aux comptes
  gratuits ; le connecteur reste disponible pour qui en a
  ([`rag/hf_chat.py`](rag/hf_chat.py), `LLM_PROVIDER=huggingface`).
- **La démo ne tombe pas en panne.** Si le modèle de rédaction ne répond pas,
  elle cite les phrases exactes les plus proches de la question au lieu
  d'afficher une erreur ([`rag/extractive.py`](rag/extractive.py)).
- **Deux langues.** Interface et corpus de démonstration en français et en
  anglais.

### Recherche hybride

Les embeddings retrouvent une idée reformulée, mais passent à côté d'un terme
exact : sur le corpus de démonstration, « _A-t-il utilisé Kubernetes ?_ » ne
remontait pas le bon passage. Le pipeline fusionne donc deux classements, par
rangs réciproques (RRF) : la similarité vectorielle et BM25
([`rag/lexical.py`](rag/lexical.py), sans dépendance). Un passage qui contient
le terme exact de la question est conservé même si sa similarité est faible.
`HYBRID_SEARCH=0` revient à la recherche vectorielle seule.

Mesure sur 23 questions écrites pour ce corpus (18 avec réponse, 5 pièges),
en français et en anglais, sans modèle de rédaction : le bon passage est dans
les 4 premiers pour les 18, et les 5 pièges sont refusés. Ce n'est pas un
banc d'essai indépendant : ce sont mes questions, sur mes documents.

Pour lancer la démo chez vous : `DEMO_MODE=1 streamlit run app.py`. Ajoutez
`LLM_PROVIDER=llamacpp` (et `pip install llama-cpp-python`) pour la rédaction
par le modèle local ; sans modèle, la démo répond en mode extractif.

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
├── demo_app.py        # UI de la démo publique (DEMO_MODE=1), FR / EN
├── demo_data/         # corpus de démonstration préchargé (fr/, en/)
├── cloud/             # point d'entrée et dépendances de la démo hébergée
├── Dockerfile         # la même démo en conteneur (port 7860)
├── rag/
│   ├── config.py      # toutes les constantes réglables
│   ├── lexical.py     # BM25, la moitié « mots-clés » de la recherche hybride
│   ├── loaders.py     # lecture PDF/txt/md, un try/except par fichier
│   ├── chunking.py    # découpage + identifiants déterministes
│   ├── embeddings.py  # FastEmbed | Ollama
│   ├── vectorstore.py # ChromaDB persistant, métrique cosinus
│   ├── llm.py         # Ollama | Anthropic | Hugging Face | llama.cpp
│   ├── local_chat.py  # modèle GGUF local sur processeur (llama.cpp)
│   ├── hf_chat.py     # chat model Hugging Face, repli sur plusieurs modèles
│   ├── extractive.py  # repli sans LLM : phrases exactes, citées
│   ├── sessions.py    # index d'un visiteur isolé, purge après 2 h
│   ├── prompts.py     # consigne d'ancrage et de citation
│   └── pipeline.py    # retrieval → filtrage → génération → Answer
└── tests/             # chunking, retrieval, format de réponse, repli, isolation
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
- **Pas de reranking.** La recherche est hybride (vectorielle + BM25), mais
  aucun modèle ne réordonne ensuite les passages. L'index BM25 est reconstruit
  en mémoire à chaque changement de la collection : adapté à quelques milliers
  de chunks, pas à un corpus de plusieurs millions.
- **Le modèle d'embeddings par défaut tronque à 128 tokens.** Au-delà
  d'environ 450 caractères, la fin d'un chunk n'est plus vue par le modèle. La
  démo indexe donc avec `CHUNK_SIZE=450` ; avec le défaut de 1000, préférez un
  modèle à fenêtre plus longue.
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

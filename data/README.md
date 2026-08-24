# Ingredient substitution dataset — schema reference

This folder holds the extracted, RAG-ready data behind the recipe-modification
assistant. Each book gets its own `.jsonl` file; all files share the schema
below so they can be loaded into the same Chroma collection and filtered/cited
consistently regardless of source book.

## Files

- `complete-guide-vegan-food-substitutions.jsonl` — extracted from
  *The Complete Guide to Vegan Food Substitutions* (photos in `../prepped/`).
  197 entries.

## Format

One JSON object per line:

```json
{"id": "cgvfs-0001", "text": "...", "metadata": {...}}
```

Maps directly onto Chroma's `collection.add()`:

```python
import json

ids, documents, metadatas = [], [], []
with open("data/complete-guide-vegan-food-substitutions.jsonl") as f:
    for line in f:
        row = json.loads(line)
        ids.append(row["id"])
        documents.append(row["text"])
        metadatas.append(row["metadata"])

collection.add(ids=ids, documents=documents, metadatas=metadatas)
```

### `id`

`<book-slug>-NNNN`, sequential within a book, zero-padded to 4 digits (e.g.
`cgvfs-0001`). Each book gets its own short slug (`cgvfs` = *The Complete
Guide to Vegan Food Substitutions*) so ids never collide across books once
more are added to the same collection.

### `text`

The embeddable content. Written as a **paraphrased, neutral-voice statement of
fact** — never copied verbatim from the book, and never carrying the original
author's narrative voice, jokes, or brand personality. Only the underlying
fact (an ingredient's properties, a substitution ratio, a technique) is kept.
This is what gets embedded and semantically searched.

### `metadata` (flat scalars only — Chroma-safe, and a safe subset for any other vector DB)

| field | type | meaning |
|---|---|---|
| `source_book` | string | Full title of the source book. |
| `source_file` | string | Filename of the source photo in `prepped/`, for traceability back to the original scan. Filenames are chronological (more reliable than printed page numbers for ordering). |
| `source_page` | int | Printed page number, where visible, for human reference. |
| `category` | string | The book's own subject taxonomy, normalized: `dairy_sub`, `cheese_sub`, `egg_sub`, `meat_sub`, `byproduct_sub`, `gluten_sub`, `soy_sub`, `sugar_sub`, `fat_sub`, or `general` (front-matter/glossary material not tied to one chapter). Matches this book's own chapter icons, but is meant to stay consistent across future books too. |
| `chunk_type` | string | What kind of fact this is (see below). |
| `original_ingredient` | string | The ingredient/item being substituted, lowercase and normalized (e.g. `"egg"`, `"buttermilk"`). Empty string if not applicable (e.g. a general technique or shopping tip with no single target ingredient). |
| `substitutes` | string | The replacement option(s), `; `-joined if there are several (e.g. `"soy milk; almond milk; hemp milk"`). Empty string if not applicable. |
| `function` | string | The *role* the original ingredient plays where that matters (e.g. `"binding"`, `"leavening"`, `"moisture"`, `"thickening"`). This is what lets the assistant tell "egg for binding" apart from "egg for leavening." Empty string if not applicable. |
| `context` | string | Free-text cooking context (e.g. `"baked goods (cookies, cakes)"`, `"sauteing vegetables without oil"`). Empty string if not applicable. |
| `dietary_tags` | string | `; `-joined tags, e.g. `"vegan"` or `"vegan;gluten_free"`. Every row in this dataset is at least `"vegan"` since that's the book's whole premise. |
| `notes` | string | Caveats, warnings, or extra detail that didn't fit `text` cleanly (e.g. "don't use this for more than 2 egg whites"). Empty string if none. |

All keys are present on every row, even when empty (`""`), so every document
in a Chroma collection has an identical metadata shape — this keeps filtering
(`where={...}`) predictable across the whole collection.

### `chunk_type` values

- **`substitution_rule`** — a specific "if the recipe calls for X, replace
  with Y (at this ratio)" fact. The core lookup unit for the assistant.
- **`ingredient_profile`** — descriptive facts about one ingredient/product
  (what it is, how it behaves, buying tips) that aren't themselves a
  substitution rule, but inform how the assistant reasons about one.
- **`technique`** — a how-to method, usually for making a substitute at home
  (e.g. pressing tofu, making flax eggs, building a GF flour blend).
- **`guideline`** — broader advice or a rule of thumb not tied to a single
  ingredient (e.g. "identify whether the egg is binding, leavening, or adding
  moisture before picking a substitute").

## Retrieval: what belongs in `text` vs. `metadata`

This dataset is designed around two different retrieval mechanisms, and the
`text`/`metadata` split exists specifically to feed each one correctly.

### `text` → dense retrieval (semantic search)

Chroma embeds the `text` field and finds nearest neighbors by vector
similarity. This is **dense retrieval**: it matches on *meaning*, not exact
wording, so "what replaces egg for leavening" and "vegan substitute for egg
in muffins so they rise" can both retrieve the same rule even though they
share almost no words.

Dense retrieval is the right tool for exactly the kind of content this
dataset is made of: paraphrased prose facts, instructions, and guidance where
a user's query could be phrased a dozen different ways and "closest in
meaning" is what you want. It's a poor tool for anything where an *exact*
value matters more than meaning — two numbers that are close together
(`1/4 cup` vs. `1/3 cup`) are not semantically similar, so dense search
should never be relied on to get a precise quantity right. That's why every
`substitution_rule` chunk states its exact ratio in the text itself (so it's
retrieved as part of the fact), rather than expecting semantic search to
distinguish between similar-sounding quantities.

### `metadata` → exact-match filtering (field-level, unranked)

Chroma's `where={...}` clause does exact equality (or numeric range)
filtering over `metadata` fields — no embedding involved, no ranking by
relevance, just "include or exclude." This is best for fields with a small,
known vocabulary or a precise value where fuzziness would hurt rather than
help: `category`, `chunk_type`, `source_book`, `dietary_tags`,
`original_ingredient`. Use it to narrow the candidate set (e.g.
`where={"category": "egg_sub"}`) either instead of or alongside a semantic
query — it's a `SQL WHERE`-style tool, not a search-and-rank tool.

**On terminology:** dense retrieval is the only one of the three mechanisms
below that *isn't* exact-match under the hood. Sparse/keyword retrieval
(TF-IDF, BM25) is commonly framed as the opposite of "exact match," but it
isn't — it's built on an inverted index, which is exact-match at the *token*
level (a term either appears in a document or it doesn't); the "ranked"
character of BM25/TF-IDF comes from a scoring function (term frequency,
inverse document frequency, document-length normalization) layered on top of
that exact token matching, not from any fuzziness in the matching itself.

So the more accurate three-way split is:

- **Dense retrieval** — matches on meaning; can retrieve a document that
  shares zero tokens with the query. The only genuinely fuzzy mechanism here.
- **Sparse/keyword retrieval (BM25/TF-IDF)** — exact match at the **token**
  level, over free text, with a relevance-ranking function on top. Chroma
  doesn't provide this natively; it would mean pairing Chroma with a real
  sparse index (`rank_bm25`, Elasticsearch, Postgres full-text search) in a
  hybrid setup — worth revisiting if dense search ever under-ranks an exact
  rare term, like a brand name such as "Ener-G," because the surrounding
  words dominate the similarity score.
- **Chroma's `where` filter** — exact match at the **whole-field-value**
  level, over structured `metadata`, with *no* ranking — pure boolean
  include/exclude. Not sparse retrieval in the IR sense (nothing is tokenized
  or scored), but it is exact-match, same as sparse retrieval's underlying
  lookup — just coarser-grained and without the statistical ranking step.

### Quick summary

| Mechanism | Field | Granularity | Ranked? | Best for |
|---|---|---|---|---|
| Dense retrieval (semantic) | `text` | whole passage, by meaning | yes, by similarity | prose facts, instructions, paraphrasable queries |
| Sparse/keyword retrieval (BM25-style) | *(not implemented — would tokenize `text`)* | individual tokens | yes, by term statistics | rare exact terms, brand names — only if dense search under-serves them |
| Exact-match filtering | `metadata` | whole field value | no — boolean only | categorical fields, narrowing/scoping a query |

## Chunking granularity

One chunk = one atomic, independently-retrievable fact — usually a single
substitution rule or a single ingredient's profile — rather than a whole page
or chapter bundled together. This was a deliberate choice: a query like *"what
replaces egg as a binder in cookies"* should retrieve exactly that rule, not a
large block covering every egg function at once.

## Adding another book

1. Read its photos from a new folder (chronological filenames, same as
   `prepped/`).
2. Give it a new short slug and start its own `id` sequence.
3. Reuse the exact same `category` and `chunk_type` vocabularies above so
   cross-book filtering keeps working (e.g. querying `category=egg_sub`
   across every book at once).
4. Extract facts, not prose — same rule as above: paraphrase, strip the
   author's voice, keep only the substitution facts, ratios, techniques, and
   guidelines.
5. Save as `data/<new-book-slug>.jsonl` and append its filename to the
   **Files** list at the top of this document.
6. Multiple `.jsonl` files can be loaded into the *same* Chroma collection —
   `source_book` in the metadata is what keeps them distinguishable and
   citable at query time; no merging or de-duplication between books is
   needed (see the discussion of this in-thread — retrieval, not ingestion,
   is where overlapping/conflicting advice across books gets reconciled).

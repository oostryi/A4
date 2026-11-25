# A4 — Transformers for location extraction

Kaggle in-class competition `kse-ua-location-extraction-2026`: extract the location names (LOC) from Ukrainian and Russian Telegram posts.

> This README currently covers **EDA, metric analysis and validation**. The model, ensembling and final-results sections are added by the team later. AI-usage disclosure: *to be added.*

| File | What it holds |
|---|---|
| `eda_and_split.ipynb` | EDA, tokenizer checks, data quality, validation set, split files. Runs top to bottom in ~2.5 min on CPU. |
| `adversarial_validation/` | Adversarial validation on Colab GPU: one notebook per round (1–3), same code, with saved outputs. |
| `data/split/` | `train_rows.csv`, `val_testlike.csv`: the split every model must use. |
| `data/av/` | AV inputs (`roundN.csv`) and out-of-fold scores (`av_scores_roundN.csv`). |
| `figures/` | Figures used in this README. |
| `DECISIONS.md` | One line per component: what / why / result. |

---

## 1. Data

| File | Rows | Content |
|---|---:|---|
| `uk_geo_dataset.csv` | 1,010,000 | Ukrainian news sentences; LOC/ORG/PER as character spans `[(start, end)]`; `is_valid` flag (10,000 rows) |
| `ru_geo_dataset.csv` | 8,028,840 | Russian news sentences in 739,190 articles (`doc_id`, `sent_id` = order in article); same span format |
| `test.csv` | 477 | Telegram posts, no labels |

- No missing values in any column.
- Only LOC is the target. The 26 organiser-labelled `labeling_sample` rows are too few for decisions and are not used.
- **We use every 10th RU article** (`doc_id % 10 == 0`: 74k articles, 800k sentences). The full file doesn't fit in 8 GB RAM, and this sample is already close to UA's size.

## 2. EDA: what matters for the models

### 2.1 Training doesn't look like test

| | UA sentences | RU sentences | RU articles | test |
|---|---:|---:|---:|---:|
| median length (chars) | 91 | 110 | 1226 | 264 |
| 90th pct length (chars) | 170 | 196 | 1959 | 850 |
| % with line breaks | 0 | 0 | 0 | 85 |
| % with emoji | 0 | 0 | 0.1 | 62 |
| % with link or @handle | 0 | 0.1 | 0.6 | 7.3 |
| % Russian | 0 | 82* | 99.7 | 6.9 |
| % with ≥1 location | 23 | 31 | 89 | – |
| locations per text | 0.3 | 0.5 | 5.0 | – |

<sup>*The Russian rule (Russian-only letters ы э ъ ё, no Ukrainian-only і ї є ґ) misses short sentences without such letters.</sup>

![Text length distributions](figures/text_lengths.png)

- Training is single news sentences; test is multi-line Telegram posts with emoji and channel signatures. A test post is **2–4 sentences long**, between one sentence and one RU article.
- The target is sparse: 77% of UA sentences have no location, so a model must learn to output nothing.

### 2.2 Tokenizers: which encoders can read this data

Measured on 20k UA sentences, 20k RU sentences and all test posts.

| Tokenizer | pieces/word UA | pieces/word RU | test posts > 512 tokens | % unknown tokens (test) | % LOC spans cut inside a token (UA) |
|---|---:|---:|---:|---:|---:|
| **XLM-R** | 1.88 | 1.83 | 1.7% | 0.26 | 0.46 |
| **ukr-roberta** | **1.47** | 2.46 | 0.8% | 0 | 0.43 |
| **mDeBERTa-v3** | 2.30 | 2.15 | 2.1% | 0.55 | 0.59 |
| mBERT | 2.34 | 2.17 | 2.5% | 1.97 | 0.25 |
| ruRoberta | 2.63 | 1.54 | 4.4% | 0 | 0.33 |
| EuroBERT | 2.34 | 2.35 | 2.7% | 0 | 1.47 |

- **Keep:**
  - XLM-R: best on both languages.
  - ukr-roberta: best on Ukrainian, keeps line breaks, chops Russian.
  - mDeBERTa: usable after replacing `\xa0` and `№`, its most common unknown tokens.
- **Drop:**
  - mBERT: a word glued to an emoji (`❗️Кількість`) and the apostrophe `’` become `[UNK]`, so whole words are lost.
  - ruRoberta: chops Ukrainian.
  - EuroBERT: cuts 3× more location spans than the others.
- **No chunking needed:** only 8 test posts exceed 512 XLM-R tokens.
- **Label alignment loses <0.6% of spans** for the kept tokenizers.
- **XLM-R and mDeBERTa drop `\n`**, so a model can't see line structure. Spans can still be cut at line ends after prediction, using offsets.

### 2.3 Data quality

| Check | Result | Action |
|---|---|---|
| UA texts in both `is_valid=0` and `is_valid=1` | 52 | removed by the leak rule in the split |
| Training text equal to a test post | 0 | – |
| RU sentence in more than one article | 7.7k texts, mostly boilerplate ("Об этом сообщает РИА Новости.") | copies of validation sentences removed from training (332 rows) |
| Same text, different labels | UA 11 / 2,508 repeated texts; RU 186 / 8,642 | ignored (<0.02% of rows) |
| Span starts or ends mid-word | UA 0.44%, RU 0.21% | ignored: label errors ("Гонконга одра") or missing spaces in RU text ("Москвав") |
| Type word (область/район/вулиця) inside the span | UA 96–100%, RU 97–100% | none: same convention, RU can be mixed into training |

Both files are **silver labels** (automatic, not hand-made): the same sentence appears with and without "Харківської області".

## 3. Metric analysis

**Definition.** For each text, gold and predicted location strings are normalised and turned into sets. TP, FP and FN are counted per text and summed over all texts; the score is micro-F1 = 2TP / (2TP + FP + FN). It is F1 over **unique place names per text**, not over mentions or character spans.

**The normaliser has a bug.** The published code uses `r"[{re.escape(string.punctuation)}]"`, a raw string, not an f-string. So it removes the literal characters of that expression (`. ( ) { }` and the Latin letters `r e s c a p t i n g u o`) instead of all punctuation. Then it removes digits and one-letter words, collapses spaces and lowercases. Checked with A3's `metrics.py`, which reproduces the published code:

| Gold | Prediction | F1 | Why |
|---|---|---:|---|
| `Київ` | `київ` | 1 | case ignored |
| `Київ`, `Київ` | `Київ` | 1 | repeats count once |
| `Київ` | `м. Київ` | 1 | `.` and the one-letter word `м` removed |
| `вул. Миру 12` | `вул. Миру 99` | 1 | digits removed: different buildings match |
| `Paris` | `Cairo` | 1 | both lose all Latin letters in the bug's set and become empty |
| `Київ` | `Київ!` | 0 | `!` is not removed |
| `ТЦ Аркадія` | `ТЦ Аркадія 📍` | 0 | emoji kept |
| `Київ` | `Києві` | 0 | inflected forms are different names |
| `Біла Церква` | `Церква` | 0 | no partial credit |
| no locations | no locations | 1 | empty vs empty counts as perfect |

**Strengths**
- It balances spurious places (precision) and missed places (recall).
- Ignoring true negatives avoids the high score a model would get by predicting "no location" on a sparse target.
- A per-text set fits the real use case, "which places does this post mention".
- It is cheap and reproducible.

**Weaknesses and edge cases**
- **Strict boundaries:**
  - No partial credit: a trailing comma, emoji or extra word turns a correct place into one FP plus one FN.
  - Inflections count as different names.
  - Removing digits merges different addresses.
  - The regex bug lets unrelated Latin names match.
- **Weighting:** micro averaging gives entity-dense texts more weight.
- **Set matching** hides which occurrence was found and ignores character offsets.
- **Not tied to probabilities:** the score depends on a threshold and says nothing about calibration.

**Complementary metrics**
- precision and recall reported separately, with TP/FP/FN
- exact character-span F1, which checks every mention and both boundaries
- macro per-text F1, where each post weighs the same
- the share of location-free posts where the model still predicted something
- F1 on locations seen vs unseen in training

**Proposed alternative metric**
- Same micro-F1 over per-text sets, with a *conservative* normaliser: Unicode NFC, case folding and whitespace collapse only. Digits, punctuation and one-letter words are kept.
- This fixes the regex bug and the merged addresses while keeping the submission format. The trade-off is more sensitivity to stray punctuation.
- If the format could include offsets, exact character-span F1 would be the better primary metric.

## 4. Validation strategy

### 4.1 Motivation

- **A3 showed the given split doesn't predict the leaderboard.** Its RNNs scored ~0.80 locally but 0.46–0.55 on Kaggle, because `is_valid` is the same single-sentence news as training.
- **Time and group factors:** there are no timestamps, so no time split is possible. RU sentences of one article are kept together (group = `doc_id`), and exact duplicate texts are kept on one side.
- **The goal** is a validation set that looks like test, so that CV moves with the leaderboard.

### 4.2 Adversarial validation (AV)

**How AV works**
- A classifier learns "is this text from test (1) or not (0)?" on 477 test posts and 477 other texts.
- Every text gets an out-of-fold score from a 5-fold split: train on 4 folds, score the 5th.
- ROC-AUC 0.5 means the sets can't be told apart; 1.0 means they're completely different.

**Models:** XLM-R base and ukr-roberta, the main candidate encoders, as the assignment asks: "with the same model as the main task". Trained with the lecture defaults (AdamW, encoder LR 1e-5, head LR 1e-3, linear warmup, 3 epochs, max 256 tokens) on Colab.

| Round | Compared with test | XLM-R AUC | ukr-roberta AUC | "emoji or line break" alone |
|---|---|---:|---:|---:|
| 1 | random training sentences (93% UA, 7% RU) | 0.989 | 0.997 | 0.958 |
| 2 | validation v1: random `is_valid` sentences glued into test-like posts | 0.980 | 0.977 | 0.579 |
| 3 | **validation v2: test-like content, glued the same way** | **0.934** | 0.963 | 0.575 |

**What each round taught us**
- **Round 1:** format alone (emoji or line break) separates test with AUC 0.958. On the 40 test posts with neither, XLM-R still reaches 0.908, so content differs too.
- **Round 2:** fixing the format closed the format gap (0.958 → 0.579), but the models barely moved, so **content** is the main difference. Test is recent local Kyiv news (shelters, shelling, Kyiv City Council); training is older general news.
- **Round 3:** choosing test-like content brought XLM-R down to 0.934.

### 4.3 How the validation set is built

**Gluing (v1 and v2)**
1. Each post copies the length of a random test post. Sentences are added while at least half of the next one fits.
2. Sentences are joined by a blank line, as in 80% of test posts.
3. 28% of posts start with an emoji taken from the starts of test posts.
4. ~7% of posts are Russian, made of the opening sentences of one RU article.
5. Location spans are shifted to their new positions. A check confirms every location string is unchanged.

**Content selection (v2)** uses the course's AV model (Module 1, Validation 4.3): TF-IDF + logistic regression.
- **Training:** 1,579 test lines vs 21,500 training sentences. Lines rather than whole posts, so it learns words, not format.
- **Quality:** 5-fold ROC-AUC 0.84.
- **Most test-like words:** києві, столиці, вул, київради, кмда, укриття, ракет, 2022, 2023.
- **Most training-like words:** заявив, нагадаємо, президента, 2018.
- **Picking:** it scored all ~1M UA sentences, and the 10,000 most test-like became validation. It also picked the most test-like RU articles, scored by their first 3 sentences.

**Result:** `val_testlike.csv`, 2,563 posts (2,384 UA, 179 RU).
- Median length 253 chars (test 264); 6.4% Russian (test 6.9%).
- Top locations: Києві, Києва, Київ, Київщині.

**Split** (`train_rows.csv`)
- Everything else: 999,999 UA rows and 798,713 RU rows.
- Any row whose text equals a validation sentence is removed, and no RU article is on both sides.
- All checks pass after reloading the files: 0 shared texts, 0 shared articles, 0 broken spans.

### 4.4 Failed or revised attempts

| Attempt | Problem | Fix |
|---|---|---|
| Fill posts until the target length is passed | Posts too long (median 331 vs 264) | add a sentence only if at least half of it fits |
| Validation v1: random `is_valid` sentences | Format matched, content didn't (AUC 0.980) | v2 content selection |
| v2 first try: top 10k sentences by selector score | Location names are the selector's strongest words, so 80% of posts had a location (3.6 per post vs 1.3) and F1 would be distorted | pick separately among sentences with and without locations, keeping the corpus's 23% / 77% mix: 55% of posts, 1.8 per post |
| RU articles scored by the mean of all sentences | One-line "articles" ("Business Week") won by chance | score the first 3 sentences, only articles with ≥3 sentences |

### 4.5 Expected correlation with the leaderboard

**Why CV should track LB better than A3's split**
- the same format, lengths and language mix as test
- test-like topics and places (Kyiv)
- multi-sentence inputs, so the threshold and span merging are tuned on posts, not sentences

**Why CV will still be higher than LB (AUC 0.934, not 0.5)**
- **Coherence:** glued sentences don't tell one story, and AV's least test-like validation posts are exactly these jumbles.
- **Telegram-only content is missing from the corpus:** community posts (a lost cat, volunteer classes), channel signatures and hashtags, war news after 2022.
- **RU validation is about Russia,** while test's Russian posts are about Kyiv. There are too few Russian test lines (~100) for the selector to learn Russian test-like words.
- **Labels differ:** validation labels are silver labels of the training kind, while test is labelled by the organisers. A3 found their conventions differ, e.g. country names are 31% of training LOC but 0 of 32 organiser strings.
- **Test is small:** 477 posts, so 0.01 of public F1 is about 7 strings and small LB differences are noise.

**Check after the first submissions:** do CV and LB rise and fall together? The course (Module 1, Validation 3.6) values this *correlation of gains* over equal values.

| Experiment | CV (`val_testlike`) | Public LB |
|---|---:|---:|
| *(filled in by the team)* | | |

### 4.6 Possible improvements

- Glue sentences that belong together, e.g. TF-IDF nearest neighbours, to close the coherence gap.
- Pick RU articles about Ukraine for the Russian part.

---

## Reproducing

```bash
python3.12 -m venv .venv
.venv/bin/pip install pandas scikit-learn matplotlib jupyter transformers sentencepiece protobuf
# data/: uk_geo_dataset.csv, ru_geo_dataset.csv, test.csv from the Kaggle competition
.venv/bin/jupyter nbconvert --to notebook --execute eda_and_split.ipynb
```

AV runs on Colab (T4/L4): open any notebook in `adversarial_validation/`, set `ROUND = N`, upload `data/av/roundN.csv` (if the upload dialog fails, use the Files panel on the left), Run all.

## AI usage

*To be added.*

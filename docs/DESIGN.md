# Design notes

## Why not split text every 500 characters?

Regulations are organized by section, and a deadline means nothing without the rule it belongs to. Each chunk is one section or part of one, and carries its title, citation and heading. Search uses small chunks because they match precisely. The generator gets the whole section because exceptions are often in the next paragraph.

## Why two kinds of search?

BM25 is good at exact terms such as "17a-4". Vectors are better at related wording. Their scores are on different scales, so they are merged by rank: each result earns `1 / (60 + rank)` from each list. A reranker then compares the question with each candidate directly.

The default vectors are TF-IDF reduced with SVD, which needs no download but only learns from this corpus. That is why the evals show keyword search doing as well or better here. Neural embeddings are the option to try on a larger corpus.

## Why one index per access scope?

The first version filtered results from a shared index. That kept hidden text out of answers, but word weights still came from every document, so a guest's confidence score could move because of a restricted document. Separate indexes close that gap, and `test_hidden_documents_do_not_change_scores` checks it. The cost is memory, which is fine for a handful of roles.

A refusal also uses the same words whether the answer is missing or hidden.

## How does it decide to refuse?

Confidence is the share of the question's meaningful words found in the best passage. Rare words weigh more, and words that appear in no document weigh the most, so "GDPR fine" scores low. The threshold of 0.42 comes from the dev split, where anything from 0.35 to 0.75 classifies every question correctly. It refuses before the model is called, which also saves cost.

## What does each layer against prompt injection do?

1. Known attack phrases in a question are blocked. Look-alike and invisible characters are cleaned first.
2. Sections of documents that contain such phrases are not loaded.
3. Passages are escaped and labelled as data, so text cannot close its own tag.
4. The model has no tools and sees only what the user may see, so a successful attack has little to reach.
5. The answer must cite its passages, and its numbers must match them.

Layers 3 to 5 do not depend on recognizing the attack.

## What does the audit log prove?

Each entry includes the hash of the previous one, so editing, reordering or removing an entry in the middle breaks the chain. With `AUDIT_HMAC_KEY` set, nobody without the key can rebuild it. Removing entries from the end is not detectable from the file alone, so production should also store the latest hash elsewhere.

Questions are logged after redaction. Answers are not logged, only the decision and the sources.

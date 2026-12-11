# COS587_Final_Project_CE

## Task 1

Our goal is to explore and evaluate legal document retrieval technologies that are both effective and reliable. The task investigates the performance of systems that search a set of case laws that support the unseen case law. The goal of the task is to return 'noticed cases' in the given collection to a query. We call a case is 'noticed' to a query if the case is referenced by the query case. In this task, the references are redacted from the query case contents, because our goal is to measure how accurately a machine can capture decision-supporting cases for a given case.

A corpus composed of Federal Court of Canada case laws will be provided. The process of executing the new query cases over the existing cases and generating the experimental runs should be entirely automatic. All query and noticed cases will be provided as a pool. In the training data, we will also disclose which are the noticed cases for each query case. In the test data, only the query cases will be given and the task is to predict which cases should be noticed with respect to each of the test query cases.

There should be no human intervention at any stage, including modifications to your retrieval system motivated by an inspection of the test queries. You won't have access to the test labels before you submit your runs. [Task 1](https://coliee.org/COLIEE2026/tasks/task1)

## Task 2

Our goal is to predict the decision of a new case by entailment from previous relevant cases. As a simpler version of predicting a decision, a decision of a new case and a noticed case will be given as a query. Then, your legal textual entailment system identifies which paragraph in the noticed case entails the decision, by comparing the meanings between queries and the paragraphs.

The task investigates the performance of systems that identifies a paragraph that entails the decision of an unseen case. Training data consists of triples of a query, a noticed case, and a paragraph number of the noticed case by which the decision of the query is entailed. The process of executing the queries over the noticed cases and generating the experimental runs should be entirely automatic. Test data will include only queries and noticed cases, but no paragraph numbers.

There should be no human intervention at any stage, including modifications to your retrieval system motivated by an inspection of the test queries. 'Decision', in this context, does not mean the final decision of a case, but rather a conclusion expressed by the judge which is entailed by one or more particular paragraphs from the noticed case. In our dataset, this information is packaged in a file named 'entailed_fragment.txt'. [Task 2](https://coliee.org/COLIEE2026/tasks/task2)

## Running Everything

# Setting up the environment

cd scripts
bash install.sh

# Running Build Collections

cd scripts
python build_collections.py

## Running the Tokenizer and Indexer

The tokenizer and indexer are used to prepare the COLIEE legal documents for retrieval. Run the following commands from the main project directory.

### Tokenizer

To test the tokenizer with example text:

```powershell
python -m src.preprocessing.tokenize "The Court reviewed subsection 72(1) of the Immigration Act."
```

The tokenizer will print the resulting tokens. Preprocessing settings are stored in `config/preprocessing.yaml`.

### Indexer

Before running the indexer, make sure the processed collection has been generated and is available at:

`data/processed/coliee_corpus.jsonl`

To build the inverted index:

```powershell
python -m src.index.index
```

The indexer processes each paragraph, records term frequencies and paragraph lengths, and keeps track of the original case IDs.

The finished index is saved to:

`data/processed/coliee_index.json`

The full collection contains 350,459 paragraphs, so indexing may take a few minutes and use a fair amount of memory.

**Note:** The `data/` folder is ignored by Git, so the processed collection and generated index need to be created locally. They won't be downloaded when cloning the repository.

## Task Distribution

The following outlines each team member's contributions to the project thus far.

### Courtney
- Developed the collection-building script (`scripts/build_collections.py`) to prepare the COLIEE legal case dataset for processing and retrieval.
- Organized and converted the original legal case documents into a structured collection for indexing.
- Reviewed the tokenizer and indexer implementations, identifying issues and recommending improvements.
- Provided feedback on the organization of paragraph and case identifiers to improve clarity and consistency throughout the indexer.
- Recommended adding case-level statistics to support Task 1's focus on retrieving entire legal cases.
- Identified unnecessary preprocessing functionality and suggested simplifying the tokenizer to better fit the COLIEE dataset.
- Helped improve code organization, maintainability, and consistency through GitHub pull request reviews.
- Researched related work on COLIEE legal case retrieval and contributed to the midpoint review paper.

### Esther
- Implemented and refined the tokenizer (`src/preprocessing/tokenize.py`) for processing legal documents and search queries.
- Created and updated the preprocessing configuration (`config/preprocessing.yaml`) to support configurable tokenization, stopword removal, and stemming.
- Implemented and refined the inverted index (`src/index/index.py`), including term frequencies, paragraph identifiers, and document length statistics.
- Added case-level indexing statistics, including case identifiers, case lengths, total case count, and average case length.
- Addressed code review feedback and updated the tokenizer and indexer to improve functionality and consistency.
- Tested and validated the tokenizer and indexer using sample text, a smaller test collection, and the full COLIEE dataset.
- Contributed to the midpoint review paper, including methodology, implementation details, and preliminary testing results.

### Collaborative Work
- Discussed retrieval approaches and prioritized COLIEE Task 1 based on the project requirements.
- Collaborated through GitHub pull requests, code reviews, and implementation revisions.
- Worked on project documentation and midpoint review materials.
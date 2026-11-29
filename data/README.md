# Data

This folder is intentionally empty. The datasets below are not redistributed here; obtain them from their providers under their terms, then save them in this folder with the file names shown.

## Gachon Learner Corpus (projects 1 and 2)

Carlstrom, B., & Price, N. (2012–2014). *Gachon learner corpus* [Data set]. https://koreanlearnercorpusblog.blogspot.kr/

- **`gachon_essays.xlsx`**: an export of the corpus essays. The notebooks expect the essay text in the second column, the TOEIC score in the ninth column, and a `Student number:` column for counting unique learners.
- **`negation_sample_annotated.xlsx`** (project 2): a hand-annotated sample of sentences containing *not*, with columns `obs`, `text`, `syntax_present` (1 if the sentence contains clause-level negation), and `error_llcode` (the human label). The annotated sample is not shared because it reproduces corpus text.

## BNC/COCA word family lists (project 1)

Paul Nation's BNC/COCA headword lists, available from Victoria University of Wellington's vocabulary resources.

- **`BNC_COCA_lists.xlsx`**: the 25 lists combined into one sheet with the columns `List`, `Headword`, `Related forms`, and `Total frequency`.

## ETS Corpus of Non-Native Written English (project 3)

Blanchard, D., Tetreault, J., Higgins, D., Cahill, A., & Chodorow, M. (2014). *ETS Corpus of Non-Native Written English* (LDC2014T06) [Data set]. Linguistic Data Consortium. https://catalog.ldc.upenn.edu/LDC2014T06

The corpus requires a license from the Linguistic Data Consortium.

- **`ETS_Corpus_full.csv`**: one row per essay with the columns `Filename`, `label` (low, medium, or high), and `text`.

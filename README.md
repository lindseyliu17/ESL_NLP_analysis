# ESL_NLP_analysis

Natural language processing analyses of English learner writing in Python: lexical profiling, rule-based grammar error detection, and automated essay scoring. Originally developed as a graduate course project.

## Projects

### 1. Lexical profiling ([`01_lexical_profiling`](01_lexical_profiling))

**Question:** How do beginner and proficient Korean learners of English differ in the vocabulary they use in writing?

**Data and methods:** Essays from the Gachon Learner Corpus, grouped by TOEIC score (below 550 vs. 785 and above). Texts were cleaned and tokenized with spaCy, then profiled by coverage of the BNC/COCA frequency bands (K1, K2, K3–K10, off-list) and by lexical diversity (type-token ratio, moving-average type-token ratio, and MTLD). Groups were compared with Welch's t-tests and Cohen's d.

**Findings:** Proficient learners used more distinct word types (t = −2.26, p = .029, d = −0.72), while differences in essay length, type-token ratio, MATTR, and MTLD were small and not statistically significant. Both groups drew most of their vocabulary from the most frequent 1,000 word families.

![Lexical frequency profile by group](01_lexical_profiling/figures/lexical_profile_APA_style.png)

### 2. Grammar error detection ([`02_grammar_error_detection`](02_grammar_error_detection))

**Question:** Can a transparent, rule-based model detect a common learner error, negation without an auxiliary (e.g., *I not eat breakfast*), accurately enough to support feedback?

**Data and methods:** A hybrid detector combines a regular-expression pre-screen with spaCy dependency-parse rules. It was evaluated against human labels on 60 sentences containing *not* from 47 learners in the Gachon Learner Corpus.

**Findings:** On the 57 scorable sentences, accuracy was .88; for the target error, recall was .97, precision .82, and F1 .89. False positives were mostly grammatical forms such as *to not* + verb and formal *need not*. See the [poster](02_grammar_error_detection/poster.pdf).

![Confusion matrix for the negation detector](02_grammar_error_detection/figures/confusion_matrix.png)

### 3. Automated essay scoring ([`03_automated_essay_scoring`](03_automated_essay_scoring))

**Question:** Do linguistic features improve the classification of essay proficiency beyond a bag-of-words baseline?

**Data and methods:** 12,100 TOEFL essays from the ETS Corpus of Non-Native Written English, each labeled low, medium, or high proficiency, with a stratified 80/20 train-test split. A TF-IDF baseline (logistic regression, random forest, and linear SVM) was compared with an enhanced model that adds lexical diversity (MATTR, MTLD) and negation features, tuned with grid-search cross-validation.

![Modeling pipeline](03_automated_essay_scoring/figures/pipeline.png)

**Findings:** The enhanced model improved every key metric over the TF-IDF baseline, reaching accuracy of .74, macro F1 of .71, and weighted kappa of .66, with the largest gain in recall for low-proficiency essays. Most remaining errors were between adjacent levels. See the [poster](03_automated_essay_scoring/poster.pdf).

![Baseline vs. enhanced model performance](03_automated_essay_scoring/figures/model_comparison.png)

## Data

No data are included in this repository. The corpora are licensed by their providers, and the learner essays include learner information. See [`data/README.md`](data/README.md) for how to obtain each dataset and the file names the code expects.

## Running the code

Requires Python 3.10 or later.

```sh
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Place the data files in `data/` as described in `data/README.md`, then:

- Projects 1 and 2: open the notebook in each folder and run it from that folder.
- Project 3: run `python 03_automated_essay_scoring/aes_pipeline.py` from the repository root. Feature extraction and grid search are slow on the full corpus (the cross-validation step took about 30 minutes).

## Repository structure

```
01_lexical_profiling/
    lexical_profiling.ipynb          Lexical frequency profiles and lexical diversity
    figures/, results/               Profile figure and summary tables (group statistics only)
02_grammar_error_detection/
    grammar_error_detection.ipynb    Rule-based detector and evaluation
    figures/, poster.pdf
03_automated_essay_scoring/
    aes_pipeline.py                  Feature extraction, models, and evaluation
    figures/, poster.pdf
data/README.md                       Data sources and expected file names
```

## License

The code is released under the MIT License (see `LICENSE`). Data are not included and remain subject to their providers' terms.

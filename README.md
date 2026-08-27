# Multilingual Reliability System - Evaluation Harness & Dataset

This directory contains the foundational components for a Multilingual Reliability System. It is designed to verify translation or back-translation model performance across English, Hindi, Kannada, and Mixed languages (e.g., Hinglish and code-mixed Kannada).

## Project Structure
- `dataset.json` - A dataset of 54 test cases covering multiple categories, languages, and difficulties.
- `evaluator.py` - Core evaluation module containing the semantic similarity logic.
- `run_tests.py` - Test runner script that simulates translation inputs, evaluates similarity scores, and outputs metrics.
- `requirements.txt` - Python package specifications.

---

## 1. Evaluation Dataset (`dataset.json`)

The dataset contains 54 realistic test cases. Each test case has the following structure:
- **`id`**: Unique string identifier (e.g., `tc_01`, `tc_02`).
- **`input_text`**: The query/sentence in English, Hindi, Kannada, or Mixed language.
- **`input_language`**: One of `English`, `Hindi`, `Kannada`, or `Mixed`.
- **`expected_meaning_in_english`**: The ground-truth meaning or correct translation of the input text in clear English.
- **`category`**: One of `general`, `slang`, `domain_specific`, `mixed_language`, `formal`, `informal`.
- **`difficulty_level`**: One of `easy`, `medium`, `hard`.

### Dataset Diversity Details
- **Mixed-Language Examples**: 12 test cases (Hinglish/Kannada-English code-mixing).
- **Domain-Specific Examples**: 12 test cases covering banking (SWIFT, PAN, interest rates, EMI), government (Aadhaar, subsidies, land records), and technical (API, DB indexes, OAuth, MFA).
- **Slang and Informal Sentences**: 16 test cases covering modern colloquialisms (e.g., "absolute fire", "totally swamped", "chootiya/chuna", "jugaad", "kai kottu").
- **Ambiguous or Tricky Phrasing**: 12 test cases focusing on idioms ("chewing iron chickpeas", "washed his hands off"), homonyms/polysemy ("sleeping" vs. "gold" for "सोने"), and syntactic ambiguities.

---

## 2. Evaluation Logic (`evaluator.py`)

The `SemanticEvaluator` is designed to compare the model output with the expected meaning and return a similarity score between `0.0` and `1.0`.

It runs in a **hybrid mode** for maximum resilience:
1. **Primary Method**: If `sentence-transformers` is installed, it downloads and loads the `all-MiniLM-L6-v2` transformer model (~90MB). It generates dense embeddings for the model output and expected meaning, then computes their cosine similarity.
2. **Fallback Method**: If the dependencies are not installed or cannot run (e.g., offline or no GPU resources), it automatically falls back to a custom, pure-Python similarity score. This score combines word-level cosine similarity (ignoring punctuation, casing, and common stopwords) and character 3-gram Jaccard overlap.

---

## 3. Getting Started

### Option A: Running with Pure Python (Zero Dependencies)
You do not need to install any packages to run the test harness. The system will automatically use the built-in fallback evaluator:
```bash
python run_tests.py
```

### Option B: Running with Semantic Embeddings (SentenceTransformers)
For high-fidelity semantic similarity, install the requirements and run:
```bash
pip install -r requirements.txt
python run_tests.py
```
*(On the first run, it will automatically download the `all-MiniLM-L6-v2` model from Hugging Face, which takes a few seconds).*

---

## 4. Understanding test outputs

The script `run_tests.py` performs the following actions:
1. Iterates through all test cases in `dataset.json`.
2. Emulates model translations using a mock translator (which simulates highly accurate translations for easy/medium cases, and common translation failures—like literal idiom translation or homonym errors—for hard cases).
3. Evaluates similarity and prints each case's score.
4. Outputs summary statistics:
   - Average score across all tests.
   - Average score by language.
   - Average score by category.
5. Prints a detailed list of **failure cases** (any test case scoring **below 0.8**).

### Example Failure Detection
For instance, the test case `tc_33` features the Hindi slang sentence `"अरे यार, उसने तो ऐन वक्त पर चूना लगा दिया।"` (meaning "Oh friend, he cheated or duped me at the last minute.").
- The mock translation model fails by translating it literally: `"Hey friend, he applied limestone at the exact time."`
- The evaluator detects this mismatch and awards it a low score (~0.4-0.6 depending on mode).
- The test runner flags it under the **DETAILED FAILURE CASES** section, enabling developers to pinpoint exact points of model failure.

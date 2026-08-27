import os
import re
import math
import logging
from collections import Counter

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluator")

# Standard English stopwords for fallback similarity
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "arent",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "cant", "cannot", "could", "couldnt", "did", "didnt", "do", "does", "doesnt", "doing", "dont",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadnt", "has", "hasnt", "have",
    "havent", "having", "he", "hed", "hell", "hes", "her", "here", "heres", "hers", "herself", "him",
    "himself", "his", "how", "hows", "i", "id", "ill", "im", "ive", "if", "in", "into", "is", "isnt",
    "it", "its", "itself", "lets", "me", "more", "most", "mustnt", "my", "myself", "no", "nor", "not",
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "shant", "she", "shed", "shell", "shes", "should", "shouldnt", "so", "some", "such",
    "than", "that", "thats", "the", "their", "theirs", "them", "themselves", "then", "there", "theres",
    "these", "they", "theyd", "theyll", "theyre", "theyve", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasnt", "we", "wed", "well", "were", "weve", "werent",
    "what", "whats", "when", "whens", "where", "wheres", "which", "while", "who", "whos", "whom",
    "why", "whys", "with", "wont", "would", "wouldnt", "you", "youd", "youll", "youre", "youve",
    "your", "yours", "yourself", "yourselves"
}

# Explicit keyword synonym mapping requested by the user
SYNONYM_MAP = {
    "refund": ["refund", "money back", "cash back", "reimbursement"],
    "cancel": ["cancel", "stop", "abort", "close", "deactivate"],
    "unblock": ["unblock", "activate", "unlock", "enable"],
    "blocked": ["blocked", "lock", "locked", "disabled", "restrict"]
}

class SemanticEvaluator:
    """
    Evaluator that computes similarity between a model output and the expected meaning.
    Integrates semantic similarity (SentenceTransformers/Fallback) with case-insensitive
    partial keyword and synonym matching.
    """
    def __init__(self, force_fallback=False):
        self.model = None
        self.use_fallback = force_fallback
        
        if not force_fallback:
            try:
                import numpy as np
                from sentence_transformers import SentenceTransformer
                logger.info("Initializing SentenceTransformer ('all-MiniLM-L6-v2')...")
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("SentenceTransformer successfully loaded.")
            except ImportError:
                logger.warning(
                    "sentence-transformers or numpy not installed. "
                    "Falling back to built-in pure-Python similarity metric."
                )
                self.use_fallback = True
            except Exception as e:
                logger.warning(
                    f"Failed to load SentenceTransformer: {e}. "
                    f"Falling back to built-in pure-Python similarity metric."
                )
                self.use_fallback = True

    def _fallback_similarity(self, text1: str, text2: str) -> float:
        """
        Pure-Python fallback similarity algorithm combining token-level and character Jaccard metrics.
        """
        def clean_and_tokenize(text: str):
            cleaned = re.sub(r'[^\w\s]', ' ', text.lower())
            tokens = cleaned.split()
            return [t for t in tokens if t not in STOPWORDS]

        def get_char_ngrams(text: str, n=3):
            cleaned = re.sub(r'\s+', ' ', text.lower().strip())
            if len(cleaned) < n:
                return [cleaned]
            return [cleaned[i:i+n] for i in range(len(cleaned) - n + 1)]

        tokens1 = clean_and_tokenize(text1)
        tokens2 = clean_and_tokenize(text2)

        if not tokens1 and not tokens2:
            word_cos = 1.0
        elif not tokens1 or not tokens2:
            word_cos = 0.0
        else:
            c1 = Counter(tokens1)
            c2 = Counter(tokens2)
            intersection = set(c1.keys()) & set(c2.keys())
            numerator = sum(c1[t] * c2[t] for t in intersection)
            sum1 = sum(v ** 2 for v in c1.values())
            sum2 = sum(v ** 2 for v in c2.values())
            denominator = math.sqrt(sum1) * math.sqrt(sum2)
            word_cos = numerator / denominator if denominator > 0 else 0.0

        ngrams1 = set(get_char_ngrams(text1, n=3))
        ngrams2 = set(get_char_ngrams(text2, n=3))
        
        if not ngrams1 and not ngrams2:
            char_jaccard = 1.0
        elif not ngrams1 or not ngrams2:
            char_jaccard = 0.0
        else:
            intersection = ngrams1 & ngrams2
            union = ngrams1 | ngrams2
            char_jaccard = len(intersection) / len(union)

        score = 0.6 * word_cos + 0.4 * char_jaccard
        return min(max(score, 0.0), 1.0)

    def evaluate_similarity(self, model_output: str, expected_meaning: str) -> float:
        """
        Helper method to compute the raw semantic similarity score between two strings.
        """
        mo = (model_output or "").strip()
        em = (expected_meaning or "").strip()

        if mo == em:
            return 1.0
        if not mo or not em:
            return 0.0

        if self.use_fallback or self.model is None:
            return self._fallback_similarity(mo, em)

        try:
            embeddings = self.model.encode([mo, em], convert_to_tensor=True)
            import torch
            cos_sim = torch.nn.functional.cosine_similarity(embeddings[0].unsqueeze(0), embeddings[1].unsqueeze(0))
            score = cos_sim.item()
            return min(max(score, 0.0), 1.0)
        except Exception as e:
            logger.debug(f"SentenceTransformer encoding failed: {e}. Running fallback.")
            return self._fallback_similarity(mo, em)

    def compute_keyword_match_score(self, model_output: str, keywords: list) -> float:
        """
        Computes the percentage of keywords present in the model output.
        - Case-insensitive matching.
        - Supports partial matching (e.g. "cancel" matches "cancelled").
        - Supports synonym mapping dictionary.
        """
        if not keywords:
            return 1.0

        output_lower = model_output.lower()
        output_clean = re.sub(r'[^\w\s]', ' ', output_lower)
        output_words = output_clean.split()
        
        matched_count = 0
        for kw in keywords:
            kw_lower = kw.lower()
            # Gather all acceptable search terms (keyword + its synonyms)
            terms = [kw_lower]
            if kw_lower in SYNONYM_MAP:
                terms.extend(SYNONYM_MAP[kw_lower])
            
            matched = False
            for term in terms:
                if ' ' in term:
                    # Multi-word phrase synonym (e.g. "money back")
                    if term in output_lower:
                        matched = True
                        break
                else:
                    # Single word checking (partial match/substring check)
                    for word in output_words:
                        # For short keywords or numbers, force exact match to avoid false positive partial hits
                        if len(term) < 3 or term.isdigit():
                            if word == term:
                                matched = True
                                break
                        else:
                            if term in word:
                                matched = True
                                break
                    if matched:
                        break
            if matched:
                matched_count += 1
                
        return matched_count / len(keywords)

    def evaluate_test_case(self, model_output: str, test_case: dict) -> dict:
        """
        Evaluates a model output against a test case using the hybrid scoring formula:
        final_score = 0.7 * semantic_similarity + 0.3 * keyword_match_score
        
        It computes semantic similarity against the expected meaning and all acceptable variations,
        returning the highest score.
        """
        expected = test_case.get("expected_meaning_in_english", "")
        variations = test_case.get("acceptable_variations", [])
        keywords = test_case.get("keywords", [])

        # Get highest semantic similarity across all acceptable targets
        targets = [expected] + list(variations)
        max_semantic_sim = 0.0
        for target in targets:
            sim = self.evaluate_similarity(model_output, target)
            if sim > max_semantic_sim:
                max_semantic_sim = sim

        # Compute keyword match score
        keyword_match_score = self.compute_keyword_match_score(model_output, keywords)

        # Apply scoring formula
        final_score = 0.7 * max_semantic_sim + 0.3 * keyword_match_score

        return {
            "semantic_similarity": max_semantic_sim,
            "keyword_match_score": keyword_match_score,
            "final_score": final_score
        }

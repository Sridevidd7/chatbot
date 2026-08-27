import json
import os
import sys
from collections import Counter
from evaluator import SemanticEvaluator

# Explicit mapping of test cases to simulate step 1 of pipeline (translation to English)
# Simulates controlled translation errors (literal mistakes, dropped keywords, tense errors, idiom misinterpretations)
MOCKED_TRANSLATIONS = {
    # 1. Literal translation mistakes
    "tc_40": "Put the sleeping ring in the cabinet before sleeping.",  # सोने (gold vs sleep) -> sleeping ring
    "tc_41": "The fruit-ripe old man came to trade fruits.",           # ಹಣ್ಣು ಹಣ್ಣಾದ (old vs fruit-ripe) -> fruit-ripe
    
    # 2. Idiom misinterpretation mistakes
    "tc_33": "Hey friend, he applied lime at the exact time.",          # चूना लगाना (cheat) -> applied lime
    "tc_38": "He has washed his hands, do not expect anything from him anymore.", # ಕೈ ತೊಳೆದುಕೊಂಡು (relinquish responsibility) -> washed hands
    "tc_37": "To clear this interview, one might have to chew chickpeas of iron.", # लोहे के चने चबाना (difficult task) -> chew iron chickpeas

    # 3. Dropped/missing keywords
    "tc_55": "unblock my account",                                       # dropped keywords 'blocked', 'how'
    "tc_60": "reset link error",                                         # dropped keywords 'password', 'not', 'working'
    "tc_62": "transaction failed",                                       # dropped keywords 'money', 'stuck'

    # 4. Tense/grammar errors
    "tc_56": "Our order will not arrive, what was the problem?",       # tense shift: will not vs has not, was vs is
    "tc_50": "Please note that power supply was disrupted tomorrow from 9 AM to 12 PM.", # tense shift: was vs will be

    # 5. Slang misinterpretations
    "tc_25": "The new update is on fire, but it burns the battery like crazy.", # slang 'fire' -> on fire
    "tc_26": "What nonsense talking, talk about work!",                 # slang/informal misinterpretation
}

def mock_translate_to_english(test_case):
    """
    Step 1: Translates original input_text to intermediate English.
    Under controlled settings, introduces translation errors, or returns the expected meaning.
    """
    tc_id = test_case["id"]
    if tc_id in MOCKED_TRANSLATIONS:
        return MOCKED_TRANSLATIONS[tc_id]
    
    # Otherwise, return expected meaning
    return test_case["expected_meaning_in_english"]

def mock_back_translate(translated_text, test_case):
    """
    Step 2: Simulates the refinement/back-translation phase.
    Sometimes propagates errors or introduces natural synonyms to simulate standard translation pipeline noise.
    """
    tc_id = test_case["id"]
    
    # Hardcoded outputs for specific success test cases to simulate natural back-translation variations
    back_translate_variations = {
        "tc_01": "Bro, what documents do I need to activate my bank account?",
        "tc_02": "When I enter my register number, the system is getting locked.",
        "tc_03": "My payment status shows pending, how do I open a support ticket?",
        "tc_04": "Which official site should I open to apply for the government scheme?",
        "tc_05": "I submitted the application form but I am getting error code 500.",
        "tc_06": "Please hold on while we look up your transaction status.",
        "tc_07": "Keep the line open until we confirm your account details.",
        "tc_14": "Please submit your permanent account number (PAN) and tax returns of the last three years.",
        "tc_15": "If you don't maintain the minimum balance in your savings account, a penalty will be charged.",
        "tc_29": "There's a lot of traffic in our area, so leave early.",
        "tc_30": "I'm extremely busy with work right now, let's catch up later tonight.",
        "tc_48": "The edge of the river is far away from the bank where my money is kept.",
        "tc_57": "bro refund when will I get check and tell please",
        "tc_59": "what is this dude, where did the payment processing stop?",
        "tc_63": "transfer money to friend urgently what swift code was there",
        "tc_66": "website is hanging bro not loading at all during bill payment",
        "tc_69": "kyc upload is failing what is the file size limit"
    }

    if tc_id in back_translate_variations:
        return back_translate_variations[tc_id]

    # For standard cases, apply minor synonym shifts to simulate back-translation nuances
    substitutions = {
        "activate": "enable",
        "extremely": "very",
        "disrupted": "interrupted",
        "deadline": "last date",
        "assistance": "help",
        "verify": "check",
        "regulations": "rules",
        "construct": "build"
    }
    
    modified = translated_text
    for orig, rep in substitutions.items():
        if orig in modified:
            modified = modified.replace(orig, rep)
            
    return modified

def print_separator(char="=", length=80):
    print(char * length)

def main():
    # Load dataset
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset.json")
    if not os.path.exists(dataset_path):
        print(f"Error: dataset.json not found at {dataset_path}")
        sys.exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)
        
    print(f"Loaded {len(test_cases)} test cases from dataset.json")
    
    # Initialize evaluator
    evaluator = SemanticEvaluator()
    mode_str = "Pure Python (TF-IDF & Character N-gram Jaccard)" if evaluator.use_fallback else "SentenceTransformer (all-MiniLM-L6-v2)"
    print(f"Using Evaluation Mode: {mode_str}\n")
    
    # Containers for reporting
    results = []
    total_final_score = 0.0
    total_keyword_score = 0.0
    failures = []
    
    # Grouping lists for stats
    lang_scores = {}
    cat_scores = {}
    intent_runs = {} # intent -> list of (passed: bool)
    failure_types = []
    
    # Column Headers
    print_separator()
    print(f"{'ID':<6} | {'Lang':<8} | {'Category':<15} | {'SemSim':<6} | {'KWMatch':<7} | {'Final':<5} | {'Status'}")
    print_separator("-")
    
    for tc in test_cases:
        tc_id = tc["id"]
        lang = tc["input_language"]
        category = tc["category"]
        intent = tc["intent"]
        expected = tc["expected_meaning_in_english"]
        
        # 1. Pipeline Stage 1: Translate to English
        translated_intermediate = mock_translate_to_english(tc)
        
        # 2. Pipeline Stage 2: Refined Back-translation (Model Output)
        model_output = mock_back_translate(translated_intermediate, tc)
        
        # 3. Evaluation
        eval_metrics = evaluator.evaluate_test_case(model_output, tc)
        
        sem_sim = eval_metrics["semantic_similarity"]
        kw_score = eval_metrics["keyword_match_score"]
        final_score = eval_metrics["final_score"]
        
        # 4. Semantic Hard-Fail condition:
        # If semantic_similarity < 0.6, mark test as FAIL regardless of final_score
        is_fail = (final_score < 0.8) or (sem_sim < 0.6)
        status_str = "FAIL" if is_fail else "PASS"
        
        # Track summary scores
        total_final_score += final_score
        total_keyword_score += kw_score
        
        # Track stats by language
        if lang not in lang_scores:
            lang_scores[lang] = []
        lang_scores[lang].append(final_score)
        
        # Track stats by category
        if category not in cat_scores:
            cat_scores[category] = []
        cat_scores[category].append(final_score)
        
        # Track stats by intent
        if intent not in intent_runs:
            intent_runs[intent] = []
        intent_runs[intent].append(not is_fail)
        
        results.append({
            "id": tc_id,
            "lang": lang,
            "category": category,
            "intent": intent,
            "expected": expected,
            "output": model_output,
            "sem_sim": sem_sim,
            "kw_score": kw_score,
            "final_score": final_score,
            "status": status_str
        })
        
        # Handle failure classification if marked as FAIL
        if is_fail:
            # Priority failure classification logic
            if kw_score < 0.5:
                failure_type = "keyword_mismatch"
            elif sem_sim < 0.6:
                failure_type = "semantic_drift"
            elif category == "slang" and sem_sim < 0.7:
                failure_type = "slang_misinterpretation"
            else:
                failure_type = "translation_error"
                
            failure_types.append(failure_type)
            
            failures.append({
                "id": tc_id,
                "lang": lang,
                "category": category,
                "intent": intent,
                "expected": expected,
                "output": model_output,
                "sem_sim": sem_sim,
                "kw_score": kw_score,
                "final_score": final_score,
                "failure_type": failure_type
            })
            
        print(f"{tc_id:<6} | {lang:<8} | {category:<15} | {sem_sim:.3f}  | {kw_score:.3f}   | {final_score:.3f} | {status_str}")
        
    print_separator()
    
    # Calculate statistics
    num_tests = len(test_cases)
    avg_final = total_final_score / num_tests
    avg_kw = total_keyword_score / num_tests
    
    # Summary report
    print("\n")
    print_separator(char="*")
    print(" EVALUATION SUMMARY STATS ".center(80, "*"))
    print_separator(char="*")
    print(f"Total Test Cases Run       : {num_tests}")
    print(f"Passed Cases               : {num_tests - len(failures)}")
    print(f"Failed Cases               : {len(failures)}")
    print(f"Average Final Score        : {avg_final:.4f}")
    print(f"Average Keyword Match Score: {avg_kw:.4f}")
    print_separator("-")
    
    # 1. Average Score by Language
    print("\nAverage Score by Language:")
    for lang, scores in sorted(lang_scores.items()):
        l_avg = sum(scores) / len(scores)
        print(f"  - {lang:<8}: {l_avg:.4f} ({len(scores)} cases)")
        
    # 2. Average Score by Category
    print("\nAverage Score by Category:")
    for cat, scores in sorted(cat_scores.items()):
        c_avg = sum(scores) / len(scores)
        print(f"  - {cat:<15}: {c_avg:.4f} ({len(scores)} cases)")
        
    # 3. Intent-wise accuracy
    print("\nIntent-wise Accuracy:")
    for intent, runs in sorted(intent_runs.items()):
        passed_count = sum(runs)
        accuracy = (passed_count / len(runs)) * 100
        print(f"  - {intent:<30}: {accuracy:6.2f}% ({passed_count}/{len(runs)} passed)")
        
    # 4. Top 5 Most Frequent Failure Types
    print("\nTop Failure Classifications:")
    failure_counts = Counter(failure_types)
    for idx, (f_type, count) in enumerate(failure_counts.most_common(5), 1):
        print(f"  {idx}. {f_type:<25}: {count} occurrences")
    if not failure_types:
        print("  No failures occurred.")
        
    print_separator()
    
    # Detailed Failures Section
    if failures:
        print("\n" + " DETAILED FAILURE LOGS ".center(80, "!"))
        for fail in failures:
            print_separator("-")
            print(f"ID: {fail['id']} | Language: {fail['lang']} | Intent: {fail['intent']}")
            print(f"Category: {fail['category']} | CLASSIFICATION: {fail['failure_type'].upper()}")
            print(f"Expected English Meaning : '{fail['expected']}'")
            print(f"Model Back-Translated Out: '{fail['output']}'")
            print(f"Metrics - SemSim: {fail['sem_sim']:.3f} | KWMatch: {fail['kw_score']:.3f} | Final: {fail['final_score']:.3f}")
        print_separator("-")
        
    print("\nTest execution completed.")

if __name__ == "__main__":
    main()

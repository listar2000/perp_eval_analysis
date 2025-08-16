from correlation import get_thrush_rank_correlations, get_preselect_rank_correlations
import numpy as np
import pandas as pd


def test_correlation():
    # --- Create Sample Data for Demonstration ---
    # Let's simulate 5 LLMs and 10 documents.
    # Higher response = better. Lower perplexity = better.

    llm_names = ['LLM_A', 'LLM_B', 'LLM_C', 'LLM_D', 'LLM_E']
    doc_names = [f'doc_{i}' for i in range(10)]

    # Responses: Let's define a clear performance order: E > D > C > B > A
    responses = {
        'LLM_A': 50,
        'LLM_B': 60,
        'LLM_C': 70,
        'LLM_D': 80,
        'LLM_E': 90,
    }

    # Covariates (Perplexities)
    # doc_0: Perfect inverse correlation with performance (A > B > C > D > E). Should get a high score.
    # doc_1: Perfect positive correlation (E > D > C > B > A). Should get a low/negative score.
    # doc_2: Random perplexities. Should get a score near zero.
    np.random.seed(42)
    covariates_data = {
        'LLM_A': [10.0, 5.0] + list(np.random.rand(8) * 5 + 5),
        'LLM_B': [9.0, 6.0] + list(np.random.rand(8) * 5 + 5),
        'LLM_C': [8.0, 7.0] + list(np.random.rand(8) * 5 + 5),
        'LLM_D': [7.0, 8.0] + list(np.random.rand(8) * 5 + 5),
        'LLM_E': [6.0, 9.0] + list(np.random.rand(8) * 5 + 5),
    }

    cov_df = pd.DataFrame(covariates_data, index=doc_names)
    print("--- Input Covariate DataFrame (Perplexities) ---")
    print(cov_df)
    print("\n--- Input Response Dictionary ---")
    print(responses)

    # --- Calculate Correlations ---
    print("\n" + "="*50 + "\n")

    # Thrush et al.
    thrush_results = get_thrush_rank_correlations(cov_df, responses)
    print("--- Thrush et al. Rank Correlations ---")
    print(thrush_results)
    print("\nNote: A higher score for the Thrush method indicates stronger positive alignment.")
    print("doc_0 has a large negative score because lower perplexity rank aligns with higher performance rank.")
    print("doc_1 has a large positive score because higher perplexity rank aligns with higher performance rank (bad data).")

    print("\n" + "="*50 + "\n")

    # PRESELECT
    preselect_results = get_preselect_rank_correlations(cov_df, responses)
    print("--- PRESELECT Predictive Strength Scores ---")
    print(preselect_results)
    print("\nNote: A score of 1.0 is a perfect alignment (good predictive data).")
    print("doc_0 gets a perfect score of 1.0 because for every pair of models, the worse one has higher perplexity.")
    print("doc_1 gets a score of 0.0 because the alignment is perfectly wrong.")


if __name__ == "__main__":
    test_correlation()

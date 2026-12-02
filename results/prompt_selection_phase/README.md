These are tests conducted on SMALL samples (10-100, with a preference for N=50) to experiment with different prompts and parameters before narrowing it down to the final 5 candidates presented in our report. Most tests were run on random samples of the training set, but we do have instances where tests were run instead on the test set (Mostly because we thought we had already found our final candidates).

You can find in the `prompt_comparison` files a summary and comparison of the entirety of the results found in this folder.


In the end, we chose the following prompts:
-  `ai-generated-from-training-patterns`, as it was the one performing best across the majority of the metrics
- `naive-zero-shot`, that consistently demonstrated a better recall while offering a similar performance than other prompts in terms of other metrics.


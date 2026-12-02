from experiment import ExperimentGrid
from utils import load_dataset
import os

from experiment import ExperimentSuite

TRAIN_DATASET = "../data/PURE_train.csv"
TEST_DATASET = "../data/PURE_test.csv"


NEON = "gemini/gemini-4-neon"
FLASH = "gemini/gemini-3.5-flash-lite"
MODELS = [NEON, FLASH]

AI_GENERATED = "../prompts/ai-generated-from-training-patterns.txt"
NAIVE_ZERO_SHOT = "../prompts/naive-zero-shot.txt"
SELECTED_PROMPTS = [AI_GENERATED, NAIVE_ZERO_SHOT]



ALL_PROMPTS = []
for file in os.listdir("../prompts"):
    if file.endswith(".txt"):
        ALL_PROMPTS.append(os.path.join("../prompts", file))




CANDIDATES = [
        {"prompt": AI_GENERATED, "model": NEON, "reasoning_effort": "low"},
        {"prompt": AI_GENERATED, "model": NEON, "reasoning_effort": "high"},
        {"prompt": AI_GENERATED, "model": FLASH, "reasoning_effort": "low"},
        {"prompt": NAIVE_ZERO_SHOT, "model": NEON, "reasoning_effort": "low"},
        {"prompt": NAIVE_ZERO_SHOT, "model": FLASH, "reasoning_effort": "low"},
    ]

NUM_TESTS = None

df = load_dataset(TEST_DATASET)



suite = ExperimentSuite(
    dataset_file=TEST_DATASET,
    experiments=CANDIDATES,
    n=NUM_TESTS,
)
suite.run()


"""
#ABANDONNED: Too costly to run all combinations!!!!

grid = ExperimentGrid(
    dataset_file=TEST_DATASET,
    prompt_files=SAMPLE_PROMPT_FILES,
    models=MODELS,
    n=NUM_TESTS,
)
suite.run()



grid = ExperimentGrid(
    dataset_file=TEST_DATASET,
    prompt_files=SAMPLE_PROMPT_FILES,
    models=MODELS,
    reasoning_efforts=["low", "high"],
    n=NUM_TESTS
)

grid.run()
grid.save_summary()
"""
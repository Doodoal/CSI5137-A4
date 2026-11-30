from experiment import Experiment, ExperimentGrid
from utils import load_dataset
import os

TRAIN_DF_PATH = "../data/PURE_train.csv"
MODEL_NAME = "gemini/gemini-3.5-flash-lite"

NUM_TESTS = 50

df = load_dataset(TRAIN_DF_PATH)


PROMPT_FILES = []
for file in os.listdir("../prompts"):
    if file.endswith(".txt"):
        PROMPT_FILES.append(os.path.join("../prompts", file))

grid = ExperimentGrid(
    dataset_file=TRAIN_DF_PATH,
    prompt_files=PROMPT_FILES,
    models=[MODEL_NAME],
    n=NUM_TESTS
)

grid.run()
grid.save_summary()


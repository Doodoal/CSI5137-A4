from tqdm import tqdm
import pandas as pd


def load_prompt(filename, row):
    with open(filename, 'r') as file:
        prompt = file.read()

    filled_prompt = prompt.replace("{{text}}", row['Requirement'])
    filled_prompt = filled_prompt.replace("{{doc_name}}", row['Name of Doc'])
    return filled_prompt

def load_dataset(filename):
    df = pd.read_csv(filename)
    return df


def get_random_row(df):
    if df is not None and not df.empty:
        return df.sample(n=1).iloc[0]
    else:
        raise ValueError("DataFrame is empty or None.")


def get_multiple_random_rows(df, n):
    if df is not None and not df.empty:
        return df.sample(n=n)
    else:
        raise ValueError("DataFrame is empty or None.")


def extract_boolean_response(response):
    true = "<TRUE>"
    false = "<FALSE>"

    if response is None:
        tqdm.write("Error: Response is None.")
        return None
    try:
        if true in response:
            return True
        elif false in response:
            return False
        else:
            tqdm.write("Error: Response does not contain expected boolean indicators.")
            return None

    except Exception as e:
        tqdm.write(f"Error while extracting boolean response: {e}")
        return None

def extract_expected_answer(row):
    true = "Req"
    false = "Not_Req"

    if row is None:
        tqdm.write("Error: Row is None.")
        return None
    try:
        answer = row['Req/Not Req']
        if pd.isna(answer):
            tqdm.write("Error: Expected answer is NaN.")
            return None

        if answer == true:
            return True
        elif answer == false:
            return False
        else:
            tqdm.write("Error: Expected answer is not a valid boolean value.")
            return None

    except Exception as e:
        tqdm.write(f"Error while retrieving expected answer: {e}")
        return None

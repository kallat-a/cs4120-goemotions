# downloads the GoEmotions train/dev/test splits into data/
import urllib.request
from utils import DATA_DIR

BASE_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"

DATA_DIR.mkdir(exist_ok=True)
for filename in ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt"]:
    path = DATA_DIR / filename
    if path.exists():
        print(filename, "already downloaded")
    else:
        urllib.request.urlretrieve(BASE_URL + filename, path)
        print("downloaded", filename)

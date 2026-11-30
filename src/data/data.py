import re
import logging
import pandas as pd
from pathlib import Path
from src.config.setting import settings
from src.utils.logging_setup import setup_logging
from sklearn.model_selection import train_test_split

# logger

logger = logging.getLogger(__name__)


out_dir = settings.PROCESSED_DIR / "ISOT"
# out_dir.mkdir(parents=True, exist_ok=True) 


def clean_text(text: str) -> str:
    """function to clean text"""

    logger.info(f" 🚀 begin cleanning text")
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^.{0,60}?\((Reuters|AP|AFP)\)\s*[-–—]?\s*", "", text)  # EX "WASHINGTON (Reuters) -"
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)                      # links
    text = re.sub(r"<[^>]+>", " ", text)                                    # HTML Tags
    text = re.sub(r"\s+", " ", text)                                        # extra spaces
    logger.info(f" ✅ text cleaned successfully")
    return text.strip()


def load_raw() -> pd.DataFrame:
    """function to load data"""
    logger.info(f" 🚀 begin load dataset ")
    logger.info(f" ✅ ISOT dataset detected ")
    fake = pd.read_csv(settings.FAKE_CSV)
    fake["label"] = 0
    true = pd.read_csv(settings.TRUE_CSV)
    true["label"] = 1
    df = pd.concat([fake, true], ignore_index=True)
    logger.info(f" ✅ dataset loaded ")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """ function to make processing on data """
    logger.info(f" 🚀 begin preprocessing  ")
    df['combined_text'] = df['title'].fillna("") + ' ' + df['text'].fillna("")
    df['clean_text'] = df['combined_text'].apply(clean_text)

    # remove duplicated
    df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
    df = df[df["clean_text"].str.split().str.len() >= 10]

    logger.info(f"✅ preprocessing successfully ")

    return df


def split_data(df: pd.DataFrame, seed=settings.SEED):
    """function to split the data into train , val , test"""
    data = df['clean_text']
    label = df['label']

    X_train, X_temp, y_train, y_temp = train_test_split(
        data, label, stratify=label, test_size=0.2, random_state=seed
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, stratify=y_temp, test_size=0.5, random_state=seed   
    )

    logger.info(f"✅ data splitted successfully as 80% train , 10% val , 10% test")

    # save the data inside data / processed
    train_df = pd.concat([X_train, y_train], axis=1)
    val_df = pd.concat([X_val, y_val], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    logger.info(f"✅ train , validation , test files on ISOT dataset saved successfully ")
    # else:
    #     train_df.to_csv("../data/processed/fake_news_detection/train.csv", index=False)
    #     val_df.to_csv("../data/processed/fake_news_detection/val.csv", index=False)
    #     test_df.to_csv("../data/processed/fake_news_detection/test.csv", index=False)

    #     logger.info(f"✅ train , validation , test files on fake_news_detection dataset saved successfully  ")


def load_dataset(use_cache: bool = True):
    """Load train/val/test from cache if available, else run the full pipeline."""
    splits = ("train", "val", "test")
    paths = {s: settings.PROCESSED_DIR / "ISOT" /  f"{s}.csv" for s in splits}
    
    # 1. if use cache is true and all files are available
    if use_cache and all(p.exists() for p in paths.values()):
        return tuple(pd.read_csv(paths[s], keep_default_na=False) for s in splits)

    # 2. use cache is false --> run all pipeline
    df = preprocess(load_raw())
    split_data(df)



if __name__ == "__main__":
    setup_logging()
    try:
        logger.info("✅ data loadedd successfully")
        load_dataset()
    except Exception:
        logger.exception("❌ failed load data ")
        raise


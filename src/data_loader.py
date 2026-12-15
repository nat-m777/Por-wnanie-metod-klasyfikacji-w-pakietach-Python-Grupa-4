from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

# Automatyczne wykrycie katalogu głównego projektu (Por-wnanie-metod-klasyfikacji-w-pakietach-Python-Grupa-4)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_spam_data(filepath=None, max_features=3000, random_state=42):
    """
    Wczytuje zbiór SMS Spam Collection, usuwa duplikaty, dzieli 70/15/15
    i zamienia tekst na macierz TF-IDF bez wycieku danych ze zbioru testowego.
    """
    if filepath is None:
        filepath = PROJECT_ROOT / "data" / "raw" / "spam.csv"

    # 1. Wczytanie z kodowaniem latin-1 i wybranie tylko właściwych kolumn (v1, v2)
    df = pd.read_csv(filepath, encoding="latin-1", usecols=["v1", "v2"])
    df.columns = ["label", "text"]

    # 2. Usunięcie braków i duplikatów PRZED podziałem (krytyczne przy SMS Spam!)
    df = df.dropna().drop_duplicates(subset=["text"]).reset_index(drop=True)

    # 3. Mapowanie etykiet na wartości binarne (0 = ham, 1 = spam)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    # 4. Podział 70% Train / 15% Val / 15% Test ze stratyfikacją
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        df["text"], df["target"], test_size=0.30, random_state=random_state, stratify=df["target"]
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    # 5. Wektoryzacja TF-IDF z normalizacją L2 (fit WYŁĄCZNIE na X_train_raw!)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm="l2"
    )

    X_train = vectorizer.fit_transform(X_train_raw)
    X_val = vectorizer.transform(X_val_raw)
    X_test = vectorizer.transform(X_test_raw)

    return {
        "X_train": X_train, "y_train": y_train.values,
        "X_val": X_val,     "y_val": y_val.values,
        "X_test": X_test,   "y_test": y_test.values,
        "raw_X_test": X_test_raw.reset_index(drop=True),
        "feature_names": vectorizer.get_feature_names_out()
    }


PIMA_COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
                "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]


def load_diabetes_data(filepath=None, random_state=42):
    """
    Wczytuje Pima Indians Diabetes (plik pima-indians-diabetes.csv z Kaggle, bez nagłówka),
    naprawia ukryte zera, przycina outliery (IQR)
    i skaluje cechy wyłącznie na podstawie zbioru treningowego.
    """
    if filepath is None:
        filepath = PROJECT_ROOT / "data" / "raw" / "pima-indians-diabetes.csv"
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Brak pliku {filepath}. Pobierz pima-indians-diabetes.csv z "
            "https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv i zapisz go w data/raw/."
        )

    # Plik nie ma wiersza nagłówka, więc nazwy kolumn podajemy sami
    df = pd.read_csv(filepath, header=None, names=PIMA_COLUMNS)
    if len(df) != 768:
        raise ValueError(f"Oczekiwano 768 wierszy, wczytano {len(df)}. Sprawdź, czy to właściwy plik.")

    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Zamiana fizjologicznie niemożliwych zer na NaN
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    zeros = (df[zero_cols] == 0).sum().to_dict()
    df[zero_cols] = df[zero_cols].replace(0, np.nan)
    print(f"Pima: usunięte duplikaty: {n_duplicates}, zera zamienione na braki: {zeros}")

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    # Podział 70% Train / 15% Val / 15% Test ze stratyfikacją
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, random_state=random_state, stratify=y_temp
    )

    # Przycinanie outlierów (IQR wyliczone wyłącznie z X_train_raw)
    X_train_c, X_val_c, X_test_c = X_train_raw.copy(), X_val_raw.copy(), X_test_raw.copy()
    for col in X.columns:
        Q1 = X_train_c[col].quantile(0.25)
        Q3 = X_train_c[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        X_train_c[col] = np.clip(X_train_c[col], lower, upper)
        X_val_c[col] = np.clip(X_val_c[col], lower, upper)
        X_test_c[col] = np.clip(X_test_c[col], lower, upper)

    # Imputacja medianą + StandardScaler (fit wyłącznie na Train)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = scaler.fit_transform(imputer.fit_transform(X_train_c))
    X_val = scaler.transform(imputer.transform(X_val_c))
    X_test = scaler.transform(imputer.transform(X_test_c))

    return {
        "X_train": X_train, "y_train": y_train.values,
        "X_val": X_val,     "y_val": y_val.values,
        "X_test": X_test,   "y_test": y_test.values,
        "raw_X_test": X_test_raw.reset_index(drop=True),
        "feature_names": list(X.columns)
    }
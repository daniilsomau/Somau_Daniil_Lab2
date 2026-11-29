from pathlib import Path

RANDOM_STATE = 42
TARGET = "rent_rub"
CAT_COLS = [
    "district",
    "house_type",
    "rooms",
    "renovation",
    "furniture",
    "parking",
    "seller_type",
    "elevator",
    "appliances",
    "pets_allowed",
]

DTYPES = {
    "listing_id": "string",
    **{col: "category" for col in CAT_COLS},
}

BIN_COLS = ["elevator", "appliances", "pets_allowed"]

NUM_COLS = [
    "year_built",
    "floors_total",
    "floor",
    "total_area",
    "living_area",
    "kitchen_area",
    "ceiling_height",
    "balcony",
    "metro_distance_m",
    "distance_to_center_km",
    "description_length",
    "photos_count",
    "response_time_hours",
]

HOUSE_TYPE_MAP = {
    "панель": "панельный",
    "панельный дом": "панельный",
    "панельн.": "панельный",
    "кирпич": "кирпичный",
    "кирпичный дом": "кирпичный",
    "монолит": "монолитный",
    "монолитный дом": "монолитный",
    "блочн.": "блочный",
    "блочный дом": "блочный",
    "деревянный дом": "деревянный",
    "деревян.": "деревянный",
    "дерево": "деревянный",
}

ORDINAL_MAPS = {
    "renovation": {
        "без ремонта": 0,
        "косметический": 1,
        "евроремонт": 2,
        "дизайнерский": 3,
    },
    "furniture": {
        "нет": 0,
        "частично": 1,
        "полностью": 2,
    },
    "parking": {
        "нет": 0,
        "открытая": 1,
        "подземная": 2,
    },
    "rooms": {
        "студия": 1,
        "1-комн.": 1,
        "2-комн.": 2,
        "3-комн.": 3,
        "4-комн.": 4,
        "5-комн.": 5,
    },
}

BINARY_YES_NO_MAP = {
    "yes": 1,
    "no": 0,
}

NUM_COLS_WITHOUT_NOISE = [
    "year_built",
    "floors_total",
    "floor",
    "total_area",
    "ceiling_height",
    "balcony",
    "metro_distance_m",
    "distance_to_center_km",
    "photos_count",
]

FE_NUM_COLS = [
    *NUM_COLS,
    "rooms_num",
    "is_studio",
    "house_age",
    "floor_ratio",
    "is_first_floor",
    "is_last_floor",
    "living_ratio",
    "kitchen_ratio",
    "area_per_room",
    "renovation_ord",
    "furniture_ord",
    "parking_ord",
    "comfort_score",
    "log_total_area",
    "log_dist_center",
    "log_metro_dist",
]

FE_CAT_COLS = [
    *CAT_COLS,
    "era_group",
]


ROOMS_MAP = {
    "студия": 1,
    "1-комн.": 1,
    "2-комн.": 2,
    "3-комн.": 3,
    "4-комн.": 4,
    "5-комн.": 5,
}

RENOVATION_MAP = {
    "без ремонта": 0,
    "косметический": 1,
    "евроремонт": 2,
    "дизайнерский": 3,
}

FURNITURE_MAP = {
    "нет": 0,
    "частично": 1,
    "полностью": 2,
}

PARKING_MAP = {
    "нет": 0,
    "открытая": 1,
    "подземная": 2,
}


def get_project_root(marker: str = "pyproject.toml") -> Path:
    current = Path(__file__).resolve().parent

    for parent in [current, *current.parents]:
        if (parent / marker).exists():
            return parent

    raise FileNotFoundError(f"Project root with {marker} not found")


ROOT_DIR = get_project_root()
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

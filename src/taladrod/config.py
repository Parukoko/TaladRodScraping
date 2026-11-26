from pathlib import Path

BASE = "https://www.taladrod.com/w40"
LIST_URL = f"{BASE}/isch/schc.aspx?fno:new"
DETAIL_URL = f"{BASE}/icar/cardet.aspx"
MMT_URL = f"{BASE}/_incFile/MMT.js"
DEFAULT_LIMIT = 100
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = PROJECT_ROOT / ".cache" / "html"
CAR_TYPES = {
    1: "รถเก๋ง",
    2: "รถอเนกประสงค์",
    4: "รถออฟโรด",
    8: "รถกระบะ",
    16: "รถตู้",
    32: "รถสปอร์ต",
    64: "รถหรู",
}

PRIMARY_ORDER = [
    "รถกระบะ",
    "รถตู้",
    "รถอเนกประสงค์",
    "รถออฟโรด",
    "รถเก๋ง",
    "รถสปอร์ต",
    "รถหรู",
]

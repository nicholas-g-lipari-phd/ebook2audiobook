from functools import lru_cache
from pathlib import Path
from typing import Any
import os, re, runpy

@lru_cache(maxsize=1)
def tables()->tuple[dict[str, str], dict[str, str]]:
    # Loading the legend tables directly keeps this analysis tool from initializing app configuration.
    folder = Path(__file__).resolve().parents[2] / 'lib' / 'lang'
    english = runpy.run_path(str(folder / 'legends_eng.py'))['legends']
    language = os.environ.get('ISO3_LANG', 'eng').strip().lower()
    path = folder / f'legends_{language}.py'
    localized = runpy.run_path(str(path))['legends'] if re.fullmatch(r'[a-z]{3}', language) and path.is_file() else {}
    return english, localized

def message(key:str, **values:Any)->str:
    english, localized = tables()
    text = localized.get(key, english.get(key))
    return text.format(**values) if text is not None else key

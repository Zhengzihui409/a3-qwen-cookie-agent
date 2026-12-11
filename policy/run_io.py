import json
import os
import numpy as np
from pathlib import Path

def save(path, value):
    def encode(obj):
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=encode), encoding="utf-8")
    os.replace(tmp, path)

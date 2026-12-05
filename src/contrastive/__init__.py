import os
from dotenv import load_dotenv

load_dotenv()

def load_model(name: str, cache_dir: str = None, **kwargs):
    if name == "convirt":
        from .convirt import load_convirt
        if cache_dir is None:
            cache_dir = os.getenv("CONVIRT_DOWNLOAD_PATH")
        return load_convirt(cache_dir=cache_dir, **kwargs)
    elif name == "medclip":
        from .medclip import load_medclip
        if cache_dir is None:
            cache_dir = os.getenv("MEDCLIP_DOWNLOAD_PATH")
            os.makedirs(cache_dir, exist_ok=True)
        
        return load_medclip(cache_dir=cache_dir, **kwargs)
    elif name == "pubmedclip":
        from .pubmedclip import load_pubmedclip
        if cache_dir is None:
            cache_dir = os.getenv("PUBMEDCLIP_DOWNLOAD_PATH")
        return load_pubmedclip(cache_dir=cache_dir, **kwargs)
    elif name in ("biovil_t", "biovilt"):
        from .biovil_t import load_biovilt
        if cache_dir is None:
            cache_dir = os.getenv("BIOVILT_DOWNLOAD_PATH")
        return load_biovilt(cache_dir=cache_dir, **kwargs)
    else:
        raise ValueError(f"Unknown model name: {name}")

__all__ = ["load_model"]
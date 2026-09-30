"""lina - modular analyzer for Linear A libation-formula inscriptions."""

__version__ = "0.1.0"

_LAZY = {
    "Analyzer": "analyzer", "analyze": "analyzer", "analyze_doc": "analyzer",
    "SystemRegistry": "systems", "load_systems": "systems",
}


def __getattr__(name):  # lazy so `import lina.signs` stays cheap
    if name in _LAZY:
        import importlib
        mod = importlib.import_module(f".{_LAZY[name]}", __name__)
        return getattr(mod, name)
    raise AttributeError(name)

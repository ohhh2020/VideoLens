"""按需导入 jieba，仅忽略其兼容模块发出的 pkg_resources 弃用提示。"""
import warnings
from functools import lru_cache


@lru_cache(maxsize=1)
def load_jieba():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"^pkg_resources is deprecated as an API\.",
            category=UserWarning,
            module=r"^jieba\._compat$",
        )
        import jieba
    return jieba

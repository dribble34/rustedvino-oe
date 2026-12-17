class _Any:
    def __getattr__(self, k): return _Any()
    def __call__(self, *a, **k): return _Any()
import sys
class _M(type(sys)):
    def __getattr__(self, k): return _Any()
sys.modules[__name__].__class__ = _M
Tensor = object
dtype = object
device = object

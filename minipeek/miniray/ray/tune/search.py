"""miniray's ray.tune.search: the basic variant generator only (grid and random sampling, in ray.tune.variants)."""


class BasicVariantGenerator:
    def __init__(self, *a, **kw):
        pass


class ConcurrencyLimiter:
    def __init__(self, searcher=None, max_concurrent: int = 1, **kw):
        self.searcher, self.max_concurrent = searcher, max_concurrent

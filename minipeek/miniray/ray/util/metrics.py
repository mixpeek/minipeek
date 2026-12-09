class _Metric:
    def __init__(self, name, description="", tag_keys=(), **kw):
        self.name, self.values = name, {}

    def set_default_tags(self, tags):
        return self

    def inc(self, value=1.0, tags=None):
        self.values[tuple(sorted((tags or {}).items()))] = self.values.get(tuple(sorted((tags or {}).items())), 0) + value

    def set(self, value, tags=None):
        self.values[tuple(sorted((tags or {}).items()))] = value

    def observe(self, value, tags=None):
        self.set(value, tags)


Counter = Gauge = Histogram = _Metric

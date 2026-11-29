class MethodSelectionRegistry:
    """Records, ranks, validates, and selects applicable solver methods."""

    def __init__(self):
        self.methods = {}
        self.default_method = None

    def register(self, name, rank, solver_key):
        if rank < 0:
            raise ValueError("Method rank must be non-negative.")
        self.methods[name] = {
            "name": name,
            "rank": rank,
            "solver_key": solver_key,
        }
        self._refresh_default()

    def remove(self, name):
        self.methods.pop(name, None)
        self._refresh_default()

    def _refresh_default(self):
        if not self.methods:
            self.default_method = None
            return
        self.default_method = max(
            self.methods.values(),
            key=lambda method: method["rank"],
        )["name"]

    def applicable_names(self):
        return [
            method["name"]
            for method in sorted(
                self.methods.values(),
                key=lambda item: (-item["rank"], item["name"]),
            )
        ]

    def is_applicable(self, name):
        return name in self.methods

    def select(self, name=None):
        if name is None:
            return self.default_method
        if not self.is_applicable(name):
            raise ValueError(f"Inapplicable solving method: {name}")
        return name

    def solver_key(self, name):
        selected = self.select(name)
        return self.methods[selected]["solver_key"]

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable


class RegistryError(LookupError):
    pass


class ComponentRegistry:
    def __init__(self) -> None:
        self._components: dict[str, dict[str, Callable[..., Any]]] = defaultdict(dict)

    def register(self, category: str, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(component: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._components[category]:
                raise RegistryError(f"Duplicate component: {category}.{name}")
            self._components[category][name] = component
            return component
        return decorator

    def build(self, category: str, spec: dict[str, Any] | str, **injected: Any) -> Any:
        if isinstance(spec, str):
            name, params = spec, {}
        else:
            name = spec.get("name")
            params = dict(spec.get("params", {}))
        try:
            component = self._components[category][name]
        except KeyError as error:
            choices = ", ".join(sorted(self._components.get(category, {}))) or "<none>"
            raise RegistryError(
                f"Unknown {category} component {name!r}. Available: {choices}"
            ) from error
        return component(**params, **injected)

    def available(self) -> dict[str, list[str]]:
        return {
            category: sorted(components)
            for category, components in sorted(self._components.items())
        }


REGISTRY = ComponentRegistry()


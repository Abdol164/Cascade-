"""HTTP layer: serves the engine to the graph view.

Deliberately thin. Every number the front end draws is computed by
:mod:`cascade.sim`, :mod:`cascade.portfolio` and :mod:`cascade.graph`; nothing
here re-derives physics, so the picture and the CLI cannot disagree.
"""

from cascade.api.state import EngineState, engine

__all__ = ["EngineState", "engine"]

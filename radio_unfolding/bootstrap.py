"""Import built-in components so they register themselves."""

from radio_unfolding import data as _data
from radio_unfolding import factories as _factories
from radio_unfolding import metrics as _metrics
from radio_unfolding import objectives as _objectives
from radio_unfolding import sampling as _sampling
from radio_unfolding.models import components as _model_components
from radio_unfolding.models import unrolled as _models

__all__: list[str] = []

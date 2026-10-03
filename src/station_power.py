"""Station-specific charging power (e.g. GIRO's PARX depot at 60 kW, opportunity chargers faster).

``StationPower(default_kw, {'PARX': 60})`` resolves the rate of any station name, including copy
aliases (``PARX_0``, ``PARX_1``) through ``base_station_name``. Every place that turns kWh into
minutes, or minutes into deliverable kWh, must ask ``rate(power, station)`` instead of using one
global scalar.

Safety: a non-uniform map refuses ``float()``, so any code path still treating the power as one
number fails loudly instead of silently charging the depot at the opportunity rate.
"""
import math

from utils_v2 import base_station_name


class StationPower:
    __slots__ = ('default_kw', 'overrides')

    def __init__(self, default_kw, overrides=None):
        self.default_kw = float(default_kw)
        self.overrides = {base_station_name(s): float(v) for s, v in dict(overrides or {}).items()}
        values = [self.default_kw, *self.overrides.values()]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f'charging power must be finite and positive: {values}')
        # an override equal to the default changes nothing: drop it so uniform maps stay uniform
        self.overrides = {s: v for s, v in self.overrides.items() if v != self.default_kw}

    @classmethod
    def coerce(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls.from_mapping(value)
        return cls(float(value))

    @classmethod
    def from_mapping(cls, mapping):
        """Rebuild from a saved record: {'charge_kw': default, 'station_kw': {...}} (station_kw optional)."""
        return cls(mapping['charge_kw'], mapping.get('station_kw'))

    @property
    def uniform(self):
        return not self.overrides

    def kw(self, station):
        return self.overrides.get(base_station_name(station), self.default_kw)

    @property
    def min_kw(self):
        return min([self.default_kw, *self.overrides.values()])

    def record(self):
        """Fields to store in physics/metadata: unchanged ({'charge_kw': x}) for uniform power."""
        out = {'charge_kw': self.default_kw}
        if self.overrides:
            out['station_kw'] = dict(sorted(self.overrides.items()))
        return out

    def __float__(self):
        if self.overrides:
            raise TypeError(f'station-specific charging power {self.record()} has no single scalar value')
        return self.default_kw

    def __eq__(self, other):
        try:
            other = StationPower.coerce(other)
        except (TypeError, ValueError, KeyError):
            return NotImplemented
        return self.default_kw == other.default_kw and self.overrides == other.overrides

    def __hash__(self):
        return hash((self.default_kw, tuple(sorted(self.overrides.items()))))

    def __repr__(self):
        return f'StationPower({self.default_kw:g}, {self.overrides})'


def rate(power, station):
    """kW at ``station`` for a scalar, a StationPower, or a saved {'charge_kw', 'station_kw'} mapping."""
    if isinstance(power, (int, float)) and not isinstance(power, bool):
        return float(power)
    return StationPower.coerce(power).kw(station)


def parse_station_kw(text):
    """'PARX=60,JON_A=150' -> {'PARX': 60.0, 'JON_A': 150.0}; also accepts a JSON object."""
    if text is None or not str(text).strip():
        return {}
    text = str(text).strip()
    if text.startswith('{'):
        import json
        return {str(k): float(v) for k, v in json.loads(text).items()}
    out = {}
    for item in text.split(','):
        name, _, value = item.partition('=')
        if not name.strip() or not value.strip():
            raise ValueError(f'bad --station-kw item {item!r}; expected STATION=KW')
        out[name.strip()] = float(value)
    return out

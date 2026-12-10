"""Station-specific charging power (e.g. GIRO's PARX depot at 60 kW, opportunity chargers faster).

``StationPower(default_kw, {'PARX': 60})`` resolves the rate of any station name, including copy
aliases (``PARX_0``, ``PARX_1``) through ``base_station_name``. Every place that turns kWh into
minutes, or minutes into deliverable kWh, must ask ``rate(power, station)`` instead of using one
global scalar.

Safety: a non-uniform map refuses ``float()``, so any code path still treating the power as one
number fails loudly instead of silently charging the depot at the opportunity rate.

curve (10 Dec 2026, solver_src_curve_20261210, ``--charge-curve giro``): ``StationPower(default_kw,
overrides, curve=StepChargeCurve(...))`` charges every station WITHOUT an override (the terminal chargers)
on a state-of-charge curve; overridden stations (PARX = 60 kW) keep their constant power.  For a curve
station the power depends on the SOC, so ``kw(station)`` RAISES (a code path that still converts kWh to
minutes with one constant fails loudly); curve-aware code asks ``minutes(station, s0, s1)`` (kWh -> kWh),
``energy_in(station, s0, dt)`` (kWh deliverable in dt minutes from s0) or ``profile(station, s0, s1)``.
Without a curve nothing here changes: same fields, same record, same equality.

GIRO's curve (Par_Notes.docx, image 2; calibration 10 Dec 2026, scratchpad curve/calibration.json): STEP
semantics, the band (10(k-1), 10k] % SOC charges at P_k = 371.5, 357, 342.5, 328, 313.5, 299, 284.5, 270
(271 at 3127L), 150, 120 kW.  STEP reproduces GIRO's 333 recorded terminal sessions with GIRO's batteries
(up to a fixed 45 s offset at three chargers, deliberately NOT modelled, user decision 10 Dec 2026).
"""
import json
import math

from utils_v2 import base_station_name


class StationPower:
    __slots__ = ('default_kw', 'overrides', 'curve')

    def __init__(self, default_kw, overrides=None, curve=None):
        self.default_kw = float(default_kw)
        self.overrides = {base_station_name(s): float(v) for s, v in dict(overrides or {}).items()}
        self.curve = curve
        values = [self.default_kw, *self.overrides.values()]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f'charging power must be finite and positive: {values}')
        if curve is None:
            # an override equal to the default changes nothing: drop it so uniform maps stay uniform
            self.overrides = {s: v for s, v in self.overrides.items() if v != self.default_kw}
        # with a curve every override is kept: it is what exempts a station (PARX) from the curve

    @classmethod
    def coerce(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls.from_mapping(value)
        return cls(float(value))

    @classmethod
    def from_mapping(cls, mapping):
        """Rebuild from a saved record: {'charge_kw': default, 'station_kw': {...}} (station_kw optional),
        plus 'charge_curve' (curve record) when the power has a curve."""
        curve = mapping.get('charge_curve')
        if curve is None:
            return cls(mapping['charge_kw'], mapping.get('station_kw'))
        return cls(mapping['charge_kw'], mapping.get('station_kw'), curve=StepChargeCurve.from_record(curve))

    @property
    def uniform(self):
        return not self.overrides and self.curve is None

    def curved(self, station):
        """True when ``station`` charges on the SOC curve (curve set and no constant override)."""
        return self.curve is not None and base_station_name(station) not in self.overrides

    def kw(self, station):
        if self.curve is not None and base_station_name(station) not in self.overrides:
            raise TypeError(f'station {station} charges on the {self.curve.name!r} SOC curve: its power depends on '
                            'the state of charge; use minutes()/energy_in()/profile(), not a constant kW')
        return self.overrides.get(base_station_name(station), self.default_kw)

    def max_kw(self, station):
        """Highest power the station can deliver (curve: its first band)."""
        if self.curved(station):
            return self.curve.max_kw(station)
        return self.kw(station)

    def minutes(self, station, s0, s1):
        """Minutes to charge from s0 to s1 kWh at ``station`` (constant stations: (s1 - s0) * 60 / kW)."""
        if self.curved(station):
            return self.curve.minutes(station, s0, s1)
        return max(0.0, float(s1) - float(s0)) * 60.0 / self.kw(station)

    def energy_in(self, station, s0, dt):
        """kWh delivered in ``dt`` minutes of charging from s0 kWh (curve: capped at the battery)."""
        if self.curved(station):
            return self.curve.energy_in(station, s0, dt)
        return max(0.0, float(dt)) * self.kw(station) / 60.0

    def profile(self, station, s0, s1):
        """((t_a, t_b, kW), ...) minute offsets from the charge start, one piece per SOC band crossed."""
        if self.curved(station):
            return self.curve.profile(station, s0, s1)
        duration = max(0.0, float(s1) - float(s0)) * 60.0 / self.kw(station)
        return ((0.0, duration, self.kw(station)),) if duration > 0 else ()

    @property
    def min_kw(self):
        values = [self.default_kw, *self.overrides.values()]
        if self.curve is not None:
            values.append(self.curve.min_kw)
        return min(values)

    def record(self):
        """Fields to store in physics/metadata: unchanged ({'charge_kw': x}) for uniform power."""
        out = {'charge_kw': self.default_kw}
        if self.overrides:
            out['station_kw'] = dict(sorted(self.overrides.items()))
        if self.curve is not None:
            out['charge_curve'] = self.curve.record()
        return out

    def __float__(self):
        if self.overrides or self.curve is not None:
            raise TypeError(f'station-specific charging power {self.record()} has no single scalar value')
        return self.default_kw

    def __eq__(self, other):
        try:
            other = StationPower.coerce(other)
        except (TypeError, ValueError, KeyError):
            return NotImplemented
        return (self.default_kw == other.default_kw and self.overrides == other.overrides
                and _curve_identity(self.curve) == _curve_identity(other.curve))

    def __hash__(self):
        return hash((self.default_kw, tuple(sorted(self.overrides.items())), _curve_identity(self.curve)))

    def __repr__(self):
        if self.curve is None:
            return f'StationPower({self.default_kw:g}, {self.overrides})'
        return f'StationPower({self.default_kw:g}, {self.overrides}, curve={self.curve!r})'


def _curve_identity(curve):
    return None if curve is None else json.dumps(curve.record(), sort_keys=True)


def rate(power, station):
    """kW at ``station`` for a scalar, a StationPower, or a saved {'charge_kw', 'station_kw'} mapping.
    Raises TypeError for a station on a SOC curve (see StationPower.kw)."""
    if isinstance(power, (int, float)) and not isinstance(power, bool):
        return float(power)
    return StationPower.coerce(power).kw(station)


def parse_station_kw(text):
    """'PARX=60,JON_A=150' -> {'PARX': 60.0, 'JON_A': 150.0}; also accepts a JSON object."""
    if text is None or not str(text).strip():
        return {}
    text = str(text).strip()
    if text.startswith('{'):
        return {str(k): float(v) for k, v in json.loads(text).items()}
    out = {}
    for item in text.split(','):
        name, _, value = item.partition('=')
        if not name.strip() or not value.strip():
            raise ValueError(f'bad --station-kw item {item!r}; expected STATION=KW')
        out[name.strip()] = float(value)
    return out


# --------------------------------------------------------------------------- SOC charging curve (curve copy)
GIRO_CURVE_SOC_PCT = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0)
GIRO_CURVE_KW = (371.5, 357.0, 342.5, 328.0, 313.5, 299.0, 284.5, 270.0, 150.0, 120.0)
GIRO_CURVE_STATION_KW = {'3127L': (371.5, 357.0, 342.5, 328.0, 313.5, 299.0, 284.5, 271.0, 150.0, 120.0)}
GIRO_CURVE_SOURCE = ('GIRO Par_Notes.docx image 2 (terminal chargers, Max SOC % -> kW); step semantics calibrated '
                     'against the 333 terminal Recharge rows of Par_VehicleDetails_Updated.csv (10 Dec 2026)')
_EPS = 1e-12


class StepChargeCurve:
    """Piecewise-constant power in SOC: band k = (pct[k-1], pct[k]] % of ``battery_kwh`` charges at kw[k]
    (band 1 starts at 0 %).  Time from s0 to s1 kWh is the exact integral of ds / P(s), in minutes."""

    __slots__ = ('name', 'battery_kwh', 'soc_pct', 'kw', 'station_kw', '_bands')

    def __init__(self, battery_kwh, soc_pct, kw, station_kw=None, name='step'):
        self.name = str(name)
        self.battery_kwh = float(battery_kwh)
        self.soc_pct = tuple(float(x) for x in soc_pct)
        self.kw = tuple(float(x) for x in kw)
        self.station_kw = {base_station_name(s): tuple(float(x) for x in v)
                           for s, v in dict(station_kw or {}).items()}
        if not (math.isfinite(self.battery_kwh) and self.battery_kwh > 0):
            raise ValueError('curve battery must be finite and positive')
        if len(self.soc_pct) != len(self.kw) or not self.soc_pct:
            raise ValueError('curve needs one kW value per SOC breakpoint')
        if any(b <= a for a, b in zip((0.0,) + self.soc_pct, self.soc_pct)) or abs(self.soc_pct[-1] - 100.0) > 1e-9:
            raise ValueError('curve SOC breakpoints must increase strictly and end at 100 %')
        for values in (self.kw, *self.station_kw.values()):
            if len(values) != len(self.soc_pct) or not all(math.isfinite(v) and v > 0 for v in values):
                raise ValueError('curve kW values must be finite and positive, one per band')
        uppers = [p / 100.0 * self.battery_kwh for p in self.soc_pct]
        lowers = [0.0] + uppers[:-1]
        self._bands = {None: tuple(zip(lowers, uppers, self.kw))}
        for station, values in self.station_kw.items():
            self._bands[station] = tuple(zip(lowers, uppers, values))

    # -- construction / identity
    @classmethod
    def from_record(cls, record):
        if record.get('semantics') != 'step':
            raise ValueError(f"unsupported charge curve semantics {record.get('semantics')!r}")
        return cls(record['battery_kwh'], record['soc_pct_upper'], record['kw'],
                   record.get('station_kw'), name=record.get('name', 'step'))

    def record(self):
        out = {'name': self.name, 'semantics': 'step', 'battery_kwh': self.battery_kwh,
               'soc_pct_upper': list(self.soc_pct), 'kw': list(self.kw),
               'applies_to': 'every station without a station_kw override'}
        if self.station_kw:
            out['station_kw'] = {s: list(v) for s, v in sorted(self.station_kw.items())}
        if self.name == 'giro':
            out['source'] = GIRO_CURVE_SOURCE
        return out

    def __repr__(self):
        return f'StepChargeCurve({self.name!r}, battery={self.battery_kwh:g})'

    # -- physics
    def bands(self, station):
        """((lo_kwh, hi_kwh, kW), ...) of ``station`` (station-specific row or the default row)."""
        return self._bands.get(base_station_name(station), self._bands[None])

    @property
    def min_kw(self):
        return min(min(v) for v in [self.kw, *self.station_kw.values()])

    def max_kw(self, station):
        return max(kw for _lo, _hi, kw in self.bands(station))

    def _check(self, s0, s1):
        s0, s1 = float(s0), float(s1)
        if not (math.isfinite(s0) and math.isfinite(s1)):
            raise ValueError('non-finite SOC on the charge curve')
        if s0 < -1e-6 or s1 > self.battery_kwh + 1e-6:
            raise ValueError(f'SOC {s0}..{s1} kWh outside the curve battery 0..{self.battery_kwh} kWh')
        return max(0.0, s0), min(self.battery_kwh, s1)

    def minutes(self, station, s0, s1):
        """Exact charging minutes from s0 to s1 kWh (0 if s1 <= s0)."""
        s0, s1 = self._check(s0, s1)
        if s1 <= s0:
            return 0.0
        total = 0.0
        for lo, hi, kw in self.bands(station):
            a, b = max(s0, lo), min(s1, hi)
            if b > a:
                total += (b - a) * 60.0 / kw
        return total

    def profile(self, station, s0, s1):
        """((t_a, t_b, kW), ...): minute offsets from the charge start of each band piece, in order."""
        s0, s1 = self._check(s0, s1)
        out, t = [], 0.0
        for lo, hi, kw in self.bands(station):
            a, b = max(s0, lo), min(s1, hi)
            if b > a:
                dt = (b - a) * 60.0 / kw
                out.append((t, t + dt, kw))
                t += dt
        return tuple(out)

    def energy_in(self, station, s0, dt):
        """kWh delivered by ``dt`` minutes of charging from s0 kWh; stops at the full battery."""
        s, _ = self._check(s0, s0)
        left = max(0.0, float(dt))
        gained = 0.0
        for lo, hi, kw in self.bands(station):
            if left <= 0.0:
                break
            if hi <= s + _EPS:
                continue
            room = hi - max(s, lo)
            need = room * 60.0 / kw
            if left >= need:
                gained += room
                s = hi
                left -= need
            else:
                gained += kw * left / 60.0
                left = 0.0
        return gained


def giro_terminal_curve(battery_kwh=240.0):
    """GIRO's terminal-charger SOC curve (step semantics) on a ``battery_kwh`` battery."""
    return StepChargeCurve(battery_kwh, GIRO_CURVE_SOC_PCT, GIRO_CURVE_KW, GIRO_CURVE_STATION_KW, name='giro')


CHARGE_CURVES = {'giro': giro_terminal_curve}

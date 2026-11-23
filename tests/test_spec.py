"""The IR: serialisation, validation and the structure/parameter split."""
import json

import pytest

from spec import LIMITS, LineSpec, StationSpec, reference_line


def test_reference_line_is_complete_and_ordered():
    line = reference_line()
    assert line.is_complete()
    assert line.station_names() == ["Cutting", "Machining", "Assembly", "Inspection"]


def test_missing_reports_unfitted_slots():
    s = StationSpec("Cutting", can_fail=True)
    assert set(s.missing()) == {"mean_time", "cv", "scrap_rate", "mtbf", "mttr"}


def test_a_reliable_station_does_not_need_mtbf():
    s = StationSpec("Inspection", can_fail=False, mean_time=2.0, cv=0.2,
                    scrap_rate=0.01)
    assert s.missing() == []


def test_structure_only_drops_every_parameter():
    bare = reference_line().structure_only()
    assert not bare.is_complete()
    for s in bare.stations:
        assert s.mean_time is None and s.cv is None and s.scrap_rate is None
        # structure survives
        assert s.machines >= 1


def test_with_parameters_fills_slots_without_touching_structure():
    bare = reference_line().structure_only()
    filled = bare.with_parameters({"Cutting": {"mean_time": 1.5, "cv": 0.3}})
    cutting = filled.stations[0]
    assert cutting.mean_time == 1.5 and cutting.cv == 0.3
    assert cutting.machines == bare.stations[0].machines
    assert cutting.buffer_size == bare.stations[0].buffer_size


def test_with_parameters_ignores_unknown_fields():
    bare = reference_line().structure_only()
    filled = bare.with_parameters({"Cutting": {"nonsense": 1.0, "mean_time": 2.0}})
    assert filled.stations[0].mean_time == 2.0


def test_json_round_trip_is_lossless():
    line = reference_line()
    again = LineSpec.from_json(line.to_json())
    assert again.to_dict() == line.to_dict()


def test_unknown_field_is_rejected():
    d = reference_line().to_dict()
    d["stations"][0]["speed"] = 3
    with pytest.raises(ValueError, match="unknown station field"):
        LineSpec.from_dict(d)


def test_unknown_top_level_field_is_rejected():
    d = reference_line().to_dict()
    d["layout"] = "serial"
    with pytest.raises(ValueError, match="unknown spec field"):
        LineSpec.from_dict(d)


def test_station_without_name_is_rejected():
    with pytest.raises(ValueError, match="missing 'name'"):
        StationSpec.from_dict({"machines": 2})


def test_spec_without_stations_is_rejected():
    with pytest.raises(ValueError, match="stations"):
        LineSpec.from_dict({"name": "x"})


def test_boolean_is_not_accepted_as_a_number():
    with pytest.raises(TypeError):
        StationSpec.from_dict({"name": "A", "mean_time": True})


def test_can_fail_is_inferred_from_an_mtbf():
    s = StationSpec.from_dict({"name": "A", "mtbf": 300.0})
    assert s.can_fail is True


def test_bottleneck_is_the_slowest_effective_station():
    # Machining: 2 machines x 6 min with 180/205 availability is the slowest.
    assert reference_line().bottleneck() == "Machining"


def test_bottleneck_is_unknown_without_parameters():
    assert reference_line().structure_only().bottleneck() is None


def test_capacity_bound_accounts_for_downstream_scrap():
    line = reference_line()
    bound = line.capacity_bound_per_hour()
    raw = 60.0 * 2 / 6.0 * (180.0 / 205.0)
    assert 0 < bound < raw        # yield losses pull the bound below the rate


def test_limits_cover_every_checked_field():
    for f in ("machines", "buffer_size", "mean_time", "cv", "mtbf", "mttr",
              "scrap_rate"):
        assert f in LIMITS

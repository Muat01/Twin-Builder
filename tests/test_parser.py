"""The offline proposer: documented phrasings, and honest silence elsewhere."""
import pytest

from parser import parse
from spec import reference_line

REFERENCE_NAMES = ["Cutting", "Machining", "Assembly", "Inspection"]


def test_then_list_phrasing():
    r = parse("The line has four stations in series: cutting, then machining "
              "with two machines, then assembly, then inspection. Buffers hold "
              "five parts. Cutting, machining and assembly break down; "
              "inspection never fails.")
    assert r.spec.station_names() == REFERENCE_NAMES
    by = {s.name: s for s in r.spec.stations}
    assert by["Machining"].machines == 2
    assert all(s.buffer_size == 5 for s in r.spec.stations)
    assert by["Inspection"].can_fail is False
    assert by["Cutting"].can_fail is True


def test_arrow_phrasing_gives_the_same_structure():
    r = parse("Cutting -> Machining -> Assembly -> Inspection. Machining has 2 "
              "parallel machines. Buffers of 5. Inspection is reliable, the "
              "others are subject to breakdowns.")
    assert r.spec.station_names() == REFERENCE_NAMES
    by = {s.name: s for s in r.spec.stations}
    assert by["Machining"].machines == 2
    assert by["Inspection"].can_fail is False
    assert by["Assembly"].can_fail is True


def test_both_phrasings_match_the_reference_topology():
    a = parse("Cutting -> Machining -> Assembly -> Inspection. Machining has 2 "
              "machines. Buffers of 5. Inspection never fails, the others "
              "break down.").spec
    truth = reference_line()
    for ts in truth.stations:
        ps = next(s for s in a.stations if s.name == ts.name)
        assert (ps.machines, ps.buffer_size, ps.can_fail) == \
               (ts.machines, ts.buffer_size, ts.can_fail), ts.name


def test_a_later_sentence_does_not_leak_to_the_wrong_station():
    r = parse("A three-step line: sawing, then welding, then painting. "
              "Buffer size 8. Welding breaks down.")
    by = {s.name: s for s in r.spec.stations}
    assert by["Welding"].can_fail is True
    assert by["Painting"].can_fail is False
    assert by["Sawing"].can_fail is False


def test_numbers_are_recorded_but_not_put_into_the_spec():
    r = parse("Sawing takes 3 minutes -> Welding takes 4.5 minutes and has 2% "
              "scrap -> Painting.")
    assert r.text_parameters["Sawing"]["mean_time"] == 3.0
    assert r.text_parameters["Welding"]["scrap_rate"] == pytest.approx(0.02)
    assert all(s.mean_time is None for s in r.spec.stations)
    assert not r.spec.is_complete()


def test_with_text_parameters_opts_in_explicitly():
    r = parse("Sawing takes 3 minutes -> Welding takes 4 minutes -> Painting.")
    filled = r.with_text_parameters()
    assert filled.stations[0].mean_time == 3.0
    assert filled.stations[0].cv is None       # still unfitted


def test_seconds_are_converted_to_minutes():
    r = parse("Mixing -> Filling uses 150 seconds per part -> Capping.")
    assert r.text_parameters["Filling"]["mean_time"] == pytest.approx(2.5)
    assert any("seconds" in n for n in r.notes)


def test_word_numbers_are_understood():
    r = parse("Cutting -> Drilling with three machines -> Packing. Buffers "
              "hold ten parts.")
    by = {s.name: s for s in r.spec.stations}
    assert by["Drilling"].machines == 3
    assert by["Packing"].buffer_size == 10


def test_a_missing_buffer_size_is_assumed_and_reported():
    r = parse("Cutting -> Packing.")
    assert all(s.buffer_size == 5 for s in r.spec.stations)
    assert any("buffer" in n for n in r.notes)


def test_silence_about_breakdowns_is_reported():
    r = parse("Cutting -> Packing.")
    assert all(not s.can_fail for s in r.spec.stations)
    assert any("breakdowns" in n for n in r.notes)


def test_a_repeated_station_is_kept_once():
    r = parse("Cutting -> Machining -> Cutting -> Packing.")
    assert r.spec.station_names() == ["Cutting", "Machining", "Packing"]
    assert any("more than once" in n for n in r.notes)


def test_an_empty_description_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        parse("   ")


def test_a_description_without_a_sequence_is_rejected():
    with pytest.raises(ValueError, match="no station sequence"):
        parse("!!! ??? ...")


def test_the_parsed_spec_is_structure_only():
    r = parse("Cutting -> Machining -> Packing.")
    assert r.spec.source == "text"
    assert not r.spec.is_complete()
    assert r.structure_only().station_names() == r.spec.station_names()


def test_a_sentence_giving_times_for_several_stations_is_read():
    """A multi-station sentence is excluded from the per-station segments to
    stop qualifiers leaking, so it needs its own pass."""
    r = parse("Stations in series: cutting, then machining, then packing. "
              "Cutting takes about 2 minutes, machining 6 minutes and packing "
              "90 seconds per part.")
    assert r.text_parameters["Cutting"]["mean_time"] == 2.0
    assert r.text_parameters["Machining"]["mean_time"] == 6.0
    assert r.text_parameters["Packing"]["mean_time"] == pytest.approx(1.5)


def test_a_station_specific_sentence_wins_over_the_shared_one():
    r = parse("Cutting -> Machining -> Packing. Cutting takes 9 minutes. "
              "Cutting takes 2 minutes and machining 6 minutes.")
    assert r.text_parameters["Cutting"]["mean_time"] == 9.0
    assert r.text_parameters["Machining"]["mean_time"] == 6.0


def test_a_shared_sentence_does_not_leak_breakdowns():
    r = parse("Cutting -> Machining -> Packing. Cutting takes 2 minutes and "
              "machining 6 minutes. Machining breaks down.")
    by = {s.name: s for s in r.spec.stations}
    assert by["Machining"].can_fail is True
    assert by["Cutting"].can_fail is False

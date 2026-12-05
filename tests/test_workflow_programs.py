from jevbench.techniques.workflow_programs import bind, induce, skeleton_regex

GOAL = "Search for Economy class flights from Boston to Seattle on 2026-12-14 for 2 passengers."
STEPS = [
    {"kind": "fill", "label": "From", "role": "textbox", "value": "", "text": "Boston"},
    {"kind": "fill", "label": "To", "role": "textbox", "value": "", "text": "Seattle"},
    {"kind": "fill", "label": "Departure date", "role": "textbox", "value": "", "text": "2026-12-14"},
    {"kind": "select", "label": "Passengers → 2", "role": "combobox", "value": "2", "text": None},
    {"kind": "click", "label": "Search flights", "role": "button", "value": "", "text": None},
]


def test_induces_task_values_as_slots_and_binds_a_new_goal():
    skeleton, program = induce(GOAL, STEPS)
    assert skeleton == "Search for Economy class flights from {2} to {1} on {0} for {3} passengers."
    found = skeleton_regex(skeleton).fullmatch(
        "Search for Economy class flights from New York to San Francisco on 2027-01-09 for 3 passengers.")
    slots = {key[1:]: value for key, value in found.groupdict().items()}
    assert [bind(s["text"], slots) for s in program[:3]] == ["New York", "San Francisco", "2027-01-09"]
    assert (bind(program[3]["label"], slots), bind(program[3]["value"], slots)) == ("Passengers → 3", "3")
    assert program[4]["label"] == "Search flights"

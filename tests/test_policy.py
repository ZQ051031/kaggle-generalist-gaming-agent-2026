from io import BytesIO
from queue import SimpleQueue

from PIL import Image, ImageDraw

from gaming_agent.mock_protocol import Observation, tool_specs
from gaming_agent.model import LocalModel
from gaming_agent.policy import Brief, Policy
from gaming_agent.protocol import Actions, TOOLS
from gaming_agent.vision import Blob, route, thumbnail


def observation(description="", controls="", elapsed=0.0, objects=(), score=0, result=None):
    image = Image.new("RGB", (320, 240), "#101521")
    draw = ImageDraw.Draw(image)
    for color, bounds in objects:
        draw.rectangle(bounds, color)
    data = BytesIO()
    image.save(data, format="JPEG")
    return Observation(data.getvalue(), (), (),
                       {"description": description, "controls": controls, "width": 320,
                        "height": 240, "score": score},
                       elapsed, result)


def test_click_coordinates_and_schema():
    obs = observation("Click red targets", "Click with the mouse",
                      objects=[("red", (265, 143, 285, 163)), ("green", (152, 112, 168, 128))])
    tool, params = Policy().step(obs, tool_specs())
    assert tool == "click"
    assert abs(275 - params["x"]) <= 3
    assert abs(153 - params["y"]) <= 3


def test_steers_from_visible_player_to_target():
    obs = observation("Move the green paddle horizontally to catch yellow balls.", "Left and right arrows.",
                      objects=[("#37ff35", (77, 202, 113, 213)), ("yellow", (240, 120, 256, 136))])
    assert Policy().step(obs, tool_specs()) == ("press_key", {"key": "ArrowRight", "duration_ms": 200})


def test_route_avoids_crossing_visible_wall():
    obs = observation(objects=[("#586477", (147, 85, 173, 150))])
    assert route(thumbnail(obs.image), Blob(129, 116, "green", 20, 0),
                 Blob(221, 116, "yellow", 20, 0), 320, 240)[0] == 0


def test_maze_steering_checks_axis_even_when_diagonal_is_clear():
    obs = observation("Guide the green avatar around walls to collect yellow coins.", "Use arrow keys.",
                      objects=[("#37ff35", (102, 172, 118, 188)), ("yellow", (250, 76, 266, 92)),
                               ("#586477", (160, 172, 215, 191))])
    tool, params = Policy().step(obs, tool_specs())
    assert tool == "press_key"
    assert params["key"] == "ArrowUp"


def test_gameplay_can_use_key_that_also_restarts():
    policy = Policy()
    obs = observation(controls="Press Space to jump. Press Space to restart.")
    assert policy.step(obs, tool_specs()) == ("press_key", {"key": "Space", "duration_ms": 200})


def test_gameplay_accepts_bare_binding_for_restart_key():
    obs = observation(controls="Enter to fire. Press Enter to restart.")
    assert Policy().step(obs, tool_specs()) == ("press_key", {"key": "Enter", "duration_ms": 200})


def test_brief_includes_space_after_arrow_key_clause():
    brief = Brief.parse({"controls": "Arrow keys to move; Space to jump"})
    assert "Space" in brief.keys


def test_bare_wasd_uses_directional_gameplay_keys():
    for controls in ("WASD", "W/A/S/D"):
        policy = Policy()
        assert policy.step(observation(controls=controls), tool_specs())[1]["key"] == "a"
        assert policy.brief.direction == ("a", "d", "w", "s")


def test_description_start_hint_does_not_supply_gameplay_bindings():
    obs = observation(description="Press Q to start. Press Z to fire.", controls="Arrow keys to move.")
    policy = Policy()
    assert policy.step(obs, tool_specs())[1]["key"] == "q"
    assert "z" not in policy.brief.controls.keys_for("gameplay")


def test_one_key_can_have_multiple_purposes_in_one_clause():
    brief = Brief.parse({"controls": "Press Space to start or jump"})
    assert brief.controls.keys_for("start") == ("Space",)
    assert brief.controls.keys_for("gameplay") == ("Space",)


def test_again_after_dying_is_a_restart_cue():
    brief = Brief.parse({"controls": "Press Q again after dying"})
    assert brief.controls.keys_for("restart") == ("q",)
    assert not brief.controls.keys_for("start")


def test_explores_after_description_only_keyboard_start():
    title = observation(description="Press Q to start.")
    field = observation(objects=[("#707070", (0, 0, 319, 239))])
    policy = Policy()
    assert policy.step(title, tool_specs())[1]["key"] == "q"
    for _ in range(2):
        assert policy.step(field, tool_specs())[0] == "wait"
    assert policy.step(field, tool_specs())[1]["key"] == "ArrowLeft"


def test_restart_and_try_again_does_not_bind_a_gameplay_key():
    brief = Brief.parse({"controls": "Press R to restart and try again"})
    assert brief.controls.keys_for("restart") == ("r",)
    assert not brief.controls.keys_for("gameplay")


def test_bare_restart_clause_is_not_a_gameplay_binding():
    obs = observation(controls="Press X to fire; Space to restart")
    policy = Policy()
    assert policy.step(obs, tool_specs())[1]["key"] == "x"
    assert policy.step(obs, tool_specs())[1]["key"] == "x"
    assert policy.navigator.restart == ("Space",)


def test_menu_play_clause_is_not_a_gameplay_binding():
    title = observation(controls="Enter to play. Press Enter to restart.")
    field = observation(objects=[("#707070", (0, 0, 319, 239))])
    policy = Policy()
    assert policy.step(title, tool_specs())[1]["key"] == "Enter"
    for _ in range(2):
        assert policy.step(field, tool_specs())[0] == "wait"
    assert not policy.brief.controls.keys_for("gameplay")
    assert policy.step(field, tool_specs())[1]["key"] == "ArrowLeft"


def test_objective_prose_does_not_bind_restart_key_during_play():
    obs = observation(description="Escape to safety", controls="Press Escape to restart.")
    assert Policy().step(obs, tool_specs()) == ("skip", {})


def test_control_prose_does_not_bind_space():
    obs = observation(controls="Leave space for new blocks. Press R to rotate.")
    assert Policy().step(obs, tool_specs()) == ("press_key", {"key": "r", "duration_ms": 200})


def test_control_prose_does_not_make_restart_space_a_gameplay_key():
    obs = observation(controls="Leave space for new blocks. Press Space to restart.")
    assert Policy().step(obs, tool_specs()) == ("skip", {})


def test_restart_key_with_extra_whitespace_stays_out_of_gameplay():
    obs = observation(controls="Press Space  to  restart.")
    assert Policy().step(obs, tool_specs()) == ("skip", {})


def test_feedback_and_elapsed_rollback():
    policy = Policy()
    specs = tool_specs()
    policy.step(observation(controls="Press a or press b", elapsed=5), specs)
    first = policy.last_choice
    assert first[0] == "key"
    policy.step(observation(controls="Press a or press b", elapsed=5.2, score=1), specs)
    assert policy.feedback[first] == (1.0, 1)
    policy.step(observation(controls="Press Enter", elapsed=0), specs)
    assert policy.brief.keys == ("Enter",)
    assert not policy.feedback


def test_schema_supports_all_mock_tools_and_rejects_invalid_actions():
    actions = Actions(tool_specs(), 320, 240)
    key = {"key": "Space"}
    xy = {"x": 0, "y": 239}
    proposals = {
        "click": xy, "move": xy, "drag": {**xy, "to_x": 319, "to_y": 0, "duration_ms": 200},
        "scroll": {**xy, "delta_x": 0, "delta_y": -10},
        "press_key": {**key, "duration_ms": 50}, "hold_keys": {"keys": ["Space"], "duration_ms": 50},
        "key_down": key, "key_up": key, "wait": {"duration_ms": 100}, "skip": {},
        "sequence": {"steps": [{"at_ms": 0, "tool": "click", "params": xy}]},
    }
    assert proposals.keys() == TOOLS
    for tool, params in proposals.items():
        assert actions.accepts({"tool": tool, "params": params}) == (tool, params)
    assert actions.make("click", x=-1, y=5) is None
    assert actions.make("click", x=True, y=5) is None
    assert actions.make("click", x=7) is None
    assert actions.make("press_key", key="", duration_ms=100) is None
    assert actions.make("sequence", steps=proposals["sequence"]["steps"] * 201) is None


def test_model_freshness_and_schema_fallback():
    model = LocalModel(8000, "test")
    model.results = SimpleQueue()
    model.results.put((1, 2, {"tool": "click", "params": {"x": 2, "y": 2}}))
    assert model.poll(2, 3, "", b"", {}) is None
    model.results.put((2, 2, {"tool": "click", "params": {"x": 2, "y": 2}}))
    assert model.poll(2, 6, "", b"", {}) is None
    model.results.put((2, 6, {"tool": "click", "params": {"x": 2, "y": 2}}))
    assert model.poll(2, 8, "", b"", {})["tool"] == "click"

    class InvalidModel:
        def poll(self, *_):
            return {"tool": "click", "params": {"x": 500, "y": 300}}

    obs = observation(controls="Press Enter")
    assert Policy(InvalidModel()).step(obs, tool_specs())[0] == "press_key"


def test_model_action_with_forbidden_parameter_falls_back_to_cpu():
    class InvalidModel:
        def poll(self, *_):
            return {"tool": "click", "params": {"x": 20, "y": 30, "forbidden": True}}

    obs = observation(controls="Press Enter")
    assert Policy(InvalidModel()).step(obs, tool_specs()) == (
        "press_key", {"key": "Enter", "duration_ms": 200},
    )

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from gaming_agent import menu
from gaming_agent.menu import MenuNavigator
from gaming_agent.mock_protocol import tool_specs
from gaming_agent.policy import Brief
from gaming_agent.protocol import Actions


def screen(*ys, x=78, label="PLAY"):
    image = Image.new("RGB", (112, 84), "#17171b")
    draw = ImageDraw.Draw(image)
    for y in ys:
        draw.rectangle((x - 20, y - 6, x + 20, y + 6), "#36363a", "#909094")
        draw.text((x - 13, y - 5), label, fill="white")
    return np.asarray(image)


def test_explores_visual_buttons_and_reuses_successful_start():
    nav = MenuNavigator(Brief.parse({"controls": "Click Play to start."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    menu = screen(33, 52)
    gameplay = np.full((84, 112, 3), 95, dtype=np.uint8)

    first = nav.step(menu, actions)
    assert first[0] == "click"
    assert abs(first[1]["x"] - 780) < 20
    assert abs(first[1]["y"] - 330) < 20
    assert nav.step(menu, actions)[0] == "wait"
    assert nav.step(menu, actions)[0] == "wait"
    second = nav.step(menu, actions)
    assert second[0] == "click"
    assert abs(second[1]["y"] - 520) < 20
    nav.step(gameplay, actions)
    nav.step(gameplay, actions)
    assert nav.step(gameplay, actions) is None
    assert nav.state == "playing"
    assert nav.step(menu, actions) == second


def test_uses_brief_start_and_restart_keys_only_outside_active_play():
    nav = MenuNavigator(Brief.parse({"controls": "Press Space to start. Press 'R' to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    blank = np.zeros((84, 112, 3), dtype=np.uint8)
    title = screen()
    assert nav.step(blank, actions)[0] == "wait"
    assert nav.state == "loading"
    assert nav.step(title, actions)[1]["key"] == "Space"
    for value in (60, 90, 120, 150, 180):
        field = np.full(title.shape, value, dtype=np.uint8)
        nav.step(field, actions)
    assert nav.state == "playing"
    field = field.copy()
    field[42, ::4] = 235
    assert nav.step(field, actions) is None
    for _ in range(4):
        assert nav.step(field, actions) is None
    assert nav.step(field, actions)[1]["key"] == "r"
    assert nav.state == "dialog"


def test_restarts_when_new_retry_text_appears_over_a_dimmed_field():
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = np.full((84, 112, 3), 120, dtype=np.uint8)
    assert nav.step(field, actions) is None
    end = field // 2
    end[40, ::3] = 245
    for _ in range(5):
        assert nav.step(end, actions) is None
    assert nav.step(end, actions)[1]["key"] == "r"


def test_bonus_text_does_not_trigger_restart():
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = Image.new("RGB", (112, 84), "#555555")
    assert nav.step(np.asarray(field), actions) is None
    ImageDraw.Draw(field).text((32, 35), "BONUS +50", fill="white")
    for _ in range(8):
        assert nav.step(np.asarray(field), actions) is None
        assert nav.state == "playing"


def test_bonus_button_shape_is_not_clicked_during_play():
    nav = MenuNavigator(Brief.parse({}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = np.full((84, 112, 3), 95, dtype=np.uint8)
    assert nav.step(field, actions) is None
    for _ in range(8):
        assert nav.step(screen(42, x=56, label="BONUS"), actions) is None


def test_claim_bonus_button_is_clicked_without_restarting():
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = Image.new("RGB", (112, 84), "#555555")
    assert nav.step(np.asarray(field), actions) is None
    draw = ImageDraw.Draw(field)
    draw.rectangle((24, 34, 88, 50), "#36363a", "#909094")
    draw.text((28, 36), "Claim Bonus", fill="white")
    results = [nav.step(np.asarray(field), actions) for _ in range(9)]
    clicks = [action for action in results if action and action[0] == "click"]
    assert len(clicks) == 1
    assert abs(clicks[0][1]["x"] - 560) < 20
    assert all(action is None or action[0] == "click" for action in results)
    assert nav.state == "playing"


def test_new_claim_label_at_same_position_gets_clicked(monkeypatch):
    monkeypatch.setattr(menu, "classify_prompt", lambda image, **options: "claim")
    nav = MenuNavigator(Brief.parse({}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    assert nav.step(screen(), actions) is None
    first = screen(42, x=56, label="CLAIM")
    second = screen(42, x=56, label="REDEEM")
    click = nav.step(first, actions)
    assert click[0] == "click"
    assert nav.step(first, actions) is None
    assert nav.step(second, actions) == click
    assert nav.step(second, actions) is None


def test_small_claim_amount_change_gets_another_click(monkeypatch):
    monkeypatch.setattr(menu, "classify_prompt", lambda image, **options: "claim")
    nav = MenuNavigator(Brief.parse({}))
    actions = Actions(tool_specs(1600, 1120), 1600, 1120)
    field = Image.new("RGB", (160, 112), "#555555")
    assert nav.step(np.asarray(field), actions) is None

    def offer(amount):
        image = field.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((45, 46, 116, 65), "#36363a", "#909094")
        draw.text((50, 50), f"Claim {amount}", fill="white")
        jpeg = BytesIO()
        image.resize((640, 448), Image.Resampling.NEAREST).save(jpeg, format="JPEG")
        return np.asarray(image), jpeg.getvalue()

    first, second = offer(25), offer(26)
    click = nav.step(first[0], actions, first[1])
    assert click[0] == "click"
    assert nav.step(first[0], actions, first[1]) is None
    assert nav.step(first[0], actions, second[1]) == click
    assert nav.step(second[0], actions, second[1]) is None


def test_resized_claim_with_new_amount_gets_clicked(monkeypatch):
    monkeypatch.setattr(menu, "classify_prompt", lambda image, **options: "claim")
    nav = MenuNavigator(Brief.parse({}))
    actions = Actions(tool_specs(1600, 1120), 1600, 1120)
    field = Image.new("RGB", (160, 112), "#555555")
    assert nav.step(np.asarray(field), actions) is None

    def offer(width, amount):
        image = field.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((80 - width, 46, 80 + width, 65), "#36363a", "#909094")
        draw.text((61, 50), f"Claim {amount}", fill="white")
        return np.asarray(image)

    first, second = offer(33, 25), offer(37, 26)
    click = nav.step(first, actions)
    assert click[0] == "click"
    assert nav.step(second, actions) == click
    assert nav.step(second, actions) is None


def test_animated_decoration_does_not_reclick_claim(monkeypatch):
    monkeypatch.setattr(menu, "classify_prompt", lambda image, **options: "claim")
    monkeypatch.setattr(menu, "read_claim_label", lambda image: None)
    nav = MenuNavigator(Brief.parse({}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    assert nav.step(screen(), actions) is None
    normal = screen(42, x=56, label="CLAIM")
    animated = normal.copy()
    animated[45, 39:42] = 245
    assert nav.step(normal, actions)[0] == "click"
    assert nav.step(animated, actions) is None
    assert nav.step(normal, actions) is None


def test_wrapped_claim_bonus_button_is_clicked():
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1600, 1120), 1600, 1120)
    field = Image.new("RGB", (160, 112), "#555555")
    assert nav.step(np.asarray(field), actions) is None
    draw = ImageDraw.Draw(field)
    draw.rectangle((50, 46, 111, 65), "#36363a", "#909094")
    draw.text((62, 46), "Claim", fill="white")
    draw.text((62, 55), "Bonus", fill="white")
    results = [nav.step(np.asarray(field), actions) for _ in range(9)]
    assert [action[0] for action in results if action] == ["click"]
    assert nav.state == "playing"


def test_bonus_amount_above_continue_is_claimed_without_restarting():
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1600, 1120), 1600, 1120)
    field = Image.new("RGB", (160, 112), "#555555")
    assert nav.step(np.asarray(field), actions) is None
    draw = ImageDraw.Draw(field)
    draw.rectangle((50, 46, 111, 65), "#36363a", "#909094")
    draw.text((62, 46), "+25", fill="white")
    draw.text((62, 55), "Continue", fill="white")
    results = [nav.step(np.asarray(field), actions) for _ in range(9)]
    assert [action[0] for action in results if action] == ["click"]
    assert nav.state == "playing"


def test_retry_text_still_triggers_restart():
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = Image.new("RGB", (112, 84), "#555555")
    assert nav.step(np.asarray(field), actions) is None
    ImageDraw.Draw(field).text((22, 35), "PRESS R TO RETRY", fill="white")
    for _ in range(5):
        assert nav.step(np.asarray(field), actions) is None
    assert nav.step(np.asarray(field), actions)[1]["key"] == "r"


def test_menu_falls_back_to_pixels_if_prompt_reader_raises(monkeypatch):
    def broken_reader(image, **kwargs):
        raise RuntimeError("prompt reader failed")

    monkeypatch.setattr(menu, "classify_prompt", broken_reader)
    nav = MenuNavigator(Brief.parse({"controls": "Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = Image.new("RGB", (112, 84), "#555555")
    assert nav.step(np.asarray(field), actions) is None
    ImageDraw.Draw(field).text((22, 35), "PRESS R TO RETRY", fill="white")
    for _ in range(5):
        assert nav.step(np.asarray(field), actions) is None
    assert nav.step(np.asarray(field), actions)[1]["key"] == "r"
    assert nav.step(screen(42, x=56), actions)[0] == "wait"
    assert nav.step(screen(42, x=56), actions)[0] == "wait"
    nav.step(screen(42, x=56), actions)


def test_successive_menus_can_share_the_same_button_position():
    nav = MenuNavigator(Brief.parse({"controls": "Click Play to start."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    first_menu = screen(42, label="PLAY")
    next_menu = screen(42, label="GO")
    first = nav.step(first_menu, actions)
    assert first[0] == "click"
    assert nav.step(next_menu, actions)[0] == "wait"
    assert nav.step(next_menu, actions)[0] == "wait"
    assert nav.step(next_menu, actions) == first


def test_animated_menu_keeps_failed_button_attempts():
    nav = MenuNavigator(Brief.parse({"controls": "Click Play to start."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    menu = screen(33, 52)
    animated = menu.copy()
    animated[:, :40] = 90

    first = nav.step(menu, actions)
    assert first[0] == "click"
    assert abs(first[1]["y"] - 330) < 20
    nav.step(animated, actions)
    nav.step(menu, actions)
    second = nav.step(animated, actions)
    assert second[0] == "click"
    assert abs(second[1]["y"] - 520) < 20


def test_quiet_gameplay_is_not_a_restart_dialog():
    nav = MenuNavigator(Brief.parse({"controls": "Press Space to start. Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    assert nav.step(screen(), actions)[1]["key"] == "Space"
    gameplay = np.full((84, 112, 3), 95, dtype=np.uint8)
    nav.step(gameplay, actions)
    nav.step(gameplay, actions)
    for _ in range(10):
        assert nav.step(gameplay, actions) is None
        assert nav.state == "playing"


def test_stalled_run_with_tiny_restart_prompt_uses_known_restart_key():
    nav = MenuNavigator(Brief.parse({"controls": "Press any key to begin. Arrow keys to move. Press R to play again."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = np.broadcast_to(np.arange(70, 182, dtype=np.uint8)[None, :, None], (84, 112, 3)).copy()
    assert nav.step(screen(), actions)[1]["key"] == "ArrowLeft"
    for _ in range(3):
        nav.step(field, actions)
    for _ in range(2):
        for _ in range(4):
            field = np.roll(field, 16, axis=1)
            assert nav.step(field, actions) is None
        terminal = field.copy()
        terminal[59, 3:33:3] = 220
        terminal_alt = terminal.copy()
        terminal_alt[60, 34:42] = 230
        for _ in range(10):
            assert nav.step(terminal, actions) is None
        attempts = [nav.step(terminal if turn % 2 else terminal_alt, actions) for turn in range(80)]
        assert [action[1]["key"] for action in attempts if action and action[0] == "press_key"] == [
            "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "r"
        ]


def test_small_avatar_responds_to_input_without_triggering_restart():
    nav = MenuNavigator(Brief.parse({"controls": "Arrow keys to move. Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    field = np.broadcast_to(np.arange(70, 182, dtype=np.uint8)[None, :, None], (84, 112, 3))
    for offset in (0, 16, 32, 48, 64):
        nav.step(np.roll(field, offset, axis=1), actions)
    field = np.roll(field, 64, axis=1)
    avatar_x = 15
    for _ in range(60):
        frame = field.copy()
        frame[62:65, avatar_x:avatar_x + 3] = 250
        action = nav.step(frame, actions) or actions.key("ArrowRight")
        if action[0] == "press_key":
            assert action[1]["key"] != "r"
            avatar_x += -1 if action[1]["key"] == "ArrowLeft" else 1


def test_restarts_when_keyboard_title_returns():
    nav = MenuNavigator(Brief.parse({"controls": "Press Space to start, and again after dying."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    title = screen()
    gameplay = np.full(title.shape, 95, dtype=np.uint8)
    assert nav.step(title, actions)[1]["key"] == "Space"
    for _ in range(3):
        nav.step(gameplay, actions)
    assert nav.state == "playing"
    for _ in range(5):
        assert nav.step(title, actions) is None
    assert nav.step(title, actions)[1]["key"] == "Space"


def test_remembers_title_after_any_key_start():
    nav = MenuNavigator(Brief.parse({"controls": "Press any key to start. Press R to restart."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    title = screen()
    field = np.full(title.shape, 95, dtype=np.uint8)
    assert nav.step(title, actions)[0] == "press_key"
    for _ in range(3):
        nav.step(field, actions)
    assert nav.state == "playing"
    for _ in range(5):
        assert nav.step(title, actions) is None
    assert nav.step(title, actions)[1]["key"] == "r"


def test_quiet_keyboard_game_ignores_existing_status_panel():
    nav = MenuNavigator(Brief.parse({"controls": "Press Enter to start."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    title = screen()
    field = np.broadcast_to(np.arange(70, 182, dtype=np.uint8)[None, :, None], title.shape).copy()
    field[36:49, 36:77] = screen(42, x=56)[36:49, 36:77]
    assert nav.step(title, actions)[1]["key"] == "Enter"
    for _ in range(2):
        nav.step(field, actions)
    for _ in range(6):
        assert nav.step(field, actions) is None
        assert nav.state == "playing"


def test_clicks_continue_over_textured_game_after_keyboard_start():
    nav = MenuNavigator(Brief.parse({"controls": "Press Enter to start."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    title = screen()
    field = np.broadcast_to(np.arange(70, 182, dtype=np.uint8)[None, :, None], title.shape)
    assert nav.step(title, actions)[1]["key"] == "Enter"
    for _ in range(3):
        nav.step(field, actions)
    assert nav.state == "playing"

    dialog = field.copy()
    dialog[36:49, 36:77] = screen(42, x=56)[36:49, 36:77]
    for _ in range(2):
        assert nav.step(dialog, actions) is None
    tool, params = nav.step(dialog, actions)
    assert tool == "click"
    assert abs(params["x"] - 560) < 20
    assert abs(params["y"] - 420) < 20


def test_keyboard_start_can_open_a_stable_textured_menu():
    nav = MenuNavigator(Brief.parse({"controls": "Press Enter to start."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    title = screen()
    menu = np.broadcast_to(np.arange(70, 182, dtype=np.uint8)[None, :, None], title.shape).copy()
    menu[23:36, 36:77] = screen(29, x=56, label="GO")[23:36, 36:77]
    menu[44:57, 36:77] = screen(50, x=56, label="BACK")[44:57, 36:77]
    assert nav.step(title, actions)[1]["key"] == "Enter"
    for _ in range(2):
        assert nav.step(menu, actions)[0] == "wait"
    tool, params = nav.step(menu, actions)
    assert tool == "click"
    assert abs(params["y"] - 290) < 20


def _two_panel_scene(small_player=False):
    nav = MenuNavigator(Brief.parse({"controls": "Press Enter to start. Arrow keys to move."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    title = screen()
    field = np.broadcast_to(np.arange(70, 182, dtype=np.uint8)[None, :, None], title.shape)
    if small_player:
        field = field.copy()
        field[65:69, 24:28] = 230
    assert nav.step(title, actions)[1]["key"] == "Enter"
    for _ in range(3):
        nav.step(field, actions)
    assert nav.state == "playing"
    panels = field.copy()
    panels[23:36, 36:77] = screen(29, x=56)[23:36, 36:77]
    panels[44:57, 36:77] = screen(50, x=56)[44:57, 36:77]
    for _ in range(2):
        assert nav.step(panels, actions) is None
    return nav, actions, panels


def test_gameplay_reaction_prevents_clicking_status_panels():
    nav, actions, panels = _two_panel_scene()
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    reacted = panels.copy()
    reacted[60:72, 22:34] = 235
    assert nav.step(panels, actions)[0] == "wait"
    assert nav.step(reacted, actions) is None
    for _ in range(6):
        assert nav.step(reacted, actions) is None
        assert nav.state == "playing"


def test_small_player_movement_with_status_update_prevents_panel_clicks():
    nav, actions, panels = _two_panel_scene(small_player=True)
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    reacted = panels.copy()
    reacted[65:69, 24:28] = np.arange(94, 98, dtype=np.uint8)[None, :, None]
    reacted[65:69, 20:24] = 230
    reacted[23:36, 36:77] = screen(29, x=56, label="HP: 9")[23:36, 36:77]
    assert nav.step(reacted, actions) is None
    for _ in range(6):
        assert nav.step(reacted, actions) is None
        assert nav.state == "playing"


def test_unresponsive_textured_menu_gets_clicked_after_probe():
    nav, actions, panels = _two_panel_scene()
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    for _ in range(2):
        assert nav.step(panels, actions)[0] == "wait"
    assert nav.step(panels, actions)[0] == "click"


def test_focus_highlight_does_not_count_as_gameplay_reaction():
    nav, actions, panels = _two_panel_scene()
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    focused = panels.copy()
    focused[23:36, 36:77] = np.minimum(panels[23:36, 36:77].astype(int) + 40, 255)
    for _ in range(2):
        assert nav.step(focused, actions)[0] == "wait"
    assert nav.step(focused, actions)[0] == "click"


def test_focus_highlight_and_caption_change_still_get_menu_click():
    nav, actions, panels = _two_panel_scene()
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    focused = panels.copy()
    focused[23:36, 36:77] = np.minimum(panels[23:36, 36:77].astype(int) + 40, 255)
    caption = Image.fromarray(focused)
    ImageDraw.Draw(caption).text((25, 61), "Select a level", fill="white")
    for _ in range(2):
        assert nav.step(np.asarray(caption), actions)[0] == "wait"
    assert nav.step(np.asarray(caption), actions)[0] == "click"


def test_gameplay_probe_records_retry_prompt_if_run_ends():
    nav, actions, panels = _two_panel_scene()
    nav = MenuNavigator(Brief.parse({"controls": "Press Enter to start. Arrow keys to move. Press R to restart."}))
    assert nav.step(screen(), actions)[1]["key"] == "Enter"
    for _ in range(2):
        assert nav.step(panels, actions)[0] == "wait"
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    end = panels // 2
    end[65, ::3] = 245
    assert nav.step(end, actions) is None
    for _ in range(4):
        assert nav.step(end, actions) is None
    assert nav.step(end, actions)[1]["key"] == "r"


def test_probes_two_status_panels_visible_at_keyboard_entry():
    _, _, panels = _two_panel_scene()
    nav = MenuNavigator(Brief.parse({"controls": "Press Enter to start. Arrow keys to move."}))
    actions = Actions(tool_specs(1120, 840), 1120, 840)
    assert nav.step(screen(), actions)[1]["key"] == "Enter"
    for _ in range(2):
        assert nav.step(panels, actions)[0] == "wait"
    assert nav.step(panels, actions)[1]["key"] == "ArrowLeft"
    reacted = panels.copy()
    reacted[60:72, 22:34] = 235
    assert nav.step(reacted, actions) is None
    assert nav.state == "playing"

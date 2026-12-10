import re
from dataclasses import dataclass


ARROWS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
WASD = ("a", "d", "w", "s")
START = {"start", "begin", "play", "continue", "again"}
RESTART = {"restart", "retry", "resume", "unpause"}
ALIASES = {"space": "Space", "spacebar": "Space", "enter": "Enter", "return": "Enter",
           "escape": "Escape", "esc": "Escape", "shift": "Shift", "control": "Control", "tab": "Tab"}
WASD_NAMES = r"(?:wasd|w\s*[/,]\s*a\s*[/,]\s*s\s*[/,]\s*d)"
KEY_NAME = (rf"(?:any\s+key|{WASD_NAMES}|"
            r"left\s*(?:and|/|or)\s*right\s+arrows?|arrow(?:\s+keys?|s)?|"
            r"space(?:bar)?|enter|return|esc(?:ape)?|shift|control|tab|[a-z0-9])")
KEY_TOKEN = r"(?<!\w)[\x60'\"\[]?{}\b[\x60'\"\]]*(?:\s+key\b)?"
KEY = KEY_TOKEN.format(KEY_NAME)
KEY_NAMES = re.compile(KEY_TOKEN.format(f"({KEY_NAME})"))
KEY_LIST = rf"{KEY}(?:\s*(?:,\s*(?:(?:and|or)\s+)?|/|\b(?:and|or)\b)\s*{KEY})*"
PURPOSE = r"(?:\s+(?:to|for)\s+(\w+)|\s+(scroll)\b)"
MENU_VERB = "|".join(sorted(START | RESTART))
BINDING = re.compile(
    rf"(?:\b(?:press|hold|use|tap|hit|key)\s+(?:the\s+)?({KEY_LIST})(?:{PURPOSE}|\s+({MENU_VERB})\b)?"
    rf"|^\s*({KEY_LIST}){PURPOSE})"
)
STANDALONE = re.compile(rf"\s*(?:{WASD_NAMES}|left\s*(?:and|/|or)\s*right\s+arrows?|arrow\s+keys?|"
                        r"spacebar|space\s+key)\s*")
CLICK_START = re.compile(r"\b(?:click|tap)\s+(?:the\s+)?(?:play|start|ok|continue|resume)\b|"
                         r"\b(?:click|tap)\s+to\s+(?:play|start|begin)\b")


def _expand_key(name):
    if re.fullmatch(WASD_NAMES, name):
        return WASD
    if "arrow" in name:
        return ARROWS
    return (ALIASES.get(name, name),)


@dataclass(frozen=True, slots=True)
class Controls:
    bindings: tuple
    direction: tuple
    click: bool
    any_key: bool

    def keys_for(self, purpose=None):
        return tuple(dict.fromkeys(key for key, role in self.bindings if purpose is None or role == purpose))


def parse_controls(text):
    text = text.lower()
    bindings = []
    directions = []
    any_key = False
    for clause in re.split(r"[.;!?\n]", text):
        for match in BINDING.finditer(clause):
            explicit, purpose, scroll, menu_verb, bare, bare_purpose, bare_scroll = match.groups()
            purpose = purpose or scroll or menu_verb or bare_purpose or bare_scroll
            trailer = clause[match.end():]
            restart = (purpose in RESTART or
                       purpose in START and re.match(r"\s+again\b", trailer))
            role = "restart" if restart else "start" if purpose in START else "gameplay"
            also_restart = role == "start" and re.match(
                r"\s*,?\s*(?:and|or)\s+(?:again\s+after|restart\b|retry\b)", trailer)
            for name in KEY_NAMES.findall(explicit or bare):
                if re.fullmatch(r"any\s+key", name):
                    any_key = any_key or role != "restart"
                    continue
                keys = _expand_key(name)
                if role == "gameplay" and keys in (WASD, ARROWS):
                    directions.append(keys)
                bindings.extend((key, role if purpose or keys in (ARROWS, WASD) else None) for key in keys)
                if also_restart:
                    bindings.extend((key, "restart") for key in keys)
        if STANDALONE.fullmatch(clause):
            for name in KEY_NAMES.findall(clause):
                keys = _expand_key(name)
                if keys in (WASD, ARROWS):
                    directions.append(keys)
                bindings.extend((key, "gameplay" if keys in (WASD, ARROWS) else None) for key in keys)
    direction = WASD if WASD in directions else ARROWS if ARROWS in directions else ()
    classified = {key for key, role in bindings if role is not None}
    ordered = [(key, "gameplay") for key in direction]
    ordered.extend((key, role or "gameplay") for key, role in bindings if role or key not in classified)
    return Controls(tuple(dict.fromkeys(ordered)), direction, bool(CLICK_START.search(text)), any_key)

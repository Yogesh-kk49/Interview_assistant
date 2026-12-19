# Copyright (c) 2026 YK Product. All rights reserved.
"""Global hotkey registration using Win32 RegisterHotKey."""
import ctypes
import ctypes.wintypes
import logging
import threading
from typing import Callable

logger = logging.getLogger(__name__)

# Win32 constants
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312

# Virtual key codes
VK_MAP = {
    "space": 0x20, "enter": 0x0D, "return": 0x0D, "escape": 0x1B, "esc": 0x1B,
    "tab": 0x09, "backspace": 0x08, "delete": 0x2E, "insert": 0x2D,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74,
    "f6": 0x75, "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79,
    "f11": 0x7A, "f12": 0x7B,
    "0": 0x30, "1": 0x31, "2": 0x32, "3": 0x33, "4": 0x34,
    "5": 0x35, "6": 0x36, "7": 0x37, "8": 0x38, "9": 0x39,
}
# Add letters a-z
for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    VK_MAP[ch] = 0x41 + i

MODIFIER_MAP = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "alt": MOD_ALT, "menu": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN, "super": MOD_WIN,
}


def parse_hotkey(combo: str) -> tuple[list[str], str]:
    """Parse a hotkey string like 'ctrl+alt+space' into (modifiers, key).

    Args:
        combo: Hotkey string with '+' separating modifiers and key.

    Returns:
        Tuple of (modifier_names, key_name), both lowercase.
    """
    parts = [p.strip().lower() for p in combo.split("+")]
    if not parts:
        return [], ""

    modifiers = []
    key = parts[-1]

    for p in parts[:-1]:
        if p in MODIFIER_MAP:
            modifiers.append(p)

    return modifiers, key


def _modifiers_to_flags(modifiers: list[str]) -> int:
    """Convert modifier names to Win32 modifier flags."""
    flags = MOD_NOREPEAT
    for mod in modifiers:
        flags |= MODIFIER_MAP.get(mod, 0)
    return flags


def _key_to_vk(key: str) -> int:
    """Convert a key name to Win32 virtual key code."""
    return VK_MAP.get(key.lower(), 0)


class HotkeyManager:
    """Manages global hotkeys using Win32 RegisterHotKey.

    Must be created and used from a dedicated thread because it
    runs a Windows message pump.
    """

    def __init__(self):
        self._hotkeys: dict[int, tuple[str, Callable]] = {}  # id -> (combo, callback)
        self._action_to_combo: dict[str, str] = {}
        self._id_to_action: dict[int, str] = {}
        self._next_id = 1
        self._thread: threading.Thread | None = None
        self._running = False
        self._thread_id: int | None = None
        self._lock = threading.Lock()
        self._pending_registrations: list[tuple[int, str, Callable]] = []
        self._pending_unregistrations: list[int] = []

    def get_action_hotkey(self, action: str) -> str:
        """Get the currently registered hotkey combo string for an action."""
        with self._lock:
            return self._action_to_combo.get(action, "")

    @staticmethod
    def format_hotkey_label(combo: str) -> str:
        """Format a combo string like 'ctrl+shift+space' to 'Ctrl+Shift+Space'."""
        if not combo:
            return ""
        return "+".join(p.strip().capitalize() for p in combo.split("+"))

    def register(self, combo: str, callback: Callable, action: str = "") -> int:
        """Register a global hotkey.

        Args:
            combo: Hotkey string like 'ctrl+alt+space'.
            callback: Function to call when the hotkey is pressed.
            action: Optional logical action name (e.g. 'toggle_listening').

        Returns:
            Hotkey ID for later unregistration.
        """
        with self._lock:
            hotkey_id = self._next_id
            self._next_id += 1
            if action:
                self._action_to_combo[action] = combo
                self._id_to_action[hotkey_id] = action

            if self._running and self._thread_id:
                # Register on the hotkey thread
                self._pending_registrations.append((hotkey_id, combo, callback))
                # Post a message to wake the message pump
                ctypes.windll.user32.PostThreadMessageW(
                    self._thread_id, 0x0400, 0, 0  # WM_USER
                )
            else:
                self._pending_registrations.append((hotkey_id, combo, callback))

            return hotkey_id

    def unregister(self, hotkey_id: int):
        """Unregister a global hotkey by ID."""
        with self._lock:
            if self._running and self._thread_id:
                self._pending_unregistrations.append(hotkey_id)
                ctypes.windll.user32.PostThreadMessageW(
                    self._thread_id, 0x0400, 0, 0
                )
            else:
                self._pending_unregistrations.append(hotkey_id)

    def register_all(self, hotkey_map: dict[str, tuple[str, Callable]]):
        """Register multiple hotkeys from a mapping.

        Args:
            hotkey_map: Dict of action_name -> (combo_string, callback).
        """
        for action, (combo, callback) in hotkey_map.items():
            hk_id = self.register(combo, callback, action=action)
            logger.info(f"Registered hotkey {combo} for {action} (id={hk_id})")

    def start(self):
        """Start the hotkey listener thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="HotkeyThread")
        self._thread.start()

    def stop(self):
        """Stop the hotkey listener thread."""
        self._running = False
        if self._thread_id:
            # Post WM_QUIT to exit the message loop
            ctypes.windll.user32.PostThreadMessageW(
                self._thread_id, 0x0012, 0, 0  # WM_QUIT
            )
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self):
        """Hotkey thread message pump."""
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()

        # Process any pending registrations
        self._process_pending()

        msg = ctypes.wintypes.MSG()
        while self._running:
            # Process pending registrations/unregistrations
            self._process_pending()

            # Wait for messages with timeout
            ret = ctypes.windll.user32.MsgWaitForMultipleObjectsEx(
                0, None, 100, 0x0001, 0x0004  # QS_HOTKEY, MWMO_INPUTAVAILABLE
            )

            while ctypes.windll.user32.PeekMessageW(
                ctypes.byref(msg), None, 0, 0, 0x0001  # PM_REMOVE
            ):
                if msg.message == WM_HOTKEY:
                    hotkey_id = msg.wParam
                    if hotkey_id in self._hotkeys:
                        combo, callback = self._hotkeys[hotkey_id]
                        try:
                            callback()
                        except Exception as e:
                            logger.error(f"Hotkey callback error for {combo}: {e}")
                elif msg.message == 0x0012:  # WM_QUIT
                    self._running = False
                    break

        # Unregister all hotkeys
        for hk_id in list(self._hotkeys.keys()):
            try:
                ctypes.windll.user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass
        self._hotkeys.clear()
        self._thread_id = None

    def _process_pending(self):
        """Process pending registration/unregistration requests."""
        with self._lock:
            regs = list(self._pending_registrations)
            self._pending_registrations.clear()
            unregs = list(self._pending_unregistrations)
            self._pending_unregistrations.clear()

        for hotkey_id, combo, callback in regs:
            modifiers, key = parse_hotkey(combo)
            mod_flags = _modifiers_to_flags(modifiers)
            vk = _key_to_vk(key)

            if vk == 0:
                logger.warning(f"Unknown key in hotkey combo: {combo}")
                continue

            success = ctypes.windll.user32.RegisterHotKey(None, hotkey_id, mod_flags, vk)
            if not success and ctypes.GetLastError() == 1409 and combo.lower() == "ctrl+alt+space":
                # Fallback if ctrl+alt+space is claimed by another application (e.g. Claude Desktop)
                fallback_combo = "ctrl+shift+space"
                f_mods, f_key = parse_hotkey(fallback_combo)
                success = ctypes.windll.user32.RegisterHotKey(
                    None, hotkey_id, _modifiers_to_flags(f_mods), _key_to_vk(f_key)
                )
                if success:
                    combo = fallback_combo
                    logger.info(
                        f"ctrl+alt+space was in use by another app (Claude Desktop). "
                        f"Automatically fell back to {combo}"
                    )

            if success:
                self._hotkeys[hotkey_id] = (combo, callback)
                action = self._id_to_action.get(hotkey_id)
                if action:
                    self._action_to_combo[action] = combo
                logger.debug(f"Registered hotkey {combo} with id {hotkey_id}")
            else:
                error = ctypes.GetLastError()
                logger.warning(f"Failed to register hotkey {combo}: error {error}")

        for hotkey_id in unregs:
            if hotkey_id in self._hotkeys:
                ctypes.windll.user32.UnregisterHotKey(None, hotkey_id)
                del self._hotkeys[hotkey_id]
                logger.debug(f"Unregistered hotkey id {hotkey_id}")

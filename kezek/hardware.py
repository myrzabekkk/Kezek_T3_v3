"""Hardware link: two ESP32 boards talking to the app.

Physical set-up (see docs/HARDWARE.md):

    [ESP32-E "drone board"]  --ESP-NOW radio-->  [ESP32 DevKit "ground board"]  --USB serial-->  laptop app
     power bank, LED                               BOOT button = cut the ground link

The drone board stands in for Drone 2's radio. It sends a heartbeat 5 times a second.
Unplug it and the heartbeat stops: the app declares Drone 2 lost, exactly like the simulator's
heartbeat timeout. Press BOOT on the ground board and the app treats the ground link as lost.
While simulated Drone 2 is verifying a cell, the app tells the drone board to light its LED.

Messages are one JSON object per line (the ground board prints them on USB serial):

    {"t":"hello","role":"ground","fw":"1.0"}         ground board started
    {"t":"hb","id":2,"seq":17,"rssi":-48}             heartbeat from drone board 2
    {"t":"link","up":0}                               BOOT pressed: ground link down (1 = back up)

The app sends commands back the same way; the ground board forwards them over ESP-NOW:

    {"t":"cmd","id":2,"op":"verify"}   LED on (drone is verifying a cell)
    {"t":"cmd","id":2,"op":"fly"}      LED off
    {"t":"cmd","id":2,"op":"proven"}   three blinks: the drone's proof flight showed a fix worked (v3)

Anything that is not a JSON object (boot messages, noise) is ignored.

This is also where a real drone link would plug in: a MAVLink adapter would implement the same
`BaseLink` interface (poll events, send commands). It is not built; see docs/HARDWARE.md.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field

# ------------------------------------------------------------------ messages


def parse_line(line: str | bytes) -> dict | None:
    """One serial line -> message dict, or None if it is not a valid message."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(msg, dict) or "t" not in msg:
        return None
    return msg


def encode(msg: dict) -> bytes:
    """Message dict -> one serial line."""
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


# ------------------------------------------------------------------ state


@dataclass
class LinkState:
    """What the app knows about the boards. Times are time.monotonic() seconds."""
    timeout_s: float = 1.5
    last_hb: dict = field(default_factory=dict)      # {drone_id: time}
    seq: dict = field(default_factory=dict)          # {drone_id: last sequence number}
    rssi: dict = field(default_factory=dict)         # {drone_id: signal strength, dBm}
    link_up: bool = True
    ground_seen: bool = False
    log: deque = field(default_factory=lambda: deque(maxlen=200))
    _alive: dict = field(default_factory=dict)       # last reported alive state, for edges
    _events: list = field(default_factory=list)

    def handle(self, msg: dict, now: float) -> None:
        kind = msg.get("t")
        if kind == "hello":
            self.ground_seen = True
            self._note(now, f"Ground board online (firmware {msg.get('fw', '?')})")
        elif kind == "hb":
            did = int(msg.get("id", 0))
            self.ground_seen = True
            self.last_hb[did] = now
            self.seq[did] = msg.get("seq")
            if "rssi" in msg:
                self.rssi[did] = msg["rssi"]
        elif kind == "link":
            up = bool(int(msg.get("up", 1)))
            if up != self.link_up:
                self.link_up = up
                self._events.append(("link_back",) if up else ("link_lost",))
                self._note(now, "Ground link restored" if up else "Ground link cut (BOOT pressed)")

    def alive(self, drone_id: int, now: float) -> bool:
        t = self.last_hb.get(drone_id)
        return t is not None and now - t < self.timeout_s

    def update(self, now: float) -> list[tuple]:
        """Detect drones that started or stopped sending heartbeats. Returns new events."""
        for did in list(self.last_hb):
            a = self.alive(did, now)
            if self._alive.get(did) is None and a:
                self._alive[did] = True
                self._note(now, f"Drone board {did}: first heartbeat")
            elif self._alive.get(did) and not a:
                self._alive[did] = False
                self._events.append(("drone_lost", did))
                self._note(now, f"Drone board {did}: no heartbeat for {self.timeout_s:.1f} s, declared lost")
            elif self._alive.get(did) is False and a:
                self._alive[did] = True
                self._events.append(("drone_back", did))
                self._note(now, f"Drone board {did}: heartbeat back")
        events, self._events = self._events, []
        return events

    def _note(self, now: float, text: str) -> None:
        self.log.appendleft((time.strftime("%H:%M:%S"), text))


# ------------------------------------------------------------------ links


class BaseLink:
    """Interface the app uses. A future MAVLink adapter would implement the same three methods."""
    name = "base"

    def __init__(self, timeout_s: float = 1.5):
        self.state = LinkState(timeout_s=timeout_s)
        self._lock = threading.Lock()
        self._last_cmd: dict = {}

    def poll(self) -> list[tuple]:
        """New events since the last call: ('drone_lost', id), ('drone_back', id),
        ('link_lost',), ('link_back',)."""
        with self._lock:
            return self.state.update(time.monotonic())

    def send(self, msg: dict) -> None:  # pragma: no cover - overridden
        pass

    def set_led(self, drone_id: int, verifying: bool) -> None:
        """Tell the drone board whether its simulated drone is verifying (LED on) or flying."""
        op = "verify" if verifying else "fly"
        if self._last_cmd.get(drone_id) != op:
            self._last_cmd[drone_id] = op
            self.send({"t": "cmd", "id": drone_id, "op": op})

    def signal_proven(self, drone_id: int) -> None:
        """v3: the drone's proof flight showed a fix worked. The board blinks three times,
        then shows its last LED state again."""
        self.send({"t": "cmd", "id": drone_id, "op": "proven"})

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            s = self.state
            return {
                "connected": self.connected,
                "ground_seen": s.ground_seen,
                "link_up": s.link_up,
                "drones": {did: {"alive": s.alive(did, now), "age_s": now - t,
                                 "seq": s.seq.get(did), "rssi": s.rssi.get(did)}
                           for did, t in sorted(s.last_hb.items())},
                "log": list(s.log)[:30],
            }

    @property
    def connected(self) -> bool:
        return True

    def close(self) -> None:
        pass


class VirtualLink(BaseLink):
    """A pretend pair of boards, so the team can test the hardware path with no ESP32 attached.
    Buttons on the Hardware page call unplug()/plug()/press_boot()."""
    name = "virtual"

    def __init__(self, timeout_s: float = 1.5, drone_ids=(2,)):
        super().__init__(timeout_s)
        self.plugged = {d: True for d in drone_ids}
        self.sent: list[dict] = []
        now = time.monotonic()
        with self._lock:
            self.state.handle({"t": "hello", "fw": "virtual"}, now)

    def poll(self):
        now = time.monotonic()
        with self._lock:
            for did, on in self.plugged.items():
                if on:
                    self.state.handle({"t": "hb", "id": did, "seq": 0, "rssi": -40}, now)
            return self.state.update(now)

    def unplug(self, drone_id: int = 2):
        self.plugged[drone_id] = False

    def plug(self, drone_id: int = 2):
        self.plugged[drone_id] = True

    def press_boot(self):
        with self._lock:
            self.state.handle({"t": "link", "up": 0 if self.state.link_up else 1}, time.monotonic())

    def send(self, msg: dict) -> None:
        self.sent.append(msg)


class SerialLink(BaseLink):
    """The real ground ESP32 on a USB port. Needs `pip install pyserial`."""
    name = "serial"

    def __init__(self, port: str, baud: int = 115200, timeout_s: float = 1.5):
        super().__init__(timeout_s)
        import serial  # optional dependency, imported only when hardware is used

        self.port = port
        self._ser = serial.Serial(port, baud, timeout=0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        while not self._stop.is_set():
            try:
                raw = self._ser.readline()
            except Exception as e:  # board unplugged from USB
                with self._lock:
                    self.state._note(time.monotonic(), f"Serial error: {e}")
                self._stop.set()
                break
            msg = parse_line(raw) if raw else None
            if msg:
                with self._lock:
                    self.state.handle(msg, time.monotonic())

    def send(self, msg: dict) -> None:
        if self.connected:
            try:
                self._ser.write(encode(msg))
            except Exception:
                pass

    @property
    def connected(self) -> bool:
        return not self._stop.is_set()

    def close(self) -> None:
        self._stop.set()
        try:
            self._ser.close()
        except Exception:
            pass


def list_ports() -> list[tuple[str, str]]:
    """[(device, description)] of serial ports; ESP32 boards usually show CP210x or CH340."""
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    return [(p.device, p.description or "") for p in lp.comports()]


def likely_esp32(description: str) -> bool:
    d = description.lower()
    return any(k in d for k in ("cp210", "ch340", "ch910", "usb-serial", "uart", "esp32", "silicon labs"))

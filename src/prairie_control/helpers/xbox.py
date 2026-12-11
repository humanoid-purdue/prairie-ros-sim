"""Read stick and button input from a USB Xbox controller."""

import pygame
from dataclasses import dataclass
from typing import Tuple, Optional

@dataclass
class StickState:
    """
    Position of one thumbstick.

    Both values go from -1 to 1. Right is +x and up is +y.
    """

    x: float = 0.0
    y: float = 0.0

class XboxController:
    """Simple Xbox (USB) gamepad reader using pygame.

    Features:
      - Left & right stick (x,y) values in [-1,1] after deadzone filtering.
      - Two discrete states set on button release:
        * state1: A,B -> 0,1
        * state2: X,Y,LB,RB -> 0,1,2,3
      - Non-blocking update(); poll periodically (e.g. in your main loop).
    """

    BUTTON_TO_STATE1 = {  # pygame button index -> state1 int
        0: 0,  # A
        1: 1,  # B
    }
    BUTTON_TO_STATE2 = {  # pygame button index -> state2 int
        3: 0,  # X
        4: 1,  # Y
        6: 2,  # LB
        7: 3,  # RB
    }

    def __init__(self, joystick_id: int = 0, deadzone: float = 0.1):
        """
        Connect to a controller and set both states to 0.

        :param joystick_id: Which connected controller to use. 0 is the first one.
        :param deadzone: Stick values smaller than this are treated as 0, so a stick
            that rests slightly off center does not move the robot.
        :raises RuntimeError: If no controller is connected at joystick_id.
        """
        self.deadzone = float(deadzone)
        if not pygame.get_init():
            pygame.init()
        if not pygame.joystick.get_init():
            pygame.joystick.init()
        if pygame.joystick.get_count() <= joystick_id:
            raise RuntimeError(f"No joystick at index {joystick_id} (count={pygame.joystick.get_count()})")
        self.js = pygame.joystick.Joystick(joystick_id)
        self.js.init()
        self.left = StickState()
        self.right = StickState()
        self.state1: Optional[int] = 0  # Set on A/B release
        self.state2: Optional[int] = 0  # Set on X/Y/LB/RB release
        self._axis_map = self._detect_axis_layout()

    def _detect_axis_layout(self):
        """
        Choose which axis numbers to read for each stick.

        With 4 or more axes, axes 0 to 3 are left x, left y, right x, right y.
        With fewer than 4, the right stick reads the same axes as the left stick.

        :return: Dict mapping "lx", "ly", "rx", "ry" to pygame axis numbers.
        """
        axes = self.js.get_numaxes()
        # Common layouts:
        #  - 6 axes: 0=Lx,1=Ly,2=LT,3=Rx,4=Ry,5=RT (Xbox One)
        #  - 4 axes: 0=Lx,1=Ly,2=Rx,3=Ry (older / SDL config)
        if axes >= 5:
            return {"lx": 0, "ly": 1, "rx": 2, "ry": 3}
        elif axes >= 4:
            return {"lx": 0, "ly": 1, "rx": 2, "ry": 3}
        else:  # Fallback: duplicate left
            return {"lx": 0, "ly": 1, "rx": 0, "ry": 1}

    def _apply_deadzone(self, v: float) -> float:
        """
        Set small stick values to 0 and keep the rest between -1 and 1.

        Values outside the deadzone are not rescaled, so the output jumps from 0
        straight to the deadzone value.

        :param v: Raw axis value from pygame.
        :return: 0 if abs(v) is below the deadzone, otherwise v limited to [-1, 1].
        """
        return 0.0 if abs(v) < self.deadzone else float(max(-1.0, min(1.0, v)))

    def update(self):
        """Poll pygame events and refresh stick & state values."""
        # Process only relevant events to avoid queue growth
        for event in pygame.event.get([pygame.JOYAXISMOTION, pygame.JOYBUTTONUP]):
            if event.type == pygame.JOYBUTTONUP and event.joy == self.js.get_id():
                if event.button in self.BUTTON_TO_STATE1:
                    self.state1 = self.BUTTON_TO_STATE1[event.button]
                elif event.button in self.BUTTON_TO_STATE2:
                    self.state2 = self.BUTTON_TO_STATE2[event.button]
        # Read axes (continuous)
        self.left.x = self._apply_deadzone(self.js.get_axis(self._axis_map["lx"]))
        self.left.y = self._apply_deadzone(-self.js.get_axis(self._axis_map["ly"]))  # invert Y for typical up positive
        self.right.x = self._apply_deadzone(self.js.get_axis(self._axis_map["rx"]))
        self.right.y = self._apply_deadzone(-self.js.get_axis(self._axis_map["ry"]))

    @property
    def left_stick(self) -> Tuple[float, float]:
        """Left stick position as (x, y), each from -1 to 1. Call update() first."""
        return (self.left.x, self.left.y)

    @property
    def right_stick(self) -> Tuple[float, float]:
        """Right stick position as (x, y), each from -1 to 1. Call update() first."""
        return (self.right.x, self.right.y)

    def get_state1(self) -> Optional[int]:
        """
        Return the mode picked with the A and B buttons.

        :return: 0 after A was last released, 1 after B. Starts at 0.
        """
        return self.state1

    def get_state2(self) -> Optional[int]:
        """
        Return the mode picked with the X, Y, LB, and RB buttons.

        :return: 0 for X, 1 for Y, 2 for LB, 3 for RB, based on the last button
            released. Starts at 0.
        """
        return self.state2

    def get_state(self) -> Tuple[Optional[int], Optional[int]]:
        """Return (state1, state2) for convenience."""
        return (self.state1, self.state2)

    def close(self):  # optional cleanup
        """Release the controller. Any error while closing is ignored."""
        try:
            self.js.quit()
        except Exception:
            pass

if __name__ == "__main__":  # simple demo
    import time
    ctrl = XboxController()
    print("A/B -> state1=0/1 | X/Y/LB/RB -> state2=0/1/2/3. Ctrl+C to exit.")
    try:
        while True:
            ctrl.update()
            s1, s2 = ctrl.get_state()
            print(f"L:{ctrl.left_stick} R:{ctrl.right_stick} state1:{s1} state2:{s2}", end='\r')
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nExiting")
    finally:
        ctrl.close()
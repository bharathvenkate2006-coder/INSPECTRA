# Arduino: GRBL 1.1

The Arduino runs standard GRBL 1.1 (https://github.com/gnea/grbl). No custom Arduino code is
needed: the Raspberry Pi calculates the grid and sends each position. The CNC shield's Z slot is
already supported, so adding Z needs only a motor, a driver and the settings below.

1. In the Arduino IDE, add the `grbl` folder as a library and upload the `grblUpload` example.
2. Open the serial monitor at 115200 and enter these settings.

| Setting | Meaning | Value |
|---|---|---|
| `$100` `$101` `$102` | steps per mm for X, Y, Z | motor steps x microsteps / screw lead. Example: 200 x 16 / 8 mm = 400. The plywood machine uses 400 for X and Y, and 1600 for Z (2 mm screw) |
| `$110` `$111` | fastest X, Y speed | start at 2500 mm/min |
| `$112` | fastest Z speed | start at 300 mm/min |
| `$120` `$121` `$122` | acceleration | start at 100, 100, 30 |
| `$130` `$131` `$132` | travel in mm | your measured travel |
| `$20=1` `$22=1` | soft limits and homing | only after limit switches are fitted |
| `$32=0` | laser mode off | 0 |

3. Command a 100 mm move and measure it. New steps/mm = old x 100 / measured distance.
4. Fit limit switches. Without them the machine cannot know where zero is after a power cut.

To enable Z: set `machine.axes: [X, Y, Z]` and `machine.z_focus_mm` in `config/default.yaml`.

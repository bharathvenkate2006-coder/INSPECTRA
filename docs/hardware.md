# New hardware design

Camera heights are calculated from the makers' published viewing angles. Measure the real area with a ruler.

| Part | Recommendation | Why |
|---|---|---|
| Close-up camera | Pi Camera Module 3 (autofocus), about 100 mm above the card | It cannot focus closer than about 100 mm. There it sees about 130 x 75 mm |
| Overhead camera | USB camera with 1080p or more, about 270 mm above a 300 x 200 mm bed | A Raspberry Pi 4 has only one camera connector, so the second camera must be USB |
| Lights | Two LED groups: ring near the lens, and a low strip on all sides, each on its own MOSFET | Solder is shiny; its shape shows only from two angles |
| Thermal camera | MLX90640, 55 degree version, about 115 mm above the card, not on the moving head | Sees about 120 x 75 mm; one pixel is about 4 mm |
| Power for the card | Programmable bench supply with USB (SCPI) and a current limit | The program can switch it off at once |
| Limit switches | One each on X, Y (and Z) | Finds zero again after a power cut |
| Emergency stop | Button that cuts motor AND card power | Software alone is not a safety device |
| Bed | Matt black, with an L-shaped stop | Finds the card reliably; keeps it within 8 degrees |
| Computer | Pi runs the machine; a computer with an NVIDIA graphics card trains | A 2 GB Pi is too small for training |

## Wiring
| Signal | From | To |
|---|---|---|
| CNC | Arduino USB | Pi USB (`/dev/ttyUSB0`) |
| Low-angle light | Pi GPIO 18 | MOSFET gate |
| High-angle light | Pi GPIO 13 | MOSFET gate |
| Thermal camera | SDA GPIO 2, SCL GPIO 3, 3.3 V, GND | MLX90640 |
| Overhead camera | USB | Pi USB |

Join the grounds of the Pi and the LED supply. Never power LEDs or motors from the Pi.

## First start on the real machine
1. Finish `firmware/README.md`.
2. In `config/default.yaml`, set every value marked MEASURE.
3. Machine page: take a close-up picture and adjust focus until the sharpness number is highest. Set `scan.min_sharpness` to about half of it.
4. Photograph a ruler with the close-up camera and enter the area as `closeup.fov_mm`.
5. Put four marks on the bed at known positions, read their pixels in an overview picture, and enter both lists.
6. Teach a good card, inspect the same card five times (it must pass), then a card with a known fault.

## If the camera head or heat sensor moves into the way
Two optional positions in `config/default.yaml` (both off at first; measure them on your machine):
- `overview.park_at: [X, Y]` moves the head aside before the overhead camera takes its picture.
- `thermal.sensor_at: [X, Y]` is for a heat sensor on the moving beam. The machine drives it over the card before power-on.

Values from the 3D model of the plywood machine (check them on the real one):
- `park_at: [150, 200, 60]`
- `sensor_at: [150, 3]` for a card in the middle of the bed, `[50, 68]` for a 100 x 70 mm card in the corner with the stops.

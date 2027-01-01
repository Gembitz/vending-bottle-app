---
name: rvm-hardware-integration
description: >-
  Use when connecting the Reverse Vending Machine (RVM) vision app to physical
  hardware such as Arduino/ESP32 serial, Raspberry Pi GPIO, servo/stepper gates,
  or MQTT/HTTP controllers during internship development.
---

# RVM Hardware Integration

Integrates computer-vision sorting decisions from `rvm_logic.py` with physical RVM actuators.

## Architecture Boundary

- Keep classification thresholds, point rules, and bin state in `rvm_logic.py`.
- Keep all hardware I/O isolated inside `HardwareBridge.send_command()` in `rvm_logic.py` so `app.py` and `core.py` stay hardware-agnostic.

## Steps

1. Inspect `HardwareBridge.build_payload()` and `HardwareBridge.send_command()` in `rvm_logic.py`.
2. Add the concrete transport (for example `pyserial` at `9600`/`115200` baud, `gpiozero` pins on Raspberry Pi, or `requests`/`paho-mqtt`).
3. Ensure `send_command()` uses short timeouts (`<= 2s`) and catches transport exceptions without crashing the Streamlit UI.
4. Keep actuator command names consistent with `evaluate_item()`:
   - `GATE_PLASTIC` -> plastic bottle compartment
   - `GATE_METAL` -> aluminum/metal can compartment
   - `GATE_REJECT` -> return chute / rejected item
5. Run the unit test suite before and after hardware changes:
   `python -m unittest discover -s tests -v`


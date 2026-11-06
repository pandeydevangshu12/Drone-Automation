# AirSim PPO UAV Project Context

This document records the AirSim setup, PPO transfer work, validation, fine-tuning, and altitude investigation completed in `C:\drone_test`.

## Machine and simulator

- Windows 10 Home Single Language, build 26200
- AMD Ryzen 7 7730U, 8 cores / 16 threads
- Integrated AMD Radeon graphics
- Approximately 14.9 GB RAM and 35 GB free disk space at setup
- Python 3.11.9
- Virtual environment: `C:\drone_test\venv`
- AirSim Python package: 1.8.1
- Official AirSim v1.8.1 Windows Blocks binary
- Unreal Engine was not separately installed; the precompiled Blocks binary runs without it

Simulator executable:

```text
C:\Users\DEVANGSHU\Downloads\Blocks\Blocks\WindowsNoEditor\Blocks\Binaries\Win64\Blocks.exe
```

Official download:

```text
https://github.com/Microsoft/AirSim/releases/download/v1.8.1-windows/Blocks.zip
```

Archive SHA-256:

```text
47C526A5F0ACFF42C211D2479B9DE9F10286A8162678EF19ADC09040A23CA1DB
```

## AirSim configuration

Runtime settings:

```text
C:\Users\DEVANGSHU\Downloads\Blocks\Blocks\WindowsNoEditor\settings.json
```

Important configuration:

```json
{
  "SettingsVersion": 1.2,
  "SimMode": "Multirotor",
  "ApiServerPort": 41451,
  "Vehicles": {
    "Drone1": {
      "VehicleType": "SimpleFlight",
      "AutoCreate": true
    }
  }
}
```

The `front_center` depth camera is configured at 256×144 with a 66° field of view. The project uses vehicle name `Drone1`, with CLI overrides still available.

Launch the visible simulator:

```powershell
& "C:\Users\DEVANGSHU\Downloads\Blocks\Blocks\WindowsNoEditor\launch_blocks_lowres.bat"
```

Verify RPC:

```powershell
Test-NetConnection localhost -Port 41451
```

Expected: `TcpTestSucceeded : True`.

## Original PPO checkpoint

The original checkpoint is:

```text
runs\ppo_avoid_dr\final.zip
```

It was never overwritten. Verified model contract:

- PPO algorithm
- Observation: `Box(-2.0, 2.0, (39,), float32)`
- Action: `Box(-1.0, 1.0, (2,), float32)`
- Actor and critic: `39 -> 128 -> Tanh -> 128 -> Tanh`
- `n_steps=512`, `batch_size=512`, `n_epochs=10`
- Learning rate `0.0003`, gamma `0.99`, GAE lambda `0.95`
- Clip range `0.2`, entropy coefficient `0.005`

The observation and action dimensions were preserved.

## Observation and depth integration

The 39 features are:

```text
obs[0:32]  normalized depth rays
obs[32]    goal forward component
obs[33]    goal left component
obs[34]    normalized goal distance
obs[35]    normalized forward ground speed
obs[36]    normalized left-positive yaw rate
obs[37]    previous action[0]
obs[38]    previous action[1]
```

Ray order remains `ray[0] = right-most` and `ray[31] = left-most`.

`depth_adapter.py` supports both representations:

- `DepthPlanar`: converts optical-axis depth to horizontal range with `z / cos(angle)`.
- `DepthPerspective`: uses distance along the pixel ray directly.

The evaluator defaults to `DepthPlanar` because it better matches the original training environment's horizontal-range rays. The depth type remains configurable.

The adapter validates NaN, infinity, zero, invalid pixels, clipping to the 8 m training range, FOV geometry, pitch compensation, confidence, frame health, empty frames, and ray ordering.

## Environment corrections

`airsim_env.py` was corrected without changing the PPO interface:

- Default vehicle name changed from empty string to `Drone1`.
- CLI vehicle overrides remain supported.
- AirSim reward changed from constant zero to a shaped reward based on `avoid_env.py`.
- Reward components are logged in `info`.
- Live command duration is configurable.
- Diagnostic hover and landing flags were added.

Reward components are progress, time penalty, smoothness, proximity, collision, success, and stale-frame failsafe.

The original synthetic `avoid_env.py` was not replaced.

## Validation

Offline validators:

```text
validation\depth_tests.py
validation\observation_validator.py
validation\action_validator.py
validation\reward_validator.py
```

Run them:

```powershell
.\venv\Scripts\python.exe -m validation.depth_tests
.\venv\Scripts\python.exe -m validation.observation_validator
.\venv\Scripts\python.exe -m validation.action_validator
.\venv\Scripts\python.exe -m validation.reward_validator
```

Results:

```text
Depth tests: PASS
Observation dimension: 39
Observation dtype: float32
Observation finite: PASS
Observation bounds: PASS
Feature ordering: PASS
Normalization: PASS
Action bounds: PASS
Forward scaling: PASS
Yaw sign convention: PASS
Emergency hover/landing path: PASS
Reward components: PASS
Progress and termination rewards: PASS
Invalid/stale-frame failsafe path: PASS
```

Stable-Baselines3 `check_env()` passed using the fake AirSim client.

## Transfer evaluation

Created `airsim_transfer_eval.py`. It loads the original model, checks spaces, connects to AirSim, takes off, acquires depth, builds observations, runs deterministic inference, executes actions, detects collision/success/timeout/failsafe, records trajectories, hovers, lands, and disarms.

Single-episode command:

```powershell
.\venv\Scripts\python.exe .\airsim_transfer_eval.py `
  --model runs\ppo_avoid_dr\final.zip `
  --episodes 1 --goals "10,0" --vehicle Drone1 --deterministic `
  --out airsim_results\transfer_pilot
```

Single transfer result:

```text
Goal: 10 m north, 0 m east
Outcome: success
Steps: 19
Collision: false
Failsafe: false
```

The original-model 20-episode clear-baseline pilot achieved 20/20 success, 0 collisions, 0 timeouts, and 0 failsafes.

Generated evaluation artifacts include `results.csv`, `trajectories.csv`, `summary.json`, `trajectory_plot.png`, `depth_debug.png`, and `depth_debug.npy`.

## Fine-tuning

Created `train_airsim.py` for separate, resumable AirSim fine-tuning. It loads the original checkpoint, validates spaces, uses the AirSim reward, saves checkpoints and TensorBoard logs, and never overwrites the original model.

Pilot command:

```powershell
.\venv\Scripts\python.exe .\train_airsim.py `
  --model runs\ppo_avoid_dr\final.zip `
  --steps 1024 --goal 10,0 --vehicle Drone1 `
  --depth-type planar --out runs\ppo_airsim_finetuned
```

Pilot output:

```text
runs\ppo_airsim_finetuned\final.zip
runs\ppo_airsim_finetuned\checkpoints\
runs\ppo_airsim_finetuned_0\events.out.tfevents...
```

The 1,024-step pilot completed two rollouts with nonzero progress rewards and zero collision/failsafe rewards. The fine-tuned checkpoint reloaded and completed a real AirSim episode successfully.

## Comparative evaluation

Created `evaluate_airsim.py`.

```powershell
.\venv\Scripts\python.exe .\evaluate_airsim.py `
  --original runs\ppo_avoid_dr\final.zip `
  --finetuned runs\ppo_airsim_finetuned\final.zip `
  --episodes 20 --goals "10,0" --out airsim_results\comparison20
```

Results:

```text
Original:   20/20 success, 0 collisions, 0 timeouts, 0 failsafes
Fine-tuned: 20/20 success, 0 collisions, 0 timeouts, 0 failsafes
```

Both Wilson 95% success intervals were approximately `[0.839, 1.000]`. Mean path lengths were approximately 9.53 m for the original and 9.59 m for the fine-tuned model. The fine-tuned model cannot be claimed better from this open-map pilot.

## Altitude-descent investigation

Per-step diagnostics were added to `airsim_transfer_eval.py` without changing PPO weights, rewards, or action semantics.

Run diagnostics:

```powershell
.\venv\Scripts\python.exe .\airsim_transfer_eval.py `
  --model runs\ppo_avoid_dr\final.zip --episodes 1 `
  --goals "10,0" --vehicle Drone1 --deterministic `
  --max-steps 5 --diagnostics --out airsim_results\descent_diagnostics3
```

Diagnostic files:

```text
airsim_results\descent_diagnostics3\diagnostics.csv
airsim_results\descent_diagnostics3\lifecycle.csv
```

Trace findings:

1. `avoid_env.py` is a 2D synthetic environment and has no AirSim Z control.
2. `depth_adapter.py` is pure perception code and has no flight commands.
3. `action[0]` controls only forward velocity.
4. `action[1]` controls only yaw rate.
5. `airsim_env.py` sends `moveByVelocityZBodyFrameAsync()` with fixed `z=-2.0` every step.
6. `moveByVelocityAsync()` and `moveByVelocityZAsync()` are not used.
7. Collision termination issues `hoverAsync()`, not `landAsync()`.
8. `env.close()` issues `hoverAsync()` followed by `landAsync()`.

Measured control-step values stayed near the target:

```text
target_altitude_z = -2.0
step z values ≈ -1.83 to -1.85
landing_command_issued = 0
```

Cleanup values:

```text
before_close: z ≈ -1.85, landing_command_issued = 0
after_close:  z ≈ +0.68, landing_command_issued = 1
```

AirSim uses NED coordinates: negative Z is upward and positive Z is downward. The observed vertical descent is therefore caused by the explicit `landAsync()` cleanup path after an episode ends, not by PPO actions, rewards, depth processing, or action mapping.

## Timing limitation

Depth RPC currently takes approximately 230–265 ms per loop. Measured closed-loop frequency is approximately 4–4.5 Hz rather than the nominal 10 Hz target. This is caused mainly by synchronous AirSim depth acquisition and should be optimized before large fine-tuning runs.

## Main commands

Start Blocks:

```powershell
& "C:\Users\DEVANGSHU\Downloads\Blocks\Blocks\WindowsNoEditor\launch_blocks_lowres.bat"
```

Connection test:

```powershell
.\venv\Scripts\python.exe .\airsim_connection_test.py
```

Transfer evaluation:

```powershell
.\venv\Scripts\python.exe .\airsim_transfer_eval.py `
  --model runs\ppo_avoid_dr\final.zip `
  --episodes 1 --goals "10,0" --vehicle Drone1 --deterministic
```

Fine-tuning:

```powershell
.\venv\Scripts\python.exe .\train_airsim.py `
  --model runs\ppo_avoid_dr\final.zip `
  --steps 1024 --goal 10,0 --vehicle Drone1
```

Comparison:

```powershell
.\venv\Scripts\python.exe .\evaluate_airsim.py `
  --original runs\ppo_avoid_dr\final.zip `
  --finetuned runs\ppo_airsim_finetuned\final.zip `
  --episodes 20 --goals "10,0"
```

## Safety

- All work was performed in AirSim only.
- No physical UAV or flight hardware was connected.
- No ESP32 commands were transmitted.
- The original PPO checkpoint was not overwritten.
- Keep the Blocks simulator open while running Python evaluation or training.
- Stop live training with `Ctrl+C`; fine-tuning saves an interrupted checkpoint separately.

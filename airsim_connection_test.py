"""Minimal AirSim RPC connectivity check for the local Blocks simulator."""

import sys

import airsim


def main() -> int:
    client = airsim.MultirotorClient(ip="127.0.0.1", port=41451)
    try:
        client.confirmConnection()
        print("Connection: SUCCESS")
        client.enableApiControl(True, vehicle_name="Drone1")
        print("API control enabled:", client.isApiControlEnabled(vehicle_name="Drone1"))
        state = client.getMultirotorState(vehicle_name="Drone1")
        position = state.kinematics_estimated.position
        print("Vehicle:", "Drone1")
        print("Landed state:", state.landed_state)
        print("Position: x={:.3f}, y={:.3f}, z={:.3f}".format(position.x_val, position.y_val, position.z_val))
        return 0
    except Exception as exc:
        print("Connection: UNAVAILABLE")
        print(f"Reason: {type(exc).__name__}: {exc}")
        print("Start the Blocks simulator, then run this test again.")
        return 2


if __name__ == "__main__":
    sys.exit(main())

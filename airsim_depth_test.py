
import airsim
import numpy as np
import time

client = airsim.MultirotorClient(
    ip="127.0.0.1",
    port=41451,
    timeout_value=10
)

print("Connecting to AirSim...")

client.confirmConnection()

print("AirSim connected!")

# Request a perspective depth image.
request = airsim.ImageRequest(
    "0",
    airsim.ImageType.DepthPerspective,
    pixels_as_float=True,
    compress=False
)

print("\nReading depth camera...")

for i in range(10):

    response = client.simGetImages([request])[0]

    if response.height == 0 or response.width == 0:
        raise RuntimeError("Empty depth image received")

    depth = np.array(
        response.image_data_float,
        dtype=np.float32
    ).reshape(response.height, response.width)

    valid = np.isfinite(depth) & (depth > 0)

    if not np.any(valid):
        print("No valid depth measurements")
        continue

    values = depth[valid]

    print(
        f"Frame {i}: "
        f"Resolution={depth.shape} | "
        f"Min={np.min(values):.2f}m | "
        f"Median={np.median(values):.2f}m | "
        f"Max={np.max(values):.2f}m"
    )

    time.sleep(0.1)

print("\nDepth acquisition successful!")

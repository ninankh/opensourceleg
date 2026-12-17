import itertools

import mscl

for port, baud in itertools.product(
    ["/dev/ttyAMA0", "/dev/ttyAMA1", "/dev/ttyAMA2"],
    [9600, 19200, 38400, 57600, 115200, 128000, 230400, 460800, 921600],
):
    try:
        node = mscl.InertialNode(mscl.Connection.Serial(port, baud))
        print(f"OK   {port} {baud} {node.modelName()}" if node.ping() else f"--   {port} {baud}")
    except Exception as e:
        print(f"err  {port} {baud} {str(e)[:50]}")

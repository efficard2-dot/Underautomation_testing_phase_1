from underautomation.fanuc.fanuc_robot import FanucRobot
from underautomation.fanuc.connection_parameters import ConnectionParameters

robot = FanucRobot()

params = ConnectionParameters("192.168.1.2")
#params = ConnectionParameters(r"C:\Users\sree karpaga\OneDrive\Documents\My Workcells\HandlingPRO1\Robot_1")
params.telnet.enable = True
params.telnet.telnet_kcl_password = "TELNET1234567"
params.snpx.enable = True

robot.connect(params)

print("CONNECTED")

# ---- Numeric Register ----
num_val = robot.snpx.numeric_registers.read(1)
print("R[1] =", num_val)

robot.snpx.numeric_registers.write(1, 88)
print("Wrote 88 to R[1]")

# ---- Position Register ----
pr10 = robot.snpx.position_registers.read(10)
cart = pr10.cartesian_position

print("PR[10]:")
print("X:", cart.x)
print("Y:", cart.y)
print("Z:", cart.z)
print("W:", cart.w)
print("P:", cart.p)
print("R:", cart.r)



robot.snpx.position_registers.write(10, pr10)

print("Updated PR[10] successfully")

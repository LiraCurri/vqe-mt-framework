"""A recorded parameter point of the XXZ ansatz with 2 layers, shared by
the tests of that subject."""
import numpy as np

# A point at which the circuit comes within 2e-8 of the ground energy, found
# with the reference optimizer. The tests that use it check its energy first.
GROUND_POINT = np.array([
    0.29011347, 0.1570634, 0.26433165, 0.14294498, 0.45949231, 0.46565997, 0.65410819,
    0.30414831, 0.53864309, 0.52951922, 0.32999232, 0.16953216, 0.38833051, 0.19740845,
    0.54235369, 0.33289351, -0.014446, -0.00948968, 0.62128389, 0.37776775])

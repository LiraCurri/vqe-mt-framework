"""A recorded parameter point of the hydrogen ansatz with 2 layers, shared
by the tests of that subject."""
import numpy as np

# A point at which the circuit attains the ground energy, found with the
# reference optimizer. The tests that use it check its energy first.
GROUND_POINT = np.array([
    -5.2e-07, 0.14065384, -1.57079628, -2e-08, -0.22612217, -0.16278964, 1.57079644, 7e-08,
    -1.57079623, -2e-08, -1.57079627, -0.14429771, -0.36453037, -1e-08, -1.57079661, 0.11049471,
    -1.57079622, 0.02861, -5.1e-07, 0.08266642, -0.36453041, -0.07247092, 8e-08, 0.09174451])

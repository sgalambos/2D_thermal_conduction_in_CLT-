import math
from simu2D import TemperatureSimulation2D

#1D map
MAP = ["uuu..........sss"]

#setup, each map character corresponds to dx = 50mm 
A = TemperatureSimulation2D(Tinner='test/inner_temperature.csv', Touter='test/outer_temperature.csv', \
                            the_map = MAP, dx = 50, dtmins=10, delimiter=";", verbose=True)

#compute
A.compute_temperatureprofile()

x = [50*i for i in range(len(A.the_map[0]))]

#########
def all_elements_close(a,b, abs_tol=1e-3):
    comp = [math.isclose(x,y, abs_tol=abs_tol) for x,y in zip(a,b)]
    return all(comp)

#test if starting temperature profile is correct
expected_result = [10]*len(A.the_map[0])
computed_result = list(A.heatmaps[0].squeeze())
assert all_elements_close(expected_result, computed_result),\
        f"Starting temperature profiles not equal,\n got: {computed_result},\n expected: {expected_result}"

#test if ending temperature profile is correct
expected_result = [10.0, 10.0, 10.0, 10.4527, 10.913, 11.3876, 11.8824, 12.4013, 12.9467, \
                   13.5185, 14.1146, 14.7309, 15.3617, 16.0, 16.0, 16.0]
computed_result = [x.round(4) for x in A.heatmaps[-1].squeeze()]
assert all_elements_close(expected_result, computed_result),\
        f"Ending temperature profiles not equal,\n got: {computed_result},\n\n expected: {expected_result}"


print("All tests successfull")



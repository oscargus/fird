from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective


def test_continuous_lp_fir():
    o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0], [1, 1])
    d = FIRDesigner(30, o)
    d.solve()

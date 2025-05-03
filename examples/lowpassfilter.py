"""
===========================
Simple lowpss filter design
===========================
"""

from fird.designer import FIRDesigner
from fird.objective import PiecewiseLinearObjective
from mplsignal import freqz_fir

o = PiecewiseLinearObjective([0, 0.3, 0.5, 1], [1, 1, 0, 0], [1, 1])
d = FIRDesigner(30, o)
d.solve()
freqz_fir(d.get_impulse_response()).show()

d = FIRDesigner(31, o)
d.solve()
freqz_fir(d.get_impulse_response()).show()

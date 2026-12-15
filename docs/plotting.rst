Plotting filter designs
=======================

See :doc:`frequency-units` for stored sample rates, normalized axes, and
overlays at different stage clocks.

All built-in plot methods draw on the current Matplotlib axes
(:func:`matplotlib.pyplot.gca`) unless you pass an explicit
:class:`~matplotlib.axes.Axes` with ``ax=``. To compare a solved filter with
its specification, draw both on the same axes and use the same frequency
scale and response units. For example, given a solved real low-pass designer
and its linear-amplitude objective:

.. code-block:: python

    import matplotlib.pyplot as plt

    fig, (response_ax, taps_ax) = plt.subplots(2, 1)
    designer.plot_frequency_response(ax=response_ax, fs=48000, label="Designed")
    objective.plot(ax=response_ax, fs=48000)
    response_ax.set_xlabel("Frequency (Hz)")
    designer.plot_impulse_response(ax=taps_ax)
    plt.show()

Response, error, and taps
-------------------------

* **Frequency response:** ``plot_frequency_response()`` evaluates 1025
  evenly spaced points from DC to Nyquist for real taps, or from negative
  to positive Nyquist for complex taps. Pass ``frequencies=`` to zoom in or
  evaluate specific points in the axis units. Pass ``fs=None`` for local
  Nyquist units or a numeric ``fs`` for Hz. Choose ``mode="magnitude"``, ``"db"``, ``"power"``,
  ``"phase"``, or ``"signed"``. For unwrapped phase, plot disjoint bands in
  separate calls. Zero-phase amplitude requires a reference delay that makes the
  compensated response real. A dense plot is not a continuous-frequency
  certificate.
* **Error:** ``plot_response_error()`` compares the gain-normalized response
  with the target in the specification's native units. Unlike a response
  plot, it defaults to design samples or in-band frequencies, leaving gaps
  between bands. It uses a target-bearing objective in preference to
  constraints; pass ``spec=`` to resolve ambiguity. Sampled targets are not
  interpolated. Choose ``view="real"`` or ``"imag"`` instead of the default
  absolute error, or use ``weighted=True`` to apply the specification weights.
* **Impulse response:** ``plot_impulse_response()`` draws stems at the tap
  positions. Real and imaginary components of complex taps are offset so
  that both remain visible.

To compare two solved filters on the same axes, shift their stems in opposite
directions. The shift is in samples and changes only the display:

.. code-block:: python

    fig, ax = plt.subplots()
    first.plot_impulse_response(ax=ax, x_shift=-0.15, label="First")
    second.plot_impulse_response(ax=ax, x_shift=0.15, label="Second")
    ax.legend()
    plt.show()

For complex FIR taps or Farrow branches, ``x_offset`` controls the spacing
*within* a call; ``x_shift`` moves the entire group without changing that spacing.

For a :class:`~fird.farrow.FarrowDesigner`, the frequency-response plot draws
curves for the minimum, middle sampled, and maximum variable delays of the
default design grid, without duplicates. Pass ``delays=[...]`` to choose
different curves or when there is no unique grid. The error plot instead
uses the specification delay grid; ``over_delays="peak"`` plots the maximum
absolute error at each frequency. The impulse plot shows the aligned
polynomial branches unless you request one combined response with ``delay=``.

For a :class:`~fird.joint.JointFIRDesigner`, identify the output first,
for example ``designer.plot_frequency_response("out", ax=response_ax)``.

Specifications and coefficient bounds
-------------------------------------

Response :doc:`objectives <api/objective>` and :doc:`constraints <api/constraint>`
that implement ``plot()`` show their target or limits without requiring a
solved designer. Match the view to the specification: for example, use
``mode="power"`` for a designed response overlaid on a power target.
For a :class:`~fird.constraint.LinearConstraint`, use ``zero_phase=True``
with a zero-phase amplitude response. A zero-target stopband then shows both
negative and positive limits. The default magnitude view instead shows
limits from zero to the allowed deviation.
For a sampled complex error bound, ``limit.plot_region(index, ax=ax)``
draws the feasible region at one sample in the complex plane rather than
against frequency.

:class:`~fird.bound.Bound` can plot coefficient intervals or scatter the
representable values with ``plot_values(fractional_bits=...)``.
:class:`~fird.bound.FarrowBound` plots intervals for the local taps of each
branch. For complex bounds, plot the real and imaginary members separately.
See :doc:`api/bound` for symmetry, tap order, and fixed-point options.

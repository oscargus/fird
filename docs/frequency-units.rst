Frequency units and sample clocks
=================================

A frequency specification without a sample rate uses the **local Nyquist
frequency** as its unit: zero is DC and one is Nyquist. For a two-sided
specification, negative Nyquist is minus one. With a positive finite
``fs``, enter frequencies in Hz and give the sample rate in samples per
second. A frequency grid, its band edges, and any user-supplied target or
weight function all use the same units at construction.

For example, these :class:`~fird.objective.ResponseMinimaxObjective` objects
specify the same three points:

.. code-block:: python

    from fird.objective import ResponseMinimaxObjective

    normalized = ResponseMinimaxObjective([0, 0.4, 1], [1, 1, 0])
    physical = ResponseMinimaxObjective([0, 9600, 24000], [1, 1, 0], fs=48000)

The solver uses the normalized coordinate
:math:`u=\frac{2f}{f_s}` in both cases. Changing units does not scale
amplitude, delay in samples, weights, or the integration measure of a
least-squares objective. Numeric normalized grids such as
``physical.frequencies`` and the input to ``target_response()`` use
:math:`u`. The original rate is available as ``physical.fs``.

Choosing a plot axis
--------------------

.. code-block:: python

    physical.plot()           # Middle point at 9600 Hz
    physical.plot(fs=None)    # Middle point at 0.4 of local Nyquist
    physical.plot(fs=24000)   # Middle point at 4800 Hz on a 24 kHz clock

The override applies only to that plot. A numeric rate of two gives the
same coordinates as a normalized axis, but denotes a two-Hz sample rate.
A solved designer uses the common explicit rate for the selected response.
If there is no explicit rate, or the rates disagree, the axis is normalized.
Choose an explicit axis when overlaying
independently authored specifications; Matplotlib does not convert an
existing curve when another one is added.

Multirate designs
-----------------

After decimation by two, a tone at :math:`0.2` of input Nyquist is at
:math:`0.4` of output Nyquist. No physical sample rate is needed to describe
either stage. If the input rate is 48 kHz, both numbers describe 4.8 kHz.
For an overlay in Hz, plot the input-stage specification with ``fs=48000``
and the output-stage specification with ``fs=24000``.

The same overlay can be drawn without Hz. Use input Nyquist as the common
unit: the input sample rate is two in these units, and the output sample
rate is two times the output/input rate ratio.

.. code-block:: python

    import matplotlib.pyplot as plt
    from fird.multirate import MultirateSignal

    slow = MultirateSignal().downsample(2)
    fast_edge = ResponseMinimaxObjective([0.2], [1])
    slow_edge = ResponseMinimaxObjective([0.4], [1])
    fig, ax = plt.subplots()
    fast_edge.plot(ax, markersize=12, label="Input stage")
    slow_edge.plot(ax, fs=2 * float(slow.rate), label="Output stage")
    ax.set_xlabel("Frequency (normalized to input Nyquist)")
    ax.legend()
    plt.show()

.. code-block:: python

    from fird.multirate import MultirateComponentQuadraticDesigner

    design = MultirateComponentQuadraticDesigner()
    fast = design.input_signal().fir([design.coefficient()])
    slow = fast.downsample(2)
    design.add_response(fast, [4800], [1], fs=48000)
    design.add_response(slow, [0.4], [1])  # Local output Nyquist, no rate needed
    design.add_response_bound(slow, [4800], [1], 0.1, fs=24000)
    design.check_fs()                     # Both physical rates agree with the graph

The optional :meth:`~fird.multirate.MultirateComponentQuadraticDesigner.check_fs`
check compares the supplied local rates using the graph's rate ratios.
Pass ``input_fs=48000`` to check against a known system input clock;
otherwise any supplied local rate can establish the reference. An unset
rate makes no claim about the physical clock. The check is not part of
model construction or solving: a stage designed at one rate can be reused
at another. See :doc:`api/multirate` for the distinction between input-tone,
output-alias, and polyphase block-clock frequency axes.

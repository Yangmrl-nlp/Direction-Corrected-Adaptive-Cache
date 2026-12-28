"""One gate-transport operation for any ordered additive residual branches.

A term is (unmodulated feature, current coefficient). None means an ungated
branch, i.e. coefficient one. Native prediction preserves each multiply/add
and its dtype; observation uses FP32 to avoid subtractive cancellation.
"""


def gated_add(hidden, terms):
    for feature, coefficient in terms:
        hidden = hidden + (feature if coefficient is None else coefficient * feature)
    return hidden


def residual_sum(terms):
    total = None
    for feature, coefficient in terms:
        term = (
            feature.float()
            if coefficient is None
            else coefficient.float() * feature.float()
        )
        total = term if total is None else total + term
    if total is None:
        raise ValueError("A residual must contain at least one additive branch")
    return total

"""CKKS context creation module.

All encryption parameters are imported from config.params rather than hardcoded.
"""

import tenseal as ts

from config.params import COEFF_MOD_BIT_SIZES, POLY_MODULUS_DEGREE, SCALE


def create_ckks_context() -> ts.Context:
    """Create and return a TenSEAL CKKS context with Galois keys configured.

    Uses global encryption parameters from config.params:
        - poly_modulus_degree = POLY_MODULUS_DEGREE
        - coeff_mod_bit_sizes = COEFF_MOD_BIT_SIZES
        - global_scale = SCALE

    Generates Galois keys automatically to support slot rotations and batch encoding.

    Returns:
        ts.Context: Configured CKKS context with Galois keys.
    """
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=COEFF_MOD_BIT_SIZES,
    )
    # Explicitly set scaling factor to control fixed-point precision
    ctx.global_scale = SCALE
    # Galois keys are required for slot rotations and batch packing
    ctx.generate_galois_keys()
    return ctx

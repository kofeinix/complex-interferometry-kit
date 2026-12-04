"""Physical constants for plasma complex interferometry and gas-jet diagnostics.

All formulas are parameterized by probe laser wavelength `wavelength_nm` so no
wavelength is ever hardcoded inside computation modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


# Exact CODATA constants
E_CHARGE_C = 1.602176634e-19          # Elementary charge [C]
C_LIGHT_M_S = 2.99792458e8            # Speed of light [m/s]
C_LIGHT_CM_S = 2.99792458e10          # Speed of light [cm/s]
MU_0 = 4.0 * math.pi * 1e-7           # Vacuum permeability [H/m]
R_E_CM = 2.8179403262e-13             # Classical electron radius e^2/(m_e c^2) [cm]

# Derived CGS plasma interferometry / Faraday constants:
#   Phase shift (in fringes, ΔΦ / 2π):
#       δ(y) = (r_e / 2π) * λ * ∫ n_e dl  ≈ 4.48489e-14 * λ[cm] * ∫ n_e dl[cm]
#   Faraday rotation angle [rad]:
#       φ(y) = (e^3 / (2π m_e^2 c^4)) * λ^2 * ∫ n_e B_∥ dl ≈ 2.620e-17 * λ[cm]^2 * ∫ n_e B_∥ dl
#   For axisymmetric toroidal B_φ(r), integrating both halves of the chord gives factor 2:
#       φ(y) = 2 * 2.620e-17 * λ^2 * y * ∫_y^R (n_e(r) B_φ(r) / sqrt(r^2 - y^2)) dr
#            = 5.240e-17 * λ^2 * y * ∫_y^R ...
#   Ratio constant (m_e c^2 / e) ≈ 1704.5 G·cm:
#       B_φ[G] = ((m_e c^2 / e) / λ[cm]) * (Abel^-1[φ / (y/R)] / Abel^-1[δ]) * (r / R)
PHASE_COEFF_EXACT = R_E_CM / (2.0 * math.pi)       # 4.484891e-14 [cm]
B_RATIO_COEFF_EXACT = 1704.509024                  # m_e c^2 / e [G * cm] (CODATA)
# Exact chord Faraday constant 2 * (e^3 / (2π m_e^2 c^4)) = 2 * PHASE_COEFF_EXACT / B_RATIO_COEFF_EXACT
FARADAY_CHORD_COEFF_EXACT = 2.0 * PHASE_COEFF_EXACT / B_RATIO_COEFF_EXACT  # 5.262385e-17

# Legacy numerical approximations from the original 2018-2024 scripts
PHASE_COEFF_LEGACY = 4.46e-14
FARADAY_CHORD_COEFF_LEGACY = 5.24e-17
B_RATIO_COEFF_LEGACY = 1700.0
MU_0_LEGACY = 1.25e-6


@dataclass(frozen=True)
class PhysicsConstants:
    """Bundle of physical constants bound to a specific probe laser wavelength."""

    wavelength_nm: float = 808.0
    use_legacy_constants: bool = False

    @property
    def wavelength_cm(self) -> float:
        return self.wavelength_nm * 1e-7

    @property
    def wavelength_m(self) -> float:
        return self.wavelength_nm * 1e-9

    @property
    def phase_coeff(self) -> float:
        """Coefficient K_δ such that δ [fringes] = K_δ * λ[cm] * ∫ n_e dl[cm]."""
        return PHASE_COEFF_LEGACY if self.use_legacy_constants else PHASE_COEFF_EXACT

    @property
    def faraday_chord_coeff(self) -> float:
        """Coefficient 2*C_F such that φ[rad] = (2*C_F) * λ[cm]^2 * y * ∫_y^R n_e B_φ / sqrt(r^2-y^2) dr."""
        return FARADAY_CHORD_COEFF_LEGACY if self.use_legacy_constants else FARADAY_CHORD_COEFF_EXACT

    @property
    def b_ratio_coeff(self) -> float:
        """Coefficient (m_e c^2 / e) [G·cm] used in B_φ reconstruction from Abel(φ/(y/R)) / n_e."""
        return B_RATIO_COEFF_LEGACY if self.use_legacy_constants else B_RATIO_COEFF_EXACT

    @property
    def mu_0(self) -> float:
        """Vacuum permeability [H/m]."""
        return MU_0_LEGACY if self.use_legacy_constants else MU_0

    @property
    def e_charge(self) -> float:
        return 1.6e-19 if self.use_legacy_constants else E_CHARGE_C

    @property
    def c_light_cm_s(self) -> float:
        return 3.0e10 if self.use_legacy_constants else C_LIGHT_CM_S

    def phase_to_density_factor(self, radius_cm: float) -> float:
        """Multiplier converting normalized Abel-inverted phase to n_e [cm^-3]."""
        return 1.0 / (self.phase_coeff * self.wavelength_cm * radius_cm)

    def linear_density_factor(self) -> float:
        """Multiplier converting phase shift δ [fringes] to areal density ∫ n_e dl [cm^-2]."""
        return 1.0 / (self.phase_coeff * self.wavelength_cm)

    def b_field_mg_factor(self) -> float:
        """Multiplier (b_ratio_coeff / λ[cm]) * 1e-6 [MG] for B_φ reconstruction."""
        return (self.b_ratio_coeff / self.wavelength_cm) * 1e-6

    def nec_current_limit_factor(self) -> float:
        """Multiplier converting n_e [cm^-3] to relativistic current density limit e * n_e * c [A/m^2]."""
        # n_e [cm^-3] * 1e6 [cm^3/m^3] * e [C] * c [m/s] == n_e * e * c_cm_s * 1e4
        return self.e_charge * self.c_light_cm_s * 1e4

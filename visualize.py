"""
qsa_visualize.py
Visualization helpers for your QSA framework (global grid + SpectralSystem1D).

What it does:
- Builds psi(x,t) on the global grid
- Animates |psi(x,t)|^2 over time
- (Optional) overlays a potential V(x)
- (Optional) plots expectation values <x>(t) and <x^2>(t) if you provide operators

Dependencies: numpy, matplotlib
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math

import QSA  # your module: set_space, X_GRID, SpectralSystem1D, operator_matrix_local
import Harmonic_Osilator as HO


N = 10
m, omega, hbar = 1, 1, 1
x_shift = 1.5

def psi0(x):
    x = np.asarray(x, float)
    alpha = 2*math.sqrt(m * omega / hbar)
    return ((alpha / math.pi) ** 0.25 * np.exp(-0.5 * (alpha * (x - x_shift)) ** 2)).astype(complex)


def animate_probability_density(
    system: QSA.SpectralSystem1D,
    c0: np.ndarray,
    t: np.ndarray,
    *,
    stride: int = 1,
    interval_ms: int = 25,
    normalize_each_frame: bool = False,
    V_of_x=None,                 # callable V(x)->array (optional)
    V_scale: float = 1.0,        # scaling for overlay visibility
    title: str = r"$|\psi(x,t)|^2$",
):

    x = QSA.X_GRID
    if x is None:
        raise RuntimeError("QSA global grid not set. Call QSA.set_space(...) first.")

    t = np.asarray(t)
    if t.ndim != 1:
        raise ValueError("t must be a 1D array of times")

    # downsample frames
    t_frames = t[::stride]
    c_t_frames = system.evolve_coeffs(c0, t_frames)  # (Tf, N)

    # precompute phi(x) once (fast)
    phi_vals = np.stack([system.phi[n](x) for n in range(system.N)], axis=0)  # (N, M)

    # optional potential
    Vx = None
    if V_of_x is not None:
        Vx = np.asarray(V_of_x(x), dtype=float) * V_scale

    # initial frame
    psi0 = c_t_frames[0] @ phi_vals  # (M,)
    prob0 = np.abs(psi0) ** 2
    if normalize_each_frame:
        prob0 = prob0 / np.trapezoid(prob0, x)

    fig, ax = plt.subplots()
    (line_prob,) = ax.plot(x, prob0, lw=2, label=r"$|\psi|^2$")
    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes)

    if Vx is not None:
        (line_V,) = ax.plot(x, Vx, lw=1.5, alpha=0.7, label=r"$V(x)$ (scaled)")
    else:
        line_V = None

    ax.set_xlabel("x")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, max(prob0.max(), 1e-12) * 1.2)

    def update(i: int):
        ct = c_t_frames[i]
        psi = ct @ phi_vals
        prob = np.abs(psi) ** 2
        if normalize_each_frame:
            prob = prob / np.trapezoid(prob, x)

        line_prob.set_ydata(prob)
        time_text.set_text(f"t = {t_frames[i]:.4g}")

        # auto-scale y for visibility (optional)
        ax.set_ylim(0, max(prob.max(), 1e-12) * 1.2)
        return (line_prob, time_text) if line_V is None else (line_prob, line_V, time_text)

    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=interval_ms, blit=False)
    plt.show()
    return anim



# -------------------------
# Demo: harmonic oscillator using the HO factory you already have in run_ho_qsa.py
# -------------------------
if __name__ == "__main__":


    E = hbar * omega * (np.arange(N) + 0.5)
    phi = [HO.ho_eigenfunction(n, m, omega, hbar) for n in range(N)]
    ho = QSA.SpectralSystem1D(E=E, phi=phi, hbar=hbar)

    # choose grid
    x0 = math.sqrt(hbar / (m * omega))
    xmax = 6.0 * x0 * math.sqrt(2 * N + 1)
    QSA.set_space(-xmax, xmax, num=20001)

    # initial state: displaced ground state

    c0 = ho.overlaps_with_state(psi0)
    c0 = c0 / np.sqrt(np.sum(np.abs(c0) ** 2))

    t = np.linspace(0, 12 * np.pi, 1200)  # several periods

    # optional potential overlay V(x)=0.5 m ω^2 x^2
    def Vx(x):
        return 0.5 * m * omega**2 * x**2

    animate_probability_density(
        ho, c0, t,
        stride=2,
        interval_ms=20,
        V_of_x=Vx,
        V_scale=1.0 / (Vx(QSA.X_GRID).max() + 1e-12) * (0.5 * (np.abs((c0 @ np.stack([p(QSA.X_GRID) for p in phi], axis=0)))**2).max() + 1e-12),
        title=r"Harmonic Oscillator: $|\psi(x,t)|^2$"
    )
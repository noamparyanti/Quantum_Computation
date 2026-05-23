# QSA.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Sequence, Optional, Union, Dict
import numpy as np
import math

Array = np.ndarray
PhiFunc = Callable[[Array], Array]   # x -> complex array (vectorized)
LocalOp = Callable[[Array], Array]   # x -> real/complex array (vectorized)


@dataclass
class QSA:
    """
    Quantum Semi-Analytic base class (1D spectral simulator).

    Subclasses (e.g., Box, HarmonicOscillator) should typically:
      - build E (N,) and phi (list length N of callables)
      - then call super().__init__(E=..., phi=..., hbar=..., x=...)
    """
    E: Array                    # (N,)
    phi: Sequence[PhiFunc]      # list length N
    hbar: float = 1.0
    x: Optional[Array] = None   # space grid (uniform)

    def __post_init__(self):
        self.E = np.asarray(self.E, dtype=float)
        self.N = int(self.E.shape[0])

        if len(self.phi) != self.N:
            raise ValueError(f"phi length {len(self.phi)} must match len(E)={self.N}")

        # If grid not provided, user must set later
        if self.x is not None:
            self.set_space_from_grid(self.x)

    # -------------------------
    # Space grid management
    # -------------------------
    def set_space(self, xmin: float, xmax: float, num: int) -> None:
        """Define the 1D uniform space grid for this system instance."""
        if num < 2:
            raise ValueError("num must be >= 2")
        self.x = np.linspace(xmin, xmax, num=num)

    def set_space_from_grid(self, x: Array) -> None:
        """Attach a user-provided grid (must be 1D)."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.size < 2:
            raise ValueError("x grid must be a 1D array with >=2 points")
        self.x = x

    def _require_space(self) -> Array:
        if self.x is None:
            raise RuntimeError("Space grid not set. Call set_space(...) first.")
        return self.x

    # -------------------------
    # Inner products / operators
    # -------------------------
    def inner_product(self, f: PhiFunc, g: PhiFunc) -> complex:
        """<f|g> = ∫ f*(x) g(x) dx over this instance's grid."""
        x = self._require_space()
        return np.trapezoid(np.conjugate(f(x)) * g(x), x)

    def operator_matrix_local(self, A: LocalOp) -> Array:
        """
        A_mn = <phi_m | A(x) | phi_n> for local multiplication operator A(x).
        Uses this instance's x grid.
        """
        x = self._require_space()
        Ax = np.asarray(A(x))
        phi_vals = np.stack([self.phi[n](x) for n in range(self.N)], axis=0)  # (N,M)

        integrand = (
            np.conjugate(phi_vals)[:, None, :] *
            (Ax[None, None, :] * phi_vals[None, :, :])
        )  # (N,N,M)

        return np.trapezoid(integrand, x, axis=2)

    # -------------------------
    # Spectral mechanics
    # -------------------------
    def overlaps_with_state(self, psi0: PhiFunc) -> Array:
        """c_n = <phi_n | psi0> using this instance's grid."""
        c = np.zeros(self.N, dtype=complex)
        for n in range(self.N):
            c[n] = self.inner_product(self.phi[n], psi0)
        return c

    def phases(self, t: Union[float, Array]) -> Array:
        """exp(-i E_n t / ħ). If t is (T,), returns (T,N)."""
        t = np.asarray(t)
        if t.ndim == 0:
            return np.exp(-1j * self.E * float(t) / self.hbar)
        return np.exp(-1j * t[:, None] * self.E[None, :] / self.hbar)

    def evolve_coeffs(self, c0: Array, t: Union[float, Array]) -> Array:
        """c(t) = c0 * phase(t). Returns (N,) or (T,N)."""
        c0 = np.asarray(c0, dtype=complex)
        if c0.shape != (self.N,):
            raise ValueError(f"c0 must have shape ({self.N},), got {c0.shape}")
        ph = self.phases(t)
        return c0 * ph if ph.ndim == 1 else (ph * c0[None, :])

    def psi_from_coeffs(self, c_t: Array, x: Optional[Array] = None) -> Array:
        """
        Build psi(x,t) = Σ c_n(t) phi_n(x)
        - If x is None: uses this instance's grid
        - c_t can be (N,) or (T,N)
        Returns (M,) or (T,M)
        """
        if x is None:
            x = self._require_space()
        x = np.asarray(x, dtype=float)

        phi_vals = np.stack([self.phi[n](x) for n in range(self.N)], axis=0)  # (N,M)

        if c_t.ndim == 1:
            return np.sum(c_t[:, None] * phi_vals, axis=0)
        if c_t.ndim == 2:
            return c_t @ phi_vals
        raise ValueError("c_t must be (N,) or (T,N)")

    def expect(self, c_t: Array, A_mn: Array) -> Array:
        """
        <A>(t) = c(t)† A c(t)
        c_t: (N,) or (T,N)
        A_mn: (N,N)
        """
        A_mn = np.asarray(A_mn, dtype=complex)
        if A_mn.shape != (self.N, self.N):
            raise ValueError(f"A_mn must have shape ({self.N},{self.N})")

        if c_t.ndim == 1:
            return np.vdot(c_t, A_mn @ c_t)
        if c_t.ndim == 2:
            Ac = (A_mn @ c_t.T).T
            return np.sum(np.conjugate(c_t) * Ac, axis=1)
        raise ValueError("c_t must be (N,) or (T,N)")

    # -------------------------
    # Visualization (built-in)
    # -------------------------
    def animate_probability_density(
            self,
            c0: Array,
            t: Array,
            *,
            stride: int = 1,
            interval_ms: int = 25,
            normalize_each_frame: bool = False,
            V_of_x: Optional[Callable[[Array], Array]] = None,
            V_scale: float = 1.0,
            title: str = r"$|\psi(x,t)|^2$",
            ypad: float = 1.2,
            show: bool = True,
            enable_controls: bool = True,
            enable_timebox: bool = True,
            show_phase: bool = True,
            phase_prob_threshold: float = 1e-4,  # mask phase where prob < threshold * max(prob)
    ):
        """
        Animate |psi(x,t)|^2 and (optionally) phase arg(psi(x,t)) on this instance grid.

        Controls (if enable_controls=True):
          - Space: pause/resume
          - Left/Right: step backward/forward by 'step'
          - + / = / Up: increase speed (step *= 2)
          - - / Down: decrease speed (step //= 2)
          - Home/End: jump to first/last frame

        Manual time entry (if enable_timebox=True):
          - Type a numeric time into "Jump to t =" box and press Enter
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.widgets import TextBox

        x = self._require_space()

        c0 = np.asarray(c0, dtype=complex)
        if c0.shape != (self.N,):
            raise ValueError(f"c0 must have shape ({self.N},), got {c0.shape}")

        t = np.asarray(t, dtype=float)
        if t.ndim != 1:
            raise ValueError("t must be a 1D array of times")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        # Downsample frames
        t_frames = t[::stride]
        c_t_frames = self.evolve_coeffs(c0, t_frames)  # (Tf, N)
        Tf = len(t_frames)

        # Precompute phi(x) once: (N, M)
        phi_vals = np.stack([self.phi[n](x) for n in range(self.N)], axis=0)

        # Optional potential overlay (only on prob axis)
        Vx = None
        if V_of_x is not None:
            Vx = np.asarray(V_of_x(x), dtype=float) * float(V_scale)

        # ---- initial frame ----
        psi = c_t_frames[0] @ phi_vals
        prob = np.abs(psi) ** 2
        if normalize_each_frame:
            prob = prob / np.trapezoid(prob, x)

        # ---- figure layout ----
        if show_phase:
            fig, (ax_prob, ax_phase) = plt.subplots(
                2, 1, sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]}
            )
        else:
            fig, ax_prob = plt.subplots()
            ax_phase = None

        (line_prob,) = ax_prob.plot(x, prob, lw=2, label=r"$|\psi|^2$")
        time_text = ax_prob.text(0.02, 0.93, "", transform=ax_prob.transAxes)

        if Vx is not None:
            (line_V,) = ax_prob.plot(x, Vx, lw=1.2, alpha=0.7, label=r"$V(x)$ (scaled)")
        else:
            line_V = None

        ax_prob.set_ylabel("Amplitude")
        ax_prob.set_title(title)
        ax_prob.legend(loc="upper right")
        ax_prob.set_xlim(float(x.min()), float(x.max()))
        ax_prob.set_ylim(0.0, max(float(prob.max()), 1e-12) * float(ypad))

        if show_phase:
            # phase line: masked where prob is too small (stabilizes plot)
            phase = np.angle(psi)
            phase_mask = prob < (phase_prob_threshold * max(prob.max(), 1e-30))
            phase_plot = phase.copy()
            phase_plot[phase_mask] = np.nan

            (line_phase,) = ax_phase.plot(x, phase_plot, lw=1.5, label=r"$\arg(\psi)$")
            ax_phase.set_ylabel("Phase [rad]")
            ax_phase.set_xlabel("x")
            ax_phase.set_ylim(-np.pi, np.pi)
            ax_phase.legend(loc="upper right")
        else:
            line_phase = None
            ax_prob.set_xlabel("x")

        # -------- interactive state --------
        state = {"paused": False, "i": 0, "step": 1}

        def render_frame(i: int):
            ct = c_t_frames[i]
            psi_i = ct @ phi_vals

            prob_i = np.abs(psi_i) ** 2
            if normalize_each_frame:
                prob_i = prob_i / np.trapezoid(prob_i, x)

            line_prob.set_ydata(prob_i)
            time_text.set_text(
                f"t = {t_frames[i]:.6g}  |  frame {i + 1}/{Tf}  |  step={state['step']}  |  "
                f"{'PAUSED' if state['paused'] else 'RUN'}"
            )
            ax_prob.set_ylim(0.0, max(float(prob_i.max()), 1e-12) * float(ypad))

            if show_phase:
                phase_i = np.angle(psi_i)
                phase_mask_i = prob_i < (phase_prob_threshold * max(prob_i.max(), 1e-30))
                phase_plot_i = phase_i.copy()
                phase_plot_i[phase_mask_i] = np.nan
                line_phase.set_ydata(phase_plot_i)

                return (line_prob, line_phase, time_text) if line_V is None else (
                line_prob, line_V, line_phase, time_text)

            return (line_prob, time_text) if line_V is None else (line_prob, line_V, time_text)

        def update(_):
            if not state["paused"]:
                state["i"] = min(state["i"] + state["step"], Tf - 1)
            return render_frame(state["i"])

        # -------- manual time entry --------
        if enable_timebox:
            fig.subplots_adjust(bottom=0.16)

            axbox = fig.add_axes([0.15, 0.03, 0.25, 0.06])
            time_box = TextBox(axbox, "Jump to t =", initial="")

            def set_time_by_value(t_val: float):
                if t_val <= t_frames[0]:
                    state["i"] = 0
                elif t_val >= t_frames[-1]:
                    state["i"] = Tf - 1
                else:
                    state["i"] = int(np.searchsorted(t_frames, t_val))
                    state["i"] = min(max(state["i"], 0), Tf - 1)
                render_frame(state["i"])
                fig.canvas.draw_idle()

            def on_submit(text: str):
                try:
                    t_val = float(text.strip())
                except ValueError:
                    return
                set_time_by_value(t_val)

            time_box.on_submit(on_submit)

        # -------- keyboard controls --------
        def on_key(event):
            if event.key == " ":
                state["paused"] = not state["paused"]

            elif event.key == "right":
                state["i"] = min(state["i"] + state["step"], Tf - 1)
                render_frame(state["i"])
                fig.canvas.draw_idle()

            elif event.key == "left":
                state["i"] = max(state["i"] - state["step"], 0)
                render_frame(state["i"])
                fig.canvas.draw_idle()

            elif event.key in ["+", "=", "up"]:
                state["step"] = min(state["step"] * 2, 128)

            elif event.key in ["-", "down"]:
                state["step"] = max(state["step"] // 2, 1)

            elif event.key == "home":
                state["i"] = 0
                render_frame(state["i"])
                fig.canvas.draw_idle()

            elif event.key == "end":
                state["i"] = Tf - 1
                render_frame(state["i"])
                fig.canvas.draw_idle()

        if enable_controls:
            fig.canvas.mpl_connect("key_press_event", on_key)

        anim = FuncAnimation(fig, update, frames=range(Tf), interval=interval_ms, blit=False)
        render_frame(0)

        if show:
            plt.show()
        return anim

    def plot_time_map(
            self,
            c0: Array,
            t: Array,
            *,
            stride: int = 1,
            quantity: str = "prob",  # "prob" | "phase" | "real" | "imag"
            normalize_each_t: bool = False,
            phase_prob_threshold: float = 1e-4,
            title: Optional[str] = None,
            xlabel: str = "x",
            ylabel: str = "t",
            colorbar_label: Optional[str] = None,
            show: bool = True,
    ):
        """
        Plot a 2D space-time map from t=0..T0.
        X-axis: space
        Y-axis: time
        Color: chosen quantity (default |psi|^2).
        """

        import numpy as np
        import matplotlib.pyplot as plt

        x = self._require_space()

        c0 = np.asarray(c0, dtype=complex)
        if c0.shape != (self.N,):
            raise ValueError(f"c0 must have shape ({self.N},), got {c0.shape}")

        t = np.asarray(t, dtype=float)
        if t.ndim != 1 or t.size < 2:
            raise ValueError("t must be a 1D array with >=2 points")
        if stride < 1:
            raise ValueError("stride must be >= 1")

        t_frames = t[::stride]

        # ---- basis on grid ----
        phi_vals = np.stack(
            [np.asarray(self.phi[n](x)).reshape(-1) for n in range(self.N)],
            axis=0
        )

        # ---- evolve ----
        c_t = self.evolve_coeffs(c0, t_frames)
        psi = c_t @ phi_vals

        # ---- quantity selection ----
        if quantity == "prob":
            Z = np.abs(psi) ** 2
            if normalize_each_t:
                norms = np.trapezoid(Z, x, axis=1)
                norms = np.maximum(norms, 1e-300)
                Z = Z / norms[:, None]
            if title is None:
                title = r"Space–time map of $|\psi(x,t)|^2$"
            if colorbar_label is None:
                colorbar_label = r"$|\psi|^2$"

        elif quantity == "phase":
            prob = np.abs(psi) ** 2
            if normalize_each_t:
                norms = np.trapezoid(prob, x, axis=1)
                norms = np.maximum(norms, 1e-300)
                prob = prob / norms[:, None]

            Z = np.angle(psi)
            maxp = np.max(prob, axis=1)
            thresh = (phase_prob_threshold * np.maximum(maxp, 1e-30))[:, None]
            Z = Z.astype(float)
            Z[prob < thresh] = np.nan

            if title is None:
                title = r"Space–time map of $\arg(\psi(x,t))$"
            if colorbar_label is None:
                colorbar_label = "Phase [rad]"

        elif quantity == "real":
            Z = np.real(psi)
            if title is None:
                title = r"Space–time map of $\Re\{\psi(x,t)\}$"
            if colorbar_label is None:
                colorbar_label = "Re(psi)"

        elif quantity == "imag":
            Z = np.imag(psi)
            if title is None:
                title = r"Space–time map of $\Im\{\psi(x,t)\}$"
            if colorbar_label is None:
                colorbar_label = "Im(psi)"

        else:
            raise ValueError("quantity must be one of: 'prob', 'phase', 'real', 'imag'")

        # ---- plot ----
        fig, ax = plt.subplots()

        X, T = np.meshgrid(x, t_frames)
        im = ax.pcolormesh(X, T, Z, shading="auto")

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        cbar = fig.colorbar(im, ax=ax)
        if colorbar_label is not None:
            cbar.set_label(colorbar_label)

        if show:
            plt.show()

        return fig, ax

    def plot_spacetime_density(
            self,
            c0: Array,
            t: Array,
            *,
            stride: int = 1,
            normalize_each_t: bool = False,
            cmap: str = "viridis",
            vmin: Optional[float] = None,
            vmax: Optional[float] = None,
            show: bool = True,
    ):
        """
        Plot a 2D space-time map:

            x-axis  → space
            y-axis  → time
            color   → |psi(x,t)|^2

        This shows the full evolution from t[0] to t[-1].
        """

        import numpy as np
        import matplotlib.pyplot as plt

        x = self._require_space()

        c0 = np.asarray(c0, dtype=complex)
        if c0.shape != (self.N,):
            raise ValueError(f"c0 must have shape ({self.N},), got {c0.shape}")

        t = np.asarray(t, dtype=float)
        if t.ndim != 1:
            raise ValueError("t must be 1D array")

        if stride < 1:
            raise ValueError("stride must be >= 1")

        t_frames = t[::stride]

        # ---- precompute basis on grid ----
        phi_vals = np.stack(
            [np.asarray(self.phi[n](x)).reshape(-1) for n in range(self.N)],
            axis=0
        )  # (N, M)

        # ---- evolve coefficients ----
        c_t = self.evolve_coeffs(c0, t_frames)  # (T, N)

        # ---- build psi(x,t) for all times ----
        psi = c_t @ phi_vals  # (T, M)

        density = np.abs(psi) ** 2  # (T, M)

        if normalize_each_t:
            norms = np.trapezoid(density, x, axis=1)
            norms = np.maximum(norms, 1e-300)
            density = density / norms[:, None]

        # ---- plot ----
        fig, ax = plt.subplots()

        im = ax.imshow(
            density,
            aspect="auto",
            origin="lower",
            extent=[x.min(), x.max(), t_frames.min(), t_frames.max()],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(r"Space–Time Map of $|\psi(x,t)|^2$")
        fig.colorbar(im, ax=ax, label=r"$|\psi|^2$")

        if show:
            plt.show()

        return fig, ax
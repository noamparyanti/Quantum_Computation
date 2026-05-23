import numpy as np
import math
from QSA import QSA
from scipy.special import hermite, factorial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class Harmonic_Osilator(QSA):
    def __init__(self, N: int, m: float, omega: float, hbar: float, x_center: float, num: int = 4001):
        self.m, self.omega, self.x_center = m, omega, x_center
        alpha = math.sqrt(m * omega / hbar)

        E = [hbar * omega * (n + 0.5) for n in range(N)]

        def make_phi(n: int):
            h_n = hermite(n)
            norm = (alpha / (math.sqrt(math.pi) * 2 ** n * math.factorial(n))) ** 0.5

            def phi(x):
                y = alpha * (x - x_center)
                # פונקציות עצמיות של אוסילטור (פולינומי הרמיט)
                return (norm * h_n(y) * np.exp(-0.5 * y ** 2)).astype(complex)

            return phi

        super().__init__(E=np.array(E), phi=[make_phi(n) for n in range(N)], hbar=hbar)
        # טווח תצוגה מותאם לאוסילטור
        sigma_dist = 1.5 / alpha
        self.set_space(x_center - 4 * sigma_dist, x_center + 4 * sigma_dist, num=num)


# --- פרמטרים ---
N_BASIS = 30
OMEGA = 20.0
HBAR = 1.0
M = 1.0
X_CENTER = 0.0

# 1. יצירת המערכת
ho = Harmonic_Osilator(N=N_BASIS, m=M, omega=OMEGA, hbar=HBAR, x_center=X_CENTER)
x = ho.x

# 2. בחירת מצב היסוד (n=0)
# המקדמים הם [1, 0, 0, ...] כי אנחנו במצב העצמי הראשון
c0 = np.zeros(N_BASIS, dtype=complex)
c0[0] = 1.0

# 3. הגדרת האנימציה
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlim(x[0], x[-1])
ax.set_ylim(-1.5, 2.5)
ax.set_xlabel("Position (x)")
ax.set_ylabel("Amplitude / Probability")
ax.grid(True, alpha=0.3)

line_real, = ax.plot([], [], label='Real[$\psi$]', color='blue', alpha=0.6)
line_imag, = ax.plot([], [], label='Imag[$\psi$]', color='red', alpha=0.6)
line_prob, = ax.plot([], [], label='$|\psi|^2$ (Prob)', color='black', lw=2)
ax.legend(loc='upper right')

# ציור הפוטנציאל (פרבולה) ברקע
v_x = 0.5 * M * OMEGA ** 2 * (x - X_CENTER) ** 2
ax.plot(x, v_x * 0.1, 'k--', alpha=0.2, label='Potential (scaled)')  # סקייל קטן רק ליופי


def init():
    line_real.set_data([], [])
    line_imag.set_data([], [])
    line_prob.set_data([], [])
    return line_real, line_imag, line_prob


def update(frame):
    # זמן רץ (כדי שהאנימציה תהיה חלקה)
    t = frame * 0.01

    # אבולוציה של המקדמים
    ct = ho.evolve_coeffs(c0, t)

    # שחזור פונקציית הגל
    psi_t = ho.psi_from_coeffs(ct)

    # עדכון הגרפים
    line_real.set_data(x, np.real(psi_t))
    line_imag.set_data(x, np.imag(psi_t))
    line_prob.set_data(x, np.abs(psi_t) ** 2)

    return line_real, line_imag, line_prob


# יצירת האנימציה (50 פריימים בשנייה)
ani = FuncAnimation(fig, update, frames=np.arange(0, 1000),
                    init_func=init, blit=True, interval=20)

plt.title(f"Quantum Harmonic Oscillator: Ground State Dynamics (n=0)\n$\omega$ = {OMEGA}")
plt.show()